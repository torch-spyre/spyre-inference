# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen sparse attention (QSA, Qwen4) on Spyre's head-major paged attention.

Upstream's QSA (``vllm/models/qwen4_exp/nvidia/qsa.py``) is Qwen3-Next's gated GQA plus an
indexer. Per query it keeps the ``indexer_budget / compress_ratio`` best groups of
``compress_ratio`` consecutive tokens, and the visible tokens of its open group. A group's
key is the mean of its tokens' raw index keys, GemmaRMS-normed and roped at the group's
first position; a query scores it ``sum_h relu(q_h . k)``.

- ``SpyreQsaAttention`` replaces upstream's ``Qwen4ExpQSAAttention`` under the same weight
  names. Its main attention is a plain ``Attention`` on the head-major backend.
- ``SpyreQsaIndexer`` runs the index projection and norms in the block graph. The index
  queries go to staging buffers (``indexed.IndexStaging``); each token's raw index key is
  stored in a sidecar beside the KV pages, addressed by the same block table.
- ``SpyreQsaAttentionImpl`` builds each sequence's mask from the sidecar
  (``ops.qsa_mask``) for the unchanged kernels. A context of up to ``indexer_budget``
  tokens keeps every token, which is dense attention, and skips the mask.

Text only: a group is roped at its first token's index, which M-RoPE positions equal
without images.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

from spyre_inference.custom_ops.rms_norm import rms_norms_in_activation_dtype
from spyre_inference.custom_ops.utils import convert
from spyre_inference.v1.attention.backends.spyre_attn import (
    SpyreAttentionBackend,
    _compile_with_dynamic_count,
    _to_device_with_page_range,
    _walked_pages,
)
from spyre_inference.v1.attention.indexed import IndexStaging, SpyreIndexedAttentionImpl
from spyre_inference.v1.attention.ops.layout import head_major_kv_layout
from spyre_inference.v1.attention.ops.qsa_mask import qsa_mask_kernel
from spyre_inference.v1.worker import compile_guard

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization import QuantizationConfig
    from vllm.v1.kv_cache_interface import AttentionSpec

    from spyre_inference.v1.attention.spyre_attn_bucketer import DynamicRange

logger = init_logger(__name__)

# Each step halves a row's score range; 16 leave only fp16 near-ties at the k-th score.
_BISECT_STEPS = 16


@dataclass(frozen=True)
class SpyreQsaConfig:
    index_heads: int
    index_head_dim: int
    compress_ratio: int
    # Tokens a query attends to besides its open group: ``indexer_budget``.
    token_topk: int

    @classmethod
    def from_hf(cls, config) -> SpyreQsaConfig:
        if config.indexer_kv_heads != 1:
            raise NotImplementedError(
                f"Spyre QSA scores one index key head, got {config.indexer_kv_heads}."
            )
        return cls(
            index_heads=config.indexer_n_heads,
            index_head_dim=config.indexer_head_dim,
            compress_ratio=config.indexer_compress_ratio,
            token_topk=config.indexer_budget,
        )

    @property
    def topk_groups(self) -> int:
        return self.token_topk // self.compress_ratio

    @property
    def dense_up_to(self) -> int:
        """The longest context whose every query sees at most ``topk_groups`` complete groups."""
        return self.token_topk + self.compress_ratio - 1


def qsa_mask(
    *,
    page_index_table: torch.Tensor,
    mask_stack: torch.Tensor,
    group_positions: torch.Tensor,
    page_range: DynamicRange | None,
    **kwargs: Any,
) -> torch.Tensor:
    """``qsa_mask_kernel`` over every page in ``page_index_table``."""
    num_blocks = _walked_pages(page_index_table, mask_stack, page_range)
    torch._check(group_positions.shape[0] == num_blocks)
    return qsa_mask_kernel(
        page_index_table=page_index_table,
        mask_stack=mask_stack,
        group_positions=group_positions,
        num_blocks=num_blocks,
        **kwargs,
    )


_qsa_mask_compiled = _compile_with_dynamic_count(qsa_mask, "page_range")
compile_guard.watch(qsa_mask, "QSA mask kernel")


def _store_rows(rows: torch.Tensor, index: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    # Materialized like the KV store's source: `src` is a view of the index projection.
    rows.index_copy_(0, index, src * 1.0)
    return rows


compile_guard.watch(_store_rows, "QSA index-key store")


class SpyreQsaIndexer(nn.Module):
    """Upstream's ``QSAIndexer`` projections: the raw key to store and the staged query."""

    def __init__(
        self,
        config,
        qsa: SpyreQsaConfig,
        rope: nn.Module,
        staging: IndexStaging,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.qsa = qsa
        self.rope = rope
        self.staging = staging
        heads, dim = qsa.index_heads, qsa.index_head_dim
        self.index_qk_proj = ReplicatedLinear(
            config.hidden_size,
            (heads + 1) * dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj",
        )
        eps = float(getattr(config, "rms_norm_eps", 1e-6))
        self.q_layernorm = GemmaRMSNorm(dim, eps=eps)
        self.k_layernorm = GemmaRMSNorm(dim, eps=eps)

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(raw index keys [T, D], staged index queries)``, the queries normed and roped."""
        heads, dim = self.qsa.index_heads, self.qsa.index_head_dim
        qk, _ = self.index_qk_proj(hidden_states)
        q, key = qk.split([heads * dim, dim], dim=-1)
        q = self.q_layernorm(q.reshape(-1, heads, dim)).reshape(-1, heads * dim)
        q, _ = self.rope(positions, q)
        # Folded here so the mask kernel scores in upstream's scale; relu commutes with it.
        q = q * dim**-0.5
        (q_buf,) = self.staging.buffers(q.device)
        q_buf[: q.shape[0]] = q.view(-1, heads, dim)
        return key, q_buf


class SpyreQsaAttentionImpl(SpyreIndexedAttentionImpl):
    """Head-major paged attention under the QSA mask, with the raw index keys beside it."""

    uses_slot_rows = True

    def __init__(
        self,
        *args,
        qsa: SpyreQsaConfig,
        qsa_indexer: SpyreQsaIndexer,
        index_staging: IndexStaging,
        **kwargs,
    ) -> None:
        super().__init__(*args, dense_up_to=qsa.dense_up_to, index_staging=index_staging, **kwargs)
        self.qsa = qsa
        # A plain attribute: the indexer is the attention layer's submodule.
        self.qsa_indexer = qsa_indexer
        self._index_pages: torch.Tensor | None = None
        self._index_rows: torch.Tensor | None = None
        self._mask_constants: dict[str, torch.Tensor] | None = None
        self._group_positions: dict[tuple, torch.Tensor] = {}
        self._index_store = torch.compile(_store_rows, dynamic=False)

    def extra_page_bytes(self, spec: AttentionSpec) -> list[int]:
        return [spec.block_size * self.qsa.index_head_dim * self.model_dtype.itemsize]

    def allocate_extra_pages(
        self, num_pages: int, spec: AttentionSpec, device: torch.device
    ) -> None:
        dim = self.qsa.index_head_dim
        layout = head_major_kv_layout(num_pages, spec.block_size, dim, self.model_dtype)
        pages = torch.empty(  # ty: ignore[no-matching-overload]
            (num_pages, spec.block_size, dim),
            dtype=self.model_dtype,
            device=device,
            device_layout=layout,
        ).zero_()
        self._index_pages = pages
        # Built outside any graph, as kv_slot_views does for the KV rows.
        self._index_rows = pages.view(-1, dim)

    def do_extra_kv_update(self, index_key: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """Store each token's raw index key at its slot; returns the mutated rows."""
        assert self._index_rows is not None, "allocate_extra_pages() not run"
        return self._index_store(self._index_rows, rows, index_key)

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        super().process_weights_after_loading(act_dtype)
        self._mask_constants = None

    def _constants(self, device: torch.device) -> dict[str, torch.Tensor]:
        """The mask kernel's loop-invariant operands, built after the weights load."""
        if self._mask_constants is None:
            ratio, dim = self.qsa.compress_ratio, self.qsa.index_head_dim
            groups = self.block_size // ratio
            pool = torch.zeros(groups, self.block_size)
            lanes = torch.arange(self.block_size)
            pool[lanes // ratio, lanes] = 1.0 / ratio
            rope = self.qsa_indexer.rope
            rotate_half = rope._rotate_half
            assert rotate_half is not None, "QSA index heads take the split-free rotary"
            weight = self.qsa_indexer.k_layernorm.weight
            self._mask_constants = {
                "pool": convert(pool, device=device, dtype=self.model_dtype),
                "expand": convert(pool * ratio, device=device, dtype=self.model_dtype),
                "rope_rows": rope._get_device_rotation_cache(),
                "rotate_half": rotate_half,
                "k_norm_weight": convert(
                    1.0 + convert(weight, device="cpu").float(), device=device
                ),
            }
            assert self._mask_constants["rope_rows"].device.type == device.type
            assert dim == self._mask_constants["rotate_half"].shape[0]
        return self._mask_constants

    def _positions(
        self, num_blocks: int, page_range: DynamicRange | None, device: torch.device
    ) -> torch.Tensor:
        """``[num_blocks, groups]``: each group's first position along the walk.

        QSA has no window, so walk index ``b`` is the sequence's block ``b``; a padded walk
        repeats its last block, whose groups the base mask hides.
        """
        key = (num_blocks, None if page_range is None else tuple(page_range.values()))
        table = self._group_positions.get(key)
        if table is None:
            ratio = self.qsa.compress_ratio
            starts = torch.arange(num_blocks)[:, None] * self.block_size
            host = starts + torch.arange(self.block_size // ratio)[None] * ratio
            if page_range is not None:
                table = _to_device_with_page_range(host, page_range, device)
            else:
                table = convert(host, device=device)
            self._group_positions[key] = table
        return table

    def index_mask(
        self,
        attn_metadata,
        index_inputs,
        row_table,
        k_pages,
        v_pages,
        index_table,
        mask_stack,
        num_blocks,
        page_range,
    ) -> torch.Tensor:
        assert index_inputs is not None and self._index_pages is not None
        device = mask_stack.device
        return _qsa_mask_compiled(
            index_q=index_inputs[0],
            query_row_index=row_table,
            index_pages=self._index_pages,
            page_index_table=index_table,
            group_positions=self._positions(num_blocks, page_range, device),
            eps=self.qsa_indexer.k_layernorm.variance_epsilon,
            mask_stack=mask_stack,
            page_range=page_range,
            topk_groups=self.qsa.topk_groups,
            steps=_BISECT_STEPS,
            **self._constants(device),
        )


class SpyreQsaAttentionBackend(SpyreAttentionBackend):
    """Head-major backend whose impl applies the QSA mask; selected by ``SpyreQsaAttention``."""

    @staticmethod
    def get_impl_cls() -> type[SpyreQsaAttentionImpl]:
        return SpyreQsaAttentionImpl


@functools.cache
def _index_staging(rows: int, heads: int, dim: int, dtype: torch.dtype) -> IndexStaging:
    return IndexStaging.shared(((rows, heads, dim),), dtype)


class SpyreQsaAttention(Qwen3NextAttention):
    """Upstream's ``Qwen4ExpQSAAttention`` on Spyre: gated GQA under the QSA selection.

    Takes the owner's constructor arguments and weight names
    (``self_attn.{qkv_proj,o_proj,q_norm,k_norm}``, ``self_attn.indexer.*``); the shared
    top-k buffer is unused.
    """

    def __init__(
        self,
        *,
        vllm_config,
        config,
        layer_id: int,
        topk_indices_buffer: torch.Tensor | None = None,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        del layer_id, topk_indices_buffer
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Spyre QSA requires causal decoder attention.")
        from vllm.model_executor.models.qwen3_vl import mrope_positions_factor

        self.config = config
        self.hidden_size = config.hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim or self.hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dual_chunk_attention_config = None
        # Qwen4 checkpoints always pack a sigmoid output gate next to Q (upstream's owner).
        self.attn_output_gate = True
        self.use_fused_qk_norm_rope_gate = False
        self.use_fused_output_gate = False

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads * 2,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        positions_factor = mrope_positions_factor(vllm_config)
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            mrope_positions_factor=positions_factor,
        )
        qsa = SpyreQsaConfig.from_hf(config)
        # The index heads rotate as many dims as the main heads, at the same frequencies.
        index_rope = get_rope(
            head_size=qsa.index_head_dim,
            max_position=vllm_config.model_config.max_model_len,
            rope_parameters={**config.rope_parameters, "rope_dim": self.rotary_emb.rotary_dim},
            mrope_positions_factor=positions_factor,
        )
        staging = _index_staging(
            vllm_config.scheduler_config.max_num_batched_tokens + 1,
            qsa.index_heads,
            qsa.index_head_dim,
            vllm_config.model_config.dtype,
        )
        # In the activation dtype, as measured against transformers' fp32 QSA: through the
        # fp32 IR op, a per-head norm's output reaches the RoPE after it wrong on Spyre.
        with rms_norms_in_activation_dtype():
            self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.indexer = SpyreQsaIndexer(
                config, qsa, index_rope, staging, quant_config, prefix=f"{prefix}.indexer"
            )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_backend=SpyreQsaAttentionBackend,
            qsa=qsa,
            qsa_indexer=self.indexer,
            index_staging=staging,
        )
        if vllm_config.model_config.max_model_len > qsa.dense_up_to:
            logger.info_once(
                "Spyre QSA selects %d of every query's visible token groups past %d tokens.",
                qsa.topk_groups,
                qsa.dense_up_to,
            )

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        index_key, index_q = self.indexer(hidden_states, positions)
        attn_output = self.attn(q, k, v, extra_inputs=[index_q], extra_kv=index_key)
        assert gate is not None
        output, _ = self.o_proj(attn_output * torch.sigmoid(gate))
        return output

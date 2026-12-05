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

"""Spyre OOT ``QwenGatedDeltaNetAttention``: upstream's layer, with a Spyre body for its
conv, gated delta rule and gated norm.

Upstream runs a GatedDeltaNet layer's core only with Triton (FLA), FlashInfer, AITER, SYCL
or x86 C++ kernels. Everything else is upstream's: construction, TP sharding, weight
loaders, state shapes and cache spec, ``in_proj_qkvz`` / ``in_proj_ba`` / ``out_proj``,
and the opaque ``qwen_gdn_attention_core_fused_norm_packed`` op the block graph calls.
That op is the contract of upstream's fused CUDA path: the packed ``[q|k|v|z]`` and
``[b|a]`` projections in, the gated norm's output out, so the kernels split the rows
in-graph, as ``mamba_mixer2`` does with ``projected_states``. The body is the math of
FLA's ``fused_recurrent_gated_delta_rule`` (decode) and of HF's
``torch_chunk_gated_delta_rule`` (prefill), written in forms torch-spyre lowers:

* the depthwise conv is a sum of ``K`` shifted taps over a tap-major window, the
  layout of vLLM's default ``SD`` conv state;
* q and k go from k-heads to v-heads through a constant one-hot ``[Hv, Hk]`` matmul;
* ``b`` and ``a`` are read out of ``[b | a]`` through constant one-hot matmuls: ``a``
  starts mid-stick (``Hv`` is 8 to 32 per card), which no slice of it lowers from, and
  in decode the matmul also expands both along head_v_dim;
* per-head ``A`` and ``dt_bias`` are expanded along head_v_dim once, at first use;
* cumulative and segment sums of the log decay are matmuls with constant triangular
  matrices;
* the chunk's unit lower triangular solve is an inverse built by doubling the inverted
  diagonal blocks, two matmuls per level.

Two compiled kernels do the work, each reading and writing the state slots in-graph
(eager indexing has no Spyre kernel): one per decode batch, padded to a power of two,
and one per prefill chunk of ``FLA_CHUNK_SIZE`` tokens, so prefill compiles once.
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn.functional as F
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.utils.torch_utils import _encode_layer_name
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from spyre_inference.custom_ops.utils import convert
from spyre_inference.v1.worker import compile_guard

# sigmoid(-30) and softplus(-30) are 9e-14, an exact zero in fp16: a padded prefill row
# with these b and a and zero q/k/v leaves both states untouched.
_PAD = -30.0
# FLA's l2norm, inside the square root.
_L2NORM_EPS = 1e-6


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + _L2NORM_EPS)


def _gated_norm(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, gate: str
) -> torch.Tensor:
    """Upstream's ``RMSNormGated`` with ``norm_before_gate``, over head_v_dim."""
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight
    return x * (torch.sigmoid(z) if gate == "sigmoid" else F.silu(z))


def _unit_lower_inverse(
    a: torch.Tensor, eye: torch.Tensor, quadrants: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """``(I + a)^-1`` for a strictly lower triangular ``a`` ``[..., L, L]``.

    ``x`` holds the inverse of the diagonal blocks of size ``b``; with ``n = a`` masked
    to the lower-left ``b x b`` quadrants of the ``2b`` blocks, ``x - x n x`` is the
    inverse at ``2b`` (``(x n)^2 = 0``). Every product is of bounded factors, unlike a
    Neumann series, whose powers of ``a`` grow combinatorially for repeated keys.
    """
    x = eye - a * quadrants[0]
    for mask in quadrants[1:]:
        x = x - torch.matmul(torch.matmul(x, a * mask), x)
    return x


def inverse_quadrants(length: int) -> list[torch.Tensor]:
    """For ``b = 1, 2, 4, ..., length / 2``: the lower-left quadrants of the ``2b`` blocks."""
    idx = torch.arange(length)
    i, j = idx[:, None], idx[None, :]
    masks = []
    block = 1
    while block < length:
        same = (i // (2 * block)) == (j // (2 * block))
        masks.append((same & ((i // block) % 2 == 1) & ((j // block) % 2 == 0)).float())
        block *= 2
    return masks


def gate_selectors(v_heads: int, repeat: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One-hot ``[2 Hv, Hv * repeat]`` matrices reading ``b`` and ``a`` out of ``[b | a]``,
    each column ``repeat`` times in a row."""
    cols = torch.arange(v_heads * repeat) // repeat
    s_b = torch.zeros(2 * v_heads, v_heads * repeat)
    s_a = torch.zeros(2 * v_heads, v_heads * repeat)
    s_b[cols, torch.arange(v_heads * repeat)] = 1
    s_a[v_heads + cols, torch.arange(v_heads * repeat)] = 1
    return s_b, s_a


def _decode_step(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    pad_qkvz: torch.Tensor,
    pad_ba: torch.Tensor,
    row_ids: torch.Tensor,
    out_ids: torch.Tensor,
    out: torch.Tensor,
    conv_cache: torch.Tensor,
    ssm_cache: torch.Tensor,
    slots: torch.Tensor,
    conv_w: torch.Tensor,
    A: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    E: torch.Tensor,
    s_b: torch.Tensor,
    s_a: torch.Tensor,
    key_dim: int,
    head_k_dim: int,
    eps: float,
    gate: str,
) -> None:
    """One token for each of ``B`` sequences: conv-state shift, conv, delta rule, norm.

    Rows ``row_ids`` [B] of ``cat(qkvz, pad_qkvz)`` and ``cat(ba, pad_ba)`` are the step's
    projections, written to rows ``out_ids`` of ``out`` ``[T + 1, Hv * V]``, whose last row
    takes the padded ones; conv_cache [S, K-1, conv_dim], ssm_cache [S, Hv, V, Dk],
    slots [B]; conv_w [K, conv_dim], A / dt_bias [Hv, V], norm_w [V], E [Hv, Hk],
    s_b / s_a [2 Hv, Hv * V].
    """
    rows = torch.cat([qkvz, pad_qkvz], 0).index_select(0, row_ids)
    gates = torch.cat([ba, pad_ba], 0).index_select(0, row_ids)
    bs = rows.shape[0]
    v_heads, k_heads = E.shape
    head_v_dim = A.shape[-1]
    qkv, z = rows.split([conv_cache.shape[-1], rows.shape[-1] - conv_cache.shape[-1]], -1)
    window = torch.cat([conv_cache[slots], qkv.unsqueeze(1)], 1)
    qkv = F.silu((window * conv_w).sum(1))
    q, k, v = qkv.split([key_dim, key_dim, qkv.shape[-1] - 2 * key_dim], -1)
    q = torch.matmul(E, _l2norm(q.view(bs, k_heads, head_k_dim)) * head_k_dim**-0.5)
    k = torch.matmul(E, _l2norm(k.view(bs, k_heads, head_k_dim)))
    v = v.view(bs, v_heads, head_v_dim)
    a = torch.matmul(gates, s_a).view(bs, v_heads, head_v_dim)
    g = F.softplus(a + dt_bias) * A
    beta = torch.sigmoid(torch.matmul(gates, s_b).view(bs, v_heads, head_v_dim))
    state = ssm_cache[slots] * torch.exp(g)[..., None]
    delta = (v - (state * k[:, :, None, :]).sum(-1)) * beta
    state = state + delta[..., None] * k[:, :, None, :]
    y = (state * q[:, :, None, :]).sum(-1)
    y = _gated_norm(y, z.view(bs, v_heads, head_v_dim), norm_w, eps, gate)
    conv_cache[slots] = window[:, 1:]
    ssm_cache[slots] = state
    out[out_ids] = y.reshape(bs, -1)


def _prefill_chunk(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    pad_qkvz: torch.Tensor,
    pad_ba: torch.Tensor,
    row_ids: torch.Tensor,
    out_ids: torch.Tensor,
    out: torch.Tensor,
    conv_cache: torch.Tensor,
    ssm_cache: torch.Tensor,
    slot: torch.Tensor,
    init: torch.Tensor,
    conv_rows: torch.Tensor,
    conv_w: torch.Tensor,
    A: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    E: torch.Tensor,
    s_b: torch.Tensor,
    s_a: torch.Tensor,
    tril: torch.Tensor,
    stril: torch.Tensor,
    striu: torch.Tensor,
    eye: torch.Tensor,
    quadrants: tuple[torch.Tensor, ...],
    key_dim: int,
    head_k_dim: int,
    eps: float,
    gate: str,
) -> None:
    """One chunk of ``L`` tokens of one sequence, from and back to its state slot.

    Rows ``row_ids`` [L] of ``cat(qkvz, pad_qkvz)`` and ``cat(ba, pad_ba)`` are the chunk's
    tokens, padded with rows that leave the states unchanged, and are written to rows
    ``out_ids`` of ``out`` [T + 1, Hv * V], whose last row takes the padded ones; slot [1],
    init [1] (0 starts from zero states), conv_rows [K-1] (window rows that become the
    conv state); A / dt_bias [Hv], s_b / s_a [2 Hv, Hv], tril / stril / striu / eye and
    the quadrants [L, L].

    HF's chunked gated delta rule with its state ``[Dk, V]`` transposed to vLLM's
    ``[V, Dk]``: ``t = (I + strict_tril(beta k k^T * decay))^-1`` turns the chunk's delta
    updates into ``v_new = t (beta v) - t (beta k * exp(cs)) S0^T``.
    """
    rows = torch.cat([qkvz, pad_qkvz], 0).index_select(0, row_ids)
    gates = torch.cat([ba, pad_ba], 0).index_select(0, row_ids)
    length = rows.shape[0]
    taps = conv_w.shape[0]
    v_heads, k_heads = E.shape
    qkv, z = rows.split([conv_cache.shape[-1], rows.shape[-1] - conv_cache.shape[-1]], -1)
    head_v_dim = z.shape[-1] // v_heads
    xp = torch.cat([conv_cache[slot][0] * init, qkv], 0)
    acc = xp[0:length] * conv_w[0]
    for tap in range(1, taps):
        acc = acc + xp[tap : tap + length] * conv_w[tap]
    qkv = F.silu(acc)
    q, k, v = qkv.split([key_dim, key_dim, qkv.shape[-1] - 2 * key_dim], -1)
    q = torch.matmul(E, _l2norm(q.view(length, k_heads, head_k_dim)) * head_k_dim**-0.5)
    k = torch.matmul(E, _l2norm(k.view(length, k_heads, head_k_dim)))
    q, k = q.transpose(0, 1), k.transpose(0, 1)
    v = v.view(length, v_heads, head_v_dim).transpose(0, 1)
    g = F.softplus(torch.matmul(gates, s_a) + dt_bias) * A
    beta = torch.sigmoid(torch.matmul(gates, s_b)).t()[:, :, None]
    cs = torch.matmul(tril, g)
    seg = torch.exp(torch.matmul(tril, g.t()[:, :, None] * stril)) * tril
    kb = k * beta
    t = _unit_lower_inverse(torch.matmul(kb, k.transpose(1, 2)) * seg * stril, eye, quadrants)
    decay_in = torch.exp(cs.t())[:, :, None]
    s0 = ssm_cache[slot][0] * init
    s0t = s0.transpose(1, 2)
    v_new = torch.matmul(t, v * beta) - torch.matmul(torch.matmul(t, kb * decay_in), s0t)
    y = torch.matmul(q * decay_in, s0t)
    y = y + torch.matmul(torch.matmul(q, k.transpose(1, 2)) * seg, v_new)
    decay_out = torch.exp(torch.matmul(striu, g)).t()[:, :, None]
    state = s0 * torch.exp(cs[length - 1 : length]).reshape(v_heads, 1, 1)
    state = state + torch.matmul(v_new.transpose(1, 2), k * decay_out)
    y = _gated_norm(y.transpose(0, 1), z.view(length, v_heads, head_v_dim), norm_w, eps, gate)
    conv_cache[slot] = xp.index_select(0, conv_rows).unsqueeze(0)
    ssm_cache[slot] = state.unsqueeze(0)
    out[out_ids] = y.reshape(length, -1)


_decode_compiled = torch.compile(_decode_step, dynamic=False)
_prefill_compiled = torch.compile(_prefill_chunk, dynamic=False)
compile_guard.watch(_decode_step, "GatedDeltaNet decode kernel")
compile_guard.watch(_prefill_chunk, "GatedDeltaNet prefill chunk kernel")


def decode_buckets(max_num_seqs: int) -> list[int]:
    """Decode batch sizes the kernel compiles at: powers of two, and ``max_num_seqs``."""
    sizes = {max_num_seqs}
    size = 1
    while size < max_num_seqs:
        sizes.add(size)
        size *= 2
    return sorted(sizes)


@QwenGatedDeltaNetAttention.register_oot(name="QwenGatedDeltaNetAttention")
class SpyreQwenGatedDeltaNetAttention(QwenGatedDeltaNetAttention):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.num_spec > 0:
            raise NotImplementedError("Spyre GatedDeltaNet does not support speculative decoding.")
        if self.gqa_interleaved_layout:
            # Qwen3-Next packs q/k/v/z per key-head group; the kernels read the flat
            # Qwen3.5 layout.
            raise NotImplementedError(
                "Spyre GatedDeltaNet does not support the interleaved (Qwen3-Next) "
                "projection layout."
            )
        if self.activation not in ("silu", "swish"):
            raise NotImplementedError(
                f"Spyre GatedDeltaNet does not support activation {self.activation!r}."
            )
        # conv1d is a linear layer only to reuse its sharded loaders; its weight is the
        # 3-D depthwise kernel, which the Spyre GEMM method must not transpose.
        self.conv1d.quant_method = UnquantizedLinearMethod()
        self._forward_method = self.forward_spyre
        self.chunk_size = FLA_CHUNK_SIZE
        self.decode_buckets = decode_buckets(
            get_current_vllm_config().scheduler_config.max_num_seqs
        )
        self._spyre_consts: dict[str, Any] | None = None
        self._spyre_staging: dict[str, torch.Tensor] | None = None
        self._spyre_out: torch.Tensor | None = None

    def bind_kv_cache(self, kv_cache: Any) -> None:
        # Spyre allocates each state as its own tensor (kv_cache_setup), not as a raw
        # page that upstream would re-view per state.
        if isinstance(kv_cache, tuple):
            self.kv_cache = tuple(kv_cache)
            return
        super().bind_kv_cache(kv_cache)

    def forward_spyre(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Upstream's fused-norm forward: the op takes both packed projections whole and
        returns the gated norm's output, which ``out_proj`` reads directly."""
        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)
        core_attn_out = torch.zeros(
            hidden_states.shape[0],
            self.value_dim // self.tp_size,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
            mixed_qkvz, ba, core_attn_out, _encode_layer_name(self.prefix)
        )
        output, _ = self.out_proj(core_attn_out)
        return output

    def _forward_core_fused_norm_packed(
        self, mixed_qkvz: torch.Tensor, ba: torch.Tensor, core_attn_out: torch.Tensor
    ) -> None:
        attn_metadata = get_forward_context().attn_metadata
        if isinstance(attn_metadata, dict):
            attn_metadata = attn_metadata.get(self.prefix)
        if attn_metadata is None:
            # Profile and dummy runs: no state to read or write.
            return
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        assert attn_metadata.spec_sequence_masks is None
        assert not is_conv_state_dim_first(), "Spyre GatedDeltaNet needs the SD conv state layout."
        num_decodes = attn_metadata.num_decodes
        num_decode_tokens = attn_metadata.num_decode_tokens
        if num_decodes > 0:
            assert attn_metadata.non_spec_state_indices_tensor is not None
            slots = attn_metadata.non_spec_state_indices_tensor[:num_decodes]
            self._decode(mixed_qkvz, ba, num_decodes, slots, core_attn_out)
        if attn_metadata.num_prefills > 0:
            assert attn_metadata.prefill_query_start_loc is not None
            assert attn_metadata.prefill_has_initial_state is not None
            assert attn_metadata.prefill_state_indices is not None
            # Token offsets after the decode rows, as the metadata builder rebases them.
            qsl = attn_metadata.prefill_query_start_loc.cpu().tolist()
            has_init = attn_metadata.prefill_has_initial_state.cpu().tolist()
            slots = attn_metadata.prefill_state_indices.cpu().tolist()
            for i in range(attn_metadata.num_prefills):
                start, end = num_decode_tokens + qsl[i], num_decode_tokens + qsl[i + 1]
                self._prefill(
                    mixed_qkvz, ba, start, end, int(slots[i]), bool(has_init[i]), core_attn_out
                )
        self._flush_output(core_attn_out)

    def _consts(self, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
        if self._spyre_consts is not None:
            return self._spyre_consts
        v_heads = self.num_v_heads // self.tp_size
        k_heads = self.num_k_heads // self.tp_size
        head_v_dim = self.head_v_dim

        def host(t: torch.Tensor) -> torch.Tensor:
            return t.detach().to("cpu", torch.float32)

        # Large A_log can make -exp(A_log) exceed fp16; such a head forgets its state
        # within a step, which the fp16 minimum still does.
        A = (-torch.exp(host(self.A_log))).clamp(min=torch.finfo(dtype).min)
        dt_bias = host(self.dt_bias)
        E = torch.zeros(v_heads, k_heads)
        E[torch.arange(v_heads), torch.arange(v_heads) // (v_heads // k_heads)] = 1
        s_b, s_a = gate_selectors(v_heads, 1)
        s_bd, s_ad = gate_selectors(v_heads, head_v_dim)
        ones = torch.ones(self.chunk_size, self.chunk_size)
        consts = {
            "s_b": s_b,
            "s_a": s_a,
            "s_bd": s_bd,
            "s_ad": s_ad,
            # conv1d.weight is [conv_dim, 1, K]; the kernels read taps first.
            "conv_w": host(cast(torch.Tensor, self.conv1d.weight))[:, 0, :].t().contiguous(),
            "A_d": A[:, None].expand(v_heads, head_v_dim).contiguous(),
            "dt_bias_d": dt_bias[:, None].expand(v_heads, head_v_dim).contiguous(),
            "A": A,
            "dt_bias": dt_bias,
            "norm_w": host(self.norm.weight),
            "E": E,
            "tril": torch.tril(ones),
            "stril": torch.tril(ones, diagonal=-1),
            "striu": torch.triu(ones, diagonal=1),
            "eye": torch.eye(self.chunk_size),
        }
        dev = {k: convert(v.to(dtype), device=device) for k, v in consts.items()}
        dev["quadrants"] = tuple(
            convert(m.to(dtype), device=device) for m in inverse_quadrants(self.chunk_size)
        )
        self._spyre_consts = dev
        return dev

    def _pad_rows(
        self, qkvz_width: int, ba_width: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows that leave both states unchanged: zero q/k/v/z, a ``b`` the sigmoid maps
        to 0, and an ``a`` that with ``dt_bias`` the softplus maps to 0.

        Gathered in-graph next to the step's rows, so the kernels compile once per bucket
        and never copy a row range of a projection, whose width need not be stick-aligned.
        """
        staging = self._spyre_staging
        if staging is None or staging["qkvz"].shape[1] != qkvz_width:
            v_heads = self.num_v_heads // self.tp_size
            pad_ba = torch.full((self.chunk_size, ba_width), _PAD)
            pad_ba[:, v_heads:] -= self.dt_bias.detach().to("cpu", torch.float32)
            staging = {
                "qkvz": convert(
                    torch.zeros(self.chunk_size, qkvz_width, dtype=dtype), device=device
                ),
                "ba": convert(pad_ba.to(dtype), device=device),
            }
            self._spyre_staging = staging
        return staging["qkvz"], staging["ba"]

    def _out_staging(self, rows: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """``[rows + 1, Hv * V]``: the kernels write their rows here in-graph, and padded rows
        to the extra last one. Copied whole into the op's output once per step, so serving
        does no eager row-range copy, whose shape would change with every request."""
        staging = self._spyre_out
        if staging is None or staging.shape[0] != rows + 1:
            staging = torch.zeros(
                rows + 1, self.value_dim // self.tp_size, dtype=dtype, device=device
            )
            self._spyre_out = staging
        return staging

    def _flush_output(self, output: torch.Tensor) -> None:
        if self._spyre_out is not None and self._spyre_out.shape[0] == output.shape[0] + 1:
            output.copy_(self._spyre_out[: output.shape[0]])

    def _decode(
        self,
        qkvz: torch.Tensor,
        ba: torch.Tensor,
        bs: int,
        slots: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """The first ``bs`` rows of the projections are one decode token each."""
        padded = next(b for b in self.decode_buckets if b >= bs)
        device, dtype = qkvz.device, qkvz.dtype
        consts = self._consts(device, dtype)
        pad_qkvz, pad_ba = self._pad_rows(qkvz.shape[1], ba.shape[1], device, dtype)
        total = qkvz.shape[0]
        # Padded rows read the first pad row, write the scratch output row, and update
        # the null block, which no request reads.
        row_ids = convert(
            torch.cat([torch.arange(bs), torch.full((padded - bs,), total)]), device=device
        )
        host = torch.full((padded,), NULL_BLOCK_ID, dtype=torch.int64)
        host[:bs] = slots.to(torch.int64)
        _decode_compiled(
            qkvz,
            ba,
            pad_qkvz,
            pad_ba,
            row_ids,
            row_ids,
            self._out_staging(total, device, dtype),
            self.kv_cache[0],
            self.kv_cache[1],
            convert(host, device=device),
            consts["conv_w"],
            consts["A_d"],
            consts["dt_bias_d"],
            consts["norm_w"],
            consts["E"],
            consts["s_bd"],
            consts["s_ad"],
            self.key_dim // self.tp_size,
            self.head_k_dim,
            self.norm.eps,
            self.norm.activation,
        )

    def _prefill(
        self,
        qkvz: torch.Tensor,
        ba: torch.Tensor,
        start: int,
        end: int,
        slot: int,
        has_init: bool,
        output: torch.Tensor,
    ) -> None:
        device, dtype = qkvz.device, qkvz.dtype
        consts = self._consts(device, dtype)
        pad_qkvz, pad_ba = self._pad_rows(qkvz.shape[1], ba.shape[1], device, dtype)
        total = qkvz.shape[0]
        chunk, taps = self.chunk_size, self.conv_kernel_size - 1
        slot_dev = convert(torch.tensor([slot], dtype=torch.int64), device=device)
        for offset in range(start, end, chunk):
            n = min(chunk, end - offset)
            real = torch.arange(offset, offset + n)
            row_ids = torch.cat([real, total + torch.arange(n, chunk)])
            out_ids = torch.cat([real, torch.full((chunk - n,), total)])
            init = 1.0 if has_init or offset > start else 0.0
            _prefill_compiled(
                qkvz,
                ba,
                pad_qkvz,
                pad_ba,
                convert(row_ids, device=device),
                convert(out_ids, device=device),
                self._out_staging(total, device, dtype),
                self.kv_cache[0],
                self.kv_cache[1],
                slot_dev,
                convert(torch.tensor([init], dtype=dtype), device=device),
                convert(torch.arange(n, n + taps, dtype=torch.int64), device=device),
                consts["conv_w"],
                consts["A"],
                consts["dt_bias"],
                consts["norm_w"],
                consts["E"],
                consts["s_b"],
                consts["s_a"],
                consts["tril"],
                consts["stril"],
                consts["striu"],
                consts["eye"],
                consts["quadrants"],
                self.key_dim // self.tp_size,
                self.head_k_dim,
                self.norm.eps,
                self.norm.activation,
            )

    def warm_kernels(self, body_buckets: list[int]) -> None:
        """Compile the kernels at every shape serving can present, on the null block.

        A kernel's input is the whole padded projection, so each body bucket is its own
        shape: decode at every decode bucket that fits in it, prefill once. Writing only
        the null block leaves every request's state untouched.
        """
        device = self.kv_cache[0].device
        dtype = self.kv_cache[0].dtype
        null = torch.full((self.decode_buckets[-1],), NULL_BLOCK_ID, dtype=torch.int64)
        hidden = self.in_proj_qkvz.input_size
        for tokens in body_buckets:
            # Through the projections, like serving: the kernels guard on the device
            # layout of their inputs, which a host-built tensor of the same shape lacks.
            x = convert(torch.zeros(tokens, hidden, dtype=dtype), device=device)
            qkvz, _ = self.in_proj_qkvz(x)
            ba, _ = self.in_proj_ba(x)
            out = torch.empty(tokens, self.value_dim // self.tp_size, dtype=dtype, device=device)
            for bs in self.decode_buckets:
                if bs <= tokens:
                    self._decode(qkvz, ba, bs, null[:bs], out)
            self._prefill(qkvz, ba, 0, min(tokens, self.chunk_size), NULL_BLOCK_ID, False, out)
            self._flush_output(out)

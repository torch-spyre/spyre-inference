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

"""Gemma 4's text decoder (``SpyreGemma4ForCausalLM``, MoE layers) and its startup hooks.

The hooks (``force_text_backbone``, ``repair_head_dim_access``) run for every model, so this
module must not import the vision model; that lives in ``gemma4_mm.py``.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.models.gemma4 import (
    Gemma4DecoderLayer,
    Gemma4ForCausalLM,
    Gemma4Model,
    Gemma4Router,
    Gemma4SelfDecoderLayers,
)
from vllm.v1.core.kv_cache_planning import (
    _promote_local_kv_cache_specs,
    get_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

from spyre_inference.custom_ops.lazy_compile import CompileOutermost, maybe_compile
from spyre_inference.custom_ops.rms_norm import rms_norms_in_activation_dtype
from spyre_inference.custom_ops.utils import convert
from spyre_inference.models._prelaunch import disable_modalities
from spyre_inference.models._retype import retype
from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import nn
    from transformers import PretrainedConfig
    from vllm.config import VllmConfig
    from vllm.engine.arg_utils import EngineArgs

    from spyre_inference.v1.attention.fast_prefill import FastPrefillRows

logger = init_logger(__name__)

# Each "global" attribute vLLM's gemma-4 builder reads for full-attention layers,
# mapped to the per-layer attribute of the same role it is rebuilt from.
_GEMMA4_FULL_ATTENTION_ATTRS = {
    "global_head_dim": "head_dim",
    "num_global_key_value_heads": "num_key_value_heads",
}


def repair_head_dim_access(config: Any) -> None:
    """Let bare reads (config.head_dim, config.num_key_value_heads) return the
    sliding/global scalar, matching vLLM's sliding-layer path.

    transformers >=5.16 reclassifies gemma-4 as heterogeneous: the bare ``config.head_dim``
    read vLLM's gemma-4 builders do then raises ``AmbiguousGlobalPerLayerAttributeError``,
    and the ``global_*`` head/kv-head attributes vLLM needs are consumed into
    ``per_layer_config``. This restores the <=5.14 view in place.

    Idempotent and a no-op for any other config, because it runs from
    ``TorchSpyrePlatform.check_and_update_config`` rather than from ``hf_overrides``: the
    repair then also reaches a config the user overrode themselves. Nothing inside config
    creation needs it -- ``ModelConfig.get_head_size`` reads gemma-4's heterogeneous head
    dims through its own path -- so the platform hook is early enough.

    The ambiguous read lives in ``Gemma4TextConfig``, so a multimodal checkpoint's nested
    ``text_config`` needs it just as much as a text-only top-level config.
    """
    if getattr(config, "model_type", None) not in _GEMMA4_TEXT_MODEL_TYPES:
        return
    text_config = getattr(config, "text_config", config)
    for cfg in {id(config): config, id(text_config): text_config}.values():
        cfg.allow_global_per_layer_attribute_access = True
    per_layer = getattr(text_config, "per_layer_config", None)
    layer_types = getattr(text_config, "layer_types", None)
    if per_layer is not None and layer_types:
        full_idx = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
        for global_attr, src_attr in _GEMMA4_FULL_ATTENTION_ATTRS.items():
            if hasattr(text_config, global_attr) or not full_idx:
                continue
            values = {getattr(per_layer[i], src_attr) for i in full_idx}
            if len(values) == 1:
                setattr(text_config, global_attr, values.pop())


# Loads the decoder alone, without the multimodal wrapper. Applied by default to a
# checkpoint with no tower; the e2e tests pin it for vision checkpoints too.
GEMMA4_TEXT_BACKBONE_OVERRIDE = {"architectures": ["Gemma4ForCausalLM"]}


# gemma-4 config model_types this fix applies to. Excludes the other gemma4_* types
# (unified, dspark, mtp, audio, vision): they have their own vLLM builders and must
# not be forced onto the text backbone.
_GEMMA4_TEXT_MODEL_TYPES = {"gemma4", "gemma4_text"}


def is_multimodal_gemma4(hf_config: Any) -> bool:
    """True for a gemma-4 config carrying a vision tower. Audio is out of scope."""
    if getattr(hf_config, "model_type", None) not in _GEMMA4_TEXT_MODEL_TYPES:
        return False
    return getattr(hf_config, "vision_config", None) is not None


def force_text_backbone(engine_args: EngineArgs, hf_config: PretrainedConfig | None) -> None:
    """Default a gemma-4 checkpoint with no vision tower to its text-only backbone.

    Only a default: it is the same ``hf_overrides`` value ``GEMMA4_TEXT_BACKBONE_OVERRIDE``
    documents, so a user override of any shape replaces it wholesale (the head-dim repair
    they also need runs from the platform hook, not from here). A vision checkpoint keeps
    its real ``architectures`` -- forcing ``Gemma4ForCausalLM`` there would strip the tower
    -- with video and audio capped at 0 per prompt, while an audio-only one is rejected
    rather than silently reduced to text.
    """
    if engine_args.hf_overrides:
        return
    # Detect gemma-4 by config model_type, not the checkpoint name: derivatives such as
    # medgemma / translategemma carry a gemma4 config under an unrelated name.
    if getattr(hf_config, "model_type", None) not in _GEMMA4_TEXT_MODEL_TYPES:
        return
    has_audio = getattr(hf_config, "audio_config", None) is not None
    # A multimodal Gemma4Config reports the same model_type as a text checkpoint.
    if is_multimodal_gemma4(hf_config):
        disable_modalities(engine_args, ("video", "audio") if has_audio else ("video",), "gemma-4")
        return
    if has_audio:
        # Falling through would force the text-only backbone and silently drop the
        # tower, leaving a model that looks fine but ignores its audio inputs.
        raise NotImplementedError(
            "gemma-4 audio is not supported on Spyre, and this checkpoint has an audio "
            "tower but no vision tower. Use a text-only or vision checkpoint."
        )
    engine_args.hf_overrides = dict(GEMMA4_TEXT_BACKBONE_OVERRIDE)
    logger.info("gemma-4: loading text-only backbone Gemma4ForCausalLM.")


def _fold_gemma4_expert_scale(
    down_weight: torch.Tensor, experts: slice, scale: torch.Tensor
) -> torch.Tensor:
    """Fold Gemma's output scale into a chunk ``experts`` of the source down stack."""
    return down_weight * scale[experts].detach().to(down_weight.dtype).view(-1, 1, 1)


def configure_gemma4_moe_layers(layers: Iterable[nn.Module]) -> int:
    """Register Gemma-4's full-softmax, scaled GELU expert recipe; returns the count."""

    configured = 0
    for decoder in layers:
        experts = getattr(decoder, "experts", None)
        if experts is None:
            continue
        configure_spyre_moe_layer(
            experts.routed_experts,
            SpyreMoERecipe(
                activation="gelu_tanh",
                routing="full_softmax",
                prepare_down_weight=partial(
                    _fold_gemma4_expert_scale,
                    scale=cast(Gemma4Router, decoder.router).per_expert_scale,
                ),
                # At 1,024 tokens four experts per trip are slower than one (TP 4 shapes).
                expert_group=4,
                expert_group_tokens=(128, 512),
            ),
        )
        configured += 1
    if configured:
        logger.info("Spyre: configured %d Gemma-4 MoE layers.", configured)
    return configured


class _PerLayerRows(torch.Tensor):
    """PLE tensor whose ``[:, layer_idx, :]`` returns a row with its own storage, so all
    layers share one compiled block (a view's storage_offset is guarded per layer)."""

    __torch_function__ = torch._C._disabled_torch_function_impl  # ty: ignore[invalid-method-override]

    spyre_rows: tuple[torch.Tensor, ...]

    def __getitem__(self, index: Any) -> torch.Tensor:
        if (
            isinstance(index, tuple)
            and len(index) == 3
            and index[0] == index[2] == slice(None)
            and isinstance(index[1], int)
        ):
            return self.spyre_rows[index[1]]
        return torch.Tensor.__getitem__(self, index)


class SpyreGemma4SelfDecoderLayers(CompileOutermost, Gemma4SelfDecoderLayers):
    @maybe_compile(force=True)
    def get_per_layer_inputs(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        # The upstream mask needs a compiled region even outside decoder blocks.
        return super().get_per_layer_inputs(input_ids)

    @maybe_compile
    def split_per_layer_inputs(self, ple: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # One graph: L eager clones would cost L host launches per step.
        return tuple(ple[:, i, :].clone() for i in range(self.config.num_hidden_layers))

    @maybe_compile(force=True)
    def _spyre_project_per_layer_inputs(
        self, inputs_embeds: torch.Tensor, per_layer_inputs: torch.Tensor | None
    ) -> torch.Tensor:
        # Outside the block graphs this would run eagerly, and under TP the projection's
        # gather_output then takes SpyreCommunicator's eager list-form all_gather, which
        # costs more than the rest of a decode step. Compiled, it lowers to
        # spyre::all_gather_async alongside the scale, norm and combine.
        return cast(torch.Tensor, super().project_per_layer_inputs(inputs_embeds, per_layer_inputs))

    def project_per_layer_inputs(self, inputs_embeds, per_layer_inputs):
        ple = self._spyre_project_per_layer_inputs(inputs_embeds, per_layer_inputs)
        rows = ple.as_subclass(_PerLayerRows)
        rows.spyre_rows = self.split_per_layer_inputs(ple)
        return rows


def _fused_ffn_forward(
    self: Gemma4DecoderLayer,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    per_layer_input: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Upstream's forward with the dense-MLP and MoE outputs reduced together: each feeds its own
    # RMSNorm, so they cannot be summed first, but one all-reduce of the two stacked replaces two.
    residual = hidden_states
    hidden_states = self.input_layernorm(residual)
    hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states, **kwargs)
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = hidden_states + residual
    residual = hidden_states

    assert self.post_feedforward_layernorm_1 is not None
    assert self.pre_feedforward_layernorm_2 is not None
    assert self.router is not None
    assert self.experts is not None
    assert self.post_feedforward_layernorm_2 is not None
    mlp_out = self.mlp(self.pre_feedforward_layernorm(hidden_states))
    router_logits = self.router(residual)
    moe_out = self.experts(self.pre_feedforward_layernorm_2(residual), router_logits)
    mlp_out, moe_out = tensor_model_parallel_all_reduce(torch.stack((mlp_out, moe_out))).unbind(0)
    hidden_states = self.post_feedforward_layernorm_1(mlp_out) + self.post_feedforward_layernorm_2(
        moe_out
    )

    hidden_states = self.post_feedforward_layernorm(hidden_states)
    hidden_states = hidden_states + residual
    if per_layer_input is not None and self.per_layer_input_gate is not None:
        assert self.per_layer_projection is not None
        assert self.post_per_layer_input_norm is not None
        gate = torch.nn.functional.gelu(
            self.per_layer_input_gate(hidden_states), approximate="tanh"
        )
        contribution = self.per_layer_projection(gate * per_layer_input)
        hidden_states = hidden_states + self.post_per_layer_input_norm(contribution)
    return hidden_states * self.layer_scalar, None  # ty: ignore[invalid-return-type]


def fuse_gemma4_ffn_allreduce(layers: Iterable[nn.Module]) -> int:
    fused = 0
    for decoder in layers:
        if not isinstance(decoder, Gemma4DecoderLayer) or decoder.experts is None:
            continue
        decoder.mlp.down_proj.reduce_results = False
        decoder.experts.moe_config.skip_final_all_reduce = True
        decoder.forward = _fused_ffn_forward.__get__(decoder)  # ty: ignore[invalid-assignment]
        fused += 1
    return fused


class _GatheredLayerRows:
    """The cross-decoder's PLE rows, read as ``per_layer_inputs[:, layer_idx, :]``."""

    def __init__(self, rows: dict[int, torch.Tensor]) -> None:
        self.rows = rows

    def __getitem__(self, index: tuple[slice, int, slice]) -> torch.Tensor:
        return self.rows[index[1]]


def _row_index(indices: torch.Tensor, device: torch.device) -> torch.Tensor:
    # Fresh, so no stride-0 index guards the compiled gather on a layout serving never has.
    index = torch.empty(indices.numel(), dtype=torch.int32, device=device)
    index.copy_(indices.to(torch.int32))
    return index


class SpyreGemma4Model(CompileOutermost, Gemma4Model):
    """YOCO fast prefill returning only the logits rows; the model wrapper remaps them."""

    def drop_fast_prefill_buffers(self) -> None:
        # Upstream's eager-gather buffers, sized to the token budget.
        self.positions = self.hidden_states = self.per_layer_inputs = None

    @maybe_compile
    def gather_rows(
        self, hidden_states: torch.Tensor, indices: torch.Tensor, *ple_rows: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        return tuple(torch.index_select(t, 0, indices) for t in (hidden_states, *ple_rows))

    def _fast_prefill_rows(self) -> FastPrefillRows | None:
        cross_layers = self.cross_decoder.decoder_layers
        attn_metadata = get_forward_context().attn_metadata
        if not cross_layers or not isinstance(attn_metadata, dict):
            return None
        metadata = attn_metadata.get(cross_layers[-1].self_attn.attn.layer_name)
        return getattr(metadata, "fast_prefill_rows", None)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not self.fast_prefill_enabled:
            # Spyre rejects PP, so this is always the hidden states.
            return cast(
                torch.Tensor,
                super().forward(
                    input_ids,
                    positions,
                    intermediate_tensors,
                    inputs_embeds,
                    per_layer_inputs=per_layer_inputs,
                    **kwargs,
                ),
            )
        hidden_states, per_layer_inputs = self.self_decoder(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            **kwargs,
        )
        rows = self._fast_prefill_rows()
        if rows is None:
            hidden_states = self.cross_decoder(positions, hidden_states, per_layer_inputs, **kwargs)
            return self.norm(hidden_states)

        start = self.cross_decoder.layer_idx_start
        layers = range(start, start + len(self.cross_decoder.decoder_layers))
        ple_rows = (
            tuple(per_layer_inputs.spyre_rows[i] for i in layers)
            if per_layer_inputs is not None
            else ()
        )
        index = _row_index(rows.indices, hidden_states.device)
        hidden_states, *gathered_ple = self.gather_rows(hidden_states, index, *ple_rows)
        if ple_rows:
            per_layer_inputs = cast(
                torch.Tensor, _GatheredLayerRows(dict(zip(layers, gathered_ple)))
            )
        positions = convert(rows.positions, device=positions.device, dtype=positions.dtype)
        hidden_states = self.cross_decoder(positions, hidden_states, per_layer_inputs, **kwargs)
        hidden_states = self.norm(hidden_states)
        hidden_states.spyre_logits_rows = rows
        return hidden_states


class SpyreGemma4ForCausalLM(Gemma4ForCausalLM):
    """Gemma-4 on Spyre with Spyre MoE expert dispatch.

    Declares model-owned KV cache grouping (``SupportsKVCacheGrouping``). For a DFlash
    speculative config every local-attention layer is planned as full attention and the model
    yields exactly one group: Spyre's DFlash draft store writes every draft layer's context K/V
    with group 0's slot mapping, so more than one group would overwrite target KV. This mirrors
    main's deleted override in 0.35 terms — full retention for local layers, and the hybrid
    manager's savings silently nullified for this config — with a ``ValueError`` backstop when
    the local specs do not unify. When per-layer group mappings land (the hybrid-KV series), the
    DFlash path can plan groups honestly again. Non-DFlash configs defer to upstream grouping.
    """

    @classmethod
    def get_kv_cache_groups(
        cls,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        speculative = vllm_config.speculative_config
        if speculative is None or speculative.method != "dflash":
            return get_kv_cache_groups(vllm_config, layer_configs)
        # Main shipped the same semantics: local specs allocated as full attention, one group.
        # The promotion helper is what upstream uses for the manager-off path; the dflash path
        # reuses it silently so HMA-on neither breaks the single-group invariant nor logs a
        # misleading "hybrid manager is disabled" warning for a manager the user enabled.
        try:
            promoted = _promote_local_kv_cache_specs(layer_configs)
        except ValueError:
            raise ValueError("Gemma 4 DFlash requires one full-allocation KV cache group") from None
        if not all(issubclass(lc.manager_cls, FullAttentionManager) for lc in promoted.values()):
            raise ValueError("Gemma 4 DFlash requires one full-allocation KV cache group")
        return [KVCacheGroup.from_layers(promoted)]

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # Measured as close to an fp32 reference with 2-byte norms, which shorten start-up.
        with rms_norms_in_activation_dtype():
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        if vllm_config.cache_config.kv_sharing_fast_prefill:
            model = retype(self.model, SpyreGemma4Model)
            model.drop_fast_prefill_buffers()
            # Retyped, so CompileOutermost.__init__ never ran for it.
            model.arm_outer_compile()
        decoder = self.model.self_decoder
        if decoder.embed_tokens_per_layer is not None:
            retype(decoder, SpyreGemma4SelfDecoderLayers).arm_outer_compile()
        # Without the recipe the experts run upstream's path, which is wrong on Spyre.
        # Either flag enables the MoE block, as in upstream's Gemma4DecoderLayer.
        is_moe_checkpoint = getattr(self.config, "enable_moe_block", False) or getattr(
            self.config, "use_second_mlp_block", False
        )
        if not configure_gemma4_moe_layers(self.model.layers) and is_moe_checkpoint:
            raise RuntimeError(
                "gemma-4 MoE checkpoint, but no decoder layer exposes `experts`: vLLM has "
                "moved them; update configure_gemma4_moe_layers."
            )
        if vllm_config.parallel_config.tensor_parallel_size > 1:
            fuse_gemma4_ffn_allreduce(self.model.layers)

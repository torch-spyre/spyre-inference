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

"""Gemma 4's vision model: the encoder compiled per token budget (math from hf-adapters#495).

The text decoder and the startup hooks are in ``gemma4.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gemma4 import modeling_gemma4
from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration
from vllm.model_executor.models.utils import scatter_output_slices
from vllm.v1.worker.encoder_cudagraph_defs import ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG

from spyre_inference import envs
from spyre_inference.custom_ops.head_pad import pad_input_end, pad_output_end
from spyre_inference.custom_ops.utils import convert
from spyre_inference.models._vision_encoder import (
    MASK_MIN,
    SEGMENT_ITEMS,
    GatherTable,
    SpyreVisionEncoderMixin,
    VisionBuffer,
    VisionEncodeState,
    offset_major,
    one_hot_segments,
    segment_buffer,
    segment_mask,
    unbind_items,
)
from spyre_inference.multimodal.utils import (
    STICK,
    align_up,
    linear_weight,
    padded_sdpa,
    rope_perm_matrix,
    rope_rotate_matmul,
)
from spyre_inference.v1.worker import compile_guard

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_NOT_PADDED = (
    "Gemma 4 vision weights are not padded for this head dim; "
    "`process_weights_after_loading` pads them and has to precede the first forward."
)

_LAYER_NORMS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)


def _as_plain_linear(layer: nn.Module) -> nn.Linear:
    """Bounce a vLLM linear layer into a plain `nn.Linear`.

    vLLM's `recursive_replace_linear` makes `Gemma4ClippableLinear.linear` a
    `SpyreReplicatedLinear` whose weight is stored transposed (`[in, out]`); the padding
    helpers assume nn.Linear's `[out, in]`, and `F.linear` lowers fine for these
    projections.

    This discards the layer's `quant_method`, hence the guard: a quantized tower must
    fail rather than be silently dequantized.
    """
    if isinstance(layer, nn.Linear):
        return layer
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    quant_method = getattr(layer, "quant_method", None)
    if quant_method is not None and not isinstance(quant_method, UnquantizedLinearMethod):
        raise NotImplementedError(
            "Gemma 4 vision head-dim padding cannot preserve the quantization method "
            f"on {type(layer).__name__} ({type(quant_method).__name__}); it rebuilds "
            "the projection as a plain nn.Linear. Run the vision tower unquantized."
        )
    # [in, out] once vLLM's Spyre OOT method has run. cast: `nn.Module.weight` is
    # `Tensor | Module` generically; this layer's is always a real Tensor.
    weight_t = convert(cast(torch.Tensor, layer.weight).detach(), device="cpu")
    in_features, out_features = weight_t.shape
    plain = nn.Linear(in_features, out_features, bias=layer.bias is not None)
    plain.weight = nn.Parameter(weight_t.t().contiguous(), requires_grad=False)
    if layer.bias is not None:
        bias = convert(cast(torch.Tensor, layer.bias).detach(), device="cpu")
        plain.bias = nn.Parameter(bias.clone(), requires_grad=False)
    return plain


def _assert_clipping_preserves_zero(proj, name: str) -> None:
    """A clipped projection's output range must contain zero when we pad its heads.

    Padding relies on the padded lanes being exactly zero: `_padded_rms_norm` rescales
    the variance on that basis and the zero columns of `o_proj`/`down_proj` ignore them.
    A clamp range excluding zero would map those lanes to a nonzero bound, invalidating
    both while still returning plausible numbers.
    """
    if not getattr(proj, "use_clipped_linears", False):
        return
    lo = convert(proj.output_min, device="cpu")
    hi = convert(proj.output_max, device="cpu")
    if not bool(torch.all((lo <= 0) & (hi >= 0)).item()):
        raise NotImplementedError(
            f"{name}: output clipping must include zero when the head dim is padded, "
            f"or padded channels stop being zero before RMSNorm. Got "
            f"output_min={lo.tolist()}, output_max={hi.tolist()}."
        )


def _two_axis_layout(x: torch.Tensor, padded_head_dim: int, fill: float = 0.0) -> torch.Tensor:
    """``[..., D]`` in stock's ``[X0, X1, Y0, Y1]`` quarters -> ``[X0, Y0, fill | X1, Y1, fill]``.

    Gemma 4 vision rotates each axis with its own ``rotate_half``; with each axis's halves in
    opposite halves of the padded head, one first-half/second-half swap serves both axes.
    """
    x0, x1, y0, y1 = x.split(x.shape[-1] // 4, dim=-1)
    pad = x.new_full((*x.shape[:-1], padded_head_dim // 2 - 2 * x0.shape[-1]), fill)
    return torch.cat([x0, y0, pad, x1, y1, pad], dim=-1)


def _rebuilt_linear(weight: torch.Tensor, bias: torch.Tensor | None) -> nn.Linear:
    linear = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    linear.weight = nn.Parameter(weight, requires_grad=False)
    if bias is not None:
        linear.bias = nn.Parameter(bias, requires_grad=False)
    return linear


def _pad_qk_linear(proj, num_heads: int, orig_head_dim: int, padded_head_dim: int) -> nn.Linear:
    """Pad and reorder two-axis RoPE channels into one matrix-RoPE layout."""
    linear = proj.linear
    weight = convert(linear.weight.detach(), device="cpu").view(num_heads, orig_head_dim, -1)
    weight = _two_axis_layout(weight.transpose(1, 2), padded_head_dim).transpose(1, 2)
    bias = None
    if linear.bias is not None:
        bias = convert(linear.bias.detach(), device="cpu").view(num_heads, orig_head_dim)
        bias = _two_axis_layout(bias, padded_head_dim).reshape(-1)
    return _rebuilt_linear(weight.reshape(num_heads * padded_head_dim, -1), bias)


def _pad_proj_output_simple(
    proj: nn.Linear, n_heads: int, orig_head_dim: int, padded_head_dim: int
) -> nn.Linear:
    """End-pad each head of a [n_heads*head_dim, hidden] output projection (V)."""
    pad = (n_heads, orig_head_dim, padded_head_dim)
    weight = pad_output_end(convert(proj.weight.detach(), device="cpu"), *pad)
    bias = None
    if proj.bias is not None:
        bias = pad_output_end(convert(proj.bias.detach(), device="cpu"), *pad)
    return _rebuilt_linear(weight, bias)


def _pad_proj_input_simple(
    proj: nn.Linear, n_heads: int, orig_head_dim: int, padded_head_dim: int
) -> nn.Linear:
    """End-pad each head along the input dim of an O-style projection."""
    weight = convert(proj.weight.detach(), device="cpu")
    weight = pad_input_end(weight, n_heads, orig_head_dim, padded_head_dim)
    bias = None
    if proj.bias is not None:
        bias = convert(proj.bias.detach(), device="cpu").clone()
    return _rebuilt_linear(weight, bias)


def _pad_norm_weight(norm, padded_head_dim: int) -> nn.Parameter:
    weight = convert(norm.weight.detach(), device="cpu")
    return nn.Parameter(_two_axis_layout(weight, padded_head_dim, fill=1.0), requires_grad=False)


def _padded_rms_norm(
    hidden_states: torch.Tensor, weight, eps: float, orig_head_dim: int | None
) -> torch.Tensor:
    """RMSNorm with the denominator scaled back to ``orig_head_dim``, so the zero padding
    lanes do not deflate the variance. ``None`` means the input is not padded.

    Kept in the storage dtype rather than promoted to fp32 like the hf-adapters
    reference: an fp32 round trip changes the stick tiling of the result, and the eager
    elementwise op that follows then fails to lower at all (mixed-EA broadcast). Measured
    on device with the input held identical, this norm is exact to 2-byte rounding --
    cosine 1.00002 against an fp32 host reference, per-op relative error 5e-3 -- so the
    2-byte variance is not what costs this tower accuracy.
    """
    dtype = hidden_states.dtype
    variance = (hidden_states * hidden_states).mean(-1, keepdim=True)
    if orig_head_dim is not None and orig_head_dim != hidden_states.shape[-1]:
        variance = variance * (hidden_states.shape[-1] / orig_head_dim)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    if weight is not None:
        # fp32 weights (transformers builds them at the default dtype), so an unguarded
        # multiply promotes the activation.
        hidden_states = hidden_states * weight.to(dtype)
    return hidden_states


def _fp32_inv_freq(rotary_emb, config) -> tuple[torch.Tensor, float]:
    """Rope frequencies in fp32 plus the initializer's attention scaling, recomputed rather
    than read off the module buffer.

    `model.to(...)` downcasts `inv_freq` to the model dtype, and these frequencies span
    1.0 down to ~1e-4 -- the angle is `position * inv_freq`, so the relative error a
    16-bit buffer carries is amplified by the position. Upcasting it back cannot recover
    the lost bits.

    The initializer is resolved off the rotary module before the global registry:
    transformers renames this tower's rope type from `default` to `axial` after 5.16.1, and
    the axial initializer is a class-local staticmethod absent from `ROPE_INIT_FUNCTIONS`.
    """
    params = getattr(config, "rope_parameters", None) or {}
    rope_type = params.get("rope_type", "default")
    init_fn = getattr(rotary_emb, f"compute_{rope_type}_rope_parameters", None)
    if init_fn is None:
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        init_fn = ROPE_INIT_FUNCTIONS[rope_type]
    inv_freq, attention_scaling = init_fn(config)
    return inv_freq.float(), float(attention_scaling)


def _padded_head_dim(orig_head_dim: int) -> int:
    """Pad to two sticks, not one: rope rotates each half independently, so both
    halves have to be stick-aligned."""
    return align_up(orig_head_dim, 2 * STICK)


def _pad_mlp(layer, orig_intermediate: int, padded_intermediate: int) -> None:
    """Zero-extend the MLP's intermediate width onto the stick, once per layer.

    Gate/up gain zero output rows and down matching zero input columns, so the padding
    cannot change the result.
    """
    if padded_intermediate == orig_intermediate:
        return
    if getattr(layer.mlp, "_spyre_padded_intermediate", None) == padded_intermediate:
        return
    mlp = layer.mlp
    for _name in ("gate_proj", "up_proj", "down_proj"):
        _assert_clipping_preserves_zero(getattr(mlp, _name), f"vision mlp {_name}")

    device = mlp.gate_proj.linear.weight.device
    for name in ("gate_proj", "up_proj"):
        proj = getattr(mlp, name)
        proj.linear = _pad_proj_output_simple(
            _as_plain_linear(proj.linear), 1, orig_intermediate, padded_intermediate
        ).to(device)
    mlp.down_proj.linear = _pad_proj_input_simple(
        _as_plain_linear(mlp.down_proj.linear), 1, orig_intermediate, padded_intermediate
    ).to(device)
    mlp._spyre_padded_intermediate = padded_intermediate


def _prepare_attention(attn, num_heads: int, orig_head_dim: int, padded_head_dim: int) -> None:
    """Pad one `Gemma4VisionAttention`'s projections/norms to `padded_head_dim`, once."""
    if getattr(attn, "_spyre_padded_head_dim", None) == padded_head_dim:
        return
    if attn.v_norm.with_scale:
        raise NotImplementedError(
            "Scaled Gemma 4 vision V normalization is not supported on Spyre."
        )
    for _name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        _assert_clipping_preserves_zero(getattr(attn, _name), f"vision attention {_name}")

    # Padding composed on a Spyre-resident weight lowers silently wrong, so the helpers
    # pad on the host and every result is moved back.
    device = attn.q_norm.weight.device
    attn.q_proj.linear = _as_plain_linear(attn.q_proj.linear)
    attn.k_proj.linear = _as_plain_linear(attn.k_proj.linear)
    attn.v_proj.linear = _as_plain_linear(attn.v_proj.linear)
    attn.o_proj.linear = _as_plain_linear(attn.o_proj.linear)
    attn.q_proj.linear = _pad_qk_linear(attn.q_proj, num_heads, orig_head_dim, padded_head_dim).to(
        device
    )
    attn.k_proj.linear = _pad_qk_linear(attn.k_proj, num_heads, orig_head_dim, padded_head_dim).to(
        device
    )
    attn.v_proj.linear = _pad_proj_output_simple(
        attn.v_proj.linear, num_heads, orig_head_dim, padded_head_dim
    ).to(device)
    attn.o_proj.linear = _pad_proj_input_simple(
        attn.o_proj.linear, num_heads, orig_head_dim, padded_head_dim
    ).to(device)
    attn.q_norm.weight = nn.Parameter(
        _pad_norm_weight(attn.q_norm, padded_head_dim).to(device),
        requires_grad=False,
    )
    attn.k_norm.weight = nn.Parameter(
        _pad_norm_weight(attn.k_norm, padded_head_dim).to(device),
        requires_grad=False,
    )
    attn._spyre_padded_head_dim = padded_head_dim


class SpyreGemma4VisionAttention(modeling_gemma4.Gemma4VisionAttention):
    """Padded rope + `padded_sdpa` over the head dim `_prepare_attention` padded to."""

    spyre_rope_swap: torch.Tensor

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        weight = self.q_proj.linear.weight
        self.register_buffer(
            "spyre_rope_swap",
            rope_perm_matrix("half", _padded_head_dim(self.head_dim), weight.device, weight.dtype),
            persistent=False,
        )

    def forward(  # ty: ignore[invalid-method-override]
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        del position_ids, kwargs
        cos, sin = position_embeddings
        bsz, seq_len, _ = hidden_states.shape
        num_heads = self.config.num_attention_heads
        orig_head_dim = self.head_dim
        padded_head_dim = _padded_head_dim(orig_head_dim)
        if getattr(self, "_spyre_padded_head_dim", None) != padded_head_dim:
            raise RuntimeError(_NOT_PADDED)

        # Rope at [B, L, H, D], then transpose to [B, H, L, D] for SDPA.
        q = self.q_proj(hidden_states).view(bsz, seq_len, num_heads, padded_head_dim)
        q = _padded_rms_norm(q, self.q_norm.weight, self.q_norm.eps, orig_head_dim)
        q = rope_rotate_matmul(q, cos, sin, self.spyre_rope_swap).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, num_heads, padded_head_dim)
        k = _padded_rms_norm(k, self.k_norm.weight, self.k_norm.eps, orig_head_dim)
        k = rope_rotate_matmul(k, cos, sin, self.spyre_rope_swap).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, num_heads, padded_head_dim)
        v = _padded_rms_norm(v, None, self.v_norm.eps, orig_head_dim).transpose(1, 2)

        attn_out = padded_sdpa(q, k, v, attention_mask, scale=float(self.scaling))
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        return self.o_proj(attn_out), None


class SpyreGemma4RMSNorm(modeling_gemma4.Gemma4RMSNorm):
    """``Gemma4RMSNorm`` without fp32 promotion, and with ``rsqrt`` instead of
    ``pow(x, -0.5)``, which has no lowering here. (Unlike ``SpyreGemmaRMSNorm``, which keeps
    upstream's fp32 path by compiling it; see ``_padded_rms_norm`` for why this tower cannot.)

    ``forward`` is the override point, not ``_norm``: stock casts to fp32 in both, and both
    casts have to go.
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weight = self.weight if self.with_scale else None
        return _padded_rms_norm(hidden_states, weight, self.eps, orig_head_dim=None)


def gemma4_rope_tables(
    inv_freq: torch.Tensor, size: int, padded_head_dim: int, attention_scaling: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """`[2, size, D]` cos and signed-sin per axis; patch (x, y) sums rows [0, x], [1, y].

    Built in stock's head layout and mapped with `_two_axis_layout`, as the projections are:
    each axis's angle fills both of its quarters, with `rotate_half`'s sign flip baked into
    `sin`. Padding lanes are 1 in axis 0's cos and 0 elsewhere, so the summed rows rotate
    them by identity.

    `attention_scaling` (stock applies it to the whole table) scales the real lanes only.
    """
    angles = torch.arange(size, dtype=torch.float32)[:, None] * inv_freq.float()
    c = angles.cos() * attention_scaling
    s = angles.sin() * attention_scaling
    z = torch.zeros_like(c)
    d = padded_head_dim
    cos = torch.stack(
        [
            _two_axis_layout(torch.cat([c, c, z, z], dim=-1), d, fill=1.0),
            _two_axis_layout(torch.cat([z, z, c, c], dim=-1), d),
        ]
    )
    sin = torch.stack(
        [
            _two_axis_layout(torch.cat([-s, s, z, z], dim=-1), d),
            _two_axis_layout(torch.cat([z, z, -s, s], dim=-1), d),
        ]
    )
    return cos, sin


# --- Row-tiled encoder (SPYRE_VISION_ROW_TILE) ---
# Every op of an encoder layer but attention's softmax(q k^T) v acts on each patch row alone,
# so those parts compile once at a fixed row tile and serve every budget; only the attention
# core (global over the budget's patches) compiles per budget. Activations stay as a list of
# separate [1, T, H] tiles, never device views at an offset.


class _TilePre(nn.Module):
    """input_layernorm, q/k/v projections, q/k/v norms and RoPE over one row tile."""

    input_layernorm: nn.Module
    self_attn: Any

    def __init__(self, layer: Any) -> None:
        super().__init__()
        self.input_layernorm = layer.input_layernorm
        self.self_attn = layer.self_attn

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        attn = self.self_attn
        num_heads = attn.config.num_attention_heads
        orig, padded = attn.head_dim, _padded_head_dim(attn.head_dim)
        b, t, _ = x.shape
        h = self.input_layernorm(x)
        q = attn.q_proj(h).view(b, t, num_heads, padded)
        q = _padded_rms_norm(q, attn.q_norm.weight, attn.q_norm.eps, orig)
        q = rope_rotate_matmul(q, cos, sin, attn.spyre_rope_swap).transpose(1, 2).contiguous()
        k = attn.k_proj(h).view(b, t, num_heads, padded)
        k = _padded_rms_norm(k, attn.k_norm.weight, attn.k_norm.eps, orig)
        k = rope_rotate_matmul(k, cos, sin, attn.spyre_rope_swap).transpose(1, 2).contiguous()
        v = attn.v_proj(h).view(b, t, num_heads, padded)
        v = _padded_rms_norm(v, None, attn.v_norm.eps, orig).transpose(1, 2).contiguous()
        return q, k, v


class _TilePost(nn.Module):
    """o_proj, post-attention norm + residual, MLP with its norms + residual, one row tile."""

    o_proj: nn.Module
    post_attention_layernorm: nn.Module
    pre_feedforward_layernorm: nn.Module
    mlp: nn.Module
    post_feedforward_layernorm: nn.Module

    def __init__(self, layer: Any) -> None:
        super().__init__()
        self.o_proj = layer.self_attn.o_proj
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.pre_feedforward_layernorm = layer.pre_feedforward_layernorm
        self.mlp = layer.mlp
        self.post_feedforward_layernorm = layer.post_feedforward_layernorm

    def forward(self, x: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        x = x + self.post_attention_layernorm(self.o_proj(attn_out))
        h = self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))
        return x + h


def _tile_kv(ks: list[torch.Tensor], vs: list[torch.Tensor]):
    """All row tiles' keys and values as one ``[1, heads, P, D]`` pair (per budget)."""
    return torch.cat(ks, dim=2), torch.cat(vs, dim=2)


class _TileAttention:
    """Attention for one query tile against every patch of the budget (per budget).

    The additive mask rows come from the one-hot segments, as ``segment_mask`` builds them.
    """

    def __init__(self, scale: float) -> None:
        self.scale = scale

    def __call__(self, q, k, v, seg_q, seg_all):
        mask = (1.0 - torch.matmul(seg_q.to(q.dtype), seg_all.to(q.dtype).t())) * MASK_MIN
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None], scale=self.scale)
        return out.transpose(1, 2).reshape(1, q.shape[2], -1)


# Not a module, so the model's move to the card leaves it on the host.
@dataclass
class _VisionTail:
    scale: float
    std_bias: torch.Tensor | None
    std_scale: torch.Tensor | None
    eps: float
    weight: torch.Tensor  # embed_vision's projection, [out, in]
    dtype: torch.dtype


def _images(mm_kwargs: dict[str, Any]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    pixel_values = mm_kwargs.get("pixel_values")
    if pixel_values is None:
        return []
    positions = mm_kwargs["pixel_position_ids"]
    return list(zip(unbind_items(pixel_values), unbind_items(positions), strict=True))


class SpyreGemma4ForConditionalGeneration(SpyreVisionEncoderMixin, Gemma4ForConditionalGeneration):
    vision_max_items_per_call = SEGMENT_ITEMS
    # Upstream would cap items per call at largest // smallest budget: 1 with the range below.
    vision_items_limited_by_tokens = True
    vision_blocks_per_step = 10

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # Transformers builds the tower at vision_config.dtype (bf16), and bf16 + fp16 in a graph
        # promotes to an fp32 convert Spyre cannot lay out; loading converts the checkpoint.
        model_config = vllm_config.model_config
        model_config.hf_config.vision_config.dtype = model_config.dtype
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # Upstream allocates the PLE cache (E2B/E4B) on the host as a plain attribute, which
        # does not follow the model to Spyre; a buffer does.
        ple = getattr(self, "per_layer_embeddings", None)
        if ple is not None:
            del self.per_layer_embeddings
            self.register_buffer("per_layer_embeddings", ple, persistent=False)
        self._init_spyre_vision()

    def _init_spyre_vision(self) -> None:
        vision_config = self.config.vision_config
        self._pool = vision_config.pooling_kernel_size
        self.patches_per_token = self._pool**2
        self.out_hidden_size = self.config.text_config.hidden_size
        self._patch_width = align_up(3 * vision_config.patch_size**2)
        self.vision_buffers = {
            "patches": VisionBuffer(self._patch_width),
            "segments": segment_buffer(),
            "pos_x": VisionBuffer(None, pad=0, dtype=torch.int64),
            "pos_y": VisionBuffer(None, pad=0, dtype=torch.int64),
        }

        # With image and video limits of 0, upstream leaves a placeholder instead of the tower.
        if not isinstance(self.vision_tower, modeling_gemma4.Gemma4VisionModel):
            return
        if vision_config.num_key_value_heads != vision_config.num_attention_heads:
            raise NotImplementedError(
                "Gemma 4 vision GQA is not supported on Spyre; num_key_value_heads "
                "must equal num_attention_heads."
            )
        for layer in self.vision_tower.encoder.layers:
            stock = layer.self_attn
            attn = SpyreGemma4VisionAttention(vision_config, stock.layer_idx)
            # Upstream has already replaced these with vLLM linears; keep them.
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(attn, name, getattr(stock, name))
            layer.self_attn = attn
            for name in _LAYER_NORMS:
                norm = SpyreGemma4RMSNorm(vision_config.hidden_size, eps=vision_config.rms_norm_eps)
                setattr(layer, name, norm)

    def process_weights_after_loading(self) -> None:
        """Rebuild the vision weights in place, in the graphs' layouts, on the host."""
        tower = self.vision_tower
        if not isinstance(tower, modeling_gemma4.Gemma4VisionModel):
            return
        config = tower.config
        padded = _padded_head_dim(config.head_dim)
        for layer in tower.encoder.layers[: config.num_hidden_layers]:
            _prepare_attention(layer.self_attn, config.num_attention_heads, config.head_dim, padded)
            _pad_mlp(layer, config.intermediate_size, align_up(config.intermediate_size))

        embedder = tower.patch_embedder
        weight = linear_weight(embedder.input_proj).float()
        # Not the tower's dtype: see __init__.
        dtype = cast(torch.dtype, self.model_dtype)
        weight_t = F.pad(weight, (0, self._patch_width - weight.shape[1])).t().contiguous()
        # A plain holder: nothing runs the linear, so no second copy of it goes to the card.
        embedder.input_proj = nn.Module()
        embedder.input_proj.weight = nn.Parameter(weight_t.to(dtype), requires_grad=False)

        # One row per coordinate and axis: [position embedding | cos | sin].
        table = cast(torch.Tensor, embedder.position_embedding_table).detach()
        table = convert(table, device="cpu").float()
        inv_freq, attention_scaling = _fp32_inv_freq(tower.encoder.rotary_emb, config)
        cos, sin = gemma4_rope_tables(inv_freq, table.shape[1], padded, attention_scaling)
        rows = torch.cat([table, cos, sin], dim=-1).to(dtype)
        self.spyre_vision_x = GatherTable(rows[0].contiguous())
        self.spyre_vision_y = GatherTable(rows[1].contiguous())
        del embedder.position_embedding_table

        standardize = getattr(config, "standardize", False)
        assert self.embed_vision is not None, "a vision tower always has its embedder"
        projection = self.embed_vision.embedding_projection
        self._spyre_vision_tail = _VisionTail(
            # vision_project sums the k*k patches; the pooler averages and scales them.
            scale=tower.pooler.root_hidden_size / self.patches_per_token,
            std_bias=convert(tower.std_bias, device="cpu").float() if standardize else None,
            std_scale=convert(tower.std_scale, device="cpu").float() if standardize else None,
            eps=self.embed_vision.eps,
            weight=convert(linear_weight(projection), device="cpu").float(),
            dtype=dtype,
        )
        # Only upstream's eager image and video paths ran it; the tail above replaces it.
        self.embed_vision = None

    def embed_multimodal(self, **kwargs: object) -> Any:
        if "pixel_values_videos" in kwargs:
            raise NotImplementedError(
                "Gemma 4 video input is not supported on Spyre; send the frames as images."
            )
        return super().embed_multimodal(**kwargs)

    @property
    def vision_pack_tokens(self) -> int:
        return self.max_tokens_per_item

    def get_encoder_cudagraph_budget_range(self, vllm_config: VllmConfig) -> tuple[int, int]:
        # One budget, the largest item's (320 at the default 280): every budget is another encoder
        # compile at warmup, while padding a smaller image up to it costs little when serving.
        # encoder_cudagraph_token_budgets lists more.
        _, largest = super().get_encoder_cudagraph_budget_range(vllm_config)
        return largest, largest

    def postprocess_encoder_output(
        self,
        outputs: dict[str, torch.Tensor],
        indices: list[int],
        per_item_out_tokens: list[int],
        dest: dict[int, torch.Tensor] | list[torch.Tensor | None],
        clone: bool = False,
        batch_mm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """The tail in fp32 on the host, as upstream: its scale can overflow fp16."""
        num_tokens = sum(per_item_out_tokens[i] for i in indices)
        tail = self._spyre_vision_tail
        x = outputs["default"][:num_tokens].float() * tail.scale
        if tail.std_bias is not None and tail.std_scale is not None:
            x = (x - tail.std_bias) * tail.std_scale
        # embed_vision: a weightless RMSNorm, then the projection.
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + tail.eps)
        tokens = (x @ tail.weight.t()).to(tail.dtype)
        scatter_output_slices(tokens, indices, per_item_out_tokens, dest, clone)

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        # Upstream tags the selection with its row-width capture axis; Spyre declares none.
        selected = super().select_encoder_cudagraph_items(mm_kwargs, indices)
        selected.pop(ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG, None)
        return selected

    def vision_item_tokens(self, mm_kwargs: dict[str, Any]) -> list[int]:
        return [
            int((pos != -1).any(dim=-1).sum()) // self.patches_per_token
            for _, pos in _images(mm_kwargs)
        ]

    def vision_inputs(self, mm_kwargs: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Valid patches laid out offset-major, so the pool is a sum over offset groups."""
        k = self._pool
        patches, segments, xs, ys = [], [], [], []
        for i, (pixel_values, positions) in enumerate(_images(mm_kwargs)):
            pixel_values = convert(pixel_values, device="cpu")
            positions = convert(positions, device="cpu")
            valid = (positions != -1).any(dim=-1)
            values, pos = pixel_values[valid], positions[valid]
            wp, hp = (int(n) + 1 for n in pos.max(dim=0).values)
            if hp * wp != pos.shape[0] or hp % k or wp % k:
                raise ValueError(
                    f"Gemma 4 image {i}: {pos.shape[0]} valid patches do not fill a "
                    f"{hp}x{wp} grid divisible by the {k}x{k} pooling kernel"
                )
            grid = torch.empty(hp, wp, values.shape[-1], dtype=values.dtype)
            grid[pos[:, 1], pos[:, 0]] = values
            patches.append(offset_major(grid, k))
            xs.append(offset_major(torch.arange(wp).expand(hp, wp), k))
            ys.append(offset_major(torch.arange(hp)[:, None].expand(hp, wp), k))
            segments.append(torch.full((k * k, hp * wp // (k * k)), i))
        # Stock's patch embedder starts with 2 * (x - 0.5).
        flat = (torch.cat(patches, dim=1).flatten(0, 1).float() * 2 - 1).to(torch.float16)
        return {
            "patches": F.pad(flat, (0, self._patch_width - flat.shape[1])),
            "segments": one_hot_segments(torch.cat(segments, dim=1).flatten()),
            "pos_x": torch.cat(xs, dim=1).flatten().to(torch.int64),
            "pos_y": torch.cat(ys, dim=1).flatten().to(torch.int64),
        }

    def vision_embed(self, values: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, Any]]:
        tower = self.vision_tower
        hidden = tower.config.hidden_size
        head_dim = _padded_head_dim(tower.config.head_dim)
        rows = self.spyre_vision_x.gather(values["pos_x"]) + self.spyre_vision_y.gather(
            values["pos_y"]
        )
        # [patch width, D] since process_weights_after_loading.
        patch_weight_t = cast(torch.Tensor, tower.patch_embedder.input_proj.weight)
        # A batched matmul, not a 2-D one unsqueezed: it gives x the layout every block returns,
        # so layer 0 shares the block graph instead of compiling its own.
        x = torch.matmul(values["patches"].unsqueeze(0), patch_weight_t) + rows[:, :hidden]
        cos = rows[:, hidden : hidden + head_dim][None, :, None]
        sin = rows[:, hidden + head_dim :][None, :, None]
        mask = segment_mask(values["segments"], x.dtype)
        return x, {"position_embeddings": (cos, sin), "attention_mask": mask}

    def vision_blocks(self) -> nn.ModuleList:
        return self.vision_tower.encoder.layers

    # --- Row-tiled encoder (SPYRE_VISION_ROW_TILE) ---

    @property
    def vision_row_tile(self) -> int:
        return envs.SPYRE_VISION_ROW_TILE

    def vision_upload_tiles(
        self, values: dict[str, torch.Tensor], device: torch.device
    ) -> dict[str, Any]:
        """Host buffers -> per-key lists of separate ``T``-row device tiles, plus the whole
        segments buffer for the attention masks."""
        t = self.vision_row_tile
        num_patches = next(iter(values.values())).shape[0]
        if num_patches % t:
            raise ValueError(
                f"SPYRE_VISION_ROW_TILE={t} does not divide the budget's {num_patches} patches"
            )
        out: dict[str, Any] = {
            key: [
                convert(value[i : i + t].clone(), device=device) for i in range(0, num_patches, t)
            ]
            for key, value in values.items()
        }
        out["segments_all"] = convert(values["segments"], device=device)
        return out

    def _vision_embed_tile(self, patches, pos_x, pos_y):
        """``vision_embed`` without the mask, over one row tile."""
        tower = self.vision_tower
        hidden = tower.config.hidden_size
        head_dim = _padded_head_dim(tower.config.head_dim)
        rows = self.spyre_vision_x.gather(pos_x) + self.spyre_vision_y.gather(pos_y)
        patch_weight_t = cast(torch.Tensor, tower.patch_embedder.input_proj.weight)
        x = torch.matmul(patches.unsqueeze(0), patch_weight_t) + rows[:, :hidden]
        cos = rows[:, hidden : hidden + head_dim][None, :, None]
        sin = rows[:, hidden + head_dim :][None, :, None]
        return x, cos, sin

    def _tile_parts(self):
        """The tiled graphs, built on first use (after the weights are on the card)."""
        parts = self.__dict__.get("_spyre_tile_parts")
        if parts is not None:
            return parts
        layers = self.vision_blocks()
        pre = [_TilePre(layer) for layer in layers]
        post = [_TilePost(layer) for layer in layers]
        embed, kv = self._vision_embed_tile, _tile_kv
        attn = _TileAttention(float(cast(Any, layers[0]).self_attn.scaling))
        if hasattr(self, "_spyre_vision_embed"):  # compile_vision_graphs ran: compile these too
            kw: dict[str, Any] = dict(backend="inductor", fullgraph=True, dynamic=False)
            for m in (*pre, *post):
                m.compile(**kw)
            compile_guard.watch(pre[0], "Gemma4 vision row-tile pre")
            compile_guard.watch(post[0], "Gemma4 vision row-tile post")
            embed = torch.compile(self._vision_embed_tile, **kw)
            kv = torch.compile(_tile_kv, **kw)
            attn = torch.compile(attn, **kw)
            compile_guard.watch(self._vision_embed_tile, "Gemma4 vision row-tile embed")
            compile_guard.watch(_tile_kv, "Gemma4 vision row-tile kv")
            compile_guard.watch(_TileAttention.__call__, "Gemma4 vision row-tile attention")
        parts = (embed, pre, post, kv, attn)
        if hasattr(self, "_spyre_vision_embed"):
            # Plain attribute: the lists hold modules that are already the model's.
            self.__dict__["_spyre_tile_parts"] = parts
        return parts

    def vision_start(self, inputs: dict[str, Any]) -> VisionEncodeState:
        if not isinstance(inputs.get("patches"), list):
            return super().vision_start(inputs)
        if self.vision_taps:
            raise NotImplementedError("row-tiled encoder: vision_taps are not supported")
        embed = self._tile_parts()[0]
        xs, coss, sins = [], [], []
        for p, px, py in zip(inputs["patches"], inputs["pos_x"], inputs["pos_y"], strict=True):
            x, c, s = embed(p, px, py)
            xs.append(x)
            coss.append(c)
            sins.append(s)
        kwargs = {
            "cos": coss,
            "sin": sins,
            "seg": inputs["segments"],
            "seg_all": inputs["segments_all"],
        }
        return VisionEncodeState(cast(Any, xs), kwargs, frozenset(), {})

    def vision_advance(self, state: VisionEncodeState, num_blocks: int | None = None) -> None:
        if not isinstance(state.x, list):
            return super().vision_advance(state, num_blocks)
        _, pre, post, kv, attn = self._tile_parts()
        kw = state.block_kwargs
        stop = len(pre) if num_blocks is None else min(len(pre), state.done + num_blocks)
        for i in range(state.done, stop):
            qkv = [pre[i](x, c, s) for x, c, s in zip(state.x, kw["cos"], kw["sin"])]
            keys, values = kv([t[1] for t in qkv], [t[2] for t in qkv])
            state.x = [  # ty: ignore[invalid-assignment]  # a list of row tiles here
                post[i](x, attn(q, keys, values, sq, kw["seg_all"]))
                for x, (q, _, _), sq in zip(state.x, qkv, kw["seg"])
            ]
        state.done = stop

    def vision_finish(self, state: VisionEncodeState) -> torch.Tensor:
        if not isinstance(state.x, list):
            return super().vision_finish(state)
        self.vision_advance(state)
        # The pool on the host: tiles do not line up with the offset groups.
        x = torch.cat([convert(t, device="cpu") for t in state.x], dim=1).squeeze(0)
        return x.float().reshape(self.patches_per_token, -1, x.shape[-1]).sum(dim=0)

    def vision_project(self, x: torch.Tensor, taps: list[torch.Tensor]) -> torch.Tensor:
        """The pool only: the tail runs in ``postprocess_encoder_output``."""
        x = x.squeeze(0)
        return x.reshape(self.patches_per_token, -1, x.shape[-1]).sum(dim=0)

    def vision_embed_text(
        self, input_ids: torch.Tensor, is_multimodal: torch.Tensor | None
    ) -> torch.Tensor:
        # Upstream masks the image ids for the PLE lookup with a `where` on the host's bool
        # mask, which does not lower on Spyre; an integer mask compared on the card does, so
        # mask them here and hand upstream text only.
        # The merge overwrites the image rows, so their token-0 text embedding never shows.
        if (
            self.per_layer_embeddings is not None
            and is_multimodal is not None
            and is_multimodal.any()
        ):
            mask = convert(is_multimodal, device=input_ids.device, dtype=input_ids.dtype)
            input_ids = _ids_outside_mask(input_ids, mask)
        return super().vision_embed_text(input_ids, None)


def _ids_outside_mask(input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask != 0, torch.zeros_like(input_ids), input_ids)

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

"""Native Mistral-format Pixtral (e.g. Ministral-3) with a compiled, bucketed vision encoder.

``SpyrePixtralForConditionalGeneration`` keeps upstream's processor, weight loading and
decoder, and adds the ``SpyreVisionEncoderMixin`` hooks:

- blocks: ``SpyrePixtralTransformerBlock``, whose attention does RoPE as a matmul and the
  stick-aligned SDPA;
- inputs: one image's patches laid out offset-major on the host, with each patch's position;
- RoPE: cos and sin gathered on the card by position, from a ``GatherTable``;
- patch embedding: the conv folded into a linear at load time;
- patch merge: a batched matmul over the offset groups, in place of upstream's ``unfold``.

The encoder is permutation-equivariant while RoPE and the padding mask follow the patches, so
the offset-major order changes how the merge lowers, not the result.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.model_executor.models import pixtral
from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
from vllm.model_executor.models.vision import is_vit_use_data_parallel

from spyre_inference.custom_ops.utils import convert
from spyre_inference.models._vision_encoder import (
    MASK_MIN,
    GatherTable,
    SpyreVisionEncoderMixin,
    VisionBuffer,
    offset_major,
    unbind_items,
)
from spyre_inference.multimodal.utils import (
    align_up,
    linear_weight,
    padded_sdpa,
    rope_perm_matrix,
    rope_rotate_matmul,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class SpyrePixtralAttention(pixtral.Attention):
    """Upstream's vision attention with RoPE as a matmul and the stick-aligned SDPA.

    ``freqs_cis`` is a ``(cos, sin)`` pair of real tables instead of upstream's complex one,
    since Spyre has no complex dtype.
    """

    rope_perm: torch.Tensor

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer(
            "rope_perm",
            rope_perm_matrix("pair", self.head_dim, torch.device("cpu")),
            persistent=False,
        )

    def forward(  # ty: ignore[invalid-method-override]
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        cos, sin = freqs_cis
        batch, patches, _ = x.shape
        qkv, _ = self.qkv_proj(x)
        q, k, v = (
            t.reshape(batch, patches, self.n_heads, self.head_dim).transpose(1, 2)
            for t in qkv.chunk(3, dim=-1)
        )
        q = rope_rotate_matmul(q, cos, sin, self.rope_perm)
        k = rope_rotate_matmul(k, cos, sin, self.rope_perm)
        out = padded_sdpa(q, k, v, mask)
        out = out.transpose(1, 2).reshape(batch, patches, self.n_heads * self.head_dim)
        out, _ = self.o_proj(out)
        return out


class SpyrePixtralTransformerBlock(pixtral.TransformerBlock):
    """Upstream's block with ``SpyrePixtralAttention``, called as ``(x, mask, freqs_cis)``.

    Its own forward, since upstream's passes packed sequence lengths where these blocks take
    the key-padding mask built once per encoder call in ``vision_embed``.
    """

    # Upstream's support_torch_compile __call__ runs forward directly, skipping the graph
    # block.compile installs; the Spyre encoder compiles each block itself.
    __call__ = nn.Module.__call__

    def __init__(self, args, prefix: str = "", disable_tp: bool = False) -> None:
        super().__init__(args, prefix=prefix, disable_tp=disable_tp)
        self.attention = SpyrePixtralAttention(
            args, prefix=f"{prefix}.attention", disable_tp=disable_tp
        )

    def forward(  # ty: ignore[invalid-method-override]
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        h = x + self.attention(self.attention_norm(x), mask, freqs_cis)
        return h + self.feed_forward(self.ffn_norm(h))


def pixtral_rope_tables(
    head_dim: int, max_side: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 ``[max_side**2, head_dim]`` cos and sin tables, indexed by ``row * max_side + col``.

    The sin table carries the pair rotation's sign, so ``rope_rotate_matmul`` reproduces
    upstream's complex multiply.
    """
    fc = pixtral.precompute_freqs_cis_2d(dim=head_dim, height=max_side, width=max_side, theta=theta)
    cos = fc.real.repeat_interleave(2, dim=-1)
    sin = torch.stack([-fc.imag, fc.imag], dim=-1).flatten(-2)
    return cos.reshape(-1, head_dim), sin.reshape(-1, head_dim)


def offset_major_merge_weight(weight: torch.Tensor, merge: int) -> torch.Tensor:
    """The merging layer's ``[D_out, D * merge**2]`` weight (columns in ``unfold``'s
    ``(c, ki, kj)`` order) as ``[merge**2, D, D_out]``, one slice per offset group."""
    out_dim, in_dim = weight.shape
    return weight.reshape(out_dim, in_dim // merge**2, merge**2).permute(2, 1, 0).contiguous()


def unpermute_hf_vision_rope(weights, args: pixtral.VisionEncoderArgs):
    """Undo HF's rotate-half q/k row permute: this tower rotates interleaved pairs, like wq/wk.
    Goes with ``load_weights`` once vllm#71488 is pinned (see its TODO)."""
    head_dim = args.hidden_size // args.num_attention_heads
    for name, w in weights:
        hf_tower = name.removeprefix("model.").startswith("vision_tower.")
        if hf_tower and name.endswith((".q_proj.weight", ".k_proj.weight")):
            rows, cols = w.shape
            if rows % head_dim:
                raise ValueError(f"{name}: {rows} rows is not a multiple of head_dim {head_dim}")
            w = w.view(rows // head_dim, 2, head_dim // 2, cols).transpose(1, 2).reshape(rows, cols)
        yield name, w


def _images(mm_kwargs: dict[str, Any]) -> list[torch.Tensor]:
    """The ``[C, H, W]`` images in ``mm_kwargs``, whether batched in one tensor or a list."""
    images = mm_kwargs.get("images")
    return [] if images is None else unbind_items(images)


class SpyrePixtralForConditionalGeneration(
    SpyreVisionEncoderMixin, pixtral.PixtralForConditionalGeneration
):
    """Upstream Pixtral with its vision encoder compiled per token budget."""

    # One image per call, so attention needs a [P] key-pad row, not a dense [P, P] image mask.
    vision_max_items_per_call = 1
    vision_pixels_key = "images"
    vision_blocks_per_step = 8

    # --- construction ---

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._init_spyre_vision(prefix)

    def _init_spyre_vision(self, prefix: str) -> None:
        """Set the mixin's attributes and swap in the Spyre blocks. Separate from ``__init__``
        so tests can run it on upstream modules without a full ``VllmConfig``."""
        args = self.vision_args
        self._merge = args.spatial_merge_size if self.patch_merger is not None else 1
        self.patches_per_token = self._merge**2
        self.out_hidden_size = self.config.text_config.hidden_size
        self._max_side = args.image_size // args.patch_size
        head_dim = args.hidden_size // args.num_attention_heads
        self._patch_width = align_up(args.num_channels * args.patch_size**2)
        self.vision_buffers = {
            "patches": VisionBuffer(self._patch_width),
            "key_pad": VisionBuffer(None, pad=MASK_MIN),
            "positions": VisionBuffer(None, pad=0, dtype=torch.int64),
        }
        # [cos | sin] per position, gathered on the card in vision_embed.
        cos, sin = pixtral_rope_tables(head_dim, self._max_side, args.rope_theta)
        self.spyre_rope_table = GatherTable(torch.cat([cos, sin], dim=-1).half())
        self._head_dim = head_dim

        # With an image limit of 0, upstream leaves a placeholder instead of the tower.
        if not isinstance(self.vision_encoder, pixtral.VisionTransformer):
            return
        layers = self.vision_encoder.transformer.layers
        for i in range(len(layers)):
            layers[i] = SpyrePixtralTransformerBlock(
                args,
                prefix=maybe_prefix(prefix, f"vision_encoder.transformer.layers.{i}"),
                disable_tp=is_vit_use_data_parallel(),
            )

    # Upstream's mapper misses HF keys without a `model.` root, as Ministral-3 ships them, and
    # sends the projector's norm and patch merger to the adapter. Ours run first.
    hf_to_vllm_mapper = (
        WeightsMapper(
            orig_to_new_prefix={
                root + hf: new
                for root in ("model.", "")
                for hf, new in {
                    "vision_tower.": "vision_encoder.",
                    "multi_modal_projector.patch_merger.": "patch_merger.",
                    "multi_modal_projector.norm.": "pre_mm_projector_norm.",
                    "multi_modal_projector.": "vision_language_adapter.",
                }.items()
            }
        )
        | pixtral.PixtralForConditionalGeneration.hf_to_vllm_mapper
    )

    def load_weights(self, weights) -> set[str]:
        # TODO(vllm#71488): once pinned, return super().load_weights(weights) unmapped and drop
        # the rest: it un-permutes q_proj/k_proj, which our mapper also names consolidated wq/wk.
        # Upstream skips vision keys it can't place and returns no loaded set, so the text keys
        # go to the language model here for its set, and a NaN fill shows which vision/projector
        # parameters no key reached.
        towers = tuple(f"{n}." for n, _ in self.named_children() if n != "language_model")
        vision = {name: p for name, p in self.named_parameters() if name.startswith(towers)}
        for p in vision.values():
            p.data.fill_(float("nan"))
        vision_weights = []
        # A placeholder tower's keys are read onto the card, where the un-permute can't compile.
        has_tower = isinstance(self.vision_encoder, pixtral.VisionTransformer)
        if has_tower:
            weights = unpermute_hf_vision_rope(weights, self.vision_args)

        def text_weights():
            for name, w in self.hf_to_vllm_mapper.apply(weights):
                if not name.startswith(towers):
                    yield name.removeprefix("language_model."), w
                elif has_tower:
                    vision_weights.append((name, w))

        names = self.language_model.load_weights(text_weights())  # ty: ignore[call-non-callable]
        loaded = {f"language_model.{n}" for n in names}
        super().load_weights(vision_weights)
        return loaded | {name for name, p in vision.items() if not p.isnan().any()}

    def process_weights_after_loading(self) -> None:
        """Reshape the patch-conv and merging weights for the vision graphs, in place, as the
        Spyre linears do, so one copy of each reaches the card. Runs on the host, before the
        runner moves the model to the card."""
        if not isinstance(self.vision_encoder, pixtral.VisionTransformer):
            return
        tower = self.vision_encoder
        weight = tower.patch_conv.weight.detach().flatten(1)
        weight_t = F.pad(weight, (0, self._patch_width - weight.shape[1])).t().contiguous()
        # A plain holder, not the conv layer: nothing runs the conv, so the runner must not
        # place a tiled conv copy of the weight on the card as well.
        tower.patch_conv = nn.Module()
        tower.patch_conv.weight = nn.Parameter(weight_t, requires_grad=False)
        if self.patch_merger is not None:
            layer = self.patch_merger.merging_layer
            merge_weight = offset_major_merge_weight(linear_weight(layer), self._merge)
            layer.weight = nn.Parameter(merge_weight, requires_grad=False)

    # --- protocol methods upstream Pixtral does not provide ---

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        return "image"

    def get_max_frames_per_video(self) -> int:
        return 1

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        images = _images(mm_kwargs)
        return {**mm_kwargs, "images": [images[i] for i in indices]}

    # --- SpyreVisionEncoderMixin hooks ---

    def vision_item_tokens(self, mm_kwargs: dict[str, Any]) -> list[int]:
        p = self.vision_args.patch_size
        return [
            (img.shape[-2] // p) * (img.shape[-1] // p) // self.patches_per_token
            for img in _images(mm_kwargs)
        ]

    def get_encoder_cudagraph_budget_range(self, vllm_config: VllmConfig) -> tuple[int, int]:
        # Each budget is an encoder compile at warmup; smaller images pad up to 2048.
        _, largest = super().get_encoder_cudagraph_budget_range(vllm_config)
        return min(2048, largest), largest

    def vision_inputs(self, mm_kwargs: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Offset-major patches of one image, each flattened as ``(c, py, px)`` like the conv
        weight, with its RoPE position."""
        images = _images(mm_kwargs)
        if len(images) != 1:
            raise ValueError(f"one image per encoder call, got {len(images)}")
        (img,) = images
        p, m = self.vision_args.patch_size, self._merge
        c, h, w = img.shape
        assert h % (p * m) == 0 and w % (p * m) == 0, f"{h}x{w} is not a multiple of {p * m}"
        hp, wp = h // p, w // p
        patches = convert(img, device="cpu").reshape(c, hp, p, wp, p).permute(1, 3, 0, 2, 4)
        flat = offset_major(patches.reshape(hp, wp, -1), m).flatten(0, 1).to(torch.float16)
        grid = torch.arange(hp)[:, None] * self._max_side + torch.arange(wp)[None, :]
        return {
            "patches": F.pad(flat, (0, self._patch_width - flat.shape[1])),
            "key_pad": torch.zeros(flat.shape[0], dtype=torch.float16),
            "positions": offset_major(grid, m).flatten().to(torch.int64),
        }

    def vision_embed(self, values: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, Any]]:
        tower = self.vision_encoder
        # [patch width, D] since process_weights_after_loading.
        patch_weight_t = cast(torch.Tensor, tower.patch_conv.weight)
        # Batched, not unsqueezed after: the unsqueeze re-lays x off the blocks' layout.
        x = torch.matmul(values["patches"].unsqueeze(0), patch_weight_t)
        # ln_pre by hand, not tower.ln_pre: PixtralRMSNorm casts the whole tensor to fp32,
        # which re-lays x off the blocks' layout and stops layer 0 sharing the block graph.
        # Only the [rows, 1] statistics stay fp32; the elementwise math runs in x's dtype.
        # The two scale roundings (rsqrt, then weight) are load-bearing: one rounding needs
        # the fp32 full cast the layout forbids, or a folded [rows, D] fp32->fp16 operand --
        # the mixed-EA case clip.py:_vision_layer_norm rules out. weight.to(x.dtype) keeps a
        # fp32 weight (transformers' default) from promoting the activation.
        norm = tower.ln_pre
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + norm.variance_epsilon).to(x.dtype)
        x = x * norm.weight.to(x.dtype)
        mask = values["key_pad"].to(x.dtype)[None, None, None, :]
        rope = self.spyre_rope_table.gather(values["positions"])
        freqs_cis = (rope[:, : self._head_dim], rope[:, self._head_dim :])
        return x, {"mask": mask, "freqs_cis": freqs_cis}

    def vision_blocks(self) -> nn.ModuleList:
        return self.vision_encoder.transformer.layers

    def vision_project(self, x: torch.Tensor, taps: list[torch.Tensor]) -> torch.Tensor:
        x = x.squeeze(0)
        if self.pre_mm_projector_norm is not None:
            x = self.pre_mm_projector_norm(x)
        if self.patch_merger is not None:
            # One [tokens, D] group per merge offset, each with its slice of the weight.
            x = x.reshape(self.patches_per_token, -1, x.shape[-1])
            # [merge**2, D, D_out] since process_weights_after_loading.
            merge_weight = cast(torch.Tensor, self.patch_merger.merging_layer.weight)
            x = torch.matmul(x, merge_weight).sum(dim=0)
        return self.vision_language_adapter(x)

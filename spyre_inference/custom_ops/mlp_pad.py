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

"""Native-path gated MLP ``intermediate_size`` padding to a stick-aligned width.

An ``intermediate_size`` that is not a multiple of the 64-element fp16 stick makes
``SiluAndMul`` slice the fused gate+up tensor's second half at an unaligned offset,
which Spyre inductor cannot lower. ``TorchSpyrePlatform._maybe_pad_intermediate_size``
rounds it up before model construction so each TP rank's shard is a 64-multiple.
This pass zero-fills the added gate/up output rows and down_proj input columns
as the checkpoint streams in.

Zero-padding is arithmetically inert for a gated MLP: each added lane has a zero
up-projection value, so ``activation(0) * 0`` is zero. Unlike QK-norm, nothing normalizes
over ``intermediate_size`` so no rescale is needed, and there is no RoPE half-split so
plain end-padding (not interleaving) suffices.

Scope: dense gated MLPs in the padded text backbone
(``gate_proj``/``up_proj``/``down_proj``, fused or separate);
MoE experts (``moe_intermediate_size``) are out of scope — a fused expert tensor differs.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from vllm.logger import init_logger

from spyre_inference.custom_ops.text_backbone import (
    is_text_weight,
    text_modules,
    text_weight_prefix,
)

logger = init_logger(__name__)

BLOCK_SIZE = 64
_ORIG_ATTR = "_spyre_orig_intermediate_size"


def original_intermediate_size(hf_config) -> int | None:
    """The pre-pad intermediate_size if the platform padded this model, else None."""
    return getattr(hf_config, _ORIG_ATTR, None)


def intermediate_padding_active(hf_config) -> bool:
    """True when the platform padded this model's intermediate_size for alignment."""
    return original_intermediate_size(hf_config) is not None


def supports_intermediate_padding(hf_config) -> bool:
    """Whether the config uses the gated MLP layout handled by this module.

    Entries must build their dense gated MLP width from ``config.intermediate_size``
    and load ``gate_proj``/``up_proj``/``down_proj`` weights (fused or separate).
    Mistral-format ``params.json`` configs use the generic ``transformer`` model type,
    so their architecture is required as a second discriminator.
    """
    model_type = getattr(hf_config, "model_type", None)
    if model_type in {
        "gemma4",
        "gemma4_text",
        "gemma",
        "gemma2",
        "gemma3_text",
        "granite",
        "granitemoehybrid",
        "llama",
        "ministral3",
        "mistral",
        "qwen2",
        "qwen3",
    }:
        return True
    architectures = getattr(hf_config, "architectures", None) or ()
    return model_type == "transformer" and "MistralForCausalLM" in architectures


def _pad_rows_end(w: torch.Tensor, orig: int, padded: int) -> torch.Tensor:
    """Zero-pad the output dim (dim 0) ``[orig, ...] -> [padded, ...]``. gate/up."""
    return F.pad(w, (0,) * (2 * (w.ndim - 1)) + (0, padded - orig))


def _pad_cols_end(w: torch.Tensor, orig: int, padded: int) -> torch.Tensor:
    """Zero-pad the input dim (dim 1) ``[hidden, orig] -> [hidden, padded]``. down."""
    return F.pad(w, (0, padded - orig))


def width_multipliers(hf_config) -> tuple[int, ...]:
    """The multiples of ``intermediate_size`` this model's MLPs are built at:
    Gemma-4's ``use_double_wide_mlp`` doubles the width on its KV-shared layers.
    """
    return (1, 2) if getattr(hf_config, "use_double_wide_mlp", False) else (1,)


def _pad_weight(
    name: str,
    w: torch.Tensor,
    orig: int,
    padded: int,
    multipliers: tuple[int, ...] = (1,),
    text_prefix: str | None = None,
) -> torch.Tensor:
    """Dispatch a single checkpoint tensor to the right end-padding by its name."""
    if not is_text_weight(name, text_prefix):
        return w
    # Must precede the up_proj test: "gate_up_proj.*" also ends with "up_proj.*".
    if name.endswith(("gate_up_proj.weight", "gate_up_proj.bias")):
        for multiplier in multipliers:
            width = multiplier * orig
            if w.shape[0] == 2 * width:
                gate, up = w.chunk(2, dim=0)
                padded_width = multiplier * padded
                return torch.cat(
                    [
                        _pad_rows_end(gate, width, padded_width),
                        _pad_rows_end(up, width, padded_width),
                    ]
                )
    if name.endswith(("gate_proj.weight", "gate_proj.bias", "up_proj.weight", "up_proj.bias")):
        for multiplier in multipliers:
            width = multiplier * orig
            if w.shape[0] == width:
                return _pad_rows_end(w, width, multiplier * padded)
    # down_proj input columns line up with the padded activation lanes.
    if name.endswith("down_proj.weight") and w.ndim == 2:
        for multiplier in multipliers:
            width = multiplier * orig
            if w.shape[1] == width:
                return _pad_cols_end(w, width, multiplier * padded)
    return w


# Every name suffix ``_pad_weight`` can rewrite. Keep in sync with it:
# tests/runtime/test_pad_host_tensors.py fails if they drift apart.
_PADDED_SUFFIXES = (
    "gate_up_proj.weight",
    "gate_up_proj.bias",
    "gate_proj.weight",
    "gate_proj.bias",
    "up_proj.weight",
    "up_proj.bias",
    "down_proj.weight",
)


def pads_weight(name: str, text_prefix: str | None = None) -> bool:
    """True when ``_pad_weight`` may transform this checkpoint tensor (name-level only,
    so it can over-include, which is safe: the tensor is merely read on the host)."""
    return is_text_weight(name, text_prefix) and name.endswith(_PADDED_SUFFIXES)


def install_mlp_pad_weight_loader(model_loader, hf_config, model_config=None) -> None:
    """Wrap ``model_loader.get_all_weights`` to zero-pad the MLP tensors to ``padded``.

    Runs on the raw ``(name, tensor)`` stream before vLLM's ``WeightsMapper`` and
    ``weight_loader`` (which narrow/assert against the now-padded params). Full
    unsharded tensors are end-padded, so TP narrowing downstream still selects
    clean partitions (primary target is TP=1). Composes with the head-pad loader:
    the two transforms touch disjoint tensor names. Only text-backbone weights are
    padded.
    """
    if not intermediate_padding_active(hf_config):
        return
    if not hasattr(model_loader, "get_all_weights"):
        load_format = getattr(getattr(model_loader, "load_config", None), "load_format", None)
        if load_format == "dummy":
            return
        raise NotImplementedError(
            "Spyre MLP intermediate-size padding requires a model loader that "
            "exposes get_all_weights; "
            f"{type(model_loader).__name__} (load_format={load_format!r}) is unsupported."
        )

    orig = getattr(hf_config, _ORIG_ATTR)
    padded = hf_config.intermediate_size
    multipliers = width_multipliers(hf_config)
    text_prefix = text_weight_prefix(model_config)

    # Padding needs the full, unsharded tensor on the host: a loader that streams straight
    # to the device (SpyreModelLoader) reads these tensors through its host handle instead,
    # so the pad runs on the CPU and TP narrowing happens afterwards.
    model_loader.host_tensor_predicates = [
        *getattr(model_loader, "host_tensor_predicates", ()),
        lambda name: pads_weight(name, text_prefix),
    ]

    original_get_all_weights = model_loader.get_all_weights

    def padded_get_all_weights(model_config, model) -> Iterable[tuple[str, torch.Tensor]]:
        for name, weight in original_get_all_weights(model_config, model):
            yield name, _pad_weight(name, weight, orig, padded, multipliers, text_prefix)

    model_loader.get_all_weights = padded_get_all_weights


def verify_padded_intermediate_size(model, hf_config, model_config=None) -> None:
    """Fail loudly if any text-backbone gated MLP was still built at the unpadded width.

    Guards the silent-corruption path: the linear weight loader narrows an
    over-wide tensor to the param width without raising, so a module the config
    override failed to reach loads truncated weights and produces plausible
    garbage instead of an error.
    """
    if not intermediate_padding_active(hf_config):
        return
    padded = hf_config.intermediate_size
    widths = {multiplier * padded for multiplier in width_multipliers(hf_config)}
    found = [
        (name, getattr(module, "input_size", None))
        for name, module in text_modules(
            model, model_config, lambda name, _: name.endswith("down_proj"), "MLPs"
        )
    ]
    if not found:
        raise RuntimeError(
            f"Spyre padded MLP intermediate_size to {padded}, but the model has no "
            "down_proj module, so no MLP was widened: this model's MLP naming is not "
            "supported by the padding pass."
        )
    bad = sorted(
        {
            f"{name}(input_size={size})"
            for name, size in found
            if size is not None and size not in widths
        }
    )
    if bad:
        raise RuntimeError(
            f"Spyre padded MLP intermediate_size to {padded}, but these down_proj "
            f"layers were built at a different width, so their weights would load "
            f"truncated: {', '.join(bad)}"
        )

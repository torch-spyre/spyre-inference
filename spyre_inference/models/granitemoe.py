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

"""Granite MoE (granite-3.x MoE, shared-expert and SWA) on the Spyre MoE backend.

All three upstream classes build the same ``GraniteMoeMoE`` under ``block_sparse_moe``.
Granite routes with a softmax over its top-k router logits (``renormalize=True``), the
``topk_softmax`` recipe, and its experts are plain ``silu`` with ``w13`` stored as
``[gate | up]`` halves and no biases. The sliding window, attention sinks and per-layer
RoPE base the SWA checkpoints add need nothing here: they reach the Spyre attention
backend and rotary embedding through upstream's own layers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.model_executor.models.granitemoe import GraniteMoeForCausalLM, GraniteMoeMoE
from vllm.model_executor.models.granitemoeshared import GraniteMoeSharedForCausalLM

from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import nn
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# One expert per trip in the traced all-expert loop until a grouping is measured on the card.
GRANITE_MOE_RECIPE = SpyreMoERecipe(activation="silu", routing="topk_softmax")


def configure_granite_moe_layers(layers: Iterable[nn.Module]) -> int:
    """Opt every Granite MoE block into ``GRANITE_MOE_RECIPE``; returns the count."""
    configured = 0
    for layer in layers:
        moe = getattr(layer, "block_sparse_moe", None)
        if not isinstance(moe, GraniteMoeMoE):
            continue
        configure_spyre_moe_layer(moe.experts.routed_experts, GRANITE_MOE_RECIPE)
        configured += 1
    if configured:
        logger.info("Spyre: configured %d Granite MoE layers.", configured)
    return configured


def _require_granite_moe_layers(layers: Iterable[nn.Module]) -> None:
    if not configure_granite_moe_layers(layers):
        raise RuntimeError(
            "Granite MoE, but no decoder layer has a GraniteMoeMoE: vLLM has moved the "
            "experts; update configure_granite_moe_layers."
        )


class SpyreGraniteMoeForCausalLM(GraniteMoeForCausalLM):
    """Granite MoE (granite-3.x) on Spyre with Spyre MoE expert dispatch."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        _require_granite_moe_layers(self.model.layers)


class SpyreGraniteMoeSharedForCausalLM(GraniteMoeSharedForCausalLM):
    """Granite MoE with shared experts, and its SWA variant, on Spyre."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        _require_granite_moe_layers(self.model.layers)

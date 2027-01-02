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

from vllm.model_executor.models.granitemoe import GraniteMoeForCausalLM, GraniteMoeMoE
from vllm.model_executor.models.granitemoeshared import GraniteMoeSharedForCausalLM

from spyre_inference.moe import SpyreMoERecipe, configure_moe_blocks

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# One expert per trip in the traced all-expert loop until a grouping is measured on the card.
GRANITE_MOE_RECIPE = SpyreMoERecipe(activation="silu", routing="topk_softmax")


class SpyreGraniteMoeForCausalLM(GraniteMoeForCausalLM):
    """Granite MoE (granite-3.x) on Spyre with Spyre MoE expert dispatch."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        configure_moe_blocks(
            self.model.layers, "block_sparse_moe", GraniteMoeMoE, GRANITE_MOE_RECIPE, "Granite MoE"
        )


class SpyreGraniteMoeSharedForCausalLM(GraniteMoeSharedForCausalLM):
    """Granite MoE with shared experts, and its SWA variant, on Spyre."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        configure_moe_blocks(
            self.model.layers, "block_sparse_moe", GraniteMoeMoE, GRANITE_MOE_RECIPE, "Granite MoE"
        )

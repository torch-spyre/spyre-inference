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

"""gpt-oss on the Spyre MoE backend.

gpt-oss takes a softmax over its top-k router logits, the ``topk_softmax`` recipe. Its experts
are ``swigluoai`` with gate/up and down biases, and the checkpoint interleaves gate and up rows
in ``w13``. Traced prefill of 128 to 512 tokens runs four experts per trip; other batches
keep one. At 1024 tokens a group of four was slower on the card.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.gpt_oss import GptOssForCausalLM, MLPBlock

from spyre_inference.moe import SpyreMoERecipe, configure_moe_blocks

if TYPE_CHECKING:
    from vllm.config import VllmConfig

GPT_OSS_MOE_RECIPE = SpyreMoERecipe(
    activation="swigluoai",
    routing="topk_softmax",
    # Four experts per trip for 128 to 512 tokens. One gpt-oss-120b layer was about 3x
    # faster on the card; at 1024 tokens the group was slower, so the window stops at 512.
    expert_group=4,
    expert_group_tokens=(128, 512),
)


class SpyreGptOssForCausalLM(GptOssForCausalLM):
    """gpt-oss on Spyre with Spyre MoE expert dispatch."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        configure_moe_blocks(self.model.layers, "mlp", MLPBlock, GPT_OSS_MOE_RECIPE, "gpt-oss MoE")

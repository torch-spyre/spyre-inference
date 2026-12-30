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

"""The Granite MoE recipe's wiring into the generic Spyre MoE backend, on the host.

The expert math for Granite's bias-free ``silu`` / ``topk_softmax`` experts runs on the card
in ``test_moe_bias.py``'s bias-free row; this file covers what is Granite's own: that the
recipe is accepted for a layer as vLLM builds it, and that every ``block_sparse_moe`` opts in
through ``configure_moe_blocks``.
"""

from types import SimpleNamespace

import pytest
import torch

EXPERTS = 8


def _granite_layer(**moe_overrides):
    """A ``RoutedExperts`` as vLLM builds it for Granite MoE."""
    from spyre_inference.moe import SpyreUnquantizedFusedMoEMethod

    moe = {
        "num_logical_experts": EXPERTS,
        "num_experts": EXPERTS,
        "tp_size": 1,
        "ep_size": 1,
        "dp_size": 1,
        "pcp_size": 1,
        "sp_size": 1,
        "is_lora_enabled": False,
        "has_bias": False,
        "swiglu_limit": None,
        "swiglu_alpha": None,
        "in_dtype": torch.float16,
    } | moe_overrides
    return SimpleNamespace(
        moe_config=SimpleNamespace(moe_parallel_config=SimpleNamespace(enable_eplb=False), **moe),
        custom_routing_function=None,
        activation=SimpleNamespace(value="silu"),
        global_num_experts=EXPERTS,
        local_num_experts=EXPERTS,
        renormalize=True,
        apply_router_weight_on_input=False,
        quant_config=None,
        quant_method=object.__new__(SpyreUnquantizedFusedMoEMethod),
    )


def test_configure_accepts_a_granite_layer():
    from spyre_inference.models.granitemoe import GRANITE_MOE_RECIPE
    from spyre_inference.moe import configure_spyre_moe_layer

    layer = _granite_layer()
    configure_spyre_moe_layer(layer, GRANITE_MOE_RECIPE)
    assert layer.spyre_moe_recipe is GRANITE_MOE_RECIPE


def test_configure_moe_blocks_opts_in_every_granite_block():
    """Walks the decoder layers by their ``block_sparse_moe``, skips anything else, and
    raises when nothing matched."""
    from vllm.model_executor.models.granitemoe import GraniteMoeMoE

    from spyre_inference.models.granitemoe import GRANITE_MOE_RECIPE
    from spyre_inference.moe import configure_moe_blocks

    def decoder():
        moe = object.__new__(GraniteMoeMoE)
        # nn.Module.__setattr__ needs _modules etc.; a plain attribute is all this reads.
        object.__setattr__(moe, "experts", SimpleNamespace(routed_experts=_granite_layer()))
        return SimpleNamespace(block_sparse_moe=moe)

    def configure(layers):
        return configure_moe_blocks(
            layers, "block_sparse_moe", GraniteMoeMoE, GRANITE_MOE_RECIPE, "Granite MoE"
        )

    layers = [decoder(), SimpleNamespace(), decoder()]
    assert configure(layers) == 2
    for layer in (layers[0], layers[2]):
        routed = layer.block_sparse_moe.experts.routed_experts
        assert routed.spyre_moe_recipe is GRANITE_MOE_RECIPE
    with pytest.raises(RuntimeError, match="no decoder layer holds GraniteMoeMoE"):
        configure([SimpleNamespace()])

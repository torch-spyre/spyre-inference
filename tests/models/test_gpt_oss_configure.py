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

"""The gpt-oss model class: opting every MoE block into the Spyre recipe.

``configure_gpt_oss_moe_layers`` is the only link between the generic Spyre MoE
backend and vLLM's gpt-oss decoder layers; ``SpyreGptOssForCausalLM`` adds the
load-time guard that turns a silently-unconfigured model into a loud error when
upstream vLLM moves the experts. Neither is executed by the recipe tests in
``test_gpt_oss_moe.py`` -- these cover the loop and the guard, no device needed.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.models import gpt_oss as vllm_gpt_oss
from vllm.model_executor.models.gpt_oss import MLPBlock

from spyre_inference.models.gpt_oss import (
    GPT_OSS_MOE_RECIPE,
    SpyreGptOssForCausalLM,
    configure_gpt_oss_moe_layers,
)
from spyre_inference.moe import SpyreUnquantizedFusedMoEMethod


def _routed_experts():
    """A ``RoutedExperts`` as vLLM builds it for gpt-oss (see ``test_gpt_oss_moe.py``)."""
    return SimpleNamespace(
        moe_config=SimpleNamespace(
            moe_parallel_config=SimpleNamespace(enable_eplb=False),
            num_logical_experts=16,
            num_experts=16,
            tp_size=1,
            ep_size=1,
            dp_size=1,
            pcp_size=1,
            sp_size=1,
            is_lora_enabled=False,
            has_bias=True,
            swiglu_limit=None,
            swiglu_alpha=None,
            in_dtype=torch.float16,
        ),
        custom_routing_function=None,
        activation=SimpleNamespace(value="swigluoai"),
        global_num_experts=16,
        local_num_experts=16,
        renormalize=True,
        apply_router_weight_on_input=False,
        quant_config=None,
        quant_method=object.__new__(SpyreUnquantizedFusedMoEMethod),
    )


def _mlp_block():
    """An ``MLPBlock`` without running vLLM's ``__init__``; only ``experts.routed_experts`` is read."""
    mlp = object.__new__(MLPBlock)
    mlp.experts = SimpleNamespace(routed_experts=_routed_experts())
    return mlp


def test_configures_every_mlp_block_and_returns_the_count():
    layers = [
        SimpleNamespace(),  # no mlp attribute at all
        SimpleNamespace(mlp=nn.Module()),  # an mlp, but not a gpt-oss MoE block
        SimpleNamespace(mlp=_mlp_block()),
        SimpleNamespace(mlp=_mlp_block()),
    ]

    configured = configure_gpt_oss_moe_layers(iter(layers))

    assert configured == 2
    for layer in layers[2:]:
        routed = layer.mlp.experts.routed_experts
        assert routed.spyre_moe_recipe is GPT_OSS_MOE_RECIPE


def test_ignores_layers_without_an_mlp_block():
    layers = [SimpleNamespace(), SimpleNamespace(mlp=nn.Module())]

    assert configure_gpt_oss_moe_layers(layers) == 0


def _fake_vllm_init(layers):
    """Stand in for ``GptOssForCausalLM.__init__``: build the structure, not the model."""

    def fake_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        self.model = SimpleNamespace(layers=layers)

    return fake_init


def test_class_init_raises_when_no_decoder_layer_has_an_mlp_block(monkeypatch):
    """The load-time guard: vLLM moved the experts, so fail loudly instead of serving eager."""
    layers = [SimpleNamespace(mlp=nn.Module()), SimpleNamespace()]
    monkeypatch.setattr(
        vllm_gpt_oss.GptOssForCausalLM, "__init__", _fake_vllm_init(layers)
    )

    with pytest.raises(RuntimeError, match="no decoder layer has an MLPBlock"):
        SpyreGptOssForCausalLM(vllm_config=object())


def test_class_init_configures_the_mlp_blocks(monkeypatch):
    layers = [SimpleNamespace(mlp=_mlp_block()), SimpleNamespace()]
    monkeypatch.setattr(
        vllm_gpt_oss.GptOssForCausalLM, "__init__", _fake_vllm_init(layers)
    )

    model = SpyreGptOssForCausalLM(vllm_config=object())

    routed = model.model.layers[0].mlp.experts.routed_experts
    assert routed.spyre_moe_recipe is GPT_OSS_MOE_RECIPE

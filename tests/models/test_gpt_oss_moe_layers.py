# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``configure_gpt_oss_moe_layers`` over host-side stand-ins.

The vLLM ``MLPBlock`` is faked by monkeypatching the class the module looks up, so no checkpoint
or device is needed: the unit under test is the layer scan (isinstance filter, per-layer recipe
call, count), not the MoE machinery itself, which ``test_gpt_oss_moe.py`` exercises.
"""

import logging
from types import SimpleNamespace

import spyre_inference.models.gpt_oss as gpt_oss


class _FakeMLPBlock:
    def __init__(self, routed_experts):
        self.experts = SimpleNamespace(routed_experts=routed_experts)


def _layer(mlp):
    return SimpleNamespace(mlp=mlp)


def test_configures_every_mlp_block_and_counts_them(monkeypatch, caplog):
    monkeypatch.setattr(gpt_oss, "MLPBlock", _FakeMLPBlock)
    calls = []
    monkeypatch.setattr(
        gpt_oss,
        "configure_spyre_moe_layer",
        lambda routed, recipe: calls.append((routed, recipe)),
    )

    first_experts, second_experts = object(), object()
    layers = (
        _layer(_FakeMLPBlock(first_experts)),
        SimpleNamespace(),  # no .mlp attribute at all
        _layer(object()),  # an MLP module that is not gpt-oss's
        _layer(_FakeMLPBlock(second_experts)),
    )

    with caplog.at_level(logging.INFO, logger="spyre_inference.models.gpt_oss"):
        configured = gpt_oss.configure_gpt_oss_moe_layers(iter(layers))

    assert configured == 2
    assert calls == [
        (first_experts, gpt_oss.GPT_OSS_MOE_RECIPE),
        (second_experts, gpt_oss.GPT_OSS_MOE_RECIPE),
    ]
    assert "configured 2 gpt-oss MoE layers" in caplog.text


def test_returns_zero_and_stays_silent_when_nothing_is_an_mlp_block(monkeypatch, caplog):
    monkeypatch.setattr(gpt_oss, "MLPBlock", _FakeMLPBlock)
    calls = []
    monkeypatch.setattr(
        gpt_oss,
        "configure_spyre_moe_layer",
        lambda routed, recipe: calls.append((routed, recipe)),
    )

    layers = [SimpleNamespace(), _layer(object())]

    with caplog.at_level(logging.INFO, logger="spyre_inference.models.gpt_oss"):
        configured = gpt_oss.configure_gpt_oss_moe_layers(layers)

    assert configured == 0
    assert calls == []
    assert "configured" not in caplog.text

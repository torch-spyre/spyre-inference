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

"""Text-backbone scoping for the config-level padding passes.

CPU-only: these pin which part of a (possibly composite) model/config the head_dim
and intermediate_size padding scopes to. A scope bug pads the vision tower or misses
the text backbone, silently corrupting weights.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from spyre_inference.custom_ops.text_backbone import (
    TEXT_WEIGHT_PREFIX,
    _language_backbones,
    is_text_weight,
    non_text_parameter_names,
    text_modules,
    text_weight_prefix,
)


def _single_config():
    hf_config = SimpleNamespace()
    return SimpleNamespace(hf_text_config=hf_config, hf_config=hf_config)


def _composite_config():
    return SimpleNamespace(hf_text_config=SimpleNamespace(), hf_config=SimpleNamespace())


def _is_linear(name, module):
    return isinstance(module, nn.Linear)


class _TinyVLM(nn.Module):
    """A composite-config model with a text backbone and a vision tower."""

    supports_multimodal = True

    def __init__(self, language_model_names=("language_model",)):
        super().__init__()
        self.language_model = nn.ModuleList([nn.Linear(4, 4, bias=False)])
        self.vision_tower = nn.ModuleList([nn.Linear(4, 4, bias=False)])
        if language_model_names is not None:
            self._language_model_names = language_model_names

    def get_language_model(self):
        return self.language_model


class _NestedVLM(nn.Module):
    """No ``_language_model_names``; the backbone only resolves through get_language_model."""

    supports_multimodal = True

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.ModuleList([nn.Linear(4, 4, bias=False)])
        self.vision_tower = nn.ModuleList([nn.Linear(4, 4, bias=False)])

    def get_language_model(self):
        return self.model.language_model


class _UnisolatableVLM(_TinyVLM):
    supports_multimodal = True

    def __init__(self):
        super().__init__(language_model_names=None)

    def get_language_model(self):
        raise NotImplementedError


class _SelfReturningVLM(_TinyVLM):
    def __init__(self):
        super().__init__(language_model_names=None)

    def get_language_model(self):
        return self


def test_text_weight_prefix_none_without_config():
    assert text_weight_prefix(None) is None


def test_text_weight_prefix_none_for_single_config():
    assert text_weight_prefix(_single_config()) is None


def test_text_weight_prefix_for_composite_config():
    assert text_weight_prefix(_composite_config()) == TEXT_WEIGHT_PREFIX


def test_is_text_weight_matches_everything_without_prefix():
    assert is_text_weight("vision_tower.weight", None)
    assert is_text_weight("anything", None)


def test_is_text_weight_matches_prefix_anywhere_in_name():
    assert is_text_weight("language_model.layers.0.weight", TEXT_WEIGHT_PREFIX)
    assert is_text_weight("model.language_model.layers.0.weight", TEXT_WEIGHT_PREFIX)
    assert not is_text_weight("vision_tower.blocks.0.weight", TEXT_WEIGHT_PREFIX)


def test_backbones_text_only_model_is_itself():
    model = nn.Linear(4, 4)
    assert _language_backbones(model) == [("", model)]


def test_backbones_from_language_model_names():
    model = _TinyVLM(language_model_names=("", "language_model"))
    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_backbones_fall_back_to_get_language_model_with_dotted_name():
    model = _NestedVLM()
    assert _language_backbones(model) == [
        ("model.language_model", model.model.language_model)
    ]


def test_backbones_unisolatable_without_names_or_get_language_model():
    assert _language_backbones(_UnisolatableVLM()) is None


def test_backbones_unisolatable_when_get_language_model_returns_self():
    assert _language_backbones(_SelfReturningVLM()) is None


def test_non_text_parameter_names_text_only_model():
    model = nn.Linear(4, 4)
    assert non_text_parameter_names(model) == set()


def test_non_text_parameter_names_isolates_the_tower():
    model = _TinyVLM()
    names = non_text_parameter_names(model)
    assert names == {n for n, _ in model.vision_tower.named_parameters(prefix="vision_tower")}
    assert names


def test_non_text_parameter_names_keeps_everything_when_unisolatable():
    model = _UnisolatableVLM()
    assert non_text_parameter_names(model) == {n for n, _ in model.named_parameters()}


def test_text_modules_single_config_scopes_everything():
    model = _TinyVLM()
    found = text_modules(model, _single_config(), _is_linear, "attention layers")
    names = {n for n, _ in found}
    assert "language_model.0" in names
    assert "vision_tower.0" in names


def test_text_modules_composite_config_scopes_to_the_backbone():
    model = _TinyVLM()
    found = text_modules(model, _composite_config(), _is_linear, "attention layers")
    assert [n for n, _ in found] == ["language_model.0"]


def test_text_modules_composite_config_dotted_backbone_name():
    model = _NestedVLM()
    found = text_modules(model, _composite_config(), _is_linear, "attention layers")
    assert [n for n, _ in found] == ["model.language_model.0"]


def test_text_modules_unisolatable_backbone_names_the_ambiguous_matches():
    model = _UnisolatableVLM()
    with pytest.raises(NotImplementedError, match="attention scales.*vision_tower.0"):
        text_modules(model, _composite_config(), _is_linear, "attention scales")


def test_text_modules_unisolatable_backbone_without_matches_is_not_an_error():
    model = _UnisolatableVLM()
    found = text_modules(
        model, _composite_config(), lambda n, m: False, "attention scales"
    )
    assert found == []


def test_text_modules_attention_instances_are_included():
    """The Transformers backend's Attention layers are not submodules; keep them."""
    model = _TinyVLM()
    attn = nn.Linear(4, 4, bias=False)
    model.attention_instances = {0: attn}
    found = text_modules(model, _composite_config(), _is_linear, "attention layers")
    names = {n for n, _ in found}
    assert "attn.0" in names
    assert "language_model.0" in names


def test_text_modules_unisolatable_backbone_keeps_attention_instances():
    model = _UnisolatableVLM()
    attn = nn.Linear(4, 4, bias=False)
    model.attention_instances = {0: attn}
    found = text_modules(model, _composite_config(), lambda n, m: m is attn, "attention layers")
    assert [n for n, _ in found] == ["attn.0"]


def test_text_modules_named_modules_win_over_attention_instances():
    """A module registered both ways is reported once, under its named_modules name."""
    model = _TinyVLM()
    attn = model.language_model[0]
    model.attention_instances = {0: attn}
    found = text_modules(model, _composite_config(), _is_linear, "attention layers")
    assert [n for n, _ in found].count("language_model.0") == 1
    assert "attn.0" not in {n for n, _ in found}

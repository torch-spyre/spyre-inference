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

"""Text-backbone scoping shared by the config-level padding passes.

CPU-only: these pin the prefix selection, the backbone isolation and the
ambiguous-tower raise that head/mlp padding rely on for composite configs.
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
    config = SimpleNamespace(model_type="gemma4")
    # A single config is its own text backbone: same object for both attributes.
    return SimpleNamespace(hf_text_config=config, hf_config=config)


def _composite_config():
    return SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="gemma4_text"),
        hf_config=SimpleNamespace(model_type="gemma4"),
    )


class TinyMultimodal(nn.Module):
    """A composite model with a language backbone and a vision tower."""

    supports_multimodal = True

    def __init__(self, language_model_names=...):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.fc = nn.Linear(4, 4)
        self.vision_tower = nn.Module()
        self.vision_tower.fc = nn.Linear(4, 4)
        if language_model_names is not ...:
            self._language_model_names = language_model_names

    def get_language_model(self):
        return self.language_model


class UnisolatableMultimodal(TinyMultimodal):
    """A composite model whose language backbone the backend cannot isolate."""

    def get_language_model(self):
        raise NotImplementedError


def test_text_weight_prefix_composite():
    assert text_weight_prefix(_composite_config()) == TEXT_WEIGHT_PREFIX


def test_text_weight_prefix_single_config():
    assert text_weight_prefix(_single_config()) is None


def test_text_weight_prefix_no_config():
    assert text_weight_prefix(None) is None


def test_is_text_weight_no_prefix_matches_everything():
    assert is_text_weight("vision_tower.fc.weight", None)


def test_is_text_weight_composite_prefix():
    assert is_text_weight("language_model.layers.0.fc.weight", TEXT_WEIGHT_PREFIX)
    assert not is_text_weight("vision_tower.fc.weight", TEXT_WEIGHT_PREFIX)


def test_is_text_weight_prefix_is_a_substring_check():
    # The padded-name walk hands raw checkpoint names to this; the backbone prefix
    # matches wherever it appears, not only at position 0.
    assert is_text_weight("model.language_model.fc.weight", TEXT_WEIGHT_PREFIX)


def test_language_backbones_text_only_model_is_itself():
    model = nn.Linear(4, 4)
    assert _language_backbones(model) == [("", model)]


def test_language_backbones_uses_declared_names():
    model = TinyMultimodal(language_model_names=["language_model"])
    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_falls_back_to_get_language_model():
    model = TinyMultimodal()  # no _language_model_names declared
    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_unisolatable_returns_none():
    model = UnisolatableMultimodal()
    assert _language_backbones(model) is None


def test_language_backbones_cannot_locate_get_language_model_returns_none():
    model = TinyMultimodal()
    outsider = nn.Linear(4, 4)  # not a submodule of the model
    model.get_language_model = lambda: outsider
    assert _language_backbones(model) is None


def test_language_backbones_language_model_is_the_model_returns_none():
    model = TinyMultimodal()
    model.get_language_model = lambda: model
    assert _language_backbones(model) is None


def test_non_text_parameter_names_text_only_model():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    assert non_text_parameter_names(model) == set()


def test_non_text_parameter_names_composite_returns_tower_params():
    model = TinyMultimodal(language_model_names=["language_model"])
    assert non_text_parameter_names(model) == {name for name, _ in model.vision_tower.named_parameters(prefix="vision_tower")}


def test_non_text_parameter_names_unisolatable_returns_every_param():
    model = UnisolatableMultimodal()
    assert non_text_parameter_names(model) == {name for name, _ in model.named_parameters()}


def test_text_modules_single_config_scopes_the_whole_model():
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))
    found = text_modules(model, _single_config(), lambda n, m: isinstance(m, nn.Linear), "layers")
    assert [name for name, _ in found] == ["0", "2"]


def test_text_modules_composite_excludes_the_tower():
    model = TinyMultimodal(language_model_names=["language_model"])
    found = text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, nn.Linear), "attention layers"
    )
    assert [name for name, _ in found] == ["language_model.fc"]


def test_text_modules_composite_names_are_prefixed():
    model = TinyMultimodal()  # get_language_model fallback path
    found = text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, nn.Linear), "attention layers"
    )
    assert [name for name, _ in found] == ["language_model.fc"]


def test_text_modules_includes_attention_instances():
    model = nn.Linear(4, 4)
    detached = nn.Linear(4, 4)  # a plain dict entry, not a registered submodule
    model.attention_instances = {7: detached}
    found = text_modules(
        model, _single_config(), lambda n, m: isinstance(m, nn.Linear), "attention layers"
    )
    assert ("attn.7", detached) in found


def test_text_modules_attention_instance_matching_a_submodule_is_not_duplicated():
    model = TinyMultimodal()
    model.attention_instances = {3: model.language_model.fc}
    found = text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, nn.Linear), "attention layers"
    )
    matches = [(name, m) for name, m in found if m is model.language_model.fc]
    assert [name for name, _ in matches] == ["language_model.fc"]


def test_text_modules_unisolatable_with_a_match_raises():
    model = UnisolatableMultimodal()
    with pytest.raises(NotImplementedError, match="attention layers may belong to an unpadded tower"):
        text_modules(
            model, _composite_config(), lambda n, m: isinstance(m, nn.Linear), "attention layers"
        )


def test_text_modules_unisolatable_without_a_match_returns_empty():
    model = UnisolatableMultimodal()
    found = text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, nn.Conv2d), "attention layers"
    )
    assert found == []


def test_text_modules_no_config_scopes_the_whole_model():
    model = nn.Linear(4, 4)
    model.attention_instances = {}
    found = text_modules(model, None, lambda n, m: isinstance(m, nn.Linear), "attention layers")
    assert [name for name, _ in found] == [""]

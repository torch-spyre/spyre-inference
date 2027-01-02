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

"""The text-backbone scoping the config-level padding passes share.

CPU-only: these cover the prefix/visibility logic that keeps head_pad and
mlp_pad from touching an unpadded vision tower, none of which touches the
device. The passes themselves (padding, weight shuffling) are covered by
test_head_pad.py / test_mlp_pad.py.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from spyre_inference.custom_ops import text_backbone
from spyre_inference.custom_ops.text_backbone import (
    TEXT_WEIGHT_PREFIX,
    _language_backbones,
    is_text_weight,
    non_text_parameter_names,
    text_modules,
    text_weight_prefix,
)


class _TextOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(2, 2)


class _Composite(nn.Module):
    """Multimodal shell: a language backbone plus an unpadded tower."""

    supports_multimodal = True

    def __init__(self):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.q_proj = nn.Linear(2, 2)
        self.vision_tower = nn.Linear(2, 2)
        self.projector = nn.Linear(2, 2)


class _CompositeWithNames(_Composite):
    _language_model_names = ["language_model"]


class _CompositeViaGetLanguageModel(_Composite):
    def get_language_model(self):
        return self.language_model


class _CompositeUnisolatable(_Composite):
    def get_language_model(self):
        raise NotImplementedError


class _CompositeModelAsOwnBackbone(_Composite):
    def get_language_model(self):
        return self


def _composite_config():
    return SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace())


def _single_config():
    cfg = SimpleNamespace()
    return SimpleNamespace(hf_config=cfg, hf_text_config=cfg)


def _is_linear(name, module):
    return isinstance(module, nn.Linear)


def test_text_weight_prefix_none_config():
    assert text_weight_prefix(None) is None


def test_text_weight_prefix_single_config():
    assert text_weight_prefix(_single_config()) is None


def test_text_weight_prefix_composite_config():
    assert text_weight_prefix(_composite_config()) == TEXT_WEIGHT_PREFIX == "language_model."


def test_is_text_weight_without_prefix():
    assert is_text_weight("vision_tower.weight", None)
    assert is_text_weight("anything", None)


def test_is_text_weight_with_prefix():
    assert is_text_weight("language_model.layers.0.q_proj.weight", TEXT_WEIGHT_PREFIX)
    assert not is_text_weight("vision_tower.weight", TEXT_WEIGHT_PREFIX)
    assert not is_text_weight("projector.weight", TEXT_WEIGHT_PREFIX)


def test_language_backbones_text_only_model_is_its_own_backbone():
    model = _TextOnly()
    assert _language_backbones(model) == [("", model)]


def test_language_backbones_prefers_underscored_names():
    model = _CompositeWithNames()
    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_ignores_falsy_names():
    model = _CompositeViaGetLanguageModel()
    model._language_model_names = ["", None]
    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_falls_back_to_get_language_model():
    model = _CompositeViaGetLanguageModel()
    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_unisolatable_returns_none():
    assert _language_backbones(_CompositeUnisolatable()) is None


def test_language_backbones_model_as_its_own_backbone_returns_none():
    # get_language_model() returning the model itself gives the identity loop no
    # submodule to anchor to, so the backbone counts as unisolatable.
    assert _language_backbones(_CompositeModelAsOwnBackbone()) is None


def test_non_text_parameter_names_composite_keeps_only_the_tower():
    model = _CompositeWithNames()
    assert non_text_parameter_names(model) == {
        "vision_tower.weight",
        "vision_tower.bias",
        "projector.weight",
        "projector.bias",
    }


def test_non_text_parameter_names_unisolatable_returns_everything():
    model = _CompositeUnisolatable()
    assert non_text_parameter_names(model) == {n for n, _ in model.named_parameters()}


def test_text_modules_single_config_sees_the_whole_model():
    model = _Composite()
    found = dict(text_modules(model, _single_config(), _is_linear, "linears"))
    assert set(found) == {
        "language_model.q_proj",
        "vision_tower",
        "projector",
    }


def test_text_modules_none_config_treats_everything_as_text():
    model = _TextOnly()
    found = dict(text_modules(model, None, _is_linear, "linears"))
    assert set(found) == {"q_proj"}


def test_text_modules_composite_scopes_to_the_backbone():
    model = _CompositeWithNames()
    found = dict(text_modules(model, _composite_config(), _is_linear, "linears"))
    assert set(found) == {"language_model.q_proj"}


def test_text_modules_composite_via_get_language_model():
    model = _CompositeViaGetLanguageModel()
    found = dict(text_modules(model, _composite_config(), _is_linear, "linears"))
    assert set(found) == {"language_model.q_proj"}


def test_text_modules_unisolatable_backbone_raising_match_raises():
    model = _CompositeUnisolatable()
    with pytest.raises(NotImplementedError, match="vision_tower"):
        text_modules(model, _composite_config(), _is_linear, "attention layers")


def test_text_modules_unisolatable_backbone_quiet_match_is_empty():
    model = _CompositeUnisolatable()
    assert (
        text_modules(model, _composite_config(), lambda n, m: isinstance(m, nn.Conv2d), "convs")
        == []
    )


def test_text_modules_includes_attention_instances_dict():
    model = _CompositeWithNames()
    loose = nn.Linear(2, 2)  # kept in attention_instances, never registered on the module
    model.attention_instances = {0: loose}
    found = dict(text_modules(model, _composite_config(), _is_linear, "linears"))
    assert found["attn.0"] is loose
    assert "language_model.q_proj" in found


def test_text_modules_attention_instances_do_not_duplicate_named_modules():
    model = _CompositeWithNames()
    model.attention_instances = {0: model.language_model.q_proj}
    found = text_modules(model, _composite_config(), _is_linear, "linears")
    names = [n for n, _ in found]
    assert names.count("language_model.q_proj") == 1
    assert "attn.0" not in names

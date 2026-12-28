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

"""Test the text-backbone scoping in spyre_inference.custom_ops.text_backbone.

These helpers decide which part of a (possibly composite) checkpoint the padding
passes may touch, so they run on the host before any module is built and need no
device.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn


class _Composite(nn.Module):
    supports_multimodal = True

    def __init__(self):
        super().__init__()
        self.language_model = nn.Sequential(
            nn.Linear(2, 2),
            nn.Linear(2, 2),
        )
        self.vision_tower = nn.Linear(2, 2)
        self.projector = nn.Linear(2, 2)


def _composite_config():
    return SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace())


def _single_config():
    config = SimpleNamespace()
    config.hf_config = config.hf_text_config = SimpleNamespace()
    return config


def _backbones(model):
    from spyre_inference.custom_ops import text_backbone

    return text_backbone._language_backbones(model)


def test_language_backbones_text_only_model_is_its_own_backbone():
    model = nn.Sequential(nn.Linear(2, 2))
    assert _backbones(model) == [("", model)]


def test_language_backbones_ignores_multimodal_names_of_a_text_only_model():
    model = nn.Sequential(nn.Linear(2, 2))
    model._language_model_names = ["0"]
    assert _backbones(model) == [("", model)]


def test_language_backbones_from_language_model_names():
    model = _Composite()
    model._language_model_names = ["language_model"]
    assert _backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_filters_empty_language_model_names():
    model = _Composite()
    model._language_model_names = ["", "language_model"]
    assert _backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_empty_names_fall_back_to_get_language_model():
    class Composite(_Composite):
        _language_model_names = ["", None]

        def get_language_model(self):
            return self.language_model

    model = Composite()
    assert _backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_none_names_fall_back_to_get_language_model():
    class Composite(_Composite):
        _language_model_names = None

        def get_language_model(self):
            return self.language_model

    model = Composite()
    assert _backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_returns_every_named_scope():
    class Composite(_Composite):
        def __init__(self):
            super().__init__()
            self.mm_language_model = nn.Linear(2, 2)

    model = Composite()
    model._language_model_names = ["language_model", "mm_language_model"]
    assert _backbones(model) == [
        ("language_model", model.language_model),
        ("mm_language_model", model.mm_language_model),
    ]


def test_language_backbones_from_get_language_model_scan():
    class Composite(_Composite):
        def get_language_model(self):
            return self.language_model

    model = Composite()
    assert _backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_get_language_model_returning_the_model_is_unisolatable():
    class Composite(_Composite):
        def get_language_model(self):
            return self

    assert _backbones(Composite()) is None


def test_language_backbones_get_language_model_detached_module_is_unisolatable():
    class Composite(_Composite):
        def get_language_model(self):
            return nn.Linear(2, 2)

    assert _backbones(Composite()) is None


def test_language_backbones_get_language_model_raising_not_implemented_is_unisolatable():
    class Composite(_Composite):
        def get_language_model(self):
            raise NotImplementedError

    assert _backbones(Composite()) is None


def test_text_weight_prefix_none_for_single_config():
    from spyre_inference.custom_ops import text_backbone

    config = SimpleNamespace()
    config.hf_config = config.hf_text_config = SimpleNamespace()
    assert text_backbone.text_weight_prefix(config) is None


def test_text_weight_prefix_set_for_composite_config():
    from spyre_inference.custom_ops import text_backbone

    assert text_backbone.text_weight_prefix(_composite_config()) == text_backbone.TEXT_WEIGHT_PREFIX


def test_text_weight_prefix_none_without_a_model_config():
    from spyre_inference.custom_ops import text_backbone

    assert text_backbone.text_weight_prefix(None) is None


def test_is_text_weight_keeps_everything_without_a_prefix():
    from spyre_inference.custom_ops import text_backbone

    assert text_backbone.is_text_weight("vision_tower.weight", None)


def test_is_text_weight_filters_to_the_prefix():
    from spyre_inference.custom_ops import text_backbone

    prefix = text_backbone.TEXT_WEIGHT_PREFIX
    assert text_backbone.is_text_weight("language_model.layers.0.mlp.weight", prefix)
    assert not text_backbone.is_text_weight("vision_tower.weight", prefix)
    # Substring semantics, not a path-component match.
    assert text_backbone.is_text_weight("model.language_model.layers.0.weight", prefix)


def test_non_text_parameter_names_empty_for_a_text_only_model():
    from spyre_inference.custom_ops import text_backbone

    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    assert text_backbone.non_text_parameter_names(model) == set()


def test_non_text_parameter_names_returns_the_tower_parameters():
    from spyre_inference.custom_ops import text_backbone

    model = _Composite()
    model._language_model_names = ["language_model"]
    assert text_backbone.non_text_parameter_names(model) == {
        "vision_tower.weight",
        "vision_tower.bias",
        "projector.weight",
        "projector.bias",
    }


def test_non_text_parameter_names_unisolatable_backbone_is_conservative():
    from spyre_inference.custom_ops import text_backbone

    class Composite(_Composite):
        def get_language_model(self):
            raise NotImplementedError

    model = Composite()
    assert text_backbone.non_text_parameter_names(model) == {
        name for name, _ in model.named_parameters()
    }


def test_text_modules_single_config_scopes_the_whole_model():
    from spyre_inference.custom_ops import text_backbone

    model = _Composite()
    found = text_backbone.text_modules(
        model, _single_config(), lambda n, m: isinstance(m, nn.Linear), "attention layers"
    )
    names = {name for name, _ in found}
    assert {"vision_tower", "projector"} <= names
    assert any(name.startswith("language_model.") for name in names)


def test_text_modules_composite_config_scopes_to_the_language_backbone():
    from spyre_inference.custom_ops import text_backbone

    model = _Composite()
    model._language_model_names = ["language_model"]
    found = text_backbone.text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, nn.Linear), "attention layers"
    )
    names = {name for name, _ in found}
    assert names == {f"language_model.{i}" for i in range(2)}


def test_text_modules_composite_config_unisolatable_backbone_raises():
    from spyre_inference.custom_ops import text_backbone

    class Composite(_Composite):
        def get_language_model(self):
            raise NotImplementedError

    model = Composite()
    with pytest.raises(NotImplementedError) as excinfo:
        text_backbone.text_modules(
            model, _composite_config(), lambda n, m: isinstance(m, nn.Linear), "attention scales"
        )
    message = str(excinfo.value)
    assert "attention scales" in message
    assert "vision_tower" in message
    assert "language_model.0" in message
    assert type(model).__name__ in message


def test_text_modules_composite_config_unisolatable_backbone_without_matches_returns_empty():
    from spyre_inference.custom_ops import text_backbone

    class Composite(_Composite):
        def get_language_model(self):
            raise NotImplementedError

    model = Composite()
    found = text_backbone.text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, nn.Conv2d), "attention scales"
    )
    assert found == []


def test_text_modules_merges_attention_instances_unseen_by_named_modules():
    from spyre_inference.custom_ops import text_backbone

    class Composite(_Composite):
        supports_multimodal = True

        def __init__(self):
            super().__init__()
            # A registered tower fails the match, so only the unregistered
            # attention instance is found.
            self.language_model = nn.LayerNorm(2)
            self.vision_tower = nn.LayerNorm(2)
            self.projector = nn.LayerNorm(2)

        def get_language_model(self):
            raise NotImplementedError

    model = Composite()
    attn = nn.Linear(2, 2)
    model.attention_instances = {7: attn}
    found = text_backbone.text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, nn.Linear), "attention layers"
    )
    assert found == [("attn.7", attn)]


def test_text_modules_attention_instance_keeps_its_scoped_name():
    from spyre_inference.custom_ops import text_backbone

    model = _Composite()
    model._language_model_names = ["language_model"]
    shared = model.language_model[0]
    model.attention_instances = {3: shared}
    found = text_backbone.text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, nn.Linear), "attention layers"
    )
    matches = [name for name, module in found if module is shared]
    assert matches == ["language_model.0"]


def test_text_modules_deduplicates_a_module_reached_from_two_scopes():
    from spyre_inference.custom_ops import text_backbone

    model = _Composite()
    model._language_model_names = ["language_model", "language_model"]
    found = text_backbone.text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, nn.Linear), "attention layers"
    )
    names = [name for name, _ in found]
    assert sorted(names) == ["language_model.0", "language_model.1"]

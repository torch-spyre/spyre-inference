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

"""The text-backbone scoping helpers every config-level padding pass goes through.

``head_pad`` and ``mlp_pad`` scope every weight and module they touch through
``text_backbone``. A mistake here either corrupts an unpadded vision tower or
spares a padded backbone, so the scoping rules (and the ``NotImplementedError``
when a composite model's language model cannot be isolated) are tested directly.
CPU-only, like the passes themselves.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models.interfaces import SupportsMultiModal

from spyre_inference.custom_ops import text_backbone
from spyre_inference.custom_ops.text_backbone import (
    TEXT_WEIGHT_PREFIX,
    is_text_weight,
    non_text_parameter_names,
    text_modules,
    text_weight_prefix,
)

_MM_CONFIG = SimpleNamespace(mm_encoder_only=False)
_VLLM_CONFIG = SimpleNamespace(
    model_config=SimpleNamespace(get_multimodal_config=lambda: _MM_CONFIG)
)


class _LanguageModel(torch.nn.Module):
    """Language-model-shaped: the fallback checks for embed_input_ids and forward."""

    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(2, 2)

    def embed_input_ids(self, input_ids):
        return self.q_proj(input_ids)

    def forward(self, input_ids, positions=None):
        return self.q_proj(input_ids)


class _VisionTower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(2, 2)


class _PlainModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(2, 2)


class _Composite(torch.nn.Module, SupportsMultiModal):
    pass


def _composite(mark_language_model=True):
    model = _Composite()
    model.vision_tower = _VisionTower()
    if mark_language_model:
        with model._mark_language_model(_VLLM_CONFIG):
            model.language_model = _LanguageModel()
    else:
        model.language_model = _LanguageModel()
    return model


def _unisolatable():
    """A composite whose get_language_model() finds no language model anywhere."""
    model = _Composite()
    model.vision_tower = _VisionTower()
    return model


def _single_config():
    cfg = SimpleNamespace()
    return SimpleNamespace(hf_config=cfg, hf_text_config=cfg)


def _composite_config():
    return SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace())


def _linear_names(found):
    return [name for name, _ in found]


def test_text_weight_prefix_returns_none_without_a_config():
    assert text_weight_prefix(None) is None


def test_text_weight_prefix_single_config_returns_none():
    assert text_weight_prefix(_single_config()) is None


def test_text_weight_prefix_composite_config_returns_the_prefix():
    assert text_weight_prefix(_composite_config()) == TEXT_WEIGHT_PREFIX


def test_is_text_weight_matches_everything_without_a_prefix():
    assert is_text_weight("vision_tower.q_proj.weight", None)


def test_is_text_weight_scopes_to_the_backbone_prefix():
    assert is_text_weight("model.language_model.q_proj.weight", TEXT_WEIGHT_PREFIX)
    assert not is_text_weight("model.vision_tower.q_proj.weight", TEXT_WEIGHT_PREFIX)


def test_language_backbones_text_only_model_is_the_model_itself():
    model = _PlainModule()
    assert text_backbone._language_backbones(model) == [("", model)]


def test_language_backbones_uses_the_marked_names():
    model = _composite()
    assert text_backbone._language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_falls_back_to_get_language_model():
    model = _composite(mark_language_model=False)
    assert text_backbone._language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_returns_none_when_no_language_model_exists():
    model = _unisolatable()
    assert text_backbone._language_backbones(model) is None


def test_language_backbones_returns_none_when_get_language_model_returns_a_detached_module():
    class Detached(_Composite):
        def get_language_model(self):
            return torch.nn.Module()

    model = Detached()
    model.vision_tower = _VisionTower()
    assert text_backbone._language_backbones(model) is None


def test_language_backbones_returns_none_when_get_language_model_returns_the_model_itself():
    class SelfModel(_Composite):
        def get_language_model(self):
            return self

    model = SelfModel()
    model.vision_tower = _VisionTower()
    assert text_backbone._language_backbones(model) is None


def test_non_text_parameter_names_empty_for_text_only_model():
    assert non_text_parameter_names(_PlainModule()) == set()


def test_non_text_parameter_names_returns_the_tower_parameters():
    model = _composite()
    assert non_text_parameter_names(model) == {
        "vision_tower.q_proj.weight",
        "vision_tower.q_proj.bias",
    }


def test_non_text_parameter_names_returns_all_parameters_when_unisolatable():
    model = _unisolatable()
    assert non_text_parameter_names(model) == {name for name, _ in model.named_parameters()}


def test_text_modules_single_config_scans_the_whole_model():
    model = _composite()
    found = text_modules(
        model, _single_config(), lambda n, m: isinstance(m, torch.nn.Linear), "attention layers"
    )
    names = _linear_names(found)
    assert "language_model.q_proj" in names
    assert "vision_tower.q_proj" in names


def test_text_modules_composite_config_excludes_the_tower():
    model = _composite()
    found = text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, torch.nn.Linear), "attention layers"
    )
    names = _linear_names(found)
    assert "language_model.q_proj" in names
    assert not any(name.startswith("vision_tower") for name in names)


def test_text_modules_with_no_model_config_scans_everything():
    model = _composite()
    found = text_modules(
        model, None, lambda n, m: isinstance(m, torch.nn.Linear), "attention layers"
    )
    names = _linear_names(found)
    assert "language_model.q_proj" in names
    assert "vision_tower.q_proj" in names


def test_text_modules_raises_when_unisolatable_and_a_match_hits_the_tower():
    model = _unisolatable()
    with pytest.raises(NotImplementedError, match="cannot isolate its language model") as exc:
        text_modules(
            model,
            _composite_config(),
            lambda n, m: isinstance(m, _VisionTower),
            "attention layers",
        )
    message = str(exc.value)
    assert "attention layers" in message
    assert "vision_tower" in message


def test_text_modules_returns_nothing_when_unisolatable_and_nothing_matches():
    model = _unisolatable()
    found = text_modules(model, _composite_config(), lambda n, m: False, "RoPE modules")
    assert found == []


def test_text_modules_merges_attention_instances():
    model = _composite()
    attn = torch.nn.Linear(2, 2)  # the Transformers backend's Attention layers: not submodules
    model.attention_instances = {0: attn}
    found = text_modules(model, _composite_config(), lambda n, m: m is attn, "attention layers")
    assert found == [("attn.0", attn)]


def test_text_modules_attention_instances_do_not_shadow_named_modules():
    model = _composite()
    attn = model.language_model.q_proj
    model.attention_instances = {7: attn}
    found = text_modules(model, _composite_config(), lambda n, m: m is attn, "attention layers")
    assert found == [("language_model.q_proj", attn)]

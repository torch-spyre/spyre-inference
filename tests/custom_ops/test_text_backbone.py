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

"""The text-backbone scoping helpers the padding passes (head_dim, intermediate_size)
use to keep the rewrite off a composite model's tower. No GPU needed; the padding
passes silently corrupt a tower they mis-scope, so the seams get direct tests rather
than only the monkeypatched call sites."""

from types import SimpleNamespace

import pytest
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
    cfg = SimpleNamespace()
    return SimpleNamespace(hf_config=cfg, hf_text_config=cfg)


def _composite_config():
    return SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace())


class _Composite(nn.Module):
    """A multimodal-shaped module: a language backbone beside a tower."""

    supports_multimodal = True

    def __init__(self):
        super().__init__()
        self.language_model = nn.Sequential(nn.Linear(2, 2))
        self.vision_tower = nn.Sequential(nn.Linear(2, 2))

    def get_language_model(self):
        return self.language_model


class _Unisolatable(_Composite):
    def get_language_model(self):
        raise NotImplementedError


def test_text_weight_prefix_single_config_is_none():
    assert text_weight_prefix(_single_config()) is None


def test_text_weight_prefix_composite_is_language_model():
    assert text_weight_prefix(_composite_config()) == TEXT_WEIGHT_PREFIX


def test_text_weight_prefix_none_config_is_none():
    assert text_weight_prefix(None) is None


def test_is_text_weight_no_prefix_matches_everything():
    assert is_text_weight("vision_tower.0.weight", None)


def test_is_text_weight_prefix_matches_only_the_backbone():
    assert is_text_weight("language_model.layers.0.self_attn.q_proj.weight", TEXT_WEIGHT_PREFIX)
    assert not is_text_weight("vision_tower.encoder.0.q_proj.weight", TEXT_WEIGHT_PREFIX)


def test_language_backbones_plain_module_is_itself():
    model = nn.Sequential(nn.Linear(2, 2))
    assert _language_backbones(model) == [("", model)]


def test_language_backbones_reads_marked_language_model_names():
    model = _Composite()
    model._language_model_names = ("language_model",)
    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_marked_names_ignore_empty_entries():
    model = _Composite()
    model._language_model_names = ("",)
    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_falls_back_to_get_language_model():
    model = _Composite()
    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_unresolvable_get_language_model_is_none():
    model = _Unisolatable()
    assert _language_backbones(model) is None


def test_language_backbones_non_submodule_language_model_is_none():
    model = _Composite()
    model.get_language_model = lambda: nn.Linear(2, 2)
    assert _language_backbones(model) is None


def test_language_backbones_language_model_is_the_model_itself_is_none():
    model = _Composite()
    model.get_language_model = lambda: model
    assert _language_backbones(model) is None


def test_non_text_parameter_names_real_composite_split():
    model = _Composite()
    model._language_model_names = ("language_model",)
    assert non_text_parameter_names(model) == {
        "vision_tower.0.weight",
        "vision_tower.0.bias",
    }


def test_non_text_parameter_names_unisolatable_keeps_everything():
    model = _Unisolatable()
    assert non_text_parameter_names(model) == {n for n, _ in model.named_parameters()}


def test_text_modules_single_config_scopes_the_whole_model():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    found = text_modules(model, _single_config(), lambda n, m: isinstance(m, nn.Linear), "linears")
    assert [n for n, _ in found] == ["0", "1"]


def test_text_modules_composite_scopes_to_the_language_model():
    model = _Composite()
    model._language_model_names = ("language_model",)
    found = text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, nn.Linear), "linears"
    )
    assert [n for n, _ in found] == ["language_model.0"]


def test_text_modules_composite_without_marked_names_scopes_to_the_language_model():
    model = _Composite()
    found = text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, nn.Linear), "linears"
    )
    assert [n for n, _ in found] == ["language_model.0"]


def test_text_modules_unisolatable_with_a_match_raises():
    model = _Unisolatable()
    with pytest.raises(NotImplementedError, match=r"attention layers.*vision_tower\.0"):
        text_modules(
            model, _composite_config(), lambda n, m: isinstance(m, nn.Linear), "attention layers"
        )


def test_text_modules_unisolatable_without_a_match_is_empty():
    model = _Unisolatable()
    found = text_modules(model, _composite_config(), lambda n, m: False, "attention layers")
    assert found == []


def test_text_modules_attention_instances_are_included_with_attn_names():
    model = nn.Sequential(nn.Linear(2, 2))
    attn = nn.Linear(2, 2)
    model.attention_instances = {0: attn}
    found = text_modules(model, _single_config(), lambda n, m: m is attn, "attention layers")
    assert [n for n, _ in found] == ["attn.0"]


def test_text_modules_attention_instances_do_not_duplicate_named_modules():
    model = nn.Sequential(nn.Linear(2, 2))
    model.attention_instances = {0: model[0]}
    found = text_modules(
        model, _single_config(), lambda n, m: isinstance(m, nn.Linear), "linears"
    )
    assert [n for n, _ in found] == ["0"]

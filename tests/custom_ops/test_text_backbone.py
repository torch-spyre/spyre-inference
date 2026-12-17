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

"""Direct unit tests for `spyre_inference/custom_ops/text_backbone.py`.

Every head/MLP-padding pass scopes itself through `text_modules` so it can tell
the padded text backbone from an unpadded vision tower, and through
`non_text_parameter_names` so a host-side load skips text weights the loader
padded. The passes are tested through their callers (test_head_pad.py,
test_mlp_pad.py) with a composite model, which covers the marked path, but
nothing executes this module's own branches directly: tests monkeypatch
`_language_backbones`, and the unisolatable-backbone `NotImplementedError` --
the guard that keeps a padded model from reaching an unpadded tower -- is never
raised on purpose anywhere. These cover those branches with minimal fakes.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from spyre_inference.custom_ops import text_backbone
from spyre_inference.custom_ops.text_backbone import (
    TEXT_WEIGHT_PREFIX,
    is_text_weight,
    non_text_parameter_names,
    text_modules,
    text_weight_prefix,
)

# A composite config, for which only the language backbone was padded.
_COMPOSITE = SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace())


def _single(cfg):
    return SimpleNamespace(hf_config=cfg, hf_text_config=cfg)


def _marked_composite() -> torch.nn.Module:
    """The `_mark_language_model` shape: names the marked child and nothing else."""

    class _Composite(nn.Module):
        supports_multimodal = True

        def __init__(self):
            super().__init__()
            self.language_model = nn.Linear(2, 2)
            self.vision_tower = nn.Linear(2, 2)
            self.projector = nn.Linear(2, 2)
            self._language_model_names = ["language_model"]

    return _Composite()


class _FallbackComposite(nn.Module):
    """No `_language_model_names`; `get_language_model` answers instead."""

    supports_multimodal = True

    def __init__(self):
        super().__init__()
        self.language_model = nn.Linear(2, 2)
        self.vision_tower = nn.Linear(2, 2)

    def get_language_model(self):
        return self.language_model


class _UnisolatableComposite(nn.Module):
    """Neither marked nor a usable `get_language_model`."""

    supports_multimodal = True

    def __init__(self):
        super().__init__()
        self.language_model = nn.Linear(2, 2)
        self.vision_tower = nn.Linear(2, 2)

    def get_language_model(self):
        raise NotImplementedError


class _SelfReturningComposite(_UnisolatableComposite):
    """`get_language_model` answers with the model itself, which isolates nothing."""

    def get_language_model(self):
        return self


class _UnregisteredComposite(_UnisolatableComposite):
    """`get_language_model` answers with a module that is no child of this one."""

    def get_language_model(self):
        return nn.Linear(2, 2)


# ---------------------------------------------------------------------------
# text_weight_prefix
# ---------------------------------------------------------------------------


def test_text_weight_prefix_is_none_for_a_single_config():
    cfg = SimpleNamespace()
    assert text_weight_prefix(_single(cfg)) is None


def test_text_weight_prefix_is_none_without_a_config():
    assert text_weight_prefix(None) is None


def test_text_weight_prefix_marks_a_composite_config():
    assert TEXT_WEIGHT_PREFIX == "language_model."
    assert text_weight_prefix(_COMPOSITE) == TEXT_WEIGHT_PREFIX


# ---------------------------------------------------------------------------
# is_text_weight
# ---------------------------------------------------------------------------


def test_is_text_weight_accepts_everything_without_a_prefix():
    assert is_text_weight("vision_tower.layers.0.weight", None)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("language_model.model.layers.0.self_attn.q_proj.weight", True),
        ("language_model.embed_tokens.weight", True),
        ("vision_tower.encoder.layers.0.self_attn.q_proj.weight", False),
        ("projector.weight", False),
    ],
)
def test_is_text_weight_scopes_to_the_prefixed_backbone(name, expected):
    assert is_text_weight(name, TEXT_WEIGHT_PREFIX) is expected


# ---------------------------------------------------------------------------
# _language_backbones
# ---------------------------------------------------------------------------


def test_language_backbones_scopes_a_text_only_model_to_itself():
    model = nn.Sequential(nn.Linear(2, 2))
    assert text_backbone._language_backbones(model) == [("", model)]


def test_language_backbones_uses_the_marked_names():
    model = _marked_composite()
    assert text_backbone._language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_falls_back_to_get_language_model():
    model = _FallbackComposite()
    assert text_backbone._language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_ignores_an_empty_marks_list():
    model = _FallbackComposite()
    model._language_model_names = []
    assert text_backbone._language_backbones(model) == [("language_model", model.language_model)]


@pytest.mark.parametrize(
    "cls",
    [_UnisolatableComposite, _SelfReturningComposite, _UnregisteredComposite],
    ids=["get_language_model_raises", "get_language_model_returns_the_model", "unregistered"],
)
def test_language_backbones_reports_an_unisolatable_backbone(cls):
    assert text_backbone._language_backbones(cls()) is None


# ---------------------------------------------------------------------------
# non_text_parameter_names
# ---------------------------------------------------------------------------


def test_non_text_parameter_names_is_empty_for_a_text_only_model():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    assert non_text_parameter_names(model) == set()


def test_non_text_parameter_names_excludes_the_marked_backbone():
    model = _marked_composite()
    assert non_text_parameter_names(model) == {
        "vision_tower.weight",
        "vision_tower.bias",
        "projector.weight",
        "projector.bias",
    }


def test_non_text_parameter_names_excludes_the_backbone_get_language_model_finds():
    model = _FallbackComposite()
    assert non_text_parameter_names(model) == {"vision_tower.weight", "vision_tower.bias"}


def test_non_text_parameter_names_is_conservative_when_the_backbone_cannot_be_isolated():
    model = _UnisolatableComposite()
    assert non_text_parameter_names(model) == {name for name, _ in model.named_parameters()}


# ---------------------------------------------------------------------------
# text_modules
# ---------------------------------------------------------------------------


def _match_linear(name, module):
    return isinstance(module, nn.Linear)


def test_text_modules_scans_a_single_config_whole():
    model = _marked_composite()  # irrelevant: a single config scopes to the whole model
    cfg = _single(SimpleNamespace())
    names = [n for n, _ in text_modules(model, cfg, _match_linear, "linears")]
    assert names == [
        "language_model",
        "vision_tower",
        "projector",
    ]


def test_text_modules_skips_the_tower_of_a_marked_composite():
    model = _marked_composite()
    found = dict(text_modules(model, _COMPOSITE, _match_linear, "linears"))
    assert set(found) == {"language_model"}
    assert found["language_model"] is model.language_model


def test_text_modules_raises_when_a_match_may_belong_to_the_tower():
    model = _UnisolatableComposite()
    with pytest.raises(
        NotImplementedError, match=r"attention scales.*language_model.*vision_tower"
    ):
        text_modules(model, _COMPOSITE, _match_linear, "attention scales")


def test_text_modules_returns_nothing_when_no_module_matches_an_unisolatable_backbone():
    model = _UnisolatableComposite()
    assert text_modules(model, _COMPOSITE, lambda n, m: False, "linears") == []


def test_text_modules_sees_the_backend_attention_dict_of_a_single_config():
    model = nn.Module()
    layer = nn.Linear(2, 2)
    model.attention_instances = {0: layer}
    cfg = _single(SimpleNamespace())
    assert text_modules(model, cfg, lambda n, m: m is layer, "attention layers") == [
        ("attn.0", layer)
    ]


def test_text_modules_sees_the_backend_attention_dict_of_an_unisolatable_backbone():
    """`named_modules()` never reaches the dict, and the dict alone cannot raise."""
    model = _UnisolatableComposite()
    layer = nn.Linear(2, 2)
    model.attention_instances = {3: layer}
    assert text_modules(model, _COMPOSITE, lambda n, m: m is layer, "attention layers") == [
        ("attn.3", layer)
    ]


def test_text_modules_keeps_the_scoped_name_for_a_module_in_both_places():
    model = _FallbackComposite()
    layer = model.language_model
    model.attention_instances = {0: layer}
    found = text_modules(model, _COMPOSITE, lambda n, m: m is layer, "linears")
    assert found == [("language_model", layer)]

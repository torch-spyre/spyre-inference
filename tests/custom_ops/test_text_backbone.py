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

"""Scope the config-level padding passes to a composite model's text backbone.

CPU-only: the isolation logic runs wherever model load runs. The head-padding
and MLP-padding suites cover the passes driven through these helpers; this file
covers the real backbone isolation itself, which those suites monkeypatch out.
"""

from types import SimpleNamespace

import pytest
import torch

from spyre_inference.custom_ops import text_backbone
from spyre_inference.custom_ops.text_backbone import (
    TEXT_WEIGHT_PREFIX,
    is_text_weight,
    non_text_parameter_names,
    text_modules,
    text_weight_prefix,
)


def _single_config():
    cfg = object()
    return SimpleNamespace(hf_config=cfg, hf_text_config=cfg)


def _composite_config():
    return SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace())


class _FakeAttention(torch.nn.Module):
    pass


def _attention_block():
    block = torch.nn.Module()
    block.q_proj = torch.nn.Linear(4, 4)
    return block


_MM_CONFIG = SimpleNamespace(mm_encoder_only=False)
_MM_VLLM_CONFIG = SimpleNamespace(
    model_config=SimpleNamespace(
        multimodal_config=_MM_CONFIG, get_multimodal_config=lambda: _MM_CONFIG
    )
)


def _marked_model():
    """A composite multimodal model with its language model marked by vLLM."""
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Composite(torch.nn.Module, SupportsMultiModal):
        pass

    model = _Composite()
    model.vision_tower = _attention_block()
    with model._mark_language_model(_MM_VLLM_CONFIG):
        model.language_model = _attention_block()
    return model


def _unmarked_model(get_language_model):
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Unmarked(torch.nn.Module, SupportsMultiModal):
        pass

    model = _Unmarked()
    model.vision_tower = _attention_block()
    model.language_model = _attention_block()
    if get_language_model is not None:
        model.get_language_model = get_language_model(model)
    return model


def _unisolatable_model():
    def get_language_model(_model):
        def raise_not_implemented():
            raise NotImplementedError

        return raise_not_implemented

    return _unmarked_model(get_language_model)


def test_text_weight_prefix_none_when_model_config_is_none():
    assert text_weight_prefix(None) is None


def test_text_weight_prefix_none_for_single_config():
    assert text_weight_prefix(_single_config()) is None


def test_text_weight_prefix_set_for_composite_config():
    assert text_weight_prefix(_composite_config()) == TEXT_WEIGHT_PREFIX


def test_is_text_weight_without_prefix_matches_every_name():
    assert is_text_weight("vision_tower.q_proj.weight", None)


def test_is_text_weight_with_prefix_matches_names_containing_it():
    assert is_text_weight("model.language_model.q_proj.weight", TEXT_WEIGHT_PREFIX)
    assert not is_text_weight("vision_tower.q_proj.weight", TEXT_WEIGHT_PREFIX)


def test_language_backbones_non_multimodal_model_is_its_own_backbone():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    assert text_backbone._language_backbones(model) == [("", model)]


def test_language_backbones_uses_the_marked_names():
    model = _marked_model()
    assert text_backbone._language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_falls_back_to_get_language_model():
    model = _unmarked_model(lambda m: lambda: m.language_model)
    assert text_backbone._language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_none_when_get_language_model_raises():
    model = _unisolatable_model()
    assert text_backbone._language_backbones(model) is None


def test_language_backbones_none_when_language_model_is_detached():
    model = _unmarked_model(lambda m: lambda: torch.nn.Module())
    assert text_backbone._language_backbones(model) is None


def test_non_text_parameter_names_text_only_model_is_empty():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    assert non_text_parameter_names(model) == set()


def test_non_text_parameter_names_excludes_the_marked_backbone():
    model = _marked_model()
    names = non_text_parameter_names(model)
    assert names == {f"vision_tower.q_proj.{suffix}" for suffix in ("weight", "bias")}


def test_non_text_parameter_names_unisolatable_backbone_keeps_everything():
    model = _unisolatable_model()
    assert non_text_parameter_names(model) == {name for name, _ in model.named_parameters()}


def test_text_modules_single_config_scans_the_whole_model():
    model = _marked_model()
    found = text_modules(
        model, _single_config(), lambda name, _: name.endswith("q_proj"), "attention layers"
    )
    assert {name for name, _ in found} == {"vision_tower.q_proj", "language_model.q_proj"}


def test_text_modules_composite_config_scopes_to_the_language_backbone():
    model = _marked_model()
    found = text_modules(
        model,
        _composite_config(),
        lambda name, _: name.endswith("q_proj"),
        "attention layers",
    )
    assert {name for name, _ in found} == {"language_model.q_proj"}


def test_text_modules_composite_config_non_multimodal_model_scans_the_whole_model():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    found = text_modules(model, _composite_config(), lambda name, _: name.endswith("0"), "MLPs")
    assert {name for name, _ in found} == {"0"}


def test_text_modules_unisolatable_backbone_raises_with_the_ambiguous_names():
    model = _unisolatable_model()

    with pytest.raises(NotImplementedError) as excinfo:
        text_modules(
            model, _composite_config(), lambda name, _: name.endswith("q_proj"), "attention layers"
        )

    message = str(excinfo.value)
    assert "cannot isolate" in message
    assert "attention layers" in message
    assert "language_model.q_proj" in message
    assert "vision_tower.q_proj" in message


def test_text_modules_unisolatable_backbone_without_a_match_returns_empty():
    model = _unisolatable_model()
    found = text_modules(
        model, _composite_config(), lambda name, _: name.endswith("no_such_module"), "MLPs"
    )
    assert found == []


def test_text_modules_covers_attention_instances_the_walk_cannot_reach():
    model = _marked_model()
    detached = _FakeAttention()
    model.attention_instances = {3: detached}

    found = text_modules(
        model,
        _composite_config(),
        lambda name, module: isinstance(module, _FakeAttention),
        "attention layers",
    )

    assert found == [("attn.3", detached)]


def test_text_modules_does_not_duplicate_attention_instances_the_walk_reaches():
    model = _marked_model()
    attached = _FakeAttention()
    model.language_model.attn = attached
    model.attention_instances = {0: attached}

    found = text_modules(
        model,
        _composite_config(),
        lambda name, module: isinstance(module, _FakeAttention),
        "attention layers",
    )

    assert found == [("language_model.attn", attached)]


def test_text_modules_returns_attention_instances_when_the_backbone_is_unisolatable():
    model = _unisolatable_model()
    detached = _FakeAttention()
    model.attention_instances = {0: detached}

    found = text_modules(
        model,
        _composite_config(),
        lambda name, module: isinstance(module, _FakeAttention),
        "attention layers",
    )

    assert found == [("attn.0", detached)]

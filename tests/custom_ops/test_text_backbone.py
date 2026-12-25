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

"""``text_backbone``: which part of a (composite) model the padding passes apply to.

CPU-only. The end-to-end proof that a padded composite model loads correctly is the
head_pad suite; these cover the isolation primitives directly, including the
Transformers-backend ``attention_instances`` dict nothing else reaches.
"""

from types import SimpleNamespace

import pytest
import torch

from spyre_inference.custom_ops.text_backbone import (
    TEXT_WEIGHT_PREFIX,
    _language_backbones,
    is_text_weight,
    non_text_parameter_names,
    text_modules,
    text_weight_prefix,
)

# All reads from the vLLM config (via get_multimodal_config()).
_MM_CONFIG = SimpleNamespace(mm_encoder_only=False)
_MM_VLLM_CONFIG = SimpleNamespace(
    model_config=SimpleNamespace(
        multimodal_config=_MM_CONFIG, get_multimodal_config=lambda: _MM_CONFIG
    )
)

_SINGLE = SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=None)
_SINGLE.hf_text_config = _SINGLE.hf_config  # one config object for the whole model
_COMPOSITE = SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace())


def _composite_model():
    """A native multimodal model: one Linear under the marked language scope and one outside."""
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Composite(torch.nn.Module, SupportsMultiModal):
        pass

    model = _Composite()
    model.vision_tower = torch.nn.Module()
    model.vision_tower.proj = torch.nn.Linear(4, 4)
    with model._mark_language_model(_MM_VLLM_CONFIG):
        model.language_model = torch.nn.Module()
    model.language_model.proj = torch.nn.Linear(4, 4)
    return model


def _marked_model(names):
    model = _composite_model()
    model._language_model_names = names
    return model


def test_text_weight_prefix_single_config_is_none():
    assert text_weight_prefix(_SINGLE) is None


def test_text_weight_prefix_composite_scopes_to_the_language_model():
    assert text_weight_prefix(_COMPOSITE) == TEXT_WEIGHT_PREFIX


def test_text_weight_prefix_without_a_model_config_pads_everything():
    assert text_weight_prefix(None) is None


def test_is_text_weight_without_a_prefix_matches_everything():
    assert is_text_weight("vision_tower.proj.weight", None)
    assert is_text_weight("anything.at.all", None)


def test_is_text_weight_with_a_prefix_selects_the_language_model():
    assert is_text_weight("language_model.layers.0.proj.weight", TEXT_WEIGHT_PREFIX)
    assert not is_text_weight("vision_tower.proj.weight", TEXT_WEIGHT_PREFIX)


def test_language_backbones_text_only_model_is_its_own_backbone():
    model = torch.nn.Linear(4, 4)

    assert _language_backbones(model) == [("", model)]


def test_language_backbones_reads_the_marked_names():
    model = _composite_model()

    backbones = _language_backbones(model)

    assert backbones == [("language_model", model.language_model)]


def test_language_backbones_drops_empty_names():
    model = _marked_model(("", "language_model"))

    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_without_marks_falls_back_to_get_language_model():
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Backend(torch.nn.Module, SupportsMultiModal):
        def get_language_model(self):
            return self.model.decoder

    model = _Backend()
    model.model = torch.nn.Module()
    model.model.decoder = torch.nn.Module()
    model.vision_tower = torch.nn.Module()

    assert _language_backbones(model) == [("model.decoder", model.model.decoder)]


def test_language_backbones_unisolatable_is_none():
    model = _composite_model()
    model._language_model_names = ()  # nothing marked; default resolver finds no language model

    assert _language_backbones(model) is None


def test_language_backbones_ignores_a_resolver_returning_the_model_itself():
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Backend(torch.nn.Module, SupportsMultiModal):
        def get_language_model(self):
            return self

    model = _Backend()
    model.vision_tower = torch.nn.Module()

    assert _language_backbones(model) is None


def test_non_text_parameter_names_text_only_model_is_empty():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))

    assert non_text_parameter_names(model) == set()


def test_non_text_parameter_names_returns_the_tower_of_a_composite_model():
    model = _composite_model()

    names = non_text_parameter_names(model)

    assert names == {f"vision_tower.{n}" for n, _ in model.vision_tower.named_parameters()}


def test_non_text_parameter_names_unisolatable_backbone_is_conservative():
    """No isolation means every parameter is kept on the host, not just the tower's."""
    model = _composite_model()
    model._language_model_names = ()

    assert non_text_parameter_names(model) == {n for n, _ in model.named_parameters()}


def _linears(_, module):
    return isinstance(module, torch.nn.Linear)


def test_text_modules_single_config_scans_the_whole_model():
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(4, 4)
    model.sub = torch.nn.Module()
    model.sub.inner = torch.nn.Linear(4, 4)

    found = dict(text_modules(model, _SINGLE, _linears, "linears"))

    assert sorted(found) == ["proj", "sub.inner"]


def test_text_modules_composite_scans_only_the_language_model():
    model = _composite_model()

    found = dict(text_modules(model, _COMPOSITE, _linears, "linears"))

    assert list(found) == ["language_model.proj"]
    assert found["language_model.proj"] is model.language_model.proj


def test_text_modules_scans_every_marked_scope():
    model = _composite_model()
    model._language_model_names = ("language_model", "vision_tower")

    found = dict(text_modules(model, _COMPOSITE, _linears, "linears"))

    assert sorted(found) == ["language_model.proj", "vision_tower.proj"]


def test_text_modules_overlapping_scopes_yield_each_module_once():
    model = _composite_model()
    model._language_model_names = ("language_model", "language_model.proj")

    found = [n for n, _ in text_modules(model, _COMPOSITE, lambda n, m: True, "modules")]

    assert len(found) == len(set(found))


def test_text_modules_includes_attention_instances_the_named_modules_walk_misses():
    model = torch.nn.Module()
    model.real = torch.nn.Linear(4, 4)
    instance = torch.nn.Module()
    model.attention_instances = {0: instance, 1: torch.nn.Linear(4, 4)}

    found = dict(text_modules(model, _SINGLE, lambda n, m: m is instance, "attention layers"))

    assert list(found) == ["attn.0"]
    assert found["attn.0"] is instance


def test_text_modules_attention_instances_are_filtered_by_the_match():
    model = torch.nn.Module()
    keep, drop = torch.nn.Module(), torch.nn.Module()
    model.attention_instances = {0: keep, 1: drop}

    found = dict(text_modules(model, _SINGLE, lambda n, m: m is keep, "attention layers"))

    assert list(found) == ["attn.0"]


def test_text_modules_attention_instance_reachable_from_the_scope_keeps_its_qualname():
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(4, 4)
    model.attention_instances = {0: model.proj}

    found = dict(text_modules(model, _SINGLE, _linears, "linears"))

    assert list(found) == ["proj"]


def test_text_modules_unisolatable_backbone_with_hits_raises():
    model = _composite_model()
    model._language_model_names = ()

    with pytest.raises(NotImplementedError, match="cannot isolate its language model") as err:
        text_modules(model, _COMPOSITE, _linears, "linear layers")

    message = str(err.value)
    assert "linear layers" in message
    assert "language_model.proj" in message
    assert "vision_tower.proj" in message


def test_text_modules_unisolatable_backbone_without_hits_returns_nothing():
    model = _composite_model()
    model._language_model_names = ()

    assert text_modules(model, _COMPOSITE, lambda n, m: False, "linears") == []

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

"""The text-backbone scoping every config-level padding pass relies on.

CPU-only: the composite-config isolation logic decides which modules the
head_dim/intermediate_size passes may touch, with no device involved. The
end-to-end effect on a loaded model is covered by tests/custom_ops/test_head_pad.py
and tests/custom_ops/test_mlp_pad.py.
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

# All `_mark_language_model` reads from the vLLM config (via get_multimodal_config()).
_MM_CONFIG = SimpleNamespace(mm_encoder_only=False)
_MM_VLLM_CONFIG = SimpleNamespace(
    model_config=SimpleNamespace(
        multimodal_config=_MM_CONFIG, get_multimodal_config=lambda: _MM_CONFIG
    )
)

# A composite config, for which only ``language_model.`` weights are padded.
_COMPOSITE = SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace())


def _single_config() -> SimpleNamespace:
    hf_config = SimpleNamespace()
    return SimpleNamespace(hf_config=hf_config, hf_text_config=hf_config)


def _marked_model() -> torch.nn.Module:
    """A native multimodal model whose language component is marked, as vLLM's models do."""
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Composite(torch.nn.Module, SupportsMultiModal):
        pass

    model = _Composite()
    model.vision_tower = torch.nn.Module()
    model.vision_tower.q_norm = torch.nn.Linear(2, 2)
    with model._mark_language_model(_MM_VLLM_CONFIG):
        model.language_model = torch.nn.Module()
    model.language_model.q_norm = torch.nn.Linear(2, 2)
    return model


def _fallback_model(get_language_model) -> torch.nn.Module:
    """A multimodal model without marked components, resolving its decoder by hand."""
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Composite(torch.nn.Module, SupportsMultiModal):
        pass

    _Composite.get_language_model = get_language_model
    model = _Composite()
    model.decoder = torch.nn.Linear(2, 2)
    return model


def _is_linear(name: str, module: torch.nn.Module) -> bool:
    return isinstance(module, torch.nn.Linear)


def test_text_weight_prefix_is_none_without_a_config():
    assert text_weight_prefix(None) is None


def test_text_weight_prefix_is_none_for_a_single_config():
    assert text_weight_prefix(_single_config()) is None


def test_text_weight_prefix_marks_a_composite_config():
    assert text_weight_prefix(_COMPOSITE) == TEXT_WEIGHT_PREFIX


def test_is_text_weight_matches_everything_without_a_prefix():
    assert is_text_weight("vision_tower.weight", None)


@pytest.mark.parametrize(
    ("name", "want"),
    [
        ("language_model.layers.0.weight", True),
        ("model.language_model.layers.0.weight", True),
        ("vision_tower.weight", False),
        ("projector.weight", False),
    ],
)
def test_is_text_weight_scopes_to_the_prefix(name, want):
    assert is_text_weight(name, TEXT_WEIGHT_PREFIX) is want


def test_language_backbones_treats_a_text_only_model_as_its_own_backbone():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
    assert _language_backbones(model) == [("", model)]


def test_language_backbones_reads_the_marked_components():
    model = _marked_model()
    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_drops_empty_marked_names():
    model = _marked_model()
    model._language_model_names = ("",)

    def get_language_model(self):
        return self.language_model

    type(model).get_language_model = get_language_model
    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_falls_back_to_get_language_model():
    model = _fallback_model(lambda self: self.decoder)
    assert _language_backbones(model) == [("decoder", model.decoder)]


def test_language_backbones_is_none_when_get_language_model_raises():
    def get_language_model(self):
        raise NotImplementedError

    model = _fallback_model(get_language_model)
    assert _language_backbones(model) is None


def test_language_backbones_is_none_when_get_language_model_returns_the_model_itself():
    model = _fallback_model(lambda self: self)
    assert _language_backbones(model) is None


def test_language_backbones_is_none_for_an_unreachable_language_model():
    model = _fallback_model(lambda self: torch.nn.Linear(2, 2))
    assert _language_backbones(model) is None


def test_non_text_parameter_names_is_empty_for_a_text_only_model():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    assert non_text_parameter_names(model) == set()


def test_non_text_parameter_names_excludes_the_language_backbone():
    model = _marked_model()
    non_text = non_text_parameter_names(model)
    assert non_text == {f"vision_tower.q_norm.{p}" for p in ("weight", "bias")}


def test_non_text_parameter_names_counts_a_shared_parameter_as_text():
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Composite(torch.nn.Module, SupportsMultiModal):
        pass

    shared = torch.nn.Parameter(torch.zeros(2))
    model = _Composite()
    # Registered first, so named_parameters() reports the shared parameter under the
    # tower; the language backbone holds the same object, which is what counts.
    model.vision_tower = torch.nn.Module()
    model.vision_tower.shared = shared
    with model._mark_language_model(_MM_VLLM_CONFIG):
        model.language_model = torch.nn.Module()
    model.language_model.shared = shared
    assert non_text_parameter_names(model) == set()


def test_non_text_parameter_names_keeps_everything_when_unisolatable():
    def get_language_model(self):
        raise NotImplementedError

    model = _fallback_model(get_language_model)
    assert non_text_parameter_names(model) == {n for n, _ in model.named_parameters()}


def test_text_modules_scans_a_single_config_model_whole():
    model = torch.nn.Module()
    model.tower_linear = torch.nn.Linear(2, 2)
    model.language_model = torch.nn.Linear(2, 2)

    got = dict(text_modules(model, _single_config(), _is_linear, "test modules"))

    assert sorted(got) == ["language_model", "tower_linear"]


def test_text_modules_scopes_a_composite_config_to_the_language_backbone():
    model = _marked_model()

    got = dict(text_modules(model, _COMPOSITE, _is_linear, "test modules"))

    assert sorted(got) == ["language_model.q_norm"]


def test_text_modules_raises_when_a_match_could_be_an_unpadded_tower():
    def get_language_model(self):
        raise NotImplementedError

    model = _fallback_model(get_language_model)

    with pytest.raises(NotImplementedError, match="test modules.*decoder"):
        text_modules(model, _COMPOSITE, _is_linear, "test modules")


def test_text_modules_returns_nothing_when_an_unisolatable_model_matches_nothing():
    def get_language_model(self):
        raise NotImplementedError

    model = _fallback_model(get_language_model)

    assert text_modules(model, _COMPOSITE, lambda n, m: False, "test modules") == []


def test_text_modules_keeps_attention_instances_when_the_backbone_is_unisolatable():
    """The Transformers backend keeps its text-only Attention layers in a plain dict;
    they are text modules by construction, so they are returned even when the language
    model cannot be isolated."""

    def get_language_model(self):
        raise NotImplementedError

    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Composite(torch.nn.Module, SupportsMultiModal):
        pass

    _Composite.get_language_model = get_language_model
    model = _Composite()
    model.decoder = torch.nn.Module()
    attn = torch.nn.Linear(2, 2)
    model.attention_instances = {3: attn}

    got = dict(text_modules(model, _COMPOSITE, _is_linear, "test modules"))

    assert got == {"attn.3": attn}


def test_text_modules_prefers_the_named_module_over_the_attention_instance_alias():
    model = _marked_model()
    named = model.language_model.q_norm
    model.attention_instances = {0: named}

    got = dict(text_modules(model, _COMPOSITE, _is_linear, "test modules"))

    assert got["language_model.q_norm"] is named
    assert "attn.0" not in got

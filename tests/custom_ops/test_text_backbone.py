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

"""text_backbone: which part of a (possibly composite) model the padding passes may touch.

CPU-only: the scoping logic behind the head_dim / intermediate_size padding passes.
tests/runtime/test_spyre_model_loader.py covers ``non_text_parameter_names`` and
tests/custom_ops/test_head_pad.py and test_mlp_pad.py cover the passes built on top of
``text_modules``; the isolation itself is exercised here end to end, not via monkeypatch,
and the ``attention_instances`` merge that has no other caller.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spyre_inference.custom_ops.text_backbone import (
    TEXT_WEIGHT_PREFIX,
    _language_backbones,
    is_text_weight,
    non_text_parameter_names,
    text_modules,
    text_weight_prefix,
)

_MM_CONFIG = SimpleNamespace(mm_encoder_only=False)
_MM_VLLM_CONFIG = SimpleNamespace(
    model_config=SimpleNamespace(
        multimodal_config=_MM_CONFIG, get_multimodal_config=lambda: _MM_CONFIG
    )
)

# A composite config: hf_text_config and hf_config are distinct objects.
_COMPOSITE = SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace())


def _single_config():
    cfg = SimpleNamespace()
    return SimpleNamespace(hf_config=cfg, hf_text_config=cfg)


def _q_norm_container(width: int) -> nn.Module:
    container = nn.Module()
    container.q_norm = nn.Module()
    container.q_norm.weight = nn.Parameter(torch.ones(width))
    return container


class _LanguageModel(nn.Module):
    pass


def _marked_composite() -> nn.Module:
    """A native composite model: a tower plus a marked text backbone."""
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Composite(nn.Module, SupportsMultiModal):
        pass

    model = _Composite()
    model.vision_tower = _q_norm_container(4)
    with model._mark_language_model(_MM_VLLM_CONFIG):
        model.language_model = _q_norm_container(4)
    return model


def _unisolatable_composite() -> nn.Module:
    """A composite model whose language model cannot be named or reached."""

    class _Opaque(nn.Module):
        supports_multimodal = True

        def get_language_model(self):
            raise NotImplementedError("No language model found")

    model = _Opaque()
    model.vision_tower = _q_norm_container(4)
    return model


def test_text_weight_prefix_is_none_for_a_single_config():
    assert text_weight_prefix(_single_config()) is None


def test_text_weight_prefix_is_the_language_model_prefix_for_a_composite_config():
    assert text_weight_prefix(_COMPOSITE) == TEXT_WEIGHT_PREFIX == "language_model."


def test_text_weight_prefix_is_none_without_a_model_config():
    assert text_weight_prefix(None) is None


def test_is_text_weight_without_a_prefix_matches_everything():
    assert is_text_weight("vision_tower.layers.0.mlp.up_proj.weight", None)


def test_is_text_weight_matches_only_names_with_the_prefix():
    prefix = TEXT_WEIGHT_PREFIX
    assert is_text_weight("model.language_model.layers.0.mlp.up_proj.weight", prefix)
    assert not is_text_weight("vision_tower.layers.0.mlp.up_proj.weight", prefix)


def test_language_backbones_of_a_text_only_model_is_the_model_itself():
    model = nn.Sequential(nn.Linear(2, 2))
    assert _language_backbones(model) == [("", model)]


def test_language_backbones_uses_the_marked_names():
    model = _marked_composite()
    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_resolves_nested_marked_names():
    """The Transformers backend marks a backend-wrapped decoder as 'model.language_model'."""
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Backend(nn.Module, SupportsMultiModal):
        pass

    model = _Backend()
    hf_model = nn.Module()
    hf_model.language_model = _LanguageModel()
    with model._mark_language_model(_MM_VLLM_CONFIG, targets=_LanguageModel):
        model.model = hf_model

    assert _language_backbones(model) == [("model.language_model", hf_model.language_model)]


def test_language_backbones_finds_an_unmarked_submodule_by_identity():
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Fallback(nn.Module, SupportsMultiModal):
        pass

    model = _Fallback()
    model.language_model = _LanguageModel()
    model.get_language_model = lambda: model.language_model

    assert _language_backbones(model) == [("language_model", model.language_model)]


def test_language_backbones_is_none_when_get_language_model_raises():
    model = _unisolatable_composite()
    assert _language_backbones(model) is None


def test_language_backbones_is_none_when_the_language_model_is_not_a_submodule():
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Detached(nn.Module, SupportsMultiModal):
        pass

    model = _Detached()
    model.get_language_model = lambda: _LanguageModel()

    assert _language_backbones(model) is None


def test_language_backbones_is_none_when_the_model_is_its_own_language_model():
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    class _Self(nn.Module, SupportsMultiModal):
        pass

    model = _Self()
    model.get_language_model = lambda: model

    assert _language_backbones(model) is None


def test_non_text_parameter_names_finds_the_tower_of_a_composite_model():
    model = _marked_composite()
    tower = {f"vision_tower.{name}" for name, _ in model.vision_tower.named_parameters()}
    assert non_text_parameter_names(model) == tower


def test_non_text_parameter_names_is_empty_for_a_text_only_model():
    model = nn.Sequential(nn.Linear(2, 2))
    assert non_text_parameter_names(model) == set()


def test_non_text_parameter_names_is_conservative_when_the_backbone_cannot_be_isolated():
    model = _unisolatable_composite()
    assert non_text_parameter_names(model) == {n for n, _ in model.named_parameters()}


def test_text_modules_scans_a_single_config_model_whole():
    model = nn.Module()
    model.vision_tower = _q_norm_container(4)
    model.language_model = _q_norm_container(4)

    found = text_modules(model, _single_config(), lambda n, m: n.endswith("q_norm"), "QK-norms")

    assert sorted(n for n, _ in found) == ["language_model.q_norm", "vision_tower.q_norm"]


def test_text_modules_scopes_a_composite_config_to_the_language_backbone():
    model = _marked_composite()

    found = text_modules(model, _COMPOSITE, lambda n, m: n.endswith("q_norm"), "QK-norms")

    assert [n for n, _ in found] == ["language_model.q_norm"]


def test_text_modules_raises_with_the_ambiguous_names_when_the_backbone_cannot_be_isolated():
    model = _unisolatable_composite()

    with pytest.raises(NotImplementedError, match=r"QK-norms.*vision_tower\.q_norm"):
        text_modules(model, _COMPOSITE, lambda n, m: n.endswith("q_norm"), "QK-norms")


def test_text_modules_is_empty_for_an_unisolatable_backbone_without_matches():
    model = _unisolatable_composite()

    found = text_modules(model, _COMPOSITE, lambda n, m: n.endswith("down_proj"), "MLPs")

    assert found == []


def test_text_modules_includes_attention_instances():
    model = nn.Sequential(nn.Linear(2, 2))
    attn = nn.Module()
    model.attention_instances = {0: attn}

    found = text_modules(model, _single_config(), lambda n, m: m is attn, "attention layers")

    assert [n for n, _ in found] == ["attn.0"]


def test_text_modules_includes_attention_instances_of_a_composite_model():
    model = _marked_composite()
    attn = nn.Module()
    model.attention_instances = {0: attn}

    found = text_modules(model, _COMPOSITE, lambda n, m: m is attn, "attention layers")

    assert [n for n, _ in found] == ["attn.0"]


def test_text_modules_includes_attention_instances_of_an_unisolatable_model():
    model = _unisolatable_composite()
    attn = nn.Module()
    model.attention_instances = {3: attn}

    found = text_modules(model, _COMPOSITE, lambda n, m: m is attn, "attention layers")

    assert [n for n, _ in found] == ["attn.3"]


def test_text_modules_keeps_the_scoped_name_of_an_attention_instance_already_in_the_model():
    model = _single_config_model_with_attention_instance()

    found = text_modules(
        model, _single_config(), lambda n, m: n.endswith("attn"), "attention layers"
    )

    assert [n for n, _ in found] == ["attn"]


def _single_config_model_with_attention_instance() -> nn.Module:
    model = nn.Module()
    model.attn = nn.Module()
    model.attention_instances = {0: model.attn}
    return model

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

"""Text-backbone scoping for the config-level padding passes.

CPU-only: pure module logic. The callers under test are the head_dim /
intermediate_size passes, which share this module so they cannot disagree on
which part of a composite model was padded.
"""

from types import SimpleNamespace

import pytest
import torch

from spyre_inference.custom_ops.text_backbone import (
    TEXT_WEIGHT_PREFIX,
    is_text_weight,
    text_modules,
    text_weight_prefix,
)

_MM_CONFIG = SimpleNamespace(mm_encoder_only=False)
_MM_VLLM_CONFIG = SimpleNamespace(
    model_config=SimpleNamespace(
        multimodal_config=_MM_CONFIG, get_multimodal_config=lambda: _MM_CONFIG
    )
)


def _single_config():
    cfg = SimpleNamespace()
    return SimpleNamespace(hf_config=cfg, hf_text_config=cfg)


def _composite_config():
    return SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace())


def _multimodal_class(name, namespace=None):
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    return type(name, (torch.nn.Module, SupportsMultiModal), namespace or {})


def _marked_multimodal_model():
    """A composite model whose language model is marked the native way."""
    model = _multimodal_class("_MarkedMultimodal")()
    model.vision_tower = torch.nn.Module()
    model.vision_tower.self_attn = torch.nn.Linear(2, 2)
    with model._mark_language_model(_MM_VLLM_CONFIG):
        model.language_model = torch.nn.Module()
    model.language_model.self_attn = torch.nn.Linear(2, 2)
    return model


def _fallback_multimodal_model():
    """A composite model with no marked names; closer to the Transformers backend."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.vision_tower = torch.nn.Module()
        self.vision_tower.self_attn = torch.nn.Linear(2, 2)
        self.language_model = torch.nn.Module()
        self.language_model.self_attn = torch.nn.Linear(2, 2)

    def get_language_model(self):
        return self.language_model

    cls = _multimodal_class(
        "_FallbackMultimodal", {"__init__": __init__, "get_language_model": get_language_model}
    )
    return cls()


def _unisolatable_model(reason):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.vision_tower = torch.nn.Module()
        self.vision_tower.self_attn = torch.nn.Linear(2, 2)
        self.vision_tower.q_norm = torch.nn.Linear(2, 2)
        self.language_model = torch.nn.Module()

    def get_language_model(self):
        if reason == "raises":
            raise NotImplementedError
        if reason == "dangling":
            return torch.nn.Linear(2, 2)
        return self

    cls = _multimodal_class(
        f"_Unisolatable_{reason}",
        {"__init__": __init__, "get_language_model": get_language_model},
    )
    return cls()


def test_text_weight_prefix_returns_none_for_a_single_config():
    assert text_weight_prefix(_single_config()) is None


def test_text_weight_prefix_returns_language_model_prefix_for_a_composite_config():
    assert text_weight_prefix(_composite_config()) == TEXT_WEIGHT_PREFIX == "language_model."


def test_text_weight_prefix_returns_none_without_a_config():
    assert text_weight_prefix(None) is None


def test_is_text_weight_accepts_everything_without_a_prefix():
    assert is_text_weight("vision_tower.self_attn.weight", None)
    assert is_text_weight("anything.at.all", None)


def test_is_text_weight_filters_on_the_language_model_prefix():
    assert is_text_weight("language_model.model.layers.0.weight", TEXT_WEIGHT_PREFIX)
    assert is_text_weight("model.language_model.weight", TEXT_WEIGHT_PREFIX)
    assert not is_text_weight("vision_tower.self_attn.weight", TEXT_WEIGHT_PREFIX)


def test_text_modules_scopes_the_whole_model_for_a_single_config():
    model = _marked_multimodal_model()

    found = text_modules(
        model, _single_config(), lambda n, m: isinstance(m, torch.nn.Linear), "linears"
    )

    assert {name for name, _ in found} == {"language_model.self_attn", "vision_tower.self_attn"}


def test_text_modules_scopes_the_language_backbone_for_a_composite_config():
    model = _marked_multimodal_model()

    found = text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, torch.nn.Linear), "linears"
    )

    assert [name for name, _ in found] == ["language_model.self_attn"]


def test_text_modules_without_a_config_scopes_the_whole_model():
    model = _marked_multimodal_model()

    found = text_modules(model, None, lambda n, m: isinstance(m, torch.nn.Linear), "linears")

    assert {name for name, _ in found} == {"language_model.self_attn", "vision_tower.self_attn"}


def test_text_modules_falls_back_to_get_language_model_when_unmarked():
    model = _fallback_multimodal_model()

    found = text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, torch.nn.Linear), "linears"
    )

    assert [name for name, _ in found] == ["language_model.self_attn"]


@pytest.mark.parametrize("reason", ["raises", "dangling", "self"])
def test_text_modules_raises_when_the_backbone_cannot_be_isolated(reason):
    model = _unisolatable_model(reason)

    with pytest.raises(NotImplementedError) as excinfo:
        text_modules(
            model, _composite_config(), lambda n, m: isinstance(m, torch.nn.Linear), "padded norms"
        )

    message = str(excinfo.value)
    assert "language model" in message
    assert "padded norms" in message
    assert "vision_tower.self_attn" in message


def test_text_modules_returns_empty_when_nothing_matches_an_unisolatable_backbone():
    model = _unisolatable_model("raises")

    assert text_modules(model, _composite_config(), lambda n, m: False, "padded norms") == []


def test_text_modules_error_lists_every_ambiguous_module():
    model = _unisolatable_model("raises")

    with pytest.raises(NotImplementedError) as excinfo:
        text_modules(
            model, _composite_config(), lambda n, m: isinstance(m, torch.nn.Linear), "padded norms"
        )

    message = str(excinfo.value)
    assert "vision_tower.q_norm" in message
    assert "vision_tower.self_attn" in message


def test_text_modules_folds_in_the_transformers_attention_instances():
    class _Attention(torch.nn.Module):
        pass

    model = _marked_multimodal_model()
    first, second = _Attention(), _Attention()
    model.attention_instances = {0: first, 3: second}

    found = text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, _Attention), "attention layers"
    )

    assert dict(found) == {"attn.0": first, "attn.3": second}


def test_text_modules_attention_instance_in_named_modules_is_not_duplicated():
    class _Attention(torch.nn.Module):
        pass

    model = _marked_multimodal_model()
    layer = _Attention()
    model.language_model.self_attn = layer
    model.attention_instances = {0: layer}

    found = text_modules(
        model, _composite_config(), lambda n, m: isinstance(m, _Attention), "attention layers"
    )

    assert found == [("language_model.self_attn", layer)]


def test_text_modules_passes_the_name_and_module_to_match():
    model = _marked_multimodal_model()
    seen = {}

    def match(name, module):
        seen[name] = module
        return False

    text_modules(model, _composite_config(), match, "things")

    assert seen["language_model.self_attn"] is model.language_model.self_attn
    assert "vision_tower.self_attn" not in seen

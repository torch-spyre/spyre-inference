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

"""``_prelaunch``: the EngineArgs hooks' two shared helpers.

``apply_prelaunch_overrides`` reads the checkpoint's config and caps each unsupported
modality at 0 per prompt before ModelConfig is built. These pin the two failure modes
the hooks rely on: ``load_hf_config`` swallows any load error so ModelConfig can raise
the real one, and ``disable_modalities`` refuses a modality the user explicitly asked
for instead of silently capping it, leaving ``limit_mm_per_prompt`` untouched when it
raises.
"""

from types import SimpleNamespace

import pytest

from spyre_inference.models._prelaunch import disable_modalities, load_hf_config


def _engine_args(**overrides):
    defaults = dict(
        model="some-model",
        hf_config_path=None,
        trust_remote_code=False,
        revision="rev-a",
        code_revision="rev-b",
        config_format="auto",
        hf_token="token",
        limit_mm_per_prompt=None,
    )
    return SimpleNamespace(**(defaults | overrides))


def test_load_hf_config_passes_the_model_and_returns_the_config(monkeypatch):
    calls = []

    def _get_config(*args, **kwargs):
        calls.append((args, kwargs))
        return "hf-config"

    monkeypatch.setattr("vllm.transformers_utils.config.get_config", _get_config)
    assert load_hf_config(_engine_args()) == "hf-config"
    assert calls == [(("some-model", False, "rev-a", "rev-b", "auto"), {"token": "token"})]


def test_load_hf_config_prefers_hf_config_path(monkeypatch):
    calls = []

    def _get_config(*args, **kwargs):
        calls.append(args)
        return "hf-config"

    monkeypatch.setattr("vllm.transformers_utils.config.get_config", _get_config)
    args = _engine_args(hf_config_path="configs/hf")
    assert load_hf_config(args) == "hf-config"
    assert calls[0][0] == "configs/hf"


def test_load_hf_config_swallows_any_load_error(monkeypatch):
    def _raise(*args, **kwargs):
        raise OSError("unreadable config")

    monkeypatch.setattr("vllm.transformers_utils.config.get_config", _raise)
    assert load_hf_config(_engine_args()) is None


def test_disable_modalities_caps_each_modality_when_limits_are_unset():
    engine_args = _engine_args(limit_mm_per_prompt=None)
    disable_modalities(engine_args, ("video", "audio"), "some-model")
    assert engine_args.limit_mm_per_prompt == {"video": 0, "audio": 0}


def test_disable_modalities_keeps_unrelated_entries():
    engine_args = _engine_args(limit_mm_per_prompt={"image": 0, "text": 4})
    disable_modalities(engine_args, ("image",), "some-model")
    assert engine_args.limit_mm_per_prompt == {"image": 0, "text": 4}


@pytest.mark.parametrize("value", [1, {"count": 2}, {"count": 1, "num_frames": 8}])
def test_disable_modalities_refuses_a_requested_modality(value):
    engine_args = _engine_args(limit_mm_per_prompt={"video": value})
    with pytest.raises(NotImplementedError, match="some-model video input is not supported"):
        disable_modalities(engine_args, ("video",), "some-model")


def test_disable_modalities_treats_a_dict_without_count_as_enabled():
    # A dict without "count" takes vLLM's default (999), which enables the modality.
    engine_args = _engine_args(limit_mm_per_prompt={"video": {}})
    with pytest.raises(NotImplementedError, match="some-model video input is not supported"):
        disable_modalities(engine_args, ("video",), "some-model")


@pytest.mark.parametrize("value", [0, False, {"count": 0}])
def test_disable_modalities_accepts_a_zero_limit(value):
    engine_args = _engine_args(limit_mm_per_prompt={"video": value})
    disable_modalities(engine_args, ("video",), "some-model")
    assert engine_args.limit_mm_per_prompt == {"video": 0}


def test_disable_modalities_leaves_limits_untouched_when_it_raises():
    original = {"video": 0, "audio": 3}
    engine_args = _engine_args(limit_mm_per_prompt=dict(original))
    with pytest.raises(NotImplementedError):
        disable_modalities(engine_args, ("video", "audio"), "some-model")
    assert engine_args.limit_mm_per_prompt == original


def test_disable_modalities_names_the_modality_that_was_refused():
    engine_args = _engine_args(limit_mm_per_prompt={"audio": 1})
    with pytest.raises(NotImplementedError, match="some-model audio input is not supported"):
        disable_modalities(engine_args, ("video", "audio"), "some-model")

# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law and agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The EngineArgs overrides apply_prelaunch_overrides makes for every model."""

from types import SimpleNamespace

import pytest
from vllm.engine.arg_utils import EngineArgs

from spyre_inference.models import _prelaunch, apply_prelaunch_overrides


@pytest.mark.parametrize("model_type", ["gemma4", "mistral3", "llama"])
def test_the_processor_normalizes_images_for_every_spyre_tower(
    monkeypatch: pytest.MonkeyPatch, tmp_path, model_type: str
) -> None:
    """vLLM 0.34 defaults to raw pixels for towers that normalize on the device, which
    the Spyre towers' own patch embedding does not do."""
    monkeypatch.setattr(
        _prelaunch, "load_hf_config", lambda args: SimpleNamespace(model_type=model_type)
    )
    engine_args = EngineArgs(model=str(tmp_path))  # a local path: no hub lookup
    assert engine_args.mm_device_do_normalize
    apply_prelaunch_overrides(engine_args)
    assert engine_args.mm_device_do_normalize is False


def test_disable_modalities_treats_a_dict_zero_count_as_a_zero() -> None:
    """A dict limit whose count is 0 is the user opting out, not a request for one."""
    engine_args = SimpleNamespace(limit_mm_per_prompt={"image": {"count": 0}})
    _prelaunch.disable_modalities(engine_args, ("image",), "Muse Glimmer")
    assert engine_args.limit_mm_per_prompt == {"image": 0}


def test_disable_modalities_leaves_other_modalities_alone() -> None:
    """Capping one modality must not touch a limit set for another."""
    engine_args = SimpleNamespace(limit_mm_per_prompt={"audio": 3})
    _prelaunch.disable_modalities(engine_args, ("video",), "gemma-4")
    assert engine_args.limit_mm_per_prompt == {"audio": 3, "video": 0}


def test_load_hf_config_returns_none_when_the_config_cannot_be_read(tmp_path) -> None:
    """None lets ModelConfig raise the real error instead of this pass's."""
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text("{ not json")
    engine_args = SimpleNamespace(
        hf_config_path=None,
        model=str(broken),
        trust_remote_code=False,
        revision=None,
        code_revision=None,
        config_format="auto",
        hf_token=None,
    )
    assert _prelaunch.load_hf_config(engine_args) is None


def test_apply_prelaunch_overrides_caps_video_for_a_gemma4_vision_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """The tower stays; the frontend refuses video per request instead of mid-step."""
    hf_config = SimpleNamespace(
        model_type="gemma4",
        vision_config=SimpleNamespace(num_hidden_layers=27),
        audio_config=None,
    )
    monkeypatch.setattr(_prelaunch, "load_hf_config", lambda args: hf_config)
    engine_args = EngineArgs(model=str(tmp_path))
    apply_prelaunch_overrides(engine_args)
    assert engine_args.limit_mm_per_prompt["video"] == 0
    assert not engine_args.hf_overrides  # an EngineArgs default leaves it {}

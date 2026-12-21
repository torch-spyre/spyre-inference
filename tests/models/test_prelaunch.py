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

"""``_prelaunch`` decides which checkpoint config vLLM loads, before it loads it.

``apply_prelaunch_overrides`` runs on the EngineArgs before create_model_config:
it registers the Spyre architectures, then probes the checkpoint's config so the
gemma-4/Muse Glimmer hooks can adjust EngineArgs. ``load_hf_config`` swallows any
load failure so ModelConfig raises the real error; the hooks only handle the
``None`` and gemma-4 cases.
"""

from types import SimpleNamespace

import vllm.transformers_utils.config as config_mod
from vllm.engine.arg_utils import EngineArgs

from spyre_inference import models
from spyre_inference.models._prelaunch import load_hf_config
from spyre_inference.models.gemma4 import GEMMA4_TEXT_BACKBONE_OVERRIDE


def _engine_args(**overrides):
    defaults = dict(model="some/repo")
    return EngineArgs(**(defaults | overrides))


def test_load_hf_config_returns_the_config_and_forwards_engine_args(monkeypatch):
    calls = []
    sentinel = SimpleNamespace(model_type="gemma4")

    def _get_config(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(config_mod, "get_config", _get_config)
    args = _engine_args(
        revision="rev-1",
        code_revision="rev-2",
        config_format="hf",
        trust_remote_code=True,
        hf_token="tok",
    )
    assert load_hf_config(args) is sentinel
    (positional, kwargs), = calls
    assert positional == ("some/repo", True, "rev-1", "rev-2", "hf")
    assert kwargs == {"token": "tok"}


def test_load_hf_config_prefers_the_config_repo_over_the_weights_one(monkeypatch):
    calls = []

    def _get_config(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace()

    monkeypatch.setattr(config_mod, "get_config", _get_config)
    args = _engine_args(model="weights/repo", hf_config_path="configs/repo")
    load_hf_config(args)
    assert calls[0][0] == "configs/repo"


def test_load_hf_config_returns_none_when_the_probe_fails(monkeypatch):
    def _raise(*args, **kwargs):
        raise OSError("unreadable config")

    monkeypatch.setattr(config_mod, "get_config", _raise)
    assert load_hf_config(_engine_args()) is None


def test_apply_prelaunch_overrides_registers_and_defaults_gemma4_text_backbone(
    monkeypatch,
):
    registered = []
    monkeypatch.setattr(models, "register_models", lambda: registered.append(True))
    monkeypatch.setattr(
        config_mod,
        "get_config",
        lambda *args, **kwargs: SimpleNamespace(
            model_type="gemma4", vision_config=None, audio_config=None
        ),
    )
    args = _engine_args()
    models.apply_prelaunch_overrides(args)
    assert registered == [True]
    assert args.hf_overrides == dict(GEMMA4_TEXT_BACKBONE_OVERRIDE)

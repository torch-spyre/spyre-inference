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

"""The Muse Glimmer adapter's text-only default, checked through the real
``EngineArgs.create_model_config`` on a default config saved to disk, so it pins vLLM's
resulting limits rather than the hook's output.
"""

import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
from transformers import MuseGlimmerConfig, MuseGlimmerTextConfig
from vllm.engine.arg_utils import EngineArgs

from spyre_inference.models import apply_prelaunch_overrides
from spyre_inference.models.muse_glimmer import disable_vision
from spyre_inference.platform import TorchSpyrePlatform


@pytest.fixture
def glimmer_dir(tmp_path):
    MuseGlimmerConfig().save_pretrained(tmp_path)
    return str(tmp_path)


def _model_config(model, **kwargs):
    TorchSpyrePlatform.pre_register_and_update()
    return EngineArgs(model=model, skip_tokenizer_init=True, **kwargs).create_model_config()


@pytest.mark.parametrize("limits", [None, {"image": 0}, {"video": 0}])
@pytest.mark.slow_compile
def test_glimmer_checkpoint_serves_text_only(glimmer_dir, limits):
    """vLLM defaults an unnamed modality to 999, which would keep the tower."""
    mc = _model_config(glimmer_dir, limit_mm_per_prompt=limits)
    assert mc.multimodal_config.language_model_only
    for modality in ("image", "video"):
        assert mc.multimodal_config.get_limit_per_prompt(modality) == 0
    assert not mc._supports_multimodal_inputs()


@pytest.mark.parametrize("modality", ["image", "video"])
@pytest.mark.parametrize("value", [1, {"count": 2}, {}])
def test_requested_image_or_video_is_refused(glimmer_dir, modality, value):
    with pytest.raises(NotImplementedError, match=f"{modality} input is not supported"):
        _model_config(glimmer_dir, limit_mm_per_prompt={modality: value})


def _engine_args(**overrides):
    defaults = dict(language_model_only=False, limit_mm_per_prompt={})
    return SimpleNamespace(**(defaults | overrides))


def _glimmer_config(**fields):
    return SimpleNamespace(model_type="muse_glimmer", **fields)


def test_language_model_only_is_left_alone():
    engine_args = _engine_args(language_model_only=True, limit_mm_per_prompt={"image": 1})
    disable_vision(engine_args, _glimmer_config(vision_config=object()))
    assert engine_args.limit_mm_per_prompt == {"image": 1}


@pytest.mark.parametrize(
    "hf_config",
    [
        _glimmer_config(),
        SimpleNamespace(model_type="gemma4", vision_config=object()),
        None,
    ],
    ids=["no-vision-config", "other-model", "config-load-failed"],
)
def test_checkpoints_without_a_glimmer_tower_are_left_alone(hf_config):
    engine_args = _engine_args()
    disable_vision(engine_args, hf_config)
    assert engine_args == _engine_args()


def test_a_config_load_failure_leaves_engine_args_to_model_config(monkeypatch, glimmer_dir):
    """The probe swallows the error, so ModelConfig raises the real one."""

    def _raise(*args, **kwargs):
        raise OSError("unreadable config")

    monkeypatch.setattr("vllm.transformers_utils.config.get_config", _raise)
    engine_args = EngineArgs(model=glimmer_dir)
    before = vars(engine_args).copy()
    apply_prelaunch_overrides(engine_args)
    assert vars(engine_args) == before


@pytest.mark.slow_compile
def test_final_norm_is_built_in_the_model_dtype(tmp_path):
    """vLLM 0.34 builds the final norm in float32, whose weight fails the logits-row gather
    at warmup on Spyre. Built for real, in a fresh process for its distributed groups."""
    MuseGlimmerTextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[10000.0, 0],
        max_position_embeddings=256,
        architectures=["MuseGlimmerForCausalLM"],
    ).save_pretrained(tmp_path)
    script = textwrap.dedent(f"""
        from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
        from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment
        from vllm.utils.torch_utils import set_default_torch_dtype

        from spyre_inference.models.muse_glimmer import SpyreMuseGlimmerForCausalLM

        model_config = ModelConfig(
            model={str(tmp_path)!r}, skip_tokenizer_init=True, max_model_len=128
        )
        config = VllmConfig(model_config=model_config)
        dtype = config.model_config.dtype
        with set_current_vllm_config(config):
            init_distributed_environment(1, 0, {"file://" + str(tmp_path / "store")!r}, 0, "gloo")
            ensure_model_parallel_initialized(1, 1)
            with set_default_torch_dtype(dtype):
                model = SpyreMuseGlimmerForCausalLM(vllm_config=config)
        print("norm dtypes:", dtype, model.model.norm.weight.dtype)
    """)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "norm dtypes: torch.float16 torch.float16" in result.stdout, result.stdout[-1000:]

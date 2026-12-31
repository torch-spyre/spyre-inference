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

from types import SimpleNamespace as NS

import pytest

from spyre_inference.v1.spec_decode.config import normalize_speculative_config
from spyre_inference.v1.spec_decode.ngram import (
    DEFAULT_NUM_SPECULATIVE_TOKENS,
    DEFAULT_PROMPT_LOOKUP_MAX,
    DEFAULT_PROMPT_LOOKUP_MIN,
    validate_ngram_config,
)
from spyre_inference.v1.worker.spyre import kernels

SCAN = "gpu.spec_decode.ngram.speculator._ngram_scan_kernel"
FINALIZE = "gpu.spec_decode.ngram.speculator._ngram_finalize_kernel"


def test_ngram_defaults_are_small_and_disable_the_default_prefix_cache():
    original = {"method": "ngram"}
    args = NS(speculative_config=original, enable_prefix_caching=None)
    normalize_speculative_config(args)
    assert args.speculative_config == {
        "method": "ngram",
        "num_speculative_tokens": DEFAULT_NUM_SPECULATIVE_TOKENS,
        "prompt_lookup_min": DEFAULT_PROMPT_LOOKUP_MIN,
        "prompt_lookup_max": DEFAULT_PROMPT_LOOKUP_MAX,
    }
    assert args.enable_prefix_caching is False
    assert original == {"method": "ngram"}


def test_user_values_win():
    original = {
        "method": "ngram_gpu",
        "num_speculative_tokens": 3,
        "prompt_lookup_min": 3,
        "prompt_lookup_max": 5,
    }
    args = NS(speculative_config=original, enable_prefix_caching=True)
    normalize_speculative_config(args)
    assert args.speculative_config == original
    assert args.enable_prefix_caching is True


@pytest.mark.parametrize("model", ["ngram", "[ngram]"])
def test_ngram_model_name_is_detected(model):
    args = NS(speculative_config={"model": model}, enable_prefix_caching=None)
    normalize_speculative_config(args)
    assert args.speculative_config["method"] == "ngram"
    assert args.speculative_config["num_speculative_tokens"] == 2


def test_the_ngram_method_alias_gets_the_spyre_defaults():
    args = NS(speculative_config={"method": "[ngram]"}, enable_prefix_caching=None)
    normalize_speculative_config(args)
    assert args.speculative_config["method"] == "ngram"
    assert args.speculative_config["num_speculative_tokens"] == 2
    assert args.speculative_config["prompt_lookup_min"] == 2
    assert args.speculative_config["prompt_lookup_max"] == 4
    assert args.enable_prefix_caching is False


def test_dashed_keys_win_over_the_spyre_defaults():
    args = NS(
        speculative_config={
            "method": "ngram",
            "num-speculative-tokens": 3,
            "prompt-lookup-min": 3,
            "prompt-lookup-max": 5,
        },
        enable_prefix_caching=None,
    )
    normalize_speculative_config(args)
    assert args.speculative_config == {
        "method": "ngram",
        "num_speculative_tokens": 3,
        "prompt_lookup_min": 3,
        "prompt_lookup_max": 5,
    }


def test_spec_tokens_flag_does_not_conflict_with_the_default():
    args = NS(
        speculative_config={"method": "ngram"},
        spec_tokens=3,
        enable_prefix_caching=None,
    )
    normalize_speculative_config(args)
    assert "num_speculative_tokens" not in args.speculative_config
    assert args.speculative_config["prompt_lookup_min"] == DEFAULT_PROMPT_LOOKUP_MIN
    assert args.speculative_config["prompt_lookup_max"] == DEFAULT_PROMPT_LOOKUP_MAX
    assert args.enable_prefix_caching is False


def test_spec_method_flags_get_defaults_without_conflicting_keys():
    args = NS(
        speculative_config=None,
        spec_method="ngram",
        spec_tokens=2,
        enable_prefix_caching=None,
    )
    normalize_speculative_config(args)
    assert args.speculative_config == {
        "prompt_lookup_min": DEFAULT_PROMPT_LOOKUP_MIN,
        "prompt_lookup_max": DEFAULT_PROMPT_LOOKUP_MAX,
    }
    assert args.enable_prefix_caching is False


def test_spec_method_without_spec_tokens_gets_the_default_k():
    args = NS(
        speculative_config=None,
        spec_method="ngram",
        enable_prefix_caching=None,
    )
    normalize_speculative_config(args)
    assert args.speculative_config == {
        "num_speculative_tokens": DEFAULT_NUM_SPECULATIVE_TOKENS,
        "prompt_lookup_min": DEFAULT_PROMPT_LOOKUP_MIN,
        "prompt_lookup_max": DEFAULT_PROMPT_LOOKUP_MAX,
    }
    assert args.enable_prefix_caching is False


def test_only_one_lookup_bound_is_left_to_upstream():
    args = NS(
        speculative_config={"method": "ngram", "prompt_lookup_max": 6},
        enable_prefix_caching=None,
    )
    normalize_speculative_config(args)
    assert args.speculative_config == {
        "method": "ngram",
        "num_speculative_tokens": 2,
        "prompt_lookup_max": 6,
    }


def test_other_methods_pass_through():
    args = NS(speculative_config={"method": "eagle3"}, enable_prefix_caching=None)
    normalize_speculative_config(args)
    assert args.speculative_config == {"method": "eagle3"}
    assert args.enable_prefix_caching is None


def _config(**overrides):
    spec = NS(
        method="ngram",
        num_speculative_tokens=2,
        prompt_lookup_min=2,
        prompt_lookup_max=4,
        rejection_sample_method="standard",
    )
    config = NS(
        speculative_config=spec,
        model_config=NS(
            runner_type="generate",
            is_multimodal_model=False,
            max_model_len=32768,
        ),
        scheduler_config=NS(max_num_seqs=4, max_num_batched_tokens=64),
        cache_config=NS(enable_prefix_caching=False),
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def test_supported_envelope_is_accepted():
    validate_ngram_config(_config())


def test_prefix_caching_is_rejected():
    with pytest.raises(ValueError, match="prefix caching"):
        validate_ngram_config(_config(cache_config=NS(enable_prefix_caching=True)))


def test_multimodal_is_rejected():
    with pytest.raises(ValueError, match="text-only"):
        validate_ngram_config(_config(model_config=NS(
            runner_type="generate", is_multimodal_model=True, max_model_len=32768
        )))


@pytest.mark.parametrize("method", ["block", "synthetic"])
def test_non_standard_rejection_is_rejected(method):
    spec = _config().speculative_config
    spec.rejection_sample_method = method
    with pytest.raises(ValueError, match="standard") as exc:
        validate_ngram_config(_config(speculative_config=spec))
    assert "block, FLy and synthetic" in str(exc.value)


def test_budget_must_cover_one_verification_step():
    with pytest.raises(ValueError, match="cannot schedule one 3-token"):
        validate_ngram_config(
            _config(scheduler_config=NS(max_num_seqs=4, max_num_batched_tokens=2))
        )


def test_compile_sizes_must_cover_the_verify_width():
    with pytest.raises(ValueError, match="no bucket for a 3-token"):
        validate_ngram_config(_config(compilation_config=NS(compile_sizes=[1, 2])))


def test_compile_sizes_far_above_the_verify_width_warn(caplog):
    validate_ngram_config(_config(compilation_config=NS(compile_sizes=[1, 8])))
    assert "pads to 8" in caplog.text


@pytest.mark.parametrize("bounds", [(0, 2), (3, 2)])
def test_lookup_bounds_are_ordered_and_positive(bounds):
    spec = _config().speculative_config
    spec.prompt_lookup_min, spec.prompt_lookup_max = bounds
    with pytest.raises(ValueError, match="prompt_lookup_min"):
        validate_ngram_config(_config(speculative_config=spec))


def test_lookup_max_above_the_kernel_limit_is_rejected():
    spec = _config().speculative_config
    spec.prompt_lookup_max = 65
    with pytest.raises(ValueError, match="prompt_lookup_max must be <= 64"):
        validate_ngram_config(_config(speculative_config=spec))


def test_ngram_kernels_are_bound_and_in_the_launch_sweep():
    assert kernels.HOST_KERNELS[SCAN] == "mrv2_ngram_scan"
    assert kernels.HOST_KERNELS[FINALIZE] == "mrv2_ngram_finalize"
    sites = kernels.launch_sites()
    assert SCAN in sites
    assert FINALIZE in sites


def test_the_speculator_override_is_scoped():
    from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramSpeculatorConfig

    from spyre_inference.v1.spec_decode.ngram import spyre_ngram_speculator_override

    previous = NgramSpeculatorConfig.speculator_class
    with spyre_ngram_speculator_override():
        assert NgramSpeculatorConfig.speculator_class.endswith("SpyreNgramSpeculator")
    assert NgramSpeculatorConfig.speculator_class == previous

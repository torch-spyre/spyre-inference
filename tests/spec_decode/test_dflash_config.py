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
import torch

from spyre_inference.v1.spec_decode.config import (
    MAX_DFLASH_BATCH_SIZE_PER_RANK,
    normalize_speculative_config,
    validate_dflash_config,
)


def test_dflash_bridge_disables_only_the_default_prefix_cache():
    original = dict(method="dflash", model="checkpoint", num_speculative_tokens=15, xpress_topc=128)
    args = NS(speculative_config=original, enable_prefix_caching=None)
    normalize_speculative_config(args)
    assert original == dict(
        method="dflash", model="checkpoint", num_speculative_tokens=15, xpress_topc=128
    )
    assert args.speculative_config == original
    assert args.enable_prefix_caching is False
    args.speculative_config = original
    args.enable_prefix_caching = True
    normalize_speculative_config(args)
    assert args.enable_prefix_caching is True


def test_other_methods_pass_through():
    args = NS(speculative_config=dict(method="ngram"), enable_prefix_caching=None)
    normalize_speculative_config(args)
    assert args.speculative_config == dict(method="ngram")
    assert args.enable_prefix_caching is None


@pytest.mark.parametrize("method", [{}, {"method": None}])
@pytest.mark.parametrize("prefix_cache", [None, False, True])
def test_inferred_dflash_normalizes_before_vllm_cache_defaults(method, prefix_cache):
    original = dict(model="z-lab/Qwen3-8B-DFlash", **method)
    args = NS(speculative_config=original, enable_prefix_caching=prefix_cache)
    normalize_speculative_config(args)
    assert args.speculative_config == dict(model=original["model"], method="dflash")
    assert args.enable_prefix_caching is (prefix_cache is True)
    assert original == dict(model="z-lab/Qwen3-8B-DFlash", **method)


@pytest.mark.parametrize(
    "spec",
    [
        None,
        {"model": "draft"},
        {"model": "eagle-DFlash"},
        {"model": "EAGLE3-DFlash"},
        {"model": "DFlash", "method": "eagle3"},
        {"model": "DFlash", "method": "draft_model"},
    ],
)
def test_dflash_inference_preserves_other_methods(spec):
    args = NS(speculative_config=spec, enable_prefix_caching=None)
    normalize_speculative_config(args)
    assert args.speculative_config is spec
    assert args.enable_prefix_caching is None


@pytest.fixture
def config():
    target = NS(model_type="qwen3", hidden_size=4096, vocab_size=151936, num_hidden_layers=36)
    draft = NS(
        architectures=["DFlashQwen3XPressModel"],
        hidden_size=4096,
        vocab_size=151936,
        num_hidden_layers=5,
        layer_types=["full_attention"] * 5,
        dflash_config={"target_layer_ids": [1, 9, 17, 25, 33]},
        xpress_block_size=16,
        xpress_rank=256,
        sample_from_anchor=False,
    )
    return NS(
        speculative_config=NS(
            use_dflash=lambda: True,
            # The draft's positions are the target's: it sets no length limit.
            speculator_config=NS(max_model_len=None),
            max_model_len=None,
            draft_model_config=NS(
                hf_config=draft,
                architecture="DFlashQwen3XPressModel",
                quantization=None,
                dtype=torch.float16,
                max_model_len=2048,
            ),
            num_speculative_tokens=15,
            draft_tensor_parallel_size=1,
            max_num_new_slots_for_drafting=0,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
            use_local_argmax_reduction=False,
        ),
        model_config=NS(
            hf_text_config=target,
            max_model_len=2048,
            is_multimodal_model=False,
            dtype=torch.float16,
            enforce_eager=False,
            quantization=None,
        ),
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
        scheduler_config=NS(max_num_seqs=1, max_num_batched_tokens=64),
        cache_config=NS(enable_prefix_caching=False),
    )


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 8])
def test_published_contract_is_accepted(config, batch):
    config.scheduler_config.max_num_seqs = batch
    config.scheduler_config.max_num_batched_tokens = 128
    validate_dflash_config(config)
    assert config.speculative_config.draft_model_config.hf_config.xpress_topc == 128


@pytest.mark.parametrize("model_type", ["gemma4", "gemma4_text"])
def test_gemma4_xpress_contract_is_accepted(config, model_type):
    target = config.model_config.hf_text_config
    target.model_type = model_type
    target.hidden_size, target.vocab_size, target.num_hidden_layers = 2816, 262144, 30
    draft = config.speculative_config.draft_model_config.hf_config
    draft.hidden_size, draft.vocab_size = target.hidden_size, target.vocab_size
    draft.layer_types = ["sliding_attention"] * 4 + ["full_attention"]
    draft.sliding_window = 2048
    draft.dflash_config = {"target_layer_ids": [1, 6, 11, 17, 22, 27], "mask_token_id": 4}
    validate_dflash_config(config)
    assert draft.xpress_topc == 128
    assert draft.layer_types == ["sliding_attention"] * 4 + ["full_attention"]


@pytest.mark.parametrize(
    "requested,shares_positions,expected",
    [(None, True, 8192), (1024, True, 1024), (None, False, 2048)],
)
def test_draft_context_limit_respects_target_positions(
    config, requested, shares_positions, expected
):
    config.model_config.max_model_len = 8192
    spec = config.speculative_config
    spec.max_model_len = requested
    spec.draft_model_config.max_model_len = requested or 2048
    spec.speculator_config.max_model_len = None if shares_positions else 2048
    validate_dflash_config(config)
    assert spec.draft_model_config.max_model_len == expected


@pytest.mark.parametrize("window", [None, 0, -1, True])
def test_sliding_draft_requires_a_window(config, window):
    draft = config.speculative_config.draft_model_config.hf_config
    draft.layer_types[0] = "sliding_attention"
    draft.sliding_window = window
    with pytest.raises(ValueError, match="positive window"):
        validate_dflash_config(config)


@pytest.mark.parametrize("layer_types", [["full_attention"], ["linear_attention"] * 5])
def test_invalid_draft_attention_types_are_rejected(config, layer_types):
    config.speculative_config.draft_model_config.hf_config.layer_types = layer_types
    with pytest.raises(ValueError, match="per draft layer"):
        validate_dflash_config(config)


@pytest.mark.parametrize("model_type,multimodal", [("llama", False), ("gemma4_text", True)])
def test_unsupported_targets_are_rejected(config, model_type, multimodal):
    config.model_config.hf_text_config.model_type = model_type
    config.model_config.is_multimodal_model = multimodal
    with pytest.raises(ValueError, match="text targets"):
        validate_dflash_config(config)


@pytest.mark.parametrize("checkpoint,expected", [(None, 128), (1, 1), (512, 512), (1024, 1024)])
def test_spyre_topc_default_applies_only_when_unset(config, checkpoint, expected):
    # Upstream writes --xpress-topc onto the draft config before this runs.
    draft = config.speculative_config.draft_model_config.hf_config
    draft.xpress_topc = checkpoint
    validate_dflash_config(config)
    assert draft.xpress_topc == expected


@pytest.mark.parametrize("topc", [0, 1025, 2048])
def test_unsupported_shortlists_fail_before_model_loading(config, topc):
    config.speculative_config.draft_model_config.hf_config.xpress_topc = topc
    with pytest.raises(ValueError, match="requires 1 to 1024 candidates"):
        validate_dflash_config(config)


@pytest.mark.parametrize("topc", [128, 1024, 2048])
def test_shortlist_width_is_normalized_to_the_real_vocabulary(config, topc):
    draft = config.speculative_config.draft_model_config.hf_config
    draft.xpress_topc = topc
    draft.vocab_size = config.model_config.hf_text_config.vocab_size = 73
    validate_dflash_config(config)
    assert draft.xpress_topc == 73


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_invalid_refinement_passes_fail_before_model_loading(config, value):
    config.speculative_config.draft_model_config.hf_config.xpress_num_passes = value
    with pytest.raises(ValueError, match="xpress_num_passes must be a nonnegative integer"):
        validate_dflash_config(config)


def test_plain_dflash_is_not_given_refiner_defaults(config):
    draft = config.speculative_config.draft_model_config.hf_config
    draft.architectures = ["DFlashDraftModel"]
    config.speculative_config.draft_model_config.architecture = "DFlashDraftModel"
    del draft.xpress_rank
    validate_dflash_config(config)
    assert not hasattr(draft, "xpress_topc")


@pytest.mark.parametrize("architecture", [None, "DFlash2DraftModel", "MuseGlimmerAssistantModel"])
def test_unsupported_draft_architecture_fails_before_model_loading(config, architecture):
    config.speculative_config.draft_model_config.architecture = architecture
    config.speculative_config.draft_model_config.hf_config = NS()
    with pytest.raises(ValueError, match="Unsupported Spyre DFlash/XPress draft architecture"):
        validate_dflash_config(config)


def test_draft_validation_uses_the_architecture_vllm_selected(config):
    draft = config.speculative_config.draft_model_config.hf_config
    draft.architectures = ["UnknownDraftModel", "DFlashDraftModel", "Qwen3XPressModel"]
    config.speculative_config.draft_model_config.architecture = "DFlashDraftModel"
    del draft.xpress_rank
    validate_dflash_config(config)


@pytest.mark.parametrize("nested", [False, True])
def test_shifted_anchor_layout_is_rejected(config, nested):
    draft = config.speculative_config.draft_model_config.hf_config
    if nested:
        draft.dflash_config["sample_from_anchor"] = True
    else:
        draft.sample_from_anchor = True
    with pytest.raises(ValueError, match="fixed anchor"):
        validate_dflash_config(config)


@pytest.mark.parametrize(
    "invalid",
    [
        "block",
        "taps",
        "vocab",
        "missing_refiner",
        "prefix_cache",
        "batch",
        "bf16",
        "draft_bf16",
        "quantized",
        "eager",
    ],
)
def test_incompatible_checkpoint_or_serving_configuration_fails_early(config, invalid):
    draft = config.speculative_config.draft_model_config.hf_config
    if invalid == "block":
        config.speculative_config.num_speculative_tokens = 7
    elif invalid == "taps":
        draft.dflash_config["target_layer_ids"] = [1, 36]
    elif invalid == "vocab":
        draft.vocab_size = 100
    elif invalid == "missing_refiner":
        del draft.xpress_rank
    elif invalid == "prefix_cache":
        config.cache_config.enable_prefix_caching = True
    elif invalid == "batch":
        config.scheduler_config.max_num_seqs = (
            MAX_DFLASH_BATCH_SIZE_PER_RANK * config.parallel_config.tensor_parallel_size + 1
        )
    elif invalid == "bf16":
        config.model_config.dtype = torch.bfloat16
    elif invalid == "draft_bf16":
        config.speculative_config.draft_model_config.dtype = torch.bfloat16
    elif invalid == "quantized":
        config.model_config.quantization = "fp8"
    elif invalid == "eager":
        config.model_config.enforce_eager = True
    with pytest.raises(ValueError):
        validate_dflash_config(config)


@pytest.mark.parametrize("batch,budget", [(1, 15), (1, 16), (2, 31), (3, 47), (4, 63), (8, 127)])
def test_draft_batch_requires_enough_token_capacity(config, batch, budget):
    config.scheduler_config.max_num_seqs = batch
    config.scheduler_config.max_num_batched_tokens = budget
    with pytest.raises(ValueError, match="must cover one anchor"):
        validate_dflash_config(config)


@pytest.mark.parametrize("batch,budget", [(1, 17), (2, 32), (3, 48), (4, 64), (8, 128)])
def test_token_budget_covers_one_verification_block_per_request(config, batch, budget):
    config.scheduler_config.max_num_seqs = batch
    config.scheduler_config.max_num_batched_tokens = budget
    validate_dflash_config(config)


@pytest.mark.parametrize(
    "tp,pp,seqs,match",
    [
        (2, 1, 17, "tensor-parallel-size"),
        (8, 1, 17, "tensor-parallel-size"),
        (1, 2, 9, "pipeline-parallel-size"),
        (1, 1, 9, "max-num-seqs"),
    ],
)
def test_parallel_gates_run_before_the_batch_cap(config, tp, pp, seqs, match):
    config.parallel_config.tensor_parallel_size = tp
    config.parallel_config.pipeline_parallel_size = pp
    config.scheduler_config.max_num_seqs = seqs
    config.scheduler_config.max_num_batched_tokens = 1024
    with pytest.raises(ValueError, match=match):
        validate_dflash_config(config)


@pytest.mark.parametrize(
    "tp,seqs,budget,accepted",
    [
        (1, 8, 128, True),
        (1, 9, 128, False),
        (4, 32, 512, True),
        (4, 33, 512, False),
        (1, 8, 127, False),
        (4, 32, 511, False),
    ],
)
def test_the_batch_cap_and_budget_scale_with_tensor_parallelism(config, tp, seqs, budget, accepted):
    config.parallel_config.tensor_parallel_size = tp
    config.speculative_config.draft_tensor_parallel_size = tp
    config.scheduler_config.max_num_seqs = seqs
    config.scheduler_config.max_num_batched_tokens = budget
    if accepted:
        validate_dflash_config(config)
    else:
        with pytest.raises(ValueError):
            validate_dflash_config(config)


def test_the_draft_must_run_at_the_targets_tensor_parallel_size(config):
    config.parallel_config.tensor_parallel_size = 4
    config.speculative_config.draft_tensor_parallel_size = 1
    config.scheduler_config.max_num_seqs = 32
    config.scheduler_config.max_num_batched_tokens = 512
    with pytest.raises(
        ValueError,
        match="draft at the target tensor parallel size.*leave draft_tensor_parallel_size unset",
    ):
        validate_dflash_config(config)
    config.speculative_config.draft_tensor_parallel_size = 4
    validate_dflash_config(config)


def test_probabilistic_drafting_is_accepted(config):
    config.speculative_config.draft_sample_method = "probabilistic"
    validate_dflash_config(config)


def test_probabilistic_drafting_needs_the_standard_rejection_ratio_test(config):
    config.speculative_config.draft_sample_method = "probabilistic"
    config.speculative_config.rejection_sample_method = "synthetic"
    with pytest.raises(ValueError, match="ratio test.*rejection_sample_method='standard'"):
        validate_dflash_config(config)


def test_probabilistic_drafting_needs_the_full_draft_logits(config):
    config.speculative_config.draft_sample_method = "probabilistic"
    config.speculative_config.use_local_argmax_reduction = True
    with pytest.raises(ValueError, match="full draft logits"):
        validate_dflash_config(config)


def test_greedy_drafting_keeps_the_platforms_rejection_methods(config):
    config.speculative_config.rejection_sample_method = "synthetic"
    validate_dflash_config(config)


def test_unknown_draft_sampling_method_is_rejected(config):
    config.speculative_config.draft_sample_method = "beam"
    with pytest.raises(ValueError, match="'greedy' or 'probabilistic'"):
        validate_dflash_config(config)

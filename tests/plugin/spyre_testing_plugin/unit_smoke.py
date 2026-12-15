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

"""The integration tier's unit-level selection: opt-in by file, then by row for slow tests.

A listed file's tests are marked `unit_smoke_file`; its functions marked `slow_compile`
stay out unless their row is in UNIT_SMOKE_ROWS (`unit_smoke`). A new file runs in the
tier only once it is listed (docs/contributing/integration-tier.md).
"""

import pytest

UNIT_SMOKE_FILES = frozenset(
    {
        "scripts/pr_reminder/test_pr_reminder.py",
        "scripts/test_lock_spyre_rpms.py",
        "tests/attention/test_attn_kernel_keyword_only.py",
        "tests/attention/test_batched_decode_entry_local.py",
        "tests/attention/test_decode_grouping.py",
        "tests/attention/test_encoder_warmup_coverage.py",
        "tests/custom_ops/test_activation.py",
        "tests/custom_ops/test_async_h2d.py",
        "tests/custom_ops/test_bert_head_pad.py",
        "tests/custom_ops/test_blocked_transpose.py",
        "tests/custom_ops/test_conv.py",
        "tests/custom_ops/test_convert_utils.py",
        "tests/custom_ops/test_fp8.py",
        "tests/custom_ops/test_gate_linear.py",
        "tests/custom_ops/test_head_pad.py",
        "tests/custom_ops/test_layer_norm.py",
        "tests/custom_ops/test_linear.py",
        "tests/custom_ops/test_mlp.py",
        "tests/custom_ops/test_mlp_pad.py",
        "tests/custom_ops/test_parallel_lm_head.py",
        "tests/custom_ops/test_rms_norm.py",
        "tests/custom_ops/test_rotary_embedding.py",
        "tests/custom_ops/test_silu_and_mul.py",
        "tests/custom_ops/test_vit_attn.py",
        "tests/custom_ops/test_vocab_parallel_embedding.py",
        "tests/models/test_bert_split_qkv.py",
        "tests/models/test_blip2.py",
        "tests/models/test_clip.py",
        "tests/models/test_clip_vision.py",
        "tests/models/test_gemma4.py",
        "tests/models/test_gemma4_mm.py",
        "tests/models/test_gemma4_moe.py",
        "tests/models/test_gemma4_ple.py",
        "tests/models/test_gpt_oss_moe.py",
        "tests/models/test_granite4_vision.py",
        "tests/models/test_mistral.py",
        "tests/models/test_model_registration.py",
        "tests/models/test_moe_bias.py",
        "tests/models/test_moe_prep_threads.py",
        "tests/models/test_muse_glimmer.py",
        "tests/models/test_pixtral_vision.py",
        "tests/models/test_prelaunch_overrides.py",
        "tests/models/test_roberta.py",
        "tests/models/test_siglip.py",
        "tests/models/test_token_type_transport.py",
        "tests/models/test_vision_encoder_graph.py",
        "tests/mrv2/kernels/test_logits_reference.py",
        "tests/mrv2/model_states/test_default.py",
        "tests/mrv2/model_states/test_encoder_only.py",
        "tests/mrv2/model_states/test_encoder_plan.py",
        "tests/mrv2/model_states/test_resolve.py",
        "tests/mrv2/pool/test_output.py",
        "tests/mrv2/pool/test_pooling_runner.py",
        "tests/mrv2/spec_decode/test_speculator.py",
        "tests/mrv2/test_attn_groups.py",
        "tests/mrv2/test_bucketing.py",
        "tests/mrv2/test_device_shims.py",
        "tests/mrv2/test_encoder_runner.py",
        "tests/mrv2/test_fakes.py",
        "tests/mrv2/test_imports.py",
        "tests/mrv2/test_kernel_coverage.py",
        "tests/mrv2/test_kernels.py",
        "tests/mrv2/test_kv_cache.py",
        "tests/mrv2/test_layout.py",
        "tests/mrv2/test_load.py",
        "tests/mrv2/test_model_runner.py",
        "tests/mrv2/test_runner_pin.py",
        "tests/mrv2/test_triton_gate.py",
        "tests/mrv2/test_triton_test_only.py",
        "tests/mrv2/test_warmup.py",
        "tests/mrv2/test_worker.py",
        "tests/multimodal/test_utils.py",
        "tests/pool/test_spyre_mean_pool.py",
        "tests/pool/test_spyre_pooler_config.py",
        "tests/pool/test_spyre_pooler_row_bucketing.py",
        "tests/pool/test_spyre_pooler_select_rows.py",
        "tests/pool/test_spyre_sequence_pooler.py",
        "tests/runtime/test_attention_core_cap.py",
        "tests/runtime/test_attn_group_window_split.py",
        "tests/runtime/test_compile_granularity.py",
        "tests/runtime/test_compile_guard.py",
        "tests/runtime/test_encoder_dense_grid.py",
        "tests/runtime/test_encoder_inline_dispatch.py",
        "tests/runtime/test_inproc_engine.py",
        "tests/runtime/test_kv_cache_overlay.py",
        "tests/runtime/test_logging.py",
        "tests/runtime/test_logits_row_padding.py",
        "tests/runtime/test_no_removed_vllm_imports.py",
        "tests/runtime/test_parallel_warmup_precompile.py",
        "tests/runtime/test_platform.py",
        "tests/runtime/test_sample_rows_on_device.py",
        "tests/runtime/test_sampling_extension.py",
        "tests/runtime/test_sampling_kernels.py",
        "tests/runtime/test_scheduler.py",
        "tests/runtime/test_shape_bucketer.py",
        "tests/runtime/test_sigterm_handler.py",
        "tests/runtime/test_spyre_attn_bucketer.py",
        "tests/runtime/test_spyre_model_loader.py",
        "tests/runtime/test_spyre_model_wrapper.py",
        "tests/runtime/test_top_k_top_p_sort_free.py",
        "tests/runtime/test_transformers_backend_host.py",
        "tests/runtime/test_uniproc_executor.py",
        "tests/runtime/test_warmup_pooler_row_widths.py",
        "tests/runtime/test_worker_kv_memory.py",
        "tests/runtime/test_worker_profile.py",
        "tests/spec_decode/test_checkpoint.py",
        "tests/spec_decode/test_dflash_attention.py",
        "tests/spec_decode/test_dflash_config.py",
        "tests/spec_decode/test_dflash_feedback.py",
        "tests/spec_decode/test_xpress_head.py",
        "tests/spec_decode/test_xpress_proposals.py",
        "tests/spec_decode/test_xpress_upstream.py",
        "tests/test_aggregate_junit_summary.py",
        "tests/test_attn_block_tables.py",
        "tests/test_fp8_linear.py",
        "tests/test_lazy_compile.py",
        "tests/test_run_vllm_benchmarks.py",
        "tests/test_sharding.py",
        "tests/test_spyre_attn_microbench.py",
        "tests/test_tags.py",
        "tests/test_upstream_gating.py",
        "tests/test_write_components_file.py",
    }
)

UNIT_SMOKE_ROWS = frozenset(
    {
        "tests/custom_ops/test_conv.py::test_patch_conv_matches_cpu_reference[1-True-16-272-272]",
        "tests/custom_ops/test_conv.py::test_patch_conv_matches_cpu_reference[2-False-14-336-308]",
        "tests/models/test_clip_vision.py::test_compiled_pipeline_matches_upstream_at_every_budget_on_spyre[MEAN]",
        "tests/models/test_moe_bias.py::test_gathered_matches_the_biased_reference[tp1]",
        "tests/models/test_moe_bias.py::test_gathered_matches_the_biased_reference[tp4]",
        "tests/models/test_moe_bias.py::test_persistent_matches_the_biased_reference[silu-full-16-tp1]",
        "tests/models/test_moe_bias.py::test_persistent_matches_the_biased_reference[silu-full-16-tp4]",
        "tests/models/test_pixtral_vision.py::test_compiled_pipeline_matches_upstream_on_spyre[32]",
    }
)


# tryfirst: the markers must be in place before `-m` deselects.
@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if item.nodeid.split("::", 1)[0] in UNIT_SMOKE_FILES:
            item.add_marker(pytest.mark.unit_smoke_file)
        if item.nodeid in UNIT_SMOKE_ROWS:
            item.add_marker(pytest.mark.unit_smoke)

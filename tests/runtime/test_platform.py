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

"""Unit tests for platform.py configuration logic."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.config.compilation import CompilationConfig


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (None, 128),
        (16, 64),
        (100, 128),
        (64, 64),
        (128, 128),
        (256, 256),
    ],
)
def test_block_size(requested, expected):
    """A user-supplied block size is rounded up to 64; otherwise the Spyre default wins."""
    from spyre_inference.platform import TorchSpyrePlatform

    cache_config = CacheConfig(block_size=requested)
    assert cache_config.user_specified_block_size == (requested is not None)

    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model="Qwen/Qwen3-0.6B",
            max_model_len=1,
            dtype=torch.float16,
            trust_remote_code=True,
        ),
        cache_config=cache_config,
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )

    TorchSpyrePlatform.check_and_update_config(vllm_config)

    assert vllm_config.cache_config.block_size == expected


def test_torch_accelerator_ops_are_noop():
    """Regression for #327: EngineCore shutdown must not crash on accelerator ops."""
    from spyre_inference.platform import _disable_torch_accelerator

    # The module applies the patch at import. A live spyre accelerator would make
    # the real empty_cache() return None too, so assert on identity here.
    assert torch.accelerator.empty_cache.__name__ == "_noop"
    assert torch.accelerator.synchronize.__name__ == "_noop"
    assert torch.accelerator.empty_host_cache.__name__ == "_noop"

    def _raise(*args, **kwargs):
        raise RuntimeError("Cannot access accelerator device when none is available.")

    saved_empty_cache = torch.accelerator.empty_cache
    saved_synchronize = torch.accelerator.synchronize
    saved_empty_host_cache = torch.accelerator.empty_host_cache
    try:
        torch.accelerator.empty_cache = _raise
        torch.accelerator.synchronize = _raise
        torch.accelerator.empty_host_cache = _raise

        _disable_torch_accelerator()

        assert torch.accelerator.empty_cache() is None
        assert torch.accelerator.synchronize() is None
        assert torch.accelerator.empty_host_cache() is None
    finally:
        torch.accelerator.empty_cache = saved_empty_cache
        torch.accelerator.synchronize = saved_synchronize
        torch.accelerator.empty_host_cache = saved_empty_host_cache


def test_memory_info_falls_back_to_host_ram(monkeypatch):
    """Spyre registers no accelerator memory-info hook, so the native call raises;
    vLLM's vision-encoder chunking budget needs a real number back."""
    from spyre_inference.platform import _disable_torch_accelerator

    def _unimplemented(*args, **kwargs):
        raise NotImplementedError("getMemoryInfo is not implemented for this allocator yet.")

    monkeypatch.setattr(torch.accelerator, "get_memory_info", _unimplemented, raising=True)
    _disable_torch_accelerator()

    free, total = torch.accelerator.get_memory_info()
    assert free > 0
    assert total >= free


def test_memory_info_raises_for_the_spyre_device(monkeypatch):
    """The worker sizes the KV cache from the Spyre device's answer; host RAM there would
    size the device cache from the host."""
    from spyre_inference.platform import _disable_torch_accelerator

    def _unimplemented(*args, **kwargs):
        raise NotImplementedError("getMemoryInfo is not implemented for this allocator yet.")

    monkeypatch.setattr(torch.accelerator, "get_memory_info", _unimplemented, raising=True)
    _disable_torch_accelerator()

    with pytest.raises(NotImplementedError, match="KV cache"):
        torch.accelerator.get_memory_info(torch.device("spyre", 1))


def test_memory_info_passes_through_when_the_native_call_works(monkeypatch):
    from spyre_inference.platform import _disable_torch_accelerator

    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda *a, **k: (123, 456))
    _disable_torch_accelerator()

    assert torch.accelerator.get_memory_info() == (123, 456)


@pytest.mark.parametrize(
    ("cpu_kvcache_space", "warns"), [(None, False), ("0", False), ("64", True)]
)
@pytest.mark.parametrize("runner_type", ["generate", "pooling"])
def test_kv_cache_size_is_left_to_the_worker(
    monkeypatch, caplog, runner_type, cpu_kvcache_space, warns
):
    """Neither the block count nor the KV budget is fixed here: the worker measures the
    card (spyre-inference#901), and both flags stay user bypasses. A leftover
    VLLM_CPU_KVCACHE_SPACE, which CpuPlatform would turn into a fixed budget, is dropped,
    with a warning only when it asks for a size."""
    import logging

    from spyre_inference.platform import TorchSpyrePlatform

    if cpu_kvcache_space is None:
        monkeypatch.delenv("VLLM_CPU_KVCACHE_SPACE", raising=False)
    else:
        monkeypatch.setenv("VLLM_CPU_KVCACHE_SPACE", cpu_kvcache_space)
    model_config = ModelConfig(
        model="Qwen/Qwen3-0.6B",
        max_model_len=1024,
        dtype=torch.float16,
        trust_remote_code=True,
    )
    object.__setattr__(model_config, "runner_type", runner_type)
    # VllmConfig already runs the platform's check_and_update_config once.
    with caplog.at_level(logging.WARNING, logger="spyre_inference.platform"):
        caplog.clear()
        vllm_config = VllmConfig(
            model_config=model_config,
            cache_config=CacheConfig(block_size=64),
            compilation_config=CompilationConfig(custom_ops=["all"]),
        )
        TorchSpyrePlatform.check_and_update_config(vllm_config)

    assert vllm_config.cache_config.num_gpu_blocks_override is None
    assert vllm_config.cache_config.kv_cache_memory_bytes is None
    assert "VLLM_CPU_KVCACHE_SPACE" not in os.environ
    warned = any("Ignoring VLLM_CPU_KVCACHE_SPACE" in r.getMessage() for r in caplog.records)
    assert warned == warns


@pytest.mark.parametrize(("cpu_kvcache_space", "conflicts"), [("0", False), ("64", True)])
def test_a_cpu_kv_cache_space_next_to_kv_cache_memory_bytes(
    monkeypatch, cpu_kvcache_space, conflicts
):
    """Both name a KV cache size, so which one the user meant is ambiguous; a 0 names
    none, and the flag stays as given."""
    monkeypatch.setenv("VLLM_CPU_KVCACHE_SPACE", cpu_kvcache_space)
    model_config = ModelConfig(
        model="Qwen/Qwen3-0.6B",
        max_model_len=1024,
        dtype=torch.float16,
        trust_remote_code=True,
    )

    def build() -> VllmConfig:
        return VllmConfig(
            model_config=model_config,
            cache_config=CacheConfig(block_size=64, kv_cache_memory_bytes=3 << 30),
            compilation_config=CompilationConfig(custom_ops=["all"]),
        )

    if conflicts:
        with pytest.raises(ValueError, match="both set the KV cache size"):
            build()
    else:
        assert build().cache_config.kv_cache_memory_bytes == 3 << 30
    assert "VLLM_CPU_KVCACHE_SPACE" not in os.environ


def test_rejects_kv_sharing_fast_prefill():
    model_config = ModelConfig(
        model="Qwen/Qwen3-0.6B",
        max_model_len=128,
        dtype=torch.float16,
        trust_remote_code=True,
    )
    cache_config = CacheConfig(block_size=64, kv_sharing_fast_prefill=True)

    with pytest.raises(ValueError, match="kv_sharing_fast_prefill"):
        VllmConfig(
            model_config=model_config,
            cache_config=cache_config,
            compilation_config=CompilationConfig(custom_ops=["all"]),
        )


def _pooling_platform_config(*, max_model_len=512, max_num_seqs=32, max_num_batched_tokens=512):
    from unittest.mock import MagicMock

    from vllm.config import CompilationMode

    vllm_config = MagicMock()
    vllm_config.model_config.enforce_eager = False
    vllm_config.model_config.runner_type = "pooling"
    vllm_config.model_config.max_model_len = max_model_len
    vllm_config.scheduler_config.max_num_seqs = max_num_seqs
    vllm_config.scheduler_config.max_num_batched_tokens = max_num_batched_tokens
    vllm_config.compilation_config.mode = CompilationMode.STOCK_TORCH_COMPILE
    vllm_config.compilation_config.custom_ops = ["all"]
    # None requests pooling defaults. A MagicMock here is not None and would
    # skip that path (#638).
    vllm_config.compilation_config.compile_sizes = None
    return vllm_config


def test_apply_config_gives_pooling_one_body_shape():
    """The whole point of fixing the body at the budget: one compile size, so the
    encoder attention kernels key on the sequence shapes alone."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _pooling_platform_config(max_num_batched_tokens=512)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)
    assert vllm_config.compilation_config.compile_sizes == [512]
    assert vllm_config.scheduler_config.max_num_batched_tokens == 512


@pytest.mark.parametrize("enforce_eager", [False, True], ids=["compiled", "eager"])
def test_apply_config_caps_roberta_max_model_len_on_both_paths(enforce_eager):
    """Eager pads to the declared length too, so an uncapped 514 would index two rows
    past the position table on every full-length request."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _pooling_platform_config(max_model_len=514)
    vllm_config.model_config.enforce_eager = enforce_eager
    vllm_config.model_config.hf_config = SimpleNamespace(
        architectures=["XLMRobertaForSequenceClassification"],
        max_position_embeddings=514,
        pad_token_id=1,
        position_embedding_type="absolute",
    )
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)
    assert vllm_config.model_config.max_model_len == 512


def test_apply_config_floors_the_pooling_budget_at_max_model_len():
    """Encoder prefill cannot be chunked, so a budget below max_model_len would
    head-of-line block the scheduler forever."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _pooling_platform_config(max_model_len=512, max_num_batched_tokens=256)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)
    assert vllm_config.scheduler_config.max_num_batched_tokens == 512
    assert vllm_config.compilation_config.compile_sizes == [512]


def test_apply_config_keeps_a_fast_body_when_the_model_is_longer_than_2k():
    """bge-reranker-v2-m3 at 8K. The scheduler can still accept one 8K sequence,
    but compile sizes include the 2K and 4K bodies so shorter steps do not pad to 8K."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _pooling_platform_config(
        max_model_len=8192, max_num_seqs=4, max_num_batched_tokens=8192
    )
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)
    assert vllm_config.compilation_config.compile_sizes == [2048, 4096, 8192]
    assert vllm_config.scheduler_config.max_num_batched_tokens == 8192


def test_apply_config_caps_the_pooling_budget_at_the_measured_argmax():
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _pooling_platform_config(max_model_len=512, max_num_batched_tokens=8192)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)
    assert vllm_config.scheduler_config.max_num_batched_tokens == 2048


def test_apply_config_clamps_pooling_max_num_seqs_to_the_widest_rectangle():
    """``max_num_seqs`` above ``budget // 64`` asks for a batch no rectangle holds."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _pooling_platform_config(max_num_seqs=64, max_num_batched_tokens=512)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)
    assert vllm_config.scheduler_config.max_num_seqs == 8  # 512 // 64


def test_apply_config_leaves_a_fitting_pooling_max_num_seqs_alone():
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _pooling_platform_config(max_num_seqs=4, max_num_batched_tokens=2048)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)
    assert vllm_config.scheduler_config.max_num_seqs == 4


def _fake_pad_config(
    head_dim=64,
    num_heads=8,
    *,
    transformers_backend=False,
    runner_type="generate",
    **rope_attrs,
):
    """Minimal vllm_config exposing everything _maybe_pad_head_dim touches.

    hf_config and hf_text_config share one object (the common case). Returns
    (vllm_config, hf_config, model_config) so tests can assert on mutations.
    """
    hf_config = SimpleNamespace(
        num_attention_heads=num_heads,
        hidden_size=head_dim * num_heads,
        head_dim=head_dim,
        **rope_attrs,
    )
    model_config = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_config,
        model_arch_config=SimpleNamespace(head_size=head_dim),
        using_transformers_backend=lambda: transformers_backend,
        runner_type=runner_type,
    )
    return SimpleNamespace(model_config=model_config), hf_config, model_config


def test_pad_head_dim_full_rotary_pads():
    """Full neox rotary (rotary_dim == head_dim): head_dim 96 -> 128, the next 64-multiple.

    transformers 5.x carries all RoPE config in ``rope_parameters``; absence of a
    partial-rotary factor there means full rotary.
    """
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config, hf, mc = _fake_pad_config(
        head_dim=96, rope_parameters={"rope_type": "default", "rope_theta": 10000.0}
    )
    TorchSpyrePlatform._maybe_pad_head_dim(vllm_config)

    assert hf.head_dim == 128
    assert hf._spyre_orig_head_dim == 96
    assert mc.model_arch_config.head_size == 128


def test_pad_head_dim_native_rope_keeps_head_64():
    """A native RoPE model at head_dim 64 needs no padding."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config, hf, mc = _fake_pad_config(
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0}
    )
    TorchSpyrePlatform._maybe_pad_head_dim(vllm_config)

    assert hf.head_dim == 64
    assert not hasattr(hf, "_spyre_orig_head_dim")
    assert mc.model_arch_config.head_size == 64


def test_pad_head_dim_transformers_backend_rope_pads_head_64():
    """The Transformers backend's RoPE splits heads in half, so head_dim 64 -> 128."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config, hf, mc = _fake_pad_config(
        transformers_backend=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    TorchSpyrePlatform._maybe_pad_head_dim(vllm_config)

    assert hf.head_dim == 128
    assert hf._spyre_orig_head_dim == 64
    assert mc.model_arch_config.head_size == 128


def test_pad_head_dim_pads_on_the_transformers_backend():
    """Regression for #597: this used to return early for the Transformers backend."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config, hf, mc = _fake_pad_config(
        head_dim=4,
        num_heads=4,
        transformers_backend=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    TorchSpyrePlatform._maybe_pad_head_dim(vllm_config)

    assert hf.head_dim == 128
    assert hf._spyre_orig_head_dim == 4
    assert mc.model_arch_config.head_size == 128


def test_pad_head_dim_rejects_rope_dim():
    """An absolute rope_dim override won't scale to the padded width -> fail fast."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config, hf, mc = _fake_pad_config(
        head_dim=96,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "rope_dim": 64},
    )
    with pytest.raises(NotImplementedError, match="rope_dim"):
        TorchSpyrePlatform._maybe_pad_head_dim(vllm_config)

    # Bail out before mutating anything.
    assert hf.head_dim == 96
    assert not hasattr(hf, "_spyre_orig_head_dim")
    assert mc.model_arch_config.head_size == 96


def test_pad_head_dim_rejects_partial_rotary_factor():
    """Partial rotary (GPTNeoX/Phi shape) lands in rope_parameters in 5.x -> fail fast."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config, hf, _ = _fake_pad_config(
        head_dim=96,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
    )
    with pytest.raises(NotImplementedError, match="partial_rotary_factor"):
        TorchSpyrePlatform._maybe_pad_head_dim(vllm_config)
    assert hf.head_dim == 96


def test_reduced_rotary_dim_reason_branches():
    """Unit-test the detector directly. All RoPE config lives in rope_parameters (5.x)."""
    from spyre_inference.custom_ops.head_pad import reduced_rotary_dim_reason

    ns = SimpleNamespace
    # Full rotary / no rope config -> not reduced.
    assert reduced_rotary_dim_reason(ns()) is None
    assert reduced_rotary_dim_reason(ns(rope_parameters={"rope_type": "default"})) is None
    assert reduced_rotary_dim_reason(ns(rope_parameters={"partial_rotary_factor": 1.0})) is None

    # Reductions below head_dim.
    assert "rope_dim" in reduced_rotary_dim_reason(ns(rope_parameters={"rope_dim": 64}))
    assert "partial_rotary_factor" in reduced_rotary_dim_reason(
        ns(rope_parameters={"partial_rotary_factor": 0.25})
    )


def test_pad_head_dim_aligned_model_with_rope_dim_not_rejected():
    """head_dim already 128-aligned (e.g. MLA rope_dim models): guard must not fire."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config, hf, _ = _fake_pad_config(
        head_dim=128,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "rope_dim": 64},
    )
    TorchSpyrePlatform._maybe_pad_head_dim(vllm_config)  # returns early, no raise

    assert hf.head_dim == 128
    assert not hasattr(hf, "_spyre_orig_head_dim")


def test_pad_head_dim_pools_a_sub_stick_non_rope_model():
    """granite-embedding-30m-english shape: no RoPE, pooling, head_dim 32 -> 64
    (not 128 -- the RoPE path's width doesn't apply here)."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config, hf, mc = _fake_pad_config(head_dim=32, num_heads=12, runner_type="pooling")
    TorchSpyrePlatform._maybe_pad_head_dim(vllm_config)

    assert hf.head_dim == 64
    assert hf._spyre_orig_head_dim == 32
    assert mc.model_arch_config.head_size == 64


def test_pad_head_dim_skips_a_non_rope_non_pooling_model():
    """OPT/GPT-2 shape: no RoPE, not pooling -> untouched, as before."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config, hf, _ = _fake_pad_config(head_dim=32, num_heads=12, runner_type="generate")
    TorchSpyrePlatform._maybe_pad_head_dim(vllm_config)

    assert hf.head_dim == 32
    assert not hasattr(hf, "_spyre_orig_head_dim")


def test_pad_head_dim_skips_an_already_aligned_pooling_model():
    """head_dim already a 64-multiple (e.g. granite-embedding-125m) -> no-op."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config, hf, _ = _fake_pad_config(head_dim=64, num_heads=12, runner_type="pooling")
    TorchSpyrePlatform._maybe_pad_head_dim(vllm_config)

    assert hf.head_dim == 64
    assert not hasattr(hf, "_spyre_orig_head_dim")


def test_pad_head_dim_pads_hf_text_config_under_any_sub_config_name():
    """The platform pads the config the runner passes read: ``hf_text_config``, which
    ``get_text_config()`` may resolve from e.g. ``llm_config``, not only ``text_config``."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config, text, mc = _fake_pad_config(head_dim=96, rope_parameters={"rope_type": "default"})
    mc.hf_config = SimpleNamespace(llm_config=text)

    TorchSpyrePlatform._maybe_pad_head_dim(vllm_config)

    assert text.head_dim == 128
    assert text._spyre_orig_head_dim == 96


def _defaults_config(enforce_eager: bool, mode) -> VllmConfig:
    """Minimal VllmConfig for exercising apply_config_platform_defaults."""
    from vllm.config.compilation import CompilationMode

    model_config = ModelConfig(
        model="Qwen/Qwen3-0.6B",
        max_model_len=1,
        dtype=torch.float16,
        trust_remote_code=True,
        enforce_eager=enforce_eager,
    )
    compilation_config = CompilationConfig()
    if mode is not None:
        compilation_config.mode = getattr(CompilationMode, mode)

    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(),
        compilation_config=compilation_config,
    )
    # On POWER, construction resolves `auto` to `spyre`. These tests then mutate the config
    # (quantization, speculative_config, ...) into one the spyre loader rejects, and none of
    # them is about the loader, so keep the stock `auto`.
    vllm_config.load_config.load_format = "auto"
    return vllm_config


def test_compile_default_is_stock_when_not_eager():
    """--enforce-eager off ⇒ default to STOCK_TORCH_COMPILE, keeping CustomOp dispatch."""
    from vllm.config.compilation import CompilationMode

    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=False, mode=None)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.mode == CompilationMode.STOCK_TORCH_COMPILE
    assert "all" in vllm_config.compilation_config.custom_ops


def test_enforce_eager_forces_none():
    """--enforce-eager on ⇒ CompilationMode.NONE (everything eager)."""
    from vllm.config.compilation import CompilationMode

    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=True, mode=None)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.mode == CompilationMode.NONE


def test_enforce_eager_is_the_only_eager_switch():
    """An explicit mode=NONE without --enforce-eager is still overridden to STOCK."""
    from vllm.config.compilation import CompilationMode

    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=False, mode="NONE")
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.mode == CompilationMode.STOCK_TORCH_COMPILE


def test_collectives_bypass_the_vllm_custom_op_wrappers():
    """Collectives must reach `SpyreCommunicator` directly, not via torch.ops.vllm.*."""
    from spyre_inference.platform import TorchSpyrePlatform

    assert TorchSpyrePlatform.use_custom_op_collectives() is False


@pytest.mark.parametrize("field", ["data_parallel_size", "pipeline_parallel_size"])
def test_only_tensor_parallelism_is_accepted(field):
    """DP and PP are rejected: the device collectives require TP group == world."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=True, mode=None)
    setattr(vllm_config.parallel_config, field, 2)

    with pytest.raises(ValueError, match="Spyre does not support"):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


def test_fly_rejection_sampling_is_rejected(monkeypatch):
    """FLy is Triton-only, and upstream's CPU guard misses the spyre runner device."""
    from types import SimpleNamespace

    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=True, mode=None)
    # Reset load_format to "auto" because speculative decoding configs stay on the stock loader
    vllm_config.load_config.load_format = "auto"
    monkeypatch.setattr(
        vllm_config, "speculative_config", SimpleNamespace(rejection_sample_method="fly")
    )

    with pytest.raises(ValueError, match="rejection_sample_method='fly'"):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


def test_bfloat16_is_rejected_under_tensor_parallelism():
    """torch-spyre's all_reduce is fp16-only on both the eager (SpyreCCLBackend) and
    compiled (`spyre.allreduce_plan`) paths, so bf16 + TP>1 must fail at startup rather
    than minutes into warmup.
    """
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=True, mode=None)
    vllm_config.model_config.dtype = torch.bfloat16
    vllm_config.parallel_config.tensor_parallel_size = 2

    with pytest.raises(ValueError, match="tensor_parallel_size > 1 with"):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


def test_quantization_is_rejected_with_bfloat16():
    """``SpyreFp8LinearKernel`` emits float16 only, so FP8 + bf16 must fail at startup."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=True, mode=None)
    vllm_config.model_config.dtype = torch.bfloat16
    vllm_config.model_config.quantization = "fp8"

    with pytest.raises(ValueError, match="does not support quantization"):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


def _compressed_tensors_config(weight_bits: int, weight_type: str, targets: list[str]) -> dict:
    """The part of a compressed-tensors ``quantization_config`` the FP8 check reads."""
    return {
        "quant_method": "compressed-tensors",
        "config_groups": {
            "group_0": {
                "targets": targets,
                "weights": {"num_bits": weight_bits, "type": weight_type},
            }
        },
    }


_FP8_LINEARS = _compressed_tensors_config(8, "float", ["Linear"])


@pytest.mark.parametrize(
    ("quantization", "quant_cfg", "requested", "expected"),
    [
        ("fp8", None, "auto", "fp8"),
        ("compressed-tensors", _FP8_LINEARS, "auto", "fp8"),
        ("fp8", None, "fp8_e4m3", "fp8_e4m3"),
        ("fp8", None, "float16", "float16"),
        ("fp8", None, "bfloat16", "float16"),
        ("compressed-tensors", _compressed_tensors_config(4, "int", ["Linear"]), "auto", "auto"),
        ("compressed-tensors", _compressed_tensors_config(8, "float", ["lm_head"]), "auto", "auto"),
        ("gptq", None, "auto", "auto"),
        (None, None, "auto", "auto"),
        (None, None, "fp8", "fp8"),
    ],
)
def test_fp8_model_defaults_to_an_fp8_kv_cache(
    monkeypatch, quantization, quant_cfg, requested, expected
):
    """``auto`` gives a model with FP8 linears an FP8 cache; an explicit dtype wins, and
    either 16-bit one keeps a float16 cache. vLLM runs the hook again after the EngineCore
    handshake, so a second pass must leave the result alone."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=True, mode=None)
    vllm_config.load_config.load_format = "auto"
    vllm_config.model_config.quantization = quantization
    monkeypatch.setattr(
        vllm_config.model_config.hf_config, "quantization_config", quant_cfg, raising=False
    )
    vllm_config.cache_config.cache_dtype = requested

    TorchSpyrePlatform.check_and_update_config(vllm_config)
    assert vllm_config.cache_config.cache_dtype == expected

    TorchSpyrePlatform.check_and_update_config(vllm_config)
    assert vllm_config.cache_config.cache_dtype == expected


def test_fp8_model_keeps_a_model_dtype_cache_below_a_float8_stick(monkeypatch):
    """A head size that does not fill a float8 stick cannot hold an FP8 cache."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=True, mode=None)
    vllm_config.load_config.load_format = "auto"
    vllm_config.model_config.quantization = "fp8"
    monkeypatch.setattr(vllm_config.model_config, "get_head_size", lambda: 64)

    TorchSpyrePlatform.check_and_update_config(vllm_config)

    assert vllm_config.cache_config.cache_dtype == "auto"


def test_alibi_model_is_rejected(monkeypatch):
    """Neither attention layout implements ALiBi; fail in the front end, not in the worker."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=True, mode=None)
    # The Falcon spelling of the flag `ModelConfig.uses_alibi` reads.
    monkeypatch.setattr(vllm_config.model_config.hf_text_config, "alibi", True, raising=False)

    with pytest.raises(ValueError, match="does not support ALiBi"):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


def test_bfloat16_is_accepted_at_tp1():
    """The guard above must not reject the single-card bf16 path."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=True, mode=None)
    vllm_config.model_config.dtype = torch.bfloat16

    TorchSpyrePlatform.check_and_update_config(vllm_config)


def test_raise_dynamo_recompile_limits_survives_a_clobber():
    """torch_spyre's autoload lowers cache_size_limit to 1024; re-asserting must win."""
    import torch._dynamo

    from spyre_inference.platform import _raise_dynamo_recompile_limits

    saved = (
        torch._dynamo.config.cache_size_limit,
        torch._dynamo.config.accumulated_recompile_limit,
    )
    try:
        torch._dynamo.config.cache_size_limit = 1024
        torch._dynamo.config.accumulated_recompile_limit = 256

        _raise_dynamo_recompile_limits()

        assert torch._dynamo.config.cache_size_limit == 100000
        assert torch._dynamo.config.accumulated_recompile_limit == 100000
    finally:
        (
            torch._dynamo.config.cache_size_limit,
            torch._dynamo.config.accumulated_recompile_limit,
        ) = saved


_opaque_region: list = []


@torch.library.custom_op("spyre_platform_test::opaque", mutates_args=())
def _opaque(x: torch.Tensor) -> torch.Tensor:
    return _opaque_region[0](x)


@_opaque.register_fake
def _(x):
    return torch.empty_like(x)


def test_a_region_compiled_inside_an_opaque_op_compiles_once_with_the_check_off():
    """A region an opaque op compiles on first use, as moe_forward's are.

    Its first compile runs inside a graph's first call, which AOTAutograd's custom-op aliasing
    check wraps in a dispatch mode; the region's guards then fail on a plain tensor's dispatch
    keys at the next call, and it compiles again. The worker turns the check off.
    """
    import torch._functorch.config
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()
    # A plain tensor, as the MoE expert aliases are (built at load, outside the
    # inference_mode every test runs in); the calls' inputs are inference tensors.
    with torch.inference_mode(False):
        weight = torch.randn(8, 8)
    _opaque_region[:] = [torch.compile(lambda x: x @ weight, backend=counter, fullgraph=True)]
    block = torch.compile(lambda x: _opaque(x.sin()).cos(), backend="aot_eager", fullgraph=True)
    with torch._functorch.config.patch(check_custom_op_aliasing=False):
        for _ in range(3):
            block(torch.randn(4, 8))

    assert counter.frame_count == 1


def test_the_check_off_only_for_warmup_compiles_the_region_at_the_first_request():
    """Why the worker keeps the check off instead of patching it around warmup: a graph's
    first call counts only while the check is on, so the first request after warmup runs
    under the dispatch mode and compiles the region again there."""
    import torch._functorch.config
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()
    with torch.inference_mode(False):
        weight = torch.randn(8, 8)
    _opaque_region[:] = [torch.compile(lambda x: weight @ x.t(), backend=counter, fullgraph=True)]
    block = torch.compile(lambda x: _opaque(x.cos()).sin(), backend="aot_eager", fullgraph=True)
    with torch._functorch.config.patch(check_custom_op_aliasing=False):
        block(torch.randn(8, 8))  # warmup
    warmed = counter.frame_count
    with torch._functorch.config.patch(check_custom_op_aliasing=True):
        block(torch.randn(8, 8))  # the first request

    assert (warmed, counter.frame_count) == (1, 2)


def test_the_worker_turns_the_custom_op_aliasing_check_off():
    """Set in the worker, where the graphs are compiled and run, not at platform import:
    the API server, tests and tools keep the check."""
    import inspect

    import spyre_inference.platform
    from spyre_inference.v1.worker.spyre.worker import SpyreWorkerV2

    assert "check_custom_op_aliasing = False" in inspect.getsource(SpyreWorkerV2.init_device)
    assert "check_custom_op_aliasing" not in inspect.getsource(spyre_inference.platform)


def test_worker_reasserts_recompile_limits_after_autoload():
    """The re-assert must come *after* torch_spyre._autoload(), or it is undone."""
    import inspect

    from spyre_inference.v1.worker.spyre.worker import SpyreWorkerV2

    src = inspect.getsource(SpyreWorkerV2.init_device)
    assert src.index("torch_spyre._autoload()") < src.index("_raise_dynamo_recompile_limits()")


def test_compile_sizes_default_generated():
    """Defaults are powers of two up to max_num_seqs, plus one prefill bucket."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=False, mode=None)
    vllm_config.compilation_config.compile_sizes = None
    vllm_config.scheduler_config.max_num_seqs = 4
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.compile_sizes == [1, 2, 4, 512]


def test_compile_sizes_default_includes_non_power_of_two_max_num_seqs():
    """A max_num_seqs that is not a power of two still gets its own bucket."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=False, mode=None)
    vllm_config.compilation_config.compile_sizes = None
    vllm_config.scheduler_config.max_num_seqs = 6
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.compile_sizes == [1, 2, 4, 6, 512]


def test_compile_sizes_user_provided_respected():
    """User-supplied compile_sizes must not be overwritten."""
    from spyre_inference.platform import TorchSpyrePlatform

    user_sizes = [32, 64, 128]
    vllm_config = _defaults_config(enforce_eager=False, mode=None)
    vllm_config.compilation_config.compile_sizes = user_sizes

    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.compile_sizes == user_sizes


def test_compile_sizes_user_provided_caps_scheduler():
    """max_num_batched_tokens is capped to max(user-supplied compile_sizes)."""
    from spyre_inference.platform import TorchSpyrePlatform

    user_sizes = [16, 32, 64]
    vllm_config = _defaults_config(enforce_eager=False, mode=None)
    vllm_config.compilation_config.compile_sizes = user_sizes

    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.scheduler_config.max_num_batched_tokens == 64


def test_compile_sizes_default_caps_at_max_num_batched_tokens():
    """Default bucket generation respects max_num_batched_tokens as upper bound."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=False, mode=None)
    vllm_config.compilation_config.compile_sizes = None
    vllm_config.scheduler_config.max_num_seqs = 4
    vllm_config.scheduler_config.max_num_batched_tokens = 32

    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.compile_sizes == [1, 2, 4, 32]
    assert vllm_config.scheduler_config.max_num_batched_tokens == 32


@pytest.mark.parametrize(
    ("budget", "user_budget", "sizes"),
    [
        pytest.param(2048, None, [1, 2, 4, 512], id="unset_default_is_capped"),
        pytest.param(1024, 1024, [1, 2, 4, 512, 1024], id="user_budget_keeps_512"),
        pytest.param(2048, 1024, [1, 2, 4, 512], id="budget_not_from_user_is_capped"),
        pytest.param(256, 256, [1, 2, 4, 256], id="user_budget_below_default"),
    ],
)
def test_compile_sizes_default_honors_a_user_budget(monkeypatch, budget, user_budget, sizes):
    from spyre_inference.platform import TorchSpyrePlatform

    monkeypatch.setattr(TorchSpyrePlatform, "_user_max_num_batched_tokens", user_budget)
    vllm_config = _defaults_config(enforce_eager=False, mode=None)
    vllm_config.compilation_config.compile_sizes = None
    vllm_config.scheduler_config.max_num_seqs = 4
    vllm_config.scheduler_config.max_num_batched_tokens = budget

    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.compile_sizes == sizes
    assert vllm_config.scheduler_config.max_num_batched_tokens == sizes[-1]


@pytest.mark.parametrize(("budget", "expect_warn"), [(1024, False), (2048, True)])
def test_compile_sizes_warns_above_twice_the_default(monkeypatch, caplog, budget, expect_warn):
    import logging

    from spyre_inference.platform import TorchSpyrePlatform

    monkeypatch.setattr(TorchSpyrePlatform, "_user_max_num_batched_tokens", budget)
    vllm_config = _defaults_config(enforce_eager=False, mode=None)
    vllm_config.compilation_config.compile_sizes = None
    vllm_config.scheduler_config.max_num_seqs = 4
    vllm_config.scheduler_config.max_num_batched_tokens = budget

    with caplog.at_level(logging.WARNING, logger="spyre_inference.platform"):
        caplog.clear()
        TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.compile_sizes == [1, 2, 4, 512, budget]
    warned = any("torch-spyre#5250" in r.message for r in caplog.records)
    assert warned == expect_warn


@pytest.mark.parametrize(
    ("budget", "user_budget", "sizes", "expected"),
    [
        pytest.param(
            256,
            256,
            [1024],
            "WARNING Raising max_num_batched_tokens from 256 to 1024",
            id="user_raised",
        ),
        pytest.param(
            4096,
            4096,
            [1024],
            "WARNING Capping max_num_batched_tokens from 4096 to 1024",
            id="user_capped",
        ),
        pytest.param(
            4096,
            None,
            [1024],
            "INFO Capping max_num_batched_tokens from 4096 to 1024",
            id="default_capped",
        ),
        pytest.param(1024, None, [1024], None, id="unchanged"),
    ],
)
def test_batched_token_cap_logs_only_a_change(
    monkeypatch, caplog, budget, user_budget, sizes, expected
):
    import logging

    from vllm.logger import _print_info_once

    from spyre_inference.platform import TorchSpyrePlatform

    _print_info_once.cache_clear()
    monkeypatch.setattr(TorchSpyrePlatform, "_user_max_num_batched_tokens", user_budget)
    vllm_config = _defaults_config(enforce_eager=False, mode=None)
    vllm_config.compilation_config.compile_sizes = sizes
    vllm_config.scheduler_config.max_num_batched_tokens = budget

    with caplog.at_level(logging.INFO, logger="spyre_inference.platform"):
        caplog.clear()
        TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.scheduler_config.max_num_batched_tokens == sizes[-1]
    logged = [
        f"{r.levelname} {r.getMessage()}"
        for r in caplog.records
        if "max_num_batched_tokens from" in r.getMessage()
    ]
    assert logged == ([] if expected is None else [f"{expected}, the largest body bucket."])


@pytest.mark.parametrize(
    ("flag", "budget", "sizes"), [(None, 512, [512]), (1024, 1024, [512, 1024])]
)
def test_engine_args_budget_reaches_the_scheduler(monkeypatch, flag, budget, sizes):
    """Through EngineArgs: an omitted flag keeps the default, a passed one is honored."""
    from vllm.engine.arg_utils import EngineArgs

    from spyre_inference.platform import TorchSpyrePlatform

    monkeypatch.setattr(TorchSpyrePlatform, "_user_max_num_batched_tokens", None)
    vllm_config = EngineArgs(
        model="Qwen/Qwen3-0.6B", max_model_len=4096, max_num_batched_tokens=flag
    ).create_engine_config()

    assert vllm_config.scheduler_config.max_num_batched_tokens == budget
    assert vllm_config.compilation_config.compile_sizes[-len(sizes) :] == sizes


@pytest.mark.parametrize(
    ("usage_context", "performance_mode", "max_num_seqs", "want"),
    [
        ("LLM_CLASS", "balanced", None, 32),
        ("OPENAI_API_SERVER", "balanced", None, 32),
        # Upstream would double the default.
        ("LLM_CLASS", "throughput", None, 32),
        # Not in upstream's table, whose SchedulerConfig fallback would give 128.
        ("ENGINE_CONTEXT", "balanced", None, 32),
        ("LLM_CLASS", "balanced", 64, 64),
    ],
)
def test_engine_args_caps_an_unset_max_num_seqs(
    usage_context, performance_mode, max_num_seqs, want
):
    """An unset --max-num-seqs stays at 32 in every context and mode; a user's value is kept."""
    from vllm.engine.arg_utils import EngineArgs
    from vllm.usage.usage_lib import UsageContext

    vllm_config = EngineArgs(
        model="Qwen/Qwen3-0.6B",
        max_model_len=2048,
        max_num_seqs=max_num_seqs,
        performance_mode=performance_mode,
    ).create_engine_config(usage_context=UsageContext[usage_context])

    assert vllm_config.scheduler_config.max_num_seqs == want


def _speculative_defaults_config(num_speculative_tokens: int, max_num_seqs: int) -> VllmConfig:
    from vllm.config import SpeculativeConfig

    vllm_config = _defaults_config(enforce_eager=False, mode=None)
    vllm_config.compilation_config.compile_sizes = None
    vllm_config.scheduler_config.max_num_seqs = max_num_seqs
    vllm_config.speculative_config = SpeculativeConfig(
        method="suffix",
        num_speculative_tokens=num_speculative_tokens,
    )
    return vllm_config


def test_compile_sizes_default_adds_verification_ladder_for_speculative_decoding():
    """A decode step packs up to 1+k tokens per sequence; it must not pad to the prefill bucket."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _speculative_defaults_config(num_speculative_tokens=3, max_num_seqs=5)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.compile_sizes == [1, 2, 4, 5, 8, 16, 32, 512]


@pytest.mark.parametrize("k", [5, 8])
def test_compile_sizes_verification_ladder_rounds_up_to_powers_of_two(k):
    """An exact n x (1+k) ladder would add six sizes here instead of three."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _speculative_defaults_config(num_speculative_tokens=k, max_num_seqs=32)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    assert vllm_config.compilation_config.compile_sizes == sizes


def test_compile_sizes_are_not_rounded_without_speculative_decoding():
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=False, mode=None)
    vllm_config.compilation_config.compile_sizes = None
    vllm_config.scheduler_config.max_num_seqs = 5
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.compile_sizes == [1, 2, 4, 5, 512]


def test_compile_sizes_verification_ladder_adapts_to_num_speculative_tokens():
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _speculative_defaults_config(num_speculative_tokens=1, max_num_seqs=4)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    # rungs {1,2,4} x (1+k=2) = {2,4,8}
    assert vllm_config.compilation_config.compile_sizes == [1, 2, 4, 8, 512]


def test_compile_sizes_verification_ladder_is_clamped_to_the_prefill_bucket():
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _speculative_defaults_config(num_speculative_tokens=3, max_num_seqs=256)
    vllm_config.scheduler_config.max_num_batched_tokens = 512
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    # 128 x 4 and 256 x 4 both land on the 512 cap and add nothing.
    sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    assert vllm_config.compilation_config.compile_sizes == sizes


def test_compile_sizes_user_provided_wins_over_the_verification_ladder():
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _speculative_defaults_config(num_speculative_tokens=3, max_num_seqs=5)
    vllm_config.compilation_config.compile_sizes = [8, 512]
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.compile_sizes == [8, 512]


def test_engine_args_honors_a_user_max_model_len_above_the_derived_cap():
    """``check_max_model_len`` caps only a derived length; a user's 128k passes through."""
    from vllm.engine.arg_utils import EngineArgs

    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = EngineArgs(
        model="ibm-ai-platform/micro-g3.3-8b-instruct-1b", max_model_len=131072, max_num_seqs=8
    ).create_engine_config()

    assert vllm_config.model_config.max_model_len == 131072
    assert TorchSpyrePlatform._DEFAULT_DERIVED_MAX_MODEL_LEN < 131072


def test_compile_sizes_empty_list_opts_out():
    """An explicit empty list disables bucketing and leaves the scheduler alone."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=False, mode=None)
    vllm_config.compilation_config.compile_sizes = []
    vllm_config.scheduler_config.max_num_batched_tokens = 32

    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert vllm_config.compilation_config.compile_sizes == []
    assert vllm_config.scheduler_config.max_num_batched_tokens == 32


def test_compile_sizes_not_set_when_eager():
    """--enforce-eager should skip compile_sizes generation entirely."""
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = _defaults_config(enforce_eager=True, mode=None)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)

    assert not vllm_config.compilation_config.compile_sizes


def test_get_cpu_count_num_cpus_override(monkeypatch):
    """SPYRE_NUM_CPUS takes precedence over any detection."""
    from spyre_inference.threading_config import get_cpu_count

    monkeypatch.setenv("SPYRE_NUM_CPUS", "6")
    count, message = get_cpu_count()
    assert count == 6.0
    assert "SPYRE_NUM_CPUS" in message


def _force_cpu_count(monkeypatch, value):
    """Pin get_cpu_count so threading tests don't depend on the host."""
    import spyre_inference.threading_config as tc

    monkeypatch.setattr(tc, "get_cpu_count", lambda use_logical_cpus=False: (value, "forced"))


def test_configure_threading_overrides_when_enabled(monkeypatch):
    """Enabled (the default) → every threading env is set to cpus/worker."""
    from spyre_inference.threading_config import THREADING_ENVS, configure_threading

    monkeypatch.delenv("SPYRE_UPDATE_THREAD_CONFIG", raising=False)  # default = on
    monkeypatch.setenv("OMP_NUM_THREADS", "128")  # the "wildly high" k8s default
    _force_cpu_count(monkeypatch, 8.0)

    configure_threading(worker_count=2)

    for env in THREADING_ENVS:
        assert os.environ[env] == "4", env  # ceil(8 / 2)


def test_configure_threading_single_worker_uses_full_count(monkeypatch):
    """TP=1 clamps to the detected budget, not the host core count."""
    from spyre_inference.threading_config import configure_threading

    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "128")
    _force_cpu_count(monkeypatch, 8.0)

    configure_threading(worker_count=1)

    assert os.environ["OMP_NUM_THREADS"] == "8"


def test_configure_threading_warn_only_leaves_envs_untouched(monkeypatch):
    """Disabled → the env is left as-is (only a warning is logged)."""
    from spyre_inference.threading_config import configure_threading

    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "0")
    monkeypatch.setenv("OMP_NUM_THREADS", "128")
    _force_cpu_count(monkeypatch, 8.0)

    configure_threading(worker_count=1)

    assert os.environ["OMP_NUM_THREADS"] == "128"


def test_configure_threading_sets_passive_wait_policy(monkeypatch):
    """Enabled → idle OpenMP workers sleep instead of spinning on the CPU quota."""
    from spyre_inference.threading_config import configure_threading

    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "1")
    monkeypatch.setenv("OMP_WAIT_POLICY", "")  # recorded, so undo removes what the code sets
    monkeypatch.delenv("OMP_WAIT_POLICY")
    _force_cpu_count(monkeypatch, 8.0)

    configure_threading(worker_count=4)

    assert os.environ["OMP_WAIT_POLICY"] == "PASSIVE"


def test_configure_threading_raises_when_undetectable(monkeypatch):
    """Enabled but no CPU count detectable → fail loudly rather than guess."""
    from spyre_inference.threading_config import configure_threading

    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "1")
    _force_cpu_count(monkeypatch, None)

    with pytest.raises(RuntimeError, match="SPYRE_NUM_CPUS"):
        configure_threading(worker_count=1)


def test_banner_logs_once_per_model(monkeypatch, caplog):
    import logging

    from spyre_inference.platform import TorchSpyrePlatform

    monkeypatch.setattr(TorchSpyrePlatform, "_banner_models", set())
    # The one-line form, as under a custom logging config.
    monkeypatch.setattr("spyre_inference.platform.current_formatter_type", lambda lgr: None)
    with caplog.at_level(logging.INFO, logger="spyre_inference.platform"):
        caplog.clear()
        TorchSpyrePlatform.log_server_boot(SimpleNamespace(model_config=None))
        for model in ("org/a", "org/a", "org/b"):
            TorchSpyrePlatform.log_server_boot(
                SimpleNamespace(model_config=SimpleNamespace(model=model))
            )
    banners = [r.getMessage() for r in caplog.records if "serving model" in r.getMessage()]
    assert [m.rsplit(" ", 1)[-1] for m in banners] == ["org/a", "org/b"]


def _vision_config(
    *, eager=False, budgets=(), multimodal=True, batched_tokens=2048, chunked_mm=True
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="Gemma4ForConditionalGeneration",
            is_multimodal_model=multimodal,
            max_model_len=4096,
            enforce_eager=eager,
        ),
        compilation_config=SimpleNamespace(encoder_cudagraph_token_budgets=list(budgets)),
        scheduler_config=SimpleNamespace(
            max_num_encoder_input_tokens=batched_tokens,
            encoder_cache_size=batched_tokens,
            max_num_batched_tokens=batched_tokens,
            disable_chunked_mm_input=not chunked_mm,
        ),
    )


@pytest.fixture
def vision_limit(monkeypatch):
    """The platform's image limit for gemma 4 at the engine's default 280 soft tokens."""
    from vllm.multimodal import MULTIMODAL_REGISTRY

    import spyre_inference.models as models
    from spyre_inference.models.gemma4_mm import SpyreGemma4ForConditionalGeneration
    from spyre_inference.platform import TorchSpyrePlatform

    monkeypatch.setattr(models, "spyre_model_cls", lambda arch: SpyreGemma4ForConditionalGeneration)
    info = SimpleNamespace(get_mm_max_tokens_per_item=lambda seq_len, counts: {"image": 280})
    monkeypatch.setattr(MULTIMODAL_REGISTRY, "get_processing_info", lambda model_config: info)
    monkeypatch.setattr(TorchSpyrePlatform, "_vision_token_limits", {})

    def limit(config=None, **kwargs):
        TorchSpyrePlatform._set_vision_token_limit(config or _vision_config(**kwargs))
        return TorchSpyrePlatform._vision_token_limits.get("image")

    return limit


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, 280),
        ({"budgets": (64, 128, 256, 280, 576, 1152)}, 1152),
        ({"budgets": (64, 512)}, 512),
        ({"budgets": (576,), "eager": True}, None),
        ({"multimodal": False}, None),
    ],
)
def test_vision_token_limit_is_the_largest_budget_the_worker_compiles(
    vision_limit, kwargs, expected
):
    assert vision_limit(**kwargs) == expected


def test_vision_token_limit_is_off_for_a_model_without_the_vision_mixin(vision_limit, monkeypatch):
    import spyre_inference.models as models

    monkeypatch.setattr(models, "spyre_model_cls", lambda arch: object)
    assert vision_limit() is None


def test_the_encoder_cache_holds_the_largest_image_a_request_may_carry(vision_limit):
    config = _vision_config(budgets=(64, 128, 256, 280, 576, 1152), batched_tokens=512)
    vision_limit(config)
    scheduler_config = config.scheduler_config
    assert scheduler_config.max_num_encoder_input_tokens == 1152
    assert scheduler_config.encoder_cache_size == 1152


def test_unchunked_mm_input_rejects_a_budget_above_the_batched_tokens(vision_limit):
    config = _vision_config(budgets=(64, 512), batched_tokens=512, chunked_mm=False)
    assert vision_limit(config) == 512
    with pytest.raises(ValueError, match="encoder_cudagraph_token_budgets.*disable-chunked"):
        vision_limit(_vision_config(budgets=(64, 1152), batched_tokens=512, chunked_mm=False))


def test_a_bare_config_keeps_the_vision_token_limit(vision_limit):
    from vllm.config import VllmConfig

    from spyre_inference.platform import TorchSpyrePlatform

    vision_limit()
    TorchSpyrePlatform.check_and_update_config(VllmConfig())
    assert TorchSpyrePlatform._vision_token_limits == {"image": 280}


def _image_input(*embeds, length=None, modality="image"):
    from vllm.multimodal.inputs import PlaceholderRange

    ranges = [
        PlaceholderRange(
            offset=0,
            length=length or n,
            is_embed=None if length is None else torch.arange(length) < n,
        )
        for n in embeds
    ]
    return {"type": "multimodal", "mm_placeholders": {modality: ranges}}


@pytest.mark.parametrize(
    ("limit", "inputs"),
    [
        (280, _image_input(256, 280)),
        # Counts the soft tokens, not the begin/end-of-image tokens around them.
        (280, _image_input(280, length=290)),
        (None, _image_input(1120)),
        (280, _image_input(750, modality="audio")),
        (280, {"type": "token", "prompt_token_ids": [1, 2]}),
    ],
)
def test_validate_request_accepts_what_the_encoder_compiled_for(monkeypatch, limit, inputs):
    from spyre_inference.platform import TorchSpyrePlatform

    limits = {} if limit is None else {"image": limit}
    monkeypatch.setattr(TorchSpyrePlatform, "_vision_token_limits", limits)
    TorchSpyrePlatform.validate_request(inputs, None)


@pytest.mark.parametrize("modality", ["image", "video"])
def test_validate_request_rejects_an_item_above_its_modality_limit(monkeypatch, modality):
    from vllm.exceptions import VLLMValidationError

    from spyre_inference.platform import TorchSpyrePlatform

    monkeypatch.setattr(TorchSpyrePlatform, "_vision_token_limits", {"image": 280, "video": 280})
    with pytest.raises(VLLMValidationError, match="encoder_cudagraph_token_budgets") as err:
        TorchSpyrePlatform.validate_request(_image_input(256, 281, modality=modality), None)
    assert (err.value.parameter, err.value.value) == ("mm_processor_kwargs", 281)


def test_vision_slicing_installs_its_connector_as_a_consumer(monkeypatch):
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
    from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory

    from spyre_inference.platform import TorchSpyrePlatform
    from spyre_inference.v1.core import vision_slices

    slicing = vision_slices.VisionSlicing(6, 4, ("image",), "images")
    monkeypatch.setattr(vision_slices, "vision_slicing", lambda vllm_config: slicing)
    monkeypatch.setattr(TorchSpyrePlatform, "_sliced_modalities", ())
    monkeypatch.setattr(TorchSpyrePlatform, "_sliced_pixels_key", "pixel_values")
    config = SimpleNamespace(ec_transfer_config=None)
    TorchSpyrePlatform._install_vision_slicing(config)

    ec_config = config.ec_transfer_config
    # A producer would also make vLLM load the encoder alone.
    assert ec_config.is_ec_consumer and not ec_config.is_ec_producer
    connector = ECConnectorFactory.create_connector(config, ECConnectorRole.SCHEDULER)
    assert isinstance(connector, vision_slices.SpyreVisionSliceConnector)
    assert connector._slicing == slicing
    assert TorchSpyrePlatform._sliced_modalities == ("image",)
    assert TorchSpyrePlatform._sliced_pixels_key == "images"


def test_pixtral_names_its_pixels_images():
    from spyre_inference.models._vision_encoder import SpyreVisionEncoderMixin
    from spyre_inference.models.pixtral import SpyrePixtralForConditionalGeneration

    assert SpyreVisionEncoderMixin.vision_pixels_key == "pixel_values"
    assert SpyrePixtralForConditionalGeneration.vision_pixels_key == "images"


def _mm_items(modality: str, *items):
    return {"type": "multimodal", "mm_kwargs": {modality: list(items)}, "mm_placeholders": {}}


def _pixels(missing: bool = False, key: str = "pixel_values"):
    return {key: SimpleNamespace(data=None if missing else torch.zeros(1))}


def _sliced(monkeypatch, pixels_key: str = "pixel_values") -> None:
    from spyre_inference.platform import TorchSpyrePlatform

    monkeypatch.setattr(TorchSpyrePlatform, "_sliced_modalities", ("image",))
    monkeypatch.setattr(TorchSpyrePlatform, "_sliced_pixels_key", pixels_key)


@pytest.mark.parametrize("key", ["pixel_values", "images"])
def test_sliced_vision_accepts_pixels_and_processor_cache_hits(monkeypatch, key):
    from spyre_inference.platform import TorchSpyrePlatform

    _sliced(monkeypatch, key)
    TorchSpyrePlatform.validate_request(_mm_items("image", _pixels(key=key), None), None)


@pytest.mark.parametrize(
    ("pixels_key", "item"),
    [
        ("pixel_values", {"image_embeds": SimpleNamespace(data=torch.zeros(1))}),
        ("pixel_values", _pixels(missing=True)),
        ("images", _pixels(missing=True, key="images")),
        # The model reads ``images``, so these pixels would never reach the tower.
        ("images", _pixels()),
    ],
    ids=["embeddings", "missing", "missing-images", "another-models-key"],
)
def test_sliced_vision_rejects_images_without_pixels(monkeypatch, pixels_key, item):
    """As an encoder cache consumer, vLLM accepts these; a pass needs the pixels."""
    from vllm.exceptions import VLLMValidationError

    from spyre_inference.platform import TorchSpyrePlatform

    _sliced(monkeypatch, pixels_key)
    with pytest.raises(VLLMValidationError, match="pre-computed embeddings"):
        TorchSpyrePlatform.validate_request(_mm_items("image", item), None)
    monkeypatch.setattr(TorchSpyrePlatform, "_sliced_modalities", ())
    TorchSpyrePlatform.validate_request(_mm_items("image", item), None)


def test_sliced_vision_rejects_embeddings_for_other_modalities(monkeypatch):
    """The consumer role turns embeddings on engine-wide, not just for the sliced modalities."""
    from vllm.exceptions import VLLMValidationError

    from spyre_inference.platform import TorchSpyrePlatform

    _sliced(monkeypatch)
    audio = {"audio_features": SimpleNamespace(data=torch.zeros(1))}
    TorchSpyrePlatform.validate_request(_mm_items("audio", audio), None)
    embeds = {"audio_embeds": SimpleNamespace(data=torch.zeros(1))}
    with pytest.raises(VLLMValidationError, match="pre-computed embeddings"):
        TorchSpyrePlatform.validate_request(_mm_items("audio", embeds), None)


@pytest.mark.parametrize(
    ("max_model_len", "want"),
    [(128, 16), (256, 8), (512, 4), (514, 4), (2048, 4), (8192, 4)],
)
def test_pooling_default_max_num_seqs_widens_short_models_only(monkeypatch, max_model_len, want):
    from vllm.engine.arg_utils import EngineArgs

    from spyre_inference.platform import TorchSpyrePlatform

    def _vllm_default(self, usage_context, model_config, parallel_config):
        self.max_num_seqs = 256

    monkeypatch.setattr(
        EngineArgs, "_set_default_max_num_seqs_and_batched_tokens_args", _vllm_default
    )
    monkeypatch.setattr(EngineArgs, "create_model_config", EngineArgs.create_model_config)
    TorchSpyrePlatform.pre_register_and_update()

    model_config = SimpleNamespace(runner_type="pooling", max_model_len=max_model_len)
    args = SimpleNamespace(max_num_seqs=None, max_num_batched_tokens=None)
    EngineArgs._set_default_max_num_seqs_and_batched_tokens_args(args, None, model_config, None)
    assert args.max_num_seqs == want


# Only a process's first multi-threaded MKL call is affected, so each check needs a fresh
# interpreter. One process misses a missing warm-up now and then; two in parallel rarely do.
# The fp16 and meta defaults make a warm-up that relies on the defaults fail too.
_HOST_COS_SCRIPT = """
import numpy as np
import torch
from spyre_inference import register

torch.set_default_dtype(torch.float16)
torch.set_default_device("meta")
register()
x = torch.linspace(0, 4096, 1 << 22, dtype=torch.float32, device="cpu")
ref = np.cos(x.numpy().astype(np.float64))
print(np.abs(x.cos().numpy() - ref).max())
"""


def test_register_initializes_host_vector_math():
    env = {**os.environ, "OMP_NUM_THREADS": "32"}
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _HOST_COS_SCRIPT], env=env, stdout=subprocess.PIPE, text=True
        )
        for _ in range(2)
    ]
    errors = [float(p.communicate(timeout=300)[0].split()[-1]) for p in procs]
    assert max(errors) < 1e-6, f"first host cos max error {errors}, expected ~4e-8"

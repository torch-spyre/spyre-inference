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

"""SpyreWorkerV2's host-side helpers: the KV-layout edges the sizing tests do not reach,
and the worker glue around the card: profiler activities, the null memory pool context,
the PCIe address log line, and the sleep/wake_up no-ops."""

import logging
from contextlib import nullcontext

import pytest
import torch
from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups_from_builder
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    UniformTypeKVCacheSpecs,
)

from spyre_inference.v1.worker.spyre import worker as worker_module
from spyre_inference.v1.worker.spyre.worker import SpyreWorkerV2


def _full() -> FullAttentionSpec:
    return FullAttentionSpec(block_size=128, num_kv_heads=4, head_size=128, dtype=torch.float16)


def _vllm_config() -> VllmConfig:
    config = VllmConfig()
    config.cache_config.block_size = 128
    return config


def test_kv_block_layout_returns_none_without_a_spec() -> None:
    assert worker_module._kv_block_layout(_vllm_config(), {}) is None


def test_kv_block_layout_returns_none_when_grouping_yields_no_groups(monkeypatch) -> None:
    """The grouping logger stays disabled for the whole of the replay and is restored
    after it, whatever the grouping returns."""
    grouping_logger = logging.getLogger(get_kv_cache_groups_from_builder.__module__)
    was_disabled = grouping_logger.disabled
    monkeypatch.setattr(
        worker_module, "get_kv_cache_groups_from_builder", lambda *a, **k: []
    )

    assert worker_module._kv_block_layout(_vllm_config(), {"layers.0.attn": _full()}) is None
    assert grouping_logger.disabled == was_disabled


def test_layer_spec_reads_the_per_layer_spec_out_of_uniform_type_specs() -> None:
    spec = _full()
    uniform = UniformTypeKVCacheSpecs(
        block_size=spec.block_size, kv_cache_specs={"layers.0.attn": spec}
    )
    group = KVCacheGroupSpec(layer_names=["layers.0.attn"], kv_cache_spec=uniform)

    assert worker_module._layer_spec(group, "layers.0.attn") is spec


def test_layer_spec_passes_a_plain_spec_through() -> None:
    spec = _full()
    group = KVCacheGroupSpec(layer_names=["layers.0.attn"], kv_cache_spec=spec)

    assert worker_module._layer_spec(group, "layers.0.attn") is spec


def test_allow_private_use1_profiler_activity_adds_the_activity_once(monkeypatch) -> None:
    from vllm.profiler import wrapper

    supported = {"cpu": set()}
    monkeypatch.setattr(wrapper, "_SUPPORTED_TORCH_PROFILER_ACTIVITIES", supported)

    worker_module.allow_private_use1_profiler_activity()
    assert supported["cpu"] == {"PrivateUse1"}

    worker_module.allow_private_use1_profiler_activity()
    assert supported["cpu"] == {"PrivateUse1"}


@pytest.mark.parametrize(
    ("devices", "local_rank", "env", "want"),
    [
        (None, 0, {}, "unknown"),
        ("", 0, {}, "unknown"),
        ("0,1", 2, {}, "unknown"),
        ("0,1", 0, {"AIU_WORLD_RANK_0": "0000:af:00.0"}, "0000:af:00.0"),
        ("0, 1,2", 1, {"AIU_WORLD_RANK_1": "0000:b0:00.0"}, "0000:b0:00.0"),
        ("0,1", 1, {}, "unknown"),
        ("2,", 0, {"AIU_WORLD_RANK_2": "0000:b1:00.0"}, "0000:b1:00.0"),
    ],
)
def test_get_spyre_pcie_address(monkeypatch, devices, local_rank, env, want) -> None:
    monkeypatch.setattr(worker_module.envs, "SPYRE_DEVICES", devices)
    for name in (f"AIU_WORLD_RANK_{i}" for i in range(8)):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert worker_module._get_spyre_pcie_address(local_rank) == want


def test_memory_pool_context_is_a_nullcontext() -> None:
    """Spyre weights live on-device; there is no host-side cumem allocator to pool."""
    worker = object.__new__(SpyreWorkerV2)

    context = worker._maybe_get_memory_pool_context("weights")

    assert isinstance(context, nullcontext)
    with context:
        pass


def test_spyre_memory_device_uses_the_accelerator_index(monkeypatch) -> None:
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 3)
    worker = object.__new__(SpyreWorkerV2)

    assert worker._spyre_memory_device() == torch.device("spyre", 3)


def test_sleep_and_wake_up_are_no_ops() -> None:
    worker = object.__new__(SpyreWorkerV2)

    assert worker.sleep() is None
    assert worker.sleep(2) is None
    assert worker.wake_up() is None
    assert worker.wake_up(["weights"]) is None

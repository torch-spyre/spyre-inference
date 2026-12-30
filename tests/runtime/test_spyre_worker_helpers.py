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

"""Device-free tests for the spyre worker's reporting helpers.

The ``Compile cache: ...`` line SpyreWorkerV2 logs after warmup is parsed by
``.github/scripts/run_vllm_benchmarks.py`` with a fixed regex to record the
compile caches' state in benchmark results. A drift in the producer (renamed
layer, reordered fields, changed spacing) makes every benchmark report the
cache state as "unknown", silently.
"""

from __future__ import annotations

import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from spyre_inference import envs
from spyre_inference.v1.worker.spyre import worker

_REPO = Path(__file__).resolve().parents[2]
_BENCH_SCRIPT = _REPO / ".github" / "scripts" / "run_vllm_benchmarks.py"
sys.path.insert(0, str(_BENCH_SCRIPT.parent))
_spec = importlib.util.spec_from_file_location("run_vllm_benchmarks", _BENCH_SCRIPT)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def _counts(fxgraph=(0, 0), aotautograd=(0, 0), spyre=(0, 0)):
    return {"fxgraph": fxgraph, "aotautograd": aotautograd, "spyre kernel": spyre}


def test_format_compile_cache_line_reports_the_difference_between_snapshots():
    line = worker.format_compile_cache_line(
        _counts(fxgraph=(10, 1), aotautograd=(4, 0), spyre=(20, 5)),
        _counts(fxgraph=(13, 3), aotautograd=(9, 1), spyre=(21, 6)),
    )

    assert line == (
        "Compile cache: fxgraph 3 hit 2 miss, aotautograd 5 hit 1 miss,"
        " spyre kernel 1 hit 1 miss"
    )


def test_format_compile_cache_line_of_identical_snapshots_is_all_zeroes():
    counts = _counts(fxgraph=(5, 1), aotautograd=(4, 1), spyre=(3, 1))

    assert worker.format_compile_cache_line(counts, counts) == (
        "Compile cache: fxgraph 0 hit 0 miss, aotautograd 0 hit 0 miss,"
        " spyre kernel 0 hit 0 miss"
    )


def test_format_compile_cache_line_feeds_the_benchmark_parser():
    """The benchmarks read the cache state out of this line; the worker's key
    order, layer names and separators are the contract between the two."""
    line = worker.format_compile_cache_line(
        _counts(),
        _counts(fxgraph=(5, 2), aotautograd=(4, 0), spyre=(3, 1)),
    )

    counts = runner.parse_cache_counts(line)

    assert counts == {
        "fxgraph_hits": 5,
        "fxgraph_misses": 2,
        "aotautograd_hits": 4,
        "aotautograd_misses": 0,
        "spyre_kernel_hits": 3,
        "spyre_kernel_misses": 1,
    }
    assert runner.cache_state(counts) == "partial"


def test_compile_cache_counts_reads_the_dynamo_counters_and_kernel_registry(monkeypatch):
    counters = defaultdict(lambda: defaultdict(int))
    counters["inductor"]["fxgraph_cache_hit"] = 11
    counters["inductor"]["fxgraph_cache_miss"] = 3
    counters["aot_autograd"]["autograd_cache_hit"] = 7
    counters["aot_autograd"]["autograd_cache_miss"] = 2
    monkeypatch.setattr("torch._dynamo.utils.counters", counters)

    class _Registry:
        def all_entries(self):
            return {
                "kernel_a": {"hit_count": 4, "miss_count": 1},
                "kernel_b": {"hit_count": 6, "miss_count": 5},
            }

    monkeypatch.setattr(
        "torch_spyre.execution.kernel_cache.get_kernel_registry", lambda: _Registry()
    )

    counts = worker.compile_cache_counts()

    assert counts == _counts(fxgraph=(11, 3), aotautograd=(7, 2), spyre=(10, 6))


@pytest.fixture
def spyre_devices(monkeypatch):
    """Set SPYRE_DEVICES (and clear the envs cache around the read)."""

    def _set(value):
        if value is None:
            monkeypatch.delenv("SPYRE_DEVICES", raising=False)
        else:
            monkeypatch.setenv("SPYRE_DEVICES", value)
        envs.clear_env_cache()

    yield _set
    envs.clear_env_cache()


def test_pcie_address_is_unknown_without_spyre_devices(spyre_devices, monkeypatch):
    spyre_devices(None)
    monkeypatch.setenv("AIU_WORLD_RANK_0", "0000:3b:00.0")

    assert worker._get_spyre_pcie_address(0) == "unknown"


def test_pcie_address_is_unknown_for_an_empty_spyre_devices(spyre_devices):
    spyre_devices("")

    assert worker._get_spyre_pcie_address(0) == "unknown"


def test_pcie_address_maps_each_local_rank_to_its_requested_device(spyre_devices, monkeypatch):
    spyre_devices("2,0")
    monkeypatch.setenv("AIU_WORLD_RANK_2", "0000:01:00.0")
    monkeypatch.setenv("AIU_WORLD_RANK_0", "0000:3b:00.0")

    assert worker._get_spyre_pcie_address(0) == "0000:01:00.0"
    assert worker._get_spyre_pcie_address(1) == "0000:3b:00.0"


def test_pcie_address_is_unknown_past_the_requested_devices(spyre_devices, monkeypatch):
    spyre_devices("0,1")
    monkeypatch.setenv("AIU_WORLD_RANK_2", "0000:01:00.0")

    assert worker._get_spyre_pcie_address(2) == "unknown"


def test_pcie_address_is_unknown_when_the_world_rank_is_unset(spyre_devices, monkeypatch):
    spyre_devices("1")
    monkeypatch.delenv("AIU_WORLD_RANK_1", raising=False)

    assert worker._get_spyre_pcie_address(0) == "unknown"


def test_pcie_address_tolerates_whitespace_and_empty_entries(spyre_devices, monkeypatch):
    spyre_devices("0, , 1")
    monkeypatch.setenv("AIU_WORLD_RANK_1", "0000:3b:00.0")

    assert worker._get_spyre_pcie_address(1) == "0000:3b:00.0"
    assert worker._get_spyre_pcie_address(2) == "unknown"

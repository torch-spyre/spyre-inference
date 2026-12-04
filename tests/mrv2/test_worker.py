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

"""init_device installs the device shims and binds the kernels before building the runner.

Checked on source rather than by running init_device: the real thing needs a card,
and init_device is straight-line code with no branching around any of this, so
source order is runtime order.

The compile-cache helpers are host-side: ``compile_or_warm_up_model`` logs the line
they format after warmup, and the benchmark runner
(``.github/scripts/run_vllm_benchmarks.py``) parses it out of the server log to tell
cold, warm and partly warm starts apart, so the line's shape is a contract with that
tooling, not just a log message.
"""

import importlib
import importlib.util
import inspect
from pathlib import Path

import pytest

from spyre_inference.v1.worker.spyre.worker import (
    SpyreWorkerV2,
    compile_cache_counts,
    format_compile_cache_line,
)

_REPO = Path(__file__).resolve().parents[2]
_BENCH_SCRIPT = _REPO / ".github" / "scripts" / "run_vllm_benchmarks.py"


def test_init_device_installs_shims_and_binds_kernels_before_building_the_runner() -> None:
    """GPUModelRunner.__init__ constructs a real torch.cuda.Stream, so
    device_shims.install() has to run before the runner is built, and
    kernels.bind_or_raise() before anything the runner constructs needs a
    bound kernel."""
    source = inspect.getsource(SpyreWorkerV2.init_device)
    markers = ["device_shims.install()", "kernels.bind_or_raise()", "SpyreModelRunnerV2("]
    positions = [source.index(marker) for marker in markers]
    assert positions == sorted(positions), (
        f"expected {markers} in that order in SpyreWorkerV2.init_device"
    )


def _seed_compile_cache(
    monkeypatch: pytest.MonkeyPatch,
    fxgraph: tuple[int, int],
    aotautograd: tuple[int, int],
    kernels: dict[str, tuple[int, int]],
) -> None:
    """Point the counters and the kernel registry compile_cache_counts reads at fixed
    values, restored on teardown."""
    from torch._dynamo.utils import counters

    monkeypatch.setitem(counters["inductor"], "fxgraph_cache_hit", fxgraph[0])
    monkeypatch.setitem(counters["inductor"], "fxgraph_cache_miss", fxgraph[1])
    monkeypatch.setitem(counters["aot_autograd"], "autograd_cache_hit", aotautograd[0])
    monkeypatch.setitem(counters["aot_autograd"], "autograd_cache_miss", aotautograd[1])

    from torch_spyre.execution import kernel_cache

    registry = kernel_cache._KernelHashRegistry()
    for key, (hits, misses) in kernels.items():
        registry.register(key, "kernel", [], [], [])
        for _ in range(hits):
            registry.record_hit(key)
        for _ in range(misses):
            registry.record_miss(key)
    monkeypatch.setattr(kernel_cache, "get_kernel_registry", lambda: registry)


def test_compile_cache_counts_snapshots_every_cache_layer(monkeypatch) -> None:
    """One snapshot holds the in-process hit/miss counts of fxgraph, aot_autograd and
    the Spyre kernel cache, the last summed over its registered kernels."""
    _seed_compile_cache(
        monkeypatch, fxgraph=(5, 2), aotautograd=(1, 0), kernels={"a": (3, 1), "b": (0, 4)}
    )

    assert compile_cache_counts() == {
        "fxgraph": (5, 2),
        "aotautograd": (1, 0),
        "spyre kernel": (3, 5),
    }


def test_format_compile_cache_line_reports_the_deltas_between_snapshots() -> None:
    before = {"fxgraph": (5, 2), "aotautograd": (1, 0), "spyre kernel": (3, 5)}
    after = {"fxgraph": (7, 3), "aotautograd": (1, 0), "spyre kernel": (6, 5)}

    assert (
        format_compile_cache_line(before, after)
        == "Compile cache: fxgraph 2 hit 1 miss, aotautograd 0 hit 0 miss,"
        " spyre kernel 3 hit 0 miss"
    )


def test_the_compile_cache_line_parses_with_the_benchmark_runner(monkeypatch) -> None:
    """The benchmark runner reads this line out of the server log to classify each
    start; a layer rename or reorder on either side degrades silently to "unknown",
    so pin the worker's own output to the real parser."""
    monkeypatch.syspath_prepend(str(_BENCH_SCRIPT.parent))
    importlib.import_module("resource_sampler")
    spec = importlib.util.spec_from_file_location("run_vllm_benchmarks", _BENCH_SCRIPT)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    _seed_compile_cache(monkeypatch, fxgraph=(0, 0), aotautograd=(0, 0), kernels={})
    before = compile_cache_counts()
    _seed_compile_cache(
        monkeypatch, fxgraph=(600, 1), aotautograd=(120, 0), kernels={"k": (299, 1)}
    )
    line = format_compile_cache_line(before, compile_cache_counts())

    counts = runner.parse_cache_counts(line)
    assert counts == {
        "fxgraph_hits": 600,
        "fxgraph_misses": 1,
        "aotautograd_hits": 120,
        "aotautograd_misses": 0,
        "spyre_kernel_hits": 299,
        "spyre_kernel_misses": 1,
    }
    assert runner.cache_state(counts) == "partial"

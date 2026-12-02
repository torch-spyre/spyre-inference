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

"""The ``Compile cache: ...`` line the worker logs after warmup is the benchmark
harness's only warm/cold signal: .github/scripts/run_vllm_benchmarks.py parses it
with a strict regex and reports ``unknown`` when it does not match, silently
degrading every startup comparison. These tests pin the producer,
``compile_cache_counts`` / ``format_compile_cache_line``, to that parser."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.v1.worker.spyre.worker import (
    compile_cache_counts,
    format_compile_cache_line,
)

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / ".github" / "scripts" / "run_vllm_benchmarks.py"
# The runner imports its sibling resource_sampler, which loading by path does not resolve.
sys.path.insert(0, str(_SCRIPT.parent))
importlib.import_module("resource_sampler")
_spec = importlib.util.spec_from_file_location("run_vllm_benchmarks", _SCRIPT)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


@pytest.mark.parametrize(
    ("deltas", "state"),
    [
        ({"fxgraph": (5, 0), "aotautograd": (0, 0), "spyre kernel": (0, 0)}, "warm"),
        ({"fxgraph": (0, 2), "aotautograd": (0, 1), "spyre kernel": (0, 3)}, "cold"),
        ({"fxgraph": (5, 2), "aotautograd": (0, 0), "spyre kernel": (3, 0)}, "partial"),
    ],
)
def test_the_line_round_trips_through_the_benchmark_parser(deltas, state):
    """The deltas the worker reports are the hits and misses the harness reads back,
    and the state it derives from them is the intended one."""
    before = {"fxgraph": (10, 0), "aotautograd": (4, 1), "spyre kernel": (0, 6)}
    after = {
        layer: (hits + dh, misses + dm)
        for layer, (hits, misses) in before.items()
        for dh, dm in [deltas[layer]]
    }

    line = format_compile_cache_line(before, after)

    assert runner.CACHE_LINE.fullmatch(line), line
    counts = runner.parse_cache_counts(line)
    expected = {
        f"{layer.replace(' ', '_')}_{kind}": delta
        for layer, pair in deltas.items()
        for kind, delta in zip(("hits", "misses"), pair)
    }
    assert counts == expected
    assert runner.cache_state(counts) == state


def test_a_snapshot_names_exactly_the_layers_the_parser_reads():
    """The parser's regex is unanchored, so a layer renamed, added or dropped in
    compile_cache_counts would leave it matching a stale prefix of the line and every
    startup would silently report ``unknown``; fullmatch pins the exact grammar."""
    snapshot = compile_cache_counts()
    assert set(snapshot) == {"fxgraph", "aotautograd", "spyre kernel"}

    grown = {layer: (hits, misses + 1) for layer, (hits, misses) in snapshot.items()}
    line = format_compile_cache_line(snapshot, grown)

    assert runner.CACHE_LINE.fullmatch(line), line


def test_the_spyre_kernel_layer_sums_the_registry():
    """torch-spyre counts kernel-cache hits and misses per cache key in-process; the
    layer the line reports is their sum over the registry's entries."""
    from torch_spyre.execution.kernel_cache import get_kernel_registry

    key = "spyre-inference-test-key"
    registry = get_kernel_registry()
    assert key not in registry.all_entries()
    before = compile_cache_counts()["spyre kernel"]
    try:
        registry.register(key, "test_kernel", [], [], [])
        registry.record_hit(key)
        registry.record_hit(key)
        registry.record_miss(key)
        assert compile_cache_counts()["spyre kernel"] == (before[0] + 2, before[1] + 1)
    finally:
        # The registry has no public removal; keep the fake entry out of later reads.
        del registry._registry[key]


@pytest.mark.timeout(600)
def test_a_compile_on_the_card_reaches_the_line_the_harness_parses():
    """End to end on the device: a real compiled op moves the counts the line reports,
    and the line formatted from the two snapshots is one the benchmark harness parses
    into a known state. The kernel cache is patched on because its hit/miss counting
    only runs when SPYRE_KERNEL_CACHE is, and the env default is off."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from torch_spyre._inductor import config as spyre_config

    torch.manual_seed(0)
    torch._dynamo.reset()
    before = compile_cache_counts()

    def fn(x, w):
        return torch.nn.functional.gelu(x @ w)

    compiled = torch.compile(fn, dynamic=False, backend="inductor")
    with spyre_config.patch(spyre_kernel_cache=True):
        x = torch.randn(64, 512, dtype=torch.float16).to("spyre")
        w = torch.randn(512, 512, dtype=torch.float16).to("spyre")
        out = compiled(x, w)
        out.cpu()
        after = compile_cache_counts()

    line = format_compile_cache_line(before, after)
    counts = runner.parse_cache_counts(line)
    assert counts is not None, f"the benchmark parser rejected the worker's line: {line!r}"
    assert (
        counts["spyre_kernel_hits"] + counts["spyre_kernel_misses"] > 0
    ), f"the spyre kernel layer recorded no lookup: {line!r}"
    assert runner.cache_state(counts) != "unknown"

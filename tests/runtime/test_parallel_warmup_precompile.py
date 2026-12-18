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

"""The pool around the warm-up's first pass: its guards and its reporting (no device).

The V2 runner's pool pass itself is tested in tests/mrv2/test_warmup.py."""

from __future__ import annotations

import contextlib
import sys
import types

import pytest
import torch

from spyre_inference import envs
from spyre_inference.v1.worker import parallel_precompile

BUCKETS = [1, 4, 16, 512]


class _Pool:
    """What fork_inner_compiles yields: counts one submitted compile per cold dummy run."""

    def __init__(self):
        self.submitted = self.ok = self.failed = self.time_limited = self.left = 0
        self.deferred = 0


def _runner(monkeypatch, *, cold, workers="3", time_limited=0, failed=0, deferred=0):
    monkeypatch.setenv("SPYRE_PARALLEL_WARMUP_PRECOMPILE", workers)
    envs.clear_env_cache()
    pools, checks, resets, in_pool = [], [], [], []

    @contextlib.contextmanager
    def fork_inner_compiles(n, timeout_s, placeholders, ranks=None):
        assert placeholders is True
        pool = _Pool()
        pool.workers = n
        pool.ranks = ranks
        pool.deferred = deferred
        pools.append(pool)
        in_pool.append(True)
        try:
            yield pool
        finally:
            in_pool.pop()
        pool.ok = pool.submitted - failed
        pool.failed = failed
        pool.time_limited = time_limited

    def second_pass_check(expected=None):
        check = types.SimpleNamespace(expected=expected, finished=False)
        check.finish = lambda: setattr(check, "finished", True)
        checks.append(check)
        return check

    module = types.SimpleNamespace(
        fork_inner_compiles=fork_inner_compiles, SecondPassCheck=second_pass_check
    )
    monkeypatch.setitem(sys.modules, "torch_spyre._inductor.parallel_precompile", module)
    monkeypatch.setattr(torch._dynamo, "reset", lambda: resets.append(True))
    from spyre_inference import moe

    def warm_opaque_regions(model, sizes, device):
        runs.append(("pool" if in_pool else "loop", f"moe={sorted(sizes)}"))

    monkeypatch.setattr(moe, "warm_opaque_regions", warm_opaque_regions)

    runs: list[tuple[str, int | str]] = []

    def dummy_run(size):
        runs.append(("pool" if in_pool else "loop", size))
        if cold and in_pool:
            pools[-1].submitted += 1

    def trace(pool) -> bool:
        for size in sorted(BUCKETS, reverse=True):
            dummy_run(size)
            if pool.submitted == 0:
                return True
        return False

    def warm_regions() -> None:
        moe.warm_opaque_regions(None, BUCKETS, None)

    def warming_up_model():
        check = None
        if envs.SPYRE_PARALLEL_WARMUP_PRECOMPILE > 0:
            check = parallel_precompile.precompile_in_workers(trace, warm_regions)
        for size in sorted(BUCKETS, reverse=True):
            dummy_run(size)
        if check is not None:
            check.finish()

    runner = types.SimpleNamespace(warming_up_model=warming_up_model)
    return runner, runs, pools, checks, resets


def test_workers_stay_within_the_torch_thread_budget(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    runner, _, pools, _, _ = _runner(monkeypatch, cold=True, workers="64")
    runner.warming_up_model()

    assert pools[0].workers == 2


def test_off_by_default(monkeypatch):
    runner, runs, pools, _, resets = _runner(monkeypatch, cold=True, workers="0")
    runner.warming_up_model()

    assert pools == [] and resets == []
    assert [s for _, s in runs] == [512, 16, 4, 1]


@pytest.mark.parametrize(
    "patch", [{"force_disable_caches": True}, {"fx_graph_cache": False}], ids=["off", "no_fx"]
)
def test_a_disabled_fx_graph_cache_keeps_the_workers_off(monkeypatch, caplog, patch):
    runner, runs, pools, _, resets = _runner(monkeypatch, cold=True)
    with torch._inductor.config.patch(patch), caplog.at_level("INFO"):
        runner.warming_up_model()

    assert pools == [] and resets == []
    assert [s for _, s in runs] == [512, 16, 4, 1]
    assert any("FX graph cache disabled" in r.message for r in caplog.records)


def test_caching_precompile_keeps_the_workers_off(monkeypatch, caplog):
    runner, runs, pools, _, resets = _runner(monkeypatch, cold=True)
    with torch._dynamo.config.patch(caching_precompile=True), caplog.at_level("INFO"):
        runner.warming_up_model()

    assert pools == [] and resets == []
    assert [s for _, s in runs] == [512, 16, 4, 1]
    assert any("TORCH_CACHING_PRECOMPILE" in r.message for r in caplog.records)


def test_workers_that_fail_are_reported(monkeypatch, caplog):
    runner, _, _, checks, _ = _runner(monkeypatch, cold=True, failed=4)
    with caplog.at_level("WARNING"):
        runner.warming_up_model()

    assert any("4 of 4 graphs failed in the workers" in r.message for r in caplog.records)
    assert checks[0].expected is None


def test_solves_that_stop_at_the_time_limit_are_reported(monkeypatch, caplog):
    runner, _, _, _, _ = _runner(monkeypatch, cold=True, time_limited=2)
    with caplog.at_level("WARNING"):
        runner.warming_up_model()

    assert any("2 of 4 graphs stopped LX planning" in r.message for r in caplog.records)


def _tp(monkeypatch, *, rank, world):
    import vllm.distributed

    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: world)
    barriers = []
    group = types.SimpleNamespace(barrier=lambda: barriers.append(True))
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: group)
    return barriers


def test_tp_ranks_split_the_graphs_with_a_device_agnostic_cache(monkeypatch, caplog):
    from torch_spyre._inductor import config as spyre_config

    barriers = _tp(monkeypatch, rank=2, world=4)
    runner, _, pools, _, _ = _runner(monkeypatch, cold=True)
    with spyre_config.patch(device_agnostic_cache=True), caplog.at_level("INFO"):
        runner.warming_up_model()

    assert pools[0].ranks == (2, 4)
    assert len(barriers) == 2
    assert any("0 left to the other ranks" in r.message for r in caplog.records)


@pytest.mark.parametrize("deferred", [0, 3])
def test_a_warm_start_keeps_its_graphs_unless_the_pool_deferred_some(monkeypatch, caplog, deferred):
    """Under TP ranks a cached graph with a collective gets a stand-in without a worker:
    the start is still warm, but the normal pass has to retrace that stand-in away."""
    from torch_spyre._inductor import config as spyre_config

    _tp(monkeypatch, rank=1, world=4)
    runner, runs, _, checks, resets = _runner(monkeypatch, cold=False, deferred=deferred)
    with spyre_config.patch(device_agnostic_cache=True), caplog.at_level("INFO"):
        runner.warming_up_model()

    assert [s for where, s in runs if where == "pool"] == [512]
    assert resets == ([True] if deferred else [])
    assert checks == []
    assert any("skipped, the caches are warm" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    ("agnostic", "world"), [(False, 4), (True, 1)], ids=["option_off", "one_rank"]
)
def test_without_the_option_or_at_tp1_every_rank_compiles_every_graph(monkeypatch, agnostic, world):
    from torch_spyre._inductor import config as spyre_config

    barriers = _tp(monkeypatch, rank=0, world=world)
    runner, _, pools, _, _ = _runner(monkeypatch, cold=True)
    with spyre_config.patch(device_agnostic_cache=agnostic):
        runner.warming_up_model()

    assert pools[0].ranks is None
    assert barriers == []

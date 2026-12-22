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

"""Routed-expert layers prepared on threads during load (no device needed).

The pool is scoped to one load. ``_prepare_layer`` is mocked, so these cover who runs
which layer and what leaves the context; the device tests in ``test_gemma4_moe.py``
check that thread-prepared and chunk-streamed stacks equal the one-shot ones.
"""

import contextlib
import threading
from types import SimpleNamespace

import pytest
import torch

from spyre_inference import envs, moe
from spyre_inference.moe import prepare_moe_layers_on_threads


@pytest.fixture(autouse=True)
def fake_spyre(monkeypatch):
    """A started runtime with no device: the threads only need these calls."""
    monkeypatch.setattr(
        torch,
        "spyre",
        SimpleNamespace(
            current_device=lambda: 0,
            set_device=lambda idx: None,
            Stream=lambda: "stream",
            stream=lambda s: contextlib.nullcontext(),
        ),
        raising=False,
    )


def _prep_threads_alive() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("spyre-moe-prep")]


def _setenv(monkeypatch, name, value):
    """envs.py caches each value on first read; drop it so the new value is seen."""
    monkeypatch.setenv(name, value)
    envs.clear_env_cache()


def _prepare_all(monkeypatch, layers, *, threads=4, fail=None):
    """Prepare ``layers`` inside the context; returns {layer: thread name}."""
    _setenv(monkeypatch, "SPYRE_MOE_PREP_THREADS", str(threads))
    done = {}

    def prepare(layer):
        if layer == fail:
            raise ValueError(f"layer {layer} failed")
        done[layer] = threading.current_thread().name

    monkeypatch.setattr(moe, "_prepare_layer", prepare)
    with prepare_moe_layers_on_threads():
        for layer in layers:
            moe._prepare_layer_soon(layer)
    return done


def test_layers_after_the_first_run_on_threads(monkeypatch):
    done = _prepare_all(monkeypatch, range(6))
    assert sorted(done) == list(range(6))
    assert done[0] == threading.current_thread().name
    assert all(done[i].startswith("spyre-moe-prep") for i in range(1, 6))
    assert not _prep_threads_alive(), "the pool must not outlive the load"


def test_a_failed_layer_is_raised_when_the_load_ends(monkeypatch):
    with pytest.raises(ValueError, match="layer 3 failed"):
        _prepare_all(monkeypatch, range(6), fail=3)
    assert not _prep_threads_alive()


def test_one_thread_prepares_in_order_on_the_caller(monkeypatch):
    done = _prepare_all(monkeypatch, range(4), threads=1)
    assert list(done) == list(range(4))
    assert set(done.values()) == {threading.current_thread().name}
    assert not _prep_threads_alive()


def test_outside_a_load_every_layer_runs_on_the_caller(monkeypatch):
    """A direct call, as a unit test or a reload path, keeps the synchronous behaviour."""
    _setenv(monkeypatch, "SPYRE_MOE_PREP_THREADS", "4")
    done = {}
    monkeypatch.setattr(
        moe, "_prepare_layer", lambda layer: done.setdefault(layer, threading.current_thread().name)
    )
    for layer in range(3):
        moe._prepare_layer_soon(layer)
    assert list(done) == [0, 1, 2]
    assert set(done.values()) == {threading.current_thread().name}
    assert not _prep_threads_alive()


def test_a_load_that_raises_leaves_no_threads_and_no_state_behind(monkeypatch):
    _setenv(monkeypatch, "SPYRE_MOE_PREP_THREADS", "4")
    started = threading.Event()
    release = threading.Event()

    def prepare(layer):
        if layer:
            started.set()
            release.wait(5)

    monkeypatch.setattr(moe, "_prepare_layer", prepare)
    with pytest.raises(RuntimeError, match="load failed"), prepare_moe_layers_on_threads():
        for layer in range(3):
            moe._prepare_layer_soon(layer)
        assert started.wait(5)
        release.set()
        raise RuntimeError("load failed")
    assert not _prep_threads_alive()
    assert moe._active_prep.get() is None
    # The next load starts afresh: its first layer runs on the caller again.
    done = _prepare_all(monkeypatch, range(2))
    assert done[0] == threading.current_thread().name


def test_two_loads_in_one_process_each_get_their_own_pool(monkeypatch):
    """A script that builds several ``vllm.LLM`` objects loads several models in turn."""
    for _ in range(2):
        done = _prepare_all(monkeypatch, range(3))
        assert done[0] == threading.current_thread().name
        assert all(done[i].startswith("spyre-moe-prep") for i in (1, 2))
        assert not _prep_threads_alive()


def test_the_thread_count_is_clamped_and_a_negative_one_rejected(monkeypatch):
    _setenv(monkeypatch, "SPYRE_MOE_PREP_THREADS", "64")
    assert moe._prep_thread_count() == 16
    _setenv(monkeypatch, "SPYRE_MOE_PREP_THREADS", "0")
    assert moe._prep_thread_count() == max(1, min(8, torch.get_num_threads()))
    _setenv(monkeypatch, "SPYRE_MOE_PREP_THREADS", "-1")
    with pytest.raises(ValueError, match="SPYRE_MOE_PREP_THREADS"):
        moe._prep_thread_count()


# SPYRE_MOE_UPLOAD_OVERLAP: the expert copies go on in the background after the load.


@pytest.fixture
def fake_copies(monkeypatch):
    """``_to_spyre_expert_weight`` on host tensors: the pool is a CPU tensor and the device
    copy is ``dst.copy_(src)``, which waits for ``gate`` and raises for a ``fail`` source."""
    import sys
    import types

    state = SimpleNamespace(gate=threading.Event(), fail=None, allocated_on=[], copied_on=[])
    state.gate.set()

    def empty_with_layout(size, stride, dtype, layout, device=None):
        state.allocated_on.append(threading.current_thread().name)
        return torch.zeros(size, dtype=dtype)

    def copy_tensor(src, dst, non_blocking=False):
        assert state.gate.wait(5), "the test never released the copies"
        if state.fail is not None and torch.equal(src, state.fail):
            raise RuntimeError("copy failed")
        state.copied_on.append(threading.current_thread().name)
        dst.copy_(src)

    package = types.ModuleType("torch_spyre")
    package._C = types.SimpleNamespace(copy_tensor=copy_tensor)
    package.model_utils = types.SimpleNamespace(spyre_empty_with_layout=empty_with_layout)
    monkeypatch.setitem(sys.modules, "torch_spyre", package)
    monkeypatch.setitem(sys.modules, "torch_spyre._C", package._C)
    monkeypatch.setitem(sys.modules, "torch_spyre.model_utils", package.model_utils)
    monkeypatch.setattr(torch.spyre, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(moe, "_gather_layout", lambda weight: "layout")
    yield state
    state.gate.set()
    moe.finish_moe_upload()


def _load_stacks(monkeypatch, stacks, *, overlap, threads=4):
    """Load one layer per stack, each moving its stack with ``_to_spyre_expert_weight``;
    returns the device pools by layer."""
    _setenv(monkeypatch, "SPYRE_MOE_PREP_THREADS", str(threads))
    pools = {}

    def prepare(layer):
        pools[layer] = moe._to_spyre_expert_weight(stacks[layer], ())

    monkeypatch.setattr(moe, "_prepare_layer", prepare)
    with prepare_moe_layers_on_threads(overlap=overlap):
        for layer in range(len(stacks)):
            moe._prepare_layer_soon(_Layer(layer))
    return pools


class _Layer(int):
    """A layer id with the recipe attribute that ``_MoePrep`` reads."""

    spyre_moe_recipe = SimpleNamespace(prepare_down_weight=None)


def _stacks(n=3):
    return {i: torch.randn(8, 2, 4) for i in range(n)}


def test_overlap_allocates_during_the_load_and_copies_after_it(monkeypatch, fake_copies):
    """The pools exist when the load returns, so KV cache sizing sees them; the copies
    run on the threads and are all done once ``finish_moe_upload`` returns."""
    stacks = _stacks()
    fake_copies.gate.clear()
    pools = _load_stacks(monkeypatch, stacks, overlap=True)

    me = threading.current_thread().name
    assert fake_copies.allocated_on == [me] * len(stacks)
    assert moe.moe_upload_pending()
    assert all(not pool.any() for pool in pools.values()), "copies ran before the release"

    fake_copies.gate.set()
    moe.finish_moe_upload()

    assert not moe.moe_upload_pending()
    for layer, pool in pools.items():
        assert torch.equal(pool, stacks[layer])
    assert fake_copies.copied_on and all(
        name.startswith("spyre-moe-prep") for name in fake_copies.copied_on
    )
    assert not _prep_threads_alive()


def test_overlap_off_copies_everything_before_the_load_returns(monkeypatch, fake_copies):
    stacks = _stacks()
    pools = _load_stacks(monkeypatch, stacks, overlap=False)

    assert not moe.moe_upload_pending()
    for layer, pool in pools.items():
        assert torch.equal(pool, stacks[layer])
    assert not _prep_threads_alive()


def test_a_failed_background_copy_is_raised_by_finish(monkeypatch, fake_copies):
    stacks = _stacks()
    fake_copies.fail = stacks[2]
    fake_copies.gate.clear()
    _load_stacks(monkeypatch, stacks, overlap=True)
    fake_copies.gate.set()

    with pytest.raises(RuntimeError, match="copy failed"):
        moe.finish_moe_upload()
    assert not moe.moe_upload_pending()
    assert not _prep_threads_alive()
    moe.finish_moe_upload()  # nothing left: a second call is a no-op


def test_a_model_without_moe_layers_leaves_nothing_pending(monkeypatch, fake_copies):
    _load_stacks(monkeypatch, {}, overlap=True)
    assert not moe.moe_upload_pending()
    assert not _prep_threads_alive()


def test_one_prep_thread_ignores_overlap(monkeypatch, fake_copies):
    stacks = _stacks()
    pools = _load_stacks(monkeypatch, stacks, overlap=True, threads=1)

    assert not moe.moe_upload_pending()
    assert set(fake_copies.copied_on) == {threading.current_thread().name}
    for layer, pool in pools.items():
        assert torch.equal(pool, stacks[layer])


def test_the_next_load_and_a_fork_wait_for_the_upload(monkeypatch, fake_copies):
    """A second model load, or a forked child, must not start in the middle of a copy."""
    stacks = _stacks()
    fake_copies.gate.clear()
    pools = _load_stacks(monkeypatch, stacks, overlap=True)

    forked = threading.Thread(target=moe._wait_before_fork)
    forked.start()
    forked.join(0.2)
    assert forked.is_alive(), "the fork hook returned while copies were still blocked"
    fake_copies.gate.set()
    forked.join(5)
    assert not forked.is_alive()
    assert all(torch.equal(pool, stacks[layer]) for layer, pool in pools.items())

    _load_stacks(monkeypatch, _stacks(1), overlap=False)
    assert not moe.moe_upload_pending()
    assert not _prep_threads_alive()


def test_a_down_transform_reads_host_copies_taken_at_load(monkeypatch):
    """The background copies run after ``model.to`` moved the transform's tensors."""
    from functools import partial

    scale = torch.nn.Parameter(torch.ones(4), requires_grad=False)
    transform = moe._with_host_copies(partial(lambda w, experts, scale: w * scale, scale=scale))
    scale.data = torch.full((4,), 9.0)  # what Module.to does to a parameter

    assert torch.equal(transform(torch.ones(4), slice(0, 4)), torch.ones(4))


def test_a_down_transform_that_is_not_a_partial_keeps_the_synchronous_path(
    monkeypatch, fake_copies
):
    """Its bound tensors cannot be copied before ``model.to``, so its layer copies now."""
    _setenv(monkeypatch, "SPYRE_MOE_PREP_THREADS", "4")
    stack = torch.randn(8, 2, 4)
    pools = {}
    monkeypatch.setattr(
        moe,
        "_prepare_layer",
        lambda layer: pools.setdefault(0, moe._to_spyre_expert_weight(stack, ())),
    )
    layer = SimpleNamespace(spyre_moe_recipe=SimpleNamespace(prepare_down_weight=lambda w, e: w))
    with prepare_moe_layers_on_threads(overlap=True):
        moe._prepare_layer_soon(layer)

    assert not moe.moe_upload_pending()
    assert torch.equal(pools[0], stack)
    assert fake_copies.copied_on == [threading.current_thread().name]

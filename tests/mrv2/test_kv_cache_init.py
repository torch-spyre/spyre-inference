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

"""kv_cache.init: the swapped upstream names, the KV pages on the runner, and the
refusal to proceed when upstream stops calling them."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.worker.gpu import model_runner as upstream_model_runner

from spyre_inference.v1.worker.spyre import kv_cache


def _runner(**attrs) -> SimpleNamespace:
    return SimpleNamespace(spyre_device=torch.device("cpu"), spyre_kv_caches=None, **attrs)


def _config(tensors=("page.0",)) -> SimpleNamespace:
    return SimpleNamespace(kv_cache_tensors=list(tensors))


@pytest.fixture
def swapped(monkeypatch: pytest.MonkeyPatch):
    """Replace the allocation and binding, and capture what upstream's module globals
    point at while its (faked) body runs."""
    allocated = {
        "layer.0": SimpleNamespace(page="a"),
        "layer.1": SimpleNamespace(page="b"),
    }
    seen: dict = {}
    bound: list = []

    def fake_allocate(config, fctx, shared, device, block_sizes=None):
        seen["allocate"] = (config, fctx, shared, device, block_sizes)
        return dict(allocated)

    monkeypatch.setattr(kv_cache, "allocate_spyre_kv_caches", fake_allocate)
    monkeypatch.setattr(
        kv_cache, "get_shared_kv_cache_layers", lambda vllm_config: {"shared-layer"}
    )
    monkeypatch.setattr(
        kv_cache,
        "bind_kv_cache_to_layers",
        lambda caches, fctx: bound.append((dict(caches), fctx)),
    )
    monkeypatch.setattr(kv_cache, "has_kv_transfer_group", lambda: False)

    def install(fake_upstream):
        monkeypatch.setattr(
            upstream_model_runner.GPUModelRunner, "initialize_kv_cache", fake_upstream
        )

    return SimpleNamespace(allocated=allocated, seen=seen, bound=bound, install=install)


def test_init_allocates_binds_the_forward_context_and_returns_empty(
    swapped, monkeypatch: pytest.MonkeyPatch
) -> None:
    forward_context = {"layer.0": object()}

    def fake_upstream(runner, kv_cache_config, **kwargs):
        swapped.seen["init_kv_cache"] = upstream_model_runner.init_kv_cache
        swapped.seen["init_attn_backend"] = upstream_model_runner.init_attn_backend
        swapped.seen["returned"] = upstream_model_runner.init_kv_cache(
            forward_context, kv_cache_config, "device", [16], SimpleNamespace()
        )
        upstream_model_runner.init_attn_backend("backend-args")

    swapped.install(fake_upstream)
    backend_calls = []
    monkeypatch.setattr(
        kv_cache.attn_groups,
        "init",
        lambda orig, *a, **k: backend_calls.append((orig, a, k)) or "b",
    )
    original_kv = upstream_model_runner.init_kv_cache
    original_attn = upstream_model_runner.init_attn_backend
    runner = _runner()
    kv_cache.init(runner, _config())

    # The swapped names were in place while upstream ran, and differ from the originals.
    assert swapped.seen["init_kv_cache"] is not original_kv
    assert swapped.seen["init_attn_backend"] is not original_attn
    assert swapped.seen["returned"] == {}
    # Both caches stay on the runner; only the layer in the forward context is bound.
    assert list(runner.spyre_kv_caches) == ["layer.0", "layer.1"]
    ((bound_caches, bound_context),) = swapped.bound
    assert list(bound_caches) == ["layer.0"]
    assert bound_context is forward_context
    # Allocation saw the shared layers from vllm_config, not from the forward context.
    assert swapped.seen["allocate"][2] == {"shared-layer"}
    # The attention backend init is routed through attn_groups.init, keeping upstream's own.
    ((orig, args, _),) = backend_calls
    assert orig is original_attn and args == ("backend-args",)


def test_init_restores_the_module_globals(swapped) -> None:
    swapped.install(lambda runner, kv_cache_config, **kwargs: None)
    original_kv = upstream_model_runner.init_kv_cache
    original_attn = upstream_model_runner.init_attn_backend

    kv_cache.init(_runner(), _config(tensors=()))

    assert upstream_model_runner.init_kv_cache is original_kv
    assert upstream_model_runner.init_attn_backend is original_attn


def test_init_restores_the_module_globals_when_upstream_raises(swapped) -> None:
    def fake_upstream(runner, kv_cache_config, **kwargs):
        raise ValueError("boom")

    swapped.install(fake_upstream)
    original_kv = upstream_model_runner.init_kv_cache
    original_attn = upstream_model_runner.init_attn_backend

    with pytest.raises(ValueError, match="boom"):
        kv_cache.init(_runner(), _config(tensors=()))

    assert upstream_model_runner.init_kv_cache is original_kv
    assert upstream_model_runner.init_attn_backend is original_attn


def test_init_refuses_a_kv_transfer_group(swapped, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kv_cache, "has_kv_transfer_group", lambda: True)
    called = []
    swapped.install(lambda *a, **kwargs: called.append(1))

    with pytest.raises(NotImplementedError, match="KV connectors are not supported"):
        kv_cache.init(_runner(), _config())

    assert called == []


def test_init_allows_a_kv_transfer_group_when_profiling(
    swapped, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kv_cache, "has_kv_transfer_group", lambda: True)
    called = []
    swapped.install(lambda *a, **kwargs: called.append(1))

    kv_cache.init(_runner(), _config(tensors=()), is_profiling=True)

    assert called == [1]


def test_spyre_init_kv_cache_runs_inside_the_allocation_context(swapped) -> None:
    events = []

    class RecordingContext:
        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *exc):
            events.append("exit")
            return False

    context = RecordingContext()

    def fake_upstream(runner, kv_cache_config, **kwargs):
        upstream_model_runner.init_kv_cache(
            {},
            kv_cache_config,
            "device",
            [16],
            SimpleNamespace(),
            kv_cache_allocation_context=context,
        )

    swapped.install(fake_upstream)

    kv_cache.init(_runner(), _config())

    assert events == ["enter", "exit"]


def test_init_raises_when_upstream_no_longer_reaches_the_swap(swapped) -> None:
    """A vLLM bump that moves init_kv_cache's call site would otherwise bind plain CPU
    tensors without an error."""
    swapped.install(lambda runner, kv_cache_config, **kwargs: None)

    with pytest.raises(RuntimeError, match="no longer calls init_kv_cache"):
        kv_cache.init(_runner(), _config(tensors=("page.0",)))


def test_init_allows_an_empty_allocation_when_no_tensors_are_declared(swapped) -> None:
    swapped.install(lambda runner, kv_cache_config, **kwargs: None)

    kv_cache.init(_runner(), _config(tensors=()))


def test_init_raises_when_the_pages_vanish_after_binding(swapped) -> None:
    def fake_upstream(runner, kv_cache_config, **kwargs):
        assert (
            upstream_model_runner.init_kv_cache(
                {}, kv_cache_config, "device", [16], SimpleNamespace()
            )
            == {}
        )
        runner.spyre_kv_caches = {}

    swapped.install(fake_upstream)

    with pytest.raises(RuntimeError, match="no longer calls init_kv_cache"):
        kv_cache.init(_runner(), _config(tensors=("page.0",)))

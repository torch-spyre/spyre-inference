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

"""Direct dispatch: after warmup, a call signature already seen skips Dynamo's guards.

CPU with ``backend="eager"``, as the compile guard's tests: what is under test is which
Dynamo cache entry runs and whether Dynamo is consulted, both decided before any backend.
A Dynamo lookup is counted through its guard-complete hook, which fires on every lookup
of a frame that already has cache entries.
"""

import copy

import pytest
import torch
import torch.nn as nn
from torch._C._dynamo.eval_frame import set_guard_complete_hook
from torch._dynamo.utils import counters

from spyre_inference.v1.worker import compile_guard, direct_dispatch
from spyre_inference.v1.worker.compile_guard import CompileGuardLevel, UnexpectedCompileError


@pytest.fixture(autouse=True)
def isolated_state():
    saved = copy.deepcopy(counters)
    torch._dynamo.reset()
    compile_guard.reset()
    direct_dispatch.reset()
    with torch.no_grad():
        yield
    direct_dispatch.reset()
    compile_guard.reset()
    torch._dynamo.reset()
    counters.clear()
    counters.update(saved)


@pytest.fixture
def lookups():
    count = [0]

    def hook(cache_hit: bool) -> bool:
        count[0] += 1
        return cache_hit

    prior = set_guard_complete_hook(hook)
    yield lambda: count[0]
    set_guard_complete_hook(prior)


class Block(nn.Module):
    def __init__(self, width: int = 8, scale: float = 2.0) -> None:
        super().__init__()
        self.proj = nn.Linear(width, width)
        self.scale = scale

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states) * self.scale + positions.unsqueeze(-1)


def _block(width: int = 8, scale: float = 2.0) -> Block:
    block = Block(width, scale)
    block.compile(backend="eager", fullgraph=True, dynamic=False)
    direct_dispatch.install_module(block, "Block")
    return block


def _inputs(tokens: int, width: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.arange(tokens, dtype=torch.float32), torch.randn(tokens, width)


def _eager(block: Block, *args: torch.Tensor) -> torch.Tensor:
    return Block.forward(block, *args)


def _serve() -> None:
    """What the worker does once warmup returns."""
    compile_guard.arm(CompileGuardLevel.WARN)
    direct_dispatch.enable(True)


def test_a_seen_signature_runs_without_dynamo(lookups):
    block = _block()
    for tokens in (1, 4):
        block(*_inputs(tokens))
    _serve()

    args = _inputs(4)
    block(*args)  # first sight: Dynamo picks the entry, which is then remembered
    before = lookups()
    outs = [block(*args) for _ in range(3)]

    assert lookups() == before
    for out in outs:
        torch.testing.assert_close(out, _eager(block, *args))


def test_the_off_switch_checks_guards_on_every_call(lookups):
    block = _block()
    block(*_inputs(4))
    compile_guard.arm(CompileGuardLevel.WARN)
    direct_dispatch.enable(False)

    before = lookups()
    for _ in range(3):
        block(*_inputs(4))

    assert lookups() - before == 3


def test_each_bucket_keeps_its_own_graph(lookups):
    block = _block()
    for tokens in (1, 4):
        block(*_inputs(tokens))
    _serve()
    small, large = _inputs(1), _inputs(4)
    block(*small), block(*large)

    before = lookups()
    outs = [(block(*small), block(*large)) for _ in range(2)]

    assert lookups() == before
    for out_small, out_large in outs:
        torch.testing.assert_close(out_small, _eager(block, *small))
        torch.testing.assert_close(out_large, _eager(block, *large))


def test_blocks_sharing_a_forward_keep_the_graph_their_guards_chose():
    """Same shapes, a different guarded attribute: a shape-only key would run one block's
    graph for both, which is what a compile-time guard filter would get wrong."""
    doubled, tripled = _block(scale=2.0), _block(scale=3.0)
    tripled.proj.load_state_dict(doubled.proj.state_dict())
    args = _inputs(4)
    doubled(*args), tripled(*args)
    _serve()

    for _ in range(2):
        torch.testing.assert_close(doubled(*args), _eager(doubled, *args))
        torch.testing.assert_close(tripled(*args), _eager(tripled, *args))


@pytest.mark.parametrize("level", [CompileGuardLevel.WARN, CompileGuardLevel.ERROR])
def test_a_new_shape_after_warmup_is_still_reported(level, caplog):
    block = _block()
    block(*_inputs(4))
    compile_guard.watch(block, "Block")
    compile_guard.arm(level)
    direct_dispatch.enable(True)
    block(*_inputs(4))

    if level is CompileGuardLevel.ERROR:
        with pytest.raises(UnexpectedCompileError):
            block(*_inputs(8))
        return
    with caplog.at_level("WARNING"):
        out = block(*_inputs(8))
    assert out.shape == (8, 8)
    assert any("recompiled unexpectedly" in r.getMessage() for r in caplog.records)


def test_allow_compile_replaces_the_remembered_graph(caplog):
    """The weight-reload path: a guarded value changes on purpose, inside allow_compile."""
    block = _block()
    args = _inputs(4)
    block(*args)
    compile_guard.watch(block, "Block")
    _serve()
    block(*args)

    with compile_guard.allow_compile("test reload"):
        block.scale = 3.0
        block(*args)
    with caplog.at_level("WARNING"):
        out = block(*args)

    torch.testing.assert_close(out, _eager(block, *args))
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_a_graph_break_stays_on_the_guarded_path(lookups):
    """The resume frame after a break is compiled by Dynamo's frame callback only."""

    def kernel(x: torch.Tensor) -> torch.Tensor:
        y = x * 2
        torch._dynamo.graph_break()
        return y + 1

    run = direct_dispatch.wrap(torch.compile(kernel, backend="eager", dynamic=False), kernel, "k")
    x = torch.ones(4)
    run(x)
    _serve()
    run(x)

    before = lookups()
    out = run(x)

    assert lookups() > before
    torch.testing.assert_close(out, x * 2 + 1)


def test_a_hook_added_after_warmup_still_runs():
    block = _block()
    args = _inputs(4)
    block(*args)
    _serve()
    block(*args)

    seen = []
    block.register_forward_hook(lambda module, inputs, output: seen.append(output.shape))
    block(*args)

    assert seen == [torch.Size([4, 8])]


def test_scalar_and_dict_arguments_are_part_of_the_signature():
    """The attention kernels take a declared range as a dict and their sizes as ints."""

    def kernel(*, x: torch.Tensor, n: int, span: dict | None) -> torch.Tensor:
        lo = 0 if span is None else span["min"]
        return x[lo:n] * n

    run = direct_dispatch.wrap(
        torch.compile(kernel, backend="eager", fullgraph=True, dynamic=False), kernel, "k"
    )
    x = torch.arange(8, dtype=torch.float32)
    calls = [
        {"x": x, "n": 4, "span": None},
        {"x": x, "n": 6, "span": None},
        {"x": x, "n": 6, "span": {"min": 2, "max": 6}},
    ]
    for kwargs in calls:
        run(**kwargs)
    _serve()

    for _ in range(2):
        for kwargs in calls:
            torch.testing.assert_close(run(**kwargs), kernel(**kwargs))


def test_a_tensor_passed_twice_is_not_two_tensors(lookups):
    """Dynamo compiles f(x, x) separately from f(x, y): the graph may bake the input
    aliasing in, which a metadata-only signature cannot tell apart."""

    def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x.add_(1.0)
        return x + y

    run = direct_dispatch.wrap(
        torch.compile(kernel, backend="eager", fullgraph=True, dynamic=False), kernel, "k"
    )
    x = torch.ones(4)
    run(x, x)
    _serve()
    run(x, x)

    before = lookups()
    a, b = torch.ones(4), torch.ones(4)
    out = run(a, b)  # same metadata, two tensors: the duplicate-input guard must fire

    assert lookups() > before
    torch.testing.assert_close(out, torch.full((4,), 3.0))
    y = torch.ones(4)
    torch.testing.assert_close(run(y, y), torch.full((4,), 4.0))


def test_the_profiler_still_names_the_compiled_region():
    """Kineto analyses attribute host time by this event, which Dynamo emits itself."""
    block = _block()
    args = _inputs(4)
    block(*args)
    _serve()
    block(*args)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        block(*args)

    names = {event.name for event in prof.events()}
    assert any(name.startswith("Torch-Compiled Region: ") for name in names)
    assert "TorchDynamo Cache Lookup" not in names


def test_a_reset_inside_a_suspension_does_not_keep_it_off():
    """``reset()`` zeroes the depth, so leaving the block must not take it below zero."""
    with direct_dispatch.suspended():
        direct_dispatch.reset()
    direct_dispatch.enable(True)

    assert direct_dispatch.is_active()


def test_a_call_under_autocast_checks_guards(lookups):
    """Dynamo guards the autocast state, which the signature does not capture."""
    block = _block()
    args = _inputs(4)
    block(*args)
    _serve()
    block(*args)

    before = lookups()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        block(*args)

    assert lookups() > before


def test_a_global_state_change_checks_guards(lookups):
    """Dynamo guards the default dtype and other global state, which the signature
    does not capture; the remembered entry re-checks it."""
    block = _block()
    args = _inputs(4)
    block(*args)
    _serve()
    block(*args)

    before = lookups()
    torch.set_default_dtype(torch.float64)
    try:
        out = block(*args)
    finally:
        torch.set_default_dtype(torch.float32)

    assert lookups() > before
    torch.testing.assert_close(out, _eager(block, *args))


def test_a_call_under_a_torch_function_mode_checks_guards(lookups):
    """Dynamo guards the torch function mode stack, which neither the signature nor
    the GlobalStateGuard captures."""

    class Passthrough(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    block = _block()
    args = _inputs(4)
    block(*args)
    _serve()
    block(*args)

    before = lookups()
    with Passthrough():
        block(*args)

    assert lookups() > before


class _TrainingShift(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (1.0 if self.training else 0.0)


def test_eval_after_warmup_runs_the_eval_graph():
    """Dynamo guards ``self.training``: a remembered train-mode graph must not outlive eval()."""
    shift = _TrainingShift()
    shift.compile(backend="eager", fullgraph=True, dynamic=False)
    direct_dispatch.install_module(shift, "TrainingShift")
    x = torch.zeros(4)
    shift(x)
    _serve()
    shift(x)

    shift.eval()

    torch.testing.assert_close(shift(x), x)


@pytest.mark.parametrize("guard", ["installed", "python"])
def test_a_spyre_tensor_in_another_layout_goes_back_through_dynamo(guard, monkeypatch, caplog):
    """Same size, stride, dtype and offset in another device layout: the graph compiled for
    one reads the other wrong. ``python`` is torch-spyre before its C++ layout guard."""
    from spyre_testing_plugin.pytest_plugin import spyre_available

    if not spyre_available():
        pytest.skip("Spyre device not available")
    from torch_spyre._C import SpyreTensorLayout

    if guard == "python":
        monkeypatch.setattr(direct_dispatch, "_layout_guard", direct_dispatch._python_layout_guard)

    def kernel(x: torch.Tensor) -> torch.Tensor:
        return x * 2 + 1

    run = direct_dispatch.wrap(torch.compile(kernel, fullgraph=True, dynamic=False), kernel, "k")
    host = torch.randn(128, 128, generator=torch.Generator().manual_seed(0)).half()
    rows_first = host.to("spyre")
    columns_first = host.to(
        "spyre", device_layout=SpyreTensorLayout([128, 128], [128, 1], torch.float16, [1, 0])
    )
    run(rows_first)
    _serve()
    run(rows_first)

    with caplog.at_level("WARNING"):
        out = run(columns_first)

    torch.testing.assert_close(out.cpu(), host * 2 + 1, atol=5e-2, rtol=1e-2)
    assert any("recompiled unexpectedly" in r.getMessage() for r in caplog.records)

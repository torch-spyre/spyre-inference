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

"""SpyreCommunicator's host-side collective logic, without a comms world.

The 2-card probes in tests/probes/ cover the device collectives on real hardware.
What they cannot cover cheaply -- and what corrupts silently when it breaks -- is
the host logic around those calls: the 64-element padding the libspyre_comms
allgather requires, the strip-and-re-concat around it, and the loud guards on the
paths that have no fallback. Those are tested here with the dist calls mocked.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.distributed.spyre_communicator import SpyreCommunicator


class _FakeGroup:
    """A stateless stand-in for a ProcessGroup: rank/size only, no pg_map entry."""

    def __init__(self, size: int, rank: int = 0):
        self._size = size
        self._rank = rank

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def _communicator(size: int = 2, device_group=None, monkeypatch=None) -> SpyreCommunicator:
    if monkeypatch is not None:
        # The import happens inside __init__, so patch the source module.
        monkeypatch.setattr(
            "torch.distributed._functional_collectives._resolve_group_name",
            lambda group: "pg:fake",
        )
    return SpyreCommunicator(
        _FakeGroup(size),
        device=torch.device("cpu"),
        device_group=device_group,
        global_ranks=list(range(size)),
        global_world_size=size,
    )


def _spyre(*shape, dtype=torch.float16) -> torch.Tensor:
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.randn(*shape, dtype=dtype, device="spyre")


def _fill_per_rank():
    """Mock dist.all_gather: rank i receives the input scaled by (i + 1)."""

    calls: list[dict] = []

    def fake_all_gather(output_list, input_, group=None):
        calls.append({"input": input_, "group": group})
        for i, out in enumerate(output_list):
            out.copy_(input_ * (i + 1))

    return fake_all_gather, calls


def test_all_reduce_single_rank_is_a_noop():
    comm = _communicator(size=1)
    t = torch.randn(4, 64)
    assert comm.all_reduce(t) is t


def test_all_gather_single_rank_returns_the_input():
    comm = _communicator(size=1)
    t = torch.randn(2, 64)
    assert comm.all_gather(t, dim=-1) is t


def test_all_reduce_cpu_tensor_goes_through_the_base_class(monkeypatch):
    comm = _communicator(size=2)
    seen = {}

    def fake_all_reduce(input_, group=None):
        seen["group"] = group
        input_.add_(1)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    t = torch.zeros(2, 64)
    out = comm.all_reduce(t)
    assert seen["group"] is comm.device_group
    assert torch.equal(out, torch.ones(2, 64))


def test_all_reduce_device_tensor_uses_the_functional_collective(monkeypatch):
    comm = _communicator(size=2, device_group=_FakeGroup(2), monkeypatch=monkeypatch)
    assert comm._group_name == "pg:fake"
    calls = []

    def fake_functional_all_reduce(input_, reduce_op, group_name):
        calls.append((input_, reduce_op, group_name))
        return ("all_reduce_out", input_)

    monkeypatch.setattr(torch.ops._c10d_functional, "all_reduce", fake_functional_all_reduce)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: ("waited", t))
    monkeypatch.setattr(
        dist,
        "all_reduce",
        lambda *a, **k: pytest.fail("eager dist.all_reduce must not run"),
    )

    t = _spyre(2, 64)
    out = comm.all_reduce(t)
    assert out == ("waited", ("all_reduce_out", t))
    assert calls == [(t, "sum", "pg:fake")]


def test_all_gather_cpu_input_uses_the_base_class(monkeypatch):
    comm = _communicator(size=2)

    def fake_all_gather_into_tensor(output, input_, group=None):
        for r in range(2):
            output[r * input_.shape[0] : (r + 1) * input_.shape[0]].copy_(input_ * (r + 1))

    monkeypatch.setattr(dist, "all_gather_into_tensor", fake_all_gather_into_tensor)
    t = torch.ones(2, 4)
    out = comm.all_gather(t, dim=0)
    assert torch.equal(out, torch.ones(4, 4) * torch.tensor([[1], [1], [2], [2]]))


def test_all_gather_eager_aligned_keeps_the_contiguous_path(monkeypatch):
    """A 64-multiple dim size with a non-contiguous input: no padding, contiguous copy."""
    comm = _communicator(size=2)
    fake_all_gather, calls = _fill_per_rank()
    monkeypatch.setattr(dist, "all_gather", fake_all_gather)

    base = _spyre(2, 2 * 128)
    t = base[:, :128]  # non-contiguous, dim size 128 (multiple of 64)
    assert not t.is_contiguous()

    out = comm.all_gather(t, dim=-1)

    assert calls[0]["input"].is_contiguous()
    assert out.shape == (2, 256)
    host = t.float().cpu()
    assert torch.equal(out.float().cpu(), torch.cat([host, 2 * host], dim=-1))


def test_all_gather_eager_unaligned_pads_to_sixty_four(monkeypatch):
    """The libspyre_comms workaround: pad the shard on CPU, strip after the gather."""
    comm = _communicator(size=2)
    fake_all_gather, calls = _fill_per_rank()
    monkeypatch.setattr(dist, "all_gather", fake_all_gather)

    t = _spyre(2, 65)  # 65 % 64 != 0: the tail a comms build would round off
    out = comm.all_gather(t, dim=-1)

    gathered = calls[0]["input"]
    assert gathered.shape == (2, 128)
    # The pad region must be zeros: the gather copies whole 64-element chunks.
    assert torch.equal(gathered.float().cpu()[:, 65:], torch.zeros(2, 63))
    assert out.shape == (2, 130)
    host = t.float().cpu()
    assert torch.equal(out.float().cpu(), torch.cat([host, 2 * host], dim=-1))


def test_all_gather_eager_unaligned_gather_along_dim0(monkeypatch):
    comm = _communicator(size=2)
    fake_all_gather, calls = _fill_per_rank()
    monkeypatch.setattr(dist, "all_gather", fake_all_gather)

    t = _spyre(63, 4)  # dim 0 is the gather dim; 63 pads to 64
    out = comm.all_gather(t, dim=0)

    gathered = calls[0]["input"]
    assert gathered.shape == (64, 4)
    assert torch.equal(gathered.float().cpu()[63:], torch.zeros(1, 4))
    assert out.shape == (126, 4)
    host = t.float().cpu()
    assert torch.equal(out.float().cpu(), torch.cat([host, 2 * host], dim=0))


def test_all_gather_compiling_routes_to_the_functional_collective(monkeypatch):
    """Inside a compiled graph the gather must take the functional path, not the list-form one."""
    comm = _communicator(size=2, device_group=_FakeGroup(2), monkeypatch=monkeypatch)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    sentinel = torch.empty(0)
    monkeypatch.setattr(comm, "_all_gather_compiled", lambda input_, dim: sentinel)
    assert comm.all_gather(_spyre(2, 64), dim=-1) is sentinel


def test_all_gather_compiled_aligned_shard_round_trips(monkeypatch):
    comm = _communicator(size=2, device_group=_FakeGroup(2), monkeypatch=monkeypatch)
    calls = []

    def fake_all_gather_into_tensor(input_, world_size, group_name):
        calls.append((input_, world_size, group_name))
        return torch.cat([input_ + 100 * r for r in range(world_size)], dim=0)

    monkeypatch.setattr(
        torch.ops._c10d_functional, "all_gather_into_tensor", fake_all_gather_into_tensor
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t)

    # Integer values, exact in fp16, so the fp16 arithmetic in the mock is lossless.
    t = torch.empty(2, 64, dtype=torch.float16, device="spyre")
    t.copy_(torch.arange(128, dtype=torch.float16).reshape(2, 64))
    host = t.float().cpu()
    out = comm._all_gather_compiled(t, 1)

    assert calls == [(t, 2, "pg:fake")]
    assert out.shape == (2, 128)
    assert torch.equal(out.float().cpu(), torch.cat([host, host + 100], dim=-1))


def test_all_gather_compiled_unaligned_shard_fails_loudly():
    """No comms alignment, no collective: a clear error instead of a device fault."""
    comm = _communicator(size=2)
    with pytest.raises(ValueError, match="divisible by 64"):
        comm._all_gather_compiled(torch.randn(3, 3), -1)


def test_reduce_scatter_single_rank_is_a_noop():
    comm = _communicator(size=1)
    t = torch.randn(2, 64)
    assert comm.reduce_scatter(t) is t


def test_reduce_scatter_multi_rank_raises():
    comm = _communicator(size=2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(2, 64))

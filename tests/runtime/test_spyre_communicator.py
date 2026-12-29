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

"""Unit tests for ``SpyreCommunicator``, the registered TP device communicator.

``platform.py`` points vLLM at ``SpyreCommunicator`` for collectives, and its
host-side logic carries the card's sharpest edges: libspyre_comms transfers each
rank's buffer in 64-element chunks along the gathered dim, so a short shard faults
the card unless it is padded, gathered and stripped on the host first. That logic
was previously covered only by the 2-card probe job and the TP e2e tests, never by
a unit test. These tests pin the observable contract with a fake stateless group
and fake collectives: the 64-element padding round trip on the eager path, the
numel guard and axis folding on the compiled path, the CPU and world_size==1
short-circuits, and the ``reduce_scatter`` rejection. Device tensors run on the
Spyre card; CPU-only paths run anywhere.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.distributed.spyre_communicator import SpyreCommunicator


class _FakeGroup:
    """Stateless-group stand-in: `_world.pg_map` lookups miss, so the base class
    takes the stateless path and reads `rank()`/`size()` off the object."""

    def __init__(self, rank: int, size: int):
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def _make_communicator(world_size: int, device: str = "spyre") -> SpyreCommunicator:
    return SpyreCommunicator(
        _FakeGroup(0, world_size),
        device=torch.device(device),
        device_group=None,
        unique_name="tp:test",
        global_ranks=list(range(world_size)),
        global_world_size=world_size,
    )


def _require_spyre() -> None:
    if not spyre_available():
        pytest.skip("Spyre device not available")


def _fake_rank_buffers(captured: list, weight: int = 1):
    """Fake `dist.all_gather` filling rank i's buffer with `input * (i + weight)`."""

    def fake(output_list, input, group=None):
        captured.append({"shape": tuple(input.shape), "input": input, "group": group})
        for i, out in enumerate(output_list):
            out.copy_(input * (i + weight))

    return fake


def test_all_reduce_world_size_one_returns_input():
    comm = _make_communicator(1, device="cpu")
    x = torch.randn(2, 4)
    assert comm.all_reduce(x) is x


def test_all_gather_world_size_one_returns_input():
    comm = _make_communicator(1, device="cpu")
    x = torch.randn(2, 4)
    assert comm.all_gather(x) is x


def test_reduce_scatter_world_size_one_returns_input():
    comm = _make_communicator(1, device="cpu")
    x = torch.randn(2, 4)
    assert comm.reduce_scatter(x) is x


def test_reduce_scatter_rejected_for_tensor_parallel():
    comm = _make_communicator(2, device="cpu")
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(2, 4))


def test_all_reduce_cpu_input_falls_back_to_dist(monkeypatch):
    calls = []

    def fake_all_reduce(tensor, group=None):
        calls.append(group)
        tensor.add_(1)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    comm = _make_communicator(2, device="cpu")
    x = torch.ones(2, 4)
    out = comm.all_reduce(x)
    assert calls == [None]
    assert torch.equal(out, torch.full((2, 4), 2.0))


def test_all_reduce_without_resolved_group_falls_back(monkeypatch):
    _require_spyre()
    calls = []

    def fake_all_reduce(tensor, group=None):
        calls.append(group)
        tensor.add_(1)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    comm = _make_communicator(2)
    assert comm._group_name is None
    x = torch.ones(2, 4, dtype=torch.float16, device="spyre")
    out = comm.all_reduce(x)
    assert calls == [None]
    assert torch.equal(out.cpu(), torch.full((2, 4), 2.0, dtype=torch.float16))


def test_all_reduce_uses_functional_collective_with_resolved_group(monkeypatch):
    _require_spyre()
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **k: pytest.fail("dist.all_reduce called"))
    ops = torch.ops._c10d_functional
    monkeypatch.setattr(ops, "all_reduce", lambda tensor, reduction, group_name: tensor * 3)
    monkeypatch.setattr(ops, "wait_tensor", lambda tensor: tensor)
    comm = _make_communicator(2)
    comm._group_name = "fake_pg"
    x = torch.ones(2, 4, dtype=torch.float16, device="spyre")
    out = comm.all_reduce(x)
    assert torch.equal(out.cpu(), torch.full((2, 4), 3.0, dtype=torch.float16))


def test_all_gather_aligned_shard_concatenates_rank_buffers(monkeypatch):
    _require_spyre()
    captured = []
    monkeypatch.setattr(dist, "all_gather", _fake_rank_buffers(captured))
    comm = _make_communicator(2)
    sentinel_group = object()
    comm.device_group = sentinel_group
    x = torch.arange(3 * 64, dtype=torch.float16, device="spyre").reshape(3, 64)
    out = comm.all_gather(x, dim=-1)
    assert out.shape == (3, 128)
    assert torch.equal(out.cpu(), torch.cat([x.cpu(), x.cpu() * 2], dim=-1))
    # No padding needed at a 64 multiple; the gather must see a contiguous buffer
    # and the communicator's device group.
    assert captured[0]["shape"] == (3, 64)
    assert captured[0]["input"].is_contiguous()
    assert captured[0]["group"] is sentinel_group


def test_all_gather_unaligned_shard_pads_gathers_strips(monkeypatch):
    _require_spyre()
    captured = []
    monkeypatch.setattr(dist, "all_gather", _fake_rank_buffers(captured))
    comm = _make_communicator(2)
    x = torch.arange(30, dtype=torch.float16, device="spyre").reshape(3, 10)
    out = comm.all_gather(x, dim=-1)
    assert out.device.type == "spyre"
    assert out.shape == (3, 20)
    assert torch.equal(out.cpu(), torch.cat([x.cpu(), x.cpu() * 2], dim=-1))
    # The gather must see a 64-element-aligned CPU->device round trip with a
    # zeroed tail; the unpadded head must carry the data unchanged.
    padded = captured[0]["input"]
    assert padded.shape == (3, 64)
    assert torch.equal(padded[:, :10].cpu(), x.cpu())
    assert torch.count_nonzero(padded[:, 10:].cpu()) == 0


def test_all_gather_unaligned_shard_dim_zero_pads_rows(monkeypatch):
    _require_spyre()
    captured = []
    monkeypatch.setattr(dist, "all_gather", _fake_rank_buffers(captured))
    comm = _make_communicator(2)
    z = torch.arange(20, dtype=torch.float16, device="spyre").reshape(10, 2)
    out = comm.all_gather(z, dim=0)
    assert out.shape == (20, 2)
    assert torch.equal(out.cpu(), torch.cat([z.cpu(), z.cpu() * 2], dim=0))
    padded = captured[0]["input"]
    assert padded.shape == (64, 2)
    assert torch.equal(padded[:10].cpu(), z.cpu())
    assert torch.count_nonzero(padded[10:].cpu()) == 0


def test_all_gather_negative_dim_matches_positive_dim(monkeypatch):
    _require_spyre()
    captured = []
    monkeypatch.setattr(dist, "all_gather", _fake_rank_buffers(captured))
    comm = _make_communicator(2)
    x = torch.arange(30, dtype=torch.float16, device="spyre").reshape(3, 10)
    out_neg = comm.all_gather(x, dim=-1)
    out_pos = comm.all_gather(x, dim=1)
    assert torch.equal(out_neg.cpu(), out_pos.cpu())


def _fake_compiled_collectives(monkeypatch, captured: list):
    def fake_all_gather_into_tensor(tensor, group_size, group_name):
        captured.append({"shape": tuple(tensor.shape), "group_name": group_name})
        slabs = [torch.ones_like(tensor) * (i + 1) for i in range(group_size)]
        return torch.cat(slabs, dim=0).reshape(-1)

    ops = torch.ops._c10d_functional
    monkeypatch.setattr(ops, "all_gather_into_tensor", fake_all_gather_into_tensor)
    monkeypatch.setattr(ops, "wait_tensor", lambda tensor: tensor)


def test_compiled_all_gather_routes_to_functional_op_and_folds(monkeypatch):
    _require_spyre()
    captured = []
    _fake_compiled_collectives(monkeypatch, captured)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(dist, "all_gather", lambda *a, **k: pytest.fail("eager path called"))
    comm = _make_communicator(2)
    comm._group_name = "fake_pg"
    t = torch.ones(2, 64, dtype=torch.float16, device="spyre")
    out = comm.all_gather(t, dim=-1)
    assert out.shape == (2, 128)
    assert torch.equal(out[:, :64].cpu(), torch.ones(2, 64, dtype=torch.float16))
    assert torch.equal(out[:, 64:].cpu(), torch.full((2, 64), 2.0, dtype=torch.float16))
    assert captured[0]["group_name"] == "fake_pg"


def test_compiled_all_gather_dim_zero_folds_axis(monkeypatch):
    _require_spyre()
    captured = []
    _fake_compiled_collectives(monkeypatch, captured)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    comm = _make_communicator(2)
    comm._group_name = "fake_pg"
    t = torch.ones(2, 64, dtype=torch.float16, device="spyre")
    out = comm.all_gather(t, dim=0)
    assert out.shape == (4, 64)
    assert torch.equal(out[:2].cpu(), torch.ones(2, 64, dtype=torch.float16))
    assert torch.equal(out[2:].cpu(), torch.full((2, 64), 2.0, dtype=torch.float16))


def test_compiled_all_gather_rejects_shard_not_divisible_by_64(monkeypatch):
    _require_spyre()
    captured = []
    _fake_compiled_collectives(monkeypatch, captured)
    comm = _make_communicator(2)
    comm._group_name = "fake_pg"
    bad = torch.ones(3, 10, dtype=torch.float16, device="spyre")
    with pytest.raises(ValueError, match="divisible by 64"):
        comm._all_gather_compiled(bad, -1)
    assert captured == []


def test_eager_all_gather_used_when_not_compiling(monkeypatch):
    _require_spyre()
    captured = []
    monkeypatch.setattr(dist, "all_gather", _fake_rank_buffers(captured))
    monkeypatch.setattr(
        torch.ops._c10d_functional,
        "all_gather_into_tensor",
        lambda *a, **k: pytest.fail("compiled op called"),
    )
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    comm = _make_communicator(2)
    comm._group_name = "fake_pg"
    x = torch.arange(3 * 64, dtype=torch.float16, device="spyre").reshape(3, 64)
    out = comm.all_gather(x, dim=-1)
    assert out.shape == (3, 128)
    assert len(captured) == 1


def test_all_gather_cpu_input_uses_base_class_path(monkeypatch):
    calls = []

    def fake_all_gather_into_tensor(output_tensor, input_tensor, group=None):
        calls.append(group)
        world_size = output_tensor.shape[0] // input_tensor.shape[0]
        output_tensor.copy_(input_tensor.repeat(world_size, *([1] * (input_tensor.dim() - 1))))

    monkeypatch.setattr(dist, "all_gather_into_tensor", fake_all_gather_into_tensor)
    monkeypatch.setattr(dist, "all_gather", lambda *a, **k: pytest.fail("list-form gather called"))
    comm = _make_communicator(2, device="cpu")
    x = torch.randn(2, 3)
    out = comm.all_gather(x, dim=-1)
    assert calls == [None]
    assert out.shape == (2, 6)

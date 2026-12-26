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

"""Host-side logic of SpyreCommunicator: device transfers, padding, alignment.

The collectives themselves need a spyreccl world (see the TP=2 probes in
tests/probes/test_spyre_comms_native_probes.py); everything the communicator
decides before that point -- shortcuts, fallbacks, the 64-element all_gather
padding, the compiled-path numel guard -- is testable with a stateless fake
cpu_group and a monkeypatched torch.distributed.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.distributed.spyre_communicator import SpyreCommunicator


class _FakeGroup:
    """Stateless stand-in for a torch ProcessGroup (rank()/size() only)."""

    def __init__(self, rank: int, size: int) -> None:
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def _communicator(world_size: int = 2, rank: int = 0) -> SpyreCommunicator:
    return SpyreCommunicator(
        _FakeGroup(rank, world_size),
        device=torch.device("spyre") if spyre_available() else torch.device("cpu"),
        device_group=None,
        global_ranks=list(range(world_size)),
        global_world_size=world_size,
    )


def _require_spyre() -> None:
    if not spyre_available():
        pytest.skip("Spyre device not available")


def _spyre_tensor(shape, fill: float = 0.0) -> torch.Tensor:
    _require_spyre()
    return torch.full(shape, fill, dtype=torch.float16, device="spyre")


def test_world_size_one_all_reduce_returns_input():
    comm = _communicator(world_size=1)
    t = torch.randn(2, 64)
    assert comm.all_reduce(t) is t


def test_world_size_one_all_gather_returns_input():
    comm = _communicator(world_size=1)
    t = torch.randn(2, 64)
    assert comm.all_gather(t) is t
    assert comm.all_gather(t, dim=0) is t


def test_world_size_one_reduce_scatter_returns_input():
    comm = _communicator(world_size=1)
    t = torch.randn(2, 64)
    assert comm.reduce_scatter(t) is t


def test_reduce_scatter_raises_for_world_size_two():
    comm = _communicator(world_size=2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(2, 64))


def test_all_reduce_cpu_tensor_falls_back_to_dist(monkeypatch):
    calls = []

    def fake_all_reduce(tensor, group=None):
        calls.append(group)
        tensor.add_(1)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    comm = _communicator(world_size=2)
    t = torch.zeros(2, 64)
    out = comm.all_reduce(t)
    assert calls == [None]
    assert out.shape == t.shape
    torch.testing.assert_close(out, torch.ones(2, 64))


def test_all_reduce_spyre_tensor_without_group_name_falls_back_to_dist(monkeypatch):
    """device_group=None leaves _group_name unset, so the functional path is skipped."""
    calls = []

    def fake_all_reduce(tensor, group=None):
        calls.append(group)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    comm = _communicator(world_size=2)
    assert comm._group_name is None
    t = _spyre_tensor((2, 64))
    comm.all_reduce(t)
    assert calls == [None]


def test_all_reduce_functional_path_is_out_of_place(monkeypatch):
    """Under a resolved group the functional collective replaces dist.all_reduce."""
    captured = {}

    def fake_all_reduce(tensor, op, group_name):
        captured["op"] = op
        captured["group_name"] = group_name
        return tensor + 1

    monkeypatch.setattr(torch.ops._c10d_functional, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t)

    comm = _communicator(world_size=2)
    comm._group_name = "test_pg"
    t = _spyre_tensor((2, 64))
    out = comm.all_reduce(t)
    assert captured == {"op": "sum", "group_name": "test_pg"}
    # A fresh tensor: vLLM's all_reduce wrapper declares no mutation, so an
    # in-place overwrite is lost under functionalization.
    assert out is not t
    torch.testing.assert_close(out.cpu(), (t.cpu() + 1).cpu())


def test_all_gather_cpu_tensor_falls_back_to_base(monkeypatch):
    """CPU input keeps the base class's all_gather_into_tensor path (no padding)."""
    captured = {}

    def fake_all_gather_into_tensor(output_tensor, input_tensor, group=None):
        captured["output_shape"] = tuple(output_tensor.shape)
        captured["group"] = group
        ws = output_tensor.shape[0] // input_tensor.shape[0]
        for r in range(ws):
            output_tensor[r * input_tensor.shape[0] : (r + 1) * input_tensor.shape[0]].copy_(
                input_tensor + 100 * r
            )

    monkeypatch.setattr(dist, "all_gather_into_tensor", fake_all_gather_into_tensor)
    comm = _communicator(world_size=2)
    t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    out = comm.all_gather(t, dim=-1)
    assert captured["output_shape"] == (4, 3)
    assert captured["group"] is None
    assert out.shape == (2, 6)
    torch.testing.assert_close(out[:, :3], t)
    torch.testing.assert_close(out[:, 3:], t + 100)


def test_all_gather_aligned_shard_gathers_without_padding(monkeypatch):
    recorded = []

    def fake_all_gather(output_list, input_, group=None):
        recorded.append((tuple(input_.shape), input_.device.type, input_.is_contiguous()))
        for r, out in enumerate(output_list):
            out.copy_(input_ * (r + 1))

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    comm = _communicator(world_size=2)
    _require_spyre()
    t = torch.arange(128, dtype=torch.float16, device="spyre").reshape(2, 64)
    out = comm.all_gather(t, dim=-1)
    assert recorded == [((2, 64), "spyre", True)]
    assert out.shape == (2, 128)
    assert out.device.type == "spyre"
    torch.testing.assert_close(out[:, :64].cpu(), t.cpu())
    torch.testing.assert_close(out[:, 64:].cpu(), (t * 2).cpu())


def test_all_gather_aligned_shard_makes_non_contiguous_input_contiguous(monkeypatch):
    """spyreccl's list-form all_gather rejects a non-contiguous input."""
    recorded = []

    def fake_all_gather(output_list, input_, group=None):
        recorded.append(input_.is_contiguous())
        for r, out in enumerate(output_list):
            out.copy_(input_)

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    comm = _communicator(world_size=2)
    _require_spyre()
    # A prefix view of a padded head output, as the logits head hands us.
    t = torch.arange(2 * 128, dtype=torch.float16, device="spyre").reshape(2, 128)[:, :64]
    assert not t.is_contiguous()
    comm.all_gather(t, dim=-1)
    assert recorded == [True]


def _fake_all_gather_recording_pads(recorded):
    def fake_all_gather(output_list, input_, group=None):
        recorded.append((tuple(input_.shape), input_.device.type, input_.cpu().clone()))
        for r, out in enumerate(output_list):
            out.copy_(input_ * (r + 1))

    return fake_all_gather


def test_all_gather_unaligned_shard_pads_on_cpu_and_strips(monkeypatch):
    """libspyre_comms transfers in 64-element chunks; a short tail is rounded off and
    shifts every later rank's data, so the shard rides a 64-aligned CPU-padded buffer."""
    padded_seen = []
    monkeypatch.setattr(dist, "all_gather", _fake_all_gather_recording_pads(padded_seen))
    comm = _communicator(world_size=2)
    _require_spyre()
    t = torch.arange(20, dtype=torch.float16, device="spyre").reshape(2, 10)
    out = comm.all_gather(t, dim=-1)

    shape, device_type, padded = padded_seen[0]
    assert shape == (2, 64)
    assert device_type == "spyre"
    # The pad region is zeros and the original shard lands in the first columns.
    torch.testing.assert_close(padded[:, :10], t.cpu())
    assert (padded[:, 10:] == 0).all()

    assert out.shape == (2, 20)
    assert out.device.type == "spyre"
    torch.testing.assert_close(out[:, :10].cpu(), t.cpu())
    torch.testing.assert_close(out[:, 10:].cpu(), t.cpu() * 2)


def test_all_gather_unaligned_gather_dim_zero_pads_leading_dim(monkeypatch):
    padded_seen = []
    monkeypatch.setattr(dist, "all_gather", _fake_all_gather_recording_pads(padded_seen))
    comm = _communicator(world_size=2)
    _require_spyre()
    t = torch.arange(640, dtype=torch.float16, device="spyre").reshape(10, 64)
    out = comm.all_gather(t, dim=0)

    shape, _, padded = padded_seen[0]
    assert shape == (64, 64)
    torch.testing.assert_close(padded[:10], t.cpu())
    assert (padded[10:] == 0).all()

    assert out.shape == (20, 64)
    torch.testing.assert_close(out[:10].cpu(), t.cpu())
    torch.testing.assert_close(out[10:].cpu(), t.cpu() * 2)


def test_all_gather_compiled_rejects_unaligned_shard():
    """spyre::all_gather_async narrows at rank * per_rank_numel for copy_from_d2d;
    an unaligned offset faults the card, so the guard must fire before any op call."""
    comm = _communicator(world_size=2)
    comm._group_name = "test_pg"
    with pytest.raises(ValueError, match="64"):
        comm._all_gather_compiled(torch.empty(2, 10, dtype=torch.float16), -1)


def test_all_gather_compiled_aligned_places_ranks_on_gather_dim(monkeypatch):
    captured = {}

    def fake_all_gather_into_tensor(input_, world_size, group_name):
        captured["world_size"] = world_size
        captured["group_name"] = group_name
        return torch.cat([input_, input_ + 100], dim=0)

    monkeypatch.setattr(
        torch.ops._c10d_functional, "all_gather_into_tensor", fake_all_gather_into_tensor
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t)

    comm = _communicator(world_size=2)
    comm._group_name = "test_pg"
    t = torch.arange(128, dtype=torch.float32).reshape(2, 64)
    out = comm._all_gather_compiled(t, -1)
    assert captured == {"world_size": 2, "group_name": "test_pg"}
    assert out.shape == (2, 128)
    torch.testing.assert_close(out[:, :64], t)
    torch.testing.assert_close(out[:, 64:], t + 100)


def test_all_gather_compiled_dim_zero_keeps_leading_concat(monkeypatch):
    monkeypatch.setattr(
        torch.ops._c10d_functional,
        "all_gather_into_tensor",
        lambda input_, world_size, group_name: torch.cat([input_, input_ + 100], dim=0),
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t)

    comm = _communicator(world_size=2)
    comm._group_name = "test_pg"
    t = torch.arange(128, dtype=torch.float32).reshape(2, 64)
    out = comm._all_gather_compiled(t, 0)
    assert out.shape == (4, 64)
    torch.testing.assert_close(out[:2], t)
    torch.testing.assert_close(out[2:], t + 100)

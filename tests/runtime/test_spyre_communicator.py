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

"""Host-side tests for SpyreCommunicator's wrapper logic.

The device collectives themselves are covered by the TP probes; this file covers
what those cannot run without two cards: the world_size==1 passthrough, the
reduce_scatter raise, the 64-element all_gather padding (an unaligned shard
rounds the tail off in libspyre_comms, and faults the card on comms build 121),
the non-contiguous eager input, and the compiled path's numel guard. Spyre-tensor
behavior is faked with a CPU-backed subclass that reports device "spyre" so the
padding math stays real (pad/narrow/cat are torch's own); only the H2D/D2H
``convert`` transfers are stubbed to the identity. The process group and
``dist.all_gather`` are faked as well; no card is touched.
"""

from __future__ import annotations

import pytest
import torch

import spyre_inference.distributed.spyre_communicator as sc
from spyre_inference.distributed.spyre_communicator import SpyreCommunicator


class _SpyreOnCpu(torch.Tensor):
    @property
    def device(self):
        return torch.device("spyre")


def _spyre_tensor(t: torch.Tensor) -> _SpyreOnCpu:
    return t.as_subclass(_SpyreOnCpu)


class _StatelessGroup:
    """Duck-type stand-in for a torch stateless process group (no pg_map entry)."""

    def __init__(self, rank: int, size: int) -> None:
        self._rank, self._size = rank, size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def _communicator(rank: int = 0, world_size: int = 2, device_group="spyre-test-group"):
    return SpyreCommunicator(
        _StatelessGroup(rank, world_size),
        device=torch.device("cpu"),
        device_group=device_group,
        global_ranks=list(range(world_size)),
        global_world_size=world_size,
    )


@pytest.fixture(autouse=True)
def _host_convert(monkeypatch):
    # The padding path moves tensors H2D/D2H through convert; the subclass above
    # keeps everything on CPU, so the transfer is the identity here.
    monkeypatch.setattr(sc, "convert", lambda tensor, **kwargs: tensor)


def test_world_size_one_returns_the_input_untouched() -> None:
    comm = _communicator(0, 1)
    t = torch.randn(4, 8, dtype=torch.float16)
    assert comm.all_reduce(t) is t
    assert comm.all_gather(t) is t
    assert comm.reduce_scatter(t) is t


def test_reduce_scatter_raises_for_tp_gt_one() -> None:
    comm = _communicator(0, 2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(4, dtype=torch.float16))


def test_all_reduce_cpu_tensor_falls_back_to_the_base_path(monkeypatch) -> None:
    calls = []

    def fake_all_reduce(input_, group=None):
        calls.append(group)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    comm = _communicator(0, 2)
    t = torch.randn(4, dtype=torch.float16)
    assert comm.all_reduce(t) is t
    assert calls == ["spyre-test-group"]


def test_all_reduce_without_a_device_group_falls_back_to_the_base_path(monkeypatch) -> None:
    calls = []

    def fake_all_reduce(input_, group=None):
        calls.append(group)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    comm = _communicator(0, 2, device_group=None)
    assert comm._group_name is None
    t = torch.randn(4, dtype=torch.float16)
    assert comm.all_reduce(t) is t
    assert calls == [None]


def test_all_reduce_non_cpu_tensor_uses_the_functional_collectives(monkeypatch) -> None:
    calls = []

    def fake_all_reduce(input_, op, group_name):
        calls.append(("all_reduce", op, group_name))
        return ("pending", op)

    def fake_wait_tensor(out):
        calls.append(("wait_tensor", out))
        return ("waited", out)

    monkeypatch.setattr("torch.ops._c10d_functional.all_reduce", fake_all_reduce)
    monkeypatch.setattr("torch.ops._c10d_functional.wait_tensor", fake_wait_tensor)
    comm = _communicator(0, 2)
    t = _spyre_tensor(torch.randn(4, dtype=torch.float16))
    out = comm.all_reduce(t)
    assert out == ("waited", ("pending", "sum"))
    assert calls == [
        ("all_reduce", "sum", "spyre-test-group"),
        ("wait_tensor", ("pending", "sum")),
    ]


def test_all_gather_cpu_tensor_goes_through_the_base_path(monkeypatch) -> None:
    def fail_list_gather(*args, **kwargs):
        raise AssertionError("the Spyre padding path ran for a CPU tensor")

    captured: dict = {}

    def fake_all_gather_into_tensor(output_tensor, input_tensor, group=None):
        captured["output_shape"] = tuple(output_tensor.shape)
        captured["group"] = group
        for rank in range(output_tensor.shape[0] // input_tensor.shape[0]):
            block = output_tensor.narrow(
                0, rank * input_tensor.shape[0], input_tensor.shape[0]
            )
            block.fill_(float(rank + 1))

    monkeypatch.setattr(torch.distributed, "all_gather", fail_list_gather)
    monkeypatch.setattr(
        torch.distributed, "all_gather_into_tensor", fake_all_gather_into_tensor
    )
    comm = _communicator(0, 2)
    t = torch.ones(1, 7, dtype=torch.float16)
    out = comm.all_gather(t, dim=-1)
    assert captured["output_shape"] == (2, 7)
    assert captured["group"] == "spyre-test-group"
    assert out.shape == (1, 14)
    assert bool((out[:, :7] == 1.0).all())
    assert bool((out[:, 7:] == 2.0).all())


def _fake_all_gather(capture: dict, rank_values):
    def fake(output_list, input_, group=None):
        capture["input"] = input_.clone()
        capture["group"] = group
        for rank, out in enumerate(output_list):
            out.fill_(rank_values[rank])

    return fake


def test_all_gather_pads_an_unaligned_shard_and_strips_it(monkeypatch) -> None:
    comm = _communicator(0, 2)
    capture: dict = {}
    monkeypatch.setattr(
        torch.distributed, "all_gather", _fake_all_gather(capture, [1.0, 2.0])
    )
    t = _spyre_tensor(torch.ones(1, 7, dtype=torch.float16))
    out = comm.all_gather(t, dim=-1)
    assert capture["input"].shape == (1, 64)
    assert bool((capture["input"][:, :7] == 1.0).all())
    assert bool((capture["input"][:, 7:] == 0.0).all())
    assert capture["group"] == "spyre-test-group"
    assert out.shape == (1, 14)
    assert bool((out[:, :7] == 1.0).all())
    assert bool((out[:, 7:] == 2.0).all())


def test_all_gather_pads_dim_zero(monkeypatch) -> None:
    comm = _communicator(0, 2)
    capture: dict = {}
    monkeypatch.setattr(
        torch.distributed, "all_gather", _fake_all_gather(capture, [1.0, 2.0])
    )
    t = _spyre_tensor(torch.ones(7, 64, dtype=torch.float16))
    out = comm.all_gather(t, dim=0)
    assert capture["input"].shape == (64, 64)
    assert bool((capture["input"][:7] == 1.0).all())
    assert bool((capture["input"][7:] == 0.0).all())
    assert out.shape == (14, 64)
    assert bool((out[:7] == 1.0).all())
    assert bool((out[7:] == 2.0).all())


def test_all_gather_sends_a_contiguous_input_to_an_aligned_shard(monkeypatch) -> None:
    comm = _communicator(0, 2)
    capture: dict = {}
    monkeypatch.setattr(
        torch.distributed, "all_gather", _fake_all_gather(capture, [1.0, 2.0])
    )
    t = _spyre_tensor(torch.randn(4, 128, dtype=torch.float16)[:, ::2])
    assert not t.is_contiguous()
    out = comm.all_gather(t, dim=-1)
    assert capture["input"].is_contiguous()
    assert torch.equal(capture["input"], t)
    assert out.shape == (4, 128)


def test_all_gather_dispatches_to_the_compiled_path_when_compiling(monkeypatch) -> None:
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    comm = _communicator(0, 2)
    monkeypatch.setattr(comm, "_all_gather_compiled", lambda input_, dim: ("compiled", dim))
    t = _spyre_tensor(torch.ones(1, 64, dtype=torch.float16))
    assert comm.all_gather(t, dim=-1) == ("compiled", -1)


def test_compiled_all_gather_rejects_an_unaligned_shard(monkeypatch) -> None:
    called = []
    monkeypatch.setattr(
        "torch.ops._c10d_functional.all_gather_into_tensor",
        lambda *args: called.append(args),
    )
    comm = _communicator(0, 2)
    with pytest.raises(ValueError, match="divisible by 64"):
        comm._all_gather_compiled(torch.zeros(3, 32, dtype=torch.float16), 1)
    assert called == []


def _fake_compiled_collectives(capture: dict):
    def fake_all_gather_into_tensor(input_, world_size, group_name):
        capture["input"] = input_
        capture["world_size"] = world_size
        capture["group_name"] = group_name
        blocks = [torch.full_like(input_, float(rank + 1)) for rank in range(world_size)]
        return torch.cat(blocks, dim=0)

    def fake_wait_tensor(out):
        return out

    return fake_all_gather_into_tensor, fake_wait_tensor


def test_compiled_all_gather_folds_the_rank_axis_into_dim(monkeypatch) -> None:
    comm = _communicator(0, 2)
    capture: dict = {}
    gather, wait = _fake_compiled_collectives(capture)
    monkeypatch.setattr("torch.ops._c10d_functional.all_gather_into_tensor", gather)
    monkeypatch.setattr("torch.ops._c10d_functional.wait_tensor", wait)
    t = torch.ones(2, 64, dtype=torch.float16)
    out = comm._all_gather_compiled(t, 1)
    assert out.shape == (2, 128)
    assert bool((out[:, :64] == 1.0).all())
    assert bool((out[:, 64:] == 2.0).all())
    assert capture["world_size"] == 2
    assert capture["group_name"] == "spyre-test-group"


def test_compiled_all_gather_folds_the_rank_axis_into_dim_zero(monkeypatch) -> None:
    comm = _communicator(0, 2)
    capture: dict = {}
    gather, wait = _fake_compiled_collectives(capture)
    monkeypatch.setattr("torch.ops._c10d_functional.all_gather_into_tensor", gather)
    monkeypatch.setattr("torch.ops._c10d_functional.wait_tensor", wait)
    t = torch.ones(64, 2, dtype=torch.float16)
    out = comm._all_gather_compiled(t, 0)
    assert out.shape == (128, 2)
    assert bool((out[:64] == 1.0).all())
    assert bool((out[64:] == 2.0).all())

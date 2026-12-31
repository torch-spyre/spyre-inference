# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law and agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for ``SpyreCommunicator``.

The 2-card probes in tests/probes/ cover the raw collectives, not this class:
the 64-element gather alignment (a smaller shard faults the card on comms build
121), the eager list-form vs compiled functional split, and the reduce_scatter
guard all live here. ``torch.distributed.all_gather`` is faked to emulate the
peer ranks, so the padding math is verified without a second process.
"""

from __future__ import annotations

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)

from spyre_inference.distributed.spyre_communicator import SpyreCommunicator

_spyre_required = pytest.mark.skipif(not spyre_available(), reason="needs a Spyre card")


class _FakeProcessGroup:
    """Stateless stand-in: not in torch.distributed's pg_map, so rank/size come from here."""

    def __init__(self, rank: int, size: int) -> None:
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def _make_communicator(
    world_size: int = 2, device: torch.device | None = None
) -> SpyreCommunicator:
    return SpyreCommunicator(
        cpu_group=_FakeProcessGroup(0, world_size),
        device=device,
        device_group=None,
        unique_name="tp",
        global_ranks=list(range(world_size)),
        global_world_size=world_size,
    )


def _spyre() -> torch.device:
    return torch.device("spyre")


def test_group_name_is_resolved_at_construction(monkeypatch):
    import torch.distributed._functional_collectives as fc

    monkeypatch.setattr(fc, "_resolve_group_name", lambda group: "resolved-name")
    comm = SpyreCommunicator(
        cpu_group=_FakeProcessGroup(0, 2),
        device=torch.device("cpu"),
        device_group=object(),  # type: ignore[arg-type]
        unique_name="tp",
        global_ranks=[0, 1],
        global_world_size=2,
    )
    assert comm._group_name == "resolved-name"


def test_group_name_stays_none_without_a_device_group():
    comm = _make_communicator(2)
    assert comm._group_name is None


def test_world_size_one_returns_inputs_untouched():
    comm = _make_communicator(1)
    t = torch.arange(8, dtype=torch.float16)
    assert comm.all_reduce(t) is t
    assert comm.all_gather(t) is t
    assert comm.reduce_scatter(t) is t


def test_reduce_scatter_raises_for_world_size_greater_than_one():
    comm = _make_communicator(2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.zeros(4, dtype=torch.float16))


def test_all_reduce_on_cpu_falls_back_to_the_base_class(monkeypatch):
    comm = _make_communicator(2)
    sentinel = object()
    monkeypatch.setattr(DeviceCommunicatorBase, "all_reduce", lambda self, x: sentinel)
    assert comm.all_reduce(torch.zeros(2)) is sentinel


def test_all_gather_on_cpu_falls_back_to_the_base_class(monkeypatch):
    comm = _make_communicator(2)
    sentinel = object()
    monkeypatch.setattr(DeviceCommunicatorBase, "all_gather", lambda self, x, dim=-1: sentinel)
    assert comm.all_gather(torch.zeros(2)) is sentinel


@_spyre_required
def test_all_reduce_on_device_uses_the_functional_collective(monkeypatch):
    comm = _make_communicator(2, device=_spyre())
    comm._group_name = "group"
    t = torch.ones(4, dtype=torch.float16, device=_spyre())
    seen = {}

    def fake_all_reduce(t_, reduction, group):
        seen["args"] = (reduction, group)
        return ("ar", t_)

    monkeypatch.setattr(torch.ops._c10d_functional, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda x: ("waited", x))

    out = comm.all_reduce(t)
    assert out == ("waited", ("ar", t))
    assert seen["args"] == ("sum", "group")


def _fake_peer_gather(scale_by_rank: bool = True):
    """Fill each rank's receive buffer with its input scaled by (rank + 1)."""
    calls = []

    def fake(output_list, input_tensor, group=None):
        calls.append((input_tensor, group))
        for rank, buf in enumerate(output_list):
            buf.copy_(input_tensor * (rank + 1) if scale_by_rank else input_tensor)

    return fake, calls


@_spyre_required
def test_all_gather_aligned_shard_gathers_without_padding(monkeypatch):
    comm = _make_communicator(2, device=_spyre())
    t = torch.arange(2 * 128, dtype=torch.float16, device=_spyre()).reshape(2, 128)
    fake, calls = _fake_peer_gather()
    monkeypatch.setattr("spyre_inference.distributed.spyre_communicator.dist.all_gather", fake)

    out = comm.all_gather(t, dim=-1)

    assert calls[0][0].shape == (2, 128), "an aligned shard must reach dist.all_gather unpadded"
    expected = torch.cat([t, t * 2], dim=-1)
    torch.testing.assert_close(out.cpu(), expected.cpu())


@_spyre_required
def test_all_gather_aligned_non_contiguous_input_is_made_contiguous(monkeypatch):
    comm = _make_communicator(2, device=_spyre())
    base = torch.arange(4 * 128, dtype=torch.float16, device=_spyre()).reshape(4, 128)
    t = base[::2]
    assert not t.is_contiguous()
    fake, calls = _fake_peer_gather()
    monkeypatch.setattr("spyre_inference.distributed.spyre_communicator.dist.all_gather", fake)

    out = comm.all_gather(t, dim=-1)

    assert calls[0][0].is_contiguous(), "spyreccl rejects a non-contiguous input"
    expected = torch.cat([t, t * 2], dim=-1)
    torch.testing.assert_close(out.cpu(), expected.cpu())


@_spyre_required
def test_all_gather_unaligned_shard_is_padded_then_stripped(monkeypatch):
    comm = _make_communicator(2, device=_spyre())
    # A 64-aligned parent, sliced to 100 wide, mirrors the logits case the padding exists
    # for; a tensor allocated directly at width 100 has no stick-aligned layout to copy.
    parent = torch.arange(2 * 128, dtype=torch.float16, device=_spyre()).reshape(2, 128) / 100
    t = parent[:, :100]
    padded_width = 100 + (-100) % comm._GATHER_ALIGN
    fake, calls = _fake_peer_gather()
    monkeypatch.setattr("spyre_inference.distributed.spyre_communicator.dist.all_gather", fake)

    out = comm.all_gather(t, dim=-1)

    gathered = calls[0][0]
    assert gathered.shape[-1] == padded_width == 128, "the gather must run on 64-element chunks"
    assert out.shape == (2, 200), "the padding must be stripped before concatenation"
    t_cpu = t.cpu()
    expected = torch.cat([t_cpu, t_cpu * 2], dim=-1)
    torch.testing.assert_close(out.cpu(), expected)


@_spyre_required
def test_all_gather_unaligned_shard_along_dim_zero(monkeypatch):
    comm = _make_communicator(2, device=_spyre())
    parent = torch.arange(128 * 64, dtype=torch.float16, device=_spyre()).reshape(128, 64) / 100
    t = parent[:100]
    fake, calls = _fake_peer_gather()
    monkeypatch.setattr("spyre_inference.distributed.spyre_communicator.dist.all_gather", fake)

    out = comm.all_gather(t, dim=0)

    assert calls[0][0].shape == (128, 64)
    assert out.shape == (200, 64)
    expected = torch.cat([t, t * 2], dim=0)
    torch.testing.assert_close(out.cpu(), expected.cpu())


def test_compiled_all_gather_rejects_a_shard_whose_numel_is_not_64_aligned():
    comm = _make_communicator(2)
    comm._group_name = "group"
    with pytest.raises(ValueError, match="64"):
        comm._all_gather_compiled(torch.zeros(2, 63, dtype=torch.float16), dim=-1)


@pytest.mark.parametrize("shape,dim", [((2, 64), 1), ((2, 64), -1), ((2, 64), 0), ((2, 3, 64), -1)])
def test_compiled_all_gather_folds_ranks_onto_dim(shape, dim, monkeypatch):
    comm = _make_communicator(2)
    comm._group_name = "group"
    input_ = torch.arange(int(torch.tensor(shape).prod()), dtype=torch.float16).reshape(shape)

    def fake_all_gather_into_tensor(x, world_size, group):
        assert group == "group"
        return torch.cat([x + 1000 * r for r in range(world_size)], dim=0)

    monkeypatch.setattr(
        torch.ops._c10d_functional, "all_gather_into_tensor", fake_all_gather_into_tensor
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda x: x)

    out = comm._all_gather_compiled(input_, dim=dim)

    dim %= len(shape)
    expected_shape = (*shape[:dim], 2 * shape[dim], *shape[dim + 1 :])
    assert tuple(out.shape) == expected_shape
    pieces = [input_ + 1000 * r for r in range(2)]
    torch.testing.assert_close(out, torch.cat(pieces, dim=dim))


@_spyre_required
def test_all_gather_dispatches_to_the_compiled_path_while_compiling(monkeypatch):
    comm = _make_communicator(2, device=_spyre())
    comm._group_name = "group"
    t = torch.arange(2 * 64, dtype=torch.float16, device=_spyre()).reshape(2, 64)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    def fake_all_gather_into_tensor(x, world_size, group):
        return torch.cat([x + 1000 * r for r in range(world_size)], dim=0)

    monkeypatch.setattr(
        torch.ops._c10d_functional, "all_gather_into_tensor", fake_all_gather_into_tensor
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda x: x)

    def eager_path(*args, **kwargs):
        raise AssertionError("the compiled path must not fall through to dist.all_gather")

    monkeypatch.setattr(
        "spyre_inference.distributed.spyre_communicator.dist.all_gather", eager_path
    )

    out = comm.all_gather(t, dim=-1)
    torch.testing.assert_close(out.cpu(), torch.cat([t.cpu(), t.cpu() + 1000], dim=-1))


@_spyre_required
def test_all_gather_dispatches_to_the_eager_path_outside_compilation(monkeypatch):
    comm = _make_communicator(2, device=_spyre())
    comm._group_name = "group"
    t = torch.arange(2 * 128, dtype=torch.float16, device=_spyre()).reshape(2, 128)
    fake, calls = _fake_peer_gather()
    monkeypatch.setattr("spyre_inference.distributed.spyre_communicator.dist.all_gather", fake)

    out = comm.all_gather(t, dim=-1)

    assert calls, "outside compilation the list-form dist.all_gather must run"
    expected = torch.cat([t, t * 2], dim=-1)
    torch.testing.assert_close(out.cpu(), expected.cpu())

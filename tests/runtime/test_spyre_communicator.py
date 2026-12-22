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

"""Unit coverage for `SpyreCommunicator`'s host-side branching.

The 2-card probes in `tests/probes/test_spyre_comms_native_probes.py` cover the
collectives end to end; they cannot reach the branches that do not depend on a
peer rank (world_size == 1, the CPU fallback, the eager pad/strip path, the
compiled dim fold, the `reduce_scatter` raise) without a second rank's data.
These tests build the communicator directly, stub `torch.distributed` and the
`_c10d_functional` ops, and run the real tensor plumbing on the card.
"""

from __future__ import annotations

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.distributed.spyre_communicator import SpyreCommunicator

GATHER_ALIGN = SpyreCommunicator._GATHER_ALIGN


def _communicator(world_size: int = 2, group_name: str | None = "tp") -> SpyreCommunicator:
    """A communicator with the distributed init bypassed; peers are faked per test."""
    comm = SpyreCommunicator.__new__(SpyreCommunicator)
    comm.world_size = world_size
    comm.rank = 0
    comm.device = torch.device("cpu")  # not consulted by the collectives under test
    comm.device_group = object()  # never reaches a real dist.* call
    comm.cpu_group = None
    comm.unique_name = "tp"
    comm._group_name = group_name
    return comm


# --- world_size == 1: every collective is the identity -------------------------


def test_all_reduce_world_size_one_returns_input():
    comm = _communicator(world_size=1)
    x = torch.randn(2, 4)
    assert comm.all_reduce(x) is x


def test_all_gather_world_size_one_returns_input():
    comm = _communicator(world_size=1)
    x = torch.randn(2, 4)
    assert comm.all_gather(x, dim=-1) is x


def test_reduce_scatter_world_size_one_returns_input():
    comm = _communicator(world_size=1)
    x = torch.randn(2, 4)
    assert comm.reduce_scatter(x, dim=-1) is x


# --- all_reduce ----------------------------------------------------------------


def test_all_reduce_cpu_input_falls_back_to_base(monkeypatch):
    comm = _communicator(world_size=2)
    calls = []

    def fake_all_reduce(input_, group=None):
        calls.append((input_, group))

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    x = torch.randn(2, 4)
    assert comm.all_reduce(x) is x
    assert calls == [(x, comm.device_group)]


@pytest.mark.skipif(not spyre_available(), reason="Spyre device not available")
def test_all_reduce_device_uses_functional_collective_out_of_place(monkeypatch):
    comm = _communicator(world_size=2, group_name="tp")
    recorded = {}
    fake_out = torch.empty(2, 64, dtype=torch.float16)
    waited = torch.empty(2, 64, dtype=torch.float16)

    def fake_functional_all_reduce(input_, reduce_op, group_name):
        recorded.update(input_=input_, reduce_op=reduce_op, group_name=group_name)
        return fake_out

    monkeypatch.setattr(torch.ops._c10d_functional, "all_reduce", fake_functional_all_reduce)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: waited)

    x = torch.ones(2, 64, dtype=torch.float16, device="spyre")
    result = comm.all_reduce(x)

    assert recorded["input_"] is x
    assert recorded["reduce_op"] == "sum"
    assert recorded["group_name"] == "tp"
    assert result is waited  # wait_tensor's output, not the caller's buffer


# --- all_gather: CPU fallback through the base class ---------------------------


@pytest.mark.parametrize("dim", [-1, 1])
def test_all_gather_cpu_input_falls_back_to_base(monkeypatch, dim):
    comm = _communicator(world_size=2)

    def fake_all_gather_into_tensor(output, input_, group=None):
        assert output.shape[0] == input_.shape[0] * 2
        # dim-0 concatenated ranks: rank r contributes all-i values
        output.view(2, *input_.shape).fill_(0.0)
        output[input_.shape[0] :].fill_(1.0)

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", fake_all_gather_into_tensor)
    x = torch.zeros(2, 4)
    result = comm.all_gather(x, dim=dim)

    assert result.shape == (2, 8)
    assert torch.all(result[:, :4] == 0.0)
    assert torch.all(result[:, 4:] == 1.0)


# --- all_gather: eager device path ---------------------------------------------


@pytest.mark.skipif(not spyre_available(), reason="Spyre device not available")
def test_all_gather_eager_aligned_shard_gathers_list_form(monkeypatch):
    comm = _communicator(world_size=2)

    def fake_all_gather(output_list, input_, group=None):
        assert input_.is_contiguous()
        for i, out in enumerate(output_list):
            out.fill_(float(i))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)

    x = torch.ones(2, GATHER_ALIGN, dtype=torch.float16, device="spyre")
    result = comm.all_gather(x, dim=1).cpu()

    assert result.shape == (2, 2 * GATHER_ALIGN)
    assert torch.all(result[:, :GATHER_ALIGN] == 0.0)
    assert torch.all(result[:, GATHER_ALIGN:] == 1.0)


@pytest.mark.skipif(not spyre_available(), reason="Spyre device not available")
def test_all_gather_eager_aligned_shard_makes_noncontiguous_input_contiguous(monkeypatch):
    comm = _communicator(world_size=2)
    seen = []

    def fake_all_gather(output_list, input_, group=None):
        seen.append(input_.is_contiguous())
        for i, out in enumerate(output_list):
            out.fill_(float(i))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)

    base = torch.ones(2, 2 * GATHER_ALIGN, dtype=torch.float16, device="spyre")
    shard = base[:, :GATHER_ALIGN]
    assert not shard.is_contiguous()

    result = comm.all_gather(shard, dim=1).cpu()

    assert seen == [True]
    assert result.shape == (2, 2 * GATHER_ALIGN)


@pytest.mark.skipif(not spyre_available(), reason="Spyre device not available")
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_all_gather_eager_unaligned_shard_pads_strips_and_cats(monkeypatch, dim):
    comm = _communicator(world_size=2)
    captured = {}

    def fake_all_gather(output_list, input_, group=None):
        captured["padded"] = input_.detach().clone().cpu()
        for i, out in enumerate(output_list):
            assert out.shape == input_.shape
            out.fill_(float(i))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)

    x = torch.arange(2 * 5, dtype=torch.float16, device="spyre").reshape(2, 5)
    dim_pos = dim % x.dim()
    orig = x.shape[dim_pos]
    result = comm.all_gather(x, dim=dim).cpu()

    padded = captured["padded"]
    pad = (-orig) % GATHER_ALIGN
    assert padded.shape[dim_pos] == orig + pad
    # Zero padding at the tail of the padded dim, source values ahead of it.
    narrow_src = x.cpu().narrow(dim_pos, 0, orig)
    assert torch.equal(padded.narrow(dim_pos, 0, orig), narrow_src)
    assert torch.all(padded.narrow(dim_pos, orig, pad) == 0.0)

    # Rank r's contribution occupies its own slice of the gathered dim.
    assert result.shape[dim_pos] == 2 * orig
    assert torch.all(result.narrow(dim_pos, 0, orig) == 0.0)
    assert torch.all(result.narrow(dim_pos, orig, orig) == 1.0)


# --- all_gather: compiled path dispatch and dim fold ---------------------------


@pytest.mark.skipif(not spyre_available(), reason="Spyre device not available")
def test_all_gather_compiled_dispatch_uses_functional_collective(monkeypatch):
    comm = _communicator(world_size=2, group_name="tp")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    gathered = torch.arange(4 * GATHER_ALIGN, dtype=torch.float32).reshape(4, GATHER_ALIGN)
    seen = []

    def fake_all_gather_into_tensor(input_, world_size, group_name):
        seen.append((input_, world_size, group_name))
        return gathered

    monkeypatch.setattr(
        torch.ops._c10d_functional, "all_gather_into_tensor", fake_all_gather_into_tensor
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather",
        lambda *a, **k: pytest.fail("compiled dispatch must not take the eager list path"),
    )

    x = torch.zeros(2, GATHER_ALIGN, dtype=torch.float16, device="spyre")
    result = comm.all_gather(x, dim=1)

    assert seen == [(x, 2, "tp")]
    # dim=1 fold: rank axis moves inside; row r is [rank0 r, rank1 r]
    assert result.shape == (2, 2 * GATHER_ALIGN)
    assert torch.equal(result, gathered.reshape(2, 2, GATHER_ALIGN).movedim(0, 1).reshape(2, -1))
    assert torch.equal(result[0], torch.cat([gathered[0], gathered[2]]))
    assert torch.equal(result[1], torch.cat([gathered[1], gathered[3]]))


@pytest.mark.skipif(not spyre_available(), reason="Spyre device not available")
def test_all_gather_compiling_without_group_name_falls_back_to_eager(monkeypatch):
    comm = _communicator(world_size=2, group_name=None)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    def fake_all_gather(output_list, input_, group=None):
        for i, out in enumerate(output_list):
            out.fill_(float(i))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    monkeypatch.setattr(
        torch.ops._c10d_functional,
        "all_gather_into_tensor",
        lambda *a, **k: pytest.fail("no group name: must not call the functional collective"),
    )

    x = torch.zeros(2, GATHER_ALIGN, dtype=torch.float16, device="spyre")
    result = comm.all_gather(x, dim=1)

    assert torch.all(result[:, :GATHER_ALIGN] == 0.0)
    assert torch.all(result[:, GATHER_ALIGN:] == 1.0)


def test_all_gather_compiled_rejects_unaligned_shard_numel():
    comm = _communicator(world_size=2, group_name="tp")
    x = torch.zeros(3, 5)  # numel 15, not a multiple of 64
    with pytest.raises(ValueError, match="divisible by 64"):
        comm._all_gather_compiled(x, 1)


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_all_gather_compiled_folds_dim0_axis_to_dim(monkeypatch, dim):
    comm = _communicator(world_size=2, group_name="tp")
    gathered = torch.arange(4 * GATHER_ALIGN, dtype=torch.float32).reshape(4, GATHER_ALIGN)

    monkeypatch.setattr(
        torch.ops._c10d_functional, "all_gather_into_tensor", lambda *a, **k: gathered
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t)

    x = torch.zeros(2, GATHER_ALIGN)
    result = comm._all_gather_compiled(x, dim)

    if dim % 2 == 0:
        assert torch.equal(result, gathered)  # movedim(0, 0) is a no-op
    else:
        assert torch.equal(result[0], torch.cat([gathered[0], gathered[2]]))
        assert torch.equal(result[1], torch.cat([gathered[1], gathered[3]]))


# --- reduce_scatter ------------------------------------------------------------


def test_reduce_scatter_world_size_gt_one_raises():
    comm = _communicator(world_size=2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(2, 4), dim=-1)

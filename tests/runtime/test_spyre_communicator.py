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

"""Unit tests for SpyreCommunicator's collective dispatch.

No process group and no second rank: the world_size>1 paths are driven with
monkeypatched collectives, so the argument marshalling, the 64-element
alignment guard and the gather/reshape math are checked without a second card.
The eager device paths move real bytes through a Spyre card and are guarded by
``spyre_available()``. The TP=2 native paths stay in tests/probes.
"""

from __future__ import annotations

import types

import pytest
import torch

from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.distributed.spyre_communicator import SpyreCommunicator

GATHER_ALIGN = 64


def _comm(world_size: int = 2, group_name: str | None = "group0") -> SpyreCommunicator:
    comm = SpyreCommunicator.__new__(SpyreCommunicator)
    comm.world_size = world_size
    comm.device_group = object()
    comm.device = torch.device("cpu")
    comm._group_name = group_name
    return comm


def _fake_functional_collectives(monkeypatch, gathered=None, all_reduce_out=None, wait_out=None):
    calls = {}

    def all_gather_into_tensor(input_, group_size, group_name):
        calls["all_gather"] = (input_, group_size, group_name)
        return gathered

    def all_reduce(input_, op, group_name):
        calls["all_reduce"] = (input_, op, group_name)
        return all_reduce_out

    def wait_tensor(out):
        calls["wait_tensor"] = out
        return wait_out if wait_out is not None else out

    fake = types.SimpleNamespace(
        all_gather_into_tensor=all_gather_into_tensor,
        all_reduce=all_reduce,
        wait_tensor=wait_tensor,
    )
    monkeypatch.setattr(torch.ops, "_c10d_functional", fake)
    return calls


def test_all_reduce_single_rank_returns_input():
    comm = _comm(world_size=1)
    tensor = torch.randn(4, 8)
    assert comm.all_reduce(tensor) is tensor


def test_all_gather_single_rank_returns_input():
    comm = _comm(world_size=1)
    tensor = torch.randn(4, 8)
    assert comm.all_gather(tensor) is tensor


def test_reduce_scatter_single_rank_returns_input():
    comm = _comm(world_size=1)
    tensor = torch.randn(4, 8)
    assert comm.reduce_scatter(tensor) is tensor


def test_reduce_scatter_multi_rank_raises():
    comm = _comm(world_size=2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(4, 8))


def test_all_reduce_cpu_input_falls_back_to_base(monkeypatch):
    comm = _comm(world_size=2)
    tensor = torch.randn(2, 4)
    calls = {}

    def fake_all_reduce(input_, group=None):
        calls["group"] = group
        calls["input"] = input_

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    assert comm.all_reduce(tensor) is tensor
    assert calls["input"] is tensor
    assert calls["group"] is comm.device_group


def test_all_reduce_device_input_uses_functional_collectives(monkeypatch):
    comm = _comm(world_size=2, group_name="group0")
    tensor = torch.empty(2, 4, device="meta", dtype=torch.float16)
    calls = _fake_functional_collectives(
        monkeypatch, all_reduce_out=("ar-out", tensor), wait_out="result"
    )

    assert comm.all_reduce(tensor) == "result"
    assert calls["all_reduce"] == (tensor, "sum", "group0")
    assert calls["wait_tensor"] == ("ar-out", tensor)


def test_all_reduce_device_input_without_group_name_falls_back_to_base(monkeypatch):
    comm = _comm(world_size=2, group_name=None)
    tensor = torch.empty(2, 4, device="meta", dtype=torch.float16)
    calls = {}

    def fake_all_reduce(input_, group=None):
        calls["group"] = group

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    assert comm.all_reduce(tensor) is tensor
    assert calls["group"] is comm.device_group


def test_all_gather_cpu_input_falls_back_to_base(monkeypatch):
    comm = _comm(world_size=2)
    tensor = torch.randn(2, 3, 4)
    calls = {}

    def fake_gather(output_tensor, input_tensor, group=None):
        calls["output_shape"] = output_tensor.shape
        calls["group"] = group
        for rank in range(comm.world_size):
            chunk = output_tensor[rank * input_tensor.shape[0] : (rank + 1) * input_tensor.shape[0]]
            chunk.copy_(input_tensor * (rank + 1))

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", fake_gather)

    out = comm.all_gather(tensor, dim=-1)

    assert calls["output_shape"] == (4, 3, 4)
    assert calls["group"] is comm.device_group
    assert out.shape == (2, 3, 8)
    assert torch.equal(out[..., :4], tensor)
    assert torch.equal(out[..., 4:], tensor * 2)


def _gathered_for(input_, world_size):
    return torch.cat([input_ + rank * 1000 for rank in range(world_size)], dim=0)


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_all_gather_compiled_reshapes_to_requested_dim(monkeypatch, dim):
    comm = _comm(world_size=2, group_name="group0")
    input_ = torch.randn(2, 3, GATHER_ALIGN)
    gathered = _gathered_for(input_, 2)
    calls = _fake_functional_collectives(monkeypatch, gathered=gathered, wait_out=gathered)

    out = comm._all_gather_compiled(input_, dim)

    assert calls["all_gather"] == (input_, 2, "group0")
    dim = dim % input_.dim()
    width = input_.shape[dim]
    assert out.shape[dim] == 2 * width
    assert torch.equal(out.narrow(dim, 0, width), input_)
    assert torch.equal(out.narrow(dim, width, width), input_ + 1000)


def test_all_gather_compiled_rejects_unaligned_shard(monkeypatch):
    comm = _comm(world_size=2, group_name="group0")
    tensor = torch.empty(2, 100, device="meta", dtype=torch.float16)
    assert tensor.numel() % GATHER_ALIGN != 0

    with pytest.raises(ValueError, match="64"):
        comm._all_gather_compiled(tensor, -1)


def test_all_gather_compiled_rejection_happens_before_any_collective(monkeypatch):
    comm = _comm(world_size=2, group_name="group0")
    tensor = torch.empty(2, 100, device="meta", dtype=torch.float16)
    calls = _fake_functional_collectives(monkeypatch, gathered=None, wait_out=None)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    with pytest.raises(ValueError, match="64"):
        comm.all_gather(tensor, dim=-1)

    assert "all_gather" not in calls


def test_all_gather_compiled_is_used_when_compiling(monkeypatch):
    comm = _comm(world_size=2, group_name="group0")
    input_ = torch.empty(2, GATHER_ALIGN, device="meta", dtype=torch.float16)
    gathered = torch.empty(4, GATHER_ALIGN, device="meta", dtype=torch.float16)
    calls = _fake_functional_collectives(monkeypatch, gathered=gathered, wait_out=gathered)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    def eager_all_gather(*args, **kwargs):
        raise AssertionError("eager list-form all_gather must not run while compiling")

    monkeypatch.setattr(torch.distributed, "all_gather", eager_all_gather)

    assert comm.all_gather(input_, dim=-1).shape == (2, 2 * GATHER_ALIGN)
    assert calls["all_gather"][1:] == (2, "group0")


def _fake_eager_all_gather(monkeypatch, comm):
    calls = []

    def fake_all_gather(output_list, input_tensor, group=None):
        calls.append({"shape": input_tensor.shape, "is_contiguous": input_tensor.is_contiguous()})
        for rank, out in enumerate(output_list):
            out.copy_(input_tensor * (rank + 1))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    return calls


@pytest.mark.skipif(not spyre_available(), reason="Spyre device not available")
def test_all_gather_eager_unpadded_roundtrip(monkeypatch):
    comm = _comm(world_size=2, group_name="group0")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    calls = _fake_eager_all_gather(monkeypatch, comm)
    input_ = torch.arange(128, dtype=torch.float16).reshape(2, GATHER_ALIGN).to("spyre")

    out = comm.all_gather(input_, dim=-1)

    assert calls[0]["shape"] == (2, GATHER_ALIGN)
    assert out.shape == (2, 2 * GATHER_ALIGN)
    assert torch.equal(out[:, :GATHER_ALIGN].cpu(), input_.cpu())
    assert torch.equal(out[:, GATHER_ALIGN:].cpu(), input_.cpu() * 2)


@pytest.mark.skipif(not spyre_available(), reason="Spyre device not available")
def test_all_gather_eager_pads_unaligned_shard(monkeypatch):
    comm = _comm(world_size=2, group_name="group0")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    calls = _fake_eager_all_gather(monkeypatch, comm)
    input_ = torch.arange(200, dtype=torch.float16).reshape(2, 100).to("spyre")

    out = comm.all_gather(input_, dim=-1)

    # The shard is padded to a whole 64-element stick before the gather and
    # stripped back afterwards.
    assert calls[0]["shape"] == (2, 128)
    assert out.shape == (2, 200)
    assert torch.equal(out[:, :100].cpu(), input_.cpu())
    assert torch.equal(out[:, 100:].cpu(), input_.cpu() * 2)


@pytest.mark.skipif(not spyre_available(), reason="Spyre device not available")
@pytest.mark.skipif(not spyre_available(), reason="Spyre device not available")
def test_all_gather_eager_makes_non_contiguous_input_contiguous(monkeypatch):
    comm = _comm(world_size=2, group_name="group0")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    calls = _fake_eager_all_gather(monkeypatch, comm)
    base = torch.arange(2 * GATHER_ALIGN, dtype=torch.float16).reshape(GATHER_ALIGN, 2).to("spyre")

    out = comm.all_gather(base.t(), dim=-1)

    assert calls[0]["is_contiguous"]
    assert out.shape == (2, 2 * GATHER_ALIGN)


@pytest.mark.skipif(not spyre_available(), reason="Spyre device not available")
def test_all_gather_eager_is_used_when_compiling_without_group_name(monkeypatch):
    """The compiled route needs a resolved group name; eager covers the rest."""
    comm = _comm(world_size=2, group_name=None)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    calls = _fake_eager_all_gather(monkeypatch, comm)
    input_ = torch.arange(128, dtype=torch.float16).reshape(2, GATHER_ALIGN).to("spyre")

    out = comm.all_gather(input_, dim=-1)

    assert calls, "eager list-form all_gather should run without a group name"
    assert out.shape == (2, 2 * GATHER_ALIGN)

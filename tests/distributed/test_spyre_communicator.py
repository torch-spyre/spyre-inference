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

"""Unit tests for `SpyreCommunicator`.

The collectives run through `torch.ops._c10d_functional` (lowered to device ops
inside a compiled graph) or a list-form `dist.all_gather` eager path that pads
the gathered dim to a 64-element stick multiple, because libspyre_comms rounds
an off-stick tail away and shifts every later rank's data. The fakes below
stand in for the comms calls so the padding, stripping and reshaping logic is
exercised without a 2-rank job; tp_probe.py covers the real device group.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.distributed.spyre_communicator import SpyreCommunicator


def _require_spyre() -> None:
    # Checked at test time, never at import: spyre_available() opens the device
    # and holds it, and the subprocess-engine tests must run on an unopened card.
    if not spyre_available():
        pytest.skip("needs a Spyre device")


class _FakeGroup:
    """A stateless process-group stand-in: any object missing from vLLM's
    `_world.pg_map` takes the stateless branch of the base class, which only
    calls `rank()` and `size()`."""

    def __init__(self, rank: int, size: int) -> None:
        self._rank, self._size = rank, size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def _comm(world_size: int, *, group_name: str | None = None) -> SpyreCommunicator:
    comm = SpyreCommunicator(
        cpu_group=_FakeGroup(0, world_size),
        device=torch.device("cpu"),
        device_group=None,
        unique_name="tp",
        global_ranks=list(range(world_size)),
        global_world_size=world_size,
    )
    if group_name is not None:
        comm._group_name = group_name
    return comm


def test_world_size_one_passes_tensors_through_untouched():
    comm = _comm(1)
    x = torch.randn(4, 64, dtype=torch.float16)
    assert comm.all_reduce(x) is x
    assert comm.all_gather(x) is x
    assert comm.reduce_scatter(x) is x


def test_reduce_scatter_raises_without_a_spyre_implementation():
    comm = _comm(2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(4, 64, dtype=torch.float16))


def test_all_reduce_cpu_tensor_delegates_to_base(monkeypatch):
    comm = _comm(2, group_name="tp")
    seen = []

    def fake_all_reduce(tensor, group=None):
        seen.append((tensor, group))
        tensor.add_(1.0)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    x = torch.zeros(2, 4)
    out = comm.all_reduce(x)
    assert seen == [(x, None)]
    assert torch.equal(out, torch.ones(2, 4))


def test_all_reduce_device_tensor_uses_the_functional_collective(monkeypatch):
    _require_spyre()
    comm = _comm(2, group_name="tp")
    calls = {}

    def fake_all_reduce(input_, reduce_op, group_name):
        calls["args"] = (reduce_op, group_name)
        return torch.full_like(input_, 7.0)

    def fake_wait_tensor(tensor):
        calls["waited"] = True
        return tensor + 1000.0

    monkeypatch.setattr(torch.ops._c10d_functional, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", fake_wait_tensor)
    x = torch.ones(2, 64, dtype=torch.float16, device="spyre")
    out = comm.all_reduce(x)
    assert calls == {"args": ("sum", "tp"), "waited": True}
    assert torch.equal(out.cpu(), torch.full((2, 64), 1007.0, dtype=torch.float16))


def test_all_reduce_device_tensor_without_group_name_falls_back_to_base(monkeypatch):
    _require_spyre()
    comm = _comm(2)
    assert comm._group_name is None

    def fake_all_reduce(tensor, group=None):
        tensor.add_(1.0)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    x = torch.zeros(2, 64, dtype=torch.float16, device="spyre")
    out = comm.all_reduce(x)
    assert torch.equal(out.cpu(), torch.ones(2, 64, dtype=torch.float16))


def test_all_gather_cpu_tensor_uses_base_gather_into_tensor(monkeypatch):
    comm = _comm(2, group_name="tp")

    def fake_all_gather_into_tensor(output, input_, group=None):
        output[: input_.shape[0]].copy_(input_)
        output[input_.shape[0] :].copy_(input_ + 10.0)

    monkeypatch.setattr(dist, "all_gather_into_tensor", fake_all_gather_into_tensor)
    x = torch.full((3, 4), 2.0)
    out = comm.all_gather(x, dim=1)
    # Concat-style gather: ranks land side by side on the gathered dim.
    assert out.shape == (3, 8)
    assert torch.equal(out[:, :4], x)
    assert torch.equal(out[:, 4:], x + 10.0)


@pytest.mark.parametrize("dim", [0, -1])
def test_all_gather_eager_aligned_dim_gathers_without_padding(monkeypatch, dim):
    _require_spyre()
    comm = _comm(2, group_name="tp")
    gathered = []

    def fake_all_gather(output_list, input_, group=None):
        gathered.append(input_)
        for rank, out in enumerate(output_list):
            out.copy_(torch.full_like(out, float(rank + 1)))

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    monkeypatch.setattr(
        torch.nn.functional,
        "pad",
        lambda *a, **k: pytest.fail("aligned all_gather must not pad"),
    )
    x = torch.full((64, 64), 1.0, dtype=torch.float16, device="spyre")
    out = comm.all_gather(x, dim=dim)
    axis = dim % x.dim()
    assert gathered[0].is_contiguous()
    assert out.shape == ((64, 128) if axis == 1 else (128, 64))
    first, second = out.cpu().split(64, dim=axis)
    assert torch.equal(first, torch.ones(64, 64, dtype=torch.float16))
    assert torch.equal(second, torch.full((64, 64), 2.0, dtype=torch.float16))


def test_all_gather_eager_aligned_non_contiguous_input_is_made_contiguous(monkeypatch):
    _require_spyre()
    comm = _comm(2, group_name="tp")
    gathered = []

    def fake_all_gather(output_list, input_, group=None):
        gathered.append(input_)
        for rank, out in enumerate(output_list):
            out.copy_(torch.full_like(out, float(rank + 1)))

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    x = torch.ones(64, 64, dtype=torch.float16, device="spyre").t()
    assert not x.is_contiguous()
    comm.all_gather(x, dim=-1)
    assert gathered[0].is_contiguous()


def test_all_gather_eager_unaligned_dim_pads_gathers_and_strips(monkeypatch):
    _require_spyre()
    comm = _comm(2, group_name="tp")
    gathered = []

    def fake_all_gather(output_list, input_, group=None):
        gathered.append(input_)
        for rank, out in enumerate(output_list):
            out.copy_(torch.full_like(out, float(rank + 1)))

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    x = torch.full((2, 65), 1.0, dtype=torch.float16, device="spyre")
    out = comm.all_gather(x, dim=-1)
    # The shard is padded to a 64-element-stick multiple before the gather,
    # and the padding is stripped afterwards.
    assert gathered[0].shape == (2, 128)
    assert out.shape == (2, 130)
    first, second = out.cpu().split(65, dim=-1)
    assert torch.equal(first, torch.ones(2, 65, dtype=torch.float16))
    assert torch.equal(second, torch.full((2, 65), 2.0, dtype=torch.float16))


def test_all_gather_compiled_rejects_shard_numel_off_stick(monkeypatch):
    _require_spyre()
    comm = _comm(2, group_name="tp")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        torch.ops._c10d_functional,
        "all_gather_into_tensor",
        lambda *a, **k: pytest.fail("the op must not be reached for an unaligned shard"),
    )
    with pytest.raises(ValueError, match="divisible by 64"):
        comm.all_gather(torch.ones(2, 65, dtype=torch.float16, device="spyre"), dim=-1)


@pytest.mark.parametrize(
    ("shape", "dim"),
    [((2, 64), -1), ((2, 64), 1), ((64, 2), 0)],
)
def test_all_gather_compiled_folds_ranks_onto_dim(monkeypatch, shape, dim):
    _require_spyre()
    comm = _comm(2, group_name="tp")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    calls = {}

    def fake_all_gather_into_tensor(input_, group_size, group_name):
        calls["args"] = (group_size, group_name)
        return torch.cat([torch.full_like(input_, 1.0 + rank) for rank in range(group_size)], dim=0)

    monkeypatch.setattr(
        torch.ops._c10d_functional, "all_gather_into_tensor", fake_all_gather_into_tensor
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t)
    x = torch.zeros(shape, dtype=torch.float32, device="spyre")
    out = comm.all_gather(x, dim=dim).cpu()
    assert calls["args"] == (2, "tp")
    axis = dim % x.dim()
    expected = list(shape)
    expected[axis] *= 2
    assert tuple(out.shape) == tuple(expected)
    first, second = out.split(shape[axis], dim=axis)
    assert torch.all(first == 1.0)
    assert torch.all(second == 2.0)


def test_device_group_none_leaves_group_name_unresolved():
    comm = _comm(2)
    assert comm._group_name is None

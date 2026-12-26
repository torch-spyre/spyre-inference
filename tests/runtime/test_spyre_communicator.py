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

"""SpyreCommunicator's collective paths, without launching a multi-card TP run.

The multi-rank behaviour is exercised with a fake ``dist.all_gather`` (this rank
is rank 0; peers are filled with a per-rank constant) and by monkeypatching the
functional collectives, so ordering, alignment and padding are checked exactly.
The tensors under test live on Spyre, where the eager path is expected to run.
"""

import pytest
import torch
import torch.distributed as dist
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.distributed import spyre_communicator
from spyre_inference.distributed.spyre_communicator import SpyreCommunicator

_WORLD_SIZE = 2
_GATHER_ALIGN = SpyreCommunicator._GATHER_ALIGN


class _FakeGroup:
    """Stateless stand-in: vLLM reads rank/size off it, never touches c10d."""

    def __init__(self, rank, world_size):
        self._rank = rank
        self._size = world_size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


def _comm(world_size=_WORLD_SIZE, rank=0, group_name="tp"):
    comm = SpyreCommunicator(
        cpu_group=_FakeGroup(rank, world_size),
        device=torch.device("cpu"),
        device_group=None,
        unique_name="tp",
        global_ranks=list(range(world_size)),
        global_world_size=world_size,
    )
    comm._group_name = group_name
    return comm


def _spyre_input(*shape):
    numel = 1
    for s in shape:
        numel *= s
    return (
        torch.arange(numel, dtype=torch.float16, device="cpu")
        .reshape(shape)
        .to(torch.device("spyre"))
    )


def _to_cpu(t):
    from spyre_inference.custom_ops.utils import convert

    return convert(t, device=torch.device("cpu"))


def _fake_all_gather(record):
    """Rank 0 contributes the passed tensor; peer i is filled with the constant i + 1."""

    def fake(tensor_list, tensor, group=None):
        from spyre_inference.custom_ops.utils import convert

        record.append(
            {
                "shape": tuple(tensor.shape),
                "dtype": tensor.dtype,
                "contiguous": tensor.is_contiguous(),
                "cpu": convert(tensor, device=torch.device("cpu")),
                "group": group,
            }
        )
        for i, t in enumerate(tensor_list):
            if i == 0:
                t.copy_(tensor)
            else:
                t.copy_(torch.full(t.shape, float(i + 1), dtype=t.dtype, device="cpu"))

    return fake


requires_spyre = pytest.mark.skipif(not spyre_available(), reason="needs a Spyre device")


def test_single_rank_all_reduce_returns_input(monkeypatch):
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **k: pytest.fail("dist called"))
    comm = _comm(world_size=1, rank=0)
    x = torch.randn(4, 64, dtype=torch.float16)
    assert comm.all_reduce(x) is x


def test_single_rank_all_gather_returns_input(monkeypatch):
    monkeypatch.setattr(dist, "all_gather", lambda *a, **k: pytest.fail("dist called"))
    comm = _comm(world_size=1, rank=0)
    x = torch.randn(4, 64, dtype=torch.float16)
    assert comm.all_gather(x) is x
    assert comm.all_gather(x, dim=0) is x


def test_single_rank_reduce_scatter_returns_input():
    comm = _comm(world_size=1, rank=0)
    x = torch.randn(4, 64, dtype=torch.float16)
    assert comm.reduce_scatter(x) is x


def test_reduce_scatter_raises_for_multi_rank():
    comm = _comm()
    with pytest.raises(NotImplementedError, match="world_size=2"):
        comm.reduce_scatter(torch.randn(4, 64, dtype=torch.float16))


def test_all_reduce_cpu_tensor_delegates_to_base(monkeypatch):
    sentinel = torch.randn(4, 64, dtype=torch.float16)
    calls = []

    def fake_base(self, input_):
        calls.append(input_)
        return sentinel

    monkeypatch.setattr(spyre_communicator.DeviceCommunicatorBase, "all_reduce", fake_base)
    comm = _comm()
    x = torch.randn(4, 64, dtype=torch.float16)
    assert comm.all_reduce(x) is sentinel
    assert calls == [x]


@requires_spyre
def test_all_reduce_device_tensor_without_group_delegates_to_base(monkeypatch):
    sentinel = torch.randn(4, 64, dtype=torch.float16)
    calls = []

    def fake_base(self, input_):
        calls.append(input_)
        return sentinel

    monkeypatch.setattr(spyre_communicator.DeviceCommunicatorBase, "all_reduce", fake_base)
    comm = _comm(group_name=None)
    x = _spyre_input(4, 64)
    assert comm.all_reduce(x) is sentinel
    assert calls == [x]


@requires_spyre
def test_all_reduce_device_tensor_uses_functional_collective(monkeypatch):
    x = _spyre_input(4, 64)
    seen = {}
    reduce_sentinel = object()
    wait_sentinel = torch.randn(4, 64, dtype=torch.float16)

    def fake_all_reduce(input_, op, group_name):
        seen["all_reduce"] = (input_, op, group_name)
        return reduce_sentinel

    def fake_wait_tensor(out):
        seen["wait_tensor"] = out
        return wait_sentinel

    monkeypatch.setattr(torch.ops._c10d_functional, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", fake_wait_tensor)
    monkeypatch.setattr(
        spyre_communicator.DeviceCommunicatorBase,
        "all_reduce",
        lambda self, input_: pytest.fail("in-place base path taken"),
    )
    comm = _comm()
    assert comm.all_reduce(x) is wait_sentinel
    assert seen["all_reduce"] == (x, "sum", "tp")
    assert seen["wait_tensor"] is reduce_sentinel


def test_all_gather_cpu_tensor_delegates_to_base(monkeypatch):
    sentinel = torch.randn(4, 128, dtype=torch.float16)
    calls = []

    def fake_base(self, input_, dim=-1):
        calls.append((input_, dim))
        return sentinel

    monkeypatch.setattr(spyre_communicator.DeviceCommunicatorBase, "all_gather", fake_base)
    comm = _comm()
    x = torch.randn(4, 64, dtype=torch.float16)
    assert comm.all_gather(x, dim=0) is sentinel
    assert calls == [(x, 0)]


@requires_spyre
def test_all_gather_aligned_last_dim(monkeypatch):
    x = _spyre_input(2, 64)
    record = []
    monkeypatch.setattr(dist, "all_gather", _fake_all_gather(record))
    comm = _comm()
    out = comm.all_gather(x, dim=-1)
    assert record[0]["shape"] == (2, 64)
    assert record[0]["contiguous"]
    expected = torch.cat([_to_cpu(x), torch.full((2, 64), 2.0, dtype=torch.float16)], dim=1)
    torch.testing.assert_close(_to_cpu(out), expected, atol=0, rtol=0)


@requires_spyre
def test_all_gather_unaligned_last_dim_pads_gathers_and_strips(monkeypatch):
    # 65 = one stick past the 64-element comms chunk: the gather must pad the
    # tail, and the result must drop the padding again.
    x = _spyre_input(2, 65)
    record = []
    monkeypatch.setattr(dist, "all_gather", _fake_all_gather(record))
    comm = _comm()
    out = comm.all_gather(x, dim=-1)
    assert record[0]["shape"] == (2, 65 + (-65 % _GATHER_ALIGN))
    assert record[0]["shape"][-1] % _GATHER_ALIGN == 0
    assert record[0]["cpu"][:, 65:].abs().sum().item() == 0.0
    assert _to_cpu(out).shape == (2, 130)
    expected = torch.cat([_to_cpu(x), torch.full((2, 65), 2.0, dtype=torch.float16)], dim=1)
    torch.testing.assert_close(_to_cpu(out), expected, atol=0, rtol=0)


@requires_spyre
def test_all_gather_unaligned_leading_dim_pads_gathers_and_strips(monkeypatch):
    x = _spyre_input(3, 64)
    record = []
    monkeypatch.setattr(dist, "all_gather", _fake_all_gather(record))
    comm = _comm()
    out = comm.all_gather(x, dim=0)
    assert record[0]["shape"] == (_GATHER_ALIGN, 64)
    assert record[0]["cpu"][3:].abs().sum().item() == 0.0
    expected = torch.cat([_to_cpu(x), torch.full((3, 64), 2.0, dtype=torch.float16)], dim=0)
    torch.testing.assert_close(_to_cpu(out), expected, atol=0, rtol=0)


@requires_spyre
def test_all_gather_non_contiguous_input_is_gathered_contiguous(monkeypatch):
    base = _spyre_input(64, 64)
    x = base.t()
    assert not x.is_contiguous()
    record = []
    monkeypatch.setattr(dist, "all_gather", _fake_all_gather(record))
    comm = _comm()
    out = comm.all_gather(x, dim=-1)
    assert record[0]["contiguous"]
    expected = torch.cat([_to_cpu(x), torch.full((64, 64), 2.0, dtype=torch.float16)], dim=1)
    torch.testing.assert_close(_to_cpu(out), expected, atol=0, rtol=0)


@requires_spyre
def test_all_gather_negative_and_positive_dim_agree(monkeypatch):
    x = _spyre_input(2, 64)
    record = []
    monkeypatch.setattr(dist, "all_gather", _fake_all_gather(record))
    comm = _comm()
    a = _to_cpu(comm.all_gather(x, dim=-1))
    b = _to_cpu(comm.all_gather(x, dim=1))
    torch.testing.assert_close(a, b, atol=0, rtol=0)


@requires_spyre
def test_all_gather_compiled_path_matches_eager(monkeypatch):
    x = _spyre_input(2, 64)

    def fake_a2at(input_, world_size, group_name):
        assert group_name == "tp"
        assert world_size == _WORLD_SIZE
        peer = torch.full(input_.shape, 2.0, dtype=input_.dtype, device="cpu").to(input_.device)
        return torch.cat([input_, peer], dim=0)

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(torch.ops._c10d_functional, "all_gather_into_tensor", fake_a2at)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda out: out)
    monkeypatch.setattr(dist, "all_gather", lambda *a, **k: pytest.fail("eager gather taken"))
    comm = _comm()
    out = comm.all_gather(x, dim=-1)
    expected = torch.cat([_to_cpu(x), torch.full((2, 64), 2.0, dtype=torch.float16)], dim=1)
    torch.testing.assert_close(_to_cpu(out), expected, atol=0, rtol=0)


@requires_spyre
def test_all_gather_compiled_rejects_unaligned_numel(monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    comm = _comm()
    x = _spyre_input(3, 20)  # 60 elements, not a multiple of 64
    with pytest.raises(ValueError, match="64"):
        comm.all_gather(x, dim=-1)


@requires_spyre
def test_all_gather_compiling_without_group_uses_eager(monkeypatch):
    x = _spyre_input(2, 65)
    record = []
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(dist, "all_gather", _fake_all_gather(record))
    monkeypatch.setattr(
        torch.ops._c10d_functional,
        "all_gather_into_tensor",
        lambda *a, **k: pytest.fail("compiled path taken"),
    )
    comm = _comm(group_name=None)
    out = comm.all_gather(x, dim=-1)
    assert record, "eager path not taken"
    assert _to_cpu(out).shape == (2, 130)

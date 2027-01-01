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

The TP=2 collective paths are covered on hardware by `tests/probes/`, but the
host-side contract -- the world_size==1 short-circuits, the 64-element padding
`all_gather` applies to unaligned shards and strips afterwards, the numel guard
on the compiled path, and `reduce_scatter`'s refusal -- is pure logic and runs
here with `dist.all_gather` faked. The padding workaround exists because a
short shard faults the card on comms builds without it, so its arithmetic is
pinned down without needing two workers.
"""

import pytest
import torch

from spyre_inference.distributed.spyre_communicator import SpyreCommunicator


class _FakeCpuGroup:
    """A stateless stand-in for the CPU process group (no torch.distributed init)."""

    def __init__(self, rank: int, size: int) -> None:
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def _comm(world_size: int, **kwargs) -> SpyreCommunicator:
    comm = SpyreCommunicator(
        _FakeCpuGroup(0, world_size),
        device_group=None,
        global_ranks=list(range(world_size)),
        global_world_size=world_size,
        **kwargs,
    )
    comm._group_name = "fake_group"
    return comm


def _spyre_or_skip() -> torch.device:
    from spyre_testing_plugin.pytest_plugin import spyre_available

    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


def _fake_all_gather(recorded: dict):
    def fake(output_list, input_tensor, group=None):
        recorded["shapes"] = [tuple(out.shape) for out in output_list]
        recorded["contiguous"] = input_tensor.is_contiguous()
        for i, out in enumerate(output_list):
            out.copy_(input_tensor)
            out.add_(float(i))

    return fake


def test_all_reduce_world_size_1_returns_input():
    comm = _comm(1)
    x = torch.randn(4, 4, dtype=torch.float16)
    assert comm.all_reduce(x) is x


def test_all_gather_world_size_1_returns_input():
    comm = _comm(1)
    x = torch.randn(4, 4, dtype=torch.float16)
    assert comm.all_gather(x) is x


def test_reduce_scatter_world_size_1_returns_input():
    comm = _comm(1)
    x = torch.randn(4, 4, dtype=torch.float16)
    assert comm.reduce_scatter(x) is x


def test_reduce_scatter_raises_for_world_size_2():
    comm = _comm(2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(4, 4, dtype=torch.float16))


def test_group_name_is_none_without_device_group():
    comm = SpyreCommunicator(
        _FakeCpuGroup(0, 2),
        device_group=None,
        global_ranks=[0, 1],
        global_world_size=2,
    )
    assert comm._group_name is None


def test_all_reduce_cpu_input_falls_back_to_base(monkeypatch):
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    sentinel = torch.randn(2, 2, dtype=torch.float16)
    seen = {}

    def fake_base(self, input_):
        seen["input"] = input_
        return sentinel

    monkeypatch.setattr(DeviceCommunicatorBase, "all_reduce", fake_base)
    comm = _comm(2)
    x = torch.randn(2, 2, dtype=torch.float16)
    assert comm.all_reduce(x) is sentinel
    assert seen["input"] is x


def test_all_gather_cpu_input_falls_back_to_base(monkeypatch):
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    sentinel = torch.randn(2, 2, dtype=torch.float16)
    seen = {}

    def fake_base(self, input_, dim=-1):
        seen["input"] = input_
        seen["dim"] = dim
        return sentinel

    monkeypatch.setattr(DeviceCommunicatorBase, "all_gather", fake_base)
    comm = _comm(2)
    x = torch.randn(2, 2, dtype=torch.float16)
    assert comm.all_gather(x, dim=0) is sentinel
    assert seen["input"] is x
    assert seen["dim"] == 0


def test_all_reduce_device_input_uses_functional_collectives(monkeypatch):
    device = _spyre_or_skip()
    calls = []

    def fake_all_reduce(input_, reduction, group_name):
        calls.append((input_, reduction, group_name))
        return "all_reduce_out"

    monkeypatch.setattr(torch.ops._c10d_functional, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        torch.ops._c10d_functional, "wait_tensor", lambda out: ("waited", out)
    )

    comm = _comm(2)
    x = torch.randn(4, 4, dtype=torch.float16, device=device)
    result = comm.all_reduce(x)

    assert calls == [(x, "sum", "fake_group")]
    assert result == ("waited", "all_reduce_out")


def test_all_gather_aligned_shard_gathers_without_padding(monkeypatch):
    device = _spyre_or_skip()
    recorded = {}
    monkeypatch.setattr("torch.distributed.all_gather", _fake_all_gather(recorded))

    comm = _comm(2)
    x = torch.arange(128, dtype=torch.float16).reshape(2, 64).to(device)
    out = comm.all_gather(x, dim=-1)

    assert recorded["shapes"] == [(2, 64), (2, 64)], "an aligned shard must not be padded"
    assert out.shape == (2, 128)
    expected = torch.cat([x.cpu(), x.cpu() + 1], dim=-1)
    torch.testing.assert_close(out.cpu(), expected)


def test_all_gather_unaligned_shard_is_padded_then_stripped(monkeypatch):
    device = _spyre_or_skip()
    recorded = {}
    monkeypatch.setattr("torch.distributed.all_gather", _fake_all_gather(recorded))

    comm = _comm(2)
    # 10 wide: pads to 64, the libspyre_comms chunk size.
    x = torch.arange(20, dtype=torch.float16).reshape(2, 10).to(device)
    out = comm.all_gather(x, dim=-1)

    assert recorded["shapes"] == [(2, 64), (2, 64)], "the wire buffer must be 64-aligned"
    assert out.shape == (2, 20)
    padded = torch.nn.functional.pad(x.cpu(), (0, 54))
    expected = torch.cat([padded[:, :10], padded[:, :10] + 1], dim=-1)
    torch.testing.assert_close(out.cpu(), expected)


def test_all_gather_aligned_but_noncontiguous_input_is_made_contiguous(monkeypatch):
    device = _spyre_or_skip()
    recorded = {}
    monkeypatch.setattr("torch.distributed.all_gather", _fake_all_gather(recorded))

    comm = _comm(2)
    x = torch.arange(128, dtype=torch.float16).reshape(64, 2).to(device).t()
    assert not x.is_contiguous()
    out = comm.all_gather(x, dim=-1)

    assert recorded["contiguous"], "spyreccl rejects a non-contiguous buffer"
    assert out.shape == (2, 128)


def test_all_gather_unaligned_gather_strips_the_pad_per_rank(monkeypatch):
    device = _spyre_or_skip()
    monkeypatch.setattr("torch.distributed.all_gather", _fake_all_gather({}))

    comm = _comm(2)
    # dim=0: the pad spec must land on dim 0, not on the last dim.
    x = torch.arange(20, dtype=torch.float16).reshape(10, 2).to(device)
    out = comm.all_gather(x, dim=0)

    padded = torch.nn.functional.pad(x.cpu(), (0, 0, 0, 54))
    expected = torch.cat([padded[:10], padded[:10] + 1], dim=0)
    assert out.shape == (20, 2)
    torch.testing.assert_close(out.cpu(), expected)


def test_all_gather_compiled_rejects_unaligned_numel(monkeypatch):
    device = _spyre_or_skip()
    comm = _comm(2)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    x = torch.randn(2, 10, dtype=torch.float16, device=device)  # numel 20, not a multiple of 64
    with pytest.raises(ValueError, match="64"):
        comm.all_gather(x, dim=-1)


def test_all_gather_compiled_folds_the_rank_axis_into_dim(monkeypatch):
    comm = _comm(2)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    def fake_all_gather_into_tensor(input_, group_size, group_name):
        assert group_size == 2
        assert group_name == "fake_group"
        # Rank r's shard sits at rows [r * rows : (r + 1) * rows).
        return torch.cat([input_, input_ + 100], dim=0)

    monkeypatch.setattr(
        torch.ops._c10d_functional, "all_gather_into_tensor", fake_all_gather_into_tensor
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda out: out)

    x = torch.arange(64, dtype=torch.float16).reshape(2, 4, 8).to(_spyre_or_skip())
    out = comm.all_gather(x, dim=-1)

    expected = torch.cat([x.cpu(), x.cpu() + 100], dim=-1)
    torch.testing.assert_close(out.cpu(), expected)


def test_all_gather_compiled_dim_zero(monkeypatch):
    comm = _comm(2)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    monkeypatch.setattr(
        torch.ops._c10d_functional,
        "all_gather_into_tensor",
        lambda input_, group_size, group_name: torch.cat([input_, input_ + 100], dim=0),
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda out: out)

    x = torch.arange(64, dtype=torch.float16).reshape(2, 4, 8).to(_spyre_or_skip())
    out = comm.all_gather(x, dim=0)

    torch.testing.assert_close(out.cpu(), torch.cat([x.cpu(), x.cpu() + 100], dim=0))


def test_all_gather_compiling_without_group_name_uses_the_list_path(monkeypatch):
    device = _spyre_or_skip()
    recorded = {}
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr("torch.distributed.all_gather", _fake_all_gather(recorded))

    comm = _comm(2)
    comm._group_name = None
    x = torch.arange(128, dtype=torch.float16).reshape(2, 64).to(device)
    out = comm.all_gather(x, dim=-1)

    assert recorded["shapes"] == [(2, 64), (2, 64)]
    assert out.shape == (2, 128)

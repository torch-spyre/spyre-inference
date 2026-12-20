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

"""Unit tests for ``SpyreCommunicator``: the collectives' fallback and padding
contract, without a process group.

The eager ``all_gather`` pads a shard whose extent along ``dim`` is not a
multiple of 64 to one, on the host, and strips it afterwards; getting either
wrong shifts every rank's data after the short shard (a device fault on comms
build 121). The compiled path refuses an unaligned shard outright rather than
fault the card. ``reduce_scatter`` has no Spyre implementation. All are pinned
here so the e2e TP tests are not the only thing watching them.
"""

import pytest
import torch

from spyre_inference.custom_ops.utils import register as register_spyre_convert
from spyre_inference.distributed.spyre_communicator import SpyreCommunicator

from spyre_testing_plugin.pytest_plugin import spyre_available

register_spyre_convert()

ALIGN = SpyreCommunicator._GATHER_ALIGN


def _comm(world_size: int = 2, group_name: str | None = "group0") -> SpyreCommunicator:
    # Built without __init__: no process group exists in this test.
    comm = SpyreCommunicator.__new__(SpyreCommunicator)
    comm.device = torch.device("cpu")
    comm.cpu_group = None
    comm.device_group = None
    comm.unique_name = "test"
    comm.world_size = world_size
    comm.rank = 0
    comm.ranks = list(range(world_size))
    comm._group_name = group_name
    return comm


def _fake_all_gather(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Replace ``dist.all_gather``; rank r contributes ``input * (r + 1)``."""
    captured: dict = {}

    def fake(output_list, input_, group=None):
        captured["shape"] = tuple(input_.shape)
        captured["contiguous"] = input_.is_contiguous()
        captured["group"] = group
        for rank, out in enumerate(output_list):
            out.copy_(input_ * (rank + 1))

    monkeypatch.setattr(torch.distributed, "all_gather", fake)
    return captured


def _spyre_fp16(*shape: int) -> torch.Tensor:
    flat = torch.arange(1, 1 + int(torch.tensor(shape).prod()), dtype=torch.float16)
    return flat.reshape(shape).to("spyre")


def test_all_reduce_single_rank_returns_input():
    tensor = torch.arange(8, dtype=torch.float16)
    assert _comm(world_size=1).all_reduce(tensor) is tensor


def test_all_reduce_cpu_tensor_falls_back_to_base(monkeypatch: pytest.MonkeyPatch):
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    sentinel = torch.zeros(2, dtype=torch.float16)
    called = []

    def fake_base(self, input_):
        called.append(input_)
        return sentinel

    monkeypatch.setattr(DeviceCommunicatorBase, "all_reduce", fake_base)
    tensor = torch.ones(2, dtype=torch.float16)

    assert _comm().all_reduce(tensor) is sentinel
    assert len(called) == 1 and called[0] is tensor


def test_all_reduce_without_group_name_falls_back_to_base(monkeypatch: pytest.MonkeyPatch):
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    if not spyre_available():
        pytest.skip("needs Spyre")

    sentinel = torch.zeros(2, dtype=torch.float16)
    called = []

    def fake_base(self, input_):
        called.append(input_)
        return sentinel

    monkeypatch.setattr(DeviceCommunicatorBase, "all_reduce", fake_base)
    tensor = torch.ones(2, dtype=torch.float16).to("spyre")

    assert _comm(group_name=None).all_reduce(tensor) is sentinel
    assert len(called) == 1 and called[0] is tensor


def test_all_reduce_uses_the_out_of_place_functional_collective(
    monkeypatch: pytest.MonkeyPatch,
):
    if not spyre_available():
        pytest.skip("needs Spyre")

    calls = []

    def fake_all_reduce(input_, op, group_name):
        calls.append((input_, op, group_name))
        return torch.full_like(input_, 3.0)

    monkeypatch.setattr(torch.ops._c10d_functional, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t + 1)
    tensor = torch.ones(4, dtype=torch.float16).to("spyre")

    out = _comm(group_name="g0").all_reduce(tensor)

    assert torch.equal(out.cpu(), torch.full((4,), 4.0, dtype=torch.float16))
    assert len(calls) == 1
    got, op, group_name = calls[0]
    assert got is tensor and op == "sum" and group_name == "g0"


def test_reduce_scatter_without_world_size_one_raises():
    tensor = torch.ones(4, dtype=torch.float16)

    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        _comm(world_size=2).reduce_scatter(tensor)


def test_reduce_scatter_single_rank_returns_input():
    tensor = torch.arange(8, dtype=torch.float16)
    assert _comm(world_size=1).reduce_scatter(tensor) is tensor


def test_all_gather_single_rank_returns_input():
    tensor = torch.arange(8, dtype=torch.float16)
    assert _comm(world_size=1).all_gather(tensor) is tensor


def test_all_gather_cpu_tensor_falls_back_to_base(monkeypatch: pytest.MonkeyPatch):
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    sentinel = torch.zeros(2, 4, dtype=torch.float16)
    called = []

    def fake_base(self, input_, dim=-1):
        called.append((input_, dim))
        return sentinel

    monkeypatch.setattr(DeviceCommunicatorBase, "all_gather", fake_base)
    tensor = torch.ones(2, 4, dtype=torch.float16)

    assert _comm().all_gather(tensor, dim=0) is sentinel
    assert len(called) == 1
    got, dim = called[0]
    assert got is tensor and dim == 0


def test_all_gather_dispatches_to_the_compiled_path_while_compiling(
    monkeypatch: pytest.MonkeyPatch,
):
    if not spyre_available():
        pytest.skip("needs Spyre")

    sentinel = torch.zeros(2, 4, dtype=torch.float16)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        SpyreCommunicator, "_all_gather_compiled", lambda self, input_, dim: sentinel
    )
    tensor = torch.ones(2, 4, dtype=torch.float16).to("spyre")

    assert _comm().all_gather(tensor, dim=-1) is sentinel


def test_all_gather_cpu_tensor_falls_back_even_while_compiling(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    sentinel = torch.zeros(2, 4, dtype=torch.float16)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        DeviceCommunicatorBase, "all_gather", lambda self, input_, dim=-1: sentinel
    )

    assert _comm().all_gather(torch.ones(2, 4, dtype=torch.float16)) is sentinel


@pytest.mark.parametrize("dim", [-1, 1])
def test_all_gather_eager_pads_to_a_stick_and_strips_it(
    monkeypatch: pytest.MonkeyPatch, dim: int
):
    if not spyre_available():
        pytest.skip("needs Spyre")

    captured = _fake_all_gather(monkeypatch)
    tensor = _spyre_fp16(2, 30)

    out = _comm(group_name="g0").all_gather(tensor, dim=dim)

    dim = dim % tensor.dim()
    assert captured["shape"][dim] == ALIGN
    assert captured["contiguous"]
    expected = torch.cat([tensor.cpu(), tensor.cpu() * 2], dim=dim)
    torch.testing.assert_close(out.cpu(), expected)


def test_all_gather_eager_pads_the_gathered_dim_of_a_3d_shard(
    monkeypatch: pytest.MonkeyPatch,
):
    if not spyre_available():
        pytest.skip("needs Spyre")

    captured = _fake_all_gather(monkeypatch)
    tensor = _spyre_fp16(2, 30, 4)

    out = _comm(group_name="g0").all_gather(tensor, dim=1)

    assert captured["shape"] == (2, ALIGN, 4)
    expected = torch.cat([tensor.cpu(), tensor.cpu() * 2], dim=1)
    assert out.shape == (2, 60, 4)
    torch.testing.assert_close(out.cpu(), expected)


def test_all_gather_eager_aligned_width_is_gathered_unpadded(
    monkeypatch: pytest.MonkeyPatch,
):
    if not spyre_available():
        pytest.skip("needs Spyre")

    captured = _fake_all_gather(monkeypatch)
    tensor = _spyre_fp16(2, ALIGN)

    out = _comm(group_name="g0").all_gather(tensor, dim=-1)

    assert captured["shape"] == (2, ALIGN)
    expected = torch.cat([tensor.cpu(), tensor.cpu() * 2], dim=-1)
    torch.testing.assert_close(out.cpu(), expected)


def test_all_gather_eager_gathers_along_dim_zero(monkeypatch: pytest.MonkeyPatch):
    if not spyre_available():
        pytest.skip("needs Spyre")

    captured = _fake_all_gather(monkeypatch)
    tensor = _spyre_fp16(30, 4)

    out = _comm(group_name="g0").all_gather(tensor, dim=0)

    assert captured["shape"] == (ALIGN, 4)
    expected = torch.cat([tensor.cpu(), tensor.cpu() * 2], dim=0)
    assert out.shape == (60, 4)
    torch.testing.assert_close(out.cpu(), expected)


def test_all_gather_eager_noncontiguous_input_is_gathered_contiguous(
    monkeypatch: pytest.MonkeyPatch,
):
    if not spyre_available():
        pytest.skip("needs Spyre")

    base = _spyre_fp16(2, ALIGN * 2)
    # A last-dim slice of a contiguous shard is what the logits unpad hands the
    # gather; spyreccl rejects a non-contiguous input.
    tensor = base[:, :ALIGN]
    if tensor.is_contiguous():
        pytest.skip("the device reported the slice contiguous; nothing to contiguize")

    captured = _fake_all_gather(monkeypatch)
    out = _comm(group_name="g0").all_gather(tensor, dim=-1)

    assert captured["contiguous"]
    expected = torch.cat([tensor.cpu(), tensor.cpu() * 2], dim=-1)
    torch.testing.assert_close(out.cpu(), expected)


def test_compiled_all_gather_refuses_an_unaligned_shard():
    tensor = torch.zeros(2, 30, dtype=torch.float16)

    with pytest.raises(ValueError, match="64"):
        _comm()._all_gather_compiled(tensor, dim=-1)


def _fake_gather(monkeypatch: pytest.MonkeyPatch) -> dict:
    captured: dict = {}

    def fake_all_gather_into_tensor(input_, world_size, group_name):
        captured["input"] = input_
        captured["world_size"] = world_size
        captured["group_name"] = group_name
        return torch.arange(world_size * input_.numel(), dtype=torch.float32)

    monkeypatch.setattr(
        torch.ops._c10d_functional, "all_gather_into_tensor", fake_all_gather_into_tensor
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t)
    return captured


def test_compiled_all_gather_folds_the_rank_axis_onto_the_last_dim(
    monkeypatch: pytest.MonkeyPatch,
):
    captured = _fake_gather(monkeypatch)
    tensor = torch.zeros(2, 32, dtype=torch.float16)

    out = _comm(world_size=2, group_name="g0")._all_gather_compiled(tensor, dim=-1)

    assert captured["input"] is tensor
    assert captured["world_size"] == 2
    assert captured["group_name"] == "g0"
    flat = torch.arange(128, dtype=torch.float32)
    expected = torch.stack(
        [
            torch.cat([flat[:32], flat[64:96]]),
            torch.cat([flat[32:64], flat[96:]]),
        ]
    )
    torch.testing.assert_close(out, expected)


def test_compiled_all_gather_keeps_the_rank_axis_on_dim_zero(
    monkeypatch: pytest.MonkeyPatch,
):
    _fake_gather(monkeypatch)
    tensor = torch.zeros(2, 32, dtype=torch.float16)

    out = _comm(world_size=2, group_name="g0")._all_gather_compiled(tensor, dim=0)

    expected = torch.arange(128, dtype=torch.float32).reshape(4, 32)
    torch.testing.assert_close(out, expected)


def test_compiled_all_gather_folds_the_rank_axis_onto_a_middle_dim(
    monkeypatch: pytest.MonkeyPatch,
):
    _fake_gather(monkeypatch)
    tensor = torch.zeros(2, 32, 4, dtype=torch.float16)

    out = _comm(world_size=2, group_name="g0")._all_gather_compiled(tensor, dim=1)

    flat = torch.arange(512, dtype=torch.float32)
    expected = torch.stack(
        [
            torch.cat([flat[:128].reshape(32, 4), flat[256:384].reshape(32, 4)]),
            torch.cat([flat[128:256].reshape(32, 4), flat[384:].reshape(32, 4)]),
        ]
    )
    torch.testing.assert_close(out, expected)

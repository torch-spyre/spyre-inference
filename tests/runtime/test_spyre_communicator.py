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

"""Unit tests for ``SpyreCommunicator``'s host-side collective logic.

The on-card comms path is probed by tests/probes; these tests pin the logic that
surrounds the comms calls (short-circuits, 64-element padding, reshape math, loud
failures) with a stubbed ``torch.distributed.all_gather`` and stubbed functional
collectives, so no process group is needed. The padding math is what the logits
path depends on: getting the pad spec wrong silently corrupts the gathered rows.
"""

import pytest
import torch
import torch.distributed as dist
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)

from spyre_inference.distributed.spyre_communicator import SpyreCommunicator


def _comm(world_size: int, group_name: str | None = None) -> SpyreCommunicator:
    comm = object.__new__(SpyreCommunicator)
    comm.world_size = world_size
    comm.device_group = None
    comm._group_name = group_name
    return comm


def _rank_filled_all_gather(captured: dict):
    """Fake ``dist.all_gather``: every rank contributes its own constant."""

    def fake(output_list, input_, group=None):
        captured["input"] = input_
        for rank, out in enumerate(output_list):
            out.copy_(torch.full_like(out, float(rank + 1)))

    return fake


def test_all_reduce_single_rank_returns_input_unchanged():
    comm = _comm(1)
    x = torch.randn(4, 64, dtype=torch.float16)
    assert comm.all_reduce(x) is x


def test_all_reduce_cpu_input_delegates_to_base(monkeypatch):
    sentinel = object()
    calls = []

    def fake_all_reduce(self, input_):
        calls.append(input_)
        return sentinel

    monkeypatch.setattr(DeviceCommunicatorBase, "all_reduce", fake_all_reduce)
    comm = _comm(2)
    x = torch.randn(2, 64, dtype=torch.float16)
    assert comm.all_reduce(x) is sentinel
    assert calls == [x]


def test_all_reduce_uses_out_of_place_functional_op(monkeypatch):
    if not spyre_available():
        pytest.skip("needs a Spyre device")
    monkeypatch.setattr(
        DeviceCommunicatorBase,
        "all_reduce",
        lambda *a, **k: pytest.fail("base all_reduce must not run on device input"),
    )
    captured = {}

    def fake_all_reduce(input_, reduce_op, group_name):
        captured["op"] = reduce_op
        captured["group"] = group_name
        return "reduced"

    ns = torch.ops._c10d_functional
    monkeypatch.setattr(ns, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(ns, "wait_tensor", lambda t: ("waited", t))

    comm = _comm(2, group_name="rank0")
    x = torch.randn(2, 64, dtype=torch.float16, device="spyre")
    assert comm.all_reduce(x) == ("waited", "reduced")
    assert captured == {"op": "sum", "group": "rank0"}


def test_all_gather_single_rank_returns_input_unchanged():
    comm = _comm(1)
    x = torch.randn(4, 64, dtype=torch.float16)
    assert comm.all_gather(x) is x


def test_all_gather_cpu_input_delegates_to_base(monkeypatch):
    sentinel = object()
    calls = []

    def fake_all_gather(self, input_, dim=-1):
        calls.append((input_, dim))
        return sentinel

    monkeypatch.setattr(DeviceCommunicatorBase, "all_gather", fake_all_gather)
    comm = _comm(2)
    x = torch.randn(2, 64, dtype=torch.float16)
    assert comm.all_gather(x, dim=-1) is sentinel
    assert calls == [(x, -1)]


def _fake_functional_gather(monkeypatch):
    """Fake the functional all_gather: flat concat of each rank's copy of the input."""

    ns = torch.ops._c10d_functional

    def fake_all_gather_into_tensor(input_, world_size, group_name):
        return torch.cat([input_.reshape(-1)] * world_size)

    monkeypatch.setattr(ns, "all_gather_into_tensor", fake_all_gather_into_tensor)
    monkeypatch.setattr(ns, "wait_tensor", lambda t: t)


@pytest.mark.parametrize("dim", [-1, 1])
def test_all_gather_compiled_last_dim(monkeypatch, dim):
    _fake_functional_gather(monkeypatch)
    comm = _comm(2, group_name="rank0")
    x = torch.randn(2, 32, dtype=torch.float16)  # numel 64
    out = comm._all_gather_compiled(x, dim)
    torch.testing.assert_close(out, torch.cat([x, x], dim=1))


def test_all_gather_compiled_first_dim(monkeypatch):
    _fake_functional_gather(monkeypatch)
    comm = _comm(2, group_name="rank0")
    x = torch.randn(64, 4, dtype=torch.float16)  # numel 256
    out = comm._all_gather_compiled(x, 0)
    torch.testing.assert_close(out, torch.cat([x, x], dim=0))


def test_all_gather_compiled_middle_dim_of_3d(monkeypatch):
    _fake_functional_gather(monkeypatch)
    comm = _comm(2, group_name="rank0")
    x = torch.randn(2, 8, 4, dtype=torch.float16)  # numel 64
    out = comm._all_gather_compiled(x, 1)
    torch.testing.assert_close(out, torch.cat([x, x], dim=1))


def test_all_gather_compiled_rejects_unaligned_shard():
    comm = _comm(2, group_name="rank0")
    x = torch.randn(2, 30, dtype=torch.float16)  # numel 60, not a multiple of 64
    with pytest.raises(ValueError, match="64"):
        comm._all_gather_compiled(x, -1)


@pytest.mark.parametrize("contiguous", [True, False], ids=["contiguous", "column_slice"])
def test_all_gather_eager_aligned_width_concatenates(monkeypatch, contiguous):
    if not spyre_available():
        pytest.skip("needs a Spyre device")
    captured = {}
    monkeypatch.setattr(dist, "all_gather", _rank_filled_all_gather(captured))

    comm = _comm(2)
    x = torch.randn(2, 64, dtype=torch.float16, device="spyre")
    if not contiguous:
        x = torch.randn(2, 128, dtype=torch.float16, device="spyre")[:, :64]
    out = comm.all_gather(x, dim=-1)

    assert captured["input"].is_contiguous()
    assert out.shape == (2, 128)
    assert out.device.type == "spyre"
    back = out.float().cpu()
    torch.testing.assert_close(back[:, :64], torch.ones(2, 64))
    torch.testing.assert_close(back[:, 64:], torch.full((2, 64), 2.0))


def test_all_gather_eager_pads_unaligned_width_on_cpu(monkeypatch):
    if not spyre_available():
        pytest.skip("needs a Spyre device")
    from spyre_inference.custom_ops import register_all

    register_all()
    captured = {}
    monkeypatch.setattr(dist, "all_gather", _rank_filled_all_gather(captured))

    comm = _comm(2)
    x = torch.randn(2, 3, dtype=torch.float16, device="spyre")
    out = comm.all_gather(x, dim=-1)

    padded = captured["input"]
    assert padded.shape == (2, 64)
    assert padded.dtype == torch.float16
    assert torch.count_nonzero(padded.float().cpu()[:, 3:]).item() == 0
    assert out.shape == (2, 6)
    assert out.device.type == "spyre"
    back = out.float().cpu()
    torch.testing.assert_close(back, torch.tensor([[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]] * 2))


def test_all_gather_eager_pads_gathered_dim_when_not_last(monkeypatch):
    if not spyre_available():
        pytest.skip("needs a Spyre device")
    from spyre_inference.custom_ops import register_all

    register_all()
    captured = {}
    monkeypatch.setattr(dist, "all_gather", _rank_filled_all_gather(captured))

    comm = _comm(2)
    x = torch.randn(3, 4, dtype=torch.float16, device="spyre")
    out = comm.all_gather(x, dim=0)

    padded = captured["input"]
    assert padded.shape == (64, 4)
    assert torch.count_nonzero(padded.float().cpu()[3:]).item() == 0
    assert out.shape == (6, 4)
    back = out.float().cpu()
    torch.testing.assert_close(back[:3], torch.ones(3, 4))
    torch.testing.assert_close(back[3:], torch.full((3, 4), 2.0))


def test_reduce_scatter_single_rank_returns_input_unchanged():
    comm = _comm(1)
    x = torch.randn(4, 64, dtype=torch.float16)
    assert comm.reduce_scatter(x) is x


def test_reduce_scatter_multi_rank_raises_loudly():
    comm = _comm(2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(4, 64, dtype=torch.float16))

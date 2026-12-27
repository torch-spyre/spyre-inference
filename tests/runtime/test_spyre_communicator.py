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

"""Host-side checks for `SpyreCommunicator`: the eager all_gather padding
(libspyre_comms faults on a tail shorter than a stick, so it must not be
dropped), the out-of-place functional all_reduce, and the compiled path's
rank folding. The 2-card distributed probes cover the wire; no card needed here."""

from types import SimpleNamespace

import pytest
import torch


def make_comm(world_size=2, rank=0, device_group=None):
    from spyre_inference.distributed.spyre_communicator import SpyreCommunicator

    class FakeGroup:
        def rank(self):
            return rank

        def size(self):
            return world_size

    return SpyreCommunicator(
        FakeGroup(),
        device=torch.device("cpu"),
        device_group=device_group,
        unique_name="test",
        global_ranks=list(range(world_size)),
        global_world_size=world_size,
    )


def report_device(monkeypatch, tensor, device):
    real = torch.Tensor.device
    monkeypatch.setattr(
        torch.Tensor,
        "device",
        property(lambda self: device if self is tensor else real.__get__(self)),
    )


def identity_convert(calls):
    def fake_convert(tensor, device=None, dtype=None, **kwargs):
        calls.append(device)
        return tensor

    return fake_convert


def test_all_reduce_world_size_one_returns_input():
    comm = make_comm(world_size=1)
    t = torch.randn(4, 4)
    assert comm.all_reduce(t) is t


def test_all_reduce_cpu_input_uses_in_place_fallback(monkeypatch):
    comm = make_comm(world_size=2)
    seen = []
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda t, group=None: seen.append((t, group))
    )
    t = torch.randn(4, 4)
    assert comm.all_reduce(t) is t
    assert seen == [(t, None)]


def test_all_reduce_device_input_is_out_of_place(monkeypatch):
    comm = make_comm(world_size=2)
    comm._group_name = "0"
    t = torch.randn(4, 4)
    report_device(monkeypatch, t, torch.device("spyre", 0))
    calls = []
    fake_ops = SimpleNamespace(
        all_reduce=lambda tensor, op, group: calls.append(("all_reduce", op, group)) or tensor * 2,
        wait_tensor=lambda tensor: calls.append(("wait",)) or tensor + 1,
    )
    monkeypatch.setattr(torch.ops, "_c10d_functional", fake_ops)

    out = comm.all_reduce(t)

    assert calls == [("all_reduce", "sum", "0"), ("wait",)]
    assert torch.equal(out, t * 2 + 1)
    assert not torch.equal(out, t)


def test_reduce_scatter_world_size_one_returns_input():
    comm = make_comm(world_size=1)
    t = torch.randn(4, 4)
    assert comm.reduce_scatter(t) is t


def test_reduce_scatter_raises_for_world_size_two():
    comm = make_comm(world_size=2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(4, 4))


def test_all_gather_world_size_one_returns_input():
    comm = make_comm(world_size=1)
    t = torch.randn(2, 7)
    assert comm.all_gather(t, dim=-1) is t


def test_all_gather_cpu_input_falls_back_to_list_form(monkeypatch):
    comm = make_comm(world_size=2)
    t = torch.arange(6, dtype=torch.float16).reshape(2, 3)

    def fake_all_gather_into_tensor(output_tensor, input_, group=None):
        for r in range(2):
            output_tensor[r * input_.shape[0] : (r + 1) * input_.shape[0]] = input_

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", fake_all_gather_into_tensor)
    out = comm.all_gather(t, dim=1)
    assert torch.equal(out, t.repeat(1, 2))


def test_all_gather_aligned_contiguous_skips_padding(monkeypatch):
    from spyre_inference.distributed import spyre_communicator

    comm = make_comm(world_size=2)
    t = torch.randn(2, 64)
    report_device(monkeypatch, t, torch.device("spyre", 0))
    monkeypatch.setattr(spyre_communicator, "convert", identity_convert([]))
    seen = []

    def fake_all_gather(output_list, input_, group=None):
        seen.append(input_)
        for i, out in enumerate(output_list):
            out.fill_(float(i + 1))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    out = comm.all_gather(t, dim=-1)

    assert seen[0] is t
    expected = torch.cat([torch.ones(2, 64), torch.full((2, 64), 2.0)], dim=1)
    assert torch.equal(out, expected)


def test_all_gather_aligned_non_contiguous_is_made_contiguous(monkeypatch):
    from spyre_inference.distributed import spyre_communicator

    comm = make_comm(world_size=2)
    base = torch.randn(2, 128)
    t = base[:, ::2]
    assert t.shape == (2, 64)
    assert not t.is_contiguous()
    report_device(monkeypatch, t, torch.device("spyre", 0))
    monkeypatch.setattr(spyre_communicator, "convert", identity_convert([]))
    seen = []

    def fake_all_gather(output_list, input_, group=None):
        seen.append(input_)
        for i, out in enumerate(output_list):
            out.copy_(input_)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    comm.all_gather(t, dim=-1)

    assert seen[0].is_contiguous()
    assert torch.equal(seen[0], t)


def test_all_gather_unaligned_pads_on_cpu_and_strips(monkeypatch):
    from spyre_inference.distributed import spyre_communicator

    comm = make_comm(world_size=2)
    t = torch.randn(2, 7)
    report_device(monkeypatch, t, torch.device("spyre", 0))
    convert_devices = []
    monkeypatch.setattr(spyre_communicator, "convert", identity_convert(convert_devices))
    seen = []

    def fake_all_gather(output_list, input_, group=None):
        seen.append(input_.clone())
        for i, out in enumerate(output_list):
            out.fill_(float(i + 1))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    out = comm.all_gather(t, dim=-1)

    # libspyre_comms moves 64-element chunks, so the shard must reach the
    # wire padded to a multiple of 64, zero-filled, then be stripped back.
    assert seen[0].shape == (2, 64)
    assert torch.equal(seen[0][:, :7], t)
    assert torch.all(seen[0][:, 7:] == 0)
    assert out.shape == (2, 14)
    assert torch.all(out[:, :7] == 1)
    assert torch.all(out[:, 7:] == 2)
    # The pad must happen on the host: on device the tail starts mid-stick,
    # which the layout pass cannot express.
    assert convert_devices[0] == "cpu"


def test_all_gather_unaligned_pads_dim_zero(monkeypatch):
    from spyre_inference.distributed import spyre_communicator

    comm = make_comm(world_size=2)
    t = torch.randn(7, 4)
    report_device(monkeypatch, t, torch.device("spyre", 0))
    monkeypatch.setattr(spyre_communicator, "convert", identity_convert([]))
    seen = []

    def fake_all_gather(output_list, input_, group=None):
        seen.append(input_.clone())
        for i, out in enumerate(output_list):
            out.fill_(float(i + 1))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    out = comm.all_gather(t, dim=0)

    assert seen[0].shape == (64, 4)
    assert torch.equal(seen[0][:7], t)
    assert torch.all(seen[0][7:] == 0)
    assert out.shape == (14, 4)
    assert torch.all(out[:7] == 1)
    assert torch.all(out[7:] == 2)


def test_all_gather_negative_dim_is_normalized(monkeypatch):
    from spyre_inference.distributed import spyre_communicator

    comm = make_comm(world_size=2)
    t = torch.randn(2, 7)
    report_device(monkeypatch, t, torch.device("spyre", 0))
    monkeypatch.setattr(spyre_communicator, "convert", identity_convert([]))

    def fake_all_gather(output_list, input_, group=None):
        for i, out in enumerate(output_list):
            out.fill_(float(i + 1))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    out = comm.all_gather(t, dim=-1)
    assert out.shape == (2, 14)


def _fake_compiled_ops(monkeypatch, gathered):
    fake_ops = SimpleNamespace(
        all_gather_into_tensor=lambda input_, world_size, group: gathered,
        wait_tensor=lambda tensor: tensor,
    )
    monkeypatch.setattr(torch.ops, "_c10d_functional", fake_ops)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    def _fail(*args, **kwargs):
        raise AssertionError("eager dist.all_gather must not run under compile")

    monkeypatch.setattr(torch.distributed, "all_gather", _fail)


@pytest.mark.parametrize("dim", [1, -1])
def test_all_gather_compiled_blocks_ranks_on_last_dim(monkeypatch, dim):
    comm = make_comm(world_size=2)
    comm._group_name = "0"
    t = torch.zeros(4, 32)
    report_device(monkeypatch, t, torch.device("spyre", 0))
    gathered = torch.cat([torch.ones(4, 32), torch.full((4, 32), 2.0)], dim=0)
    _fake_compiled_ops(monkeypatch, gathered)

    out = comm.all_gather(t, dim=dim)

    assert out.shape == (4, 64)
    assert torch.all(out[:, :32] == 1)
    assert torch.all(out[:, 32:] == 2)


@pytest.mark.parametrize("dim", [0, -2])
def test_all_gather_compiled_blocks_ranks_on_first_dim(monkeypatch, dim):
    comm = make_comm(world_size=2)
    comm._group_name = "0"
    t = torch.zeros(64, 4)
    report_device(monkeypatch, t, torch.device("spyre", 0))
    gathered = torch.cat([torch.ones(64, 4), torch.full((64, 4), 2.0)], dim=0)
    _fake_compiled_ops(monkeypatch, gathered)

    out = comm.all_gather(t, dim=dim)

    assert torch.equal(out, gathered)


def test_all_gather_compiled_rejects_unaligned_shard(monkeypatch):
    comm = make_comm(world_size=2)
    comm._group_name = "0"
    t = torch.zeros(3, 5)  # numel 15, not divisible by 64
    report_device(monkeypatch, t, torch.device("spyre", 0))
    _fake_compiled_ops(monkeypatch, torch.zeros(6, 5))

    with pytest.raises(ValueError, match="divisible by 64"):
        comm.all_gather(t, dim=-1)


def test_group_name_is_resolved_from_device_group(monkeypatch):
    import torch.distributed._functional_collectives as functional_collectives

    monkeypatch.setattr(functional_collectives, "_resolve_group_name", lambda group: "wg:0")
    comm = make_comm(world_size=2, device_group=object())
    assert comm._group_name == "wg:0"


def test_group_name_is_none_without_device_group():
    comm = make_comm(world_size=2)
    assert comm._group_name is None

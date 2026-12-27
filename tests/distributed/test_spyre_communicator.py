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

"""Unit tests for SpyreCommunicator (spyre_inference.distributed.spyre_communicator).

The TP=2 collective paths are exercised with a real TP=1 gloo group (for
construction and the world_size==1 short-circuits) whose instance attributes are
patched to look like TP=2, and a deterministic fake for ``dist.all_gather`` that
stands in for the peer rank. No subprocess, no second rank: the padding,
stripping and concatenation math is what these tests pin down, on real Spyre
tensors where the eager path round-trips through the host.

Real TP=2 collective correctness on hardware lives in
`tests/e2e/test_distributed_tp2.py` and `tests/probes/test_spyre_comms_native_probes.py`.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from spyre_testing_plugin.pytest_plugin import spyre_available


@pytest.fixture
def comm(tp_group):
    from spyre_inference.distributed.spyre_communicator import SpyreCommunicator

    return SpyreCommunicator(
        tp_group.cpu_group, device=torch.device("cpu"), device_group=None
    )


@pytest.fixture
def tp2_comm(comm, monkeypatch):
    """The TP=1 communicator, patched to look like one rank of a TP=2 world."""
    monkeypatch.setattr(comm, "world_size", 2)
    monkeypatch.setattr(comm, "_group_name", "0")
    return comm


@pytest.fixture
def fake_peer(monkeypatch):
    """Stand-in for the peer rank in ``dist.all_gather``.

    Rank 0 (us) contributes its input; rank 1 contributes a tensor filled with
    7.0. Records the collective's input so the padding applied before the
    transfer can be asserted.
    """
    captured = {}

    def fake_all_gather(output_list, input_, group=None):
        captured["input_shape"] = tuple(input_.shape)
        captured["input_is_contiguous"] = input_.is_contiguous()
        captured["group"] = group
        output_list[0].copy_(input_)
        for out in output_list[1:]:
            out.fill_(7.0)

    monkeypatch.setattr(
        "spyre_inference.distributed.spyre_communicator.dist.all_gather",
        fake_all_gather,
    )
    return captured


def _spyre_ok():
    if not spyre_available():
        pytest.skip("Spyre device not available")


def test_constructor_resolves_group_name_when_device_group_given(tp_group):
    from spyre_inference.distributed.spyre_communicator import SpyreCommunicator

    comm = SpyreCommunicator(tp_group.cpu_group, device=torch.device("cpu"), device_group=tp_group.cpu_group)
    assert comm._group_name is not None


def test_constructor_leaves_group_name_none_without_device_group(comm):
    assert comm._group_name is None


def test_all_reduce_world_size_one_is_identity(comm):
    x = torch.randn(4, 4, dtype=torch.float16)
    assert comm.all_reduce(x) is x


def test_all_reduce_cpu_tensor_uses_the_inplace_base_path(tp2_comm, monkeypatch):
    recorded = {}

    def fake_dist_all_reduce(input_, group=None):
        recorded["group"] = group
        input_.fill_(1.0)

    monkeypatch.setattr(
        "spyre_inference.distributed.spyre_communicator.dist.all_reduce",
        fake_dist_all_reduce,
    )
    x = torch.zeros(2, 4, dtype=torch.float16)
    out = tp2_comm.all_reduce(x)
    assert recorded["group"] is tp2_comm.device_group
    assert out.data_ptr() == x.data_ptr()
    assert torch.all(x == 1.0)


def test_all_reduce_spyre_tensor_uses_c10d_functional(tp2_comm, monkeypatch):
    _spyre_ok()
    seen = {}
    sentinel = object()

    def fake_all_reduce(input_, reduce_op, group_name):
        seen["input"] = input_
        seen["reduce_op"] = reduce_op
        seen["group_name"] = group_name
        return "work"

    monkeypatch.setattr(torch.ops._c10d_functional, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda work: sentinel)

    x = torch.zeros(2, 4, dtype=torch.float16, device="spyre")
    out = tp2_comm.all_reduce(x)
    assert out is sentinel
    assert seen["input"] is x
    assert seen["reduce_op"] == "sum"
    assert seen["group_name"] == "0"


def test_all_gather_world_size_one_is_identity(comm):
    x = torch.randn(2, 4, dtype=torch.float16)
    assert comm.all_gather(x) is x


def test_all_gather_cpu_tensor_uses_the_base_path(tp2_comm, monkeypatch):
    sentinel = object()
    monkeypatch.setattr(
        "vllm.distributed.device_communicators.base_device_communicator.DeviceCommunicatorBase.all_gather",
        lambda self, input_, dim=-1: sentinel,
    )
    x = torch.randn(2, 64, dtype=torch.float16)
    assert tp2_comm.all_gather(x, dim=1) is sentinel


def test_all_gather_dim_aligned_gathers_unpadded(tp2_comm, fake_peer):
    _spyre_ok()
    x = torch.randn(2, 128, dtype=torch.float16, device="spyre")
    out = tp2_comm.all_gather(x, dim=1)
    assert fake_peer["input_shape"] == (2, 128)
    assert fake_peer["input_is_contiguous"]
    assert out.shape == (2, 256)
    torch.testing.assert_close(out[:, :128].cpu().float(), x.cpu().float(), atol=0, rtol=0)
    assert torch.all(out[:, 128:].cpu().float() == 7.0)


def test_all_gather_dim_aligned_negative_dim_matches_positive_dim(tp2_comm, fake_peer):
    _spyre_ok()
    x = torch.randn(2, 128, dtype=torch.float16, device="spyre")
    out = tp2_comm.all_gather(x, dim=-1)
    assert fake_peer["input_shape"] == (2, 128)
    assert out.shape == (2, 256)


def test_all_gather_non_contiguous_input_is_made_contiguous(tp2_comm, fake_peer):
    _spyre_ok()
    base = torch.randn(128, 2, dtype=torch.float16, device="spyre")
    x = base.t()  # [2, 128], non-contiguous
    assert not x.is_contiguous()
    out = tp2_comm.all_gather(x, dim=1)
    assert fake_peer["input_is_contiguous"]
    assert out.shape == (2, 256)
    torch.testing.assert_close(out[:, :128].cpu().float(), x.cpu().float(), atol=0, rtol=0)


def test_all_gather_dim_unaligned_pads_before_gather_and_strips_after(tp2_comm, fake_peer):
    _spyre_ok()
    x = torch.randn(2, 100, dtype=torch.float16, device="spyre")
    out = tp2_comm.all_gather(x, dim=1)
    # 100 -> 128 padded for the transfer, then stripped back to 100 per rank.
    assert fake_peer["input_shape"] == (2, 128)
    assert out.shape == (2, 200)
    torch.testing.assert_close(out[:, :100].cpu().float(), x.cpu().float(), atol=0, rtol=0)
    assert torch.all(out[:, 100:].cpu().float() == 7.0)


def test_all_gather_dim_unaligned_dim0_pads_dim0(tp2_comm, fake_peer):
    _spyre_ok()
    x = torch.randn(100, 64, dtype=torch.float16, device="spyre")
    out = tp2_comm.all_gather(x, dim=0)
    assert fake_peer["input_shape"] == (128, 64)
    assert out.shape == (200, 64)
    torch.testing.assert_close(out[:100].cpu().float(), x.cpu().float(), atol=0, rtol=0)
    assert torch.all(out[100:].cpu().float() == 7.0)


def test_all_gather_dim_unaligned_three_dim_input(tp2_comm, fake_peer):
    _spyre_ok()
    x = torch.randn(2, 3, 100, dtype=torch.float16, device="spyre")
    out = tp2_comm.all_gather(x, dim=2)
    assert fake_peer["input_shape"] == (2, 3, 128)
    assert out.shape == (2, 3, 200)
    torch.testing.assert_close(out[..., :100].cpu().float(), x.cpu().float(), atol=0, rtol=0)
    assert torch.all(out[..., 100:].cpu().float() == 7.0)


def test_all_gather_compiled_rejects_unaligned_numel(tp2_comm):
    _spyre_ok()
    x = torch.zeros(1, 100, dtype=torch.float16, device="spyre")  # numel 100, not a multiple of 64
    with pytest.raises(ValueError, match="divisible by 64"):
        tp2_comm._all_gather_compiled(x, dim=1)


def test_all_gather_compiled_aligned_reshapes_rank_major_output(tp2_comm, monkeypatch):
    _spyre_ok()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    x = torch.arange(2 * 128, dtype=torch.float16).reshape(2, 128).to("spyre")
    gathered = torch.stack([torch.full((2, 128), 1.0, dtype=torch.float16), torch.full((2, 128), 2.0, dtype=torch.float16)]).reshape(4, 128)

    seen = {}

    def fake_all_gather_into_tensor(input_, world_size, group_name):
        seen["input"] = input_
        seen["world_size"] = world_size
        seen["group_name"] = group_name
        return "work"

    monkeypatch.setattr(torch.ops._c10d_functional, "all_gather_into_tensor", fake_all_gather_into_tensor)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda work: gathered.cpu())

    out = tp2_comm.all_gather(x, dim=1)
    assert seen["input"] is x
    assert seen["world_size"] == 2
    assert seen["group_name"] == "0"
    assert out.shape == (2, 256)
    assert torch.all(out[:, :128] == 1.0)
    assert torch.all(out[:, 128:] == 2.0)


def test_reduce_scatter_world_size_one_is_identity(comm):
    x = torch.randn(2, 4, dtype=torch.float16)
    assert comm.reduce_scatter(x) is x


def test_reduce_scatter_world_size_two_raises(tp2_comm):
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        tp2_comm.reduce_scatter(torch.randn(2, 4, dtype=torch.float16))

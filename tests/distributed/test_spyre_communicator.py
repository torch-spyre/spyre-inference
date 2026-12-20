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

"""Tests for SpyreCommunicator (distributed/spyre_communicator.py).

The TP=2 hardware probes in tests/probes/ exercise the real comms path; these
tests pin the host-side contract that those probes cannot reach: the world_size
short-circuits, the 64-element shard alignment `all_gather` pads to (dropping it
faults the card on comms build 121), the pad/narrow/cat roundtrip, the loud
failure in the compiled path for an unaligned shard, and the reshape math that
folds the dim-0 rank axis onto `dim`. Collectives are faked where the real ones
need a second rank, so only the tensor values and shapes asserted here are
owned by this repo.
"""

import pytest
import torch
import torch.distributed as dist
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.distributed.spyre_communicator import SpyreCommunicator

WORLD_SIZE = 2


def _fake_communicator(world_size=WORLD_SIZE, group_name="fake-group"):
    """A communicator without a process group: dist is faked in the tests."""
    comm = SpyreCommunicator.__new__(SpyreCommunicator)
    comm.world_size = world_size
    comm.rank = 0
    comm.device_group = object()
    comm._group_name = group_name
    return comm


def _patch_all_gather(monkeypatch):
    """Fake dist.all_gather: rank i contributes `tensor + i`."""
    log = []

    def fake(tensor_list, tensor, group=None):
        log.append(
            {
                "tensor": tensor,
                "shape": tuple(tensor.shape),
                "contiguous": tensor.is_contiguous(),
                "group": group,
            }
        )
        for i, out in enumerate(tensor_list):
            out.copy_(tensor + i)

    monkeypatch.setattr(dist, "all_gather", fake)
    return log


def test_group_name_is_resolved_from_device_group(_distributed_init):
    """A real init resolves the functional-collector group name up front."""
    comm = SpyreCommunicator(
        cpu_group=dist.group.WORLD,
        device=torch.device("cpu"),
        device_group=dist.group.WORLD,
        unique_name="tp:test",
    )
    assert comm.world_size == 1
    assert isinstance(comm._group_name, str) and comm._group_name


def test_group_name_is_none_without_device_group(_distributed_init):
    comm = SpyreCommunicator(
        cpu_group=dist.group.WORLD,
        device=torch.device("cpu"),
        device_group=None,
        unique_name="tp:test",
    )
    assert comm._group_name is None


@pytest.mark.parametrize("dim", [0, -1])
def test_world_size_1_returns_input_unchanged(dim):
    comm = _fake_communicator(world_size=1)
    t = torch.randn(4, 64, dtype=torch.float16)
    assert comm.all_reduce(t) is t
    assert comm.all_gather(t, dim=dim) is t
    assert comm.reduce_scatter(t, dim=dim) is t


def test_all_reduce_on_cpu_delegates_to_the_group(monkeypatch):
    """A CPU tensor keeps the base in-place path with the device group."""
    comm = _fake_communicator()
    calls = []

    def fake(input_, group=None):
        calls.append((input_, group))

    monkeypatch.setattr(dist, "all_reduce", fake)
    t = torch.randn(2, 64, dtype=torch.float16)
    assert comm.all_reduce(t) is t
    assert calls == [(t, comm.device_group)]


def test_all_reduce_without_group_name_delegates_to_the_group(monkeypatch):
    """No resolved group name (stateless group) falls back to the eager path."""
    comm = _fake_communicator(group_name=None)
    calls = []

    def fake(input_, group=None):
        calls.append((input_, group))

    monkeypatch.setattr(dist, "all_reduce", fake)
    t = torch.randn(2, 64, dtype=torch.float16)
    assert comm.all_reduce(t) is t
    assert calls == [(t, comm.device_group)]


@pytest.mark.skipif(not spyre_available(), reason="needs a Spyre device")
def test_all_reduce_on_spyre_uses_the_functional_collective(monkeypatch):
    """Device tensors go out-of-place through `_c10d_functional`, not in-place."""
    comm = _fake_communicator(group_name="fake-group")
    calls = []
    t = torch.randn(2, 64, dtype=torch.float16, device="spyre")

    def fake_all_reduce(tensor, reduce_op, group_name):
        calls.append((tensor, reduce_op, group_name))
        return tensor * 2

    monkeypatch.setattr(torch.ops._c10d_functional, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda out: out)

    out = comm.all_reduce(t)
    assert calls == [(t, "sum", "fake-group")]
    torch.testing.assert_close(out.cpu(), (t * 2).cpu())


def test_all_gather_on_cpu_delegates_to_the_group(monkeypatch):
    comm = _fake_communicator()
    seen = []

    def fake_base_all_gather(self, input_, dim=-1):
        seen.append((input_, dim))
        return "base-result"

    monkeypatch.setattr(
        "vllm.distributed.device_communicators.base_device_communicator."
        "DeviceCommunicatorBase.all_gather",
        fake_base_all_gather,
    )
    t = torch.randn(2, 64, dtype=torch.float16)
    assert comm.all_gather(t, dim=0) == "base-result"
    assert seen == [(t, 0)]


@pytest.mark.skipif(not spyre_available(), reason="needs a Spyre device")
def test_all_gather_aligned_cats_rank_shards(monkeypatch):
    """Aligned shard (64-multiple): gather, then concat along `dim`."""
    comm = _fake_communicator()
    log = _patch_all_gather(monkeypatch)
    orig = torch.arange(4 * 128, dtype=torch.float16).reshape(4, 128)
    t = orig.to("spyre")

    out = comm.all_gather(t, dim=-1)
    assert out.device.type == "spyre"
    assert out.shape == (4, 2 * 128)
    expected = torch.cat([orig, orig + 1], dim=-1)
    torch.testing.assert_close(out.cpu(), expected)
    assert log[0]["shape"] == (4, 128)


@pytest.mark.skipif(not spyre_available(), reason="needs a Spyre device")
def test_all_gather_aligned_makes_a_non_contiguous_shard_contiguous(monkeypatch):
    """spyreccl rejects non-contiguous input; the logits reaching us are a view."""
    comm = _fake_communicator()
    log = _patch_all_gather(monkeypatch)
    base = torch.arange(4 * 256, dtype=torch.float16).reshape(4, 256).to("spyre")
    view = base[:, :128]
    assert not view.is_contiguous()

    comm.all_gather(view, dim=-1)
    assert log[0]["contiguous"] is True


@pytest.mark.skipif(not spyre_available(), reason="needs a Spyre device")
@pytest.mark.parametrize("dim", [0, -1])
def test_all_gather_unaligned_shard_pads_strips_and_cats(monkeypatch, dim):
    """A shard whose `dim` extent is not a 64 multiple is padded on CPU, the
    tails are stripped after the gather, and the shards are concatenated."""
    comm = _fake_communicator()
    log = _patch_all_gather(monkeypatch)
    shape = (100, 64) if dim == 0 else (4, 100)
    # Small integers stay exact in fp16, so the rank-offset arithmetic matches
    # on host and device.
    orig = (torch.arange(torch.Size(shape).numel()) % 89).to(torch.float16).reshape(shape)
    t = orig.to("spyre")

    out = comm.all_gather(t, dim=dim)
    expected_shape = list(shape)
    expected_shape[dim] *= WORLD_SIZE
    assert tuple(out.shape) == tuple(expected_shape)
    expected = torch.cat([orig, orig + 1], dim=dim)
    torch.testing.assert_close(out.cpu(), expected)
    # The gathered shard was padded out to the 64-element alignment.
    assert log[0]["shape"][dim] == 128
    assert out.device.type == "spyre"


def test_compiled_all_gather_rejects_unaligned_shard():
    """The compiled path faults the card on an unaligned shard: fail loudly."""
    comm = _fake_communicator(group_name="fake-group")
    t = torch.empty(2, 40, dtype=torch.float16, device="meta")
    assert t.numel() % 64 != 0
    with pytest.raises(ValueError, match="64"):
        comm._all_gather_compiled(t, -1)


def test_all_gather_dispatches_to_the_compiled_path_while_compiling(monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    comm = _fake_communicator(group_name="fake-group")
    stale = _patch_all_gather(monkeypatch)
    t = torch.empty(2, 64, dtype=torch.float16, device="meta")

    monkeypatch.setattr(
        torch.ops._c10d_functional,
        "all_gather_into_tensor",
        lambda input_, world_size, group_name: torch.empty(
            world_size * input_.numel(), dtype=input_.dtype, device=input_.device
        ),
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda out: out)

    comm.all_gather(t, dim=-1)
    assert stale == []


@pytest.mark.skipif(not spyre_available(), reason="needs a Spyre device")
def test_all_gather_stays_eager_while_compiling_without_a_group_name(monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    comm = _fake_communicator(group_name=None)
    log = _patch_all_gather(monkeypatch)
    t = torch.arange(2 * 64, dtype=torch.float16).reshape(2, 64).to("spyre")

    comm.all_gather(t, dim=-1)
    assert len(log) == 1


@pytest.mark.skipif(not spyre_available(), reason="needs a Spyre device")
@pytest.mark.parametrize(
    ("shape", "dim"),
    [((128,), 0), ((2, 64), -1), ((4, 128), 1)],
)
def test_compiled_all_gather_folds_the_rank_axis_onto_dim(monkeypatch, shape, dim):
    """`all_gather_into_tensor` concats ranks on dim 0; the result is folded
    onto `dim` with the rank order preserved."""
    comm = _fake_communicator(group_name="fake-group")
    numel = shape[0] if len(shape) == 1 else shape[0] * shape[1]
    flat = torch.arange(WORLD_SIZE * numel, dtype=torch.float16)
    t = torch.arange(numel, dtype=torch.float16).reshape(shape).to("spyre")

    monkeypatch.setattr(
        torch.ops._c10d_functional,
        "all_gather_into_tensor",
        lambda input_, world_size, group_name: flat.to(input_.device),
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda out: out)

    out = comm._all_gather_compiled(t, dim)
    d = dim % len(shape)
    expected = torch.cat(
        [flat[:numel].reshape(shape), flat[numel:].reshape(shape)], dim=d
    )
    torch.testing.assert_close(out.cpu(), expected)


def test_reduce_scatter_raises_for_world_size_above_1():
    comm = _fake_communicator()
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.empty(2, 64, dtype=torch.float16))

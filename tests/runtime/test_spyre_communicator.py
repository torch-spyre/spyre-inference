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

"""SpyreCommunicator: the host half of tensor parallelism.

The collectives themselves lower into the graph or fall to spyreccl; what is
Spyre's own logic on the host is where the output is shaped, when a shard gets
padded to a 64-element multiple, and when each path is taken. None of that is
already under test, and the failure mode is silent: a wrong gather shifts
every later rank's data into the wrong slot.

The collectives are faked; the tensor math around them is real, on the card
where a device tensor is required.
"""

import pytest
import torch
import torch.distributed as dist
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)

from spyre_inference.distributed.spyre_communicator import SpyreCommunicator

SPYRE = torch.device("spyre")


@pytest.fixture(scope="module")
def gloo_group(tmp_path_factory):
    if dist.is_available() and dist.is_initialized():
        yield dist.group.WORLD
        return
    store = dist.FileStore(str(tmp_path_factory.mktemp("pg") / "store"), 1)
    dist.init_process_group("gloo", store=store, world_size=1, rank=0)
    yield dist.group.WORLD
    dist.destroy_process_group()


@pytest.fixture()
def comm(gloo_group):
    return SpyreCommunicator(cpu_group=gloo_group, device_group=gloo_group)


def _as_world_size(comm, world_size, group_name="0"):
    comm.world_size = world_size
    comm._group_name = group_name
    return comm


def _require_spyre():
    if not spyre_available():
        pytest.skip("Spyre device not available")


def test_init_without_device_group_leaves_group_name_unresolved(gloo_group):
    comm = SpyreCommunicator(cpu_group=gloo_group, device_group=None)
    assert comm._group_name is None


def test_init_resolves_the_group_name_eagerly(comm, gloo_group):
    from torch.distributed._functional_collectives import _resolve_group_name

    assert comm._group_name == _resolve_group_name(gloo_group)


def test_world_size_one_returns_tensors_unchanged(comm):
    x = torch.randn(4)
    assert comm.all_reduce(x) is x
    assert comm.all_gather(x) is x
    assert comm.reduce_scatter(x) is x


def test_reduce_scatter_raises_for_world_size_two(comm):
    _as_world_size(comm, 2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(4))


def test_all_reduce_on_cpu_defers_to_base(comm, monkeypatch):
    calls = []

    def sentinel(self, input_):
        calls.append(input_)
        return "base"

    monkeypatch.setattr(DeviceCommunicatorBase, "all_reduce", sentinel)
    _as_world_size(comm, 2)
    assert comm.all_reduce(torch.randn(4)) == "base"
    assert len(calls) == 1


def test_all_gather_on_cpu_defers_to_base(comm, monkeypatch):
    calls = []

    def sentinel(self, input_, dim=-1):
        calls.append((input_, dim))
        return "base"

    monkeypatch.setattr(DeviceCommunicatorBase, "all_gather", sentinel)
    _as_world_size(comm, 2)
    assert comm.all_gather(torch.randn(2, 4), dim=1) == "base"
    assert len(calls) == 1
    assert calls[0][1] == 1


@pytest.mark.spyre_device
def test_all_reduce_uses_the_functional_collective(comm, monkeypatch):
    _require_spyre()
    _as_world_size(comm, 2)
    calls = []
    monkeypatch.setattr(
        torch.ops._c10d_functional,
        "all_reduce",
        lambda input_, op, group_name: calls.append((op, group_name)) or input_,
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t * 3)
    x = torch.arange(4, dtype=torch.float16, device=SPYRE)
    out = comm.all_reduce(x)
    assert calls == [("sum", "0")]
    torch.testing.assert_close(out, x * 3, atol=0, rtol=0)


@pytest.mark.spyre_device
def test_all_reduce_without_a_group_name_defers_to_base(comm, monkeypatch):
    _require_spyre()
    monkeypatch.setattr(DeviceCommunicatorBase, "all_reduce", lambda self, input_: "base")
    _as_world_size(comm, 2, group_name=None)
    assert comm.all_reduce(torch.randn(4, device=SPYRE)) == "base"


@pytest.mark.spyre_device
def test_all_gather_without_a_group_name_takes_the_eager_path(comm, monkeypatch):
    _require_spyre()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    _as_world_size(comm, 2, group_name=None)

    def fake_all_gather(output_list, input_, group=None):
        for i, o in enumerate(output_list):
            o.copy_(input_ * (i + 1))

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    x = torch.randn(2, 64, dtype=torch.float16, device=SPYRE)
    out = comm.all_gather(x, dim=-1)
    torch.testing.assert_close(
        out.cpu(), torch.cat([x.cpu(), (x * 2).cpu()], dim=-1), atol=0, rtol=0
    )


@pytest.mark.spyre_device
def test_all_gather_while_compiling_routes_to_the_compiled_helper(comm, monkeypatch):
    _require_spyre()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    _as_world_size(comm, 2)
    sentinel = torch.tensor([1.0])
    calls = []

    def fake_compiled(self, input_, dim):
        calls.append((input_, dim))
        return sentinel

    monkeypatch.setattr(SpyreCommunicator, "_all_gather_compiled", fake_compiled)
    x = torch.randn(2, 64, dtype=torch.float16, device=SPYRE)
    assert comm.all_gather(x, dim=-1) is sentinel
    assert calls == [(x, -1)]


def test_compiled_all_gather_rejects_a_shard_numel_off_the_64_stick(comm):
    _as_world_size(comm, 2)
    with pytest.raises(ValueError, match="divisible by 64"):
        comm._all_gather_compiled(torch.randn(3, 21), dim=-1)


@pytest.mark.parametrize(
    ("shape", "dim", "world_size"),
    [
        ((2, 32), 0, 2),
        ((2, 32), 1, 2),
        ((2, 32), -1, 2),
        ((2, 32), -2, 2),
        ((64,), 0, 2),
        ((2, 32), 1, 4),
        ((2, 2, 16), 0, 2),
        ((2, 2, 16), 1, 2),
        ((2, 2, 16), 2, 2),
        ((2, 2, 16), -1, 2),
    ],
)
def test_compiled_all_gather_folds_the_rank_axis_onto_dim(comm, monkeypatch, shape, dim, world_size):
    """all_gather_into_tensor concatenates ranks on dim 0; the result must come out
    concatenated on the requested dim, as if the eager path had been used."""
    _as_world_size(comm, world_size)
    monkeypatch.setattr(
        torch.ops._c10d_functional,
        "all_gather_into_tensor",
        lambda input_, group_size, group_name: torch.cat([input_] * group_size, dim=0),
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t)
    x = torch.randn(shape, dtype=torch.float32)
    got = comm._all_gather_compiled(x, dim)
    torch.testing.assert_close(got, torch.cat([x] * world_size, dim=dim), atol=0, rtol=0)


@pytest.mark.spyre_device
def test_eager_all_gather_pads_a_short_shard_and_strips_it(comm, monkeypatch):
    _require_spyre()
    _as_world_size(comm, 2)
    captured = []

    def fake_all_gather(output_list, input_, group=None):
        captured.append(input_.detach().cpu().clone())
        for i, o in enumerate(output_list):
            o.copy_(input_ + i)

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    x = (
        (torch.arange(2 * 40, dtype=torch.float32).reshape(2, 40) % 16)
        .to(torch.float16)
        .to(SPYRE)
    )
    out = comm.all_gather(x, dim=-1)
    assert out.device.type == "spyre"
    # The gathered shard is padded to a 64-element multiple, with a zeroed tail.
    assert captured[0].shape == (2, 64)
    assert bool((captured[0][:, 40:] == 0).all())
    # Each rank's tail is stripped again before the concatenation.
    torch.testing.assert_close(
        out.cpu(), torch.cat([x.cpu(), x.cpu() + 1], dim=-1), atol=0, rtol=0
    )


@pytest.mark.spyre_device
def test_eager_all_gather_pads_a_dim_zero_shard(comm, monkeypatch):
    _require_spyre()
    _as_world_size(comm, 2)
    captured = []

    def fake_all_gather(output_list, input_, group=None):
        captured.append(input_.detach().cpu().clone())
        for i, o in enumerate(output_list):
            o.copy_(input_ + i)

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    x = (
        (torch.arange(4 * 16, dtype=torch.float32).reshape(4, 16) % 5)
        .to(torch.float16)
        .to(SPYRE)
    )
    out = comm.all_gather(x, dim=0)
    assert captured[0].shape == (64, 16)
    assert bool((captured[0][4:] == 0).all())
    torch.testing.assert_close(
        out.cpu(), torch.cat([x.cpu(), x.cpu() + 1], dim=0), atol=0, rtol=0
    )


@pytest.mark.spyre_device
def test_eager_all_gather_even_shard_makes_a_contiguous_copy(comm, monkeypatch):
    _require_spyre()
    _as_world_size(comm, 2)
    seen = []

    def fake_all_gather(output_list, input_, group=None):
        seen.append(input_.is_contiguous())
        for i, o in enumerate(output_list):
            o.copy_(input_ * (i + 1))

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    base = (torch.arange(2 * 128, dtype=torch.float32).reshape(2, 128) % 7).to(
        dtype=torch.float16, device=SPYRE
    )
    view = base[:, :64]
    assert not view.is_contiguous()
    out = comm.all_gather(view, dim=-1)
    # spyreccl rejects a non-contiguous input, so the gather must see a packed copy.
    assert seen == [True]
    ref = torch.cat([view.cpu().contiguous(), (view.cpu() * 2).contiguous()], dim=-1)
    torch.testing.assert_close(out.cpu(), ref, atol=0, rtol=0)


@pytest.mark.spyre_device
def test_eager_all_gather_even_contiguous_shard_gathers_without_padding(comm, monkeypatch):
    _require_spyre()
    _as_world_size(comm, 2)

    def fake_all_gather(output_list, input_, group=None):
        assert output_list[0].shape == input_.shape
        for i, o in enumerate(output_list):
            o.copy_(input_ * (i + 1))

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    x = torch.randn(2, 64, dtype=torch.float16, device=SPYRE)
    out = comm.all_gather(x, dim=-1)
    torch.testing.assert_close(
        out.cpu(), torch.cat([x.cpu(), (x * 2).cpu()], dim=-1), atol=0, rtol=0
    )

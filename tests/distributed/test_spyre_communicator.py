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

"""Host-side logic of `SpyreCommunicator`.

The TP=2 subprocess probes (tests/probes/) cover what the card's comms stack
does with these calls; nothing covered the host-side branches that pick the
route: the world_size==1 passthrough, the CPU fallback, the `_c10d_functional`
path under compile, the 64-element padding libspyre_comms needs, or the
reshape math in the compiled `all_gather`. A silent mistake there either
corrupts the gathered logits or faults the card, so the route selection is
pinned with a fake `dist` and faked functional collectives.

The eager tests run on the card (the padding path round-trips through
`convert`); the logic-only tests run anywhere.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.distributed.spyre_communicator import SpyreCommunicator

requires_spyre = pytest.mark.skipif(not spyre_available(), reason="needs a Spyre device")


def _make_comm(world_size: int = 2, group_name: str | None = "fake_group_name") -> SpyreCommunicator:
    """Bypass the process-group constructor; the tested methods only read these."""
    comm = SpyreCommunicator.__new__(SpyreCommunicator)
    comm.world_size = world_size
    comm.device_group = "fake_group"
    comm._group_name = group_name
    comm.device = torch.device("cpu")
    return comm


def _rank_scaled_all_gather(output_list, input_, group=None):
    """Stand in for rank r contributing `(r + 1) * input_`."""
    for r, out in enumerate(output_list):
        out.copy_(input_ * (r + 1))


def test_constructor_resolves_group_name_and_passes_through_collectives(tmp_path):
    """The real constructor against a gloo group: `_group_name` is resolved once
    and world_size==1 short-circuits every collective without a device group call."""
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1
    )
    try:
        group = dist.group.WORLD
        comm = SpyreCommunicator(cpu_group=group, device_group=group, device=torch.device("cpu"))
        assert comm.world_size == 1
        assert comm._group_name is not None
        t = torch.randn(2, 4, dtype=torch.float16)
        assert comm.all_reduce(t) is t
        assert comm.all_gather(t) is t
        assert comm.reduce_scatter(t) is t
    finally:
        dist.destroy_process_group()


def test_world_size_one_collectives_are_identity():
    comm = _make_comm(world_size=1, group_name=None)
    t = torch.randn(2, 4, dtype=torch.float16)
    assert comm.all_reduce(t) is t
    assert comm.all_gather(t) is t
    assert comm.reduce_scatter(t) is t


def test_all_reduce_cpu_tensor_falls_back_to_inplace_base(monkeypatch):
    seen = {}

    def fake_all_reduce(input_, group=None):
        seen["group"] = group
        input_.add_(1.0)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    comm = _make_comm()
    t = torch.randn(2, 8, dtype=torch.float16)
    before = t.clone()
    out = comm.all_reduce(t)
    assert seen["group"] == "fake_group"
    assert out is t
    assert torch.equal(t, before + 1.0)


@requires_spyre
def test_all_reduce_device_tensor_uses_functional_collective(monkeypatch):
    captured = {}

    def fake_all_reduce(input_, op, group_name):
        captured["op"] = op
        captured["group_name"] = group_name
        return torch.full_like(input_, 7.0)

    monkeypatch.setattr(torch.ops._c10d_functional, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t + 1.0)
    comm = _make_comm()
    out = comm.all_reduce(torch.randn(2, 8, dtype=torch.float16, device="spyre"))
    assert captured == {"op": "sum", "group_name": "fake_group_name"}
    assert torch.equal(out.cpu(), torch.full((2, 8), 8.0, dtype=torch.float16))


@requires_spyre
def test_all_reduce_device_tensor_without_group_name_falls_back(monkeypatch):
    """No resolved group name (e.g. stateless group): the functional collective
    cannot be named, so the eager in-place fallback must run instead."""
    monkeypatch.setattr(
        torch.ops._c10d_functional,
        "all_reduce",
        lambda *a, **k: pytest.fail("functional collective must not run without a group name"),
    )
    seen = {}

    def fake_all_reduce(input_, group=None):
        seen["group"] = group
        input_.add_(1.0)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    comm = _make_comm(group_name=None)
    out = comm.all_reduce(torch.randn(2, 8, dtype=torch.float16, device="spyre"))
    assert seen["group"] == "fake_group"
    assert out.device.type == "spyre"


@requires_spyre
def test_all_gather_aligned_concatenates_ranks(monkeypatch):
    seen = {}

    def fake_all_gather(output_list, input_, group=None):
        seen["shapes"] = [tuple(o.shape) for o in output_list]
        seen["group"] = group
        _rank_scaled_all_gather(output_list, input_, group)

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    comm = _make_comm()
    x = torch.arange(2 * 64, dtype=torch.float16, device="spyre").reshape(2, 64)
    y = comm.all_gather(x, dim=1)
    assert seen["shapes"] == [(2, 64), (2, 64)]  # no padded scratch: input was 64-aligned
    assert seen["group"] == "fake_group"
    expected = torch.cat([x.cpu(), x.cpu() * 2], dim=1)
    assert torch.equal(y.cpu(), expected)


@requires_spyre
def test_all_gather_aligned_makes_non_contiguous_contiguous(monkeypatch):
    """The logits reach here as a sliced view; spyreccl rejects non-contiguous input."""
    seen = {}

    def fake_all_gather(output_list, input_, group=None):
        seen["contiguous"] = input_.is_contiguous()
        _rank_scaled_all_gather(output_list, input_, group)

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    comm = _make_comm()
    base = torch.randn(2, 66, dtype=torch.float16, device="spyre")
    viewed = base[:, :64]
    assert not viewed.is_contiguous()
    y = comm.all_gather(viewed, dim=1)
    assert seen["contiguous"]
    expected = torch.cat([viewed.cpu(), viewed.cpu() * 2], dim=1)
    assert torch.equal(y.cpu(), expected)


@requires_spyre
@pytest.mark.parametrize("dim", [1, -1])
def test_all_gather_unaligned_pads_and_strips(monkeypatch, dim):
    """A shard whose gathered dim is not a 64 multiple is padded to the next one
    on the host, gathered, then narrowed back; ranks are concatenated in rank order."""
    seen = {}

    def fake_all_gather(output_list, input_, group=None):
        seen["shapes"] = [tuple(o.shape) for o in output_list]
        _rank_scaled_all_gather(output_list, input_, group)

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    comm = _make_comm()
    x = torch.arange(2 * 48, dtype=torch.float16, device="spyre").reshape(2, 48)
    y = comm.all_gather(x, dim=dim)
    assert seen["shapes"] == [(2, 64), (2, 64)]  # padded to the next 64 multiple
    expected = torch.cat([x.cpu(), x.cpu() * 2], dim=1)
    assert y.shape == expected.shape
    assert torch.equal(y.cpu(), expected)


@requires_spyre
def test_all_gather_unaligned_dim_zero_pads_the_leading_dim(monkeypatch):
    seen = {}

    def fake_all_gather(output_list, input_, group=None):
        seen["shapes"] = [tuple(o.shape) for o in output_list]
        _rank_scaled_all_gather(output_list, input_, group)

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    comm = _make_comm()
    x = torch.arange(48 * 32, dtype=torch.float16, device="spyre").reshape(48, 32)
    y = comm.all_gather(x, dim=0)
    assert seen["shapes"] == [(64, 32), (64, 32)]
    expected = torch.cat([x.cpu(), x.cpu() * 2], dim=0)
    assert torch.equal(y.cpu(), expected)


@requires_spyre
def test_all_gather_unaligned_middle_dim_pads_that_dim(monkeypatch):
    seen = {}

    def fake_all_gather(output_list, input_, group=None):
        seen["shapes"] = [tuple(o.shape) for o in output_list]
        _rank_scaled_all_gather(output_list, input_, group)

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    comm = _make_comm()
    x = torch.arange(2 * 48 * 64, dtype=torch.float16, device="spyre").reshape(2, 48, 64)
    y = comm.all_gather(x, dim=1)
    assert seen["shapes"] == [(2, 64, 64), (2, 64, 64)]
    expected = torch.cat([x.cpu(), x.cpu() * 2], dim=1)
    assert torch.equal(y.cpu(), expected)


def test_all_gather_cpu_tensor_falls_back_to_base(monkeypatch):
    """CPU shards gather on the host via the base class (all_gather_into_tensor)."""

    def fake_gather_into_tensor(output_tensor, input_, group=None):
        flat = output_tensor.view(2, *input_.shape)
        for r in range(2):
            flat[r] = input_ * (r + 1)

    monkeypatch.setattr(dist, "all_gather_into_tensor", fake_gather_into_tensor)
    comm = _make_comm()
    x = torch.arange(2 * 8, dtype=torch.float16).reshape(2, 8)
    y = comm.all_gather(x, dim=1)
    assert torch.equal(y, torch.cat([x, x * 2], dim=1))


def test_compiled_all_gather_rejects_unaligned_shard_numel():
    """The guard fires before any collective: an unaligned shard faults the card,
    so the failure must happen in Python with a message naming the rule."""
    comm = _make_comm()
    x = torch.randn(2, 48, dtype=torch.float16)  # 96 elements, not a 64 multiple
    with pytest.raises(ValueError, match="divisible by 64"):
        comm._all_gather_compiled(x, 1)


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_compiled_all_gather_folds_rank_axis_out_to_dim(monkeypatch, dim):
    """`all_gather_into_tensor` concatenates ranks on dim 0; the wrapper reshapes
    the flat buffer rank-major and moves that axis to `dim`."""
    captured = {}

    def fake_all_gather_into_tensor(input_, group_size, group_name):
        captured["group_size"] = group_size
        captured["group_name"] = group_name
        flat = input_.flatten()
        return torch.cat([flat, flat * 2])  # rank-major: rank r contributes (r + 1) * input_

    monkeypatch.setattr(
        torch.ops._c10d_functional, "all_gather_into_tensor", fake_all_gather_into_tensor
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda t: t)
    comm = _make_comm()
    x = torch.arange(4 * 64, dtype=torch.float16).reshape(4, 64)
    y = comm._all_gather_compiled(x, dim)
    assert captured == {"group_size": 2, "group_name": "fake_group_name"}
    expected = torch.cat([x, x * 2], dim=dim % x.dim())
    assert y.shape == expected.shape
    assert torch.equal(y, expected)


@requires_spyre
def test_all_gather_uses_compiled_path_only_while_compiling(monkeypatch):
    comm = _make_comm()
    x = torch.arange(4 * 64, dtype=torch.float16, device="spyre").reshape(4, 64)
    compiled = []
    monkeypatch.setattr(comm, "_all_gather_compiled", lambda i, d: compiled.append(d) or "COMPILED")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert comm.all_gather(x, dim=-1) == "COMPILED"
    assert compiled == [-1]


@requires_spyre
def test_all_gather_compiling_without_group_name_stays_eager(monkeypatch):
    comm = _make_comm(group_name=None)
    x = torch.arange(2 * 64, dtype=torch.float16, device="spyre").reshape(2, 64)
    monkeypatch.setattr(
        comm,
        "_all_gather_compiled",
        lambda i, d: pytest.fail("compiled collective must not run without a group name"),
    )
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(dist, "all_gather", _rank_scaled_all_gather)
    y = comm.all_gather(x, dim=1)
    expected = torch.cat([x.cpu(), x.cpu() * 2], dim=1)
    assert torch.equal(y.cpu(), expected)


def test_reduce_scatter_world_size_two_raises():
    comm = _make_comm()
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(2, 4, dtype=torch.float16))

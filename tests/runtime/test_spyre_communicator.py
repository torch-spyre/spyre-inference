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

"""SpyreCommunicator: TP collectives at the unit level.

No process group and no peer ranks: the functional collectives and
``dist.all_gather`` are faked, so the alignment math, the host round-trip in
the eager path and the dim folding in the compiled path are checked directly.
The 64-element gather alignment is not optional: on comms build 121 an
unaligned ``all_gather`` faults the card (see spyre_communicator.py).
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)

from spyre_inference.distributed import spyre_communicator as sc
from spyre_inference.distributed.spyre_communicator import SpyreCommunicator

ALIGN = 64


def _communicator(world_size: int = 2, group_name: str | None = "pg0") -> SpyreCommunicator:
    """A communicator without DeviceCommunicatorBase.__init__'s process groups."""
    comm = object.__new__(SpyreCommunicator)
    comm.world_size = world_size
    comm.device = torch.device("spyre")
    comm.device_group = None
    comm._group_name = group_name
    return comm


def _int_tensor(*shape: int) -> torch.Tensor:
    # Small integers are exact in fp16, so elementwise checks can be exact.
    numel = 1
    for dim in shape:
        numel *= dim
    return (torch.arange(numel, dtype=torch.float32).reshape(*shape) % 13).to(torch.float16)


def _spyre(t: torch.Tensor) -> torch.Tensor:
    from spyre_inference.custom_ops.utils import convert

    return convert(t, device="spyre")


class _FakeAllGather:
    """Stand-in for dist.all_gather: records its input, fills output_list per rank.

    Rank j's shard is the (cpu-rounded) padded input plus 8*j, so cat order and
    per-rank placement are both observable in the result.
    """

    def __init__(self) -> None:
        self.seen: list[torch.Tensor] = []

    def __call__(self, output_list, input_, group=None):
        self.seen.append(input_)
        cpu = input_.cpu()
        for j in range(len(output_list)):
            from spyre_inference.custom_ops.utils import convert

            output_list[j].copy_(convert(cpu + 8.0 * j, device=input_.device))


# --- world_size == 1 short-circuits -----------------------------------------


def test_all_reduce_world_size_one_returns_input_unchanged():
    comm = _communicator(world_size=1)
    t = torch.randn(2, 64, dtype=torch.float16)
    assert comm.all_reduce(t) is t


def test_all_gather_world_size_one_returns_input_unchanged():
    comm = _communicator(world_size=1)
    t = torch.randn(2, 64, dtype=torch.float16)
    assert comm.all_gather(t) is t


def test_reduce_scatter_world_size_one_returns_input_unchanged():
    comm = _communicator(world_size=1)
    t = torch.randn(2, 64, dtype=torch.float16)
    assert comm.reduce_scatter(t) is t


# --- reduce_scatter has no TP>1 path -----------------------------------------


def test_reduce_scatter_raises_for_multi_rank():
    comm = _communicator(world_size=2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.randn(2, 64, dtype=torch.float16))


# --- CPU fallbacks ------------------------------------------------------------


def test_all_reduce_cpu_input_uses_the_base_in_place_collective(monkeypatch):
    calls = []
    sentinel = torch.randn(2, 64, dtype=torch.float16)

    def fake_base_all_reduce(self, input_):
        calls.append(input_)
        return sentinel

    monkeypatch.setattr(DeviceCommunicatorBase, "all_reduce", fake_base_all_reduce)
    comm = _communicator(world_size=2)
    t = torch.randn(2, 64, dtype=torch.float16)
    assert comm.all_reduce(t) is sentinel
    assert calls == [t]


def test_all_reduce_without_resolved_group_uses_the_base_collective(monkeypatch):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    calls = []
    sentinel = torch.randn(2, 64, dtype=torch.float16)

    def fake_base_all_reduce(self, input_):
        calls.append(input_)
        return sentinel

    monkeypatch.setattr(DeviceCommunicatorBase, "all_reduce", fake_base_all_reduce)
    comm = _communicator(world_size=2, group_name=None)
    # Non-CPU device with no resolved group: the group-name check is what
    # routes to the base collective, not the device check.
    t = _spyre(_int_tensor(2, 64))
    assert comm.all_reduce(t) is sentinel
    assert calls == [t]


def test_all_gather_cpu_input_uses_the_base_collective(monkeypatch):
    calls = []
    sentinel = torch.randn(4, 128, dtype=torch.float16)

    def fake_base_all_gather(self, input_, dim=-1):
        calls.append((input_, dim))
        return sentinel

    monkeypatch.setattr(DeviceCommunicatorBase, "all_gather", fake_base_all_gather)
    comm = _communicator(world_size=2)
    t = torch.randn(2, 64, dtype=torch.float16)
    assert comm.all_gather(t, dim=1) is sentinel
    assert calls == [(t, 1)]


# --- compiled-path reshaping (no device, no process group) -------------------


def _fake_functional(monkeypatch):
    """Fake the functional collectives: gather concatenates rank shards on dim 0."""
    seen = {}

    def fake_all_gather_into_tensor(input_, world_size, group_name):
        seen["input"] = input_
        seen["world_size"] = world_size
        seen["group_name"] = group_name
        return torch.cat([input_] * world_size, dim=0)

    monkeypatch.setattr(torch.ops._c10d_functional, "all_gather_into_tensor", fake_all_gather_into_tensor)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda out: out)
    return seen


def test_all_gather_compiled_rejects_unaligned_shard_numel():
    comm = _communicator(world_size=2)
    t = torch.randn(3, 5, dtype=torch.float16)  # 15 elements
    with pytest.raises(ValueError, match="divisible by 64"):
        comm._all_gather_compiled(t, dim=0)


def test_all_gather_compiled_rejects_unaligned_numel_after_dim_wrap():
    comm = _communicator(world_size=2)
    t = torch.randn(2, 3, 21, dtype=torch.float16)  # 126 elements
    with pytest.raises(ValueError, match="divisible by 64"):
        comm._all_gather_compiled(t, dim=-1)


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_all_gather_compiled_folds_ranks_into_dim(monkeypatch, dim):
    seen = _fake_functional(monkeypatch)
    comm = _communicator(world_size=2)
    t = _int_tensor(4, 16)  # 64 elements, stick-aligned
    out = comm._all_gather_compiled(t, dim=dim)

    assert seen["world_size"] == 2 and seen["group_name"] == "pg0"
    assert seen["input"] is t
    if dim in (0,):
        assert out.shape == (8, 16)
        torch.testing.assert_close(out[:4], t)
        torch.testing.assert_close(out[4:], t)
    else:
        assert out.shape == (4, 32)
        torch.testing.assert_close(out[:, :16], t)
        torch.testing.assert_close(out[:, 16:], t)


def test_all_gather_compiled_dim_zero_of_three_dimensional_input(monkeypatch):
    _fake_functional(monkeypatch)
    comm = _communicator(world_size=2)
    t = _int_tensor(2, 4, 8)  # 64 elements
    out = comm._all_gather_compiled(t, dim=0)
    assert out.shape == (4, 4, 8)
    torch.testing.assert_close(out[:2], t)
    torch.testing.assert_close(out[2:], t)


def test_all_reduce_compiled_call_uses_sum_and_resolved_group(monkeypatch):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    seen = {}

    def fake_all_reduce(input_, op, group_name):
        seen["args"] = (input_, op, group_name)
        return input_ * 2

    monkeypatch.setattr(torch.ops._c10d_functional, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda out: out + 1)
    comm = _communicator(world_size=2, group_name="pg0")
    t = _spyre(_int_tensor(2, 64))
    out = comm.all_reduce(t)
    assert seen["args"][0] is t
    assert seen["args"][1] == "sum"
    assert seen["args"][2] == "pg0"
    # wait_tensor's output is returned, not the raw collective.
    torch.testing.assert_close(out.cpu(), (t.cpu() * 2 + 1))


# --- eager-path routing (needs a non-CPU device) ------------------------------


def test_all_gather_routes_to_compiled_path_while_compiling(monkeypatch):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    sentinel = object()
    seen = {}

    def fake_compiled(self, input_, dim):
        seen["args"] = (input_, dim)
        return sentinel

    monkeypatch.setattr(SpyreCommunicator, "_all_gather_compiled", fake_compiled)
    comm = _communicator(world_size=2, group_name="pg0")
    t = _spyre(_int_tensor(2, 64))
    assert comm.all_gather(t, dim=0) is sentinel
    assert seen["args"] == (t, 0)


def test_all_gather_uses_list_form_while_compiling_without_group_name(monkeypatch):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        SpyreCommunicator,
        "_all_gather_compiled",
        lambda self, input_, dim: pytest.fail("compiled path taken without a group name"),
    )
    fake = _FakeAllGather()
    monkeypatch.setattr(sc, "dist", type("_Dist", (), {"all_gather": staticmethod(fake)}))
    comm = _communicator(world_size=2, group_name=None)
    t = _spyre(_int_tensor(8, 64))
    out = comm.all_gather(t, dim=0)
    assert len(fake.seen) == 1
    assert out.shape == (16, 64)


# --- eager list-form: aligned dims ---------------------------------------------


def test_all_gather_eager_aligned_dim_concatenates_rank_shards(monkeypatch):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    fake = _FakeAllGather()
    monkeypatch.setattr(sc, "dist", type("_Dist", (), {"all_gather": staticmethod(fake)}))
    comm = _communicator(world_size=2)
    cpu = _int_tensor(8, 64)  # dim 0 is a multiple of 64
    t = _spyre(cpu)
    out = comm.all_gather(t, dim=0)
    assert fake.seen[0].is_contiguous()
    expected = torch.cat([cpu, cpu + 8], dim=0)
    torch.testing.assert_close(out.cpu(), expected)


# --- eager list-form: unaligned dims (the pad/strip round-trip) -----------------


def test_all_gather_eager_pads_dim0_to_the_alignment_and_strips_it(monkeypatch):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    fake = _FakeAllGather()
    monkeypatch.setattr(sc, "dist", type("_Dist", (), {"all_gather": staticmethod(fake)}))
    comm = _communicator(world_size=2)
    cpu = _int_tensor(5, 64)  # pad 59 rows up to the alignment
    t = _spyre(cpu)
    out = comm.all_gather(t, dim=0)

    padded = fake.seen[0].cpu()
    assert padded.shape == (ALIGN, 64)
    torch.testing.assert_close(padded[:5], cpu)
    assert torch.equal(padded[5:], torch.zeros_like(padded[5:]))
    expected = torch.cat([cpu, cpu + 8], dim=0)
    torch.testing.assert_close(out.cpu(), expected)


def test_all_gather_eager_pads_an_inner_dim_of_a_3d_tensor(monkeypatch):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    fake = _FakeAllGather()
    monkeypatch.setattr(sc, "dist", type("_Dist", (), {"all_gather": staticmethod(fake)}))
    comm = _communicator(world_size=2)
    cpu = _int_tensor(2, 7, 16)  # dim 1 unpadded: pad must land on dim 1, not 2
    t = _spyre(cpu)
    out = comm.all_gather(t, dim=1)

    padded = fake.seen[0].cpu()
    assert padded.shape == (2, ALIGN, 16)
    torch.testing.assert_close(padded[:, :7], cpu)
    torch.testing.assert_close(out.cpu(), torch.cat([cpu, cpu + 8], dim=1))


def test_all_gather_eager_pads_the_last_dim_by_default(monkeypatch):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    fake = _FakeAllGather()
    monkeypatch.setattr(sc, "dist", type("_Dist", (), {"all_gather": staticmethod(fake)}))
    comm = _communicator(world_size=2)
    cpu = _int_tensor(4, 7)  # default dim=-1
    t = _spyre(cpu)
    out = comm.all_gather(t)

    padded = fake.seen[0].cpu()
    assert padded.shape == (4, ALIGN)
    torch.testing.assert_close(padded[:, :7], cpu)
    torch.testing.assert_close(out.cpu(), torch.cat([cpu, cpu + 8], dim=1))

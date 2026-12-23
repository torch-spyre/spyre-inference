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

"""Bin-packing (SPYRE_ENCODER_BINPACK): the planner's one path and admission's guarantee."""

from types import SimpleNamespace

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.v1.attention.backends import spyre_encoder_attn as enc
from spyre_inference.v1.core.scheduler import TorchSpyreScheduler

pytestmark = pytest.mark.attention

NEG = torch.finfo(torch.float16).min / 2


def _metadata(lens: list[int], causal: bool = False) -> SimpleNamespace:
    starts = [0]
    for n in lens:
        starts.append(starts[-1] + n)
    return SimpleNamespace(
        query_start_loc=torch.tensor(starts, dtype=torch.int32),
        seq_lens=torch.tensor(lens, dtype=torch.int32),
        num_actual_tokens=starts[-1],
        num_seqs=len(lens),
        apply_causal_mask=causal,
    )


def _plan(lens, rectangles, packed=(), causal=False):
    return enc.build_encoder_plan(
        _metadata(lens, causal),
        rectangles=rectangles,
        width_cap_for={},
        device=torch.device("cpu"),
        dtype=torch.float16,
        batched=True,
        packed_rectangles=packed,
        binpack=True,
    )


@pytest.fixture(autouse=True)
def _inline(monkeypatch):
    monkeypatch.setattr(enc, "encoder_inline_active", lambda: True)


def _attends(plan) -> torch.Tensor:
    return plan.mask[:, 0] == 0


def test_one_request_per_lane_keeps_the_key_pad_mask():
    plan = _plan([300, 200], [(512, 4), (2048, 1)], packed=[(512, 4)])
    assert isinstance(plan, enc.EncoderRectPlan)
    assert (plan.extent, plan.width, plan.row_starts) == (512, 4, None)
    assert plan.mask.shape == (4, 1, 1, 512)


def test_one_lane_rectangle_keeps_the_key_pad_mask():
    plan = _plan([1500], [(2048, 1)])
    assert isinstance(plan, enc.EncoderRectPlan)
    assert plan.mask.shape == (1, 1, 1, 2048)


def test_batch_wider_than_the_rectangle_shares_lanes():
    plan = _plan([5, 3, 4], [(8, 2)], packed=[(8, 2)])
    assert isinstance(plan, enc.EncoderRectPlan)
    assert plan.row_starts == [0, 5, 8]
    assert plan.mask.shape == (2, 1, 8, 8)
    attends = _attends(plan)
    assert attends[0, 5:8, 5:8].all() and not attends[0, 5:8, :5].any()
    assert not attends[0, :5, 5:8].any()


def test_causal_batch_packs_under_a_causal_block_mask():
    plan = _plan([5, 3, 4], [(8, 2)], packed=[(8, 2)], causal=True)
    assert isinstance(plan, enc.EncoderRectPlan)
    attends = _attends(plan)
    lower = torch.ones(3, 3, dtype=torch.bool).tril()
    assert torch.equal(attends[0, 5:8, 5:8], lower)
    assert not attends[0, 5:8, :5].any()
    assert torch.equal(attends[1, :4, :4], torch.ones(4, 4, dtype=torch.bool).tril())


def test_only_a_packing_rectangle_shares_lanes():
    # Without a packing rectangle the batch does not bin-pack, whatever rectangles exist.
    assert isinstance(_plan([5, 3, 4], [(8, 2)]), list)


def test_a_request_longer_than_the_packing_lanes_never_shares_one():
    # 700 tokens need the 1024 lanes, which only take one request each.
    plan = _plan([700, 100, 100], [(512, 4), (1024, 2)], packed=[(512, 4)])
    assert isinstance(plan, list)


def test_unpackable_step_falls_back_to_ragged_groups():
    plan = _plan([400] * 5, [(512, 4)], packed=[(512, 4)])
    assert isinstance(plan, list)


def test_a_lane_holds_one_segment_id_fewer_than_the_table():
    from spyre_inference.v1.worker.spyre_shape_bucketer import (
        ENCODER_LANE_SEGMENTS,
        encoder_pack,
    )

    full = ENCODER_LANE_SEGMENTS - 1
    assert encoder_pack([1] * full, [(64, 2)]) is not None
    starts = encoder_pack([1] * (full + 1), [(64, 2)])[2]
    assert max(sum(1 for s in starts if s // 64 == lane) for lane in (0, 1)) == full
    assert encoder_pack([1] * (2 * full + 1), [(64, 2)]) is None


@pytest.mark.skipif(not spyre_available(), reason="needs a Spyre device")
@pytest.mark.parametrize("causal", [False, True])
def test_device_block_mask_matches_the_host(causal):
    extent, width, lens, starts = 128, 4, [100, 28, 64, 40, 80], [0, 100, 128, 192, 256]
    host = enc.encoder_block_mask(extent, width, lens, starts, torch.float16, causal)
    device = enc.encoder_block_mask_on(
        extent, width, lens, starts, torch.float16, torch.device("spyre"), causal
    ).cpu()
    real = torch.zeros(width * extent, dtype=torch.bool)
    for start, n in zip(starts, lens):
        real[start : start + n] = True
    rows = real.view(width, extent)
    # Pad rows differ by design (key 0 on the host, each other here).
    torch.testing.assert_close(device[:, 0][rows], host[:, 0][rows])


# The kernel as a step runs it: the planner's mask built on the device, fp16, compiled as the
# block graph compiles it (fullgraph, which the tiled loop needs).
_rect_kernel = torch.compile(enc._encoder_rect_kernel, dynamic=False, fullgraph=True)


@pytest.mark.skipif(not spyre_available(), reason="needs a Spyre device")
@pytest.mark.parametrize(
    ("lens", "rect", "heads", "causal"),
    [
        ([300, 180, 250, 200, 150, 120, 90, 60, 40, 30], (512, 4), 12, False),
        ([300, 180, 250, 200, 150, 120, 90, 60, 40, 30], (512, 4), 16, False),  # tiled
        ([77, 9, 40, 66, 12, 77, 30, 55] * 3, (128, 16), 8, True),
    ],
    ids=["bidirectional-512x4", "bidirectional-512x4-tiled", "causal-128x16"],
)
def test_packed_kernel_on_device_matches_each_request_alone(monkeypatch, lens, rect, heads, causal):
    from spyre_inference import envs

    monkeypatch.setattr(envs, "SPYRE_ENCODER_OWN_ATTN", True)
    spyre = torch.device("spyre")
    plan = enc.build_encoder_plan(
        _metadata(lens, causal),
        rectangles=[rect],
        width_cap_for={},
        device=spyre,
        dtype=torch.float16,
        batched=True,
        packed_rectangles=[rect],
        binpack=True,
    )
    assert isinstance(plan, enc.EncoderRectPlan) and plan.row_starts is not None
    extent, width = rect
    torch.manual_seed(0)
    q, k, v = (torch.randn(width * extent, heads, 64, dtype=torch.float16) for _ in range(3))
    out = _rect_kernel(
        q.to(spyre), k.to(spyre), v.to(spyre), plan.mask, 0.125, width, extent, heads, heads, 64
    ).cpu()
    for start, n in zip(plan.starts, lens):
        rows = slice(start, start + n)
        ref = torch.nn.functional.scaled_dot_product_attention(
            *(t[rows].float().transpose(0, 1) for t in (q, k, v)), is_causal=causal, scale=0.125
        ).transpose(0, 1)
        torch.testing.assert_close(out[rows].float(), ref, atol=2e-2, rtol=2e-2)


def _admission(running, waiting, rectangles, packed, bodies, max_active=32):
    scheduler = TorchSpyreScheduler.__new__(TorchSpyreScheduler)
    request = lambda n: SimpleNamespace(num_prompt_tokens=n, num_computed_tokens=0)  # noqa: E731
    scheduler.running = [request(n) for n in running]
    scheduler.waiting = [request(n) for n in waiting]
    scheduler.max_num_active_reqs = max_active
    scheduler._encoder_tables = SimpleNamespace(
        rectangles=rectangles, packed=packed, budgets=bodies
    )
    return scheduler._packed_admission_cap()


def test_admission_packs_into_the_body_the_step_pads_to():
    # Five 400s fit a 4096-row (512, 8) but pad to the 2048-row body, whose (512, 4) holds four.
    rectangles = [(512, 4), (512, 8), (1024, 4)]
    assert _admission([], [400] * 5, rectangles, [(512, 4), (512, 8)], (2048, 4096)) == 4


def test_admission_counts_running_requests():
    assert _admission([500], [500, 500, 500, 100], [(512, 4)], [(512, 4)], (2048,)) == 4


def test_admission_leaves_a_packable_queue_alone():
    assert _admission([], [100] * 8, [(512, 4)], [(512, 4)], (2048,)) is None


def test_admission_without_a_packing_rectangle_keeps_one_request_per_lane():
    assert _admission([], [100] * 8, [(512, 4)], [], (2048,)) == 4


def test_admission_lets_long_requests_lie_one_per_lane():
    # Two 1500s take the (2048, 2) lanes of the 4096 body; a 900 then has no lane left and is
    # too long for the packing lanes.
    rectangles = [(512, 4), (2048, 1), (512, 8), (2048, 2)]
    assert _admission([], [1500, 1500, 900], rectangles, [(512, 4), (512, 8)], (2048, 4096)) == 2


def _tables(max_model_len, max_num_batched_tokens=2048):
    from spyre_inference.v1.worker.spyre_shape_bucketer import _encoder_shape_tables

    return _encoder_shape_tables(max_model_len, max_num_batched_tokens, 32, None, binpack=True)


def test_a_step_admission_would_not_form_splits_into_runs_that_fit():
    from spyre_inference.v1.worker.spyre_shape_bucketer import encoder_step_fits, encoder_step_parts

    tables = _tables(512)
    # Five 400s: no 512-row lane holds two, and the 2048-row body has four.
    assert not encoder_step_fits([400] * 5, tables)
    assert encoder_step_parts([400] * 5, tables) == [(0, 4), (4, 5)]
    assert encoder_step_parts([100] * 8, tables) == [(0, 8)]  # packs whole


def test_a_split_part_may_take_a_smaller_body():
    from spyre_inference.v1.worker.spyre_shape_bucketer import encoder_step_fits, encoder_step_parts

    tables = _tables(8192, 8192)
    # Five 600s pad to the 4096-row body, whose 1024-row lanes hold four.
    assert not encoder_step_fits([600] * 5, tables)
    assert encoder_step_parts([600] * 5, tables) == [(0, 4), (4, 5)]
    assert all(encoder_step_fits(lens, tables) for lens in ([600] * 4, [600]))

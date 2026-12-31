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

"""SpyreEncoderOnlyModelState: prepare_attn picks the plan, prepare_inputs lays
the grid out for it.

The MRV2 port of tests/runtime/test_encoder_dense_grid.py's and
test_encoder_inline_dispatch.py's runner-side checks, through the
prepare_attn / prepare_inputs signatures on real InputBatches. The grid helpers
and the attention kernels themselves stay covered by those files.
"""

from copy import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState

from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionMetadataBuilder
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (
    EncoderRectPlan,
    encoder_grid,
    encoder_key_pad_mask,
)
from spyre_inference.v1.worker.spyre.model_states.encoder_only import (
    SpyreEncoderOnlyModelState,
)
from spyre_inference.v1.worker.spyre_shape_bucketer import encoder_dense_row_indices

from .state_fakes import make_config, make_input_batch

# make_config()'s shapes: rectangles (64, 8) and (128, 4) over a 512-row body.
_BUDGET = 512
_ROBERTA = SimpleNamespace(
    architectures=["XLMRobertaModel"], position_embedding_type="absolute", pad_token_id=1
)


@pytest.fixture(autouse=True)
def _clean_grid():
    encoder_grid().publish(None)
    yield
    encoder_grid().publish(None)


class _EncoderBuilder:
    """Runs the real builder's encoder-only branch, which reads nothing else off it.

    Sets ``causal`` the way upstream's encoder-only wrapper builder does: upstream's
    common metadata defaults it to True, and EncoderOnlyAttention clears it, while
    CLIP text's CausalEncoderOnlyAttention keeps it.
    """

    def __init__(self, causal: bool):
        self.causal = causal

    def build(self, common_prefix_len, common_attn_metadata, **kwargs):
        common = copy(common_attn_metadata)
        common.causal = self.causal
        fake_self = SimpleNamespace(
            _encoder_only=True, _mixed_windows=None, block_size=64, num_kv_heads=1, num_heads=4
        )
        return SpyreAttentionMetadataBuilder.build(
            fake_self,  # ty: ignore[invalid-argument-type]
            common_prefix_len,
            common,
        )


def _state(causal: bool = False, **config_kwargs) -> SpyreEncoderOnlyModelState:
    state = SpyreEncoderOnlyModelState(
        make_config(**config_kwargs),  # ty: ignore[invalid-argument-type]
        nn.Module(),
        None,
        torch.device("cpu"),
        torch.device("cpu"),
    )
    builder = _EncoderBuilder(causal)
    group = SimpleNamespace(layer_names=["enc.0", "enc.1"], get_metadata_builder=lambda _: builder)
    state.encoder_attn_groups = [group]  # ty: ignore[invalid-assignment]
    return state


def _plan(state, batch):
    return state.prepare_attn(
        batch,
        CUDAGraphMode.NONE,
        block_tables=(),
        slot_mappings=torch.empty(0, batch.num_tokens_after_padding, dtype=torch.int64),
        attn_groups=[],
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
    )


def _step(state, batch):
    """One MRV2 step's model-state calls, in execute_model's order."""
    attn_metadata = _plan(state, batch)
    return attn_metadata, state.prepare_inputs(batch, req_states=None)


@pytest.mark.parametrize("query_lens", [[64, 64], [1, 64, 32], [10], [7, 1, 63, 64]])
def test_rectangle_lays_every_real_token_on_its_grid_row(query_lens):
    state = _state()
    batch = make_input_batch(query_lens, num_tokens_after_padding=_BUDGET)
    attn_metadata, inputs = _step(state, batch)

    plan = state.encoder_plan
    assert plan is not None and plan.is_rectangular
    assert plan.grid == (64, 8, query_lens, [i * 64 for i in range(len(query_lens))])
    assert inputs["input_ids"].shape[0] == _BUDGET
    rows = encoder_dense_row_indices(query_lens, 64)
    assert torch.equal(inputs["input_ids"][rows], batch.input_ids[: sum(query_lens)])
    assert torch.equal(inputs["positions"][rows], batch.positions[: sum(query_lens)])
    # Every layer runs the same plan, and the traced forward reads its mask.
    assert {id(md.encoder_plan) for md in attn_metadata.values()} == {id(plan.attn_plan)}
    assert encoder_grid().mask is plan.attn_plan.mask


def test_real_pad_continues_positions_and_batch_pad_uses_the_pad_token():
    state = _state(hf_config=SimpleNamespace(pad_token_id=9))
    _, inputs = _step(state, make_input_batch([4, 2], num_tokens_after_padding=_BUDGET))
    ids, positions = inputs["input_ids"], inputs["positions"]
    assert ids[:4].tolist() == [1, 2, 3, 4]
    assert positions[:8].tolist() == list(range(8))
    assert ids[4:64].unique().tolist() == [9]
    assert ids[128:].unique().tolist() == [9]
    assert int(positions.max()) == 63


def test_rectangle_rows_follow_the_plan_not_the_body_order():
    """A longer request picks the 128-wide rectangle; the grid follows it."""
    state = _state()
    _, inputs = _step(state, make_input_batch([100, 5], num_tokens_after_padding=_BUDGET))
    assert state.encoder_plan.grid == (128, 4, [100, 5], [0, 128])
    assert inputs["input_ids"][128:133].tolist() == list(range(101, 106))


def test_token_types_follow_the_same_rows_as_the_ids():
    """Left packed, every sequence past the first pairs with another's tokens, and
    silently: the buffer still matches input_ids in shape."""
    query_lens = [4, 3, 2]
    state = _state()
    for i, n in enumerate(query_lens):
        state.token_type_ids[f"req_{i}"] = torch.full((n,), i % 2, dtype=torch.int32)
    _, inputs = _step(state, make_input_batch(query_lens, num_tokens_after_padding=_BUDGET))

    types = inputs["token_type_ids"]
    assert types.shape == inputs["input_ids"].shape
    assert types[:64].tolist() == [0] * 64
    assert types[64:67].tolist() == [1, 1, 1]
    assert types[67:128].sum() == 0, "sequence 1's pad rows must not carry its segment"
    assert types[128:130].tolist() == [0, 0]


def test_roberta_offset_lands_on_the_grid():
    state = _state(hf_config=_ROBERTA)
    _, inputs = _step(state, make_input_batch([3], num_tokens_after_padding=_BUDGET))
    assert inputs["positions"][:5].tolist() == [2, 3, 4, 5, 6]
    assert inputs["positions"][64:67].tolist() == [2, 3, 4]


def test_roberta_offset_on_the_packed_path():
    state = _state(hf_config=_ROBERTA)
    batch = make_input_batch([3, 2])  # not padded to the budget: ragged
    _, inputs = _step(state, batch)
    assert not state.encoder_plan.is_rectangular
    assert inputs["positions"].tolist() == [2, 3, 4, 2, 3]
    assert "input_ids" not in inputs


@pytest.mark.parametrize(
    ("query_lens", "padded", "force_ragged"),
    [
        ([3, 2], 5, False),  # no bucketer: the body is not the budget
        ([100] * 5, _BUDGET, False),  # too wide for the 128-long rectangle
        ([3, 2], _BUDGET, True),  # warmup forcing the ragged path
    ],
    ids=["unpadded", "too-wide", "forced"],
)
def test_ragged_steps_keep_the_body_packed(query_lens, padded, force_ragged):
    state = _state()
    batch = make_input_batch(query_lens, num_tokens_after_padding=padded)
    with state.forced_plan(ragged=force_ragged):
        attn_metadata, inputs = _step(state, batch)

    plan = state.encoder_plan
    assert plan is not None and not plan.is_rectangular and plan.grid is None
    assert inputs == {}
    assert encoder_grid().mask is None, "the ragged path must never be traced in"
    assert all(isinstance(md.encoder_plan, list) for md in attn_metadata.values())


def _mm_state(monkeypatch, embeds: torch.Tensor) -> SpyreEncoderOnlyModelState:
    monkeypatch.setattr(
        EncoderOnlyModelState, "prepare_inputs_embeds", lambda self, *args: embeds, raising=False
    )
    state = _state()
    state.supports_mm_inputs = True
    state.encoder_cache = None  # ty: ignore[invalid-assignment]
    return state


def _mm_step(state, batch):
    """execute_model's order: prepare_attn, prepare_inputs_embeds, then prepare_inputs."""
    _plan(state, batch)
    embeds = state.prepare_inputs_embeds({}, batch, req_states=None)  # ty: ignore[invalid-argument-type]
    state.prepare_inputs(batch, req_states=None)
    return embeds


def test_multimodal_plans_a_fitting_batch_rectangular(monkeypatch):
    state = _mm_state(monkeypatch, torch.zeros(_BUDGET, 4))
    _step(state, make_input_batch([3, 2], num_tokens_after_padding=_BUDGET))
    assert state.encoder_plan.is_rectangular
    assert state.encoder_plan.grid == (64, 8, [3, 2], [0, 64])


def test_multimodal_embeds_land_on_the_grid_rows_of_the_staging_buffer(monkeypatch):
    """Pad rows read row 0."""
    query_lens = [7, 1, 63]
    packed = torch.arange(_BUDGET, dtype=torch.float32).unsqueeze(1).repeat(1, 4)
    buffer = packed.clone()
    state = _mm_state(monkeypatch, buffer)
    out = _mm_step(state, make_input_batch(query_lens, num_tokens_after_padding=_BUDGET))

    assert out is buffer
    rows = encoder_dense_row_indices(query_lens, 64)
    assert torch.equal(buffer[rows], packed[: sum(query_lens)])
    pad = torch.ones(_BUDGET, dtype=torch.bool)
    pad[rows] = False
    assert buffer[pad].unique().tolist() == [0.0]


def test_multimodal_ragged_embeds_stay_packed(monkeypatch):
    embeds = torch.randn(_BUDGET, 4)
    packed = embeds.clone()
    state = _mm_state(monkeypatch, embeds)
    with state.forced_plan(ragged=True):
        assert _mm_step(state, make_input_batch([3, 2], num_tokens_after_padding=_BUDGET)) is embeds
    assert _mm_step(state, make_input_batch([3, 2])) is embeds  # unpadded: no plan fits
    assert torch.equal(embeds, packed)


def test_multimodal_embeds_of_another_batch_stay_packed(monkeypatch):
    """A batch prepare_attn did not plan (profile_run) must not take the last grid."""
    embeds = torch.randn(_BUDGET, 4)
    state = _mm_state(monkeypatch, embeds)
    _step(state, make_input_batch([3, 2], num_tokens_after_padding=_BUDGET))
    other = make_input_batch([3, 2], num_tokens_after_padding=_BUDGET)
    packed = embeds.clone()
    assert state.prepare_inputs_embeds({}, other, req_states=None) is embeds  # ty: ignore[invalid-argument-type]

    state = _mm_state(monkeypatch, embeds)
    assert state.encoder_plan is None
    assert state.prepare_inputs_embeds({}, other, req_states=None) is embeds  # ty: ignore[invalid-argument-type]
    assert torch.equal(embeds, packed)


def test_a_batch_without_prepare_attn_does_not_inherit_the_last_grid():
    """MRV2's profile_run skips attention, so prepare_attn never sees its batch."""
    state = _state()
    _step(state, make_input_batch([3, 2], num_tokens_after_padding=_BUDGET))
    assert encoder_grid().mask is not None

    dummy = make_input_batch([_BUDGET // 8] * 8)
    inputs = state.prepare_inputs(dummy, req_states=None)  # ty: ignore[invalid-argument-type]
    assert inputs == {}
    assert state.encoder_plan is None
    assert encoder_grid().mask is None


@pytest.mark.parametrize("causal", [False, True], ids=["bidirectional", "causal"])
@pytest.mark.parametrize("forced", [False, True], ids=["real", "forced"])
def test_the_mask_follows_the_groups_causality(causal, forced):
    """A bidirectional encoder must not get a causal mask, and CLIP text's causal one
    must not lose it, on real steps and on warmup's forced rectangles alike."""
    state = _state(causal=causal)
    if forced:
        query_lens = [64] * 8
        with state.forced_plan(rect=(64, 8)):
            _step(state, make_input_batch([_BUDGET // 8] * 8))
    else:
        query_lens = [3, 1, 2]
        _step(state, make_input_batch(query_lens, num_tokens_after_padding=_BUDGET))

    plan = state.encoder_plan.attn_plan
    assert isinstance(plan, EncoderRectPlan)
    kv_lens = query_lens + [1] * (plan.width - len(query_lens))
    expected = encoder_key_pad_mask(plan.extent, kv_lens, torch.float16, causal)
    assert torch.equal(plan.mask, expected)


class TestForcedWarmupPlan:
    """The plan warmup declares per rectangle, which the dummy batch cannot produce.

    Upstream's dummy batch splits its tokens evenly over max_num_seqs, so it only
    ever lands on the shortest rectangle.
    """

    @pytest.mark.parametrize(("extent", "width"), [(64, 8), (128, 4)])
    def test_forced_rectangle_is_an_identity_grid(self, extent, width):
        state = _state()
        dummy = make_input_batch([_BUDGET // 8] * 8)
        with state.forced_plan(rect=(extent, width)):
            _, inputs = _step(state, dummy)

        plan = state.encoder_plan
        assert isinstance(plan.attn_plan, EncoderRectPlan)
        assert plan.grid == (extent, width, [extent] * width, [i * extent for i in range(width)])
        # sum(query_lens) is the body, so the dummy's own buffers pass through.
        assert torch.equal(inputs["input_ids"], dummy.input_ids)
        assert torch.equal(inputs["positions"], dummy.positions)

    @pytest.mark.parametrize("rect", [(64, 4), (8, 64)], ids=["undeclared", "transposed"])
    def test_only_a_declared_rectangle_can_be_forced(self, rect):
        """(extent, width): a transposed pair has the right area but is not declared."""
        with pytest.raises(ValueError, match="not a declared"), _state().forced_plan(rect=rect):
            pass

    def test_forced_rectangle_must_fill_the_body(self):
        state = _state()
        with state.forced_plan(rect=(64, 8)), pytest.raises(RuntimeError, match="512 rows"):
            _step(state, make_input_batch([64] * 4))

    def test_multimodal_accepts_a_forced_rectangle(self):
        """Serving puts multimodal steps on the rectangle too, so warmup traces it."""
        state = _state()
        state.supports_mm_inputs = True
        state.encoder_cache = None  # ty: ignore[invalid-assignment]
        with state.forced_plan(rect=(64, 8)):
            _step(state, make_input_batch([_BUDGET // 8] * 8))
        assert state.encoder_plan.grid == (64, 8, [64] * 8, [i * 64 for i in range(8)])

    def test_forced_rectangle_wins_over_forced_ragged(self):
        state = _state()
        with state.forced_plan(rect=(64, 8), ragged=True):
            _step(state, make_input_batch([_BUDGET // 8] * 8))
        assert state.encoder_plan.is_rectangular

    def test_forcing_ends_with_the_block_even_on_error(self):
        """A real step after warmup plans from its own shape again."""
        state = _state()
        with pytest.raises(KeyError), state.forced_plan(rect=(64, 8), ragged=True):
            raise KeyError("warmup failed")
        _step(state, make_input_batch([100, 5], num_tokens_after_padding=_BUDGET))
        assert state.encoder_plan.grid == (128, 4, [100, 5], [0, 128])


class _MaskedModel(nn.Module):
    """Records CLIP's spyre_align_token_mask calls (models/clip.py)."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def spyre_align_token_mask(self, num_tokens, grid):
        self.calls.append((num_tokens, grid))


@pytest.mark.parametrize("padded", [5, _BUDGET], ids=["packed", "rectangle"])
def test_a_masking_model_gets_its_mask_aligned_to_the_body(padded):
    """As V1's _preprocess does: the real token count, and the grid when there is one."""
    state = _state()
    state.model = _MaskedModel()
    _step(state, make_input_batch([3, 2], num_tokens_after_padding=padded))
    assert state.model.calls == [(5, state.encoder_plan.grid)]
    assert (state.encoder_plan.grid is None) == (padded == 5)


def test_eager_groups_ragged_requests_one_by_one():
    batch = make_input_batch([64, 64, 64], num_tokens_after_padding=192)
    compiled, eager = _state(), _state(compiled=False)
    _step(compiled, batch)
    _step(eager, batch)
    compiled_groups, eager_groups = compiled.encoder_plan.attn_plan, eager.encoder_plan.attn_plan
    assert isinstance(compiled_groups, list) and isinstance(eager_groups, list)
    assert [g.group for g in compiled_groups] == [2, 1]
    assert [g.group for g in eager_groups] == [1, 1, 1]


class TestLongContextBodyTiers:
    """An 8K model has bodies 2048, 4096 and 8192. A step uses the rectangle of
    the body it was padded to, the same rule as the V1 runner."""

    def _state(self):
        return _state(max_model_len=8192, max_num_seqs=4, max_num_batched_tokens=8192)

    def test_a_short_step_uses_the_2048_rectangle(self):
        state = self._state()
        _step(state, make_input_batch([100], num_tokens_after_padding=2048))
        assert state.encoder_plan.grid == (128, 16, [100], [0])

    def test_one_document_past_2k_uses_the_4k_rectangle(self):
        state = self._state()
        _step(state, make_input_batch([3000], num_tokens_after_padding=4096))
        assert state.encoder_plan.grid == (4096, 1, [3000], [0])

    def test_one_document_past_4k_uses_the_8k_rectangle(self):
        state = self._state()
        _step(state, make_input_batch([5000], num_tokens_after_padding=8192))
        assert state.encoder_plan.grid == (8192, 1, [5000], [0])

    def test_three_long_documents_stay_ragged(self):
        """Three sequences of extent 4096 do not fit that rectangle (width 2).

        2500 each is 7500 tokens, so the batch fits in the 8192 body. Three sequences
        of 3000 would be 9000 tokens and cannot be padded down to 8192.
        """
        state = self._state()
        _step(state, make_input_batch([2500, 2500, 2500], num_tokens_after_padding=8192))
        assert not state.encoder_plan.is_rectangular

    def test_a_forced_smaller_tier_fills_that_body(self):
        state = self._state()
        dummy = make_input_batch([128] * 16, num_tokens_after_padding=2048)
        with state.forced_plan(rect=(128, 16)):
            _step(state, dummy)
        assert state.encoder_plan.grid == (128, 16, [128] * 16, [i * 128 for i in range(16)])

    def test_a_forced_smaller_tier_rejects_another_body(self):
        state = self._state()
        with state.forced_plan(rect=(128, 16)), pytest.raises(RuntimeError, match="2048 rows"):
            _step(state, make_input_batch([8192], num_tokens_after_padding=8192))


def test_dispatch_stats_count_each_path():
    state = _state()
    _step(state, make_input_batch([3, 2], num_tokens_after_padding=_BUDGET))
    _step(state, make_input_batch([3, 2]))
    stats = state.dispatch_stats
    assert (stats.rect_steps, stats.ragged_steps) == (1, 1)
    assert (stats.real_tokens, stats.body_rows, stats.seqs) == (10, _BUDGET + 5, 4)


class TestBinpackedSteps:
    """``SPYRE_ENCODER_BINPACK`` with attention traced in: a batch that fits one request per
    lane keeps the key-pad mask, a wider one shares the packing rectangle's lanes."""

    @pytest.fixture(autouse=True)
    def _binpack(self, monkeypatch):
        from spyre_inference.v1.attention.backends import spyre_encoder_attn as enc

        monkeypatch.setenv("SPYRE_ENCODER_BINPACK", "1")
        monkeypatch.setattr(enc, "encoder_inline_active", lambda: True)

    def _state(self, max_num_seqs: int = 32):
        return _state(max_model_len=512, max_num_seqs=max_num_seqs, max_num_batched_tokens=2048)

    def test_four_requests_lie_one_per_lane_under_the_key_pad_mask(self):
        state = self._state()
        _step(state, make_input_batch([300, 200, 100, 50], num_tokens_after_padding=2048))
        assert state.encoder_plan.grid == (512, 4, [300, 200, 100, 50], [0, 512, 1024, 1536])
        assert state.encoder_plan.attn_plan.mask.shape == (4, 1, 1, 512)

    def test_five_requests_share_lanes_under_the_block_mask(self):
        state = self._state()
        lens = [300, 200, 100, 50, 40]
        _, inputs = _step(state, make_input_batch(lens, num_tokens_after_padding=2048))
        assert state.encoder_plan.grid == (512, 4, lens, [0, 300, 512, 612, 662])
        assert state.encoder_plan.attn_plan.mask.shape == (4, 1, 512, 512)
        assert inputs["input_ids"][300:500].tolist() == list(range(301, 501))

    def test_a_rectangle_without_packing_cannot_be_forced_packed(self):
        state = self._state(max_num_seqs=4)
        with (
            pytest.raises(ValueError, match="not a packing rectangle"),
            state.forced_plan(rect=(512, 4), packed=True),
        ):
            pass

    def test_a_step_that_fits_no_rectangle_runs_as_parts(self):
        from spyre_inference.v1.worker.spyre.model_states.encoder_plan import EncoderStepParts
        from spyre_inference.v1.worker.spyre.model_wrapper import ENCODER_PARTS

        state = self._state()
        lens = [400] * 5  # no 512-row lane holds two, and the body has four
        attn_metadata, inputs = _step(state, make_input_batch(lens, num_tokens_after_padding=2048))
        parts = state.encoder_plan.attn_plan
        assert isinstance(parts, EncoderStepParts) and parts.spans == [(0, 4), (4, 5)]
        assert state.encoder_plan.grid is None  # pooling reads the joined body, packed
        assert all(md.encoder_plan is parts for md in attn_metadata.values())
        first, second = inputs[ENCODER_PARTS]
        assert first.inputs["input_ids"][512:912].tolist() == list(range(401, 801))
        assert second.inputs["input_ids"][:400].tolist() == list(range(1601, 2001))
        assert second.inputs["positions"][:400].tolist() == list(range(400))

    def test_the_wrapper_joins_the_parts_in_request_order(self):
        from spyre_inference.v1.worker.spyre.model_wrapper import ENCODER_PARTS, _SpyreModelWrapper

        class Echo(nn.Module):
            def forward(self, input_ids, positions, **kwargs):
                return input_ids.to(torch.float16).unsqueeze(1)

        state = self._state()
        batch = make_input_batch([400] * 5, num_tokens_after_padding=2048)
        _, inputs = _step(state, batch)
        wrapper = _SpyreModelWrapper(Echo(), torch.device("cpu"), model_dtype=torch.float16)
        # execute_model's defaults, which prepare_inputs overrides.
        hidden = wrapper(**{"input_ids": batch.input_ids, "positions": batch.positions, **inputs})
        assert ENCODER_PARTS in inputs and hidden.shape == (2048, 1)
        assert hidden[:2000, 0].tolist() == list(range(1, 2001))
        assert not hidden[2000:].any()

    def test_a_split_multimodal_step_reads_each_part_from_the_step_buffer(self, monkeypatch):
        from spyre_inference.v1.worker.spyre.model_wrapper import ENCODER_PARTS

        buffer = torch.arange(2048, dtype=torch.float32).unsqueeze(1)
        packed = buffer.clone()
        monkeypatch.setattr(
            EncoderOnlyModelState, "prepare_inputs_embeds", lambda self, *a: buffer, raising=False
        )
        state = self._state()
        state.supports_mm_inputs = True
        state.encoder_cache = None  # ty: ignore[invalid-assignment]
        batch = make_input_batch([400] * 5, num_tokens_after_padding=2048)
        _plan(state, batch)
        state.prepare_inputs_embeds({}, batch, req_states=None)  # ty: ignore[invalid-argument-type]
        first, second = state.prepare_inputs(batch, req_states=None)[ENCODER_PARTS]
        # Out of order on purpose: each part was gathered before any overwrote the buffer.
        second.before()
        assert torch.equal(second.inputs["inputs_embeds"][:400], packed[1600:2000])
        first.before()
        rows = encoder_dense_row_indices([400] * 4, 512)
        assert torch.equal(first.inputs["inputs_embeds"][rows], packed[:1600])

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

"""SpyreEncoderOnlyModelState: prepare_attn plans the step, prepare_inputs lays the batch
out on tile boundaries for it.

Through the prepare_attn / prepare_inputs signatures on real InputBatches. The layout
helpers and the attention kernels themselves are covered by
tests/runtime/test_encoder_layout.py and tests/attention/test_spyre_encoder_attn.py.
"""

from copy import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState

from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionMetadataBuilder
from spyre_inference.v1.worker.spyre.model_states.encoder_only import (
    SpyreEncoderOnlyModelState,
)
from spyre_inference.v1.worker.spyre_shape_bucketer import EncoderRows

from .state_fakes import make_config, make_input_batch

# make_config()'s body: 512 rows, eight tiles.
_BUDGET = 512
_ROBERTA = SimpleNamespace(
    architectures=["XLMRobertaModel"], position_embedding_type="absolute", pad_token_id=1
)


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
        fake_self = SimpleNamespace(_encoder_only=True, block_size=64, num_kv_heads=1, num_heads=4)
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
def test_every_real_token_lands_on_its_tile_row(query_lens):
    state = _state()
    batch = make_input_batch(query_lens, num_tokens_after_padding=_BUDGET)
    _, inputs = _step(state, batch)
    layout = state.encoder_plan.layout
    assert layout == EncoderRows.tiles(query_lens, _BUDGET)
    rows = layout.dense_rows()
    total = sum(query_lens)
    assert torch.equal(inputs["input_ids"][rows].cpu(), batch.input_ids[:total].cpu())


def test_pad_rows_continue_positions_and_trailing_rows_use_the_pad_token():
    state = _state()
    _, inputs = _step(state, make_input_batch([3, 2], num_tokens_after_padding=_BUDGET))
    pos = inputs["positions"].tolist()
    assert pos[:8] == [0, 1, 2, 3, 4, 5, 6, 7] and pos[64:67] == [0, 1, 2]
    assert pos[128:131] == [0, 1, 2], "rows past the last request restart every tile"
    assert inputs["input_ids"][3:64].unique().tolist() == [0]


def test_token_types_follow_the_same_rows_as_the_ids():
    state = _state()
    batch = make_input_batch([3, 70], num_tokens_after_padding=_BUDGET)
    attn_metadata = _plan(state, batch)
    del attn_metadata
    types = torch.cat([torch.zeros(3), torch.ones(70)]).to(torch.int64)
    original = EncoderOnlyModelState.prepare_inputs

    def with_types(self, input_batch, req_states):
        inputs = original(self, input_batch, req_states)
        inputs["token_type_ids"] = torch.cat([types, torch.zeros(_BUDGET - 73, dtype=torch.int64)])
        return inputs

    EncoderOnlyModelState.prepare_inputs = with_types
    try:
        inputs = state.prepare_inputs(batch, req_states=None)
    finally:
        EncoderOnlyModelState.prepare_inputs = original
    laid = inputs["token_type_ids"]
    assert laid[:3].tolist() == [0, 0, 0] and laid[64 : 64 + 70].unique().tolist() == [1]
    assert laid[3:64].unique().tolist() == [0] and laid[134:].unique().tolist() == [0]


def test_roberta_offset_lands_on_the_layout():
    state = _state(hf_config=_ROBERTA)
    _, inputs = _step(state, make_input_batch([3, 2], num_tokens_after_padding=_BUDGET))
    assert inputs["positions"][:3].tolist() == [2, 3, 4]
    assert inputs["positions"][64:66].tolist() == [2, 3]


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


def test_multimodal_embeds_land_on_the_tile_rows_of_the_staging_buffer(monkeypatch):
    """Pad rows read row 0."""
    query_lens = [7, 1, 63]
    packed = torch.arange(_BUDGET, dtype=torch.float32).unsqueeze(1).repeat(1, 4)
    buffer = packed.clone()
    state = _mm_state(monkeypatch, buffer)
    out = _mm_step(state, make_input_batch(query_lens, num_tokens_after_padding=_BUDGET))

    assert out is buffer
    rows = EncoderRows.tiles(query_lens, _BUDGET).dense_rows()
    assert torch.equal(buffer[rows], packed[: sum(query_lens)])
    pad = torch.ones(_BUDGET, dtype=torch.bool)
    pad[rows] = False
    assert buffer[pad].unique().tolist() == [0.0]


def test_multimodal_embeds_of_another_batch_stay_packed(monkeypatch):
    """A batch prepare_attn did not plan (profile_run) must not take the last layout."""
    embeds = torch.randn(_BUDGET, 4)
    state = _mm_state(monkeypatch, embeds)
    _step(state, make_input_batch([3, 2], num_tokens_after_padding=_BUDGET))
    other = make_input_batch([3, 2], num_tokens_after_padding=_BUDGET)
    packed = embeds.clone()
    assert state.prepare_inputs_embeds({}, other, req_states=None) is embeds  # ty: ignore[invalid-argument-type]
    assert torch.equal(embeds, packed)


def test_a_batch_without_prepare_attn_does_not_inherit_the_last_layout():
    """MRV2's profile_run skips attention, so prepare_attn never sees its batch."""
    state = _state()
    _step(state, make_input_batch([3, 2], num_tokens_after_padding=_BUDGET))
    dummy = make_input_batch([_BUDGET // 8] * 8)
    inputs = state.prepare_inputs(dummy, req_states=None)  # ty: ignore[invalid-argument-type]
    assert inputs == {}
    assert state.encoder_plan is None


@pytest.mark.parametrize("causal", [False, True], ids=["bidirectional", "causal"])
@pytest.mark.parametrize("forced", [False, True], ids=["real", "forced"])
def test_the_mask_follows_the_groups_causality(causal, forced):
    """A bidirectional encoder must not get a causal mask, and CLIP text's causal one must
    not lose it, on real steps and on warmup's forced plans alike. The 100-token request keeps
    the real step off the one-tile graph."""
    state = _state(causal=causal)
    batch = make_input_batch([3, 100, 2], num_tokens_after_padding=_BUDGET)
    if forced:
        with state.forced_plan():
            _step(state, make_input_batch([_BUDGET // 8] * 8))
    else:
        _step(state, batch)
    (group,) = state.encoder_plan.attn_plan.slot_groups
    # The builder fake has 4 query heads on one KV head: a causal row mask covers all 4.
    assert group.mask_by_chunk.shape[-2] == (4 * 64 if causal else 1)


def test_a_forced_plan_fills_the_body_and_ends_with_the_block():
    state = _state()
    with state.forced_plan():
        _step(state, make_input_batch([_BUDGET // 8] * 8))
        assert state.encoder_plan.layout.query_lens == (128,) * 4
    with pytest.raises(RuntimeError), state.forced_plan():
        raise RuntimeError
    _step(state, make_input_batch([3, 2], num_tokens_after_padding=_BUDGET))
    assert state.encoder_plan.layout.query_lens == (3, 2)


def test_a_step_off_the_declared_bodies_raises():
    with pytest.raises(RuntimeError, match="not a declared body"):
        _step(_state(), make_input_batch([3, 2]))


def test_a_long_request_plans_block_slots_on_a_long_context_body():
    state = _state(max_model_len=2048, max_num_batched_tokens=2048)
    _step(state, make_input_batch([1000, 60], num_tokens_after_padding=2048))
    plan = state.encoder_plan.attn_plan
    assert [g.shared for g in plan.slot_groups] == [True, False]
    assert plan.slot_groups[0].chunk_page_ids.shape[0] == 8


class _MaskedModel(nn.Module):
    """Records CLIP's spyre_align_token_mask calls (models/clip.py)."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def spyre_align_token_mask(self, num_tokens, grid):
        self.calls.append((num_tokens, grid))


@pytest.mark.parametrize("padded", [5, _BUDGET], ids=["no-plan", "planned"])
def test_a_masking_model_gets_its_mask_aligned_to_the_body(padded):
    """The real token count, and the layout when there is one."""
    state = _state()
    state.model = _MaskedModel()
    if padded == _BUDGET:
        _step(state, make_input_batch([3, 2], num_tokens_after_padding=padded))
        assert state.model.calls == [(5, state.encoder_plan.layout)]
    else:
        state.prepare_inputs(make_input_batch([3, 2]), req_states=None)  # ty: ignore[invalid-argument-type]
        assert state.model.calls == [(5, None)]


def test_dispatch_stats_count_every_planned_step():
    state = _state()
    _step(state, make_input_batch([3, 2], num_tokens_after_padding=_BUDGET))
    _step(state, make_input_batch([64], num_tokens_after_padding=_BUDGET))
    stats = state.dispatch_stats
    assert (stats.steps, stats.seqs, stats.real_tokens, stats.body_rows) == (2, 3, 69, 2 * _BUDGET)

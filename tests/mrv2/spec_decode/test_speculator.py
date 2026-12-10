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

"""spec_decode.py's overrides of upstream's DFlashSpeculator hooks, against a recording
draft model."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

from spyre_inference import envs
from spyre_inference.v1.worker.spyre import model_runner, spec_decode
from spyre_inference.v1.worker.spyre.spec_decode import (
    SpyreDFlashSpeculator,
    _DraftBatchPadding,
    padded_draft_reqs,
    verification_prefix,
)

BLOCK = 4  # one anchor and three drafts
MASK = 99


class _DraftModel:
    def __init__(self):
        self.stored: list[tuple] = []
        self.forwards: list[tuple] = []

    def combine_hidden_states(self, features):
        return features * 2

    def precompute_and_store_context_kv(self, context, positions, slots):
        self.stored.append((context.tolist(), positions.tolist(), slots.tolist()))

    def __call__(self, *, input_ids, positions):
        self.forwards.append((input_ids.tolist(), positions.tolist()))
        return torch.zeros(input_ids.shape[0], 8)

    def propose_block(self, hidden, anchor_ids, num_reqs=None, sampler=None):
        return [[a + 1 + k for k in range(BLOCK - 1)] for a in anchor_ids.tolist()]


class _Holder:
    def __init__(self):
        self.published: list[list[int]] = []

    def publish(self, slots):
        self.published.append(slots.tolist())


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def speculator(monkeypatch):
    monkeypatch.setattr(spec_decode, "convert", lambda t, device=None, dtype=None: t)
    monkeypatch.setattr(spec_decode, "set_forward_context", lambda *a, **k: _Null())
    nulls = []
    monkeypatch.setattr(spec_decode.attn_layer, "publish_null_slots", nulls.append)

    s = SpyreDFlashSpeculator.__new__(SpyreDFlashSpeculator)
    s.spyre_device = torch.device("cpu")
    s.vllm_config = None
    s.model = _DraftModel()
    s.num_query_per_req = BLOCK
    s.num_speculative_steps = BLOCK - 1
    s.max_num_reqs = 4
    s.parallel_drafting_token_id = MASK
    s.draft_tokens = torch.full((8, BLOCK - 1), -7, dtype=torch.int64)
    s.input_buffers = SimpleNamespace(
        input_ids=torch.zeros(64, dtype=torch.int32), positions=torch.zeros(64, dtype=torch.int64)
    )
    s.context_positions = torch.arange(100, 164)
    s._context_slot_mappings = torch.arange(1000, 1064).view(1, -1)
    s._context = None
    s.draft_logits = None
    s.holder = _Holder()
    group = SimpleNamespace(
        kv_cache_group_id=0,
        get_metadata_builder=lambda: SimpleNamespace(publish_slot_mapping=s.holder.publish),
    )
    s.attn_groups = [[group]]
    s.draft_kv_cache_group_id = 0
    s.block_tables = SimpleNamespace(slot_mappings=torch.arange(500, 564).view(1, -1))
    s.nulls = nulls
    return s


@pytest.mark.parametrize(
    "max_reqs,num_reqs,padded",
    [
        (8, 1, 1),
        (8, 2, 2),
        (8, 3, 4),
        (8, 5, 8),
        (8, 8, 8),
        (4, 1, 1),
        (4, 2, 2),
        (4, 3, 4),
        (4, 4, 4),
        (3, 3, 3),
        (3, 2, 2),
        (1, 1, 1),
    ],
)
def test_the_draft_step_pads_to_a_power_of_two_within_max_num_seqs(max_reqs, num_reqs, padded):
    """The token buffers need only cover max_num_seqs blocks, so padding stops there."""
    desc = _DraftBatchPadding(BLOCK, max_reqs).dispatch(num_reqs, num_reqs * BLOCK, BLOCK, 0)
    assert desc.cg_mode is CUDAGraphMode.NONE
    assert (desc.num_reqs, desc.num_tokens) == (num_reqs, padded * BLOCK)


def test_declared_draft_widths_replace_the_power_of_two_ladder(monkeypatch):
    monkeypatch.setattr(envs, "SPYRE_DRAFT_REQUEST_WIDTHS", "1,2,4,5,8,16,32")
    assert padded_draft_reqs(5, 32) == 5
    assert padded_draft_reqs(3, 32) == 4
    assert padded_draft_reqs(6, 32) == 8
    assert padded_draft_reqs(32, 32) == 32


def test_power_of_two_ladder_is_the_default(monkeypatch):
    monkeypatch.setattr(envs, "SPYRE_DRAFT_REQUEST_WIDTHS", None)
    assert padded_draft_reqs(5, 32) == 8


def test_verification_prefix_fits_the_row_cap(monkeypatch):
    monkeypatch.setattr(envs, "SPYRE_SPEC_VERIFY_ROWS", 64)
    assert verification_prefix(5, 15) == 11
    assert verification_prefix(4, 15) == 15
    assert verification_prefix(1, 15) == 15
    monkeypatch.setattr(envs, "SPYRE_SPEC_VERIFY_ROWS", 0)
    assert verification_prefix(5, 15) == 15


@pytest.mark.parametrize(
    "max_reqs,warmed",
    [(8, [8, 4, 2, 1]), (4, [4, 2, 1]), (3, [3, 2, 1]), (2, [2, 1]), (1, [1])],
)
def test_warmup_covers_exactly_the_widths_the_draft_step_dispatches(speculator, max_reqs, warmed):
    speculator.max_num_reqs = max_reqs
    padding = _DraftBatchPadding(BLOCK, max_reqs)
    dispatched = {padding.dispatch(n, n * BLOCK).num_tokens for n in range(1, max_reqs + 1)}
    speculator.warm_draft_batches()
    widths = [len(ids) for ids, _ in speculator.model.forwards]
    assert widths == [r * BLOCK for r in warmed] and set(widths) == dispatched
    assert max(widths) <= max_reqs * BLOCK


def test_warmup_covers_the_declared_draft_widths(speculator, monkeypatch):
    monkeypatch.setattr(envs, "SPYRE_DRAFT_REQUEST_WIDTHS", "1,2,4,5")
    speculator.max_num_reqs = 5
    padding = _DraftBatchPadding(BLOCK, 5)
    dispatched = {padding.dispatch(n, n * BLOCK).num_tokens for n in range(1, 6)}
    speculator.warm_draft_batches()
    widths = [len(ids) for ids, _ in speculator.model.forwards]
    assert set(widths) == dispatched


def test_context_stays_at_the_targets_padded_width_and_padding_writes_the_null_page(speculator):
    """A 3-row step at a 6-row target bucket: rows 3-5 store against page 0."""
    aux = [torch.ones(6, 1), torch.zeros(6, 1)]
    speculator._store_hidden_states(3, None, aux)
    speculator._precompute_context_kv(0, 3)
    context, positions, slots = speculator.model.stored[0]
    assert context == [[2.0, 0.0]] * 6
    assert positions == [100, 101, 102, 0, 0, 0]
    assert slots == [1000, 1001, 1002, 0, 0, 0]


def test_a_padded_draft_step_publishes_null_slots_for_the_padded_rows(speculator):
    """Upstream's eager metadata publishes the real rows only; the traced KV write needs
    one slot per row of the padded batch."""
    speculator.input_buffers.input_ids[:12] = torch.tensor([7, MASK, MASK, MASK] * 3)
    speculator.input_buffers.input_ids[0], speculator.input_buffers.input_ids[4] = 7, 8
    speculator.input_buffers.input_ids[8] = 9
    speculator._generate_draft(3, 4 * BLOCK, None, {}, None)

    assert speculator.holder.published == [list(range(500, 512)) + [0] * BLOCK]
    ids, _ = speculator.model.forwards[0]
    assert len(ids) == 4 * BLOCK
    assert speculator.draft_tokens[:3].tolist() == [[8, 9, 10], [9, 10, 11], [10, 11, 12]]


def test_an_unpadded_draft_step_keeps_upstreams_slots(speculator):
    speculator._generate_draft(2, 2 * BLOCK, None, {}, None)
    assert speculator.holder.published == []


def test_a_warmup_dummy_stores_context_against_the_null_page_and_skips_upstream(
    speculator, monkeypatch
):
    monkeypatch.setattr(
        spec_decode.DFlashSpeculator, "propose", lambda *a, **k: pytest.fail("upstream ran")
    )
    batch = SimpleNamespace(num_reqs=2)
    out = speculator.propose(batch, None, None, None, [torch.ones(5, 2)], dummy_run=True)
    assert out.shape == (2, BLOCK - 1)
    ((_, _, slots),) = speculator.model.stored
    assert slots == [0] * 5


def test_a_real_step_runs_upstreams_propose(speculator, monkeypatch):
    seen = []
    proposals = torch.arange(3).view(1, 3)
    monkeypatch.setattr(
        spec_decode.DFlashSpeculator,
        "propose",
        lambda self, *a, **k: seen.append(k) or proposals,
    )
    batch = SimpleNamespace(num_reqs=1)
    out = speculator.propose(batch, None, None, None, None, num_speculative_tokens=3)
    assert out.tolist() == proposals.tolist()
    assert seen == [{"num_speculative_tokens": 3}]


def test_a_real_step_hands_the_scheduler_only_the_verify_prefix(speculator, monkeypatch):
    monkeypatch.setattr(envs, "SPYRE_SPEC_VERIFY_ROWS", 3)
    proposals = torch.arange(3).view(1, 3)
    monkeypatch.setattr(spec_decode.DFlashSpeculator, "propose", lambda self, *a, **k: proposals)
    out = speculator.propose(SimpleNamespace(num_reqs=1), None, None, None, None)
    assert out.tolist() == [[0, 1]]


def test_warmup_drafts_every_padded_batch_once(speculator):
    speculator.warm_draft_batches()
    assert [len(ids) for ids, _ in speculator.model.forwards] == [4 * BLOCK, 2 * BLOCK, BLOCK]
    assert speculator.nulls == [4 * BLOCK, 2 * BLOCK, BLOCK]
    ids, positions = speculator.model.forwards[-1]
    assert ids == [0, MASK, MASK, MASK] and positions == list(range(BLOCK))
    assert speculator.draft_tokens.eq(0).all()


def test_draft_logits_spec_is_fp32_and_replicated(speculator):
    assert speculator.draft_logits_spec(None) == (torch.float32, -float("inf"))
    assert speculator.supports_batch_sharded_draft_logits() is False


def test_make_draft_sampler_pins_the_cache_contract(speculator, monkeypatch):
    cache = DraftLogitsCache(4, 3, 16, dtype=torch.float32, fill=-float("inf"), device="cpu")
    speculator.draft_logits = cache
    speculator.num_speculative_steps = 3
    speculator.sample_idx_mapping = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
    speculator.sample_pos = torch.arange(100, 112)
    speculator.sample_col = torch.arange(3).repeat(4)
    speculator.temperature = torch.tensor([0.5, 0.7, 1.0, 0.1])
    speculator.seeds = torch.tensor([11, 22, 33, 44])
    speculator.use_fp64_gumbel = False

    calls = []

    def fake_gumbel_sample(*args, **kwargs):
        calls.append((args, kwargs))
        return torch.tensor([7, 8])

    monkeypatch.setattr(spec_decode, "gumbel_sample", fake_gumbel_sample)
    sampler = speculator.make_draft_sampler()
    logits = torch.randn(2, 16, dtype=torch.float16)
    sampled = sampler(logits, step=1, num_reqs=2)

    (((passed_logits, idx_map, temperature, seeds, pos), kwargs),) = calls
    assert passed_logits.dtype is torch.float32
    assert torch.equal(passed_logits, logits.float())
    assert torch.equal(idx_map, torch.tensor([1, 1]))
    assert temperature is speculator.temperature
    assert seeds is speculator.seeds
    assert torch.equal(pos, torch.tensor([100, 103]))
    assert kwargs["logits_cache"] is cache.values
    assert kwargs["logits_cache_col"].dim() == 0
    assert kwargs["logits_cache_col"].item() == 1
    assert kwargs["apply_temperature"] is True
    assert kwargs["is_drafting"] is True
    assert kwargs["use_fp64"] is False
    assert "logits_cache_row_mapping" not in kwargs
    assert torch.equal(sampled, torch.tensor([7, 8]))

    speculator.draft_logits = None
    assert speculator.make_draft_sampler() is None


def test_generate_draft_passes_the_sampler_only_on_real_steps(speculator, monkeypatch):
    calls = []

    def propose_block(hidden, anchor_ids, num_reqs=None, sampler=None):
        calls.append((num_reqs, sampler))
        return [[a + 1 + k for k in range(BLOCK - 1)] for a in anchor_ids.tolist()]

    monkeypatch.setattr(speculator.model, "propose_block", propose_block)
    sentinel = object()
    monkeypatch.setattr(speculator, "make_draft_sampler", lambda: sentinel)

    speculator._generate_draft(3, 4 * BLOCK, None, {}, None)
    assert calls == [(3, sentinel)]

    calls.clear()
    speculator.warm_draft_batches()
    assert all(sampler is None for _, sampler in calls)
    assert [num_reqs for num_reqs, _ in calls] == [4, 2, 1]


def _attn_group(*names):
    return SimpleNamespace(
        layer_names=list(names), metadata_builders=[SimpleNamespace(causal_override=None)]
    )


def _set_attn(monkeypatch, groups, causal):
    """set_attn over upstream's, which builds `groups`, for a draft of four layers."""
    calls = []

    def upstream(self, *args):
        calls.append("upstream")
        self.attn_groups = groups

    monkeypatch.setattr(spec_decode.DFlashSpeculator, "set_attn", upstream)
    monkeypatch.setattr(
        spec_decode, "split_by_window", lambda groups, *a: calls.append(("split", a))
    )
    monkeypatch.setattr(SpyreDFlashSpeculator, "attn_vllm_config", "draft-config")
    s = SpyreDFlashSpeculator.__new__(SpyreDFlashSpeculator)
    s.device = torch.device("cpu")
    s.model = SimpleNamespace(
        get_draft_kv_cache_layer_names=lambda: ["d.0", "d.1", "d.2", "d.3"],
        get_draft_attn_causal=lambda: causal,
    )
    s.set_attn(None, None, SimpleNamespace(block_sizes=[128]), None, None)
    return calls


def test_set_attn_splits_the_draft_groups_after_upstream_builds_them(monkeypatch):
    calls = _set_attn(monkeypatch, [[_attn_group("d.0", "d.1", "d.2", "d.3")]], [False] * 4)
    assert calls == ["upstream", ("split", ("draft-config", torch.device("cpu"), [128]))]


def test_each_draft_group_gets_its_own_layers_causality(monkeypatch):
    """Gemma 4's draft: causal sliding layers and a non-causal full layer, in one KV group,
    which upstream's per-KV-group causality would give a single value."""
    sliding, full = _attn_group("d.0", "d.1", "d.2"), _attn_group("d.3")
    _set_attn(monkeypatch, [[sliding, full]], [True, True, True, False])
    assert sliding.metadata_builders[0].causal_override is True
    assert full.metadata_builders[0].causal_override is False


def test_a_group_mixing_causal_and_non_causal_layers_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="differ in causality"):
        _set_attn(
            monkeypatch, [[_attn_group("d.0", "d.1", "d.2", "d.3")]], [True, True, True, False]
        )


def test_the_runner_replaces_upstreams_speculator(monkeypatch):
    def upstream_init(self, vllm_config, device):
        self.device = device
        self.speculator = "upstream"

    monkeypatch.setattr(GPUModelRunner, "__init__", upstream_init)
    monkeypatch.setattr(model_runner, "validate_dflash_config", lambda config: None)
    monkeypatch.setattr(
        model_runner,
        "SpyreDFlashSpeculator",
        lambda config, device, spyre_device: ("spyre", device, spyre_device),
    )
    spyre = torch.device("meta")
    runner = model_runner.SpyreModelRunnerV2(SimpleNamespace(), spyre)
    assert runner.speculator == ("spyre", torch.device("cpu"), spyre)


def test_the_runner_builds_no_speculator_without_one(monkeypatch):
    monkeypatch.setattr(
        GPUModelRunner, "__init__", lambda self, c, d: setattr(self, "speculator", None)
    )
    monkeypatch.setattr(model_runner, "validate_dflash_config", lambda config: None)
    runner = model_runner.SpyreModelRunnerV2(SimpleNamespace(), torch.device("meta"))
    assert runner.speculator is None

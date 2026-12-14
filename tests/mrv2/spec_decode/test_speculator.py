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

from spyre_inference.v1.worker.spyre import model_runner, spec_decode
from spyre_inference.v1.worker.spyre.dspark import SpyreDSparkSpeculator
from spyre_inference.v1.worker.spyre.spec_decode import SpyreDFlashSpeculator, _DraftBatchPadding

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
    s.draft_logits = None
    s.num_query_per_req = BLOCK
    s.max_num_reqs = 4
    s.parallel_drafting_token_id = MASK
    s.draft_tokens = torch.full((4, BLOCK - 1), -7, dtype=torch.int64)
    s.input_buffers = SimpleNamespace(
        input_ids=torch.zeros(64, dtype=torch.int32), positions=torch.zeros(64, dtype=torch.int64)
    )
    s.context_positions = torch.arange(100, 164)
    s._context_slot_mappings = torch.arange(1000, 1064).view(1, -1)
    s._context = None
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
    [(4, 1, 1), (4, 2, 2), (4, 3, 4), (4, 4, 4), (3, 3, 3), (3, 2, 2), (1, 1, 1)],
)
def test_the_draft_step_pads_to_a_power_of_two_within_max_num_seqs(max_reqs, num_reqs, padded):
    """The token buffers need only cover max_num_seqs blocks, so padding stops there."""
    desc = _DraftBatchPadding(BLOCK, max_reqs).dispatch(num_reqs, num_reqs * BLOCK, BLOCK, 0)
    assert desc.cg_mode is CUDAGraphMode.NONE
    assert (desc.num_reqs, desc.num_tokens) == (num_reqs, padded * BLOCK)


@pytest.mark.parametrize("max_reqs,warmed", [(4, [4, 2, 1]), (3, [3, 2, 1]), (2, [2, 1]), (1, [1])])
def test_warmup_covers_exactly_the_widths_the_draft_step_dispatches(speculator, max_reqs, warmed):
    speculator.max_num_reqs = max_reqs
    padding = _DraftBatchPadding(BLOCK, max_reqs)
    dispatched = {padding.dispatch(n, n * BLOCK).num_tokens for n in range(1, max_reqs + 1)}
    speculator.warm_draft_batches()
    widths = [len(ids) for ids, _ in speculator.model.forwards]
    assert widths == [r * BLOCK for r in warmed] and set(widths) == dispatched
    assert max(widths) <= max_reqs * BLOCK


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
    monkeypatch.setattr(
        spec_decode.DFlashSpeculator, "propose", lambda self, *a, **k: seen.append(k) or "up"
    )
    assert speculator.propose("batch", None, None, None, None, num_speculative_tokens=3) == "up"
    assert seen == [{"num_speculative_tokens": 3}]


def test_warmup_drafts_every_padded_batch_once(speculator):
    speculator.warm_draft_batches()
    assert [len(ids) for ids, _ in speculator.model.forwards] == [4 * BLOCK, 2 * BLOCK, BLOCK]
    assert speculator.nulls == [4 * BLOCK, 2 * BLOCK, BLOCK]
    ids, positions = speculator.model.forwards[-1]
    assert ids == [0, MASK, MASK, MASK] and positions == list(range(BLOCK))
    assert speculator.draft_tokens.eq(0).all()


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
    monkeypatch.setattr(model_runner, "validate_dspark_config", lambda config: None)
    # select() resolves the class through the module attribute at call time.
    monkeypatch.setattr(
        spec_decode,
        "SpyreDFlashSpeculator",
        lambda config, device, spyre_device: ("spyre", device, spyre_device),
    )
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dflash", use_dflash=lambda: True)
    )
    spyre = torch.device("meta")
    runner = model_runner.SpyreModelRunnerV2(config, spyre)
    assert runner.speculator == ("spyre", torch.device("cpu"), spyre)


def test_the_runner_builds_no_speculator_without_one(monkeypatch):
    monkeypatch.setattr(
        GPUModelRunner, "__init__", lambda self, c, d: setattr(self, "speculator", None)
    )
    monkeypatch.setattr(model_runner, "validate_dflash_config", lambda config: None)
    monkeypatch.setattr(model_runner, "validate_dspark_config", lambda config: None)
    runner = model_runner.SpyreModelRunnerV2(SimpleNamespace(), torch.device("meta"))
    assert runner.speculator is None


def test_dspark_resolves_through_the_spyre_dflash_overrides():
    """MRO SpyreDSpark -> SpyreDFlash -> DSpark -> DFlash: our execution machinery
    wins, upstream's dspark __init__/load run inside it."""
    names = [c.__name__ for c in SpyreDSparkSpeculator.__mro__[:4]]
    assert names == [
        "SpyreDSparkSpeculator",
        "SpyreDFlashSpeculator",
        "DSparkSpeculator",
        "DFlashSpeculator",
    ]
    for method in ("propose", "set_attn", "_generate_draft", "capture"):
        assert getattr(SpyreDSparkSpeculator, method) is getattr(SpyreDFlashSpeculator, method)
    assert issubclass(SpyreDSparkSpeculator, SpyreDFlashSpeculator)  # warmup's isinstance
    assert SpyreDSparkSpeculator.keep_on_host == ("model.markov_head.", "draft_id_to_target_id")


def test_dspark_loads_with_a_host_side_sharing_comparison(monkeypatch):
    """The only load_draft_model override: the target's embedding is already on
    Spyre when upstream compares it with the draft's host copy. Device fp16 is
    stored as DL16, so a host copy of a device tensor comes back rounded; the
    comparison must round the draft's copy the same way or identical weights
    compare unequal and the shared table is duplicated on device."""
    import torch.nn as nn
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

    from spyre_inference.v1.worker.spyre import dspark as dspark_module

    on_device = set()

    def fake_convert(tensor, device=None, dtype=None):
        if device == "spyre":
            on_device.add(tensor.data_ptr())
            return tensor
        if tensor.data_ptr() in on_device:
            # A device->host copy is DL16-rounded; quantize to a 6-bit fraction.
            return (torch.round(tensor.float() * 64) / 64).half()
        return tensor

    monkeypatch.setattr(dspark_module, "convert", fake_convert)

    class Owner(nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = nn.Parameter(weight)

    torch.manual_seed(0)
    weight = (torch.randn(64, 32) * 0.5).half()
    draft, target = Owner(weight.clone()), Owner(weight.clone())
    draft.has_own_embed_tokens = True
    fake_convert(target.weight, device="spyre")  # the loader placed the target

    original = eagle_utils._should_share
    with dspark_module._host_side_sharing_comparison():
        assert eagle_utils._should_share is not original
        # Identical weights share despite the lossy device round trip.
        assert eagle_utils._should_share(draft, "has_own_embed_tokens", draft, target)
    assert eagle_utils._should_share is original

    draft.weight.data += 0.5
    with dspark_module._host_side_sharing_comparison():
        assert not eagle_utils._should_share(draft, "has_own_embed_tokens", draft, target)
    # Without the flag, sharing is unconditional and nothing is compared.
    draft.has_own_embed_tokens = False
    assert eagle_utils._should_share(draft, "has_own_embed_tokens", draft, target)


def test_a_dspark_step_warms_seven_row_blocks(speculator):
    """The fill-in layout drafts 1 + K = block_size rows per request."""
    speculator.__class__ = SpyreDSparkSpeculator
    speculator.num_query_per_req = 7
    speculator.max_num_reqs = 8
    speculator.draft_tokens = torch.full((8, 6), -7, dtype=torch.int64)
    speculator.model.propose_block = lambda hidden, anchor_ids, num_reqs=None, sampler=None: [
        [a + 1 + k for k in range(6)] for a in anchor_ids.tolist()
    ]
    speculator.warm_draft_batches()
    widths = [len(ids) for ids, _ in speculator.model.forwards]
    assert widths == [56, 28, 14, 7]
    for ids, _ in speculator.model.forwards:
        # The bonus token sits at offset 0 of each 7-row block; the rest is mask.
        assert ids[::7] == [0] * (len(ids) // 7)
        assert all(t == MASK for i, t in enumerate(ids) if i % 7)


def test_the_probabilistic_sampler_scatters_and_draws_through_gumbel(speculator, monkeypatch):
    """make_draft_sampler's closure: cast the step's draft-vocab logits, scatter
    them into target space, then draw through the seeded gumbel sampler keyed on
    the position before the sampled token."""
    from spyre_inference.v1.worker.spyre import dspark as dspark_module

    speculator.__class__ = SpyreDSparkSpeculator
    reqs, steps, draft_vocab, vocab = 2, 3, 4, 6
    speculator.draft_logits = torch.zeros(reqs * steps, vocab, dtype=torch.float16)
    speculator._d2t_scatter_index = torch.tensor([0, 2, 4, 5])
    speculator._draft_scatter_buf = torch.full(
        (reqs * steps, vocab), float("-inf"), dtype=torch.float16
    )
    speculator.num_speculative_steps = steps
    speculator.sample_idx_mapping = torch.arange(reqs * steps) * 10
    speculator.sample_pos = torch.arange(1, reqs * steps + 1)
    speculator.temperature = 0.7
    speculator.seeds = object()
    speculator.use_fp64_gumbel = True
    speculator._step_cols = [1, 3, 5]

    calls = []
    monkeypatch.setattr(
        dspark_module,
        "gumbel_sample",
        lambda *a, **k: calls.append((a, k)) or torch.tensor([9, 11]),
    )
    sampler = speculator.make_draft_sampler()
    logits = torch.arange(reqs * draft_vocab, dtype=torch.float32).view(reqs, draft_vocab)
    assert sampler(logits, 1, reqs).tolist() == [9, 11]

    ((args, kwargs),) = calls
    scattered, idx_map, temperature, seeds, pos = args
    want = torch.full((reqs, vocab), float("-inf"), dtype=torch.float16)
    want[:, speculator._d2t_scatter_index.tolist()] = logits.to(torch.float16)
    assert torch.equal(scattered, want)
    assert idx_map.tolist() == [10, 40] and pos.tolist() == [1, 4]
    assert (temperature, seeds) == (0.7, speculator.seeds)
    assert kwargs == dict(
        apply_temperature=True,
        is_drafting=True,
        logits_cache=speculator.draft_logits,
        logits_cache_col=3,
        use_fp64=True,
    )


def test_the_sampler_passes_full_vocab_logits_through_without_a_scatter(speculator, monkeypatch):
    from spyre_inference.v1.worker.spyre import dspark as dspark_module

    speculator.__class__ = SpyreDSparkSpeculator
    speculator.draft_logits = torch.zeros(2, 6, dtype=torch.float16)
    speculator._d2t_scatter_index = None
    speculator.num_speculative_steps = 3
    speculator.sample_idx_mapping = torch.arange(6)
    speculator.sample_pos = torch.arange(1, 7)
    speculator.temperature = 0.0
    speculator.seeds = None
    speculator.use_fp64_gumbel = False
    speculator._step_cols = [0, 1, 2]

    seen = []
    monkeypatch.setattr(dspark_module, "gumbel_sample", lambda *a, **k: seen.append((a, k)) or a[0])
    logits = torch.randn(2, 6)
    sampler = speculator.make_draft_sampler()
    assert torch.equal(sampler(logits, 2, 2), logits.to(torch.float16))
    ((args, _),) = seen
    assert torch.equal(args[0], logits.to(torch.float16))

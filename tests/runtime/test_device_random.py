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

"""Device random sampling, checked on CPU.

The card runs the same functions with torch-spyre's stateless Threefry RNG, which is
stubbed here with a per-row seeded CPU generator. ``gumbel_max_token_ids`` is the argmax
of the masked scores plus Gumbel noise; it is not the host Gumbel kernel's token.
"""

from types import SimpleNamespace

import numpy as np
import torch

from spyre_inference.v1.sample import device_random as dr

VOCAB = 64
PADDED = 96
NUM_REQS = 4


def _field(values) -> SimpleNamespace:
    return SimpleNamespace(np=np.asarray(values))


def _runner(
    *,
    temperature=0.8,
    top_k=VOCAB,
    top_p=1.0,
    min_p=0.0,
    needs=None,
    other=False,
    ready=True,
    explicit=False,
    tp=1,
    pp=1,
    logprobs=None,
    **overrides,
):
    """The attributes ``eligible`` reads, for NUM_REQS plain temperature requests."""
    n = NUM_REQS
    temps = np.broadcast_to(np.asarray(temperature, np.float32), (n,)).copy()  # per row or one
    seeded = np.broadcast_to(np.asarray(explicit, bool), (n,)).copy()
    own = ((temps != 1.0) & (temps != 0.0)) | (top_k != VOCAB) | (top_p != 1.0)
    states = SimpleNamespace(
        vocab_size=VOCAB,
        any_explicit_seed=lambda idx: bool(np.any(seeded[idx])),
        temperature=_field(temps),
        top_k=_field(np.full(n, top_k, np.int32)),
        top_p=_field(np.full(n, top_p, np.float32)),
        min_p=_field(np.full(n, min_p, np.float32)),
    )
    sampler = SimpleNamespace(
        trace_replay_state=None,
        return_sampling_mask=False,
        compute_nans=False,
        sampling_states=states,
        needs_logits_processing=own if needs is None else np.full(n, needs),
        may_mask_logits=np.full(n, other),
        get_logprobs_dims=lambda idx: logprobs,
    )
    parallel = SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=pp)
    runner = SimpleNamespace(
        device_random_ready=ready,
        vllm_config=SimpleNamespace(parallel_config=parallel),
        speculator=None,
        batch_sharder=None,
        sampler=sampler,
    )
    for name, value in overrides.items():
        setattr(sampler if hasattr(sampler, name) else runner, name, value)
    return runner


def _batch(structured: bool = False, reqs: int = NUM_REQS) -> SimpleNamespace:
    return SimpleNamespace(
        num_reqs=reqs,
        idx_mapping_np=np.arange(reqs),
        has_structured_output_reqs=structured,
    )


def test_plain_temperature_batch_is_eligible() -> None:
    assert dr.eligible(_runner(), _batch(), None)
    assert dr.eligible(_runner(temperature=1.0, needs=False), _batch(), None)


def test_anything_else_stays_on_the_host() -> None:
    assert not dr.eligible(_runner(ready=False), _batch(), None)
    assert not dr.eligible(_runner(min_p=0.1), _batch(), None)
    # top-k and top-p do not compile on torch-spyre yet
    assert not dr.eligible(_runner(top_k=8), _batch(), None)
    assert not dr.eligible(_runner(top_p=0.9), _batch(), None)
    assert not dr.eligible(_runner(pp=2), _batch(), None)
    assert not dr.eligible(_runner(), _batch(structured=True), None)
    assert not dr.eligible(_runner(), _batch(), object())  # grammar bitmask
    assert not dr.eligible(_runner(logprobs=(1, 0)), _batch(), None)
    assert not dr.eligible(_runner(speculator=object()), _batch(), None)
    assert not dr.eligible(_runner(compute_nans=True), _batch(), None)
    assert not dr.eligible(_runner(return_sampling_mask=True), _batch(), None)
    assert not dr.eligible(_runner(trace_replay_state=object()), _batch(), None)


def test_greedy_rows_draw_with_the_others() -> None:
    mixed = [0.0, 0.8, 0.0, 1.0]
    assert dr.eligible(_runner(temperature=mixed), _batch(), None)
    assert dr.eligible(_runner(temperature=0.0), _batch(), None)  # all greedy: also valid here
    # A greedy row still follows the rules of the batch it is in.
    assert not dr.eligible(_runner(temperature=mixed, other=True), _batch(), None)
    assert not dr.eligible(_runner(temperature=mixed, top_k=8), _batch(), None)


def test_an_explicit_seed_keeps_the_batch_on_the_host() -> None:
    # The device draw is not the host Gumbel kernel's draw, so a seeded request's tokens
    # would change with the other requests in its batch.
    assert not dr.eligible(_runner(explicit=True), _batch(), None)
    assert not dr.eligible(_runner(explicit=[False, False, True, False]), _batch(), None)
    assert not dr.eligible(_runner(tp=2, explicit=True), _batch(), None)
    # A seed on a greedy row is not read by the draw, so it does not matter.
    seeded_greedy = _runner(temperature=[0.0, 0.8, 0.8, 0.8], explicit=[True, False, False, False])
    assert dr.eligible(seeded_greedy, _batch(), None)


def test_penalties_and_other_processors_stay_on_the_host() -> None:
    # Plain temperature 1.0 needs no processing, so a row that still needs it has a
    # penalty, logit bias, bad words or a thinking budget.
    assert not dr.eligible(_runner(temperature=1.0, needs=True), _batch(), None)
    # With T=0.8 the temperature already sets needs_logits_processing, so only
    # may_mask_logits shows the penalty (the case a card run let through).
    assert not dr.eligible(_runner(temperature=0.8, other=True), _batch(), None)
    assert not dr.eligible(_runner(temperature=1.0, needs=False, other=True), _batch(), None)
    assert dr.eligible(_runner(temperature=0.8, other=False), _batch(), None)


def _fake_uniform(keys: torch.Tensor, cols: int) -> torch.Tensor:
    """CPU stand-in for ``stateless_uniform``: keys here is a ``[rows]`` int seed."""
    out = torch.empty(keys.shape[0], cols)
    for row, seed in enumerate(keys.tolist()):
        out[row] = torch.rand(cols, generator=torch.Generator().manual_seed(seed))
    return out.clamp(1e-7, 1 - 2**-24)


def _gumbel_reference(values: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    uniform = _fake_uniform(keys, values.shape[-1])
    return torch.argmax(values + (-torch.log(-torch.log1p(-uniform))), dim=-1)


def test_gumbel_max_matches_argmax_of_scores_plus_gumbel(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    torch.manual_seed(0)
    logits = torch.randn(4, VOCAB).half()
    temperature = torch.tensor([0.7, 1.0, 1.3, 0.5])
    keys = torch.tensor([3, 4, 5, 6])
    mask = dr.padding_mask(VOCAB, VOCAB, logits.device)
    got = dr.gumbel_max_token_ids(logits, mask, temperature, keys)
    values = logits.masked_fill(mask, float("-inf")).float() / temperature.unsqueeze(1)
    assert torch.equal(got, _gumbel_reference(values, keys))


def test_gumbel_row_depends_only_on_its_key(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    torch.manual_seed(1)
    row = torch.randn(1, VOCAB).half()
    logits = torch.cat([torch.randn(2, VOCAB).half(), row])
    mask = dr.padding_mask(VOCAB, VOCAB, logits.device)
    alone = dr.gumbel_max_token_ids(row, mask, torch.ones(1), torch.tensor([9]))
    batch = dr.gumbel_max_token_ids(logits, mask, torch.ones(3), torch.tensor([1, 2, 9]))
    assert torch.equal(alone, batch[2:])


def test_a_greedy_row_takes_the_argmax_and_the_others_still_draw(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    torch.manual_seed(2)
    logits = torch.randn(4, VOCAB).half()
    mask = dr.padding_mask(VOCAB, VOCAB, logits.device)
    temperature = torch.tensor([0.0, 0.8, 0.0, 1.3])
    for seed in range(6):
        keys = torch.arange(4) + 10 * seed
        got = dr.gumbel_max_token_ids(logits, mask, temperature, keys)
        assert torch.equal(got[[0, 2]], logits[[0, 2]].argmax(dim=-1))  # noise never reaches it
        drawn = dr.gumbel_max_token_ids(logits, mask, torch.full((4,), 0.8), keys)
        assert int(got[1]) == int(drawn[1])  # a sampled row ignores its greedy neighbours


def test_a_greedy_row_ignores_the_pad_columns(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    logits = torch.full((2, PADDED), -1.0).half()
    logits[:, VOCAB:] = 100
    logits[:, 7] = 4
    mask = dr.padding_mask(PADDED, VOCAB, logits.device)
    got = dr.gumbel_max_token_ids(logits, mask, torch.zeros(2), torch.tensor([1, 2]))
    assert got.tolist() == [7, 7]


def test_padding_columns_take_no_mass(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    logits = torch.full((6, PADDED), -1.0).half()
    logits[:, VOCAB:] = 100  # the lm_head pad columns would win without the mask
    logits[:, 3] = 4
    mask = dr.padding_mask(PADDED, VOCAB, logits.device)
    for seed in range(5):
        keys = torch.arange(6) + 10 * seed
        got = dr.gumbel_max_token_ids(logits, mask, torch.ones(6), keys)
        assert int(got.max()) < VOCAB


def test_sample_runs_the_draw_uncompiled(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    logits = torch.randn(2, VOCAB).half()
    mask = dr.padding_mask(VOCAB, VOCAB, logits.device)
    keys = torch.tensor([1, 2])
    ids = dr.sample(logits, mask, torch.ones(2), keys, compile_kernel=False)
    assert torch.equal(ids, dr.gumbel_max_token_ids(logits, mask, torch.ones(2), keys))


def test_argmax_skips_the_nan_pass_only_on_the_card() -> None:
    scores = torch.tensor([[0.0, 3.0, 1.0]])
    assert int(dr._argmax(scores)) == 1
    dr._NAN_FIRST = False
    try:
        assert int(dr._argmax(scores)) == 1  # a CPU tensor still takes torch.argmax
    finally:
        dr._NAN_FIRST = True


def test_temperature_is_uploaded_only_when_it_changes(monkeypatch) -> None:
    sent = []
    monkeypatch.setattr(dr, "_temperature_cache", None)
    from spyre_inference.custom_ops import utils

    monkeypatch.setattr(utils, "convert", lambda t, device=None, **_: sent.append(t) or t)
    device = torch.device("cpu")
    first = dr._device_temperature(torch.full((4,), 0.8), device)
    assert dr._device_temperature(torch.full((4,), 0.8), device) is first
    assert len(sent) == 1
    changed = dr._device_temperature(torch.tensor([0.8, 0.8, 0.8, 0.5]), device)
    assert changed is not first and len(sent) == 2
    assert dr._device_temperature(torch.full((8,), 0.8), device) is not changed  # new row count
    assert len(sent) == 3


def test_a_runner_without_the_flag_stays_on_the_host() -> None:
    assert not dr.eligible(SimpleNamespace(), _batch(), None)


def test_tensor_parallel_batches_are_eligible_from_two_rows() -> None:
    assert dr.eligible(_runner(tp=2), _batch(), None)
    assert dr.eligible(_runner(tp=2), _batch(reqs=2), None)
    # One row: the host all_gather costs more than the full-logits gather it replaces.
    assert not dr.eligible(_runner(tp=2), _batch(reqs=1), None)
    assert dr.eligible(_runner(tp=1), _batch(reqs=1), None)
    # The same host-path rules hold at TP > 1.
    assert not dr.eligible(_runner(tp=2, top_k=8), _batch(), None)
    assert not dr.eligible(_runner(tp=2, other=True), _batch(), None)


def test_key_offsets_are_distinct_per_rank_and_position() -> None:
    assert dr.key_offsets([5, 9]) == [5, 9]  # one card: the position, as before
    offsets = [o for rank in range(4) for o in dr.key_offsets(range(100), 4, rank)]
    assert len(set(offsets)) == len(offsets) == 400


def _shard_scores(logits, keys, temperature):
    from spyre_inference.v1.sample import device_random

    mask = torch.zeros(logits.shape[-1], dtype=torch.bool)
    values = device_random._masked_logits(logits, mask, temperature)
    uniform = _fake_uniform(keys, logits.shape[-1])
    return values + (-torch.log(-torch.log1p(-uniform)))


def _combine(shards, keys, temperature):
    from spyre_inference.v1.sample import device_greedy

    width = shards[0].shape[-1]
    rows = shards[0].shape[0]
    mask = torch.zeros(width, dtype=torch.bool)
    packed = []
    for rank, (shard, shard_keys) in enumerate(zip(shards, keys)):
        values, ids = dr.shard_gumbel_max(shard, mask, temperature, shard_keys)
        packed.append(device_greedy.pack_shard(lambda v=values, i=ids: (v, i), rank * width, rows))
    return device_greedy.combine_shards(packed, rows)


def test_shard_maxima_combine_to_the_argmax_over_all_shards(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    torch.manual_seed(0)
    logits = torch.randn(3, 2 * VOCAB).half()
    shards = [logits[:, :VOCAB], logits[:, VOCAB:]]
    keys = [torch.tensor([1, 2, 3]), torch.tensor([11, 12, 13])]
    temperature = torch.full((3,), 0.8)
    scores = torch.cat([_shard_scores(s, k, temperature) for s, k in zip(shards, keys)], dim=1)
    assert torch.equal(_combine(shards, keys, temperature), scores.argmax(dim=-1))


def test_a_nan_logit_in_one_shard_wins_the_combine(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    torch.manual_seed(1)
    logits = torch.randn(3, 2 * VOCAB).half()
    logits[1, VOCAB + 5] = float("nan")
    shards = [logits[:, :VOCAB], logits[:, VOCAB:]]
    keys = [torch.tensor([1, 2, 3]), torch.tensor([11, 12, 13])]
    temperature = torch.full((3,), 0.8)
    ids = _combine(shards, keys, temperature)
    assert int(ids[1]) == VOCAB + 5  # as torch.argmax over the full row picks the NaN


def test_the_head_methods_the_draw_calls_exist() -> None:
    # The draw reaches the card only on the Spyre path, which CPU tests never run, so a
    # call to a missing method would first fail there. Keep the names it uses honest.
    from spyre_inference.custom_ops.logits_processor import SpyreLogitsProcessor

    for name in ("_aligned_head_logits", "_cap_and_scale", "random_token_ids"):
        assert callable(getattr(SpyreLogitsProcessor, name, None)), name

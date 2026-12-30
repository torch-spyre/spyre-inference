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

"""On-card verify reductions for speculative decoding, checked on CPU.

The card runs the same functions; the device probes checked ``torch.topk`` and the
log-sum-exp at the production shard widths. ``torch.topk``'s tie order is unspecified,
so the references sort by (value desc, id asc) — the order ``combine_reductions``
guarantees — and the exact-id cases use logits whose values are distinct by
construction: even seeded ``randn`` ties inside the top 64 in fp16.
"""

import pytest
import torch

from spyre_inference.v1.sample import device_reductions as dr

VOCAB = 128
PADDED = 192
NARROW = 160


def real_columns(width: int, num_real: int) -> torch.Tensor:
    """``[1, width]`` bool, True on the first ``num_real`` columns, as
    ``SpyreLogitsProcessor._real_columns`` builds for the device ops."""
    return (torch.arange(width) < num_real).reshape(1, -1)


def _distinct_logits(rows: int, width: int, seed: int = 0) -> torch.Tensor:
    """fp16 logits whose values are all distinct, so each row's id order is unique."""
    torch.manual_seed(seed)
    perm = torch.rand(rows, width).argsort(dim=-1)
    return ((perm.float() - width / 2) * 0.03).half()


def _reference(
    logits: torch.Tensor, k: int, temperature: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The full-vocab top-k by (value desc, id asc) and the LSE, in float32."""
    real = logits[:, :VOCAB].float()
    if temperature is not None:
        scale = torch.where(temperature > 0, temperature, torch.ones_like(temperature))
        real = real / scale.float().unsqueeze(1)
    order = real.argsort(dim=-1, descending=True, stable=True)
    m = real.max(dim=-1).values
    lse = (real - m[:, None]).exp().sum(dim=-1).log() + m
    return real.gather(-1, order)[:, :k], order[:, :k], lse


def test_single_card_matches_the_cpu_reference() -> None:
    logits = _distinct_logits(4, PADDED)
    values, ids, lse = dr.shard_reductions(logits, real_columns(PADDED, VOCAB))
    ref_values, ref_ids, ref_lse = _reference(logits, dr.TOPK)
    assert torch.equal(ids, ref_ids)
    assert torch.allclose(values.float(), ref_values)
    assert torch.allclose(lse.float(), ref_lse, rtol=1e-2, atol=1e-2)


def test_pad_columns_never_reach_the_top_k_or_the_lse() -> None:
    real = _distinct_logits(3, VOCAB)
    narrow = torch.cat([real, torch.full((3, NARROW - VOCAB), 7.0).half()], dim=1)
    wide = torch.cat([real, torch.full((3, PADDED - VOCAB), 7.0).half()], dim=1)
    for logits in (narrow, wide):
        logits[0, VOCAB + 4] = 100  # a pad value that would win every row
        logits[1, VOCAB + 2] = float("nan")  # a NaN pad is masked, not the row's NaN
    n_values, n_ids, n_lse = dr.shard_reductions(narrow, real_columns(NARROW, VOCAB))
    w_values, w_ids, w_lse = dr.shard_reductions(wide, real_columns(PADDED, VOCAB))
    assert bool((n_ids < VOCAB).all() and (w_ids < VOCAB).all())
    assert torch.equal(n_ids, w_ids)
    assert torch.allclose(n_values.float(), w_values.float())
    assert torch.allclose(n_lse.float(), w_lse.float(), rtol=1e-3, atol=1e-3)


def test_a_nan_row_surfaces_as_nan_in_the_first_value() -> None:
    logits = _distinct_logits(3, PADDED)
    logits[1, 7] = float("nan")
    values, ids, lse = dr.shard_reductions(logits, real_columns(PADDED, VOCAB))
    assert values[:, 0].isnan().tolist() == [False, True, False]
    assert lse.isnan().tolist() == [False, True, False]


def _tp_reductions(
    logits: torch.Tensor,
    tp: int,
    k: int,
    temperature: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """What every rank gets from the TP path for ``[B, PADDED]`` logits split over ``tp``."""
    per_rank = PADDED // tp
    rows = logits.shape[0]
    gathered = []
    for rank in range(tp):
        start = rank * per_rank
        num_real = min(VOCAB, start + per_rank) - start
        shard = logits[:, start : start + per_rank]

        def local(shard=shard, num_real=num_real):
            return dr.shard_reductions(
                shard, real_columns(per_rank, num_real), k, temperature=temperature
            )

        gathered.append(dr.pack_reductions(local, start, rows, k))
    return dr.combine_reductions(gathered, rows, k)


@pytest.mark.parametrize("tp", [2, 4])
def test_tp_shards_combine_to_the_full_vocab_reference(tp: int) -> None:
    logits = _distinct_logits(16, PADDED)
    values, ids, lse = _tp_reductions(logits, tp, 8)
    ref_values, ref_ids, ref_lse = _reference(logits, 8)
    assert torch.equal(ids.to(torch.int64), ref_ids)
    assert torch.allclose(values.float(), ref_values)
    assert torch.allclose(lse.float(), ref_lse, rtol=1e-2, atol=1e-2)


def test_temperature_scales_logits_before_top_k_and_lse() -> None:
    logits = _distinct_logits(4, PADDED)
    temps = torch.tensor([0.6, 0.0, 0.8, 1.0])
    values, ids, lse = dr.shard_reductions(logits, real_columns(PADDED, VOCAB), temperature=temps)
    ref_values, ref_ids, ref_lse = _reference(logits, dr.TOPK, temperature=temps)
    assert torch.equal(ids.to(torch.int64), ref_ids)
    assert torch.allclose(values.float(), ref_values.float())
    assert torch.allclose(lse.float(), ref_lse, rtol=1e-2, atol=1e-2)
    # a greedy row (T=0) stays unscaled, so its top value equals the raw max
    assert torch.allclose(values[1].float(), ref_values[1].float())


@pytest.mark.parametrize("tp", [2, 4])
def test_tp_temperature_scaled_reductions_match_the_full_vocab_reference(tp: int) -> None:
    logits = _distinct_logits(8, PADDED)
    temps = torch.tensor([0.6, 0.0, 0.8, 1.0, 0.5, 1.3, 0.7, 0.0])
    values, ids, lse = _tp_reductions(logits, tp, 8, temperature=temps)
    ref_values, ref_ids, ref_lse = _reference(logits, 8, temperature=temps)
    assert torch.equal(ids.to(torch.int64), ref_ids)
    assert torch.allclose(values.float(), ref_values.float())
    assert torch.allclose(lse.float(), ref_lse, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("tp", [2, 4])
def test_tp_cross_shard_ties_take_the_lower_global_id(tp: int) -> None:
    per_rank = PADDED // tp
    logits = _distinct_logits(4, PADDED)
    logits[0, 5] = 50
    logits[0, per_rank + 1] = 50  # the same max on two ranks: the lower global id wins
    values, ids, lse = _tp_reductions(logits, tp, 8)
    ids = ids.to(torch.int64)
    ref_values, ref_ids, ref_lse = _reference(logits, 8)
    assert ids[0, :2].tolist() == [5, per_rank + 1]
    assert torch.equal(ids, ref_ids)
    assert torch.allclose(values.float(), ref_values)
    assert torch.allclose(lse.float(), ref_lse, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    ("tp", "tied"),
    [(2, [10, 49, 60]), (4, [5, 20, 40])],
)
def test_tp_within_shard_ties_take_the_lower_global_id(tp: int, tied: list[int]) -> None:
    """Equal values inside ONE shard, where torch.topk's own tie order is unspecified
    (id-descending here): a topk-based merge would ship that order, only the explicit
    (value desc, global id asc) sort fixes it."""
    logits = _distinct_logits(4, PADDED)
    for column in tied:
        logits[0, column] = 50
    values, ids, lse = _tp_reductions(logits, tp, 8)
    ref_values, ref_ids, ref_lse = _reference(logits, 8)
    assert ids[0, :3].to(torch.int64).tolist() == tied
    assert torch.equal(ids.to(torch.int64), ref_ids)
    assert torch.allclose(values.float(), ref_values)
    assert torch.allclose(lse.float(), ref_lse, rtol=1e-2, atol=1e-2)


def test_an_all_pad_shard_returns_negative_inf_partials() -> None:
    """The module's own contract for an all-pad mask, not a caller-side stub: -inf
    candidates and LSE, never the NaN the max-shifted LSE formula would produce."""
    logits = _distinct_logits(2, PADDED)
    values, ids, lse = dr.shard_reductions(logits, real_columns(PADDED, 0))
    assert bool((values == float("-inf")).all())
    assert bool((ids == 0).all())
    assert bool((lse == float("-inf")).all())


def test_an_all_pad_rank_contributes_nothing() -> None:
    """A TP degree wide enough that the last ranks' shards are all padding."""
    logits = _distinct_logits(2, PADDED)
    values, ids, lse = _tp_reductions(logits, tp=PADDED // 32, k=8)  # ranks 4 and 5
    ref_values, ref_ids, ref_lse = _reference(logits, 8)
    ids = ids.to(torch.int64)
    assert bool((ids < VOCAB).all())
    assert torch.equal(ids, ref_ids)
    assert torch.allclose(values.float(), ref_values)
    assert torch.allclose(lse.float(), ref_lse, rtol=1e-2, atol=1e-2)


def test_a_nan_row_fails_closed_through_the_tp_combine() -> None:
    logits = _distinct_logits(3, PADDED)
    logits[1, 7] = float("nan")  # rank 0's shard: NaN sorts first in its topk
    values, ids, lse = _tp_reductions(logits, tp=2, k=8)
    assert values[1].isnan().all()
    assert bool((ids[1] == 0).all())
    assert lse[1].isnan()
    assert not values[0].isnan().any()  # the clean rows stay clean
    assert not lse[2].isnan()


def test_an_inf_lse_fails_closed() -> None:
    """The fp16 exp-sum overflows to +inf at wide shards; a +inf merged LSE must fail
    closed instead of shipping as a plausible value."""
    rows, k = 2, 8

    def local(lse: float):
        return (
            torch.ones(rows, k),
            torch.arange(k).expand(rows, -1).contiguous(),
            torch.full((rows,), lse),
        )

    gathered = [
        dr.pack_reductions(lambda: local(float("inf")), 0, rows, k),
        dr.pack_reductions(lambda: local(5.0), 96, rows, k),
    ]
    values, ids, lse = dr.combine_reductions(gathered, rows, k)
    assert lse.isnan().all()
    assert values.isnan().all()
    assert bool((ids == 0).all())


def test_exactly_k_candidates_returned_sorted_descending() -> None:
    logits = _distinct_logits(2, PADDED)
    columns = real_columns(PADDED, VOCAB)
    values, ids, lse = dr.shard_reductions(logits, columns)
    assert values.shape == (2, dr.TOPK) and ids.shape == (2, dr.TOPK)
    assert lse.shape == (2,)
    assert bool((values[:, :-1] >= values[:, 1:]).all())
    values, ids, lse = dr.shard_reductions(logits, columns, k=4)
    assert values.shape == (2, 4) and ids.shape == (2, 4)
    assert bool((values[:, :-1] >= values[:, 1:]).all())


def test_the_merged_output_is_exactly_rows_by_k() -> None:
    """The shards' k candidates each flatten to shards * k per row; the merge truncates
    that pool back to exactly k."""
    rows, k = 3, 8

    def local(start: int):
        return (
            (k - torch.arange(k, dtype=torch.float32)).expand(rows, -1).contiguous(),
            (torch.arange(k) + start).expand(rows, -1).contiguous(),
            torch.full((rows,), 5.0),
        )

    gathered = [dr.pack_reductions(lambda s=start: local(s), start, rows, k) for start in (0, 96)]
    values, ids, lse = dr.combine_reductions(gathered, rows, k)
    assert values.shape == (rows, k)
    assert ids.shape == (rows, k)
    assert lse.shape == (rows,)
    assert bool((values[:, :-1] >= values[:, 1:]).all())

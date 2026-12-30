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

"""The reduced-input rejection kernel against the full-input one.

mrv2_reduced_rejection decides spec-decode acceptance from the on-card verify
reductions (top-64 values, global ids, LSE -- device_reductions) instead of the full
[rows, vocab] logits. These tests run it against mrv2_rejection on the same logits
and seeds: the uniform draws are the same tl.rand stream, so wherever both paths know
the logprob the decisions agree -- the two LSE computations (the full path's block
partials vs the reductions' max-shifted sum) differ only in fp32 rounding, and the
fixed seeds keep every comparison clear of that last-ulp window. Rows the reductions
cannot decide (a sampled test on a token outside the row top-64 whose logprob upper
bound leaves the ratio test open, a NaN or an all-masked row) fail closed:
needs_full_row, and the caller re-runs them through the full-input kernel.
"""

import math

import numpy as np
import pytest
import torch

from spyre_inference.v1.sample import device_reductions
from spyre_inference.v1.sample.sampling_kernels import has_sampling_kernels

from .test_logits_reference import M32, _philox

TOPK = device_reductions.TOPK

pytestmark = pytest.mark.skipif(
    not has_sampling_kernels() or not hasattr(torch.ops._spyre_C, "mrv2_reduced_rejection"),
    reason="csrc/ sampling kernels are not built or predate mrv2_reduced_rejection",
)

BLOCK = 1024


def _batch(g, num_reqs: int, steps: int, vocab: int, greedy: list[int] | None):
    """num_reqs requests of steps drafts plus a bonus row each, the layout both
    kernels share: row cu[r] + s decides request r's draft token s."""
    rows = num_reqs * (steps + 1)
    # Scale 8 keeps the top of the distribution sharp enough that an argmax pick
    # accepts ~2/3 of the time and a max-tied pick ~40%: the sampled decisions sit
    # near the u boundary instead of clustering at always-accept or always-reject.
    target = torch.randn(rows, vocab, generator=g) * 8
    cu = torch.arange(num_reqs + 1, dtype=torch.int32) * (steps + 1)
    temps = torch.rand(num_reqs, generator=g) * 1.5 + 0.2
    if greedy is not None:
        temps[greedy] = 0.0
    return (
        target,
        cu,
        temps,
        torch.randint(-(2**62), 2**62, (num_reqs,), generator=g),
        torch.randint(0, 3000, (rows,), generator=g),
    )


def _drafts(g, target, cu, temps, steps: int, inside: bool) -> torch.Tensor:
    """Draft tokens: the row argmax 60% of the time (so acceptance varies), else a
    random top-64 entry for a sampled target staying inside, or a random vocab token,
    which for a sampled target sometimes falls out of the top-64. Every non-argmax
    inside pick of a sampled target is tied to the row max in the logits: a near
    coin-flip against u, so the accept decisions straddle the draw -- a kernel
    drawing from a different stream, or at different offsets, flips them -- instead
    of clustering at always or never. A greedy target's tokens need no logprob, so
    any id stays decidable."""
    num_reqs = int(cu.numel() - 1)
    vocab = target.shape[1]
    _, ids = torch.topk(target, TOPK, dim=-1)
    tokens = torch.zeros(num_reqs, steps, dtype=torch.int64)
    for r in range(num_reqs):
        for s in range(steps):
            row = int(cu[r]) + s
            sampled = inside and float(temps[r]) != 0.0
            if torch.rand(1, generator=g) < 0.6:
                token = int(ids[row, 0])
            elif sampled:
                token = int(ids[row, int(torch.randint(0, TOPK, (1,), generator=g))])
                target[row, token] = target[row].max()
            else:
                token = int(torch.randint(0, vocab, (1,), generator=g))
            tokens[r, s] = token
    return tokens


def _full(target, cu, temps, seeds, pos, draft_tokens, draft_values=None):
    """The existing full-input path: mrv2_compute_local_logits_stats then
    mrv2_rejection over the whole logits. Returns (sampled, rejected, accept), where
    accept[r, s] holds iff the full path accepted draft token s."""
    num_reqs = int(cu.numel() - 1)
    steps = draft_tokens.shape[1]
    rows, vocab = target.shape
    nb = math.ceil(vocab / BLOCK)
    has_draft = draft_values is not None
    req_of_row = torch.zeros(rows, dtype=torch.int32)
    local_pos = torch.zeros(rows, dtype=torch.int32)
    for r in range(num_reqs):
        req_of_row[int(cu[r]) : int(cu[r + 1])] = r
        local_pos[int(cu[r]) : int(cu[r + 1])] = torch.arange(
            int(cu[r + 1]) - int(cu[r]), dtype=torch.int32
        )
    t_arg = torch.zeros(rows, nb, dtype=torch.int64)
    t_max, t_sum, d_max, d_sum = (torch.zeros(rows, nb) for _ in range(4))
    torch.ops._spyre_C.mrv2_compute_local_logits_stats(
        [rows, nb], t_arg, nb, t_max, nb, t_sum, nb, d_max, nb, d_sum, nb,
        target, vocab, draft_values, steps * vocab, vocab, None,
        req_of_row, local_pos, temps, vocab, rows, BLOCK, has_draft,
    )  # fmt: skip
    draft_flat = torch.zeros(rows, dtype=torch.int64)
    for r in range(num_reqs):
        n = int(cu[r + 1]) - int(cu[r]) - 1
        draft_flat[int(cu[r]) + 1 : int(cu[r + 1])] = draft_tokens[r, :n]
    sampled = torch.zeros(num_reqs, steps, dtype=torch.int64)
    rejected = torch.zeros(num_reqs, dtype=torch.int32)
    torch.ops._spyre_C.mrv2_rejection(
        [num_reqs], sampled, steps, rejected, torch.zeros(num_reqs), torch.zeros(num_reqs),
        target, vocab, t_arg, nb, t_max, nb, t_sum, nb, draft_flat,
        draft_values, steps * vocab, vocab, None, d_max, nb, d_sum, nb,
        cu, torch.arange(num_reqs, dtype=torch.int32), temps, seeds, pos,
        None, None, None, 0, None, 0.0, nb, nb, has_draft, False, False, 0,
    )  # fmt: skip
    accept = torch.arange(steps) < rejected[:, None]
    return sampled, rejected, accept


def _reductions(target):
    """Unit 1's own CPU math, as one full-vocab shard delivers it (what TP1 hands
    the op): the topk both-outputs reduction, packed to float64 and merged, whose
    (value desc, id asc) order makes ids[:, 0] the first-index argmax the full path
    compares against. A NaN or all-masked row arrives NaN-marked, fail closed."""
    rows = target.shape[0]
    real = torch.ones(target.shape[1], dtype=torch.bool)
    packed = device_reductions.pack_reductions(
        lambda: device_reductions.shard_reductions(target, real, TOPK), 0, rows, TOPK
    )
    values, ids, lse = device_reductions.combine_reductions([packed], rows, TOPK)
    return values.to(torch.float32), ids, lse.to(torch.float32)


def _reduced(values, ids, lse, cu, temps, seeds, pos, draft_tokens, draft_logprobs=None):
    num_reqs = int(cu.numel() - 1)
    steps = draft_tokens.shape[1]
    accept = torch.zeros(num_reqs, steps, dtype=torch.bool)
    first = torch.zeros(num_reqs, dtype=torch.int32)
    needs = torch.zeros(num_reqs, dtype=torch.bool)
    torch.ops._spyre_C.mrv2_reduced_rejection(
        [num_reqs], accept, steps, first, needs,
        values, TOPK, ids, TOPK, lse, draft_tokens, steps, cu,
        draft_logprobs, steps if draft_logprobs is not None else 0,
        temps, seeds, pos, TOPK, draft_logprobs is not None,
    )  # fmt: skip
    return accept, first, needs


def _assert_parity(reject_len, full_rejected, accept, full_accept, needs) -> None:
    ok = ~needs
    assert (reject_len[ok] == full_rejected[ok]).all()
    assert (accept[ok] == full_accept[ok]).all()


def _tl_rand32(seed: int, pos: int) -> float:
    """The uniform both kernels draw at (seed, pos): Triton's tl.rand, modeled on
    test_logits_reference's _philox."""
    s = seed & 0xFFFFFFFFFFFFFFFF
    c = _philox(
        [np.array([w], dtype=np.uint64) for w in (pos & M32, (pos >> 32) & M32, 0, 0)],
        s & M32,
        (s >> 32) & M32,
    )
    x = int(c[0][0])
    if x >= 1 << 31:
        x = M32 - x
    return float(max(np.float32(x) * np.float32(4.6566127342e-10), np.float32(4.6566127342e-10)))


def _draw_pos(seed: int, lo: float, hi: float) -> int:
    """A position whose drawn uniform lands in [lo, hi)."""
    for p in range(100_000):
        if lo <= _tl_rand32(seed, p) < hi:
            return p
    raise AssertionError("no position drew inside the band")


def _craft_row(target, tokens, cu, r: int, s: int, seed: int, pos: int, sign: int) -> None:
    """Request r's draft s becomes a two-token row whose drafted token sits at
    probability u * (1 + sign * 1e-3), u the uniform drawn at (seed, pos): just off
    the accept boundary, past the fp32 rounding between the two paths' logprobs
    (about 1e-6 in log space) but well inside any stream shift."""
    row = int(cu[r]) + s
    u = _tl_rand32(seed, pos)
    p = u * (1 + sign * 1e-3)
    target[row] = float("-inf")
    target[row, 7] = math.log(p / (1 - p))
    target[row, 881] = 0.0
    tokens[r, s] = 7


@pytest.mark.parametrize("vocab", [1029, 16421])
def test_greedy_target_matches_full_path(vocab: int) -> None:
    # All rows greedy, with free-range draft tokens: many fall outside the row
    # top-64, which a greedy target still decides -- accept is argmax equality, no
    # logprob needed -- so needs_full_row stays false everywhere.
    g = torch.Generator().manual_seed(0)
    target, cu, temps, seeds, pos = _batch(g, 4, 5, vocab, greedy=[0, 1, 2, 3])
    tokens = _drafts(g, target, cu, temps, 5, inside=False)
    sampled, rejected, accept = _full(target, cu, temps, seeds, pos, tokens)
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(values, ids, lse, cu, temps, seeds, pos, tokens)
    assert not needs.any()
    _assert_parity(r_first, rejected, r_accept, accept, needs)
    # Rejections and accepts both occur, so the comparison is not vacuous.
    assert (rejected < 5).any() and accept.any()
    # On a greedy rejection the full path's replacement is the target argmax, which
    # the reductions hold exactly as ids[:, 0].
    for r in range(4):
        at = int(rejected[r])
        if at < 5:
            assert int(sampled[r, at]) == int(ids[int(cu[r]) + at, 0])


def test_greedy_tie_break_matches_full_path() -> None:
    # A tied row maximum: the full path's argmax scan is strict->, so the lower id
    # wins, and combine's (value desc, id asc) order must deliver that same id in
    # ids[:, 0] -- a merge that dropped the id tie-break would flip both the greedy
    # accept and the rejection replacement.
    vocab = 1029
    num_reqs = 4
    g = torch.Generator().manual_seed(7)
    target = torch.randn(num_reqs * 2, vocab, generator=g) * 4
    cu = torch.arange(num_reqs + 1, dtype=torch.int32) * 2
    pos = torch.zeros(num_reqs * 2, dtype=torch.int64)
    seeds = torch.randint(-(2**62), 2**62, (num_reqs,), generator=g)
    tokens = torch.zeros(num_reqs, 1, dtype=torch.int64)
    for r in range(num_reqs):
        row = int(cu[r])
        target[row] = float("-inf")
        target[row, 7] = 5.0
        target[row, 40] = 5.0
        # even requests draft the higher id (rejected, replaced by 7), odd the lower
        tokens[r, 0] = 40 if r % 2 == 0 else 7
    temps = torch.zeros(num_reqs)
    sampled, rejected, accept = _full(target, cu, temps, seeds, pos, tokens)
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(values, ids, lse, cu, temps, seeds, pos, tokens)
    assert not needs.any()
    assert r_accept[:, 0].tolist() == [False, True, False, True]
    _assert_parity(r_first, rejected, r_accept, accept, needs)
    # The replacement on a tied rejection is the lower id, ids[:, 0].
    for r in range(0, num_reqs, 2):
        assert int(sampled[r, 0]) == 7 == int(ids[int(cu[r]), 0])


@pytest.mark.parametrize("vocab", [1029, 16421])
def test_sampled_target_inside_topk_matches_full_path(vocab: int) -> None:
    g = torch.Generator().manual_seed(1)
    target, cu, temps, seeds, pos = _batch(g, 4, 5, vocab, greedy=[1])
    tokens = _drafts(g, target, cu, temps, 5, inside=True)
    _, rejected, accept = _full(target, cu, temps, seeds, pos, tokens)
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(values, ids, lse, cu, temps, seeds, pos, tokens)
    assert not needs.any()
    _assert_parity(r_first, rejected, r_accept, accept, needs)
    # A mix of accepts and rejects, so the mask comparison is not vacuous.
    assert r_accept.any() and (~r_accept).any()


def test_sampled_target_out_of_topk_decides_the_bound_or_fails_closed() -> None:
    vocab = 1029
    g = torch.Generator().manual_seed(2)
    target, cu, temps, seeds, pos = _batch(g, 4, 5, vocab, greedy=[3])
    tokens = _drafts(g, target, cu, temps, 5, inside=True)
    # Request 0 accepts two crafted drafts, then hits a token outside its row top-64
    # whose bound is open (the K-th value minus the LSE is above log u): the prefix
    # stays decided (first_reject 2) and the row fails closed.
    for s in (0, 1):
        at = _draw_pos(int(seeds[0]), 0.05, 0.95)
        pos[int(cu[0]) + s] = at
        _craft_row(target, tokens, cu, 0, s, int(seeds[0]), at, 1)
    row0 = int(cu[0]) + 2
    pos[row0] = _draw_pos(int(seeds[0]), 0.001, 0.01)
    target[row0] = float("-inf")
    target[row0, :64] = 0.0
    target[row0, 64] = -1.0  # K-th value 0, bound ~-4.16 > log u
    tokens[0, 2] = 64
    # Request 1 hits an out-of-topk token whose bound sits far below log u: the ratio
    # test rejects without the full row, exactly as the full path does.
    row1 = int(cu[1])
    pos[row1] = _draw_pos(int(seeds[1]), 0.2, 0.8)
    target[row1] = float("-inf")
    target[row1, :64] = 0.0
    target[row1, 64] = -100.0
    tokens[1, 0] = 64
    _, rejected, accept = _full(target, cu, temps, seeds, pos, tokens)
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(values, ids, lse, cu, temps, seeds, pos, tokens)
    assert needs.tolist() == [True, False, False, False]
    assert int(r_first[0]) == 2 and int(r_first[1]) == 0
    assert not r_accept[1, 0]
    # The full path accepted the crafted prefix too.
    assert int(rejected[0]) >= 2
    _assert_parity(r_first, rejected, r_accept, accept, needs)


def test_sampled_target_out_of_topk_with_draft_logprobs_fails_closed() -> None:
    # The bound rejection only applies without draft logprobs: a tiny q can make the
    # full ratio test accept a token below the top-K bound, so the reduced kernel must
    # still ask for the full row.
    vocab = 1029
    g = torch.Generator().manual_seed(13)
    target, cu, temps, seeds, pos = _batch(g, 1, 1, vocab, greedy=None)
    temps = torch.ones(1)
    row = int(cu[0])
    pos[row] = _draw_pos(int(seeds[0]), 0.2, 0.8)
    target[row] = float("-inf")
    target[row, :64] = 0.0
    target[row, 64] = -10.0  # target logprob ~-14.16, bound ~-4.16 <= log u
    tokens = torch.zeros(1, 1, dtype=torch.int64)
    tokens[0, 0] = 64
    draft_values = torch.full((1, 1, vocab), float("-inf"))
    draft_values[0, 0, 64] = -20.0
    draft_values[0, 0, 881] = 0.0
    scaled = draft_values / temps[:, None, None]
    dlogp = scaled.log_softmax(-1).gather(2, tokens[..., None]).squeeze(-1)
    _, rejected, accept = _full(target, cu, temps, seeds, pos, tokens, draft_values)
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(
        values, ids, lse, cu, temps, seeds, pos, tokens, draft_logprobs=dlogp
    )
    assert bool(accept[0, 0])  # the full path accepts: q makes the ratio test pass
    assert int(rejected[0]) > 0
    assert needs.tolist() == [True]
    assert int(r_first[0]) == 0
    assert not r_accept[0, 0]


@pytest.mark.parametrize("vocab", [1029, 16421])
def test_sampled_target_out_of_topk_decisive_rejections_match_full_path(vocab: int) -> None:
    g = torch.Generator().manual_seed(12)
    target, cu, temps, seeds, pos = _batch(g, 4, 5, vocab, greedy=None)
    # One huge logit and a 63-token plateau leave every outside token's bound at -50,
    # far below the smallest possible log u: all out-of-topk tests are decisive.
    for row in range(target.shape[0]):
        target[row] = float("-inf")
        target[row, 0] = 50.0
        target[row, 1:TOPK] = 0.0
    tokens = _drafts(g, target, cu, temps, 5, inside=False)
    tokens[0, 0] = TOPK + 1  # an outside token, rejected by the bound alone
    _, rejected, accept = _full(target, cu, temps, seeds, pos, tokens)
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(values, ids, lse, cu, temps, seeds, pos, tokens)
    assert not needs.any()
    assert r_accept.any() and (~r_accept).any()
    assert int(r_first[0]) == 0 and not r_accept[0, 0]
    _assert_parity(r_first, rejected, r_accept, accept, needs)


def test_stochastic_boundary_tracks_the_drawn_uniform() -> None:
    # Draft tokens sit just above and below the drawn uniform, so every decision
    # flips with the stream: a kernel drawing from a different stream, or indexing
    # pos differently, cannot reproduce the mask. The full path agrees at the same
    # boundaries.
    vocab = 1029
    num_reqs = 12
    g = torch.Generator().manual_seed(6)
    target = torch.randn(num_reqs * 2, vocab, generator=g) * 4
    cu = torch.arange(num_reqs + 1, dtype=torch.int32) * 2
    pos = torch.zeros(num_reqs * 2, dtype=torch.int64)
    seeds = torch.randint(-(2**62), 2**62, (num_reqs,), generator=g)
    tokens = torch.zeros(num_reqs, 1, dtype=torch.int64)
    expected = []
    for r in range(num_reqs):
        band = (r % 6) / 6  # the drawn u spreads over (0, 1); a wrong one lands elsewhere
        at = _draw_pos(int(seeds[r]), band + 0.02, band + 1 / 6 - 0.02)
        pos[int(cu[r])] = at
        sign = 1 if r % 2 == 0 else -1
        _craft_row(target, tokens, cu, r, 0, int(seeds[r]), at, sign)
        expected.append(sign > 0)
    temps = torch.ones(num_reqs)
    _, rejected, accept = _full(target, cu, temps, seeds, pos, tokens)
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(values, ids, lse, cu, temps, seeds, pos, tokens)
    assert not needs.any()
    assert r_accept[:, 0].tolist() == expected
    assert accept[:, 0].tolist() == expected
    _assert_parity(r_first, rejected, r_accept, accept, needs)


def test_uneven_request_lengths_and_padded_drafts() -> None:
    # cu_num_logits exists because requests carry different draft counts, and the
    # family pads a request's unused draft slots with negative tokens: request 2
    # carries two drafts (its tail rows are absent from cu), the greedy request 0
    # hits a padded -1 mid-chain (rejected, replaced by the argmax, as the full
    # path's `&& valid` does) and the sampled request 1 stops verifying at one, as
    # the full path's `verifying && valid` does.
    vocab = 1029
    g = torch.Generator().manual_seed(8)
    counts = [5, 5, 2, 5]
    num_reqs, steps = len(counts), 5
    rows = sum(c + 1 for c in counts)
    cu = torch.tensor([0, 6, 12, 15, 21], dtype=torch.int32)
    target = torch.randn(rows, vocab, generator=g) * 8
    temps = torch.rand(num_reqs, generator=g) * 1.5 + 0.2
    temps[0] = 0.0
    seeds = torch.randint(-(2**62), 2**62, (num_reqs,), generator=g)
    pos = torch.randint(0, 3000, (rows,), generator=g)
    _, top_ids = torch.topk(target, TOPK, dim=-1)
    tokens = torch.full((num_reqs, steps), -1, dtype=torch.int64)
    # The greedy request's drafts are argmax picks, which always accept, so its
    # padded -1 at s=2 is what stops the chain; request 1's first three drafts are
    # crafted just above the drawn uniform for the same guarantee.
    for s in range(2):
        tokens[0, s] = int(top_ids[int(cu[0]) + s, 0])
    for s in range(3):
        at = _draw_pos(int(seeds[1]), 0.05, 0.95)
        pos[int(cu[1]) + s] = at
        _craft_row(target, tokens, cu, 1, s, int(seeds[1]), at, 1)
    for s in range(counts[2]):
        tokens[2, s] = int(top_ids[int(cu[2]) + s, 0])
    for s in range(counts[3]):
        tokens[3, s] = int(top_ids[int(cu[3]) + s, 0])
    # The padded tokens clamp to 0, so a kernel deciding them anyway (dropping
    # the sampled break or the greedy `&& valid`) would accept: row (0, 2) holds
    # token 0 as its argmax and row (1, 3) puts token 0 just above the drawn
    # uniform. The correct kernel never decides either row.
    target[int(cu[0]) + 2] = float("-inf")
    target[int(cu[0]) + 2, 0] = 5.0
    at = _draw_pos(int(seeds[1]), 0.05, 0.95)
    pos[int(cu[1]) + 3] = at
    p = _tl_rand32(int(seeds[1]), at) * 1.001
    target[int(cu[1]) + 3] = float("-inf")
    target[int(cu[1]) + 3, 0] = math.log(p / (1 - p))
    target[int(cu[1]) + 3, 881] = 0.0
    _, rejected, accept = _full(target, cu, temps, seeds, pos, tokens)
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(values, ids, lse, cu, temps, seeds, pos, tokens)
    assert not needs.any()
    _assert_parity(r_first, rejected, r_accept, accept, needs)
    # The padded drafts stop their chains at the family's conventions, and the
    # short request's mask tail stays clear with its length capped at its own
    # drafts.
    assert int(r_first[0]) == 2 and int(r_first[1]) == 3
    assert int(r_first[2]) <= 2 and not r_accept[2, 2:].any()


def test_sampled_target_with_draft_logprobs_matches_full_path() -> None:
    vocab = 1029
    g = torch.Generator().manual_seed(3)
    target, cu, temps, seeds, pos = _batch(g, 4, 5, vocab, greedy=[0])
    tokens = _drafts(g, target, cu, temps, 5, inside=True)
    draft_values = torch.randn(4, 5, vocab, generator=g) * 4
    # Crafted q boundaries on requests 1 and 2: the drafter is two-token with
    # q(x) = Q at the drafted token and the target's p(x) sits at u * Q * (1 +/-
    # 1e-3), so a wrong draft_logprobs read -- a shifted index, a dropped term --
    # moves the threshold off u * Q and flips the row. Neighboring rows carry
    # distinct Q so a column-shifted read substitutes a different threshold.
    for r, s, sign, q in ((1, 0, 1, 0.1), (1, 1, -1, 0.9), (2, 0, 1, 0.9), (2, 1, -1, 0.1)):
        row = int(cu[r]) + s
        at = _draw_pos(int(seeds[r]), 0.05, 0.95)
        pos[row] = at
        p = _tl_rand32(int(seeds[r]), at) * q * (1 + sign * 1e-3)
        target[row] = float("-inf")
        target[row, 7] = math.log(p / (1 - p))
        target[row, 881] = 0.0
        tokens[r, s] = 7
        draft_values[r, s] = float("-inf")
        draft_values[r, s, 7] = math.log(q) * float(temps[r])
        draft_values[r, s, 881] = math.log(1 - q) * float(temps[r])
    _, rejected, accept = _full(target, cu, temps, seeds, pos, tokens, draft_values)
    # q(x) as the caller computes it: the drafter's log-softmax at the drafted token.
    scaled = draft_values / torch.where(temps > 0, temps, torch.ones_like(temps))[:, None, None]
    dlogp = scaled.log_softmax(-1).gather(2, tokens[..., None]).squeeze(-1)
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(
        values, ids, lse, cu, temps, seeds, pos, tokens, draft_logprobs=dlogp
    )
    assert not needs.any()
    _assert_parity(r_first, rejected, r_accept, accept, needs)
    # The crafted rows accept and reject around u * q, so a wrong q read flips
    # them and the comparison is not vacuous.
    assert r_accept[1, 0] and not r_accept[1, 1]
    assert r_accept[2, 0] and not r_accept[2, 1]
    assert r_accept.any() and (~r_accept).any()


def test_nan_row_fails_closed() -> None:
    vocab = 1029
    g = torch.Generator().manual_seed(4)
    target, cu, temps, seeds, pos = _batch(g, 3, 4, vocab, greedy=None)
    target[int(cu[1]), 100] = float("nan")
    tokens = _drafts(g, target, cu, temps, 4, inside=True)
    # The drafted token is the id combine delivers for a NaN-marked row (it zeroes
    # them), so the flag cannot come from the out-of-topk route instead: only the
    # NaN itself can set needs_full_row.
    tokens[1, 0] = 0
    _, rejected, accept = _full(target, cu, temps, seeds, pos, tokens)
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(values, ids, lse, cu, temps, seeds, pos, tokens)
    assert needs.tolist() == [False, True, False]
    assert int(r_first[1]) == 0
    _assert_parity(r_first, rejected, r_accept, accept, needs)


def test_all_masked_row_fails_closed() -> None:
    vocab = 1029
    g = torch.Generator().manual_seed(5)
    target, cu, temps, seeds, pos = _batch(g, 3, 4, vocab, greedy=None)
    target[int(cu[2])] = float("-inf")
    tokens = _drafts(g, target, cu, temps, 4, inside=True)
    # As in the NaN case: token 0 is findable in the zeroed ids, so only the
    # non-finite values/lse can fail the row closed.
    tokens[2, 0] = 0
    _, rejected, accept = _full(target, cu, temps, seeds, pos, tokens)
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(values, ids, lse, cu, temps, seeds, pos, tokens)
    assert needs.tolist() == [False, False, True]
    assert int(r_first[2]) == 0
    _assert_parity(r_first, rejected, r_accept, accept, needs)


def test_nan_bonus_row_fails_closed() -> None:
    """A greedy request that accepted every draft stops on its bonus row, which
    the draft loop never visits: a NaN bonus row must still fail closed instead
    of emitting a zeroed (or card-topk) ids[:, 0]."""
    vocab = 1029
    g = torch.Generator().manual_seed(10)
    target, cu, temps, seeds, pos = _batch(g, 3, 4, vocab, greedy=[0, 1, 2])
    tokens = _drafts(g, target, cu, temps, 4, inside=False)
    _, top_ids = torch.topk(target, TOPK, dim=-1)
    # Request 1's drafts are all argmax picks, so its stop row is the bonus row.
    for s in range(4):
        tokens[1, s] = int(top_ids[int(cu[1]) + s, 0])
    target[int(cu[1]) + 4, 100] = float("nan")
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(values, ids, lse, cu, temps, seeds, pos, tokens)
    assert int(r_first[1]) == 4
    assert needs.tolist() == [False, True, False]


def test_nan_zero_draft_row_fails_closed() -> None:
    """A zero-draft request's only row is its stop row: a NaN there fails closed
    like any other row the reduced kernel cannot decide."""
    vocab = 1029
    g = torch.Generator().manual_seed(11)
    rows = 5 + 1 + 5
    target = torch.randn(rows, vocab, generator=g) * 8
    cu = torch.tensor([0, 5, 6, 11], dtype=torch.int32)
    temps = torch.zeros(3)
    seeds = torch.randint(-(2**62), 2**62, (3,), generator=g)
    pos = torch.randint(0, 3000, (rows,), generator=g)
    _, top_ids = torch.topk(target, TOPK, dim=-1)
    tokens = torch.zeros(3, 4, dtype=torch.int64)
    for s in range(4):
        tokens[0, s] = int(top_ids[int(cu[0]) + s, 0])
        tokens[2, s] = int(top_ids[int(cu[2]) + s, 0])
    target[int(cu[1]), 100] = float("nan")
    values, ids, lse = _reductions(target)
    r_accept, r_first, needs = _reduced(values, ids, lse, cu, temps, seeds, pos, tokens)
    assert needs.tolist() == [False, True, False]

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

"""The host N-gram matcher reproduces upstream's scan/finalize semantics."""

import random

import pytest
import torch


def _op(name: str):
    from spyre_inference.v1.sample.sampling_kernels import has_sampling_kernels

    if not has_sampling_kernels():
        return None
    try:
        return getattr(torch.ops._spyre_C, name, None)
    except Exception:
        return None


pytestmark = pytest.mark.skipif(
    _op("mrv2_ngram_scan") is None or _op("mrv2_ngram_finalize") is None,
    reason="csrc N-gram host kernels are not built",
)


def _pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _reference(tokens, idx, total_len, num_sampled, last, max_len, min_n, max_n, k, block_l):
    """Python transliteration of upstream's `_ngram_scan_kernel` + `_ngram_finalize_kernel`."""
    num_reqs = len(idx)
    n_blocks = -(-max_len // block_l)
    lp1 = max_len + 1
    scratch = [[0] * n_blocks for _ in range(num_reqs)]
    drafts = [[0] * k for _ in range(num_reqs)]

    for b in range(num_reqs):
        req = idx[b]
        seq_len = total_len[req]
        sampled = num_sampled[b]
        best_blocks = scratch[b]
        for blk in range(n_blocks):
            if not sampled or seq_len < min_n or blk * block_l > seq_len - min_n - 1:
                best_blocks[blk] = 0
                continue
            row = tokens[req]
            best = 0
            for n_iter in range(min_n, max_n + 1):
                max_pos = seq_len - n_iter - 1
                for i in range(block_l):
                    pos = blk * block_l + i
                    if pos < 0 or pos > max_pos:
                        continue
                    if all(
                        row[pos + j] == row[seq_len - n_iter + j]
                        for j in range(n_iter)
                    ):
                        best = max(best, n_iter * lp1 + pos + 1)
            best_blocks[blk] = best

        score = max(best_blocks, default=0)
        has_match = score > 0
        s1 = score - 1
        best_n = s1 // lp1 if has_match else 0
        best_pos = s1 - best_n * lp1 if has_match else 0
        draft_start = best_pos + best_n
        tokens_avail = max(seq_len - draft_start, 0)
        write_ok = sampled > 0 and has_match
        for slot in range(k):
            gather = min(draft_start + slot, max_len - 1)
            valid = slot < tokens_avail and write_ok
            drafts[b][slot] = tokens[req][gather] if valid else last[req]
    return drafts, scratch


def _run(tokens, idx, total_len, num_sampled, last, max_len, min_n, max_n, k, block_l):
    num_reqs = len(idx)
    n_blocks = -(-max_len // block_l)
    scratch = torch.zeros(num_reqs, n_blocks, dtype=torch.int64)
    drafts = torch.zeros(num_reqs, k, dtype=torch.int64)
    torch.ops._spyre_C.mrv2_ngram_scan(  # ty: ignore[invalid-argument-type]
        [num_reqs, n_blocks],
        tokens,
        tokens.stride(0),
        idx,
        total_len,
        num_sampled,
        scratch,
        scratch.stride(0),
        max_len,
        min_n,
        max_n,
        _pow2(max_n),
        block_l,
    )
    torch.ops._spyre_C.mrv2_ngram_finalize(  # ty: ignore[invalid-argument-type]
        [num_reqs],
        tokens,
        tokens.stride(0),
        idx,
        total_len,
        num_sampled,
        last.view(-1),
        scratch,
        scratch.stride(0),
        drafts,
        max_len,
        n_blocks,
        k,
        _pow2(k),
        _pow2(n_blocks),
    )
    return drafts, scratch


def _check(tokens, total_len, num_sampled, last, idx, min_n, max_n, k, block_l):
    max_len = tokens.shape[1]
    expected_drafts, expected_scratch = _reference(
        tokens.tolist(),
        idx.tolist(),
        total_len.tolist(),
        num_sampled.tolist(),
        last.tolist(),
        max_len,
        min_n,
        max_n,
        k,
        block_l,
    )
    drafts, scratch = _run(
        tokens, idx, total_len, num_sampled, last, max_len, min_n, max_n, k, block_l
    )
    assert drafts.tolist() == expected_drafts
    assert scratch.tolist() == expected_scratch


def test_repeated_suffix_proposes_the_continuation():
    # "1 2 3 4 5 | 1 2 3" -> the earlier window continues with 4 5.
    tokens = torch.tensor([[1, 2, 3, 4, 5, 1, 2, 3]], dtype=torch.int32)
    _check(
        tokens,
        torch.tensor([8], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([9], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        min_n=2,
        max_n=4,
        k=3,
        block_l=4,
    )


def test_no_match_fills_with_the_last_sampled_token():
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.int32)
    _check(
        tokens,
        torch.tensor([8], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([42], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        min_n=3,
        max_n=4,
        k=2,
        block_l=4,
    )


def test_ineligible_and_short_rows_are_filled():
    tokens = torch.tensor(
        [[1, 2, 3, 4, 1, 2, 3, 4], [5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.int32
    )
    _check(
        tokens,
        torch.tensor([8, 2], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([7, 9], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int64),
        min_n=2,
        max_n=3,
        k=4,
        block_l=4,
    )


def test_longest_window_wins_and_ties_take_the_rightmost_position():
    # Both the 2- and 3-token suffixes match; the 3-token match must win. The same
    # 3-token window also appears earlier, so the rightmost start wins.
    tokens = torch.tensor(
        [[1, 2, 3, 9, 1, 3, 4, 9, 1, 2, 3, 9, 1, 2, 3]], dtype=torch.int32
    )
    _check(
        tokens,
        torch.tensor([15], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        min_n=2,
        max_n=3,
        k=2,
        block_l=4,
    )


def test_block_boundaries_and_int64_tokens():
    tokens = torch.arange(64, dtype=torch.int64).remainder(7).reshape(1, 64)
    tokens[0, 60:] = tokens[0, 20:24]
    _check(
        tokens,
        torch.tensor([64], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        min_n=2,
        max_n=4,
        k=4,
        block_l=8,
    )


def test_randomized_against_reference():
    rng = random.Random(0)
    for _ in range(40):
        max_reqs, num_reqs, max_len = 6, 4, rng.choice([16, 32, 64])
        k, min_n = rng.randint(1, 4), rng.randint(1, 3)
        max_n, block_l = rng.randint(min_n, 5), rng.choice([4, 8, 16])
        tokens = torch.tensor(
            [[rng.randrange(6) for _ in range(max_len)] for _ in range(max_reqs)],
            dtype=torch.int32,
        )
        total_len = torch.tensor(
            [rng.randint(1, max_len) for _ in range(max_reqs)], dtype=torch.int32
        )
        num_sampled = torch.tensor(
            [rng.randint(0, 1) for _ in range(num_reqs)], dtype=torch.int32
        )
        last = torch.tensor(
            [rng.randrange(6) for _ in range(max_reqs)], dtype=torch.int64
        )
        idx = torch.tensor(rng.sample(range(max_reqs), num_reqs), dtype=torch.int64)
        _check(tokens, total_len, num_sampled, last, idx, min_n, max_n, k, block_l)

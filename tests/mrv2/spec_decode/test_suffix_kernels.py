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

"""The suffix-decoding csrc host kernels against references transcribed from upstream's
Triton source (vllm/v1/worker/gpu/spec_decode/suffix/speculator.py), which they must
match exactly, tie-breaks included."""

import pytest
import torch

from spyre_inference.v1.sample.sampling_kernels import has_sampling_kernels

pytestmark = pytest.mark.skipif(
    not has_sampling_kernels(), reason="csrc/ sampling kernels are not built"
)


def _op(name):
    def launch(grid, *args):
        getattr(torch.ops._spyre_C, name)(list(grid), *args)

    return launch


_suffix_local_scan_kernel = _op("mrv2_suffix_local_scan")
_suffix_finalize_kernel = _op("mrv2_suffix_finalize")
_suffix_ingest_kernel = _op("mrv2_suffix_ingest")

HASH_MUL = 0x9E3779B97F4A7C15 - (1 << 64)
MASK64 = (1 << 64) - 1


def _w64(x: int) -> int:
    x &= MASK64
    return x - (1 << 64) if x >= (1 << 63) else x


def _ref_bucket(hv: int, num_buckets: int) -> int:
    hv = _w64(hv)
    return ((hv >> 29) ^ hv) & (num_buckets - 1)


def _ref_local_scan(
    token_ids, idx_mapping, total_len, num_sampled, num_reqs, num_blocks, Lp1, MAX_DEPTH, BLOCK
):
    """Reference of _suffix_local_scan_kernel: per (row, block), the packed
    (match_len, end_pos) of the longest, then rightmost, earlier occurrence of the
    row's tail in its own history."""
    out = torch.zeros(num_reqs, num_blocks, dtype=torch.int64)
    for b in range(num_reqs):
        req = int(idx_mapping[b])
        seq_len = int(total_len[req])
        if not int(num_sampled[b]):
            continue
        row = token_ids[req].tolist()
        for blk in range(num_blocks):
            if blk * BLOCK >= seq_len:
                continue  # stays zero
            best = 0
            for p in range(blk * BLOCK, min((blk + 1) * BLOCK, len(row))):
                if p < 1 or p >= seq_len:
                    continue
                m = 0
                while (
                    m < MAX_DEPTH
                    and p - 1 - m >= 0
                    and seq_len - 1 - m >= 0
                    and row[p - 1 - m] == row[seq_len - 1 - m]
                ):
                    m += 1
                if m > 0:
                    best = max(best, m * Lp1 + p)
            out[b, blk] = best
    return out


def _ref_ingest(token_ids, docs, num_docs, total_len, corpus, head, doc_seq, table):
    """Reference of _suffix_ingest_kernel's placement: a ring of documents separated
    by -1, each wrapping to offset 0 when it does not fit, overwriting FIFO; every
    position indexed under its preceding 2 and 4 tokens, newest entry per slot."""
    corpus = corpus.clone()
    corpus_len = corpus.shape[0]
    flat = table.view(-1)
    num_buckets = table.shape[1]
    slots = table.shape[2]
    for f in range(num_docs):
        req = int(docs[2 * f])
        end = int(total_len[req])
        start = max(int(docs[2 * f + 1]), end - (corpus_len - 1))
        n = max(end - start, 0)
        if head + n + 1 > corpus_len:
            head = 0
        seq = doc_seq + f
        corpus[head + n] = -1
        row = token_ids[req].tolist()
        for j in range(n):
            corpus[head + j] = row[start + j]
        slot = seq % slots
        for j in range(n):
            hv = hv2 = 0
            for d in range(4):
                t = row[start + j - 1 - d] if j - 1 - d >= 0 else 0
                hv = _w64((hv ^ t) * HASH_MUL)
                if d == 1:
                    hv2 = hv
            val = _w64((seq << 32) | (head + j))
            if j >= 2:
                index = (num_buckets + _ref_bucket(hv2, num_buckets)) * slots + slot
                flat[index] = max(int(flat[index]), val)
            if j >= 4:
                index = _ref_bucket(hv, num_buckets) * slots + slot
                flat[index] = max(int(flat[index]), val)
        head += n + 1
    return corpus, head, doc_seq + num_docs


def _ref_corpus_draft(
    row_list, seq_len, table, corpus_list, corpus_len, num_buckets, slots, max_depth, k
):
    """Reference of _corpus_draft: the 16 hash-slot candidates, verified and extended
    against the corpus, then the frequency-voted chain with the best exact-fraction
    score (ties: longer match)."""
    depth_po2 = 1
    while depth_po2 < max_depth:
        depth_po2 *= 2
    c_count = 2 * slots
    flat = table.view(-1).tolist()
    corpus = corpus_list

    tail = [-2] * depth_po2
    for d in range(depth_po2):
        if d < max_depth and seq_len - 1 - d >= 0:
            tail[d] = row_list[seq_len - 1 - d]

    hv = 0
    for d in range(4):
        tok = row_list[seq_len - 1 - d] if seq_len - 1 - d >= 0 else 0
        hv = _w64((hv ^ tok) * HASH_MUL)
        if d == 1:
            bucket2 = _ref_bucket(hv, num_buckets)
    bucket4 = _ref_bucket(hv, num_buckets)

    cpos, c_len, vals_l, ok_l, cont_l = [], [], [], [], []
    for c in range(c_count):
        is4 = c < slots
        key_len = 4 if is4 else 2
        slot = bucket4 * slots + c if is4 else (num_buckets + bucket2) * slots + c - slots
        vals = flat[slot]
        cp = vals & 0xFFFFFFFF
        length = 0
        for d in range(depth_po2):
            if not (vals >= 0 and cp - 1 - d >= 0 and d < max_depth):
                break
            src = corpus[cp - 1 - d] if cp - 1 - d < corpus_len else -1
            if src != tail[d]:
                break
            length += 1
        nxt = corpus[cp] if vals >= 0 and cp < corpus_len else -1
        ok = vals >= 0 and nxt >= 0 and length >= key_len and seq_len >= key_len
        cpos.append(cp)
        c_len.append(length)
        vals_l.append(vals)
        ok_l.append(ok)
    # Duplicate positions and match lengths keep their first candidate.
    for c in range(c_count):
        for j in range(c):
            if ok_l[j] and cpos[j] == cpos[c]:
                ok_l[c] = False
    for c in range(c_count):
        cont = [-1] * k
        if ok_l[c]:
            for d in range(k):
                p = cpos[c] + d
                cont[d] = corpus[p] if p < corpus_len else -1
                if cont[d] < 0:
                    for e in range(d, k):
                        cont[e] = -1
                    break
        cont_l.append(cont)
    first = []
    for c in range(c_count):
        keep = ok_l[c]
        for j in range(c):
            if ok_l[j] and c_len[j] == c_len[c]:
                keep = False
        first.append(keep)

    best = (-1, 1, 0, 0, [0] * k)
    for i in range(c_count):
        if not first[i]:
            continue
        L = c_len[i]
        alive = [ok_l[c] and c_len[c] >= L for c in range(c_count)]
        den = max(sum(alive), 1)
        go = L > 0
        num = 0
        n_emit = 0
        chain = [0] * k
        for d in range(k):
            col = [cont_l[c][d] for c in range(c_count)]
            has = [alive[c] and col[c] >= 0 for c in range(c_count)]
            cnt = [
                sum(1 for j in range(c_count) if has[j] and col[j] == col[c]) if has[c] else 0
                for c in range(c_count)
            ]
            cmax = max(cnt) if cnt else 0
            newest = -1
            for c in range(c_count):
                if has[c] and cnt[c] == cmax:
                    newest = max(newest, vals_l[c])
            next_tok = 0
            for c in range(c_count):
                if has[c] and vals_l[c] == newest:
                    next_tok += col[c]
            go = go and cmax > 0
            if go:
                num += cmax
                chain[d] = next_tok
            n_emit += int(go)
            alive = [alive[c] and has[c] and col[c] == next_tok for c in range(c_count)]
        lhs, rhs = num * best[1], best[0] * den
        if lhs > rhs or (lhs == rhs and best[2] < L):
            best = (num, den, L, n_emit, chain)
    return best[2], best[4], best[3]


class TestLocalScan:
    def test_matches_the_reference(self):
        torch.manual_seed(0)
        for _ in range(100):
            max_reqs = int(torch.randint(1, 8, (1,)))
            length = int(torch.randint(1, 64, (1,)))
            depth = int(torch.randint(1, 25, (1,)))
            block = (8, 16, 32)[int(torch.randint(0, 3, (1,)))]
            lp1 = length + 1
            num_blocks = -(-length // block)
            token_ids = torch.randint(0, 4, (max_reqs, length), dtype=torch.int32)
            num_reqs = int(torch.randint(0, max_reqs + 1, (1,)))
            idx = torch.randperm(max_reqs, dtype=torch.int32)[:num_reqs]
            total = torch.randint(0, length + 1, (max_reqs,), dtype=torch.int32)
            sampled = torch.randint(0, 2, (num_reqs,), dtype=torch.int32)
            scratch = torch.zeros(max_reqs, num_blocks, dtype=torch.int64)

            _suffix_local_scan_kernel(
                (num_reqs, num_blocks),
                token_ids,
                token_ids.stride(0),
                idx,
                total,
                sampled,
                scratch,
                scratch.stride(0),
                lp1,
                depth,
                block,
            )
            expect = _ref_local_scan(
                token_ids, idx, total, sampled, num_reqs, num_blocks, lp1, depth, block
            )
            assert torch.equal(scratch[:num_reqs], expect)

    def test_long_histories_scan_in_parallel(self):
        # Past the op's single-thread threshold (65536 history tokens in the batch).
        torch.manual_seed(2)
        max_reqs, length, depth, block = 5, 20000, 24, 256
        num_blocks = -(-length // block)
        token_ids = torch.randint(0, 3, (max_reqs, length), dtype=torch.int32)
        idx = torch.tensor([4, 0, 2, 1], dtype=torch.int32)
        total = torch.tensor([20000, 19000, 3, 18000, 20000], dtype=torch.int32)
        sampled = torch.tensor([1, 1, 1, 0], dtype=torch.int32)
        scratch = torch.full((max_reqs, num_blocks), -3, dtype=torch.int64)
        _suffix_local_scan_kernel(
            (4, num_blocks),
            token_ids,
            token_ids.stride(0),
            idx,
            total,
            sampled,
            scratch,
            scratch.stride(0),
            length + 1,
            depth,
            block,
        )
        expect = _ref_local_scan(
            token_ids, idx, total, sampled, 4, num_blocks, length + 1, depth, block
        )
        assert torch.equal(scratch[:4], expect)

    def test_a_partial_prefill_scores_zero(self):
        token_ids = torch.tensor([[5, 5, 5, 5]], dtype=torch.int32)
        scratch = torch.zeros(1, 1, dtype=torch.int64)
        _suffix_local_scan_kernel(
            (1, 1),
            token_ids,
            4,
            torch.zeros(1, dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            scratch,
            1,
            5,
            4,
            4,
        )
        assert torch.equal(scratch, torch.zeros(1, 1, dtype=torch.int64))


class TestIngest:
    def _run(self, docs_spec, token_rows, total, corpus_len, num_buckets=8):
        num_docs = len(docs_spec)
        width = max(len(r) for r in token_rows)
        token_ids = torch.zeros(len(token_rows), width, dtype=torch.int32)
        for i, r in enumerate(token_rows):
            token_ids[i, : len(r)] = torch.tensor(r, dtype=torch.int32)
        docs = torch.tensor([c for pair in docs_spec for c in pair], dtype=torch.int32)
        total_len = torch.tensor(total, dtype=torch.int32)
        corpus = torch.full((corpus_len,), -7, dtype=torch.int32)
        table = torch.full((2, num_buckets, 8), -1, dtype=torch.int64)
        head = torch.zeros(1, dtype=torch.int64)
        seq = torch.zeros(1, dtype=torch.int64)
        head_out = torch.zeros(1, dtype=torch.int64)
        seq_out = torch.zeros(1, dtype=torch.int64)
        _suffix_ingest_kernel(
            (num_docs, 1),
            token_ids,
            token_ids.stride(0),
            docs,
            num_docs,
            total_len,
            corpus,
            corpus_len,
            head,
            seq,
            head_out,
            seq_out,
            table,
            HASH_MUL,
            num_buckets,
            8,
            1024,
        )
        ref_table = table.clone()
        ref_corpus, ref_head, ref_seq = _ref_ingest(
            token_ids, docs, num_docs, total_len, corpus, 0, 0, ref_table
        )
        assert torch.equal(corpus, ref_corpus)
        assert torch.equal(table, ref_table)
        assert int(head_out[0]) == ref_head and int(seq_out[0]) == ref_seq
        return corpus, table

    def test_appends_and_separates(self):
        corpus, table = self._run([(0, 0)], [[1, 2, 3, 4]], [4], corpus_len=16)
        assert corpus[:5].tolist() == [1, 2, 3, 4, -1]

    def test_wraps_when_a_doc_does_not_fit(self):
        corpus, _ = self._run([(0, 0), (1, 0)], [[1] * 6, [9, 9, 9]], [6, 3], corpus_len=10)
        # doc0 at 0..5, sep 6, head 7; doc1 needs 4 and 7 + 4 > 10, so it wraps to 0.
        assert corpus[:4].tolist() == [9, 9, 9, -1]
        # doc0's last two tokens and its separator survive past the wrap.
        assert corpus[4:7].tolist() == [1, 1, -1]

    def test_a_doc_that_fits_exactly_does_not_wrap(self):
        corpus, _ = self._run([(0, 0), (1, 0)], [[1] * 6, [9, 9]], [6, 2], corpus_len=10)
        # doc0 takes 0..6 (head 7); doc1 needs 3 and 7 + 3 == 10, so it stays.
        assert corpus.tolist() == [1, 1, 1, 1, 1, 1, -1, 9, 9, -1]

    def test_an_over_long_doc_keeps_the_newest_tokens(self):
        corpus, _ = self._run([(0, 0)], [[1, 2, 3, 4, 5, 6, 7]], [7], corpus_len=4)
        # cap - 1 = 3 tokens: 5, 6, 7 and the separator.
        assert corpus.tolist() == [5, 6, 7, -1]

    def test_fifo_overwrite_by_a_later_batch_doc(self):
        corpus, _ = self._run([(0, 0), (1, 0)], [[1] * 4, [2] * 5], [4, 5], corpus_len=8)
        # doc0 at 0..3 sep 4; doc1 needs 6 -> wraps to 0, covers 0..5.
        assert corpus[:6].tolist() == [2, 2, 2, 2, 2, -1]

    def test_index_entries_hold_the_newest_occurrence(self):
        corpus, table = self._run(
            [(0, 0), (1, 0)], [[1, 2, 1, 2], [3, 1, 2, 1, 2]], [4, 5], corpus_len=32
        )
        # Every entry packs (doc_seq << 32) | position, and doc 1's re-occurrences
        # of doc 0's keys win their slot: the doc-1 row repeats (1, 2) twice.
        vals = [v for v in table.view(-1).tolist() if v >= 0]
        assert vals
        assert all(0 <= (v & 0xFFFFFFFF) < 32 and v >> 32 in (0, 1) for v in vals)
        assert any(v >> 32 == 1 for v in vals)

    def test_hash_wraps_int64_like_triton(self):
        # Large tokens force the fold past 2**63; the bucket must stay in range and
        # match the reference's modular arithmetic.
        torch.manual_seed(3)
        row = torch.randint(1 << 30, 1 << 31, (1, 16), dtype=torch.int32)
        corpus, table = self._run([(0, 0)], row.tolist(), [16], corpus_len=64)
        ref_corpus, _, _ = _ref_ingest(
            row,
            torch.tensor([0, 0]),
            1,
            torch.tensor([16], dtype=torch.int32),
            torch.full((64,), -7, dtype=torch.int32),
            0,
            0,
            torch.full((2, 8, 8), -1, dtype=torch.int64),
        )
        assert torch.equal(corpus, ref_corpus)
        for v in table.view(-1).tolist():
            if v >= 0:
                assert 0 <= (v & 0xFFFFFFFF) < 64


class TestCorpusDraft:
    def test_matches_the_reference(self):
        torch.manual_seed(1)
        num_buckets, slots, depth, k = 8, 8, 6, 3
        corpus_len = 96
        for _ in range(60):
            corpus = torch.randint(0, 4, (corpus_len,), dtype=torch.int32).tolist()
            # Realistic separators and a repeated phrase to vote on.
            for cut in (20, 50, 80):
                corpus[cut] = -1
            row = torch.randint(0, 4, (24,), dtype=torch.int32).tolist()
            table = torch.randint(-1, 1 << 40, (2, num_buckets, slots), dtype=torch.int64)
            flat = table.view(-1)
            for i in range(flat.numel()):
                if int(flat[i]) >= 0:
                    flat[i] = torch.randint(0, corpus_len, (1,)).item() | (1 << 32)
            seq_len = int(torch.randint(4, 25, (1,)))

            g_len, g_chain, g_n = _ref_corpus_draft(
                row, seq_len, table, corpus, corpus_len, num_buckets, slots, depth, k
            )
            m_len, m_chain, m_n = _run_corpus_draft(
                row, seq_len, table, corpus, num_buckets, slots, depth, k
            )
            assert (m_len, m_n, m_chain) == (g_len, g_n, g_chain)

    def test_votes_pick_the_most_frequent_continuation(self):
        # Three documents continue (7, 8) with 5, 5 and 6. The 2-gram key's
        # candidates vote 5 at the first slot; the chain stops at the separator.
        corpus = [9, 9, 7, 8, 5, -1, 9, 9, 7, 8, 5, -1, 9, 9, 7, 8, 6, -1]
        row = [3, 3, 7, 8]
        num_buckets, slots, depth, k = 8, 8, 4, 2
        table = torch.full((2, num_buckets, slots), -1, dtype=torch.int64)
        hv = 0
        for d in range(4):
            tok = row[len(row) - 1 - d] if len(row) - 1 - d >= 0 else 0
            hv = _w64((hv ^ tok) * HASH_MUL)
            if d == 1:
                hv2 = hv
        bucket2 = _ref_bucket(hv2, num_buckets)
        # Candidates continue from the token after each (7, 8) pair.
        table[1, bucket2, 0] = (1 << 32) | 4
        table[1, bucket2, 1] = (1 << 32) | 10
        table[1, bucket2, 2] = (1 << 32) | 16
        m_len, m_chain, m_n = _run_corpus_draft(row, 4, table, corpus, num_buckets, slots, depth, k)
        assert m_chain == [5, 0]
        assert m_len == 2 and m_n == 1


def _run_corpus_draft(row, seq_len, table, corpus_list, num_buckets, slots, depth, k):
    """_corpus_draft through the finalize op, as (match_len, chain, num_tokens).

    The corpus draft replaces the local one exactly while the local match is shorter, and
    a local match ending at the history's end drafts nothing; so the corpus match length
    is the number of local lengths the corpus still beats."""
    token_ids = torch.tensor([row], dtype=torch.int32)
    corpus = torch.tensor(corpus_list, dtype=torch.int32)
    lp1 = len(row) + 1
    match_len, chain, num_tokens = 0, [0] * k, 0
    for local_len in range(depth + 1):
        drafts = torch.zeros(1, k, dtype=torch.int64)
        num_valid = torch.zeros(1, dtype=torch.int32)
        _suffix_finalize_kernel(
            (1,),
            token_ids,
            token_ids.stride(0),
            torch.zeros(1, dtype=torch.int32),
            torch.tensor([seq_len], dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
            torch.tensor([-5], dtype=torch.int64),
            torch.tensor([[local_len * lp1 + seq_len]], dtype=torch.int64),
            1,
            1,
            lp1,
            corpus,
            len(corpus_list),
            table,
            drafts,
            num_valid,
            None,
            None,
            None,
            None,
            True,
            False,
            HASH_MUL,
            num_buckets,
            slots,
            depth,
            1 << (depth - 1).bit_length(),
            k,
            1 << (k - 1).bit_length(),
            1,
        )
        if int(num_valid[0]) == 0:
            break
        match_len = local_len + 1
        if local_len == 0:
            num_tokens = int(num_valid[0])
            chain = [t if i < num_tokens else 0 for i, t in enumerate(drafts[0].tolist())]
    return match_len, chain, num_tokens


class TestFinalize:
    def _run(
        self,
        token_rows,
        idx,
        total,
        sampled,
        scratch_rows,
        corpus,
        table,
        k=3,
        has_corpus=True,
        last=None,
    ):
        num_reqs = len(idx)
        max_reqs = len(token_rows)
        length = len(token_rows[0]) if max_reqs else 8
        token_ids = torch.tensor(token_rows, dtype=torch.int32)
        idx_mapping = torch.tensor(idx, dtype=torch.int32)
        total_len = torch.tensor(total, dtype=torch.int32)
        num_sampled = torch.tensor(sampled, dtype=torch.int32)
        last_sampled = torch.tensor(
            last if last is not None else [7] * max_reqs, dtype=torch.int64
        ).view(-1)
        num_blocks = scratch_rows.shape[1]
        drafts = torch.zeros(max_reqs, k, dtype=torch.int64)
        num_valid = torch.zeros(max_reqs, dtype=torch.int32)
        depth = 8
        depth_po2 = 8
        num_buckets = table.shape[1] if table is not None else 8
        _suffix_finalize_kernel(
            (num_reqs,),
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            total_len,
            num_sampled,
            last_sampled,
            scratch_rows,
            scratch_rows.stride(0),
            num_blocks,
            length + 1,
            corpus,
            corpus.shape[0] if corpus is not None else 1,
            table if table is not None else torch.zeros(2, 8, 8, dtype=torch.int64),
            drafts,
            num_valid,
            None,
            None,
            None,
            None,
            has_corpus,
            False,
            HASH_MUL,
            num_buckets,
            8,
            depth,
            depth_po2,
            k,
            max(1, k),
            max(1, 1 << max(num_blocks - 1, 0).bit_length()),
        )
        return drafts[:num_reqs], num_valid[:num_reqs]

    def test_drafts_from_own_history(self):
        row = [1, 2, 3, 4, 1, 2, 3, 4]
        # Best local match: suffix (1,2,3,4) occurs at 0, so the draft is (1,2,3).
        scratch = torch.tensor([[4 * 9 + 4, 0]], dtype=torch.int64)
        drafts, num_valid = self._run(
            [row], [0], [8], [1], scratch, corpus=None, table=None, has_corpus=False
        )
        assert drafts.tolist() == [[1, 2, 3]]
        assert num_valid.tolist() == [3]

    def test_filler_rows_repeat_the_last_sampled_token(self):
        row = [1, 2, 3]
        scratch = torch.tensor([[0, 0]], dtype=torch.int64)
        drafts, num_valid = self._run(
            [row],
            [0],
            [3],
            [1],
            scratch,
            corpus=None,
            table=None,
            has_corpus=False,
            last=[9],
        )
        assert drafts.tolist() == [[9, 9, 9]]
        assert num_valid.tolist() == [0]

    def test_a_partial_prefill_drafts_nothing(self):
        row = [1, 2, 3]
        scratch = torch.tensor([[9, 0]], dtype=torch.int64)
        drafts, num_valid = self._run(
            [row],
            [0],
            [3],
            [0],
            scratch,
            corpus=None,
            table=None,
            has_corpus=False,
            last=[9],
        )
        assert drafts.tolist() == [[9, 9, 9]]
        assert num_valid.tolist() == [0]

    def test_draft_cut_at_max_model_len(self):
        row = [5, 5, 5]
        # Match ending at 3 (the last position): idx 3..5 run past seq_len 3.
        scratch = torch.tensor([[1 * 4 + 3, 0]], dtype=torch.int64)
        drafts, num_valid = self._run(
            [row],
            [0],
            [3],
            [1],
            scratch,
            corpus=None,
            table=None,
            has_corpus=False,
            k=3,
        )
        assert num_valid.tolist() == [0]

    def test_corpus_wins_only_on_a_longer_match(self):
        row = [1, 2, 3, 4]
        corpus = torch.tensor([9, 9, 1, 2, 3, 4, 8, -1], dtype=torch.int32)
        table = torch.full((2, 8, 8), -1, dtype=torch.int64)
        # Local: suffix (3,4) occurs at 1..2, draft (3, 4) plus one past it.
        scratch = torch.tensor([[2 * 5 + 3, 0]], dtype=torch.int64)
        # Point the 2-gram bucket at corpus position 6, right after a 4-token match.
        hv = 0
        for d in range(4):
            tok = row[len(row) - 1 - d]
            hv = _w64((hv ^ tok) * HASH_MUL)
            if d == 1:
                hv2 = hv
        table[1, _ref_bucket(hv2, 8), 0] = (1 << 32) | 6
        drafts, num_valid = self._run(
            [row], [0], [4], [1], scratch, corpus=corpus, table=table, k=3
        )
        # The corpus match is 4 long (vs the local 2), so it wins; its chain runs
        # to the separator, leaving one real draft followed by fillers.
        assert drafts[0, :1].tolist() == [8]
        assert num_valid.tolist() == [1]

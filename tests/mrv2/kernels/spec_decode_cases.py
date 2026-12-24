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

"""Parity cases for the spec-decode host kernels: the rejection sampler XPress
verifies with and DFlash's input prep. Registered into parity_cases.CASES."""

import types

import numpy as np
import torch

from .parity_cases import _logits, _m, _perm, case

_RS = "gpu.spec_decode.rejection_sampler_utils"


def _spec_batch(g, num_reqs: int, steps: int, vocab: int, greedy_mix: bool, invalid: bool):
    """Per request 1 + n_drafts logits rows (n_drafts in [0, steps]), request-major."""
    max_reqs = num_reqs + 3
    n_drafts = torch.randint(0, steps + 1, (num_reqs,), generator=g)
    n_drafts[0] = steps
    rows = (n_drafts + 1).to(torch.int32)
    cu = torch.cat([torch.zeros(1, dtype=torch.int32), rows.cumsum(0).to(torch.int32)])
    num_logits = int(cu[-1])
    idx = torch.randperm(max_reqs, generator=g)[:num_reqs].to(torch.int32)
    expanded = torch.repeat_interleave(idx, rows)
    local_pos = torch.cat([torch.arange(int(r)) for r in rows]).to(torch.int32)
    target = _logits(g, num_logits, vocab)
    # Make the draft agree with the target argmax often, so acceptance runs vary.
    argmax = target.argmax(-1)
    draft_sampled = torch.randint(0, vocab, (num_logits,), generator=g)
    agree = torch.rand(num_logits, generator=g) < 0.6
    shifted = torch.cat([argmax[:1], argmax[:-1]])
    draft_sampled = torch.where(agree, shifted, draft_sampled)
    if invalid:
        draft_sampled[int(cu[0]) + 2] = -1
    temps = torch.rand(max_reqs, generator=g) * 1.5 + 0.2
    if greedy_mix:
        temps[idx[::2].long()] = 0.0
    return dict(
        num_reqs=num_reqs,
        max_reqs=max_reqs,
        steps=steps,
        target=target,
        draft_sampled=draft_sampled,
        cu=cu,
        pos=torch.randint(0, 3000, (num_logits,), generator=g),
        idx=idx,
        expanded=expanded,
        local_pos=local_pos,
        temps=temps,
        seeds=torch.randint(-(2**62), 2**62, (max_reqs,), generator=g),
    )


def _rejection(
    g,
    *,
    draft_logits: bool,
    greedy_mix: bool,
    fp64=False,
    invalid=False,
    all_greedy=False,
    row_mapping=False,
    skip_masked=False,
):
    rs = _m("spec_decode.rejection_sampler_utils")
    b = _spec_batch(g, 4, 5, 9000, greedy_mix, invalid)
    if all_greedy:
        b["temps"].zero_()
    if skip_masked:
        # Whole vocab blocks masked out, as top-k/top-p leaves them.
        b["target"][::2, 1024:5120] = float("-inf")
    dl = None
    if draft_logits:
        values = torch.randn(b["max_reqs"], b["steps"], 9000, generator=g) * 3
        mapping = None
        if row_mapping:
            # A sharded cache's rows; a request on another rank (-1) reads row 0.
            mapping = torch.randperm(b["max_reqs"], generator=g).to(torch.int32)
            mapping[b["idx"][1].long()] = -1
        dl = types.SimpleNamespace(values=values, row_mapping=mapping)

    def run(s):
        sampled, num_sampled = rs.rejection_sample(
            b["target"],
            dl,
            b["draft_sampled"],
            b["cu"],
            b["pos"],
            b["idx"],
            b["expanded"],
            b["local_pos"],
            b["temps"],
            b["seeds"],
            b["steps"],
            use_fp64=fp64,
            skip_masked_vocab_blocks=skip_masked,
        )
        # Slots past num_sampled are torch.empty that neither side writes.
        keep = torch.arange(sampled.shape[1]) < num_sampled[:, None]
        return sampled.where(keep, 0), num_sampled

    return run, {}


@case(
    f"{_RS}._compute_local_logits_stats_kernel",
    f"{_RS}._rejection_kernel",
    f"{_RS}._resample_kernel",
    f"{_RS}._insert_resampled_kernel",
)
def rejection_sample_greedy(g):
    return _rejection(g, draft_logits=False, greedy_mix=False, all_greedy=True, invalid=True)


@case(
    f"{_RS}._compute_local_logits_stats_kernel",
    f"{_RS}._rejection_kernel",
    f"{_RS}._resample_kernel",
    f"{_RS}._insert_resampled_kernel",
)
def rejection_sample_mixed_one_hot(g):
    return _rejection(g, draft_logits=False, greedy_mix=True, invalid=True)


@case(
    f"{_RS}._compute_local_logits_stats_kernel",
    f"{_RS}._rejection_kernel",
    f"{_RS}._resample_kernel",
    f"{_RS}._insert_resampled_kernel",
)
def rejection_sample_draft_logits(g):
    return _rejection(g, draft_logits=True, greedy_mix=True)


@case(
    f"{_RS}._compute_local_logits_stats_kernel",
    f"{_RS}._rejection_kernel",
    f"{_RS}._resample_kernel",
    f"{_RS}._insert_resampled_kernel",
)
def rejection_sample_fp64(g):
    return _rejection(g, draft_logits=True, greedy_mix=False, fp64=True)


@case(
    f"{_RS}._compute_local_logits_stats_kernel",
    f"{_RS}._rejection_kernel",
    f"{_RS}._resample_kernel",
    f"{_RS}._insert_resampled_kernel",
)
def rejection_sample_row_mapping_skip_masked(g):
    return _rejection(g, draft_logits=True, greedy_mix=True, row_mapping=True, skip_masked=True)


@case("gpu.spec_decode.rejection_sampler._gather_draft_sampled_kernel")
def gather_draft_sampled(g):
    rsm = _m("spec_decode.rejection_sampler")
    num_tokens, num_logits, max_reqs = 40, 12, 6
    expanded = torch.tensor([0, 0, 0, 3, 3, 1, 1, 1, 1, 5, 2, 2], dtype=torch.int32)
    local_pos = torch.tensor([0, 1, 2, 0, 1, 0, 1, 2, 3, 0, 0, 1], dtype=torch.int32)
    return lambda s: rsm.gather_draft_sampled(
        torch.randint(0, 900, (num_tokens,), generator=g, dtype=torch.int32),
        torch.randint(0, 60, (num_tokens,), generator=g),
        torch.randperm(num_tokens, generator=g)[:num_logits],
        expanded,
        local_pos,
        torch.randint(0, 50, (max_reqs,), generator=g, dtype=torch.int32),
    ), {}


@case("gpu.spec_decode.rejection_sampler._flatten_sampled_kernel")
def flatten_sampled(g):
    rsm = _m("spec_decode.rejection_sampler")
    num_reqs, steps = 4, 3
    cu = torch.tensor([0, 4, 6, 10, 11], dtype=torch.int32)
    num_sampled = torch.tensor([3, 2, 4, 1], dtype=torch.int32)
    sampled = torch.randint(0, 300, (num_reqs, steps + 1), generator=g)
    flat = torch.zeros(11, dtype=sampled.dtype)

    def run(s):
        # Launched as RejectionSampler._get_logprobs_tensors launches it.
        rsm._flatten_sampled_kernel[(num_reqs,)](
            flat, sampled, sampled.stride(0), num_sampled, cu, num_warps=1
        )
        return flat

    return run, {}


def _dflash_batch(g, num_reqs: int, chunked: bool):
    from vllm.v1.worker.gpu.input_batch import InputBuffers

    max_reqs, max_tokens, steps, block_size = 6, 96, 4, 16
    qlens = torch.randint(1, 9, (num_reqs,), generator=g)
    qsl = torch.cat([torch.zeros(1, dtype=torch.int64), qlens.cumsum(0)]).to(torch.int32)
    num_tokens = int(qsl[-1])
    positions = torch.cat(
        [
            torch.arange(int(s), int(s) + int(n))
            for s, n in zip(torch.randint(0, 80, (num_reqs,), generator=g), qlens)
        ]
    )
    buffers = InputBuffers(
        max_num_reqs=max_reqs, max_num_tokens=max_tokens, device=torch.device("cpu")
    )
    buffers.positions[:num_tokens] = positions
    buffers.query_start_loc[: num_reqs + 1] = qsl
    batch = types.SimpleNamespace(
        num_reqs=num_reqs,
        num_scheduled_tokens=qlens.numpy().astype(np.int32),
        positions=buffers.positions[:num_tokens],
        query_start_loc=buffers.query_start_loc[: num_reqs + 1],
        idx_mapping=torch.randperm(max_reqs, generator=g)[:num_reqs].to(torch.int64),
    )
    draft_buffers = InputBuffers(
        max_num_reqs=max_reqs, max_num_tokens=max_tokens, device=torch.device("cpu")
    )
    num_sampled = torch.ones(num_reqs, dtype=torch.int32)
    if chunked:
        num_sampled[0] = 0
    table = torch.randint(0, 40, (max_reqs, 8), generator=g, dtype=torch.int32)
    table[0, 0] = 0  # a null block
    state = dict(
        input_ids=draft_buffers.input_ids,
        positions=draft_buffers.positions,
        is_padding=draft_buffers.is_padding,
        qsl=draft_buffers.query_start_loc,
        seq_lens=draft_buffers.seq_lens,
        query_slots=torch.full((max_tokens,), -9, dtype=torch.int64),
        context_positions=torch.full((max_tokens,), -9, dtype=torch.int64),
        context_slots=torch.full((max_tokens,), -9, dtype=torch.int64),
        sample_indices=torch.full((max_reqs * steps,), -9, dtype=torch.int64),
        sample_pos=torch.full((max_reqs * steps,), -9, dtype=torch.int64),
        sample_idx=torch.full((max_reqs * steps,), -9, dtype=torch.int64),
        temperature=torch.zeros(max_reqs),
        seeds=torch.zeros(max_reqs, dtype=torch.int64),
    )
    args = dict(
        num_sampled=num_sampled,
        num_rejected=torch.minimum(torch.randint(0, 3, (num_reqs,), generator=g), qlens - 1).to(
            torch.int32
        ),
        last_sampled=torch.randint(0, 900, (max_reqs,), generator=g),
        next_prefill_tokens=torch.randint(0, 900, (max_reqs,), generator=g),
        input_temperature=torch.rand(max_reqs, generator=g),
        input_seeds=torch.randint(0, 2**40, (max_reqs,), generator=g),
        block_table=table,
        block_size=block_size,
        steps=steps,
        max_reqs=max_reqs,
        max_tokens=max_tokens,
    )
    return batch, draft_buffers, state, args


def _prepare_dflash(g, num_reqs: int, chunked: bool, stride_blocks: int = 1):
    ds = _m("spec_decode.dflash.speculator")
    batch, buffers, state, a = _dflash_batch(g, num_reqs, chunked)

    def run(s):
        ds.prepare_dflash_inputs(
            buffers,
            s["query_slots"],
            s["context_positions"],
            s["context_slots"],
            s["sample_indices"],
            s["sample_pos"],
            s["sample_idx"],
            s["temperature"],
            s["seeds"],
            batch,
            a["num_sampled"],
            a["num_rejected"],
            a["last_sampled"],
            a["next_prefill_tokens"],
            a["input_temperature"],
            a["input_seeds"],
            a["block_table"],
            a["block_size"],
            stride_blocks * a["block_size"],
            0,
            1,
            1,
            77,
            a["steps"] + 1,
            a["steps"],
            a["max_reqs"],
            a["max_tokens"],
            120,
        )

    return run, state


@case("gpu.spec_decode.dflash.speculator._prepare_dflash_inputs_kernel")
def prepare_dflash_inputs(g):
    return _prepare_dflash(g, 4, chunked=False)


@case("gpu.spec_decode.dflash.speculator._prepare_dflash_inputs_kernel")
def prepare_dflash_inputs_chunked_prefill(g):
    return _prepare_dflash(g, 3, chunked=True)


@case("gpu.spec_decode.dflash.speculator._prepare_dflash_inputs_kernel")
def prepare_dflash_inputs_kernel_block_stride(g):
    """A packed KV cache strides blocks past their own tokens."""
    return _prepare_dflash(g, 4, chunked=False, stride_blocks=2)


_SUF = "gpu.spec_decode.suffix.speculator"
_SCAN = f"{_SUF}._suffix_local_scan_kernel"
_FINALIZE = f"{_SUF}._suffix_finalize_kernel"
_INGEST = f"{_SUF}._suffix_ingest_kernel"
_HASH_MUL = 0x9E3779B97F4A7C15 - (1 << 64)
_SLOTS = 8
_NUM_BUCKETS = 16
# triton-cpu ignores the scalar mask on the ingest kernel's separator store (seen on an
# AVX-512 host), so with programs on several threads an earlier document's separator can
# land on a later document's token. Cases where one batch overwrites its own documents run
# serial: in grid order the later document always writes last, as upstream intends.


def _po2(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()


def _ri(g, lo: int, hi: int) -> int:
    return int(torch.randint(lo, hi, (1,), generator=g))


def _pick(g, options):
    return options[_ri(g, 0, len(options))]


def _each(parts):
    """One case out of several (run, state) pairs, run in order."""
    return lambda s: [run(st) for (run, _), st in zip(parts, s)], [st for _, st in parts]


def _rows(rows) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-padded int32 token rows and their lengths."""
    ids = torch.zeros(len(rows), max(len(r) for r in rows), dtype=torch.int32)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r, dtype=torch.int32)
    return ids, torch.tensor([len(r) for r in rows], dtype=torch.int32)


def _suffix_rows(g, max_reqs: int, max_len: int):
    """Token rows with deliberate repeats, so suffix matches exist, and ragged lengths."""
    rows = torch.randint(0, 6, (max_reqs, max_len), generator=g, dtype=torch.int32)
    for r in range(max_reqs):
        phrase = torch.randint(0, 6, (4,), generator=g, dtype=torch.int32)
        start = int(torch.randint(1, max(2, max_len - 8), (1,), generator=g))
        for off in (start, start + 4):
            rows[r, off : off + 4] = phrase
    total = torch.minimum(
        torch.randint(2, max_len + 1, (max_reqs,), generator=g, dtype=torch.int32),
        torch.tensor(max_len, dtype=torch.int32),
    )
    total[0] = max_len
    return rows, total


def _scan(token_ids, total, idx_mapping, num_sampled, depth: int, block: int):
    spec = _m("spec_decode.suffix.speculator")
    n_blocks = -(-token_ids.shape[1] // block)
    state = dict(
        token_ids=token_ids,
        idx_mapping=idx_mapping,
        total_len=total,
        num_sampled=num_sampled,
        # Not zeros: a cell the kernel should write but doesn't shows up.
        scratch=torch.full((token_ids.shape[0], n_blocks), -3, dtype=torch.int64),
    )

    def run(s):
        spec._suffix_local_scan_kernel[(len(s["idx_mapping"]), n_blocks)](
            s["token_ids"],
            s["token_ids"].stride(0),
            s["idx_mapping"],
            s["total_len"],
            s["num_sampled"],
            s["scratch"],
            s["scratch"].stride(0),
            s["token_ids"].shape[1] + 1,
            MAX_DEPTH=depth,
            BLOCK=block,
        )

    return run, state


def _ingest(
    token_ids, total, docs, corpus_len: int, block: int = 1024, head=0, doc_seq=0, table=None
):
    spec = _m("spec_decode.suffix.speculator")
    num_docs = len(docs)
    n_blocks = -(-token_ids.shape[1] // block)
    state = dict(
        token_ids=token_ids,
        docs=torch.tensor([c for d in docs for c in d], dtype=torch.int32),
        total_len=total,
        corpus=torch.full((corpus_len,), -7, dtype=torch.int32),
        corpus_head=torch.tensor([head], dtype=torch.int64),
        doc_seq=torch.tensor([doc_seq], dtype=torch.int64),
        head_out=torch.zeros(1, dtype=torch.int64),
        doc_seq_out=torch.zeros(1, dtype=torch.int64),
        table=(
            torch.full((2, _NUM_BUCKETS, _SLOTS), -1, dtype=torch.int64) if table is None else table
        ),
    )

    def run(s):
        spec._suffix_ingest_kernel[(num_docs, n_blocks)](
            s["token_ids"],
            s["token_ids"].stride(0),
            s["docs"],
            num_docs,
            s["total_len"],
            s["corpus"],
            corpus_len,
            s["corpus_head"],
            s["doc_seq"],
            s["head_out"],
            s["doc_seq_out"],
            s["table"],
            HASH_MUL=_HASH_MUL,
            NUM_BUCKETS=_NUM_BUCKETS,
            SLOTS=_SLOTS,
            BLOCK=block,
        )

    return run, state


def _propose(rows, docs, batch, *, corpus_len: int, depth=8, k=3, block=16, num_sampled=None):
    """SuffixSpeculator's data flow: ingest the finished docs (corpus_len 0: no corpus),
    scan the batch's own histories, then finalize the drafts."""
    spec = _m("spec_decode.suffix.speculator")
    token_ids, total = rows if isinstance(rows, tuple) else _rows(rows)
    max_reqs, width = token_ids.shape
    has_corpus = corpus_len > 0
    idx_mapping = torch.tensor(batch, dtype=torch.int32)
    if num_sampled is None:
        num_sampled = torch.ones(len(batch), dtype=torch.int32)
    scan, state = _scan(token_ids, total, idx_mapping, num_sampled, depth, block)
    if has_corpus:
        ingest, ingested = _ingest(token_ids, total, docs, corpus_len)
        state.update(corpus=ingested["corpus"], table=ingested["table"], ingest=ingested)
    else:
        state.update(
            corpus=torch.full((1,), -1, dtype=torch.int32),
            table=torch.full((2, 1, _SLOTS), -1, dtype=torch.int64),
        )
    n_blocks = state["scratch"].shape[1]
    state.update(
        last_sampled=100 + torch.arange(max_reqs, dtype=torch.int64),
        drafts=torch.full((max_reqs, k), -3, dtype=torch.int64),
        num_valid=torch.full((max_reqs,), -3, dtype=torch.int32),
        stats=torch.zeros(2 * 9, k, 2, dtype=torch.int64),
        last_bucket=torch.zeros(max_reqs, dtype=torch.int32),
        last_valid=torch.zeros(max_reqs, dtype=torch.int32),
        conf=torch.zeros(max_reqs, k, dtype=torch.float32),
    )

    def run(s):
        if has_corpus:
            ingest(s["ingest"])
        scan(s)
        spec._suffix_finalize_kernel[(len(batch),)](
            s["token_ids"],
            s["token_ids"].stride(0),
            s["idx_mapping"],
            s["total_len"],
            s["num_sampled"],
            s["last_sampled"],
            s["scratch"],
            s["scratch"].stride(0),
            n_blocks,
            width + 1,
            s["corpus"],
            s["corpus"].shape[0],
            s["table"],
            s["drafts"],
            s["num_valid"],
            s["stats"],
            s["last_bucket"],
            s["last_valid"],
            s["conf"],
            HAS_CORPUS=has_corpus,
            ADAPTIVE=False,
            HASH_MUL=_HASH_MUL,
            NUM_BUCKETS=s["table"].shape[1],
            SLOTS=_SLOTS,
            MAX_DEPTH=depth,
            DEPTH_PO2=_po2(depth),
            K=k,
            K_PO2=_po2(k),
            NB_PO2=max(1, _po2(n_blocks)),
        )

    return run, state


@case(_SCAN)
def suffix_local_scan(g):
    """Random histories, depths and block sizes, partial prefills (num_sampled 0) and
    blocks past a row's end included."""
    parts = []
    for _ in range(12):
        max_reqs, length = _ri(g, 1, 8), _ri(g, 1, 65)
        num_reqs = _ri(g, 1, max_reqs + 1)
        parts.append(
            _scan(
                torch.randint(0, 4, (max_reqs, length), generator=g, dtype=torch.int32),
                torch.randint(0, length + 1, (max_reqs,), generator=g, dtype=torch.int32),
                _perm(g, max_reqs, num_reqs),
                torch.randint(0, 2, (num_reqs,), generator=g, dtype=torch.int32),
                depth=_pick(g, (1, 3, 6, 24)),
                block=_pick(g, (8, 16, 32)),
            )
        )
    return _each(parts)


@case(_SCAN)
def suffix_local_scan_long_histories(g):
    """Past the op's threading threshold (kSuffixParallelTokens history tokens)."""
    return _scan(
        torch.randint(0, 3, (5, 20000), generator=g, dtype=torch.int32),
        torch.tensor([20000, 19000, 3, 18000, 20000], dtype=torch.int32),
        torch.tensor([4, 0, 2, 1], dtype=torch.int32),
        torch.tensor([1, 1, 1, 0], dtype=torch.int32),
        depth=24,
        block=256,
    )


@case(_INGEST, serial=True)
def suffix_ingest(g):
    """Random docs into a ring that wraps and overwrites, starting mid-ring, into a table
    already holding older entries."""
    max_reqs, max_len, corpus_len = 9, 64, 96
    rows, total = _suffix_rows(g, max_reqs, max_len)
    docs = [(int(_perm(g, max_reqs, 1)[0]), _ri(g, 0, 4)) for _ in range(4)]
    table = torch.full((2, _NUM_BUCKETS, _SLOTS), -1, dtype=torch.int64)
    # Older and newer documents than this batch's (doc_seq 3..6): only older ones lose a slot.
    entries = torch.randint(1, 9, table.shape, generator=g) << 32
    entries |= torch.randint(0, corpus_len, table.shape, generator=g)
    old = torch.rand(table.shape, generator=g) < 0.4
    table[old] = entries[old]
    return _ingest(
        rows, total, docs, corpus_len, head=_ri(g, 0, corpus_len), doc_seq=3, table=table
    )


@case(_INGEST, serial=True)
def suffix_ingest_placement(g):
    """Ring placement edge cases, one doc batch each."""
    scenarios = [
        ([[1, 2, 3, 4]], 16),  # appends and separates
        ([[1] * 6, [9, 9, 9]], 10),  # the second doc does not fit and wraps to 0
        ([[1] * 6, [9, 9]], 10),  # the second doc fits exactly: no wrap
        ([[1, 2, 3, 4, 5, 6, 7]], 4),  # an over-long doc keeps its newest cap - 1 tokens
        ([[1] * 4, [2] * 5], 8),  # a later doc of the batch overwrites an earlier one
        ([[1, 2, 1, 2], [3, 1, 2, 1, 2]], 32),  # the newest occurrence wins its slot
        # Large tokens fold the hash past 2**63.
        ([torch.randint(1 << 30, 1 << 31, (16,), generator=g).tolist()], 64),
    ]
    parts = [
        _ingest(*_rows(rows), [(i, 0) for i in range(len(rows))], cap) for rows, cap in scenarios
    ]
    # Docs spanning several blocks, overwriting each other across blocks.
    rows = torch.randint(0, 5, (3, 40), generator=g, dtype=torch.int32)
    total = torch.tensor([40, 33, 25], dtype=torch.int32)
    parts.append(_ingest(rows, total, [(0, 0), (1, 5), (2, 0)], 64, block=16))
    return _each(parts)


@case(_FINALIZE)
def suffix_finalize(g):
    """Corpus lookups against a table of arbitrary (mostly stale) entries."""
    spec = _m("spec_decode.suffix.speculator")
    max_reqs, num_reqs, max_len, k = 9, 6, 64, 3
    rows, total = _suffix_rows(g, max_reqs, max_len)
    corpus_len, num_buckets, slots, depth = 96, 8, 8, 6
    # A corpus of documents separated by -1, with the rows' phrases embedded.
    corpus = torch.randint(0, 6, (corpus_len,), generator=g, dtype=torch.int32)
    for cut in (20, 50, 80):
        corpus[cut] = -1
    table = torch.full((2, num_buckets, slots), -1, dtype=torch.int64)
    # Slot entries point at in-range positions, newest document wins: the format
    # (doc_seq << 32) | position.
    flat = table.view(-1)
    for i in range(flat.numel()):
        if torch.rand(1, generator=g) < 0.6:
            flat[i] = (1 << 32) | int(torch.randint(0, corpus_len, (1,), generator=g))
    n_blocks = 4
    state = dict(
        token_ids=rows,
        idx_mapping=_perm(g, max_reqs, num_reqs),
        total_len=total,
        num_sampled=torch.ones(num_reqs, dtype=torch.int32),
        last_sampled=torch.randint(0, 100, (max_reqs, 1), generator=g).view(-1),
        scratch=torch.randint(
            0, 6 * (max_len + 1), (max_reqs, n_blocks), generator=g, dtype=torch.int64
        ),
        corpus=corpus,
        table=table,
        drafts=torch.zeros(max_reqs, k, dtype=torch.int64),
        num_valid=torch.zeros(max_reqs, dtype=torch.int32),
        stats=torch.zeros(2 * 9, k, 2, dtype=torch.int64),
        last_bucket=torch.zeros(max_reqs, dtype=torch.int32),
        last_valid=torch.zeros(max_reqs, dtype=torch.int32),
        conf=torch.zeros(max_reqs, k, dtype=torch.float32),
    )
    lp1 = max_len + 1

    def run(s):
        spec._suffix_finalize_kernel[(num_reqs,)](
            s["token_ids"],
            s["token_ids"].stride(0),
            s["idx_mapping"],
            s["total_len"],
            s["num_sampled"],
            s["last_sampled"],
            s["scratch"],
            s["scratch"].stride(0),
            n_blocks,
            lp1,
            s["corpus"],
            corpus_len,
            s["table"],
            s["drafts"],
            s["num_valid"],
            s["stats"],
            s["last_bucket"],
            s["last_valid"],
            s["conf"],
            HAS_CORPUS=True,
            ADAPTIVE=False,
            HASH_MUL=_HASH_MUL,
            NUM_BUCKETS=num_buckets,
            SLOTS=slots,
            MAX_DEPTH=depth,
            DEPTH_PO2=8,
            K=k,
            K_PO2=4,
            NB_PO2=4,
        )

    return run, state


@case(_INGEST, _SCAN, _FINALIZE, serial=True)
def suffix_propose(g):
    """Ingest, scan and finalize chained on random histories, some of them ingested."""
    parts = []
    for _ in range(4):
        max_reqs, num_reqs = 9, 6
        rows = _suffix_rows(g, max_reqs, 64)
        docs = [(int(_perm(g, max_reqs, 1)[0]), _ri(g, 0, 8)) for _ in range(3)]
        parts.append(
            _propose(
                rows,
                docs,
                _perm(g, max_reqs, num_reqs).tolist(),
                corpus_len=_pick(g, (48, 96, 256)),
                depth=_pick(g, (2, 6, 12)),
                k=_pick(g, (1, 3, 4)),
                block=_pick(g, (16, 32)),
                num_sampled=(torch.rand(num_reqs, generator=g) < 0.8).to(torch.int32),
            )
        )
    return _each(parts)


@case(_INGEST, _SCAN, _FINALIZE, serial=True)
def suffix_propose_scenarios(g):
    """Draft-selection edge cases through the chained kernels."""
    return _each(
        [
            # Drafts from the row's own history, no corpus.
            _propose([[1, 2, 3, 4, 1, 2, 3, 4]], [], [0], corpus_len=0),
            # No match anywhere: every slot repeats the last sampled token.
            _propose([[1, 2, 3]], [], [0], corpus_len=0),
            # A partial prefill drafts nothing.
            _propose(
                [[5, 5, 5, 5]],
                [],
                [0],
                corpus_len=0,
                num_sampled=torch.tensor([0], dtype=torch.int32),
            ),
            # A match ending at the history's end has nothing to continue with.
            _propose([[5, 5, 5]], [], [0], corpus_len=0),
            # The corpus match (1, 2, 3, 4) beats the local (3, 4).
            _propose([[9, 1, 2, 3, 4, 8], [3, 4, 1, 2, 3, 4]], [(0, 0)], [1], corpus_len=32),
            # Equal lengths: the row's own history wins.
            _propose([[3, 7, 8, 6], [7, 8, 5, 7, 8]], [(0, 0)], [1], corpus_len=32),
            # Three docs continue (7, 8) with 5, 5 and 6: the vote picks 5, and the chain
            # stops at the separator.
            _propose(
                [[9, 9, 7, 8, 5], [9, 9, 7, 8, 5], [9, 9, 7, 8, 6], [3, 3, 7, 8]],
                [(0, 0), (1, 0), (2, 0)],
                [3],
                corpus_len=32,
                depth=4,
                k=2,
            ),
            # The second doc wraps over the first, whose index entries go stale and must be
            # rejected at lookup.
            _propose(
                [[1, 2, 3, 4, 5, 6], [7, 8, 9, 7, 8, 9], [1, 2, 3, 4]],
                [(0, 0), (1, 0)],
                [2],
                corpus_len=12,
            ),
        ]
    )

def _pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@case(
    "gpu.spec_decode.ngram.speculator._ngram_scan_kernel",
    "gpu.spec_decode.ngram.speculator._ngram_finalize_kernel",
)
def ngram_match(g):
    mod = _m("spec_decode.ngram.speculator")
    max_reqs, num_reqs, max_len = 8, 5, 96
    k, min_n, max_n, block_l = 4, 2, 4, 32
    n_blocks = -(-max_len // block_l)

    tokens = torch.randint(0, 11, (max_reqs, max_len), generator=g, dtype=torch.int32)
    total_len = torch.randint(min_n + 1, max_len + 1, (max_reqs,), generator=g, dtype=torch.int32)
    # Plant an earlier copy at each row's tail so every row has a candidate match.
    for r in range(max_reqs):
        seq_len = int(total_len[r])
        n = int(torch.randint(min_n, max_n + 1, (1,), generator=g))
        dst = seq_len - n
        src = int(torch.randint(0, max(1, dst - n), (1,), generator=g))
        if src + n <= dst:
            tokens[r, dst : dst + n] = tokens[r, src : src + n]

    num_sampled = torch.ones(num_reqs, dtype=torch.int32)
    num_sampled[-1] = 0
    order = torch.randperm(max_reqs, generator=g)[:num_reqs]
    idx = torch.tensor([0, 2, 3, 5, 7], dtype=torch.int64)[torch.argsort(order)]
    last = torch.randint(0, 11, (max_reqs,), generator=g)
    state = dict(
        tokens=tokens,
        total_len=total_len,
        num_sampled=num_sampled,
        idx=idx,
        last=last,
        scratch=torch.zeros(num_reqs, n_blocks, dtype=torch.int64),
        drafts=torch.zeros(num_reqs, k, dtype=torch.int64),
    )

    def run(s):
        mod._ngram_scan_kernel[(num_reqs, n_blocks)](
            s["tokens"],
            s["tokens"].stride(0),
            s["idx"],
            s["total_len"],
            s["num_sampled"],
            s["scratch"],
            s["scratch"].stride(0),
            max_len,
            min_n,
            max_n,
            _pow2(max_n),
            block_l,
            num_warps=4,
            num_stages=2,
        )
        mod._ngram_finalize_kernel[(num_reqs,)](
            s["tokens"],
            s["tokens"].stride(0),
            s["idx"],
            s["total_len"],
            s["num_sampled"],
            s["last"].view(-1),
            s["scratch"],
            s["scratch"].stride(0),
            s["drafts"],
            max_len,
            n_blocks,
            k,
            _pow2(k),
            _pow2(n_blocks),
            num_warps=2,
            num_stages=1,
        )
        return {"scratch": s["scratch"], "drafts": s["drafts"]}

    return run, state

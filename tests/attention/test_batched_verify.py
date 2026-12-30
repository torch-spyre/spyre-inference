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

"""Card-free tests for the batched multi-query verify path.

Covers the pack/unpack row layouts, the band's cutoff semantics, the builder's
planning gate, and the assembled pipeline against an independent
per-(sequence, token, head) reference. The kernel-walking test needs torch_spyre
(it runs the tile walk in Python) and skips where that is absent; everything
else runs anywhere.
"""

from types import SimpleNamespace

import pytest
import torch
from spyre_testing_plugin.attn_helpers import (
    _build_metadata,
    split_by_chunk,
    use_python_for_each_tile,
)

from spyre_inference.v1.attention.ops.batched_decode import (
    batched_decode_kernel,
    pack_multi_query,
    unpack_multi_query,
)

HEADS, KV, HEAD, BLOCK = 4, 2, 64, 64
GQA = HEADS // KV
WIDTH = 16  # num_speculative_tokens 15 + 1, and a query bucket


def _verify_metadata(
    seq_lens, query_start_loc, block_table, slot_mapping, *, num_speculative_tokens=WIDTH - 1, **kw
):
    """Metadata through the real builder with a speculative config installed."""
    from vllm.config import get_current_vllm_config

    vllm_config = get_current_vllm_config()
    vllm_config.scheduler_config.max_num_batched_tokens = 512
    vllm_config.scheduler_config.max_num_seqs = 32
    old_spec = vllm_config.speculative_config
    vllm_config.speculative_config = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens, max_num_new_slots_for_drafting=0
    )
    try:
        return _build_metadata(
            num_query_heads=HEADS,
            num_kv_heads=KV,
            head_size=HEAD,
            block_size=BLOCK,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            block_table=block_table,
            slot_mapping=slot_mapping,
            **kw,
        )
    finally:
        vllm_config.speculative_config = old_spec


def _uniform_batch(qls, bases):
    """A verify-shaped batch: every sequence `qls[i]` queries over `bases[i]` tokens."""
    seq_lens = torch.tensor([b + q for b, q in zip(bases, qls)], dtype=torch.int32)
    starts = [0]
    for ql in qls:
        starts.append(starts[-1] + ql)
    query_start_loc = torch.tensor(starts, dtype=torch.int32)
    pages = [(int(sl) + BLOCK - 1) // BLOCK for sl in seq_lens]
    block_table = torch.zeros(len(qls), max(pages), dtype=torch.int32)
    for s, p in enumerate(pages):
        block_table[s, :p] = torch.arange(p) + s * max(pages)
    slot_mapping = torch.arange(int(query_start_loc[-1]), dtype=torch.int64)
    return seq_lens, query_start_loc, block_table, slot_mapping


def test_verify_planned_for_uniform_group(default_vllm_config):
    """A uniform causal multi-query group plans the batched verify path."""
    # Five sequences on bucket 8: the padded slots exercise the scatter padding.
    qls, bases = [16, 16, 12, 16, 16], [400, 30, 500, 20, 300]
    seq_lens, qsl, bt, sm = _uniform_batch(qls, bases)
    md = _verify_metadata(seq_lens, qsl, bt, sm)
    assert md.verify_padded_num_seqs is not None, "uniform verify group was declined"
    assert md.verify_query_len == WIDTH
    assert md.verify_num_seqs == 5
    b = md.verify_padded_num_seqs
    pbb = md.verify_chunk_page_ids_cpu.shape[0]
    assert md.verify_band_cpu.shape[0] == pbb
    assert md.verify_band_cpu.dtype == torch.float16
    assert set(md.verify_band_cpu.unique().tolist()) <= {0.0, float("-inf")}
    # The band matches the cutoff formula, including the short sequence's clamp.
    for s in range(5):
        ql = qls[s]
        base = int(seq_lens[s]) - ql
        for t in range(WIDTH):
            tt = min(t, ql - 1)
            cut = base + tt + 1
            for g in range(GQA):
                row = md.verify_band_cpu[:, s, 0, g * WIDTH + t]
                # A position is visible below its block-row's rank boundary.
                for pbb_row in range(pbb):
                    want = torch.where(
                        pbb_row * BLOCK + torch.arange(BLOCK) < cut, 0.0, float("-inf")
                    )
                    assert torch.equal(row[pbb_row], want.to(row.dtype)), (s, t, g, pbb_row)
    # The gather holds each sequence's rows once (pack repeats the tile per
    # chunk), repeating its last real row past the query length; the padded
    # sequence slots read row 0.
    gather = md.verify_gather_rows_cpu.reshape(-1, WIDTH)
    assert gather.shape[0] == b
    for s in range(b):
        if s < 5:
            want = int(qsl[s]) + torch.arange(WIDTH).clamp(max=qls[s] - 1)
            assert torch.equal(gather[s], want.to(torch.int32)), s
        else:
            assert gather[s].eq(0).all(), s
    # The scatter is bucket-length: the real rows land inside the batch, the pad
    # rows past it, where nothing reads.
    scatter = md.verify_scatter_rows_cpu
    assert scatter.numel() == b * WIDTH * HEADS
    assert scatter[: 5 * WIDTH * HEADS].max() < int(qsl[-1]) * HEADS
    assert scatter[5 * WIDTH * HEADS :].min() >= int(qsl[-1]) * HEADS
    # The unpack permutation is a bijection on the padded output rows.
    unpack = md.verify_unpack_rows_cpu
    assert unpack.unique().numel() == unpack.numel()
    assert int(unpack.max()) < b * KV * GQA * WIDTH
    # The builder's own scatter/unpack tables move every real (s, t, head) row to
    # its source (s, kv, g, t) row, eagerly checkable without the kernel. The +1
    # row mirrors the staging buffer's spare row (staging_rows = mnbt + 1), where
    # the bucket pad's writes land. The source honors the clamp invariant the
    # kernel guarantees — padded query rows replicate the last real row's value —
    # so the duplicate destination writes are order-independent.
    attn = torch.randn(b, KV * GQA * WIDTH, HEAD)
    for s in range(5):
        ql = qls[s]
        if ql < WIDTH:
            for kvh in range(KV):
                for g in range(GQA):
                    base = kvh * (GQA * WIDTH) + g * WIDTH
                    attn[s, base + ql : base + WIDTH] = attn[s, base + ql - 1]
    dst = torch.full((int(qsl[-1]) + 1, HEADS, HEAD), 1024.0)
    out = unpack_multi_query(attn, unpack, md.verify_scatter_rows_cpu.long(), dst, head_size=HEAD)
    flat_src = attn.reshape(-1, HEAD)
    flat_dst = out.reshape(-1, HEAD)
    for s in range(5):
        for t in range(WIDTH):
            tt = min(t, qls[s] - 1)
            for h in range(HEADS):
                kvh, g = divmod(h, GQA)
                src = s * (KV * GQA * WIDTH) + kvh * (GQA * WIDTH) + g * WIDTH + tt
                assert torch.equal(flat_dst[(int(qsl[s]) + tt) * HEADS + h], flat_src[src]), (
                    s,
                    t,
                    h,
                )


def test_verify_declined_without_spec_config(default_vllm_config):
    seq_lens, qsl, bt, sm = _uniform_batch([16, 16], [300, 500])
    md = _build_metadata(
        num_query_heads=HEADS,
        num_kv_heads=KV,
        head_size=HEAD,
        block_size=BLOCK,
        seq_lens=seq_lens,
        query_start_loc=qsl,
        block_table=bt,
        slot_mapping=sm,
    )
    assert md.verify_padded_num_seqs is None


def test_verify_declined_for_draft_groups(default_vllm_config):
    """A draft sets causal_override; the verify path is target-side only."""
    from spyre_testing_plugin.attn_helpers import register_attn_layer
    from vllm.config import get_current_vllm_config
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import AttentionSpec

    from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionMetadataBuilder

    vllm_config = get_current_vllm_config()
    vllm_config.speculative_config = SimpleNamespace(
        num_speculative_tokens=WIDTH - 1, max_num_new_slots_for_drafting=0
    )
    # The builder asserts the spec's block size agrees with the cache config's.
    vllm_config.cache_config.block_size = BLOCK
    try:
        spec = AttentionSpec(block_size=BLOCK, num_kv_heads=KV, head_size=HEAD, dtype=torch.float16)
        name = "layers.0.self_attn"
        register_attn_layer(vllm_config, name, sliding_window=None)
        vllm_config.model_config.get_num_attention_heads = lambda parallel_config=None: HEADS
        builder = SpyreAttentionMetadataBuilder(spec, [name], vllm_config, torch.device("cpu"))
        seq_lens, qsl, bt, sm = _uniform_batch([16, 16], [300, 500])
        common = CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
            seq_lens=seq_lens,
            num_reqs=2,
            num_actual_tokens=int(qsl[-1]),
            max_query_len=16,
            max_seq_len=int(seq_lens.max()),
            block_table_tensor=bt,
            slot_mapping=sm,
            causal=True,
            is_prefilling=torch.ones(2, dtype=torch.bool),
        )
        builder.causal_override = True
        assert builder.build(0, common).verify_padded_num_seqs is None
        builder.causal_override = False
        assert builder.build(0, common).verify_padded_num_seqs is None
        builder.causal_override = None
        assert builder.build(0, common).verify_padded_num_seqs is not None
    finally:
        vllm_config.speculative_config = None


def test_verify_planned_for_a_windowed_group(default_vllm_config):
    """A sliding-window group is planned from its active page suffix, with the band's
    lower cutoff at each row's window start. A short sequence clamps its padded query
    rows, and the padded sequence slot keeps page 0 with cutoff 1."""
    window = 128
    qls, bases = [16, 16, 4], [300, 500, 150]
    seq_lens, qsl, bt, sm = _uniform_batch(qls, bases)
    md = _verify_metadata(seq_lens, qsl, bt, sm, sliding_window=window)
    assert md.verify_num_seqs == 3
    assert md.verify_padded_num_seqs == 4
    assert md.verify_query_len == WIDTH
    pbb = md.verify_chunk_page_ids_cpu.shape[0]
    assert md.verify_chunk_page_ids_cpu.shape == (pbb, 4)
    assert md.verify_band_cpu.shape == (pbb, 4, 1, GQA * WIDTH, BLOCK)
    first_active = [max(0, int(seq_lens[s]) - qls[s] - window + 1) // BLOCK for s in range(3)] + [0]
    for s in range(4):
        if s < 3:
            blocks = (int(seq_lens[s]) + BLOCK - 1) // BLOCK
            active = blocks - first_active[s]
            assert active <= pbb
            for row in range(active):
                assert int(md.verify_chunk_page_ids_cpu[row, s]) == int(
                    bt[s, first_active[s] + row]
                )
            for row in range(active, pbb):
                assert int(md.verify_chunk_page_ids_cpu[row, s]) == 0
        else:
            assert (md.verify_chunk_page_ids_cpu[:, s] == 0).all()
        ql = qls[s] if s < 3 else 1
        base = int(seq_lens[s]) - qls[s] if s < 3 else 0
        for t in range(WIDTH):
            tt = min(t, ql - 1)
            cut = base + tt + 1
            for g in range(GQA):
                row_values = md.verify_band_cpu[:, s, 0, g * WIDTH + t]
                for pbb_row in range(pbb):
                    pos = (first_active[s] + pbb_row) * BLOCK + torch.arange(BLOCK)
                    visible = (pos < cut) & (pos >= cut - window)
                    want = torch.where(visible, 0.0, float("-inf")).to(row_values.dtype)
                    assert torch.equal(row_values[pbb_row], want), (s, t, g, pbb_row)


def test_verify_rounds_the_sequence_bucket_to_whole_sticks(default_vllm_config):
    """One request's verify group takes bucket 2 so the pack gather index fills whole sticks."""
    seq_lens, qsl, bt, sm = _uniform_batch([16], [300])
    md = _verify_metadata(seq_lens, qsl, bt, sm)
    assert md.verify_num_seqs == 1
    assert md.verify_padded_num_seqs == 2
    assert md.verify_gather_rows_cpu.numel() == 2 * WIDTH
    assert md.verify_gather_rows_cpu.numel() % 32 == 0


def test_verify_declined_when_no_bucket_fills_whole_sticks(default_vllm_config):
    """Width 3 needs a 32-sequence bucket; none within twice four sequences qualifies."""
    qls, bases = [3, 3, 3, 3], [300, 300, 300, 300]
    seq_lens, qsl, bt, sm = _uniform_batch(qls, bases)
    md = _verify_metadata(seq_lens, qsl, bt, sm, num_speculative_tokens=2)
    assert md.verify_padded_num_seqs is None


def test_verify_fallback_counter_counts_unserved_requests() -> None:
    from collections import Counter

    from spyre_inference.v1.attention.backends import spyre_attn as sa

    stats = Counter()
    fake = SimpleNamespace(_verify_group="layer", verify_fallback_stats=stats)
    sa.SpyreAttentionMetadataBuilder._count_verify_fallbacks(fake, 4, 0)
    assert stats == {"steps": 1, "fallback_steps": 1, "fallback_seqs": 4}
    sa.SpyreAttentionMetadataBuilder._count_verify_fallbacks(fake, 4, 4)
    assert stats["steps"] == 2 and stats["fallback_steps"] == 1


def test_verify_declined_for_non_uniform_widths(default_vllm_config):
    """A 32-wide prefill chunk beside 16-wide verify rows is not the warmed group."""
    qls, bases = [16, 32], [300, 500]
    seq_lens, qsl, bt, sm = _uniform_batch(qls, bases)
    md = _verify_metadata(seq_lens, qsl, bt, sm)
    assert md.verify_padded_num_seqs is None


def test_pack_rows_match_the_kernel_layout():
    """The pack's gqa-major row order, against a per-entry eager mapping."""
    entries, rows = 6, 40
    query = torch.randn(rows, HEADS, HEAD)
    gather = torch.randint(0, rows, (entries * WIDTH,), dtype=torch.int32)
    packed = pack_multi_query(
        query,
        gather,
        entries=entries,
        query_len=WIDTH,
        num_heads=HEADS,
        num_kv_heads=KV,
        head_size=HEAD,
    )
    assert packed.shape == (entries, KV, GQA * WIDTH, HEAD)
    for e in range(entries):
        for kv in range(KV):
            for g in range(GQA):
                for t in range(WIDTH):
                    src = query[int(gather[e * WIDTH + t]), kv * GQA + g]
                    assert torch.equal(packed[e, kv, g * WIDTH + t], src), (e, kv, g, t)


def test_unpack_rows_reorder_into_token_major():
    """The unpack's gather and scatter, against a per-row mapping with duplicates.

    Duplicate destinations receive identical values (the clamp invariant the
    kernel's padded rows guarantee), so the duplicate writes are order-independent.
    """
    b, dst_rows = 3, 64
    unpack = torch.randperm(b * KV * GQA * WIDTH).to(torch.int32)
    scatter = torch.cat(
        [
            (torch.full((WIDTH,), s * WIDTH) + torch.arange(WIDTH).clamp(max=11))
            .repeat_interleave(HEADS)
            .add(torch.arange(HEADS).repeat(WIDTH))
            .to(torch.int32)
            for s in range(b)
        ]
    )
    uniq, inv = scatter.unique(return_inverse=True)
    values = torch.randn(uniq.numel(), HEAD)
    attn = torch.zeros(b, KV * GQA * WIDTH, HEAD)
    attn.reshape(-1, HEAD)[unpack.long()] = values[inv]
    dst = torch.full((dst_rows, HEADS, HEAD), 1024.0)
    out = unpack_multi_query(attn, unpack, scatter.long(), dst, head_size=HEAD)
    flat_src = attn.reshape(-1, HEAD)
    flat_dst = out.reshape(-1, HEAD)
    for i, r in enumerate(scatter.tolist()):
        assert torch.equal(flat_dst[r], flat_src[int(unpack[i])])
    # Rows the scatter never touches keep their sentinel.
    untouched = set(range(dst_rows * HEADS)) - set(scatter.tolist())
    assert all(torch.equal(flat_dst[r], torch.full((HEAD,), 1024.0)) for r in untouched)


def test_pack_repeats_one_chunk_tile_across_chunks():
    """chunks > 1 reads one sequence tile and repeats it chunk-major, so the
    gather index stays a single copy of the sequences' rows."""
    seqs, chunks, rows = 3, 2, 64
    entries = seqs * chunks
    query = torch.randn(rows, HEADS, HEAD)
    gather = torch.randint(0, rows, (seqs * WIDTH,), dtype=torch.int32)
    assert gather.numel() < rows
    packed = pack_multi_query(
        query,
        gather,
        entries=entries,
        query_len=WIDTH,
        num_heads=HEADS,
        num_kv_heads=KV,
        head_size=HEAD,
        chunks=chunks,
    )
    assert packed.shape == (entries, KV, GQA * WIDTH, HEAD)
    for j in range(chunks):
        for s in range(seqs):
            e = j * seqs + s
            for kv in range(KV):
                for g in range(GQA):
                    for t in range(WIDTH):
                        src = query[int(gather[s * WIDTH + t]), kv * GQA + g]
                        assert torch.equal(packed[e, kv, g * WIDTH + t], src), (j, s, kv, g, t)


def test_verify_gathers_are_strict_subsets_of_their_sources(default_vllm_config, monkeypatch):
    """pack gathers one copy of each sequence's rows, below the staging source's
    row count, and unpack gathers from a source padded with one spare row:
    selecting a whole source faults the device (torch-spyre#4033)."""
    from vllm.config import get_current_vllm_config

    qls, bases = [16, 16, 12, 16, 16], [400, 30, 500, 20, 300]
    seq_lens, qsl, bt, sm = _uniform_batch(qls, bases)
    md = _verify_metadata(seq_lens, qsl, bt, sm)
    staging_rows = get_current_vllm_config().scheduler_config.max_num_batched_tokens + 1
    assert md.verify_gather_rows_cpu.numel() < staging_rows

    b = md.verify_padded_num_seqs
    attn = torch.randn(b, KV * GQA * WIDTH, HEAD)
    dst = torch.zeros(int(qsl[-1]) + 1, HEADS, HEAD)
    seen = []
    real = torch.Tensor.index_select

    def record(self, dim, index):
        seen.append((self.shape[0], index.numel()))
        return real(self, dim, index)

    monkeypatch.setattr(torch.Tensor, "index_select", record)
    unpack_multi_query(
        attn, md.verify_unpack_rows_cpu, md.verify_scatter_rows_cpu.long(), dst, head_size=HEAD
    )
    assert len(seen) == 1
    source_rows, index_len = seen[0]
    assert source_rows == b * KV * GQA * WIDTH + 1
    assert index_len < source_rows


def _reference(
    query, k_pages, v_pages, block_ids, starts, qls, bases, n_real, width, kv, gqa, head
):
    """Independent per-(sequence, token, head) softmax over the visible positions."""
    out = torch.empty(n_real, width, kv * gqa, head)
    for s in range(n_real):
        pages = [int(block_ids[r, s]) for r in range(block_ids.shape[0])]
        for t in range(width):
            tt = min(t, qls[s] - 1)
            cut = bases[s] + tt + 1
            for kvh in range(kv):
                for g in range(gqa):
                    q_vec = query[starts[s] + tt, kvh * gqa + g]
                    scores = []
                    values = []
                    for r, p in enumerate(pages):
                        k = k_pages[p, kvh]
                        v = v_pages[p, kvh]
                        for pos in range(k.shape[0]):
                            if r * k.shape[0] + pos < cut:
                                scores.append(q_vec @ k[pos] * 0.5)
                                values.append(v[pos])
                    sc = torch.stack(scores)
                    p = torch.softmax(sc, dim=-1)
                    out[s, t, kvh * gqa + g] = torch.stack(values).t() @ p
    return out


def test_assembled_pipeline_matches_reference(monkeypatch, default_vllm_config):
    """pack -> batched kernel with the band -> unpack, vs the per-row reference."""
    try:
        use_python_for_each_tile(monkeypatch)
    except ModuleNotFoundError:
        pytest.skip("torch_spyre absent; the kernel walk needs it")

    block, head, kv, gqa, width, b, bpc = 4, 8, 2, 2, 4, 3, 2
    heads = kv * gqa
    n_real = 2
    qls = [width, width - 1]  # sequence 1 exercises the padded-row clamp
    bases = [10, 6]  # mid-block cutoffs; pages fit j_total below
    pages = [(q + b_ + block - 1) // block for q, b_ in zip(qls, bases)]
    j_total = bpc * 2  # two chunks: enough for entry-local state
    assert max(pages) <= j_total
    torch.manual_seed(0)
    num_pages = 64
    k_pages = torch.randn(num_pages, kv, block, head)
    v_pages = torch.randn(num_pages, kv, block, head)
    block_ids = torch.zeros(j_total * b, dtype=torch.int32).reshape(j_total, b)
    for s in range(n_real):
        block_ids[: pages[s], s] = torch.arange(pages[s]) + s * 8
    # Padded slots keep page 0; the band masks them by rank position.

    starts = [0, qls[0], qls[0] + qls[1]]
    query = torch.randn(max(starts[-1], b * width + 1), heads, head)
    gather = torch.zeros(b * width, dtype=torch.int32)
    for s in range(n_real):
        row = (starts[s] + torch.arange(width).clamp(max=qls[s] - 1)).to(torch.int32)
        base = s * width
        gather[base : base + width] = row
    assert gather.numel() < query.shape[0]
    q_packed = pack_multi_query(
        query,
        gather,
        entries=bpc * b,
        query_len=width,
        num_heads=heads,
        num_kv_heads=kv,
        head_size=head,
        chunks=bpc,
    )

    def cutoff(s, t):
        tt = min(t, qls[s] - 1)
        return bases[s] + tt + 1

    q_axis = gqa * width
    cutoffs = torch.ones(b, q_axis, dtype=torch.int32)
    for s in range(n_real):
        for t in range(width):
            cutoffs[s, t::width] = cutoff(s, t)
    pos = torch.arange(j_total).reshape(j_total, 1, 1, 1, 1) * block + torch.arange(block).reshape(
        1, 1, 1, 1, -1
    )
    band = torch.where(pos < cutoffs.reshape(1, b, 1, q_axis, 1), 0.0, float("-inf"))

    page_ids_c, band_c = split_by_chunk(block_ids, band, bpc)
    attn = batched_decode_kernel(
        query=q_packed,
        rep_row_ids=None,
        k_pages=k_pages,
        v_pages=v_pages,
        chunk_page_ids=page_ids_c,
        mask_by_chunk=band_c,
        scale=0.5,
        num_seqs=b,
        blocks_per_chunk=bpc,
        num_kv_heads=kv,
        num_queries_per_kv=q_axis,
        block_size=block,
        head_size=head,
        entry_local=True,
    )

    unpack = torch.zeros(b * width * heads, dtype=torch.int32)
    for s in range(b):
        for t in range(width):
            for h in range(heads):
                kvh, g = divmod(h, gqa)
                unpack[(s * width + t) * heads + h] = (
                    s * (kv * q_axis) + kvh * q_axis + g * width + t
                )
    scatter = torch.cat(
        [
            ((starts[s] + torch.arange(width).clamp(max=qls[s] - 1)) * heads)
            .repeat_interleave(heads)
            .add(torch.arange(heads).repeat(width))
            .to(torch.int32)
            for s in range(n_real)
        ]
    )
    dst = torch.full((starts[-1], heads, head), 1024.0)
    unpack_multi_query(attn, unpack, scatter.long(), dst, head_size=head)

    ref = _reference(
        query, k_pages, v_pages, block_ids, starts, qls, bases, n_real, width, kv, gqa, head
    )
    for s in range(n_real):
        for t in range(width):
            tt = min(t, qls[s] - 1)
            torch.testing.assert_close(dst[starts[s] + tt], ref[s, tt], atol=1e-4, rtol=1e-4)

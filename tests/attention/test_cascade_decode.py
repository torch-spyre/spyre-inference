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

"""Card-free tests for cascade decode: shared-prefix detection, the prefix walk and the
prefix-state-seeded suffix walk."""

import pytest
import torch
from spyre_testing_plugin.attn_helpers import (
    _build_metadata,
    split_by_chunk,
    use_python_for_each_tile,
)

from spyre_inference import envs
from spyre_inference.v1.attention.ops import batched_decode as bd
from spyre_inference.v1.attention.ops.cascade_prefix import (
    cascade_prefix_kernel,
    merge_cascade_states,
)

BLOCK = 64
HEAD = 64
KV_HEADS = 2
SCALE = 0.3


@pytest.fixture(autouse=True)
def python_walk(monkeypatch):
    # The body math is under test, not the tiled op.
    use_python_for_each_tile(monkeypatch)


@pytest.fixture()
def cascade_config(default_vllm_config, monkeypatch):
    from vllm.config import get_current_vllm_config

    monkeypatch.setenv("SPYRE_ATTN_CASCADE", "1")
    envs.clear_env_cache()
    cfg = get_current_vllm_config()
    cfg.scheduler_config.max_num_seqs = 8
    cfg.model_config.max_model_len = 16384
    yield cfg
    envs.clear_env_cache()


def _build(kv_lens, block_table):
    """Decode metadata over ``block_table``, whose shared prefix detection reads."""
    query_start_loc = torch.arange(len(kv_lens) + 1, dtype=torch.int32)
    return _build_metadata(
        num_query_heads=KV_HEADS * 2,
        num_kv_heads=KV_HEADS,
        head_size=HEAD,
        block_size=BLOCK,
        seq_lens=torch.tensor(kv_lens, dtype=torch.int32),
        query_start_loc=query_start_loc,
        block_table=block_table,
        slot_mapping=torch.arange(len(kv_lens), dtype=torch.int64),
        is_prefilling=torch.zeros(len(kv_lens), dtype=torch.bool),
    )


def _shared_table(num_seqs, prefix_blocks, suffix_blocks, width=None):
    """A block table whose first ``prefix_blocks`` columns agree and whose suffix differ."""
    width = width or prefix_blocks + suffix_blocks
    table = torch.zeros(num_seqs, width, dtype=torch.int32)
    table[:, :prefix_blocks] = torch.arange(1, prefix_blocks + 1, dtype=torch.int32)
    base = prefix_blocks + 1
    for s in range(num_seqs):
        own = base + s * (width - prefix_blocks)
        table[s, prefix_blocks:] = torch.arange(own, own + width - prefix_blocks, dtype=torch.int32)
    return table


def _reference(query, k_pages, v_pages, block_table, kv_lens, sinks=None, cap=0.0):
    """Independent per-sequence softmax over each sequence's whole context."""
    b, kv, q, _ = query.shape
    out = torch.empty(b, kv, q, HEAD)
    for s, kv_len in enumerate(kv_lens):
        n_blocks = -(-kv_len // BLOCK)
        pages = block_table[s, :n_blocks]
        k = torch.cat([k_pages[int(p)] for p in pages], dim=1)[:, :kv_len]
        v = torch.cat([v_pages[int(p)] for p in pages], dim=1)[:, :kv_len]
        for h in range(kv):
            for qq in range(q):
                sc = (query[s, h, qq] @ k[h].transpose(0, 1)) * SCALE
                if cap > 0.0:
                    sc = torch.tanh(sc / cap) * cap
                if sinks is None:
                    out[s, h, qq] = torch.softmax(sc, dim=-1) @ v[h]
                else:
                    p = torch.softmax(torch.cat([sc, sinks[h, qq]]), dim=-1)[:-1]
                    out[s, h, qq] = p @ v[h]
    return out.reshape(b, kv * q, HEAD)


def _run_cascade(metadata, query, k_pages, v_pages, sinks=None, cap=0.0):
    """Run the prefix walk and the seeded suffix walk on the builder's own metadata."""
    entries = metadata.cascade_entries
    b_seqs = metadata.padded_num_seqs
    page_ids, mask = split_by_chunk(
        metadata.cascade_page_ids_cpu.reshape(-1, 1),
        metadata.cascade_mask_cpu,
        entries,
    )
    state = cascade_prefix_kernel(
        query=query,
        rep_row_ids=metadata.cascade_rep_row_ids_cpu,
        k_pages=k_pages,
        v_pages=v_pages,
        chunk_page_ids=page_ids,
        mask_by_chunk=mask,
        scale=SCALE,
        num_seqs=b_seqs,
        entries=entries,
        num_kv_heads=KV_HEADS,
        num_queries_per_kv=query.shape[2],
        block_size=BLOCK,
        head_size=HEAD,
        logits_soft_cap=cap,
    )
    suffix_ids, suffix_mask = split_by_chunk(
        metadata.chunk_page_ids_cpu, metadata.mask_by_chunk_cpu, metadata.blocks_per_chunk
    )
    suffix_state = bd.batched_decode_kernel(
        query=query,
        rep_row_ids=metadata.rep_row_ids_cpu,
        k_pages=k_pages,
        v_pages=v_pages,
        chunk_page_ids=suffix_ids,
        mask_by_chunk=suffix_mask,
        scale=SCALE,
        num_seqs=b_seqs,
        blocks_per_chunk=metadata.blocks_per_chunk,
        num_kv_heads=KV_HEADS,
        num_queries_per_kv=query.shape[2],
        block_size=BLOCK,
        head_size=HEAD,
        logits_soft_cap=cap,
        entry_local=True,
        return_state=True,
    )
    return merge_cascade_states(
        prefix_state=state,
        suffix_state=suffix_state,
        num_seqs=b_seqs,
        num_kv_heads=KV_HEADS,
        num_queries_per_kv=query.shape[2],
        head_size=HEAD,
        sinks=sinks,
    )


def _pages(num_pages):
    torch.manual_seed(0)
    return (
        torch.randn(num_pages, KV_HEADS, BLOCK, HEAD),
        torch.randn(num_pages, KV_HEADS, BLOCK, HEAD),
    )


def _query(metadata, num_queries_per_kv=2):
    """A query buffer wide enough for every row id the kernels gather."""
    rows = int(metadata.rep_row_ids_cpu.max()) + 1
    if metadata.cascade_rep_row_ids_cpu is not None:
        rows = max(rows, int(metadata.cascade_rep_row_ids_cpu.max()) + 1)
    return torch.randn(rows, KV_HEADS, num_queries_per_kv, HEAD)


def _detect(metadata_builder_batch):
    """``_common_prefix_blocks`` alone, with the gate's savings check out of the way."""
    num_seqs, block_table = metadata_builder_batch
    from spyre_inference.v1.attention.backends.spyre_attn import (
        SpyreAttentionMetadataBuilder,
    )

    return SpyreAttentionMetadataBuilder._common_prefix_blocks(
        None, num_seqs, block_table
    )


# --- detection ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("prefix_blocks", "suffix_blocks"),
    [(1, 1), (3, 2), (8, 1)],
)
def test_detection_finds_the_shared_block_run(prefix_blocks, suffix_blocks):
    """Detection itself, independent of the gate that then prices the split."""
    table = _shared_table(4, prefix_blocks, suffix_blocks)
    assert _detect((4, table)) == prefix_blocks


def test_detection_reports_the_whole_table_when_every_column_agrees():
    table = _shared_table(4, 6, 0)
    assert _detect((4, table)) == 6


def test_detection_sees_no_prefix_when_the_first_column_differs():
    table = _shared_table(4, 0, 6)
    assert _detect((4, table)) == 0


def test_detection_ignores_the_prefill_rows_of_a_mixed_batch():
    """Only the decode prefix is compared; a prefill row's page ids are irrelevant."""
    table = _shared_table(4, 6, 0)
    table[2:] = 999
    assert _detect((2, table)) == 6


def test_the_prefix_is_clamped_to_the_shortest_sequence(cascade_config):
    """Columns past a sequence's own length hold stale values, so the prefix cannot exceed
    the shortest context."""
    table = _shared_table(4, 128, 2)
    kv_lens = [130 * BLOCK, 130 * BLOCK, 64 * BLOCK, 130 * BLOCK]
    assert _build(kv_lens, table).cascade_prefix_blocks == 64


def test_a_partial_tail_block_is_not_shared(cascade_config):
    """A sequence's tail block holds its own tokens, so detection must not reach it: here
    the sequences agree on 64 full blocks and differ from the 65th, which is partial."""
    table = _shared_table(4, 64, 3)
    kv_lens = [64 * BLOCK + 7] * 4
    assert _build(kv_lens, table).cascade_prefix_blocks == 64


def test_one_sequence_never_cascades(cascade_config):
    """A single decode sequence has nothing to share a prefix with."""
    md = _build([128 * BLOCK], _shared_table(1, 128, 0))
    assert md.cascade_prefix_blocks == 0


def test_no_shared_prefix_leaves_the_batch_untouched(cascade_config):
    table = _shared_table(4, 0, 6)
    md = _build([6 * BLOCK] * 4, table)
    assert md.cascade_prefix_blocks == 0
    assert md.cascade_page_ids_cpu is None
    # The plain batched path still serves the batch.
    assert md.padded_num_seqs is not None


def test_the_flag_off_keeps_the_metadata_identical(default_vllm_config, monkeypatch):
    from vllm.config import get_current_vllm_config

    monkeypatch.delenv("SPYRE_ATTN_CASCADE", raising=False)
    envs.clear_env_cache()
    cfg = get_current_vllm_config()
    cfg.scheduler_config.max_num_seqs = 8
    cfg.model_config.max_model_len = 16384
    table = _shared_table(4, 32, 2)
    md = _build([34 * BLOCK] * 4, table)
    envs.clear_env_cache()
    assert md.cascade_prefix_blocks == 0
    assert md.cascade_entries is None


def test_a_short_prefix_does_not_pay_for_the_extra_dispatch(cascade_config):
    """One shared page against a long context saves no page gathers, so the gate declines."""
    table = _shared_table(4, 1, 1)
    assert _build([2 * BLOCK] * 4, table).cascade_prefix_blocks == 0


def test_the_gate_counts_page_gathers_not_chunks(cascade_config):
    """A cascade chunk is ``entries`` pages wide while a plain chunk is
    ``padded_num_seqs * blocks_per_chunk``, so chunk counts are not comparable across the
    two shapes. The gate therefore compares page gathers, and must only activate when
    cascade fetches fewer of them."""
    table = _shared_table(4, 64, 2)
    md = _build([66 * BLOCK] * 4, table)
    assert md.cascade_prefix_blocks == 64
    cascade_pages = md.cascade_page_ids_cpu.shape[0] + (
        md.padded_num_seqs * md.chunk_page_ids_cpu.shape[0]
    )
    # What the plain batched walk over the whole context would have fetched.
    plain = _build([66 * BLOCK] * 4, _shared_table(4, 0, 66))
    plain_pages = plain.padded_num_seqs * plain.chunk_page_ids_cpu.shape[0]
    assert cascade_pages < plain_pages


def test_a_long_shared_prefix_activates_cascade(cascade_config):
    table = _shared_table(4, 64, 2)
    md = _build([66 * BLOCK] * 4, table)
    assert md.cascade_prefix_blocks == 64
    assert md.cascade_entries is not None
    # The batched-decode fields now carry the suffix alone.
    assert md.chunk_page_ids_cpu is not None
    assert md.decode_groups is None


# --- kernels ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_seqs", "prefix_blocks", "suffix_blocks"),
    [
        pytest.param(2, 128, 2, id="two_seqs"),
        pytest.param(4, 64, 4, id="four_seqs"),
        pytest.param(4, 100, 1, id="multi_chunk_prefix"),
        pytest.param(8, 64, 8, id="eight_seqs"),
    ],
)
def test_cascade_matches_the_per_sequence_reference(
    cascade_config, num_seqs, prefix_blocks, suffix_blocks
):
    table = _shared_table(num_seqs, prefix_blocks, suffix_blocks)
    kv_lens = [(prefix_blocks + suffix_blocks) * BLOCK] * num_seqs
    md = _build(kv_lens, table)
    assert md.cascade_prefix_blocks == prefix_blocks
    k_pages, v_pages = _pages(int(table.max()) + 1)
    query = _query(md)
    got = _run_cascade(md, query, k_pages, v_pages)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(
        got[:num_seqs],
        _reference(query[:num_seqs], k_pages, v_pages, table, kv_lens),
        atol=1e-4,
        rtol=1e-4,
    )


def test_cascade_matches_the_reference_with_jagged_suffixes(cascade_config):
    """Different suffix lengths, one of them a partial block: each sequence's mask has to
    cut at its own prefix-subtracted length."""
    num_seqs = 4
    table = _shared_table(num_seqs, 64, 6)
    kv_lens = [65 * BLOCK, 70 * BLOCK, 66 * BLOCK + 13, 64 * BLOCK + 1]
    md = _build(kv_lens, table)
    assert md.cascade_prefix_blocks == 64
    k_pages, v_pages = _pages(int(table.max()) + 1)
    query = _query(md)
    got = _run_cascade(md, query, k_pages, v_pages)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(
        got[:num_seqs],
        _reference(query[:num_seqs], k_pages, v_pages, table, kv_lens),
        atol=1e-4,
        rtol=1e-4,
    )


def test_an_all_shared_batch_passes_the_prefix_state_through(cascade_config):
    """Identical requests have no suffix at all: every suffix position is masked and the
    seeded slot 0 must survive the merge unchanged."""
    num_seqs = 4
    prefix_blocks = 64
    table = _shared_table(num_seqs, prefix_blocks, 1)
    kv_lens = [prefix_blocks * BLOCK] * num_seqs
    md = _build(kv_lens, table)
    assert md.cascade_prefix_blocks == prefix_blocks
    k_pages, v_pages = _pages(int(table.max()) + 1)
    query = _query(md)
    got = _run_cascade(md, query, k_pages, v_pages)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(
        got[:num_seqs],
        _reference(query[:num_seqs], k_pages, v_pages, table, kv_lens),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize("cap", [0.0, 2.0])
def test_sinks_count_once_per_sequence_across_the_cascade(cascade_config, cap):
    """The sink joins at the suffix walk's normalize, so it must count once per sequence
    however the prefix and suffix split."""
    num_seqs = 4
    table = _shared_table(num_seqs, 64, 4)
    kv_lens = [68 * BLOCK] * num_seqs
    md = _build(kv_lens, table)
    k_pages, v_pages = _pages(int(table.max()) + 1)
    query = _query(md)
    sinks = torch.randn(KV_HEADS, 2, 1) * 3
    sinks[0, 0] = 20.0
    sinks[-1, -1] = -20.0
    got = _run_cascade(md, query, k_pages, v_pages, sinks=sinks, cap=cap)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(
        got[:num_seqs],
        _reference(query[:num_seqs], k_pages, v_pages, table, kv_lens, sinks=sinks, cap=cap),
        atol=1e-4,
        rtol=1e-4,
    )


def test_a_neutral_prefix_state_is_a_no_op(cascade_config):
    """Merging a ``(-inf, 0, 0)`` prefix state into a suffix state must give exactly the
    unsplit walk's output: the combine has to be the identity on the neutral element."""
    num_seqs, blocks = 2, 4
    table = _shared_table(num_seqs, 0, blocks)
    md = _build([blocks * BLOCK] * num_seqs, table)
    k_pages, v_pages = _pages(int(table.max()) + 1)
    query = _query(md)
    page_ids, mask = split_by_chunk(
        md.chunk_page_ids_cpu, md.mask_by_chunk_cpu, md.blocks_per_chunk
    )
    kwargs = dict(
        query=query,
        rep_row_ids=md.rep_row_ids_cpu,
        k_pages=k_pages,
        v_pages=v_pages,
        chunk_page_ids=page_ids,
        mask_by_chunk=mask,
        scale=SCALE,
        num_seqs=md.padded_num_seqs,
        blocks_per_chunk=md.blocks_per_chunk,
        num_kv_heads=KV_HEADS,
        num_queries_per_kv=2,
        block_size=BLOCK,
        head_size=HEAD,
        entry_local=True,
    )
    shape = (md.padded_num_seqs, KV_HEADS, 2)
    neutral = (
        torch.full((*shape, 1), float("-inf")),
        torch.zeros((*shape, 1)),
        torch.zeros((*shape, HEAD)),
    )
    merged = merge_cascade_states(
        prefix_state=neutral,
        suffix_state=bd.batched_decode_kernel(**kwargs, return_state=True),
        num_seqs=md.padded_num_seqs,
        num_kv_heads=KV_HEADS,
        num_queries_per_kv=2,
        head_size=HEAD,
    )
    torch.testing.assert_close(merged, bd.batched_decode_kernel(**kwargs))


def test_the_merge_is_symmetric_in_its_two_states(cascade_config):
    """The combine is a log-sum-exp of two partial softmaxes, so which side came from the
    prefix cannot matter — a guard against a one-sided rescale."""
    torch.manual_seed(3)
    shape = (4, KV_HEADS, 2)
    a = (torch.randn(*shape, 1) * 4, torch.rand(*shape, 1) + 0.5, torch.randn(*shape, HEAD))
    b = (torch.randn(*shape, 1) * 4, torch.rand(*shape, 1) + 0.5, torch.randn(*shape, HEAD))
    common = dict(
        num_seqs=4, num_kv_heads=KV_HEADS, num_queries_per_kv=2, head_size=HEAD
    )
    torch.testing.assert_close(
        merge_cascade_states(prefix_state=a, suffix_state=b, **common),
        merge_cascade_states(prefix_state=b, suffix_state=a, **common),
    )


def test_the_merge_matches_an_explicit_two_part_softmax(cascade_config):
    """Against the textbook combine, written out without the running-max rescales."""
    torch.manual_seed(4)
    shape = (3, KV_HEADS, 2)
    states = []
    for _ in range(2):
        m = torch.randn(*shape, 1) * 5
        states.append((m, torch.rand(*shape, 1) + 0.25, torch.randn(*shape, HEAD)))
    (ma, la, acca), (mb, lb, accb) = states
    top = torch.maximum(ma, mb)
    wa, wb = torch.exp(ma - top), torch.exp(mb - top)
    want = ((acca * wa + accb * wb) / (la * wa + lb * wb)).reshape(3, KV_HEADS * 2, HEAD)
    got = merge_cascade_states(
        prefix_state=states[0],
        suffix_state=states[1],
        num_seqs=3,
        num_kv_heads=KV_HEADS,
        num_queries_per_kv=2,
        head_size=HEAD,
    )
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_the_merge_writes_its_rows_from_row_zero(cascade_config):
    """``out`` takes exactly the batch's rows, scaled by v_scale; rows past them stay."""
    torch.manual_seed(5)
    shape = (2, KV_HEADS, 2)
    a = (torch.zeros(*shape, 1), torch.ones(*shape, 1), torch.randn(*shape, HEAD))
    b = (torch.zeros(*shape, 1), torch.ones(*shape, 1), torch.randn(*shape, HEAD))
    common = dict(num_seqs=2, num_kv_heads=KV_HEADS, num_queries_per_kv=2, head_size=HEAD)
    out = torch.full((5, KV_HEADS * 2, HEAD), float("nan"))
    expected = merge_cascade_states(prefix_state=a, suffix_state=b, **common) * 0.5
    assert (
        merge_cascade_states(prefix_state=a, suffix_state=b, v_scale=0.5, out=out, **common)
        is out
    )
    torch.testing.assert_close(out[:2], expected)
    assert out[2:].isnan().all()


def test_the_prefix_mask_has_no_batch_extent(cascade_config):
    """§5.2: a materialized batch axis would cost
    chunks * entries * num_seqs * kv_heads * block, and every prefix position is valid for
    every decode query, so the mask carries nothing but the padded entries."""
    md = _build([68 * BLOCK] * 4, _shared_table(4, 64, 4))
    assert md.cascade_mask_cpu.shape[1:] == (KV_HEADS, 1, BLOCK)
    flat = md.cascade_mask_cpu
    assert (flat[: md.cascade_prefix_blocks] == 0).all()
    assert flat[md.cascade_prefix_blocks :].eq(torch.finfo(flat.dtype).min).all()


def test_the_prefix_entries_are_distinct_pages(cascade_config):
    """The point of the walk: each entry gathers a different prefix page, instead of the
    same page once per sequence."""
    prefix_blocks = 64
    table = _shared_table(4, prefix_blocks, 4)
    md = _build([68 * BLOCK] * 4, table)
    ids = md.cascade_page_ids_cpu.reshape(-1)
    assert ids[:prefix_blocks].tolist() == table[0, :prefix_blocks].tolist()
    # Entries past the prefix repeat its last page, under the mask above.
    assert ids[prefix_blocks:].eq(ids[prefix_blocks - 1]).all()


def test_the_suffix_plan_skips_the_prefix_columns(cascade_config):
    prefix_blocks, suffix_blocks = 64, 4
    table = _shared_table(4, prefix_blocks, suffix_blocks)
    md = _build([(prefix_blocks + suffix_blocks) * BLOCK] * 4, table)
    first_chunk = md.chunk_page_ids_cpu[:suffix_blocks]
    for s in range(4):
        assert first_chunk[:, s].tolist() == table[s, prefix_blocks:].tolist()

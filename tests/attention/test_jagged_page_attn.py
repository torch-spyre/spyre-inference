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

"""Numerics of the packed attention kernels against a dense per-sequence reference."""

import numpy as np
import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.custom_ops.utils import convert, row_outermost_layout
from spyre_inference.v1.attention.backends.spyre_attn import _upload_index_rows
from spyre_inference.v1.attention.ops.jagged_decode_attn import jagged_decode_attn_kernel
from spyre_inference.v1.attention.ops.jagged_tile_attn import jagged_tile_attn_kernel
from spyre_inference.v1.attention.ops.layout import INT32_ELEMS_PER_STICK
from spyre_inference.v1.attention.ops.packed_softmax import active_count_table

pytestmark = [pytest.mark.attention, pytest.mark.usefixtures("counted_spyre_loops")]


def dense_reference(query, keys, values, starts, lengths, pages, *, causal, window, cap):
    """Materialize each logical sequence independently of the work schedule."""
    output = torch.zeros_like(query, dtype=torch.float64)
    num_kv_heads, block_size, head_size = keys.shape[1:]
    groups = query.shape[1] // num_kv_heads
    for seq, length in enumerate(lengths.tolist()):
        start, end = int(starts[seq]), int(starts[seq + 1])
        if start == end:
            continue
        page_ids = pages[seq, : (length + block_size - 1) // block_size].long()
        # [pages, KV, block, D] -> [tokens, KV, D] -> [tokens, heads, D]
        k = keys[page_ids].permute(0, 2, 1, 3).flatten(0, 1)[:length].double()
        v = values[page_ids].permute(0, 2, 1, 3).flatten(0, 1)[:length].double()
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        q = query[start:end].double().transpose(0, 1)
        scores = q @ k.transpose(0, 1).transpose(-2, -1) / head_size**0.5
        if cap:
            scores = torch.tanh(scores / cap) * cap
        q_pos = (length - (end - start) + torch.arange(end - start)).unsqueeze(1)
        k_pos = torch.arange(length).unsqueeze(0)
        visible = torch.ones((end - start, length), dtype=torch.bool)
        if causal:
            visible &= k_pos <= q_pos
        if window is not None:
            visible &= k_pos > q_pos - window
        scores = scores.masked_fill(~visible, float("-inf"))
        output[start:end] = (scores.softmax(-1) @ v.transpose(0, 1)).transpose(0, 1)
    return output


def build_tables(
    starts,
    lengths,
    pages,
    block_size,
    *,
    width,
    page_capacity,
    scratch_row,
    causal=True,
    window=None,
    parallel_entries=None,
):
    """Standalone twin of the builder's ``_prefill_group_tensors``, for kernel tests."""
    starts = np.asarray(starts, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    pages = np.asarray(pages, dtype=np.int64)
    query_lens = np.diff(starts)
    seqs = np.arange(len(lengths), dtype=np.int64)
    counts = (query_lens + width - 1) // width
    tile_seqs = np.repeat(seqs, counts)
    tile_starts = np.repeat(np.cumsum(counts) - counts, counts)
    local = (np.arange(len(tile_seqs)) - tile_starts) * width
    q_start = starts[tile_seqs] + local
    q_count = np.minimum(width, query_lens[tile_seqs] - local)
    q_pos = lengths[tile_seqs] - query_lens[tile_seqs] + local
    first_key = np.maximum(0, q_pos - window + 1) if window else np.zeros_like(q_pos)
    first_block = first_key // block_size
    end_key = q_pos + q_count if causal else lengths[tile_seqs]
    page_counts = (end_key + block_size - 1) // block_size - first_block
    real_tiles = len(tile_seqs)

    if parallel_entries is None:
        tile_capacity = real_tiles
        table_shape = (tile_capacity, page_capacity)
        query_shape = output_shape = (tile_capacity, width)
        tile_ids = np.arange(tile_capacity)[:, None]
        page_slots = np.arange(page_capacity)[None, :]
        mask_shape = (*table_shape, width, block_size)
        valid_shape = (*table_shape, block_size)
    else:
        slots = max(1, parallel_entries // max(1, real_tiles))
        queries_per_group = max(1, parallel_entries // slots)
        entries = slots * queries_per_group
        groups = -(-real_tiles // queries_per_group)
        chunks = -(-page_capacity // slots)
        tile_capacity = groups * queries_per_group
        table_shape = (groups, chunks, entries)
        query_shape = (groups, max(INT32_ELEMS_PER_STICK, entries))
        output_shape = (groups, queries_per_group)
        lane = np.arange(entries)
        tile_ids = (
            np.arange(groups)[:, None, None] * queries_per_group
            + lane[None, None, :] % queries_per_group
        )
        page_slots = (
            np.arange(chunks)[None, :, None] * slots + lane[None, None, :] // queries_per_group
        )
        mask_shape = (*table_shape, block_size)
        valid_shape = mask_shape

    q_ids = np.zeros(query_shape, dtype=np.int32)
    out_ids = np.zeros(output_shape, dtype=np.int32)
    page_ids = np.zeros((*table_shape, INT32_ELEMS_PER_STICK), dtype=np.int32)
    masks = np.zeros(mask_shape, dtype=np.float16)
    keys_ok = np.full(valid_shape, -1, dtype=np.float16)

    fallback_row = int(q_start[0]) if real_tiles else 0
    q_ids.fill(fallback_row)
    q_lanes = np.arange(width)
    query_rows = np.full((tile_capacity, width), fallback_row, dtype=np.int32)
    output_rows = np.full((tile_capacity, width), scratch_row, dtype=np.int32)
    valid_q = q_lanes[None, :] < q_count[:, None]
    query_rows[:real_tiles] = np.where(valid_q, q_start[:, None] + q_lanes, fallback_row)
    output_rows[:real_tiles] = np.where(valid_q, query_rows[:real_tiles], scratch_row)
    if parallel_entries is None:
        q_ids[:] = query_rows
        out_ids[:] = output_rows
    else:
        rows = query_rows[:, 0].reshape(groups, queries_per_group)
        q_ids[:, :entries] = rows[:, lane % queries_per_group]
        out_ids[:] = output_rows[:, 0].reshape(groups, queries_per_group)

    pad = tile_capacity - real_tiles
    tile_seqs = np.pad(tile_seqs, (0, pad))
    q_count = np.pad(q_count, (0, pad))
    q_pos = np.pad(q_pos, (0, pad))
    first_block = np.pad(first_block, (0, pad))
    page_counts_padded = np.pad(page_counts, (0, pad))
    active = (tile_ids < real_tiles) & (page_slots < page_counts_padded[tile_ids])
    logical = first_block[tile_ids] + page_slots
    physical = pages[tile_seqs[tile_ids], np.where(active, logical, 0)]
    page_ids[:] = np.where(active, physical, 0)[..., None]

    k_lanes = np.arange(block_size)
    written = lengths[tile_seqs[tile_ids]] - logical * block_size
    hidden = np.float16(np.finfo(np.float16).min)
    key_pos = logical[..., None] * block_size + k_lanes
    visible = active[..., None] & (k_lanes < written[..., None])
    if parallel_entries is None:
        q_abs = q_pos[tile_ids][..., None] + q_lanes
        live = active[..., None] & (q_lanes < q_count[tile_ids][..., None])
        vis = visible[..., None, :] & live[..., :, None]
        if causal:
            vis &= key_pos[..., None, :] <= q_abs[..., :, None]
        if window:
            vis &= key_pos[..., None, :] > q_abs[..., :, None] - window
    else:
        q_abs = q_pos[tile_ids]
        vis = visible
        if causal:
            vis = vis & (key_pos <= q_abs[..., None])
        if window:
            vis = vis & (key_pos > q_abs[..., None] - window)
    masks[:] = np.where(vis, np.float16(0.0), hidden)
    keys_ok[:] = np.where(visible, np.float16(0.0), np.float16(-1))
    walked = int(page_counts_padded.max(initial=1))
    if parallel_entries is not None:
        walked = -(-walked // max(1, page_capacity // page_ids.shape[1]))
    return (
        torch.from_numpy(q_ids),
        torch.from_numpy(out_ids),
        torch.from_numpy(page_ids),
        torch.from_numpy(masks),
        torch.from_numpy(keys_ok),
        active_count_table(page_ids.shape[0], walked),
    )


def packed_case(*, num_heads=4, num_kv_heads=2, block_size=64, head_size=64, dtype=torch.float32):
    gen = torch.Generator().manual_seed(930)
    keys = torch.randn(24, num_kv_heads, block_size, head_size, generator=gen, dtype=dtype) * 0.25
    values = torch.randn(keys.shape, generator=gen, dtype=dtype) * 0.25
    query = torch.randn(256, num_heads, head_size, generator=gen, dtype=dtype) * 0.25
    q_lens = [65, 3, 60]
    starts = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    lengths = torch.tensor([193, 150, 65], dtype=torch.int32)
    pages = torch.randperm(24, generator=gen)[:18].reshape(3, 6).to(torch.int32)
    pages[1, 0] = pages[0, 0]  # Shared prefix; physical ids do not encode causality.
    return query, keys, values, starts, lengths, pages


@pytest.mark.parametrize("window,cap", [(None, 0.0), (67, 0.0), (None, 5.0)])
@pytest.mark.parametrize("width", [64, 128])
def test_tile_kernel_matches_dense_reference_on_cpu(width, window, cap):
    q, k, v, starts, lengths, pages = packed_case()
    tables = build_tables(
        starts.tolist(),
        lengths.tolist(),
        pages.numpy(),
        64,
        width=width,
        page_capacity=8,
        scratch_row=q.shape[0] - 1,
        window=window,
    )
    out = torch.zeros_like(q)
    jagged_tile_attn_kernel(q, k, v, *tables, 64**-0.5, logits_soft_cap=cap, out=out)
    expected = dense_reference(q, k, v, starts, lengths, pages, causal=True, window=window, cap=cap)
    rows = int(starts[-1])
    torch.testing.assert_close(
        out[:rows].double(), expected[:rows], rtol=2e-2, atol=2e-2, check_dtype=False
    )


@pytest.mark.parametrize("entries", [32, 64])
def test_short_query_kernel_matches_dense_reference_on_cpu(entries):
    gen = torch.Generator().manual_seed(934)
    k = torch.randn(64, 2, 64, 64, generator=gen) * 0.25
    v = torch.randn(k.shape, generator=gen) * 0.25
    q = torch.randn(16, 4, 64, generator=gen) * 0.25
    starts = torch.arange(9, dtype=torch.int32)
    lengths = torch.randint(100, 500, (8,), generator=gen, dtype=torch.int32)
    pages = torch.randint(0, 64, (8, 8), generator=gen, dtype=torch.int32)
    tables = build_tables(
        starts.tolist(),
        lengths.tolist(),
        pages.numpy(),
        64,
        width=1,
        page_capacity=8,
        scratch_row=q.shape[0] - 1,
        parallel_entries=entries,
    )
    out = torch.zeros_like(q)
    jagged_decode_attn_kernel(q, k, v, *tables, 64**-0.5, out=out)
    expected = dense_reference(q, k, v, starts, lengths, pages, causal=True, window=None, cap=0.0)
    rows = int(starts[-1])
    torch.testing.assert_close(
        out[:rows].double(), expected[:rows], rtol=2e-2, atol=2e-2, check_dtype=False
    )


def test_unwritten_cache_slots_do_not_poison_the_output():
    """A NaN past seq_len must be suppressed by the key offsets, not just zero-weighted."""
    q, k, v, starts, lengths, pages = packed_case()
    for seq, length in enumerate(lengths.tolist()):
        tail = int(pages[seq, length // 64])
        k[tail, :, length % 64 :] = float("nan")
        v[tail, :, length % 64 :] = float("nan")
    tables = build_tables(
        starts.tolist(),
        lengths.tolist(),
        pages.numpy(),
        64,
        width=64,
        page_capacity=8,
        scratch_row=q.shape[0] - 1,
    )
    out = torch.zeros_like(q)
    jagged_tile_attn_kernel(q, k, v, *tables, 64**-0.5, out=out)
    assert torch.isfinite(out[: int(starts[-1])]).all()


@pytest.mark.skipif(not spyre_available(), reason="needs a Spyre card")
@pytest.mark.xfail(
    reason="a packed call of more than one query-tile trip faults the device "
    "(ComputeHardwareError) once the outer for_each_tile runs a second trip, so "
    "the groups cannot share one launch yet; compiles and runs at one trip",
    strict=True,
)
@pytest.mark.parametrize("width", [64, 128])
def test_tile_kernel_on_spyre_reuses_one_graph_across_page_counts(width):
    """One recorded graph per width: only the active_count differs between steps."""
    q, k, v, starts, lengths, pages = packed_case(dtype=torch.float16)
    # The page gather must stay a strict subset of the cache (torch-spyre#4033).
    k = torch.cat([k, torch.zeros_like(k)])
    v = torch.cat([v, torch.zeros_like(v)])
    compiled = torch.compile(jagged_tile_attn_kernel, dynamic=False, fullgraph=True)
    expected = dense_reference(
        q.float(), k.float(), v.float(), starts, lengths, pages, causal=True, window=None, cap=0.0
    )
    rows = int(starts[-1])
    for lens in (lengths, lengths // 2 + 64):
        tables = build_tables(
            starts.tolist(),
            lens.tolist(),
            pages.numpy(),
            64,
            width=width,
            page_capacity=8,
            scratch_row=q.shape[0] - 1,
        )
        # The scatter needs the row axis outermost, as the real staging buffers have.
        out = convert(
            torch.zeros(q.shape, dtype=q.dtype),
            torch.device("spyre"),
            device_layout=row_outermost_layout(q.shape, q.dtype),
        )
        dev = torch.device("spyre")
        q_ids, out_ids, pages_t, masks, keys_ok, counts = tables
        with torch.no_grad():
            compiled(
                convert(q, dev, device_layout=row_outermost_layout(q.shape, q.dtype)),
                convert(k, dev),
                convert(v, dev),
                _upload_index_rows(q_ids, dev),
                _upload_index_rows(out_ids, dev),
                convert(pages_t, dev),
                convert(masks, dev),
                convert(keys_ok, dev),
                convert(counts, dev),
                64**-0.5,
                out=out,
            )
        if torch.equal(lens, lengths):
            torch.testing.assert_close(
                out.cpu()[:rows].float(), expected[:rows].float(), rtol=5e-2, atol=5e-2
            )

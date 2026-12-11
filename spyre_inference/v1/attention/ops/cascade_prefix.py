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

"""Cascade decode: the shared prefix of a decode batch, read once for the whole batch.

With prefix caching, sequences sharing a prompt share physical pages, so the plain batched
walk gathers each shared page once per sequence into a different core's private LX. Spyre has
no cross-core cache, so every duplicate is a full LPDDR read. This walk gives each entry a
*distinct* prefix page and all B query rows, dropping fetch volume from ``B * P`` to ``P``.

The query rows are packed into the bmm's streaming M axis as ``[1, KV, B * Q/KV, D]`` rather
than kept on a batch axis of their own: a 5-D form with the batch axis broadcast on the K/V
side measured 5-8x slower, since the lowering materializes the stationary operand per batch
coordinate instead of reusing one tile.

Every prefix position is valid for every sequence in decode, so the mask has no B axis; it
carries the padded entries of the last chunk, which repeat a real page under ``-inf``.

Both this walk and the suffix walk (``batched_decode_kernel``'s ``return_state``) return an
*unnormalized* ``(m, l, acc)``, which ``merge_cascade_states`` combines and normalizes once,
so sinks and ``v_scale`` join where they do without cascade. Seeding the suffix walk's carry
with the prefix state would save that third call but costs a materialized carry init on
every trip, which measured about twice the suffix walk's own time.
"""

import torch

from spyre_inference.v1.attention.ops.batched_decode import sum_slot_states
from spyre_inference.v1.attention.ops.sinks import normalize


def cascade_prefix_kernel(
    *,
    query,
    rep_row_ids,
    k_pages,
    v_pages,
    chunk_page_ids,
    mask_by_chunk,
    scale,
    num_seqs,
    entries,
    num_kv_heads,
    num_queries_per_kv,
    block_size,
    head_size,
    logits_soft_cap=0.0,
):
    """Attend ``num_seqs`` decode rows to the shared prefix pages, once per page.

    K/V: [num_pages_total, num_kv_heads, block_size, head_size]. Let C be the number of
    chunks, E=entries and B=num_seqs. Chunk c's entry e reads prefix page ``c * E + e``
    under ``mask_by_chunk[c, e]``.

    Page IDs [C, E, 1], mask [C, E, num_kv_heads, 1, block_size]: the same chunk-major
    split-index layout the batched kernel takes, with no B extent (materializing one would
    cost C*E*B*KV*block and every prefix position is valid for every sequence anyway).

    ``rep_row_ids`` is [B]: the decode rows, in batch order. A float8 page is cast to the
    query dtype after its gather; the caller folds k_scale into ``scale`` and applies
    v_scale at the final normalize.

    Returns the unnormalized ``(tile_max, tile_sum, tile_output)`` of shapes
    [B, KV, Q/KV, 1], [B, KV, Q/KV, 1] and [B, KV, Q/KV, head_size].
    """
    from torch_spyre._inductor.wsr import for_each_tile

    rows = query.index_select(0, rep_row_ids).reshape(
        num_seqs, num_kv_heads, num_queries_per_kv, head_size
    )
    # KV-major with the batch folded into the matmul's M axis, contiguous so the trip reads
    # one tile: the batch must not be a bmm batch axis of its own (see the module docstring).
    query_rows = num_seqs * num_queries_per_kv
    q = (
        rows.permute(1, 0, 2, 3)
        .reshape(1, num_kv_heads, query_rows, head_size)
        .contiguous()
    )

    def chunk_body(carry, tiles):
        page_ids, mask_rows, k_pages, v_pages, q = tiles
        # Consume the chunk axis -> [E, 1] pages the gather splits on.
        page_ids = page_ids[0]
        mask_rows = mask_rows[0]
        # Subscripting, not index_select, as in batched decode: behind a 1-D index the
        # entry axis splits only in whole 32-entry sticks.
        k_page = k_pages[page_ids].reshape(entries, num_kv_heads, block_size, head_size)
        v_page = v_pages[page_ids].reshape(entries, num_kv_heads, block_size, head_size)
        if k_page.dtype != q.dtype:
            k_page = k_page.to(q.dtype)
            v_page = v_page.to(q.dtype)
        sc = torch.matmul(q, k_page.transpose(-2, -1)) * scale
        if logits_soft_cap > 0.0:
            # Before the mask add: tanh(-inf/cap)*cap is -cap, not -inf, so capping after
            # it would un-mask the padded entries.
            sc = torch.tanh(sc / logits_soft_cap) * logits_soft_cap
        sc = sc + mask_rows
        # A padded entry is masked in every chunk; the finite sentinel avoids -inf - -inf,
        # and its weight vanishes against an entry with valid scores at the merge.
        sc = torch.clamp(sc, min=torch.finfo(sc.dtype).min)
        pos_max = torch.amax(sc, dim=-1, keepdim=True)
        tile_max, tile_sum, tile_output = carry
        # Read tile_max before the maximum that supersedes it, or the tiled lowering
        # copies the whole carry every trip.
        rescale = torch.exp(-torch.relu(pos_max - tile_max))
        new_max = torch.maximum(tile_max, pos_max)
        probs = torch.exp(sc - new_max)
        return (
            new_max,
            tile_sum * rescale + torch.sum(probs, dim=-1, keepdim=True),
            tile_output * rescale + torch.matmul(probs, v_page),
        ), None

    state_shape = (entries, num_kv_heads, query_rows, 1)
    state_kwargs = {"dtype": q.dtype, "device": q.device}
    carry, _ = for_each_tile(
        chunk_body,
        (chunk_page_ids, mask_by_chunk, k_pages, v_pages, q),
        dims=(0, 0, None, None, None),
        tile_size=1,
        init=(
            torch.full(state_shape, float("-inf"), **state_kwargs),
            torch.zeros(state_shape, **state_kwargs),
            torch.zeros((*state_shape[:-1], head_size), **state_kwargs),
        ),
    )
    merged_max, merged_sum, merged_out = sum_slot_states(*carry)
    # Back to the block-slot carry's (B, KV, Q/KV) order, which the suffix walk seeds with.
    return tuple(
        t.reshape(num_kv_heads, num_seqs, num_queries_per_kv, -1).permute(1, 0, 2, 3)
        for t in (merged_max, merged_sum, merged_out)
    )



def merge_cascade_states(
    *,
    prefix_state,
    suffix_state,
    num_seqs,
    num_kv_heads,
    num_queries_per_kv,
    head_size,
    sinks=None,
    v_scale=None,
    out=None,
):
    """Log-sum-exp combine of a batch's prefix and suffix states, normalized once.

    Both states are ``(m, l, acc)`` of shapes [B, KV, Q/KV, 1] and [B, KV, Q/KV, head_size].
    The sink and ``v_scale`` join here rather than in either walk, so a sequence counts them
    once however its context splits. The result is [B, num_heads, head_size], written into
    ``out``'s first B rows when given, as the batched kernel's own store does.
    """
    prefix_max, prefix_sum, prefix_out = prefix_state
    suffix_max, suffix_sum, suffix_out = suffix_state
    merged_max = torch.maximum(prefix_max, suffix_max)
    # Read each max before the maximum that supersedes it, as the walks' carries do.
    prefix_weight = torch.exp(-torch.relu(merged_max - prefix_max))
    suffix_weight = torch.exp(-torch.relu(merged_max - suffix_max))
    merged_sum = prefix_sum * prefix_weight + suffix_sum * suffix_weight
    merged_out = prefix_out * prefix_weight + suffix_out * suffix_weight
    attn = normalize(merged_max, merged_sum, merged_out, sinks).reshape(
        num_seqs, num_kv_heads * num_queries_per_kv, head_size
    )
    if v_scale is not None and v_scale != 1.0:
        attn = attn * v_scale
    if out is not None:
        # Offset 0, so torch-spyre#3770 does not apply; rows past the batch are
        # don't-care and kept finite by the builder.
        out[:num_seqs].copy_(attn)
        return out
    return attn

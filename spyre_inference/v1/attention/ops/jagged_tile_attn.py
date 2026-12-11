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

"""Packed attention with an inner page loop and one store per query tile.

One compiled kernel per query width serves every page count: the inner walk runs to
``mask_tiles``' static capacity and ``active_counts`` stops it per group on the
device. A declared ``dynamic=`` page axis cannot be used here, because a declared
dimension may not be consumed by a nested ``for_each_tile``.

Visibility arrives as a materialized additive mask tile per page visit, not as the
compact per-axis bounds the host could build more cheaply: two vectors on different
stick axes no longer lower into one compare (``optimize_restickify``: "no mechanism
to resolve stick incompatibility"), so the grid is built on the host, as main's
per-sequence ``page_attn_prefill_kernel`` does.
"""

import torch
from torch_spyre._inductor.wsr import Gather, for_each_tile

from spyre_inference.v1.attention.ops.packed_softmax import compensated_add


def jagged_tile_attn_kernel(
    query,
    k_pages,
    v_pages,
    query_indices,
    output_indices,
    page_indices,
    mask_tiles,
    key_valid,
    active_counts,
    scale: float,
    *,
    logits_soft_cap: float = 0.0,
    out=None,
):
    """Attend packed query rows against a head-major paged KV cache.

    Shapes, with ``G`` groups of ``W`` query rows and a page capacity of ``P``:
        query: [query_capacity, num_heads, head_size], the step's packed rows
        k_pages / v_pages: [pages, num_kv_heads, block_size, head_size]
        query_indices / output_indices: [G, W] int32, the rows read and written
        page_indices: [G, P, INT32_ELEMS_PER_STICK] int32, one page id per stick
        mask_tiles: [G, P, W, block_size] additive mask, 0 where a key is visible
            and the dtype's min where it is not
        key_valid: [G, P, block_size] fp16, negative where the sequence never wrote
            that cache slot. An additive mask alone cannot suppress a NaN there,
            since NaN times a zero weight is still NaN.
        active_counts: [G, 1, 32] fp32, the pages each group actually walks
        out: destination the groups scatter into, or None to return a stacked result
    """
    query_capacity, num_heads, head_size = query.shape
    num_kv_heads = k_pages.shape[1]
    group_size = num_heads // num_kv_heads
    query_tile_size = query_indices.shape[1]
    block_size = mask_tiles.shape[3]
    # Keep the reduced axis: squeezing it forces repeated restickification
    # between query-oriented reductions and feature-oriented matmul outputs.
    state_shape = (num_kv_heads, group_size, query_tile_size, 1)
    output_shape = (num_kv_heads, group_size, query_tile_size, head_size)
    state_kwargs = {"dtype": query.dtype, "device": query.device}
    sum_scale = 1.0 / block_size
    floor = torch.finfo(query.dtype).min

    def query_body(destination, tiles):
        q_ids, out_ids, page_ids, masks, keys_ok, count, query, k_pages, v_pages = tiles
        q = query.index_select(0, q_ids[0]).transpose(0, 1)
        q = q.reshape(num_kv_heads, group_size, query_tile_size, head_size)

        def page_body(carry, page_tiles):
            tile_max, tile_sum, tile_sum_error, tile_output, tile_output_error = carry
            page_id, mask, valid, q, k_pages, v_pages = page_tiles
            page = page_id[0, 0:1]
            k = k_pages.index_select(0, page).squeeze(0).unsqueeze(1)
            v = v_pages.index_select(0, page).squeeze(0).unsqueeze(1)
            # Zero weights alone cannot suppress a NaN in an unwritten cache slot.
            keep = (valid[0] >= 0.0).reshape(1, 1, -1, 1)
            k = torch.where(keep, k, 0.0)
            v = torch.where(keep, v, 0.0)
            # Explicit batch axes: the add must not interleave KV between the
            # trip axis and the stick axis, which the page gather walks through.
            mask = mask[0].reshape(1, 1, query_tile_size, block_size)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if logits_soft_cap > 0.0:
                # Before the mask add: tanh(-inf/cap)*cap is -cap, not -inf, so
                # capping after it would un-mask the hidden lanes.
                scores = torch.tanh(scores / logits_soft_cap) * logits_soft_cap
            scores = scores + mask
            scores_max = scores.amax(dim=-1, keepdim=True)
            rescale = torch.exp(-torch.relu(scores_max - tile_max))
            new_max = torch.maximum(tile_max, scores_max)
            probs = torch.exp(scores - new_max)
            new_sum, new_sum_error = compensated_add(
                tile_sum, tile_sum_error, probs.sum(dim=-1, keepdim=True) * sum_scale, rescale
            )
            new_output, new_output_error = compensated_add(
                tile_output,
                tile_output_error,
                torch.matmul(probs, v) * sum_scale,
                rescale,
            )
            return (new_max, new_sum, new_sum_error, new_output, new_output_error), None

        # The group's tile drops the group axis, so the page axis is dim 0 again.
        # `count` stops the walk after the pages this group really holds; trips past
        # the count still run on CPU, where the padded tables read a masked page.
        (_, tile_sum, _, tile_output, _), _ = for_each_tile(
            page_body,
            (page_ids[0], masks[0], keys_ok[0], q, k_pages, v_pages),
            dims=(0, 0, 0, None, None, None),
            tile_size=1,
            init=(
                torch.full(state_shape, floor, **state_kwargs),
                torch.zeros(state_shape, **state_kwargs),
                torch.zeros(state_shape, **state_kwargs),
                torch.zeros(output_shape, **state_kwargs),
                torch.zeros(output_shape, **state_kwargs),
            ),
            active_count=count[0].abs(),
        )
        # An all-masked tile has zero weight, including its padded query lanes.
        result = tile_output / tile_sum.clamp_min(sum_scale)
        result = result.reshape(num_heads, query_tile_size, head_size).transpose(0, 1)
        if out is not None:
            return None, result
        return destination.index_copy(0, out_ids[0], result), None

    operands = (
        query_indices,
        output_indices,
        page_indices,
        mask_tiles,
        key_valid,
        active_counts,
        query,
        k_pages,
        v_pages,
    )
    dims = (0, 0, 0, 0, 0, 0, None, None, None)
    if out is not None:
        # Each group writes its own rows, so the scatter is the loop's own `out=`.
        _, written = for_each_tile(
            query_body,
            operands,
            dims=dims,
            tile_size=1,
            out=out,
            out_dim=Gather(0, output_indices),
        )
        return written
    stacked, _ = for_each_tile(
        query_body,
        operands,
        dims=dims,
        tile_size=1,
        init=(
            torch.zeros((query_capacity + query_tile_size, num_heads, head_size), **state_kwargs)
        ),
    )
    return stacked

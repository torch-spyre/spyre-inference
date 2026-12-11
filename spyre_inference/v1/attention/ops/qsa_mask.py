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

"""QSA group selection as an additive mask stack. See ``spyre_inference.v1.attention.qsa``."""

import torch

from spyre_inference.v1.attention.ops.topk_threshold import MASKED, topk_threshold


def qsa_mask_kernel(
    *,
    index_q,
    query_row_index,
    index_pages,
    page_index_table,
    group_positions,
    rope_rows,
    rotate_half,
    k_norm_weight,
    eps,
    pool,
    expand,
    mask_stack,
    num_blocks,
    topk_groups,
    steps,
):
    """One sequence's mask stack with everything QSA does not select masked.

    A group is ``compress_ratio`` consecutive tokens. Its key is the mean of their raw
    index keys, RMS-normed and roped at the group's first position. Query ``t`` scores a
    complete visible group ``g`` as ``sum_h relu(q[t, h] . k[g])``, keeps its
    ``topk_groups`` best and the visible tokens of its open group.

    Expected shapes, with ``G = block_size // compress_ratio``:
        index_q: [rows, index_heads, D], normed, roped and scaled by ``D ** -0.5``
        query_row_index: [padded_query_len] int32, this sequence's absolute rows
        index_pages: [num_pages_total, block_size, D] raw index keys
        page_index_table: [num_blocks, INT32_ELEMS_PER_STICK], the page at column 0
        group_positions: [num_blocks, G] int64, each group's first position
        rope_rows: [max_position, 2 * D] index RoPE cache rows, ``[cos | sin]``
        rotate_half: [D, D] signed permutation of the partial neox rotation
        k_norm_weight: [D] fp32, ``1 + w`` of the key GemmaRMSNorm
        pool: [G, block_size], 1 / compress_ratio on each group's tokens
        expand: [G, block_size], 1 on each group's tokens
        mask_stack: [num_blocks, padded_query_len, block_size], 0 where visible
    """
    from torch_spyre._inductor.wsr import for_each_tile

    dtype = mask_stack.dtype
    head_dim = index_pages.shape[-1]
    ratio = index_pages.shape[1] // pool.shape[0]
    floor = torch.finfo(dtype).min
    q = index_q.index_select(0, query_row_index)
    # Every tensor a body reads is an operand: an op on a captured one lands in the loop's
    # kernel without belonging to the loop, which the loop scheduler refuses.
    expand_t = expand.t().contiguous()

    def complete_groups(base, expand_t):
        visible = (base > -MASKED / 2).to(dtype)
        complete = (torch.matmul(visible, expand_t) > ratio - 0.5).to(dtype)
        return visible, complete

    def score_body(_, tiles):
        page_index, positions, base, pages, rope_rows, q, rotate_half, weight, pool, expand_t = (
            tiles
        )
        page = pages.index_select(0, page_index[0, 0:1]).squeeze(0)
        pooled = torch.matmul(pool, page).float()
        normed = pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim=True) + eps)
        normed = (normed * weight).to(dtype)
        cos_sin = rope_rows.index_select(0, positions[0])
        cos, sin = cos_sin[:, :head_dim], cos_sin[:, head_dim:]
        keys = normed * cos + torch.matmul(normed, rotate_half) * sin
        scores = torch.relu(torch.matmul(q, keys.t())).sum(dim=1)
        _, complete = complete_groups(base[0], expand_t)
        return None, (scores * complete + (complete - 1.0) * MASKED).unsqueeze(0)

    operands = (
        page_index_table[:num_blocks],
        group_positions[:num_blocks],
        mask_stack[:num_blocks],
        index_pages,
        rope_rows,
        q,
        rotate_half,
        k_norm_weight,
        pool,
        expand_t,
    )
    _, scores = for_each_tile(
        score_body, operands, dims=(0, 0, 0) + (None,) * 7, tile_size=1, out_dim=0
    )
    threshold = topk_threshold(scores, topk_groups, steps)

    def mask_body(_, tiles):
        scores, base, threshold, expand, expand_t = tiles
        visible, complete = complete_groups(base[0], expand_t)
        keep = torch.matmul((scores[0] >= threshold).to(dtype), expand)
        # The open group's visible tokens are kept whatever it would score.
        keep = keep + visible - torch.matmul(complete, expand)
        # Arithmetic rather than torch.where, whose fused select does not lower here.
        return None, (base + (keep - 1.0) * -floor).clamp(min=floor)

    _, mask = for_each_tile(
        mask_body,
        (scores, mask_stack[:num_blocks], threshold, expand, expand_t),
        dims=(0, 0, None, None, None),
        tile_size=1,
        out_dim=0,
    )
    return mask

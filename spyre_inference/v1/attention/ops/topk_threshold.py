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

"""The k-th largest score per query row of a page walk, found by bisection.

Shared by the sparse attention masks: DSA keeps its top-k tokens, QSA its top-k groups.
``torch.topk`` cannot serve them on Spyre: it takes k <= 128 (torch-spyre#5854) and
selects wrongly on rows wider than 1k (#5846).

Every reduction over the walk is a ``for_each_tile`` loop, so the page count may be
declared (dynamic): torch-spyre refuses any other op over a declared dim.
"""

import torch

# A masked score is -MASKED; a candidate must stay inside (-MASKED / 2, MASKED / 2).
# 2 * MASKED still fits float16.
MASKED = 3.0e4

# The count is carried in the scores' dtype, as an fp32 carry sums wrongly on Spyre. The
# device's fp16 is DLFloat16, exact for integers only up to 1024, so the count is kept as
# a multiple of _CARRY plus a remainder below it; a page adds at most its width.
_CARRY = 512


def topk_threshold(scores: torch.Tensor, k: int, steps: int) -> torch.Tensor:
    """Per row of ``scores``, the threshold that keeps its ``k`` largest candidates.

    Args:
        scores: [num_blocks, rows, width] per-page scores. A masked entry is ``-MASKED``.
        k: How many candidates each row keeps.
        steps: Bisection steps; each halves a row's score range, so fp16 near-ties at
            the k-th score can keep a few more than ``k``.

    Returns:
        [rows, 1]: a row keeps its entries ``>= threshold``, every candidate when it
        has at most ``k`` of them, none when it has none.
    """
    from torch_spyre._inductor.wsr import for_each_tile

    if scores.shape[2] > _CARRY:
        raise ValueError(f"a page adds up to {scores.shape[2]} to a row's count, over {_CARRY}")
    rows = scores.shape[1]
    like = {"dtype": scores.dtype, "device": scores.device}

    def bounds_body(carry, tiles):
        lo, hi = carry
        (tile,) = tiles
        candidate = (tile > -MASKED / 2).to(tile.dtype)
        # A masked entry is lifted to +MASKED, so it never sets the lower bound.
        tile_lo = torch.amin(tile + (1.0 - candidate) * (2 * MASKED), dim=(0, 2))
        tile_hi = torch.amax(tile, dim=(0, 2))
        return (
            torch.minimum(lo, tile_lo.unsqueeze(-1)),
            torch.maximum(hi, tile_hi.unsqueeze(-1)),
        ), None

    (lo, hi), _ = for_each_tile(
        bounds_body,
        (scores,),
        dims=(0,),
        tile_size=1,
        init=(torch.full((rows, 1), MASKED, **like), torch.full((rows, 1), -MASKED, **like)),
    )

    def count_body(carry, tiles):
        high, low = carry
        tile, mid = tiles
        low = low + (tile >= mid.unsqueeze(0)).to(tile.dtype).sum(dim=(0, 2)).unsqueeze(-1)
        full = (low >= _CARRY).to(tile.dtype)
        return (high + full * _CARRY, low - full * _CARRY), None

    for _ in range(steps):
        mid = (lo + hi) * 0.5
        (high, low), _ = for_each_tile(
            count_body,
            (scores, mid),
            dims=(0, None),
            tile_size=1,
            init=(torch.zeros((rows, 1), **like), torch.zeros((rows, 1), **like)),
        )
        # Arithmetic rather than torch.where, whose fused select does not lower here.
        enough = (low >= k - high).to(scores.dtype)
        lo = mid * enough + lo * (1.0 - enough)
        hi = hi * enough + mid * (1.0 - enough)
    return lo

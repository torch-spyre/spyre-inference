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

"""Compensated online-softmax carries shared by the packed attention kernels.

A packed group walks many more pages per output row than the per-sequence kernels,
so each page addition's rounding accumulates. Kahan-style carries correct it without
widening to fp32, and the common ``1/block_size`` scale keeps a 128K-token
denominator inside IEEE fp16's range.
"""

import torch

# One fp32 stick: the shape torch-spyre requires of a `for_each_tile` active_count.
ACTIVE_COUNT_STICK = 32


def compensated_add(total, error, increment, rescale):
    scaled = total * rescale
    delta = increment - error * rescale
    updated = scaled + delta
    return updated, (updated - scaled) - delta


def active_count_table(counts: list[int]) -> torch.Tensor:
    """Return the ``[len(counts), 1, ACTIVE_COUNT_STICK]`` fp32 trip counts a packed
    group's inner walk stops at.

    torch-spyre reads an ``active_count`` on the device as one fp32 stick per row, and
    a nested loop's count is one row of this table.
    """
    table = torch.zeros(len(counts), 1, ACTIVE_COUNT_STICK, dtype=torch.float32)
    for i, count in enumerate(counts):
        table[i].fill_(float(max(1, count)))
    return table

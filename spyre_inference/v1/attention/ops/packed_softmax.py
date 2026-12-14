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


def active_count_table(rows: int, count: int) -> torch.Tensor:
    """Return the ``[rows, 1, ACTIVE_COUNT_STICK]`` fp32 trip count the inner walk
    of a packed call stops at.

    torch-spyre reads a nested loop's ``active_count`` as one fp32 stick per outer
    trip, and every row must hold the SAME count: a per-trip count faults the device
    (ComputeHardwareError), as does a count read whole instead of per trip. So one
    call carries one trip count -- the most pages any of its groups needs -- and a
    shorter group walks the remainder as fully masked pages.
    """
    return torch.full((rows, 1, ACTIVE_COUNT_STICK), float(max(1, count)), dtype=torch.float32)

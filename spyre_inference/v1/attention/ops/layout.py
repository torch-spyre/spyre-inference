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

"""Device layout for the paged KV cache, and the stick geometry its index rows follow."""

import torch

# Elements per stick for int32 (128-byte stick / 4 bytes). Page-index rows are
# padded to this width so each row starts on a stick boundary; see
# SpyreAttentionMetadata.page_index_tables_cpu.
INT32_ELEMS_PER_STICK = 32


def group_major_index_layout(shape):
    """Int32 index layout with every leading axis outside the stick axis.

    ``shape`` is ``[*lead, INT32_ELEMS_PER_STICK]``. A counted loop's indirect index
    rows must advance through adjacent physical sticks, so no trip or batch axis may
    sit between the row's outer-stick and inner-stick axes
    (``spyre_kernel.py::_check_indirect_index_step``). The default tiled layout puts
    one there for a packed group's ``[groups, width]`` query index, which then fails
    to lower inside ``for_each_tile``.
    """
    from torch_spyre._C import SpyreTensorLayout, get_device_dtype

    *lead, width = shape
    if width != INT32_ELEMS_PER_STICK:
        raise ValueError(f"index rows must be one whole int32 stick wide, got {width}")
    strides, acc = [], 1
    for d in reversed(lead):
        strides.append(acc)
        acc *= d
    strides.reverse()
    valid_elements = {(i,): d for i, d in enumerate(lead)}
    valid_elements[(len(lead),)] = 1
    return SpyreTensorLayout(
        [*lead, INT32_ELEMS_PER_STICK],
        [*strides, 0],
        get_device_dtype(torch.int32),
        valid_elements,
    )


def temporary_chunk_major_page_index_layout(num_chunks: int, entries_per_chunk: int):
    """TEMPORARY until torch-spyre#4603 is validated: one page ID per 128-byte stick.

    Logical ``[C, E, 1]`` maps to device ``[C, 1, E, 32]``: each int32 ID uses
    one of a stick's 32 positions. Only index metadata expands, not the KV cache.
    Remove this layout and its upload/kernel branches once the native 2-D index
    compiles, returns correct values and splits across cores in emitted code.
    """
    from torch_spyre._C import SpyreTensorLayout, get_device_dtype

    return SpyreTensorLayout(
        [num_chunks, 1, entries_per_chunk, INT32_ELEMS_PER_STICK],
        [entries_per_chunk, 0, 1, 0],
        get_device_dtype(torch.int32),
        {(0,): num_chunks, (2,): entries_per_chunk, (1, 3): 1},
    )


def head_major_kv_layout(num_pages: int, block_size: int, head_size: int, dtype: torch.dtype):
    """Head-major cache with the (page, kv_head) row the kernel gathers at device dim 0.

    ``num_pages`` counts folded rows, num_blocks * num_kv_heads. The indexed axis has to
    stay whole at device position 0, or the gather costs the whole tensor rather than one
    page (torch-spyre#3705).

    A float8 cache is tagged QFP8CH, the in-stick order ``spyre.qfp8ch`` writes and the
    fp8 -> fp16 read expects.
    """
    from torch_spyre._C import (
        ElementArrangement,
        SpyreTensorLayout,
        get_device_dtype,
        get_elem_in_stick,
    )

    eps = get_elem_in_stick(dtype)
    sticks = (head_size + eps - 1) // eps
    return SpyreTensorLayout(
        device_size=[num_pages, block_size, sticks, eps],
        stride_map=[block_size * head_size, head_size, eps, 1],
        device_dtype=get_device_dtype(dtype),
        valid_elements={(0,): num_pages, (1,): block_size, (2, 3): head_size},
        element_arrangement=(
            ElementArrangement.QFP8CH
            if dtype == torch.float8_e4m3fn
            else ElementArrangement.STANDARD
        ),
    )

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

from dataclasses import dataclass

import torch

HEAD_MAJOR = "head-major"
TOKEN_MAJOR = "token-major"


@dataclass(frozen=True)
class SpyrePageGeometry:
    page_size_bytes: int
    alignment: int
    # Domain, region, allocation offset and extent; never a tensor data_ptr.
    allocation: tuple[int, int, int, int]


@dataclass(frozen=True)
class SpyrePhysicalCaches:
    caches: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    layout_kinds: tuple[str, ...]
    geometries: tuple[tuple[SpyrePageGeometry, SpyrePageGeometry], ...]
    tensor_idx_to_cache: tuple[int, ...]
    num_blocks: int


def inspect_page_geometry(pages: torch.Tensor) -> SpyrePageGeometry:
    """Preflight the unpadded fp16 subset of copy_kv_page_raw's device contract."""
    from torch_spyre._C import (
        ElementArrangement,
        get_composite_address,
        get_device_dtype,
        get_device_size_in_bytes,
        get_elem_in_stick,
        get_spyre_tensor_layout,
    )

    if pages.device.type != "spyre" or pages.dtype != torch.float16 or pages.ndim != 4:
        raise ValueError("physical KV pages must be rank-four fp16 Spyre tensors")
    if pages.storage_offset() != 0 or not pages.is_contiguous():
        raise ValueError("physical KV pages must be full contiguous allocations at offset zero")
    n, x, y, d = pages.shape
    eps = get_elem_in_stick(pages.dtype)
    if min(n, x, y, d, eps) <= 0 or d % eps:
        raise ValueError("physical KV pages require positive extents and stick-aligned heads")
    layout = get_spyre_tensor_layout(pages)
    if (
        tuple(layout.device_size) != (n * x, y, d // eps, eps)
        or tuple(layout.stride_map) != (y * d, d, eps, 1)
        or layout.device_dtype != get_device_dtype(pages.dtype)
        or layout.element_arrangement != ElementArrangement.STANDARD
        or dict(layout.valid_elements) != {(0,): n * x, (1,): y, (2, 3): d}
    ):
        raise ValueError("unsupported physical KV layout: expected the complete row-major image")
    address = get_composite_address(pages)
    total_bytes = get_device_size_in_bytes(layout)
    if address.num_chunks != 1:
        raise NotImplementedError("multi-chunk physical KV allocations are not supported")
    if total_bytes != address.total_size or total_bytes % n:
        raise ValueError("physical KV layout does not cover the complete allocation")
    page_bytes = total_bytes // n
    if page_bytes <= 0 or page_bytes % 128:
        raise ValueError("physical KV page extent must be positive and 128-byte aligned")
    (chunk,) = address.chunks()
    if chunk.size != total_bytes or chunk.offset % 128:
        raise ValueError("physical KV allocation extent or alignment disagrees with its layout")
    return SpyrePageGeometry(
        page_size_bytes=page_bytes,
        alignment=128,
        allocation=(chunk.domain_id, chunk.region_id, chunk.offset, chunk.size),
    )

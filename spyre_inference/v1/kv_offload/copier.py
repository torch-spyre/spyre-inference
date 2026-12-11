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

"""Byte-exact KV-page DMA between a Spyre KV cache and a shared host pool slot."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch_spyre._C import SharedPool


class SpyreKvDmaCopier:
    """Copies page `block_id` of a whole K or V cache to or from a pool slot.

    Pass the whole rank-4 cache, not a page view. `copy_kv_page_raw` rejects a page view,
    a non-canonical layout or an out-of-range block or slot before any DMA, and blocks
    until the copy finishes.
    """

    @staticmethod
    def copy_d2h(cache: torch.Tensor, block_id: int, pool: SharedPool, slot_id: int) -> None:
        from torch_spyre._C import copy_kv_page_raw

        copy_kv_page_raw(cache, block_id, pool, slot_id, to_device=False)

    @staticmethod
    def copy_h2d(cache: torch.Tensor, block_id: int, pool: SharedPool, slot_id: int) -> None:
        from torch_spyre._C import copy_kv_page_raw

        copy_kv_page_raw(cache, block_id, pool, slot_id, to_device=True)

    @staticmethod
    def page_bytes(cache: torch.Tensor) -> int:
        """Device bytes in one page of `cache`, stick padding included."""
        from torch_spyre._C import get_composite_address

        total = get_composite_address(cache).total_size
        num_blocks = cache.shape[0]
        if total % num_blocks:
            raise ValueError(f"{total} device bytes do not divide into {num_blocks} equal pages")
        return total // num_blocks

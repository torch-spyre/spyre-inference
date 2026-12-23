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

"""Attention-group window split and KV page allocation, shared by both model runners."""

from dataclasses import replace
from typing import Any, cast

import torch
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.worker.utils import AttentionGroup

from spyre_inference.v1.attention.backends.spyre_attn import (
    SpyreAttentionImpl,
    SpyrePagedKVCache,
)

logger = init_logger(__name__)


def split_attn_groups_by_window(
    attn_groups: list[list[AttentionGroup]], layers: dict[str, Any]
) -> list[AttentionGroup]:
    """Give each distinct per-layer sliding window its own attention group, in place;
    returns the groups it created."""
    # With the hybrid manager off, a hybrid decoder (gemma-3-1b-it) forms one group of mixed
    # windows; Spyre masks per group, not per layer, so the group has to split.
    created: list[AttentionGroup] = []
    for kv_cache_group_id, groups in enumerate(attn_groups):
        split_groups: list[AttentionGroup] = []
        for group in groups:
            spec = group.kv_cache_spec
            windows: dict[int | None, list[str]] = {}
            for layer_name in group.layer_names:
                window = getattr(layers.get(layer_name), "sliding_window", None)
                windows.setdefault(window, []).append(layer_name)
            # 0.35 folds Full/SlidingWindowSpec into AttentionSpec, so this only keeps
            # non-attention groups (MambaSpec in hybrid mamba/attention) out of the split.
            if not isinstance(spec, AttentionSpec) or len(windows) <= 1:
                split_groups.append(group)
                continue
            logger.info(
                "Split %d attention layers into %d groups by sliding window %s.",
                len(group.layer_names),
                len(windows),
                {w: len(n) for w, n in windows.items()},
            )
            new_groups = [
                AttentionGroup(group.backend, layer_names, spec, kv_cache_group_id)
                for layer_names in windows.values()
            ]
            created += new_groups
            split_groups += new_groups
        attn_groups[kv_cache_group_id] = split_groups
    return created


def allocate_spyre_kv_caches(
    kv_cache_config: KVCacheConfig,
    static_ctx: dict[str, Any],
    shared_layers: dict[str, str],
    device: torch.device,
    kernel_block_sizes: list[int] | None = None,
) -> dict[str, SpyrePagedKVCache]:
    """SpyrePagedKVCache pages per layer, at upstream's KVCacheTensor placement.

    Layers placed on the same bytes (layer ``l`` of every cache group) share one K/V pair,
    each viewing it in its own page shape. A Spyre tensor never spans the allocator's
    regions, so each byte range is its own allocation rather than one backing buffer.
    """
    group_by_layer = {
        layer_name: (group_id, spec)
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        for layer_name, spec in group.kv_cache_specs.items()
    }
    num_blocks = kv_cache_config.num_blocks
    pages_by_offset: dict[int, SpyrePagedKVCache] = {}
    claimed: set[tuple[int, int]] = set()
    kv_caches: dict[str, SpyrePagedKVCache] = {}
    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
        for index, layer_name in enumerate(kv_cache_tensor.layers):
            group_id, spec = group_by_layer[layer_name]
            # The group's kernel block size from upstream, which can split a manager block
            # into several kernel blocks. Without an entry the kernels read whole manager blocks.
            kernel_block_size = spec.block_size
            if kernel_block_sizes is not None and group_id < len(kernel_block_sizes):
                kernel_block_size = kernel_block_sizes[group_id]
            pages_per_block = spec.block_size // kernel_block_size
            kernel_spec = cast(AttentionSpec, replace(spec, block_size=kernel_block_size))
            # A layer without an impl (fixture stubs) gets the default decoder layout.
            impl = getattr(static_ctx.get(layer_name), "impl", None)
            impl_cls = type(impl) if isinstance(impl, SpyreAttentionImpl) else SpyreAttentionImpl
            offset = kv_cache_tensor.offset + index * kv_cache_tensor.layer_stride
            if (offset, group_id) in claimed:
                raise RuntimeError(
                    f"{layer_name}: another layer of KV cache group {group_id} already "
                    f"holds the pages at byte offset {offset}."
                )
            claimed.add((offset, group_id))
            num_pages = num_blocks * pages_per_block
            # The first layer at an offset allocates its pages; layers of other groups at the
            # same offset view them in their own page shape.
            if offset in pages_by_offset:
                if kv_cache_tensor.block_stride != spec.page_size_bytes:
                    raise NotImplementedError(
                        f"{layer_name}: Spyre KV pages are unpadded and layer-outermost, but its "
                        f"KVCacheTensor strides blocks by {kv_cache_tensor.block_stride} bytes "
                        f"for a {spec.page_size_bytes}-byte page."
                    )
                kv_caches[layer_name] = impl_cls.view_pages(
                    pages_by_offset[offset], num_pages, kernel_spec
                )
            else:
                pages_by_offset[offset] = impl_cls.allocate_pages(num_pages, kernel_spec, device)
                kv_caches[layer_name] = pages_by_offset[offset]

    for layer_name, target in shared_layers.items():
        kv_caches[layer_name] = kv_caches[target]
    return kv_caches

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

from copy import copy
from dataclasses import replace
from typing import Any, cast

import torch
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.utils import AttentionGroup

from spyre_inference.custom_ops.utils import convert, row_outermost_layout
from spyre_inference.v1.attention.backends.spyre_attn import (
    SpyreAttentionImpl,
    SpyrePagedKVCache,
)

logger = init_logger(__name__)


def with_kv_sharing_layer_specs(
    kv_cache_config: KVCacheConfig, shared_layers: dict[str, str]
) -> KVCacheConfig:
    """Copy mapping each KV-sharing layer to its target's spec, for attention only."""
    if not shared_layers:
        return kv_cache_config
    groups = []
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            specs = dict(spec.kv_cache_specs)
            for layer, target in shared_layers.items():
                if target in specs:
                    specs[layer] = specs[target]
            group = replace(group, kv_cache_spec=replace(spec, kv_cache_specs=specs))
        groups.append(group)
    kv_cache_config = copy(kv_cache_config)
    kv_cache_config.kv_cache_groups = groups
    return kv_cache_config


def split_attn_groups_by_window(
    attn_groups: list[list[AttentionGroup]], layers: dict[str, Any]
) -> list[AttentionGroup]:
    """Give each distinct per-layer sliding window its own attention group, in place;
    returns the groups it created."""
    # `FullAttentionSpec.merge` collapses a hybrid decoder onto the one window it finds,
    # clamping its full-attention layers too (gemma-3-1b-it: 512 on all 26). Spyre masks
    # per group, not per layer as upstream does, so the group is what has to split.
    created: list[AttentionGroup] = []
    for kv_cache_group_id, groups in enumerate(attn_groups):
        split_groups: list[AttentionGroup] = []
        for group in groups:
            spec = group.kv_cache_spec
            windows: dict[int | None, list[str]] = {}
            for layer_name in group.layer_names:
                window = getattr(layers.get(layer_name), "sliding_window", None)
                windows.setdefault(window, []).append(layer_name)
            # SlidingWindowSpec is single-window by construction; UniformTypeKVCacheSpecs
            # is already unwrapped per layer upstream.
            if not isinstance(spec, FullAttentionSpec) or len(windows) <= 1:
                split_groups.append(group)
                continue
            logger.info(
                "Split %d attention layers into %d groups by sliding window %s.",
                len(group.layer_names),
                len(windows),
                {w: len(n) for w, n in windows.items()},
            )
            # A group's window is its layers'; spec keeps the merged window (0.34) or none
            # (0.35), so don't read the group's window from it.
            new_groups = [
                AttentionGroup(group.backend, layer_names, spec, kv_cache_group_id)
                for layer_names in windows.values()
            ]
            created += new_groups
            split_groups += new_groups
        attn_groups[kv_cache_group_id] = split_groups
    return created


def _allocate_mamba_states(
    num_blocks: int, spec: MambaSpec, device: torch.device
) -> tuple[torch.Tensor, ...]:
    """One device tensor per state, ``num_blocks`` slots each, as upstream views its page.

    Slot-outermost: the mixer kernels gather and scatter whole slots in-graph, which on
    the default tiled layout relayout the whole cache, so their cost would grow with
    the slot count rather than the batch.
    """
    states = []
    for shape, dtype in zip(spec.shapes, spec.dtypes):
        full = (num_blocks, *shape)
        layout = row_outermost_layout(full, dtype) if device.type == "spyre" else None
        states.append(convert(torch.zeros(full, dtype=dtype), device=device, device_layout=layout))
    return tuple(states)


def allocate_spyre_kv_caches(
    kv_cache_config: KVCacheConfig,
    static_ctx: dict[str, Any],
    shared_layers: dict[str, str],
    device: torch.device,
    kernel_block_sizes: list[int] | None = None,
) -> dict[str, SpyrePagedKVCache | tuple[torch.Tensor, ...]]:
    """SpyrePagedKVCache pages per attention layer and a tuple of state tensors per Mamba
    layer, at upstream's KVCacheTensor placement.

    Layers placed on the same bytes (layer ``l`` of every cache group) share one allocation
    per kind: attention layers one K/V pair, each viewing it in its own page shape, and
    Mamba layers one state tuple. Upstream also lays the Mamba states over the attention
    pages, which Spyre's separate K and V tensors cannot hold. A Spyre tensor never spans
    the allocator's regions, so each byte range is its own allocation rather than one
    backing buffer.
    """
    group_by_layer = {
        layer_name: (group_id, group.kv_cache_spec)
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        for layer_name in group.layer_names
    }
    num_blocks = kv_cache_config.num_blocks
    pages_by_offset: dict[int, SpyrePagedKVCache] = {}
    states_by_offset: dict[int, tuple[MambaSpec, tuple[torch.Tensor, ...]]] = {}
    claimed: set[tuple[int, int]] = set()
    kv_caches: dict[str, SpyrePagedKVCache | tuple[torch.Tensor, ...]] = {}
    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
        for index, layer_name in enumerate(kv_cache_tensor.layers):
            group_id, spec = group_by_layer[layer_name]
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[layer_name]
            offset = kv_cache_tensor.offset + index * kv_cache_tensor.layer_stride
            if (offset, group_id) in claimed:
                raise RuntimeError(
                    f"{layer_name}: another layer of KV cache group {group_id} already "
                    f"holds the pages at byte offset {offset}."
                )
            claimed.add((offset, group_id))
            if isinstance(spec, MambaSpec):
                # Block IDs are unique across groups, so the groups' slots never collide.
                if offset not in states_by_offset:
                    states = _allocate_mamba_states(num_blocks, spec, device)
                    states_by_offset[offset] = (spec, states)
                first_spec, states = states_by_offset[offset]
                if (spec.shapes, spec.dtypes) != (first_spec.shapes, first_spec.dtypes):
                    raise NotImplementedError(
                        f"{layer_name}: its Mamba states {spec.shapes} {spec.dtypes} differ "
                        f"from those already at byte offset {offset}."
                    )
                kv_caches[layer_name] = states
                continue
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

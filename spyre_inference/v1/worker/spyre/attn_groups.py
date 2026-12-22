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

"""MRV2: attention-group construction (vllm/v1/worker/gpu/attn_utils.py:init_attn_backend).

Upstream's init_attn_backend — which folds KV-sharing layers into their target's
specs and group — then the sliding-window split (kv_cache_setup.py).
"""

from collections.abc import Callable
from typing import Any, cast

import torch
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import Attention
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import get_attn_cg_support
from vllm.v1.worker.ubatch_utils import get_num_ubatches
from vllm.v1.worker.utils import AttentionGroup

from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionMetadataBuilder
from spyre_inference.v1.attention.fast_prefill import (
    pair_with_base_builders,
    spyre_fast_prefill_backends,
)
from spyre_inference.v1.worker.kv_cache_setup import split_attn_groups_by_window

logger = init_logger(__name__)


def init(
    upstream_init_attn_backend: Callable[..., Any],
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    device: torch.device,
    *args: Any,
    **kwargs: Any,
) -> tuple[list[list[AttentionGroup]], Any, list[int]]:
    with spyre_fast_prefill_backends():
        attn_groups, attn_cg_support, kernel_block_sizes = upstream_init_attn_backend(
            kv_cache_config, vllm_config, device, *args, **kwargs
        )
    if split_by_window(attn_groups, kv_cache_config, vllm_config, device, kernel_block_sizes):
        # Upstream computed it over the pre-split groups.
        attn_cg_support = get_attn_cg_support(attn_groups, vllm_config)
    if vllm_config.cache_config.kv_sharing_fast_prefill:
        paired = pair_with_base_builders(attn_groups)
        logger.info("KV-sharing fast prefill: %d attention groups reuse a base build.", paired)
    return attn_groups, attn_cg_support, kernel_block_sizes


def split_by_window(
    attn_groups: list[list[AttentionGroup]],
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    device: torch.device,
    kernel_block_sizes: list[int],
) -> bool:
    """Split groups by sliding window in place; True when any group split."""
    created = split_attn_groups_by_window(
        attn_groups, get_layers_from_vllm_config(vllm_config, Attention)
    )
    # Upstream builds builders before the split, so the groups it creates have none.
    for group in created:
        gid = group.kv_cache_group_id
        group.create_metadata_builders(
            vllm_config=vllm_config,
            device=device,
            kernel_block_size=kernel_block_sizes[gid] if gid < len(kernel_block_sizes) else None,
            num_metadata_builders=get_num_ubatches(vllm_config.parallel_config),
            kv_cache_group=kv_cache_config.kv_cache_groups[gid],
        )
        for builder in group.metadata_builders:
            cast(SpyreAttentionMetadataBuilder, builder).window_split = True
    return bool(created)

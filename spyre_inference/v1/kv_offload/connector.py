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

from collections.abc import Mapping

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
)

from spyre_inference.v1.kv_offload.physical import (
    HEAD_MAJOR,
    TOKEN_MAJOR,
    SpyrePageGeometry,
    SpyrePhysicalCaches,
    inspect_page_geometry,
)
from spyre_inference.v1.kv_offload.upstream_compat import (
    OffloadingConnectorWorker,
    SpyreOffloadingSpec,
    SpyreOffloadingWorker,
)


def spyre_dense_to_canonical(
    kv_caches: Mapping[str, object],
    kv_cache_config: KVCacheConfig,
    layout_kind_by_layer: Mapping[str, str],
) -> tuple[CanonicalKVCaches, SpyrePhysicalCaches]:
    groups = kv_cache_config.kv_cache_groups
    if (
        len(groups) != 1
        or get_offloading_group_ids(kv_cache_config) != (0,)
        or groups[0].host_resident
        or kv_cache_config.hisparse_host_num_blocks is not None
    ):
        raise NotImplementedError("Spyre offloading requires one device-resident cache group")
    group = groups[0]
    if not group.layer_names or len(set(group.layer_names)) != len(group.layer_names):
        raise ValueError("KV cache group must contain unique layer names")
    if set(kv_caches) != set(group.layer_names):
        raise ValueError("registered KV layers must match the cache group")
    if kv_cache_config.num_blocks <= 0:
        raise ValueError("KV cache must contain at least one block")

    tensors: list[CanonicalKVCacheTensor] = []
    refs: list[CanonicalKVCacheRef] = []
    caches: list[tuple[torch.Tensor, torch.Tensor]] = []
    layouts: list[str] = []
    geometries: list[tuple[SpyrePageGeometry, SpyrePageGeometry]] = []
    owners: dict[tuple[int, int, int, int], tuple[int, int]] = {}
    for name in group.layer_names:
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = spec.kv_cache_specs[name]
        if type(spec) is not FullAttentionSpec:
            raise NotImplementedError("Spyre offloading currently requires FullAttentionSpec")
        if spec.dtype != torch.float16 or spec.head_size % 64:
            raise NotImplementedError("Spyre offloading requires fp16, stick-aligned heads")
        kind = layout_kind_by_layer.get(name)
        if kind not in (HEAD_MAJOR, TOKEN_MAJOR):
            raise ValueError(f"{name}: missing or unsupported KV layout identity: {kind!r}")
        cache = kv_caches[name]
        if not isinstance(cache, tuple) or len(cache) != 2:
            raise TypeError(f"{name}: expected a SpyrePagedKVCache 2-tuple")
        k, v = cache
        if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
            raise TypeError(f"{name}: expected Tensor K/V pages")
        shape = (
            (kv_cache_config.num_blocks, spec.num_kv_heads, spec.block_size, spec.head_size)
            if kind == HEAD_MAJOR
            else (kv_cache_config.num_blocks, spec.block_size, spec.num_kv_heads, spec.head_size)
        )
        logical_bytes = spec.block_size * spec.num_kv_heads * spec.head_size * 2
        if spec.page_size_bytes != 2 * logical_bytes:
            raise NotImplementedError(f"{name}: padded or unequal K/V spec pages are unsupported")
        for field, pages in (("K", k), ("V", v)):
            if tuple(pages.shape) != shape or pages.dtype != spec.dtype or pages.device != k.device:
                raise ValueError(
                    f"{name} {field}: expected {shape}/{spec.dtype} on {k.device}; "
                    "manager blocks must map one-to-one to kernel pages"
                )
            if not pages.is_contiguous() or pages.storage_offset() != 0:
                raise ValueError(
                    f"{name} {field}: expected full contiguous allocation at offset zero"
                )
        if caches and k.device != caches[0][0].device:
            raise ValueError(f"{name}: all physical caches must belong to the same worker device")
        kg, vg = inspect_page_geometry(k), inspect_page_geometry(v)
        pair = (kg, vg)
        for geometry in pair:
            domain, region, start, size = geometry.allocation
            for allocation in (*owners, kg.allocation, vg.allocation):
                odomain, oregion, ostart, osize = allocation
                if (
                    allocation != geometry.allocation
                    and (domain, region) == (odomain, oregion)
                    and start < ostart + osize
                    and ostart < start + size
                ):
                    raise ValueError(f"{name}: overlapping physical cache allocations")
        if kg.allocation == vg.allocation:
            raise ValueError(f"{name}: K and V must have distinct physical allocations")
        k_owner, v_owner = owners.get(kg.allocation), owners.get(vg.allocation)
        if k_owner is not None or v_owner is not None:
            if k_owner is None or v_owner != (k_owner[0], 1) or k_owner[1] != 0:
                raise ValueError(f"{name}: partial or swapped K/V aliases are unsupported")
            cache_idx = k_owner[0]
            if (
                layouts[cache_idx] != kind
                or geometries[cache_idx] != pair
                or caches[cache_idx][0].shape != k.shape
            ):
                raise ValueError(f"{name}: aliased cache geometry/layout disagrees")
        else:
            cache_idx = len(caches)
            caches.append((k, v))
            layouts.append(kind)
            geometries.append(pair)
            for field_idx, (pages, geometry) in enumerate(zip((k, v), pair)):
                owners[geometry.allocation] = (cache_idx, field_idx)
                # Typed views are bookkeeping only, never inputs to raw-pointer resolution.
                tensors.append(CanonicalKVCacheTensor(pages.view(shape[0], -1), logical_bytes))
        refs.extend(CanonicalKVCacheRef(2 * cache_idx + i, logical_bytes) for i in range(2))

    return CanonicalKVCaches(tensors, [refs]), SpyrePhysicalCaches(
        caches=tuple(caches),
        layout_kinds=tuple(layouts),
        geometries=tuple(geometries),
        tensor_idx_to_cache=tuple(i // 2 for i in range(len(tensors))),
        num_blocks=kv_cache_config.num_blocks,
    )


def _layout_kind_by_layer(
    vllm_config: VllmConfig, layer_names: Mapping[str, object]
) -> dict[str, str]:
    from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionImpl

    context = vllm_config.compilation_config.static_forward_context
    result = {}
    for name in layer_names:
        impl = getattr(context.get(name), "impl", None)
        if type(impl) is not SpyreAttentionImpl:
            raise NotImplementedError(f"{name}: unqualified attention backend for KV offloading")
        result[name] = HEAD_MAJOR
    return result


class SpyreOffloadingConnectorWorker(OffloadingConnectorWorker):
    def register_kv_caches(self, kv_caches: Mapping[str, object]) -> None:
        if self.worker is not None:
            raise RuntimeError("Spyre KV caches are already registered")
        if not isinstance(self.spec, SpyreOffloadingSpec):
            raise TypeError("SpyreOffloadingConnector requires a SpyreOffloadingSpec")
        config = self.spec.config
        if config.cache.blocks_per_chunk != 1 or config.canonical_layout:
            raise NotImplementedError("Spyre requires one block per chunk and worker-local layout")
        if len(config.groups) != 1 or config.groups[0].group_id != 0:
            raise NotImplementedError("Spyre offloading requires one cache group")
        parallel = config.parallel
        if (
            parallel.pp_size != 1
            or parallel.pcp_size != 1
            or parallel.dcp_size != 1
            or parallel.data_parallel_size != 1
            or parallel.world_size != parallel.tp_size
        ):
            raise NotImplementedError("Spyre offloading requires TP-only parallelism")
        canonical, physical = spyre_dense_to_canonical(
            kv_caches, self.kv_cache_config, _layout_kind_by_layer(self.vllm_config, kv_caches)
        )
        self.spec.bind_physical_caches(physical)
        self._init_worker(canonical)
        if not isinstance(self.worker, SpyreOffloadingWorker):
            raise TypeError("SpyreOffloadingSpec must return a block-ID SpyreOffloadingWorker")

    def _validate_blocks(self, spec: GPULoadStoreSpec) -> None:
        if (
            tuple(spec.group_sizes) != (len(spec.block_ids),)
            or len(spec.block_indices) != 1
            or spec.block_indices[0] < 0
            or (spec.block_ids < 0).any()
            or (spec.block_ids >= self.kv_cache_config.num_blocks).any()
        ):
            raise ValueError("invalid Spyre transfer block/group mapping")

    def _submit_pending_stores(self) -> None:
        assert isinstance(self.worker, SpyreOffloadingWorker)
        for job_id, src, dst in self._unsubmitted_store_jobs:
            self._validate_blocks(src)
            if not self.worker.submit_store_blocks(job_id, src, dst):
                raise RuntimeError(f"Spyre store job {job_id} was not accepted")
        self._unsubmitted_store_jobs.clear()

    def handle_preemptions(self, kv_connector_metadata: OffloadingConnectorMetadata) -> None:
        assert isinstance(self.worker, SpyreOffloadingWorker)
        for job_id in kv_connector_metadata.jobs_to_flush or ():
            entry = kv_connector_metadata.store_jobs.pop(job_id, None)
            if entry is not None:
                if not self._is_store_writer:
                    self._connector_worker_meta.mark_completed(job_id)
                else:
                    assert isinstance(entry.src_spec, GPULoadStoreSpec)
                    self._unsubmitted_store_jobs.append((job_id, entry.src_spec, entry.dst_spec))
        self._submit_pending_stores()
        if kv_connector_metadata.jobs_to_flush:
            self.worker.wait(kv_connector_metadata.jobs_to_flush)

    def start_kv_transfers(self, metadata: OffloadingConnectorMetadata) -> None:
        assert isinstance(self.worker, SpyreOffloadingWorker)
        self._submit_pending_stores()
        sync_jobs: set[int] = set()
        for job_id, entry in metadata.load_jobs.items():
            assert isinstance(entry.dst_spec, GPULoadStoreSpec)
            self._validate_blocks(entry.dst_spec)
            if entry.sync:
                sync_jobs.add(job_id)
            self._load_jobs[job_id] = None if entry.sync else entry.req_id
            if not self.worker.submit_load_blocks(
                job_id, entry.src_spec, entry.dst_spec, expedited=entry.sync
            ):
                raise RuntimeError(f"Spyre load job {job_id} was not accepted")
        if sync_jobs:
            self.worker.wait(sync_jobs)


class SpyreOffloadingConnector(OffloadingConnector):
    @property
    def prefer_cross_layer_blocks(self) -> bool:
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        if self.connector_worker is not None:
            self.connector_worker = SpyreOffloadingConnectorWorker(
                self.connector_worker.spec, vllm_config, kv_cache_config
            )

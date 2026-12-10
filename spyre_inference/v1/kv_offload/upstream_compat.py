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

"""The vLLM 0.34 boundary: retain block IDs instead of manufacturing device pointers."""

from abc import abstractmethod

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker as OffloadingConnectorWorker,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    DevicePointers,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingSpec,
    OffloadingWorker,
)

from spyre_inference.v1.kv_offload.physical import SpyrePhysicalCaches


class SpyreOffloadingWorker(OffloadingWorker):
    @abstractmethod
    def submit_store_blocks(
        self, job_id: int, src_spec: GPULoadStoreSpec, dst_spec: LoadStoreSpec
    ) -> bool: ...

    @abstractmethod
    def submit_load_blocks(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        dst_spec: GPULoadStoreSpec,
        *,
        expedited: bool = False,
    ) -> bool: ...

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        raise NotImplementedError("Spyre transfers require original allocations and block IDs")

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        raise NotImplementedError("Spyre transfers require original allocations and block IDs")


class SpyreOffloadingSpec(OffloadingSpec):
    @abstractmethod
    def bind_physical_caches(self, physical: SpyrePhysicalCaches) -> None: ...

    @abstractmethod
    def get_worker(self, kv_caches: CanonicalKVCaches) -> SpyreOffloadingWorker: ...

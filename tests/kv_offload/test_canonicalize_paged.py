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

from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1 import offloading_connector as upstream
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_offload.base import GPULoadStoreSpec, LoadStoreSpec, TransferResult
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)

from spyre_inference.v1.kv_offload import connector
from spyre_inference.v1.kv_offload.connector import (
    SpyreOffloadingConnector,
    SpyreOffloadingConnectorWorker,
    spyre_dense_to_canonical,
)
from spyre_inference.v1.kv_offload.physical import HEAD_MAJOR, TOKEN_MAJOR, SpyrePageGeometry
from spyre_inference.v1.kv_offload.upstream_compat import SpyreOffloadingSpec, SpyreOffloadingWorker

NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE = 4, 8, 2, 64


def _spec():
    return FullAttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=NUM_KV_HEADS, head_size=HEAD_SIZE, dtype=torch.float16
    )


def _cache(kind=HEAD_MAJOR):
    shape = (NUM_BLOCKS, NUM_KV_HEADS, BLOCK_SIZE, HEAD_SIZE)
    if kind == TOKEN_MAJOR:
        shape = (NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)
    return torch.zeros(shape, dtype=torch.float16), torch.zeros(shape, dtype=torch.float16)


def _config(names=("layer.0",), spec=None):
    return KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=list(names), kv_cache_spec=spec or _spec())],
    )


@pytest.fixture
def geometry(monkeypatch):
    calls = []

    def inspect(pages):
        calls.append(pages)
        # Deliberately unlike logical bytes: the adapter must preserve the backend result.
        return SpyrePageGeometry(8192, 128, (0, pages.data_ptr(), 0, 8192 * NUM_BLOCKS))

    monkeypatch.setattr(connector, "inspect_page_geometry", inspect)
    return calls


@pytest.mark.parametrize("kind", [HEAD_MAJOR, TOKEN_MAJOR])
def test_canonical_and_physical_are_separate(kind, geometry):
    k, v = _cache(kind)
    canonical, physical = spyre_dense_to_canonical(
        {"layer.0": (k, v)}, _config(), {"layer.0": kind}
    )
    assert physical.caches[0][0] is k and physical.caches[0][1] is v
    assert physical.layout_kinds == (kind,)
    assert physical.num_blocks == NUM_BLOCKS
    assert physical.tensor_idx_to_cache == (0, 0)
    assert len(geometry) == 2 and geometry[0] is k and geometry[1] is v
    assert physical.geometries[0][0].page_size_bytes == 8192
    assert canonical.tensors[0].page_size_bytes == _spec().page_size_bytes // 2
    assert canonical.tensors[0].tensor.shape == (NUM_BLOCKS, BLOCK_SIZE * NUM_KV_HEADS * HEAD_SIZE)
    canonical.tensors[0].tensor[2, 5] = 1.5
    assert k.view(NUM_BLOCKS, -1)[2, 5] == 1.5
    assert all(ref.mapping is None for ref in canonical.group_data_refs[0])


def test_aliases_deduplicate_allocations_not_pair_identity(geometry):
    k, v = _cache()
    names = ("layer.0", "layer.1")
    spec = UniformTypeKVCacheSpecs(
        block_size=BLOCK_SIZE, kv_cache_specs=dict.fromkeys(names, _spec())
    )
    canonical, physical = spyre_dense_to_canonical(
        {names[0]: (k, v), names[1]: (k.view_as(k), v.view_as(v))},
        _config(names, spec),
        dict.fromkeys(names, HEAD_MAJOR),
    )
    assert len(physical.caches) == 1
    assert len(canonical.tensors) == 2
    assert [ref.tensor_idx for ref in canonical.group_data_refs[0]] == [0, 1, 0, 1]


@pytest.mark.parametrize("case", ["partial", "swapped", "same", "layout"])
def test_rejects_unsupported_aliases(case, geometry):
    k, v = _cache()
    second = {"partial": (k, v.clone()), "swapped": (v, k), "same": (k, k), "layout": (k, v)}[case]
    names = ("a", "b")
    kinds = dict.fromkeys(names, HEAD_MAJOR)
    if case == "layout":
        kinds["b"] = TOKEN_MAJOR
    with pytest.raises(ValueError):
        spyre_dense_to_canonical({"a": (k, v), "b": second}, _config(names), kinds)


@pytest.mark.parametrize("field", [0, 1])
@pytest.mark.parametrize("case", ["shape", "dtype", "offset", "noncontiguous", "kernel_split"])
def test_checks_both_fields(field, case, geometry):
    pair = list(_cache())
    pages = pair[field]
    pair[field] = {
        "shape": lambda: pages[..., :32],
        "dtype": lambda: pages.to(torch.bfloat16),
        "offset": lambda: torch.zeros((NUM_BLOCKS + 1, *pages.shape[1:]), dtype=pages.dtype)[1:],
        "noncontiguous": lambda: pages.transpose(1, 2).contiguous().transpose(1, 2),
        "kernel_split": lambda: pages.reshape(
            NUM_BLOCKS * 2, NUM_KV_HEADS, BLOCK_SIZE // 2, HEAD_SIZE
        ),
    }[case]()
    with pytest.raises(ValueError):
        spyre_dense_to_canonical({"layer.0": tuple(pair)}, _config(), {"layer.0": HEAD_MAJOR})


@pytest.mark.parametrize("case", ["groups", "host", "fp8", "padded", "missing", "unknown", "empty"])
def test_rejects_unsupported_registration(case, geometry):
    cfg = _config()
    cache = {"layer.0": _cache()}
    kinds = {"layer.0": HEAD_MAJOR}
    if case == "groups":
        cfg.kv_cache_groups *= 2
    elif case == "host":
        cfg.kv_cache_groups[0].host_resident = True
    elif case in ("fp8", "padded"):
        cfg.kv_cache_groups[0].kv_cache_spec = replace(
            _spec(), **({"dtype": torch.uint8} if case == "fp8" else {"page_size_padded": 8192})
        )
    elif case == "missing":
        cache = {}
    elif case == "unknown":
        kinds = {}
    else:
        cfg.num_blocks = 0
    with pytest.raises((ValueError, NotImplementedError)):
        spyre_dense_to_canonical(cache, cfg, kinds)


def test_no_storage_reinterpretation(monkeypatch, geometry):
    def banned(*args, **kwargs):
        pytest.fail("storage reinterpretation attempted")

    for name in ("untyped_storage", "set_", "as_strided"):
        monkeypatch.setattr(torch.Tensor, name, banned)
    spyre_dense_to_canonical({"layer.0": _cache()}, _config(), {"layer.0": HEAD_MAJOR})


def _offload_config():
    return OffloadingConfig(
        groups=(OffloadingGroupConfig(BLOCK_SIZE, ("layer.0",), 0),),
        worker_kv_bytes_per_block=_spec().page_size_bytes,
        enable_kv_cache_events=False,
        extra_config={},
        engine_id="test",
        model=OffloadingModelConfig("test", "float16"),
        cache=OffloadingCacheConfig(BLOCK_SIZE, 1),
        parallel=OffloadingParallelConfig(
            rank=0,
            world_size=1,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
    )


class RecordingWorker(SpyreOffloadingWorker):
    def __init__(self):
        self.calls = []
        self.results = []

    def submit_store_blocks(self, job_id, src_spec, dst_spec):
        self.calls.append(("store", job_id, src_spec, dst_spec))
        return True

    def submit_load_blocks(self, job_id, src_spec, dst_spec, *, expedited=False):
        self.calls.append(("load", job_id, src_spec, dst_spec, expedited))
        return True

    def get_finished(self):
        result, self.results = self.results, []
        return result

    def wait(self, job_ids):
        self.calls.append(("wait", job_ids))

    def shutdown(self):
        self.calls.append(("shutdown",))


class RecordingSpec(SpyreOffloadingSpec):
    def __init__(self, config=None):
        super().__init__(config or _offload_config())
        self.physical = None
        self.canonical = None
        self.worker = RecordingWorker()

    def bind_physical_caches(self, physical):
        self.physical = physical

    def get_worker(self, kv_caches):
        assert self.physical is not None
        self.canonical = kv_caches
        return self.worker

    def get_manager(self):
        raise AssertionError("worker role must not construct a scheduler manager")


@pytest.fixture
def registered(monkeypatch, geometry):
    monkeypatch.setattr(
        connector, "_layout_kind_by_layer", lambda config, caches: dict.fromkeys(caches, HEAD_MAJOR)
    )
    spec = RecordingSpec()
    vllm_config = cast(VllmConfig, SimpleNamespace(kv_transfer_config=SimpleNamespace()))
    monkeypatch.setattr(upstream, "build_offloading_config", lambda *args: spec.config)
    monkeypatch.setattr(upstream.OffloadingSpecFactory, "create_spec", lambda config: spec)
    instance = SpyreOffloadingConnector(vllm_config, KVConnectorRole.WORKER, _config())
    assert isinstance(instance.connector_worker, SpyreOffloadingConnectorWorker)
    instance.register_kv_caches({"layer.0": _cache()})
    assert instance.connector_worker.worker is spec.worker
    return instance, spec


def test_actual_connector_construction_and_physical_handoff(registered):
    instance, spec = registered
    assert spec.physical.caches[0][0].ndim == 4
    assert spec.canonical.tensors[0].tensor.ndim == 2
    assert not instance.prefer_cross_layer_blocks
    with pytest.raises(RuntimeError, match="already registered"):
        instance.register_kv_caches({"layer.0": _cache()})


def test_invalid_v_prevents_binding_and_worker_init(monkeypatch, geometry):
    monkeypatch.setattr(connector, "_layout_kind_by_layer", lambda *args: {"layer.0": HEAD_MAJOR})
    spec = RecordingSpec()
    worker = SpyreOffloadingConnectorWorker(spec, cast(VllmConfig, SimpleNamespace()), _config())
    k, v = _cache()
    with pytest.raises(ValueError):
        worker.register_kv_caches({"layer.0": (k, v[..., :32])})
    assert spec.physical is None and worker.worker is None


@pytest.mark.parametrize("case", ["chunk", "canonical", "context_parallel"])
def test_config_rejected_before_binding(case, monkeypatch):
    cfg = _offload_config()
    if case == "chunk":
        cfg = replace(cfg, cache=replace(cfg.cache, blocks_per_chunk=2))
    elif case == "canonical":
        cfg = replace(cfg, canonical_layout=True)
    else:
        cfg = replace(cfg, parallel=replace(cfg.parallel, dcp_size=2))
    spec = RecordingSpec(cfg)
    worker = SpyreOffloadingConnectorWorker(spec, cast(VllmConfig, SimpleNamespace()), _config())
    with pytest.raises(NotImplementedError):
        worker.register_kv_caches({"layer.0": _cache()})
    assert spec.physical is None and worker.worker is None


def test_transfers_keep_blocks_and_upstream_completion_lifecycle(registered, monkeypatch):
    instance, spec = registered
    worker = instance.connector_worker
    device = GPULoadStoreSpec([1, 3], [2], [0])
    host = LoadStoreSpec()
    store = OffloadingConnectorMetadata({}, {10: TransferJob("s", device, host)})
    worker.prepare_store_kv(store)
    assert not spec.worker.calls
    loads = OffloadingConnectorMetadata(
        {11: TransferJob("async", host, device), 12: TransferJob("sync", host, device, sync=True)},
        {},
    )

    def banned(*args, **kwargs):
        pytest.fail("bookkeeping was converted into device pointers")

    monkeypatch.setattr(torch.Tensor, "data_ptr", banned)
    worker.start_kv_transfers(loads)
    assert spec.worker.calls == [
        ("store", 10, device, host),
        ("load", 11, host, device, False),
        ("load", 12, host, device, True),
        ("wait", {12}),
    ]
    spec.worker.results = [
        TransferResult(10, True),
        TransferResult(11, False),
        TransferResult(12, True),
    ]
    assert worker.get_finished(set()) == (set(), {"async"})
    assert worker.take_failed_recving() == {"async"}
    assert worker.take_failed_recving() == set()
    assert worker.build_connector_worker_meta() is not None
    assert worker.build_connector_worker_meta() is None
    instance.shutdown()
    assert spec.worker.calls[-1] == ("shutdown",)


def test_preemption_flush_and_sync_failure(registered):
    instance, spec = registered
    worker = instance.connector_worker
    device, host = GPULoadStoreSpec([1], [1], [0]), LoadStoreSpec()
    worker.handle_preemptions(OffloadingConnectorMetadata({}, {}))
    meta = OffloadingConnectorMetadata({}, {1: TransferJob("s", device, host)}, {1})
    worker.handle_preemptions(meta)
    assert meta.store_jobs == {}
    assert spec.worker.calls == [("store", 1, device, host), ("wait", {1})]
    worker.start_kv_transfers(
        OffloadingConnectorMetadata({2: TransferJob("r", host, device, True)}, {})
    )
    spec.worker.results = [TransferResult(2, False)]
    with pytest.raises(RuntimeError, match="sync load"):
        worker.get_finished(set())


def test_upstream_dense_pair_comparison(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import worker as upstream_worker

    monkeypatch.setattr(upstream_worker, "derive_canonical_mappings", lambda *args: {})
    worker = OffloadingConnectorWorker(
        RecordingSpec(), cast(VllmConfig, SimpleNamespace()), _config()
    )
    with pytest.raises(AttributeError, match="'tuple' object has no attribute 'shape'"):
        worker.register_kv_caches({"layer.0": _cache()})


@pytest.mark.parametrize("ids", [[-1], [NUM_BLOCKS]])
def test_invalid_transfer_blocks_never_reach_worker(registered, ids):
    instance, spec = registered
    blocks = GPULoadStoreSpec(ids, [1], [0])
    metadata = OffloadingConnectorMetadata({1: TransferJob("r", LoadStoreSpec(), blocks)}, {})
    with pytest.raises(ValueError, match="block/group"):
        instance.connector_worker.start_kv_transfers(metadata)
    assert not spec.worker.calls


def test_rejects_overlapping_k_and_v(monkeypatch):
    geometries = iter(
        [
            SpyrePageGeometry(2048, 128, (0, 1, 0, 8192)),
            SpyrePageGeometry(2048, 128, (0, 1, 128, 8192)),
        ]
    )
    monkeypatch.setattr(connector, "inspect_page_geometry", lambda pages: next(geometries))
    with pytest.raises(ValueError, match="overlapping"):
        spyre_dense_to_canonical({"layer.0": _cache()}, _config(), {"layer.0": HEAD_MAJOR})


def test_package_import_is_lazy():
    import os
    import subprocess
    import sys

    code = (
        "import sys; "
        f"sys.path[:] = {sys.path!r}; "
        "import spyre_inference.v1.kv_offload; "
        "assert 'spyre_inference.v1.kv_offload.connector' not in sys.modules; "
        "assert 'torch_spyre._C' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-I", "-c", code],
        check=True,
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
    )

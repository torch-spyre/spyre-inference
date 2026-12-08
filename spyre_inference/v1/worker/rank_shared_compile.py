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

"""EXPERIMENTAL, opt-in: TP ranks share Inductor compiles through one shared FX graph cache."""

from __future__ import annotations

import os
import re

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "SPYRE_RANK_SHARED_COMPILE"
_installed = False
_last_key: str | None = None
_stats = {"owned": 0, "skipped": 0, "unkeyed": 0}

_GM_DEVICE = re.compile(r"device\(type='spyre', index=\d+\)")
_GM_DEVICE_STR = re.compile(r"(['\"])spyre:\d+\1")
_CODE_DEVICE = re.compile(r"torch\.device\((['\"])spyre:\d+\1\)")
_DEV_NAME = "_SPYRE_DEV"
_DEV_DEF = (
    "; _SPYRE_DEV = torch.device('spyre', "
    "__import__('spyre_inference.v1.worker.rank_shared_compile', fromlist=['_']).device_index())"
)
_device_index = 0


def device_index() -> int:
    return _device_index


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _tp() -> tuple[int, int]:
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        return get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size()
    except Exception:  # noqa: BLE001 - no TP group means one rank
        return 0, 1


def _patch_cache_key() -> None:
    import functools

    from torch._inductor import codecache

    def _reduce_gm(pickler, gm):
        fn, (data, imports) = gm.__reduce__()
        code = data["_code"]
        code = _GM_DEVICE.sub("device(type='spyre', index=0)", code)
        code = _GM_DEVICE_STR.sub(r"\1spyre:0\1", code)
        code = re.sub(r"kernel_idx = \d+", "", code)
        code = re.sub(r"constant_args_idx = \d+", "", code)
        data["_code"] = code
        return fn, (data, imports)

    def compiled_fx_graph_hash(gm, example_inputs, fx_kwargs, inputs_to_check):
        details = codecache.FxGraphHashDetails(gm, example_inputs, fx_kwargs, inputs_to_check)
        has_user_triton = len(details.user_defined_triton_source) != 0
        pickler = codecache.FxGraphCachePickler(gm, has_user_triton, device_id_agnostic=True)
        pickler.dispatch_table[gm.__class__] = functools.partial(_reduce_gm, pickler)  # ty: ignore[invalid-assignment]
        key = pickler.get_key(details)
        return key, pickler.debug_lines(details)

    codecache.compiled_fx_graph_hash = compiled_fx_graph_hash  # ty: ignore[invalid-assignment]


def _patch_codegen() -> None:
    from torch._inductor.graph import GraphLowering

    original = GraphLowering.codegen

    def codegen(self):
        wrapper_code, kernel_code = original(self)
        value = getattr(wrapper_code, "value", None)
        if isinstance(value, str) and _CODE_DEVICE.search(value):
            # Same line count, so the line map stays valid.
            value = _CODE_DEVICE.sub(_DEV_NAME, value)
            value, n = re.subn(
                r"^import torch$", "import torch" + _DEV_DEF, value, count=1, flags=re.M
            )
            if n == 1:
                wrapper_code.value = value
            else:
                logger.warning("rank-shared compile: no 'import torch' line; code left as is")
        return wrapper_code, kernel_code

    GraphLowering.codegen = codegen  # ty: ignore[invalid-assignment]


def _patch_pool() -> None:
    try:
        from torch_spyre._inductor import parallel_precompile as pp
    except ImportError:
        return

    def _fx_cache_holds(*args, **kwargs):
        global _last_key
        key = pp._fx_cache_key(*args, **kwargs)
        _last_key = key
        return pp._fx_cache_has(key)

    pp._fx_cache_holds = _fx_cache_holds  # ty: ignore[invalid-assignment]

    original_submit = pp._Pool.submit

    def submit(self, compile_fn, report: bool = False, label: str = ""):
        global _last_key
        key, _last_key = _last_key, None
        rank, world = _tp()
        if not report or world <= 1:
            return original_submit(self, compile_fn, report=report, label=label)
        if key is None:
            _stats["unkeyed"] += 1
            return original_submit(self, compile_fn, report=report, label=label)
        import hashlib

        owner = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % world
        if owner == rank:
            _stats["owned"] += 1
            return original_submit(self, compile_fn, report=report, label=label)
        _stats["skipped"] += 1

        def report_then_exit():
            # The parent's trace needs the layout report; the owner rank does the rest.
            send = pp._report_outputs

            def _report_outputs(specs):
                send(specs)
                os._exit(0)

            pp._report_outputs = _report_outputs  # ty: ignore[invalid-assignment]
            compile_fn()

        return original_submit(self, report_then_exit, report=report, label=label)

    pp._Pool.submit = submit  # ty: ignore[invalid-assignment]


def install(local_rank: int) -> None:
    global _installed, _device_index
    if _installed or not enabled():
        return
    _installed = True
    _device_index = local_rank
    _patch_cache_key()
    _patch_codegen()
    _patch_pool()
    logger.warning(
        "EXPERIMENTAL %s=1: rank-agnostic FX cache keys, device-relative output code, "
        "graphs split across TP ranks in the parallel warm-up precompile",
        ENV,
    )


def barrier_after_precompile() -> None:
    if not _installed:
        return
    rank, world = _tp()
    logger.info(
        "rank-shared compile: rank %d/%d owned %d graphs, left %d to other ranks, %d unkeyed",
        rank,
        world,
        _stats["owned"],
        _stats["skipped"],
        _stats["unkeyed"],
    )
    if world <= 1:
        return
    import time

    from vllm.distributed import get_tp_group

    t0 = time.time()
    get_tp_group().barrier()
    logger.info("rank-shared compile: waited %.1fs at the barrier", time.time() - t0)

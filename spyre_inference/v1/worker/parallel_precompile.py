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

"""The warm-up's first pass in forked compile workers.

``SPYRE_PARALLEL_WARMUP_PRECOMPILE=N`` traces the warm-up once with every graph's Spyre
inner compile forked into one of ``N`` processes (torch-spyre's ``fork_inner_compiles``
with stand-in graphs), then forgets the stand-ins so the runner's normal warm-up pass
retraces the same graphs into cache hits. The runner supplies its trace of the
buckets, and this module owns the pool, its guards and the accounting.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch
from vllm.logger import init_logger

from spyre_inference import envs

logger = init_logger(__name__)


def _tp_ranks() -> tuple[int, int] | None:
    from torch_spyre._inductor import config as spyre_config

    if not spyre_config.device_agnostic_cache:
        return None
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    world = get_tensor_model_parallel_world_size()
    return (get_tensor_model_parallel_rank(), world) if world > 1 else None


def precompile_in_workers(
    trace: Callable[[Any], bool], warm_regions: Callable[[], None]
) -> Any | None:
    """Run ``trace(pool)`` with the inner compiles forked, then reset Dynamo.

    ``trace`` runs the warm-up's dummy runs inside the pool and returns ``True`` when the
    first bucket found every graph cached (a restart with warm caches), in which case
    nothing else runs and its real graphs stay, unless under TP ranks the pool deferred a
    cached graph with a collective (``pool.deferred``). On a cold start ``warm_regions`` runs
    the compiled regions a stand-in block never reaches (the experts behind the opaque
    MoE op), and the stand-in graphs are forgotten. Returns the check to ``finish()``
    after the normal pass, or ``None`` when the workers did not run.
    """
    from torch._inductor import config as inductor_config
    from torch_spyre._inductor.parallel_precompile import SecondPassCheck, fork_inner_compiles

    if inductor_config.force_disable_caches or not inductor_config.fx_graph_cache:
        logger.info(
            "SPYRE_PARALLEL_WARMUP_PRECOMPILE stays off with the FX graph cache disabled: "
            "the second pass could not reuse the workers' compiles; compiling the buckets "
            "one after another."
        )
        return None
    if torch._dynamo.config.caching_precompile:
        logger.info(
            "SPYRE_PARALLEL_WARMUP_PRECOMPILE stays off under TORCH_CACHING_PRECOMPILE: "
            "Dynamo packages need every compile's output code, which the workers' "
            "stand-ins do not provide; compiling the buckets one after another."
        )
        return None
    t0 = time.time()
    # At TP > 1 every rank precompiles, so stay within this rank's CPU share.
    workers = max(1, min(envs.SPYRE_PARALLEL_WARMUP_PRECOMPILE, torch.get_num_threads()))
    ranks = _tp_ranks()
    if ranks is not None:
        from vllm.distributed import get_tp_group

        # Not needed for correctness, as no graph with a collective runs in the pool: it keeps
        # a rank that arrives late from finding its first bucket compiled by the others'
        # workers and taking the start for warm, which leaves its later graphs uncompiled.
        get_tp_group().barrier()
    with fork_inner_compiles(workers, timeout_s=1800.0, placeholders=True, ranks=ranks) as pool:
        warm = trace(pool)
        if not warm:
            warm_regions()
    if ranks is not None:
        # Each rank's second pass needs the graphs the other ranks compiled.
        get_tp_group().barrier()
    deferred = pool.deferred if ranks is not None else 0
    if not warm or deferred:
        # Forget the stand-in graphs; the normal pass retraces the buckets into cache hits.
        # A warm start traced real graphs, which the normal pass reuses, but its cached graphs
        # with a collective got stand-ins too.
        torch._dynamo.reset()
    if warm:
        outcome = "skipped, the caches are warm"
    else:
        outcome = f"{pool.submitted} graphs compiled in {workers} workers ({pool.failed} failed"
        outcome += f", {pool.left} left to the other ranks)" if ranks is not None else ")"
    if deferred:
        outcome += f"; {deferred} cached graphs with a collective left to the normal pass"
    logger.info("Parallel warm-up precompile: %s in %.1fs.", outcome, time.time() - t0)
    if warm:
        return None
    if pool.failed:
        # A compile that raised also logs torch-spyre's own warning; a worker that died
        # without one (the OOM killer, a signal) shows up only here.
        logger.warning(
            "Parallel warm-up precompile: %d of %d graphs failed in the workers; the normal "
            "pass compiles them one after another. Each worker needs about 1 GB of host "
            "memory, so fewer workers may help.",
            pool.failed,
            pool.submitted,
        )
    # A solve that stops at its time limit keeps the best plan found so far, and the FX
    # graph cache keeps that plan.
    time_limited = pool.time_limited
    if time_limited:
        logger.warning(
            "Parallel warm-up precompile: %d of %d graphs stopped LX planning at its time "
            "limit, so their kernels may be slower. Fewer workers or a larger "
            "CPSAT_TIME_LIMIT_SECONDS give each solve more time.",
            time_limited,
            pool.submitted,
        )
    # Warn only on graphs the normal pass compiles: its FX cache hits can be fewer than
    # the workers' compiles with nothing lost.
    return SecondPassCheck()

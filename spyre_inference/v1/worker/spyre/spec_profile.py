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

"""Host-side phase timers for the DFlash/XPress proposal path.

Enabled with ``SPYRE_SPEC_PROFILE=1``. Spyre dispatch is synchronous, so host
wall time attributes device work. Phases nest: ``propose_total`` encloses
``propose_block``, which encloses the head/gather/host phases; sum only the
leaf phases. A summary is logged from rank 0 every
``SPYRE_SPEC_PROFILE_EVERY`` rounds, after the first ``SPYRE_SPEC_PROFILE_SKIP``
(warmup) rounds.
"""

import time
from typing import Any

import torch
from vllm.logger import init_logger

from spyre_inference import envs

logger = init_logger(__name__)


class _Stats:
    __slots__ = ("count", "total", "worst")

    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.worst = 0.0


_stats: dict[str, _Stats] = {}
_rounds = 0
_announced = False


def enabled() -> bool:
    return envs.SPYRE_SPEC_PROFILE


class Phase:
    """Accumulate one block's wall time under ``name`` while profiling."""

    __slots__ = ("name", "start")

    def __init__(self, name: str) -> None:
        self.name = name
        self.start = 0.0

    def __enter__(self) -> "Phase":
        if enabled():
            self.start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        if not enabled():
            return
        elapsed = time.perf_counter() - self.start
        stats = _stats.get(self.name)
        if stats is None:
            stats = _stats[self.name] = _Stats()
        stats.count += 1
        stats.total += elapsed
        stats.worst = max(stats.worst, elapsed)


def _rank() -> int:
    try:
        return torch.distributed.get_rank()
    except (RuntimeError, ValueError):
        return 0


def announce() -> None:
    """Log once at startup so the server log confirms profiling is active."""
    global _announced
    if _announced or not enabled() or _rank() != 0:
        return
    _announced = True
    logger.info(
        "[spec-profile] enabled: every=%d skip=%d",
        envs.SPYRE_SPEC_PROFILE_EVERY,
        envs.SPYRE_SPEC_PROFILE_SKIP,
    )


def round_done() -> None:
    """Account one proposal round; log mean/max ms per phase every N rounds."""
    if not enabled():
        return
    announce()
    global _rounds
    _rounds += 1
    if _rounds <= envs.SPYRE_SPEC_PROFILE_SKIP:
        _stats.clear()
        return
    if _rounds % max(envs.SPYRE_SPEC_PROFILE_EVERY, 1):
        return
    if _rank() == 0:
        parts = [
            f"{name}={stats.total / stats.count * 1e3:.1f}/{stats.worst * 1e3:.1f}"
            for name, stats in _stats.items()
            if stats.count
        ]
        logger.info("[spec-profile] rounds=%d %s", _rounds, " ".join(parts))
    _stats.clear()

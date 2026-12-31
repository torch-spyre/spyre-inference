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

"""MRV2: engine-step timings per rank, in `trace_bundle`'s step shape.

vLLM times an iteration with CUDA events only (`gpu_iteration_timing` ends in
`device_type == "cuda"`), so off cuda its `Iteration(...)` line carries no
elapsed time. Timing in the worker also keeps every rank, where the server log
has only the one engine process.
"""

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import IterationDetails

logger = init_logger(__name__)


class StepTraceWriter:
    """One JSON row per engine step, in `<dir>/step_trace.rank<N>.<pid>.jsonl`.

    The pid separates a repeated case's server starts; the rank keys the trace.
    """

    def __init__(self, directory: str, rank: int) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        # Buffered, not line-buffered: a serve case is ~1e5 steps and the
        # write sits on the decode path this measures. A kill loses the tail.
        self._file = (path / f"step_trace.rank{rank}.{os.getpid()}.jsonl").open("a")
        self._index = 0
        self._warned = False

    def record(self, details: "IterationDetails | None", step_ms: float) -> None:
        if details is None:
            # The scheduler fills iteration_details only for
            # --enable-logging-iteration-details.
            if not self._warned:
                self._warned = True
                logger.warning(
                    "SPYRE_STEP_TRACE_DIR is set but the engine describes no iteration; "
                    "serve with --enable-logging-iteration-details to record a step trace."
                )
            return
        row = {
            "index": self._index,
            "kind": "ttft" if details.num_ctx_requests else "itl",
            "step_ms": round(step_ms, 3),
            "ctx_requests": details.num_ctx_requests,
            "ctx_tokens": details.num_ctx_tokens,
            "gen_requests": details.num_generation_requests,
            "gen_tokens": details.num_generation_tokens,
        }
        self._index += 1
        self._file.write(json.dumps(row) + "\n")

    def close(self) -> None:
        self._file.close()

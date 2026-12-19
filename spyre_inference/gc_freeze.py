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

"""Early GC heap freezes during engine start (SPYRE_EARLY_GC_FREEZE)."""

import gc
import time

from vllm.logger import init_logger

from spyre_inference import envs

logger = init_logger(__name__)


def freeze_early(where: str) -> None:
    """Collect, then freeze the heap, so later collections skip the objects alive now.

    The worker freezes with vLLM's ``freeze_gc_heap`` only after warm-up. Until then every
    full collection rescans the whole static heap: modules, the model, the compiled graphs.
    """
    if not envs.SPYRE_EARLY_GC_FREEZE:
        return
    start = time.perf_counter()
    gc.collect()
    gc.freeze()
    logger.info(
        "Early GC freeze %s: %d objects frozen in %.2fs.",
        where,
        gc.get_freeze_count(),
        time.perf_counter() - start,
    )


def unfreeze_before_final_freeze() -> None:
    """Undo the early freezes, so the final freeze also collects what died since."""
    if envs.SPYRE_EARLY_GC_FREEZE:
        gc.unfreeze()

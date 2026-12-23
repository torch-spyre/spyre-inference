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

"""MRV2: Spyre bucket padding via ModelCudaGraphManager.dispatch
(vllm/v1/worker/gpu/cudagraph_utils.py).

Spyre has no cudagraph capture, so dispatch() only picks the padded bucket
size and always reports CUDAGraphMode.NONE.

Warmup dummies never reach dispatch(): MRV2 runs them with is_profile=True,
which skips it, so warmup.plan() picks bucket sizes itself through bucket().
Padding is therefore not gated on warmup having run.
"""

from typing import TYPE_CHECKING

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
)

from spyre_inference import envs
from spyre_inference.v1.worker.spyre_shape_bucketer import (
    SpyreShapeBucketer,
    encoder_body_for_batch,
    encoder_shape_tables,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2


class SpyreBucketManager(ModelCudaGraphManager):
    """MRV2: ModelCudaGraphManager, replacing capture/dispatch with bucket padding."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        decode_query_len: int,
        lora_capture_cases: list[int] | None = None,
    ) -> None:
        super().__init__(
            vllm_config,
            device,
            CUDAGraphMode.NONE,
            vllm_config.get_decode_cudagraph_query_lens(decode_query_len),
            lora_capture_cases=lora_capture_cases,
        )
        self.shape_bucketer = SpyreShapeBucketer.for_config(vllm_config)
        self._encoder_tables = None
        if (
            vllm_config.model_config.runner_type == "pooling"
            and self.shape_bucketer is not None
            and envs.SPYRE_ENCODER_SMALL_BODIES
        ):
            tables = encoder_shape_tables(vllm_config)
            # A user-set compile_sizes may leave a body unwarmed.
            warmed = all(self.bucket(body) == body for body in tables.budgets)
            self._encoder_tables = tables if tables.by_rectangle and warmed else None
        # (num_reqs, num_tokens, max_query_len) of the scheduled step, from note_step.
        self._step: tuple[int, int, int] | None = None

    @classmethod
    def from_runner(cls, runner: "SpyreModelRunnerV2") -> "SpyreBucketManager":
        """Build the bucket manager from an already-initialized runner."""
        return cls(
            runner.vllm_config,
            runner.device,
            runner.decode_query_len,
            lora_capture_cases=runner.lora_capture_cases,
        )

    def bucket(self, num_tokens: int) -> int:
        """Pad up to the next ``compile_sizes`` bucket; 0 stays 0 ("nothing to run")."""
        if self.shape_bucketer is None or num_tokens <= 0:
            return num_tokens
        return self.shape_bucketer.find_bucket(num_tokens) or num_tokens

    def note_step(self, scheduler_output: "SchedulerOutput") -> None:
        """Pooling steps reach dispatch() without max_query_len, so the runner passes it."""
        lens = scheduler_output.num_scheduled_tokens
        if self._encoder_tables is not None and lens:
            num_tokens = scheduler_output.total_num_scheduled_tokens
            self._step = (len(lens), num_tokens, max(lens.values()))

    def _pad(self, num_reqs: int, num_tokens: int) -> int:
        tables = self._encoder_tables
        if tables is None or num_tokens <= 0:
            return self.bucket(num_tokens)
        step = self._step
        if step is None or step[:2] != (num_reqs, num_tokens):
            return tables.budgets[-1]
        return encoder_body_for_batch(tables, num_reqs, num_tokens, step[2])

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        if num_ubatches != 1:
            raise NotImplementedError("Spyre has no DBO microbatching")
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=self._pad(num_reqs, num_tokens),
            num_reqs=num_reqs,
            num_active_loras=self._resolve_effective_loras(num_active_loras),
        )

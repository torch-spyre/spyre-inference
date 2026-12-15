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

# SPDX-License-Identifier: Apache-2.0

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.sched.scheduler import Scheduler

from spyre_inference import envs
from spyre_inference.v1.core.vision_slices import SpyreVisionSliceConnector
from spyre_inference.v1.worker.spyre_shape_bucketer import encoder_pack, encoder_shape_tables


class TorchSpyreScheduler(Scheduler):
    """V1 scheduler that caps how many sequences may prefill in one batch.

    Prefill attention runs one kernel per sequence, padding each to its own query bucket, so
    the short leftover chunk upstream uses to top up a batch costs a full-width
    prefill however few tokens it carries.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Pooling runners never decode, so there is no leftover chunk to avoid and
        # serialising their prefills only gives up batching.
        self.max_num_partial_prefills = (
            0
            if self.vllm_config.model_config.runner_type == "pooling"
            else envs.SPYRE_MAX_NUM_PARTIAL_PREFILLS
        )
        # Bin-packing admission (SPYRE_ENCODER_BINPACK): the rectangles a step may pack into.
        self._pack_rectangles: list[tuple[int, int]] = []
        import os  # EXPERIMENT ONLY: T16 admission ablation, remove before review

        if (
            self.vllm_config.model_config.runner_type == "pooling"
            and envs.SPYRE_ENCODER_BINPACK
            and os.getenv("T16_NO_ADMIT") != "1"
        ):
            tables = encoder_shape_tables(self.vllm_config)
            self._pack_rectangles = [r for r in tables.rectangles if r[1] > 1]
        # Upstream builds the connector before it has a scheduler to hand it.
        if isinstance(self.ec_connector, SpyreVisionSliceConnector):
            self.ec_connector.bind_scheduler(self)

    def reset_encoder_cache(self) -> None:
        super().reset_encoder_cache()
        # Upstream doesn't tell the connector, whose passes ran on the old weights. vLLM main
        # calls ec_connector.reset() here itself (not in v0.34); drop this at that bump.
        if isinstance(self.ec_connector, SpyreVisionSliceConnector):
            self.ec_connector.reset()

    def _packed_admission_cap(self) -> int | None:
        """How many waiting requests, oldest first, still bin-pack into one rectangle.

        Upstream admits by token budget alone, so a step can hold five 400-token requests:
        2048 tokens, but no four 512-row lanes hold them, and the step would fall to the
        ragged groups. Stopping at the first request that breaks the packing keeps every
        step on the packed rectangle. Only for a fresh FCFS step: running requests
        (chunked prefills) and other orderings keep upstream's admission.
        """
        if (
            not self._pack_rectangles
            or self.running
            or not isinstance(self.waiting, FCFSRequestQueue)
        ):
            return None
        lens: list[int] = []
        for request in self.waiting:
            if len(lens) >= self.max_num_active_reqs:
                break
            lens.append(request.num_prompt_tokens - request.num_computed_tokens)
            if len(lens) > 1 and encoder_pack(lens, self._pack_rectangles) is None:
                return len(lens) - 1
        return None

    def schedule(self, *args, **kwargs) -> SchedulerOutput:
        cap = self._packed_admission_cap()
        if cap is not None:
            max_num_active_reqs = self.max_num_active_reqs
            self.max_num_active_reqs = min(max_num_active_reqs, cap)
            try:
                return super().schedule(*args, **kwargs)
            finally:
                self.max_num_active_reqs = max_num_active_reqs
        if self.max_num_partial_prefills <= 0:
            return super().schedule(*args, **kwargs)

        prefilling = sum(
            request.num_computed_tokens < request.num_prompt_tokens for request in self.running
        )
        free_slots = max(self.max_num_partial_prefills - prefilling, 0)
        # The waiting loop re-reads this every iteration and appends one request per
        # admission, so a lowered cap stops it after `free_slots` of them while still
        # letting it skip candidates. Steps that preempt skip the loop entirely.
        # Lower the admission cap, not max_num_running_reqs: since 0.31 the loop gates
        # on max_num_active_reqs, and max_num_running_reqs is the runner slot count
        # that `assert len(self.running) <= ...` checks after the loop.
        max_num_active_reqs = self.max_num_active_reqs
        self.max_num_active_reqs = min(
            max_num_active_reqs,
            len(self.running) + self.num_waiting_for_streaming_input + free_slots,
        )
        try:
            return super().schedule(*args, **kwargs)
        finally:
            self.max_num_active_reqs = max_num_active_reqs

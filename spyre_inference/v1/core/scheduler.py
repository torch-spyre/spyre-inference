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
from vllm.v1.core.sched.scheduler import Scheduler

from spyre_inference import envs
from spyre_inference.v1.core.vision_slices import SpyreVisionSliceConnector
from spyre_inference.v1.worker.spyre_shape_bucketer import (
    encoder_bodies,
    encoder_tile_rows,
)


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
        # Upstream builds the connector before it has a scheduler to hand it.
        if isinstance(self.ec_connector, SpyreVisionSliceConnector):
            self.ec_connector.bind_scheduler(self)
        # Every pooling request starts on a tile boundary of its step's body, so a step needs
        # more rows than tokens; these are the bodies it pads to (none outside pooling).
        self.encoder_bodies = (
            encoder_bodies(self.vllm_config)
            if self.vllm_config.model_config.runner_type == "pooling"
            else ()
        )

    def reset_encoder_cache(self) -> None:
        super().reset_encoder_cache()
        # Upstream doesn't tell the connector, whose passes ran on the old weights. vLLM main
        # calls ec_connector.reset() here itself (not in v0.34); drop this at that bump.
        if isinstance(self.ec_connector, SpyreVisionSliceConnector):
            self.ec_connector.reset()

    def schedule(self, *args, **kwargs) -> SchedulerOutput:
        if self.encoder_bodies:
            return self._schedule_on_tiles(*args, **kwargs)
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

    def _schedule_on_tiles(self, *args, **kwargs) -> SchedulerOutput:
        """Admit the head of the waiting queue only as far as its requests, each rounded up to
        whole tiles, fit the body their token count pads to.

        Upstream counts tokens, which a tile-aligned body exceeds by up to a tile less a row
        per request, and the runner picks the body by tokens. The admission loop takes the
        queue in this order, so capping how many it may admit bounds the rows; requests
        already running hold no rows, since a pooling request is scheduled whole.
        """
        tokens = rows = admit = 0
        for request in self.waiting:
            n = request.num_tokens - request.num_computed_tokens
            tokens += n
            rows += encoder_tile_rows([n])
            body = next((b for b in self.encoder_bodies if b >= tokens), None)
            if body is None or rows > body:
                break
            admit += 1
        max_num_active_reqs = self.max_num_active_reqs
        num_running = len(self.running) + self.num_waiting_for_streaming_input
        self.max_num_active_reqs = min(max_num_active_reqs, num_running + max(admit, 1))
        try:
            return super().schedule(*args, **kwargs)
        finally:
            self.max_num_active_reqs = max_num_active_reqs

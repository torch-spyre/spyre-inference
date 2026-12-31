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

"""MRV2: Spyre model runner (vllm/v1/worker/gpu/model_runner.py:GPUModelRunner).

A thin coordinator: every method here delegates to the component module
that owns the concern.
"""

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.tasks import SupportedTask
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

from spyre_inference.v1.attention.backends.spyre_attn import (
    SpyrePagedKVCache,
    allocate_staging_buffers,
)
from spyre_inference.v1.sample import device_greedy, device_random, device_verify
from spyre_inference.v1.spec_decode.config import validate_dflash_config
from spyre_inference.v1.worker.model_load import rewarm_after_reload
from spyre_inference.v1.worker.spyre import bucketing, kv_cache, load, warmup
from spyre_inference.v1.worker.spyre.model_wrapper import unwrap_model
from spyre_inference.v1.worker.spyre.pool import output as pool_output
from spyre_inference.v1.worker.spyre.pool.pooling_runner import SpyrePoolingRunner
from spyre_inference.v1.worker.spyre.spec_decode import SpyreDFlashSpeculator

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch


class SpyreModelRunnerV2(GPUModelRunner):
    """MRV2: vllm/v1/worker/gpu/model_runner.py:GPUModelRunner, on device=cpu."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        validate_dflash_config(vllm_config)
        super().__init__(vllm_config, torch.device("cpu"))
        self.spyre_device = device
        if isinstance(self.speculator, DFlashSpeculator):
            self.speculator = SpyreDFlashSpeculator(vllm_config, self.device, device)
        # Filled by initialize_kv_cache; warmup records the attention kernels against them.
        self.spyre_kv_caches: dict[str, SpyrePagedKVCache] = {}
        # Set by load_model.
        self.pooling_on_spyre = False
        # Set by warmup, once the device draw has compiled at every row width.
        self.device_random_ready = False
        # Armed at the end of warmup, so the dummy sampler still sees [B, V] logits.
        self.device_greedy_ready = False
        # Same arming: the spec-decode verify reductions the dummy sampler skips.
        self.device_reductions_ready = False
        self.device_residual_ready = False

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        load.load_and_wrap(self, *args, **kwargs)

    def get_model(self) -> nn.Module:
        model = unwrap_model(self.model)
        assert isinstance(model, nn.Module), type(model)
        return model

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
        kv_cache_allocation_context: AbstractContextManager | None = None,
        extensible: bool = False,
    ) -> None:
        if extensible:
            # VllmConfig only enables it on CUDA/ROCm.
            raise NotImplementedError("Spyre does not support an extensible KV cache.")
        kv_cache.init(
            self,
            kv_cache_config,
            is_profiling=is_profiling,
            kv_cache_allocation_context=kv_cache_allocation_context,
        )
        self.cudagraph_manager = bucketing.SpyreBucketManager.from_runner(self)

    def reload_weights(self, *args: Any, **kwargs: Any) -> None:
        super().reload_weights(*args, **kwargs)
        rewarm_after_reload(self)

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        # Upstream asks PoolingRunner about self.model, the wrapper, which fails
        # is_vllm_model (its __init__ takes no vllm_config), so it reports no pooling.
        tasks = super().get_supported_tasks()
        if self.is_pooling_model:
            tasks += tuple(SpyrePoolingRunner.get_supported_tasks(self.model))
        return tasks

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        # Upstream copies over self.kv_caches, which kv_cache.py leaves empty, so a
        # copy would be dropped and the request would read the shared block's tail.
        if scheduler_output.kv_cache_block_copies:
            raise NotImplementedError(
                "Prefix-cache copy-on-write block copies are not supported on the Spyre "
                "V2 runner (#1240)."
            )
        super().update_requests(scheduler_output)

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: "InputBatch",
        grammar_output: "GrammarOutput | None",
    ):
        if device_greedy.eligible(self, input_batch, grammar_output):
            return device_greedy.sample(self, hidden_states, input_batch)
        # The plain decode draw; a spec-decode engine never takes it (the gate
        # refuses a speculator), so the verify path below serves all its steps.
        if device_random.eligible(self, input_batch, grammar_output):
            return device_random.sample_batch(self, hidden_states, input_batch)
        # The spec-decode counterpart: greedy never serves a verify step. The
        # gate is evaluated once, as a named reason, so a per-step refusal is
        # logged instead of silent.
        reason = device_verify.refusal_reason(self, input_batch, grammar_output)
        if reason is None:
            return device_verify.sample(self, hidden_states, input_batch)
        device_verify.note_refusal(reason)
        return super().sample(hidden_states, input_batch, grammar_output)

    def pool(self) -> ModelRunnerOutput | None:
        return pool_output.pool_sync(self)

    def warming_up_model(self) -> None:
        warmup.run(self)

    def profile_run(self, randomize_inputs: bool = False) -> None:
        # No forward: the first forward is the trace, and without KV pages it traces no KV
        # write. Allocated here, the staging buffers count towards the measured memory.
        allocate_staging_buffers(self.compilation_config.static_forward_context, self.spyre_device)

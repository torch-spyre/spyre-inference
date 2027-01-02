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

"""Shared helpers for the device sampling paths."""

from collections.abc import Callable
from typing import Any, cast

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


def pack_status(
    fill: Callable[[torch.Tensor], None],
    rows: int,
    width: int,
    warning: str,
    *,
    log: Any = None,
) -> torch.Tensor:
    """This rank's ``[rows + 1, width]`` float64 message: ``fill`` writes the rows,
    then a status row, 1 when ``fill`` ran. Never raises, so every rank reaches the
    gather even when its device op fails."""
    packed = torch.zeros(rows + 1, width, dtype=torch.float64)
    try:
        fill(packed)
        packed[rows, 0] = 1.0
    except Exception:
        (log or logger).warning(warning, exc_info=True)
    return packed


def check_status(stacked: torch.Tensor, rows: int, message: str) -> None:
    """Raise unless every rank's packed status row reports success."""
    if not bool((stacked[:, rows, 0] == 1.0).all()):
        raise RuntimeError(message)


def all_gather_host(
    tensor: torch.Tensor, world_size: int, group: Any, dist_module: Any
) -> list[torch.Tensor]:
    """Gather ``tensor`` from every TP rank into one host list."""
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist_module.all_gather(gathered, tensor, group=group)
    return gathered


def tp_all_ok(
    ok: bool,
    tp_size: int,
    *,
    dist_module: Any = None,
    get_tp_group_fn: Callable[[], Any] | None = None,
) -> bool:
    """Agree a rank-local precondition over the TP group so no rank enters a
    collective alone (MIN all-reduce)."""
    if tp_size <= 1:
        return ok
    if dist_module is None:
        import torch.distributed as dist

        dist_module = dist
    if get_tp_group_fn is None:
        from vllm.distributed import get_tp_group

        get_tp_group_fn = get_tp_group

    tp = get_tp_group_fn()
    flag = torch.tensor([1.0 if ok else 0.0])
    dist = cast(Any, dist_module)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    return float(flag) >= 1.0


def shard_span(lm_head: Any, org_vocab_size: int) -> tuple[int, int]:
    """This rank's ``(global start, real column count)`` in the vocab shard."""
    shard = lm_head.shard_indices
    start = shard.org_vocab_start_index
    end = min(shard.org_vocab_end_index, org_vocab_size)
    return start, max(0, end - start)


def common_step_refusal(
    runner: Any,
    input_batch: Any,
    grammar_output: Any,
    *,
    tp_min_rows: int,
    forbid_speculator: bool = False,
    check_pp: bool = False,
    check_masked: bool = False,
    include_logprobs: bool = True,
) -> str | None:
    """The step-level refusals shared by the device sampling paths, or None.

    ``forbid_speculator`` is for the plain decode paths; verify handles its own
    speculator requirement before calling this. ``check_pp`` and ``check_masked``
    keep each path's existing eligibility exactly.
    """
    parallel = runner.vllm_config.parallel_config
    if check_pp and parallel.pipeline_parallel_size > 1:
        return "pipeline parallelism"
    if forbid_speculator and runner.speculator is not None:
        return "a speculator"
    if check_masked and getattr(runner, "masked_token_ids", None) is not None:
        return "masked token ids"
    if runner.batch_sharder is not None:
        return "a batch sharder"
    if grammar_output is not None:
        return "grammar output"
    if input_batch.has_structured_output_reqs:
        return "structured-output requests"
    if parallel.tensor_parallel_size > 1 and input_batch.num_reqs < tp_min_rows:
        return f"fewer rows than TP needs ({input_batch.num_reqs} < {tp_min_rows})"
    sampler = runner.sampler
    if sampler is None:
        return "no sampler"
    if getattr(sampler, "trace_replay_state", None) is not None:
        return "trace replay"
    if getattr(sampler, "return_sampling_mask", True):
        return "a requested sampling mask"
    if getattr(sampler, "compute_nans", True):
        return "a requested NaN count"
    if include_logprobs and sampler.get_logprobs_dims(input_batch.idx_mapping_np) is not None:
        return "requested logprobs"
    return None


def make_sampler_output(
    runner: Any,
    input_batch: Any,
    sampled_token_ids: torch.Tensor,
    num_sampled: torch.Tensor | None = None,
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    """Build the ``SamplerOutput`` and counts ``GPUModelRunner.sample`` returns."""
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    if num_sampled is None:
        num_sampled = input_batch.seq_lens.new_ones(input_batch.num_reqs)
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num_sampled,
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        runner.req_states.prefill_len.gpu,
    )
    output = SamplerOutput(
        sampled_token_ids=sampled_token_ids,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return output, num_sampled, num_rejected

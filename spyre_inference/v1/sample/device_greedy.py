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

"""Greedy sampling on the Spyre card, for the MRV2 runner.

``torch.argmax(logits, dim=-1)`` over the fp16 ``[B, V]`` logits, then only the
``[B]`` token ids are copied to the host. Needs torch-spyre #5901 (device argmax
matching CPU ``torch.argmax``: lowest index on a tie, NaN's index when a row has
NaN) and #6848 (the host copy of the small index tensor).

With tensor parallel each card holds a vocab shard: it takes the max over its own
columns, and only the ``[B]`` values and ids cross cards, gathered on the host, where
``combine_shards`` picks the winner as ``torch.argmax`` over the full vocab would.
A single-row step keeps the host path there (``TP_MIN_ROWS``).

A step takes this path only when every request is greedy and nothing else reads or
edits the logits: penalties, logit bias, bad words, logprobs, structured output,
speculative decoding and pipeline parallel all keep the host ``Sampler``.
Top-k, top-p and min-p never remove the argmax, so they do not block it.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.logger import init_logger

if TYPE_CHECKING:
    from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2

logger = init_logger(__name__)

_active: ContextVar[bool] = ContextVar("spyre_device_greedy", default=False)

# With tensor parallel the shard maxima meet in a host all_gather, a CPU sync point between
# the ranks on every step. At one row that costs more than the full-logits gather it
# replaces (granite-3.3-8b, TP2: 2.3 ms per step slower), so such steps keep the host path.
TP_MIN_ROWS = 2


def sampling_active() -> bool:
    return _active.get()


@contextmanager
def activated() -> Generator[None]:
    token = _active.set(True)
    try:
        yield
    finally:
        _active.reset(token)


def warm_and_check(
    compute_logits: Callable[[torch.Tensor], torch.Tensor], hidden_states: torch.Tensor
) -> bool:
    """Compile the device argmax for one row width and check it against the host path.

    Runs on random rows shaped like ``hidden_states``: the dummy batch repeats one token,
    so its rows share one argmax and a mixed-up or dropped row would not show.

    False keeps the host sampler: the logits processor returned full logits (soft-cap,
    a non-positive scale), the device op raised (a torch-spyre without #5901 or
    #6848), or the ids differ from the host argmax. With tensor parallel the ranks
    agree on the answer: one rank on the device path and another on the host would
    wait on different collectives.
    """
    return agree_across_tp(_check(compute_logits, hidden_states))


def agree_across_tp(ok: bool) -> bool:
    """True only when every tensor-parallel rank says True."""
    if not torch.distributed.is_initialized():
        return ok
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    if tp.world_size == 1:
        return ok
    flag = torch.tensor([int(ok)])
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=tp.cpu_group)
    return bool(flag.item())


def _check(
    compute_logits: Callable[[torch.Tensor], torch.Tensor], hidden_states: torch.Tensor
) -> bool:
    try:
        hidden_states = torch.randn_like(hidden_states)
        with activated():
            ids = compute_logits(hidden_states)
        if not isinstance(ids, torch.Tensor) or ids.ndim != 1:
            logger.info("Device greedy sampling is not available for this model's logits.")
            return False
        expected = compute_logits(hidden_states).float().argmax(dim=-1)
        if torch.equal(ids.cpu().to(torch.int64), expected.to(torch.int64)):
            return True
        logger.warning(
            "Device greedy sampling disabled: the device argmax differs from the host "
            "argmax at %d rows.",
            hidden_states.shape[0],
        )
    except Exception:
        logger.warning(
            "Device greedy sampling disabled: the device argmax failed in warmup.",
            exc_info=True,
        )
    return False


def eligible(runner: "SpyreModelRunnerV2", input_batch: Any, grammar_output: Any) -> bool:
    """True when every request in the step can take ``argmax`` on the card.

    Fails closed: a sampler without the attributes read here keeps the host path.
    """
    if not runner.device_greedy_ready or input_batch.num_reqs == 0:
        return False
    parallel = runner.vllm_config.parallel_config
    if (
        parallel.pipeline_parallel_size > 1
        or runner.speculator is not None
        or runner.batch_sharder is not None
        or grammar_output is not None
        or input_batch.has_structured_output_reqs
        # Same count on every rank, so the ranks agree on the path.
        or (parallel.tensor_parallel_size > 1 and input_batch.num_reqs < TP_MIN_ROWS)
    ):
        return False
    sampler = runner.sampler
    # Trace replay overwrites the sampled ids, a sampling mask and the NaN count are
    # computed from the full logits: none of them exist on this path.
    if (
        getattr(sampler, "trace_replay_state", None) is not None
        or getattr(sampler, "return_sampling_mask", True)
        or getattr(sampler, "compute_nans", True)
    ):
        return False
    idx = input_batch.idx_mapping_np
    needs_processing = getattr(sampler, "needs_logits_processing", None)
    if (
        needs_processing is None
        or np.any(needs_processing[idx])
        or sampler.get_logprobs_dims(idx) is not None
    ):
        return False
    return bool(np.all(sampler.sampling_states.temperature.np[idx] == 0.0))


def sample(
    runner: "SpyreModelRunnerV2", hidden_states: torch.Tensor, input_batch: Any
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    """The ``(sampler_output, num_sampled, num_rejected)`` that ``GPUModelRunner.sample``
    returns, with the ids chosen on the card. Imported here: the MRV2 modules need the
    Triton gate, and this module is also imported by ``SpyreLogitsProcessor``."""
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    with activated():
        token_ids = runner.model_state.compute_sample_logits(
            hidden_states[input_batch.logits_indices]
        )
    # The same call Sampler.__call__ makes: a request still in chunked prefill samples nothing.
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        input_batch.seq_lens.new_ones(input_batch.num_reqs),
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        runner.req_states.prefill_len.gpu,
    )
    output = SamplerOutput(
        sampled_token_ids=token_ids.to(torch.int64).reshape(-1, 1),
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return output, num_sampled, num_rejected


def greedy_token_ids(logits: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """``[B, V_padded]`` logits to ``[B]`` ids, over the real columns only: the lm_head
    pad columns are logit 0 and could win. Upstream drops them the same way."""
    return torch.argmax(logits[:, :vocab_size], dim=-1)


def shard_max(logits: torch.Tensor, num_real: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's max over a vocab shard's real columns and its index in the shard.

    ``torch.max`` returns the first maximal index, as ``torch.argmax`` does.
    """
    values, ids = torch.max(logits[:, :num_real], dim=-1)
    return values, ids


def pack_shard(
    local: Callable[[], tuple[torch.Tensor, torch.Tensor]], start: int, rows: int
) -> torch.Tensor:
    """This rank's ``[rows + 1, 2]`` float64 message: each row's max value and global id,
    then a status row, 1 when ``local`` ran. Never raises, so every rank reaches the
    gather even when its device op fails. float64 holds fp16 values and ids exactly."""
    packed = torch.zeros(rows + 1, 2, dtype=torch.float64)
    try:
        values, ids = local()
        packed[:rows, 0] = values.to(torch.float64)
        packed[:rows, 1] = ids.to(torch.float64) + start
        packed[rows, 0] = 1.0
    except Exception:
        logger.warning("The device argmax failed on this tensor-parallel rank.", exc_info=True)
    return packed


def combine_shards(gathered: list[torch.Tensor], rows: int) -> torch.Tensor:
    """``[rows]`` global ids from every rank's ``pack_shard``, as ``torch.argmax`` picks over
    the concatenated shards: the first NaN when a row has one, else the first maximum.
    Shards cover increasing id ranges, so "first" is the lowest global id."""
    stacked = torch.stack(gathered)
    if not bool((stacked[:, rows, 0] == 1.0).all()):
        raise RuntimeError("The device argmax failed on a tensor-parallel rank.")
    values, ids = stacked[:, :rows, 0], stacked[:, :rows, 1].to(torch.int64)
    nan = values.isnan()
    finite = values.masked_fill(nan, float("-inf"))
    wins = torch.where(nan.any(dim=0), nan, finite == finite.amax(dim=0))
    return torch.where(wins, ids, torch.iinfo(torch.int64).max).amin(dim=0)

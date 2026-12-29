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

``torch.argmax`` over the fp16 ``[B, V]`` logits on the card, then only the ``[B]``
token ids are copied to the host. Needs torch-spyre #5901 (device argmax matching CPU
``torch.argmax``: lowest index on a tie, NaN's index when a row has NaN) and #6848 (the
host copy of the small index tensor); the pinned torch-spyre has both.

With tensor parallel each card takes the argmax over its own vocab shard, and only each
row's value and id cross cards, gathered on the host, where ``combine_shards`` picks the
winner as ``torch.argmax`` over the full vocab would. A single-row step keeps the host
path there (``TP_MIN_ROWS``).

Which models take this path is fixed at load by ``model_supported``; which steps take it,
by ``eligible``: every request greedy, and nothing else reading or editing the logits.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.logger import init_logger

if TYPE_CHECKING:
    from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2
    from spyre_inference.v1.worker.spyre.model_wrapper import _SpyreModelWrapper

logger = init_logger(__name__)

# The shard maxima meet in a host all_gather, a CPU sync point between the ranks on every
# step; with one row that costs more than the full-logits gather it replaces.
TP_MIN_ROWS = 2

# Causal LMs whose ``compute_logits`` is exactly ``self.logits_processor(self.lm_head, h)``.
# The device path calls that processor directly, so a model that does anything else in
# ``compute_logits`` must not be listed. Checked against vLLM 0.35. A subclass of a listed
# class (every Spyre adapter of one) qualifies through ``model_supported`` while it
# inherits ``compute_logits`` unchanged, so it needs no entry of its own.
# Qwen2ForCausalLM dropped: vLLM 0.35 removed the native class (Qwen2 resolves to the
# Transformers backend), so nothing can be loaded under that name. LlamaForCausalLM stays
# for the NATIVE_LLAMA A/B leg, which loads the native class; the default path builds
# TransformersForCausalLM instead.
PLAIN_COMPUTE_LOGITS = frozenset(
    {
        "Gemma3ForCausalLM",
        "GptOssForCausalLM",
        "GraniteForCausalLM",
        "GraniteMoeForCausalLM",
        "GraniteMoeHybridForCausalLM",
        "GraniteMoeSharedForCausalLM",
        "LlamaForCausalLM",
        "MistralForCausalLM",
        "MixtralForCausalLM",
        "Qwen3ForCausalLM",
        "SpyreGemma4ForCausalLM",
    }
)


# Multimodal wrappers whose ``compute_logits`` is their ``language_model``'s, then a fill of
# the generation config's ``suppress_tokens`` with -inf (vLLM 0.35's
# Gemma4ForConditionalGeneration; the Spyre subclass does not override it). The device path
# goes to the language model and keeps those ids from winning.
DELEGATING_COMPUTE_LOGITS = frozenset({"SpyreGemma4ForConditionalGeneration"})


def logits_owner(model: Any) -> tuple[Any, tuple[int, ...]]:
    """The module whose ``logits_processor(lm_head, h)`` is ``model.compute_logits``, and the
    token ids ``model`` suppresses after it: ``model`` itself and none, unless it is a
    listed multimodal wrapper."""
    if type(model).__name__ in DELEGATING_COMPUTE_LOGITS:
        suppressed = getattr(model, "_suppress_token_ids", None) or ()
        return getattr(model, "language_model", None), tuple(int(i) for i in suppressed)
    return model, ()


def model_supported(model: Any) -> bool:
    """Whether ``model``'s greedy ids can come from the card: a listed architecture, a
    subclass that keeps its ``compute_logits``, or a listed wrapper of one, whose logits
    processor keeps the argmax exact (``SpyreLogitsProcessor.greedy_supported``)."""
    from spyre_inference.custom_ops.logits_processor import SpyreLogitsProcessor

    owner, _ = logits_owner(model)
    cls = type(owner)
    listed = next((c for c in cls.__mro__ if c.__name__ in PLAIN_COMPUTE_LOGITS), None)
    processor = getattr(owner, "logits_processor", None)
    return (
        listed is not None
        and getattr(cls, "compute_logits", None) is getattr(listed, "compute_logits", None)
        and getattr(owner, "lm_head", None) is not None
        and isinstance(processor, SpyreLogitsProcessor)
        and processor.greedy_supported()
    )


def eligible(runner: "SpyreModelRunnerV2", input_batch: Any, grammar_output: Any) -> bool:
    """True when every request in the step can take ``argmax`` on the card.

    Fails closed: a sampler without the attributes read here keeps the host path.
    """
    if not runner.device_greedy_ready or input_batch.num_reqs == 0:
        return False
    parallel = runner.vllm_config.parallel_config
    if (
        runner.speculator is not None
        or runner.batch_sharder is not None
        or grammar_output is not None
        or input_batch.has_structured_output_reqs
        # Same count on every rank, so the ranks agree on the path.
        or (parallel.tensor_parallel_size > 1 and input_batch.num_reqs < TP_MIN_ROWS)
    ):
        return False
    sampler = runner.sampler
    if sampler is None:
        return False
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

    model = cast("_SpyreModelWrapper", runner.model)
    token_ids = model.compute_greedy_ids(hidden_states[input_batch.logits_indices])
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

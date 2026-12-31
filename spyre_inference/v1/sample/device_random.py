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

"""Random sampling on the Spyre card.

``argmax(masked_logits / T + gumbel)``. The noise is ``-log(-log1p(-U))`` with ``U`` from
torch-spyre's stateless Threefry generator (``stateless_uniform``, torch-spyre #6916 and
#7233), keyed per row by the request's seed and the position of the token being sampled.
A row is the same whatever else is in the batch.

With tensor parallel each card draws over its own vocab shard, with noise from its own key
(``key_offsets``), and only each row's max score and id cross cards, gathered on the host
where ``device_greedy.combine_shards`` picks the winner. Gumbel-max needs independent noise
per column, not the same noise as one card would draw, so a seed gives different tokens at
different TP sizes but is reproducible at a fixed one.

Only the ``[B]`` token ids are copied back. The draw needs the fp16 upcast (#5856). Its
token is not the host Gumbel kernel's token for the same seed.

A batch of temperature-only rows takes this path, and a greedy row (temperature 0) in it
skips the divide and the noise, so its token is the argmax. An all-greedy batch takes
``device_greedy`` first. Top-k, top-p, min-p, penalties, bad words, logit bias, logprobs,
structured outputs and speculative decoding stay on the host path.

A request with an explicit seed also stays on the host, as upstream's fused samplers do
(``any_explicit_seed``): the device draw is not the host Gumbel kernel's draw, so a seeded
request would otherwise change tokens with the other requests in its batch. Unseeded
requests, which MRV2 gives a random seed when it adds them, draw here.
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.logger import init_logger

if TYPE_CHECKING:
    from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2

from spyre_inference.v1.sample import device_greedy
from spyre_inference.v1.sample.device_greedy import TP_MIN_ROWS

logger = init_logger(__name__)

# One compiled graph per kernel function (the whole-vocab draw, the shard draw).
_compiled: dict[Callable[..., Any], Callable[..., Any]] = {}
# The last temperature vector sent to the card: (rows, device, bytes) -> device tensor.
# A request's temperature does not change, so it only differs when the batch does.
_temperature_cache: tuple[tuple[int, torch.device, bytes], torch.Tensor] | None = None


def key_offsets(positions: Sequence[int], tp: int = 1, rank: int = 0) -> list[int]:
    """The Threefry offsets of one rank's rows: ``position * tp + rank``.

    The draws of one step need distinct offsets or seeds (a narrower draw is a prefix of
    a wider one), so each rank folds itself in. At ``tp=1`` this is the position."""
    return [int(p) * tp + rank for p in positions]


def row_keys(
    seeds: Sequence[int], positions: Sequence[int], tp: int = 1, rank: int = 0
) -> torch.Tensor:
    """Host Threefry keys for ``stateless_uniform``, one row per request.

    The seed is the request's seed and the offset is the position of the token
    being sampled, so a row's noise depends on neither its batch position nor the
    batch, and each step of a request draws fresh noise. The result is an int32
    host tensor; the caller moves it to the card, and a new seed or offset does
    not recompile.
    """
    from torch_spyre.ops import stateless_rng_keys

    return stateless_rng_keys(
        seeds=[int(s) for s in seeds], offsets=key_offsets(positions, tp, rank)
    )


def eligible(runner: "SpyreModelRunnerV2", input_batch: Any, grammar_output: Any) -> bool:
    """True when every request in the step is a plain temperature draw.

    Fails closed: a sampler without the attributes read here keeps the host path.
    """
    if not getattr(runner, "device_random_ready", False) or input_batch.num_reqs == 0:
        return False
    parallel = runner.vllm_config.parallel_config
    if (
        parallel.pipeline_parallel_size > 1
        # The shard maxima meet in a host all_gather; with one row that costs more than
        # the full-logits gather it replaces. Same count on every rank.
        or (parallel.tensor_parallel_size > 1 and input_batch.num_reqs < TP_MIN_ROWS)
        or runner.speculator is not None
        or runner.batch_sharder is not None
        or grammar_output is not None
        or input_batch.has_structured_output_reqs
    ):
        return False
    sampler = runner.sampler
    if sampler is None:
        return False
    # Trace replay overwrites the sampled ids, and a sampling mask and the NaN count are
    # computed from the full logits: none of them exist on this path.
    if (
        getattr(sampler, "trace_replay_state", None) is not None
        or getattr(sampler, "return_sampling_mask", True)
        or getattr(sampler, "compute_nans", True)
    ):
        return False
    states = getattr(sampler, "sampling_states", None)
    needs_processing = getattr(sampler, "needs_logits_processing", None)
    other_processing = getattr(sampler, "may_mask_logits", None)
    if states is None or needs_processing is None or other_processing is None:
        return False
    idx = input_batch.idx_mapping_np
    # Penalties, logit bias, bad words, the thinking budget and custom processors all set
    # ``may_mask_logits``. ``needs_logits_processing`` alone cannot tell them from a
    # temperature other than 1.0, which sets it too, so a penalty at T=0.8 would pass it.
    if np.any(other_processing[idx]):
        return False
    if sampler.get_logprobs_dims(idx) is not None:
        return False
    temperature = states.temperature.np[idx]
    sampled = temperature != 0.0  # a greedy row takes the argmax inside the same draw
    if np.any(states.min_p.np[idx] != 0.0):
        return False
    # An explicitly seeded request stays on the host, so its tokens do not depend on which
    # other requests share its batch (see the module docstring).
    any_explicit_seed = getattr(states, "any_explicit_seed", None)
    if any_explicit_seed is None or any_explicit_seed(idx[sampled]):
        return False
    # Top-k and top-p stay on the host. Their device graph needs a gather along the last
    # dim (torch-spyre#4327, open): the k-th value for top-k, the sort index for top-p, and
    # ``drop_rank[:, -1] = False`` raises ``Cannot resolve target for 'index_expr'``.
    # TODO: top-k with one k for every row can slice the k-th value instead of gathering it
    # (``topk(values, k).values[:, k - 1 : k]``); top-p waits on torch-spyre/RFCs#52.
    if np.any(states.top_k.np[idx] != states.vocab_size) or np.any(states.top_p.np[idx] != 1.0):
        return False
    # Temperature is the only processing this path applies itself, so a row that needs
    # processing for any other reason differs from it (belt and braces with the check above).
    return bool(np.array_equal(needs_processing[idx], sampled & (temperature != 1.0)))


def sample_batch(
    runner: "SpyreModelRunnerV2", hidden_states: torch.Tensor, input_batch: Any
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    """The ``(sampler_output, num_sampled, num_rejected)`` that ``GPUModelRunner.sample``
    returns, with the ids drawn on the card. Imported here: the MRV2 modules need the
    Triton gate."""
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    assert runner.sampler is not None
    states = runner.sampler.sampling_states
    idx = input_batch.idx_mapping_np
    tp = runner.vllm_config.parallel_config.tensor_parallel_size
    logger.info_once("Device random sampling is drawing on the card (tensor parallel %d).", tp)
    # The wrapper pads the rows to a warmed bucket, draws on the card (at TP > 1 each rank
    # over its vocab shard) and returns the host ids of the live rows.
    token_ids = (
        cast(Any, runner.model)
        .compute_random_ids(
            hidden_states[input_batch.logits_indices],
            torch.from_numpy(states.temperature.np[idx].copy()),
            states.seeds.np[idx].tolist(),
            input_batch.positions[input_batch.logits_indices].tolist(),
        )
        .to(torch.int64)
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
        sampled_token_ids=token_ids.reshape(-1, 1),
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return output, num_sampled, num_rejected


def warm(runner: "SpyreModelRunnerV2", hidden_states: torch.Tensor) -> bool:
    """Compile the draw at this row width, on every rank in step. The result is discarded.

    False keeps the host sampler: the device draw raised, as on a torch-spyre without the
    stateless RNG (#6916, #7233). At TP > 1 a rank whose draw fails still reaches the
    gather, so every rank gets False together (``combine_shards``). The caller has checked
    ``model_supported``."""
    rows = hidden_states.shape[0]
    try:
        cast(Any, runner.model).compute_random_ids(
            hidden_states, torch.ones(rows, dtype=torch.float32), [0] * rows, [0] * rows
        )
    except Exception:
        logger.warning("Device random sampling disabled: the draw failed in warmup.", exc_info=True)
        return False
    return True


def model_supported(model: Any) -> bool:
    """Whether the draw can take ``model``'s logits from its processor directly: a
    listed architecture whose ``compute_logits`` is the processor over the lm_head (as for
    device greedy), with a processor that applies nothing but a soft-cap and a scale."""
    from spyre_inference.custom_ops.logits_processor import SpyreLogitsProcessor

    processor = getattr(model, "logits_processor", None)
    return (
        type(model).__name__ in device_greedy.PLAIN_COMPUTE_LOGITS
        and getattr(model, "lm_head", None) is not None
        and isinstance(processor, SpyreLogitsProcessor)
        and not processor.logits_as_input
    )


def _stateless_uniform(keys: torch.Tensor, cols: int) -> torch.Tensor:
    """``[rows, cols]`` float32 uniforms in (0, 1). A seam so CPU tests can stub it."""
    from torch_spyre.ops import stateless_uniform

    return stateless_uniform(keys, cols)


def padding_mask(padded_vocab: int, org_vocab_size: int, device: torch.device) -> torch.Tensor:
    """True on the lm_head pad columns. Those columns are logit 0 and would take mass."""
    mask = torch.zeros(padded_vocab, dtype=torch.bool)
    if org_vocab_size < padded_vocab:
        mask[org_vocab_size:] = True
    return mask.to(device)


def _masked_logits(
    logits: torch.Tensor, pad_mask: torch.Tensor, temperature: torch.Tensor
) -> torch.Tensor:
    """Pad columns to -inf, upcast, then divide by the temperature."""
    # Mask the pad in the logits' dtype, then upcast. An fp32 mask of a host bool
    # does not compile on current torch-spyre; fp16 does, and #5856 covers the cast.
    values = logits.masked_fill(pad_mask, float("-inf")).float()
    return values / temperature.unsqueeze(1)


# Whether the float32 argmax first rewrites every NaN as a positive one (three more passes
# over [B, V]). The scores here come from device ops, which make positive NaNs only, and
# the topk ranks those first anyway, so the pass can be skipped; off by default until
# measured on the card (torch-spyre #5901, ``spyre::argmax(nan_first=False)``).
_NAN_FIRST = True


def _argmax(scores: torch.Tensor) -> torch.Tensor:
    if _NAN_FIRST or scores.device.type != "spyre":
        return torch.argmax(scores, dim=-1)
    return torch.ops.spyre.argmax(scores, -1, False, torch.int64, nan_first=False)


def _gumbel_scores(
    logits: torch.Tensor, pad_mask: torch.Tensor, temperature: torch.Tensor, keys: torch.Tensor
) -> torch.Tensor:
    """``[B, V]`` scores whose argmax is the draw: ``logits / T`` plus Gumbel noise.

    ``keys`` are ``row_keys`` on the card; ``U`` is one value per score from the stateless
    Threefry generator. A row with ``temperature == 0`` is greedy: its divisor is 1 and its
    noise is scaled by 0. That is arithmetic on the temperature vector, with no boolean
    select, so the graph is the same for any mix of greedy and random rows.
    """
    # 1 for a sampled row, 0 for a greedy one (a temperature below 1e-12 counts as greedy).
    noisy = torch.clamp(temperature * 1e12, 0.0, 1.0)
    values = _masked_logits(logits, pad_mask, temperature + (1.0 - noisy))
    uniform = _stateless_uniform(keys, values.shape[-1])
    # -log1p(-u), not -log(u): on the device float32 log near 1 is off by about
    # 2**-24, which is 0 at the largest uniform and would make that token win.
    gumbel = -torch.log(-torch.log1p(-uniform))
    return values + gumbel * noisy.unsqueeze(1)


def gumbel_max_token_ids(
    logits: torch.Tensor,
    pad_mask: torch.Tensor,
    temperature: torch.Tensor,
    keys: torch.Tensor,
) -> torch.Tensor:
    """``[B, V]`` logits to ``[B]`` ids. ``pad_mask`` is ``[V]`` and broadcasts over rows."""
    return _argmax(_gumbel_scores(logits, pad_mask, temperature, keys))


def shard_gumbel_max(
    logits: torch.Tensor,
    pad_mask: torch.Tensor,
    temperature: torch.Tensor,
    keys: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One TP shard's ``([B] max score, [B] argmax)`` over its own columns.

    The value is NaN when the row has a NaN score, as ``combine_shards`` needs: it is
    flagged here rather than left to the card's ``amax``, which does not promise it."""
    scores = _gumbel_scores(logits, pad_mask, temperature, keys)
    ids = _argmax(scores)
    number = scores.abs() <= float("inf")  # False only for NaN
    has_nan = torch.amax((~number).to(scores.dtype), dim=-1) > 0
    top = torch.amax(torch.where(number, scores, float("-inf")), dim=-1)
    return torch.where(has_nan, float("nan"), top), ids


def sample(
    logits: torch.Tensor,
    pad_mask: torch.Tensor,
    temperature: torch.Tensor,
    keys: torch.Tensor,
    *,
    compile_kernel: bool,
) -> torch.Tensor:
    """The ``[B]`` ids of ``gumbel_max_token_ids``, with the per-row vectors moved across."""
    return _draw(gumbel_max_token_ids, logits, pad_mask, temperature, keys, compile_kernel)


def shard_sample(
    logits: torch.Tensor,
    pad_mask: torch.Tensor,
    temperature: torch.Tensor,
    keys: torch.Tensor,
    *,
    compile_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``shard_gumbel_max`` with the per-row vectors moved across as ``sample`` does."""
    return _draw(shard_gumbel_max, logits, pad_mask, temperature, keys, compile_kernel)


def _draw(
    kernel: Callable[..., Any],
    logits: torch.Tensor,
    pad_mask: torch.Tensor,
    temperature: torch.Tensor,
    keys: torch.Tensor,
    compile_kernel: bool,
) -> Any:
    """Move the per-row vectors across, then run ``kernel``.

    ``keys`` (host, from ``row_keys``) become a graph input, so a new seed or offset does
    not recompile. Warmup compiles the draw at each row width.

    Both uploads go through ``convert``, which does not wait for the copy, so they overlap
    with the launch of the draw. The temperature is sent only when it differs from the
    last call's.
    """
    from spyre_inference.custom_ops.utils import convert

    device = logits.device
    return _compile(kernel, compile_kernel)(
        logits,
        pad_mask,
        _device_temperature(temperature, device),
        convert(keys, device=device),
    )


def _device_temperature(temperature: torch.Tensor, device: torch.device) -> torch.Tensor:
    from spyre_inference.custom_ops.utils import convert

    global _temperature_cache
    host = temperature.to(torch.float32)
    key = (host.shape[0], device, host.numpy().tobytes())
    if _temperature_cache is None or _temperature_cache[0] != key:
        _temperature_cache = (key, convert(host, device=device))
    return _temperature_cache[1]


def _compile(kernel: Callable[..., Any], compile_kernel: bool) -> Callable[..., Any]:
    if not compile_kernel:
        return kernel
    if kernel not in _compiled:
        from vllm.platforms import current_platform

        # Not @maybe_compile: SpyreLogitsProcessor already stores one compiled
        # kernel for the TP all-gather, and a second method would replace it.
        _compiled[kernel] = torch.compile(
            kernel,
            backend=current_platform.simple_compile_backend,
            fullgraph=True,
            dynamic=False,
        )
    return _compiled[kernel]

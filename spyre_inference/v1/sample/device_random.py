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

Only the ``[B]`` token ids are copied back. The draw needs the fp16 upcast (#5856). Its
token is not the host Gumbel kernel's token for the same seed.

Temperature-only rows take this path. Top-k, top-p, min-p, penalties, bad words, logit
bias, logprobs, structured outputs and speculative decoding stay on the host path, and so
does a batch that is not all-random.
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.logger import init_logger

if TYPE_CHECKING:
    from spyre_inference.custom_ops.logits_processor import SpyreLogitsProcessor
    from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2

logger = init_logger(__name__)

_active: ContextVar[bool] = ContextVar("spyre_device_random", default=False)
_compiled: Callable[..., torch.Tensor] | None = None
# The last temperature vector sent to the card: (rows, device, bytes) -> device tensor.
# A request's temperature does not change, so it only differs when the batch does.
_temperature_cache: tuple[tuple[int, torch.device, bytes], torch.Tensor] | None = None


def sampling_active() -> bool:
    return _active.get()


@contextmanager
def activated() -> Generator[None]:
    token = _active.set(True)
    try:
        yield
    finally:
        _active.reset(token)


def row_keys(seeds: Sequence[int], positions: Sequence[int]) -> torch.Tensor:
    """Host Threefry keys for ``stateless_uniform``, one row per request.

    The seed is the request's seed and the offset is the position of the token
    being sampled, so a row's noise depends on neither its batch position nor the
    batch, and each step of a request draws fresh noise. The result is an int32
    host tensor; the caller moves it to the card, and a new seed or offset does
    not recompile.
    """
    from torch_spyre.ops import stateless_rng_keys

    return stateless_rng_keys(seeds=[int(s) for s in seeds], offsets=[int(p) for p in positions])


def eligible(runner: "SpyreModelRunnerV2", input_batch: Any, grammar_output: Any) -> bool:
    """True when every request in the step is a plain temperature draw.

    Fails closed: a sampler without the attributes read here keeps the host path.
    """
    if not getattr(runner, "device_random_ready", False) or input_batch.num_reqs == 0:
        return False
    parallel = runner.vllm_config.parallel_config
    if (
        parallel.tensor_parallel_size > 1
        or parallel.pipeline_parallel_size > 1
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
    if np.any(temperature == 0.0) or np.any(states.min_p.np[idx] != 0.0):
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
    return bool(np.array_equal(needs_processing[idx], temperature != 1.0))


def _logits_processor(runner: "SpyreModelRunnerV2") -> "SpyreLogitsProcessor":
    from spyre_inference.custom_ops.logits_processor import SpyreLogitsProcessor

    cached = getattr(runner, "_device_random_processor", None)
    if cached is not None:
        return cached
    for module in runner.get_model().modules():
        inner = getattr(module, "_orig_mod", module)
        if isinstance(inner, SpyreLogitsProcessor):
            runner._device_random_processor = inner
            return inner
    raise RuntimeError("model has no SpyreLogitsProcessor")


def _pad_mask(runner: "SpyreModelRunnerV2", logits: torch.Tensor) -> torch.Tensor:
    padded = logits.shape[-1]
    cached = getattr(runner, "_device_random_pad_mask", None)
    if cached is None or cached.shape[0] != padded or cached.device != logits.device:
        processor = _logits_processor(runner)
        cached = padding_mask(padded, processor.org_vocab_size, logits.device)
        runner._device_random_pad_mask = cached
    return cached


def sample_batch(
    runner: "SpyreModelRunnerV2", hidden_states: torch.Tensor, input_batch: Any
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    """The ``(sampler_output, num_sampled, num_rejected)`` that ``GPUModelRunner.sample``
    returns, with the ids drawn on the card. Imported here: the MRV2 modules need the
    Triton gate."""
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    from spyre_inference.custom_ops.utils import convert

    assert runner.sampler is not None
    states = runner.sampler.sampling_states
    idx = input_batch.idx_mapping_np
    seeds = states.seeds.np[idx].tolist()
    positions = input_batch.positions[input_batch.logits_indices].tolist()
    temperature = states.temperature.np[idx].copy()
    rows = len(seeds)

    with activated():
        logits = runner.model_state.compute_sample_logits(hidden_states[input_batch.logits_indices])
    # The wrapper leaves the logits at their warmed row bucket while the draw is active, so
    # the kernel only ever sees bucket widths. A kernel per live row count would recompile
    # whenever the batch size changed. The extra rows draw from seed 0 and are dropped.
    extra = logits.shape[0] - rows
    if extra > 0:
        seeds, positions = seeds + [0] * extra, positions + [0] * extra
        temperature = np.concatenate([temperature, np.ones(extra, dtype=temperature.dtype)])
    processor = _logits_processor(runner)
    token_ids = sample(
        logits,
        _pad_mask(runner, logits),
        torch.from_numpy(temperature),
        row_keys(seeds, positions),
        compile_kernel=processor.spyre_compile_enabled,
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
        sampled_token_ids=convert(token_ids, device="cpu").to(torch.int64)[:rows].reshape(-1, 1),
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return output, num_sampled, num_rejected


def warm(runner: "SpyreModelRunnerV2", hidden_states: torch.Tensor) -> bool:
    """Compile the temperature-only draw at this row width. The result is discarded.

    False keeps the host sampler: the logits processor returned full CPU logits (the
    model is not on the single-card path), or the device draw raised, as on a
    torch-spyre without the stateless RNG (#6916, #7233).
    """
    try:
        wrapper = cast(Any, runner.model)
        with activated():
            logits = wrapper.compute_logits(hidden_states)
        if not isinstance(logits, torch.Tensor) or logits.device.type == "cpu":
            logger.info("Device random sampling is not available for this model's logits.")
            return False
        rows = logits.shape[0]
        sample(
            logits,
            _pad_mask(runner, logits),
            torch.ones(rows, dtype=torch.float32),
            row_keys([0] * rows, [0] * rows),
            compile_kernel=_logits_processor(runner).spyre_compile_enabled,
        )
    except Exception:
        logger.warning("Device random sampling disabled: the draw failed in warmup.", exc_info=True)
        return False
    return True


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


def gumbel_max_token_ids(
    logits: torch.Tensor,
    pad_mask: torch.Tensor,
    temperature: torch.Tensor,
    keys: torch.Tensor,
) -> torch.Tensor:
    """``[B, V]`` logits to ``[B]`` ids. ``pad_mask`` is ``[V]`` and broadcasts over rows.

    ``keys`` are ``row_keys`` on the card; ``U`` is one value per score from the
    stateless Threefry generator.
    """
    values = _masked_logits(logits, pad_mask, temperature)
    uniform = _stateless_uniform(keys, values.shape[-1])
    # -log1p(-u), not -log(u): on the device float32 log near 1 is off by about
    # 2**-24, which is 0 at the largest uniform and would make that token win.
    gumbel = -torch.log(-torch.log1p(-uniform))
    return _argmax(values + gumbel)


def sample(
    logits: torch.Tensor,
    pad_mask: torch.Tensor,
    temperature: torch.Tensor,
    keys: torch.Tensor,
    *,
    compile_kernel: bool,
) -> torch.Tensor:
    """Move the per-row vectors across, then draw.

    ``keys`` (host, from ``row_keys``) become a graph input, so a new seed or offset does
    not recompile. Warmup compiles the draw at each row width.

    Both uploads go through ``convert``, which does not wait for the copy, so they overlap
    with the launch of the draw. The temperature is sent only when it differs from the
    last call's.
    """
    from spyre_inference.custom_ops.utils import convert

    device = logits.device
    return _kernel(compile_kernel)(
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


def _kernel(compile_kernel: bool) -> Callable[..., torch.Tensor]:
    global _compiled
    if not compile_kernel:
        return gumbel_max_token_ids
    if _compiled is None:
        from vllm.platforms import current_platform

        # Not @maybe_compile: SpyreLogitsProcessor already stores one compiled
        # kernel for the TP all-gather, and a second method would replace it.
        _compiled = torch.compile(
            gumbel_max_token_ids,
            backend=current_platform.simple_compile_backend,
            fullgraph=True,
            dynamic=False,
        )
    return _compiled

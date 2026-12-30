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
token is not the host Gumbel kernel's token for the same seed. With tensor parallel each
card draws the noise for the full padded vocabulary and slices its own shard, so every
token id has the same noise on every card as at TP1; the per-card winners meet in a host
pack/combine.

Temperature-only rows take this path. Top-k, top-p, min-p, penalties, bad words, logit
bias, logprobs, structured outputs and speculative decoding stay on the host path, and so
does a batch that is not all-random.

This module also owns the shared plain-temperature gate used by the spec-decode verify
path (``temperature_only_refusal``): both paths read the same sampler state and refuse
anything beyond a temperature-only draw.
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.logger import init_logger

from spyre_inference.v1.sample import device_greedy

if TYPE_CHECKING:
    from spyre_inference.custom_ops.logits_processor import SpyreLogitsProcessor
    from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2

logger = init_logger(__name__)

_active: ContextVar[bool] = ContextVar("spyre_device_random", default=False)
_compiled: Callable[..., torch.Tensor] | None = None
_partial_compiled: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None
_first_step_logged = False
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


def temperature_only_refusal(
    sampler: Any, idx: np.ndarray, *, require_sampled: bool = False
) -> str | None:
    """Why the requests ``idx`` are not plain temperature-only draws, or None.

    Fails closed when the sampler state cannot be read. ``require_sampled`` also refuses
    a greedy row (temperature 0), which the plain random path cannot divide by.
    """
    states = getattr(sampler, "sampling_states", None)
    may_mask = getattr(sampler, "may_mask_logits", None)
    needs = getattr(sampler, "needs_logits_processing", None)
    if states is None or may_mask is None or needs is None:
        return "the sampler state cannot be read"
    try:
        temperature = states.temperature.np[idx]
        top_k = states.top_k.np[idx]
        top_p = states.top_p.np[idx]
        min_p = states.min_p.np[idx]
        vocab_size = states.vocab_size
    except (AttributeError, TypeError, IndexError, KeyError, ValueError):
        return "the sampler state cannot be read"
    if np.any(may_mask[idx]):
        return "requested logits processing (penalties, logit bias or a processor)"
    if np.any(top_k != vocab_size) or np.any(top_p != 1.0) or np.any(min_p != 0.0):
        return "requested logits processing (top-k, top-p or min-p truncation)"
    if np.any(~np.isfinite(temperature)) or np.any(temperature < 0.0):
        return "an invalid temperature"
    expected = (temperature != 0.0) & (temperature != 1.0)
    if not np.array_equal(needs[idx], expected):
        return "requested logits processing (temperature or truncation)"
    if require_sampled and np.any(temperature == 0.0):
        return "a greedy request"
    return None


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
        parallel.pipeline_parallel_size > 1
        or (parallel.tensor_parallel_size > 1 and input_batch.num_reqs < device_greedy.TP_MIN_ROWS)
        or runner.speculator is not None
        or runner.batch_sharder is not None
        or grammar_output is not None
        or input_batch.has_structured_output_reqs
    ):
        return False
    # The host path masks the configured token ids out of the logits before sampling.
    if getattr(runner, "masked_token_ids", None) is not None:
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
    if sampler.get_logprobs_dims(input_batch.idx_mapping_np) is not None:
        return False
    return (
        temperature_only_refusal(sampler, input_batch.idx_mapping_np, require_sampled=True) is None
    )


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


def _lm_head(runner: "SpyreModelRunnerV2") -> Any:
    return runner.model.lm_head


def _shard_span(lm_head: Any, processor: "SpyreLogitsProcessor") -> tuple[int, int]:
    """This rank's ``(global start, real column count)`` in the vocab shard."""
    shard = lm_head.shard_indices
    start = shard.org_vocab_start_index
    end = min(shard.org_vocab_end_index, processor.org_vocab_size)
    return start, max(0, end - start)


def _pad_mask(runner: "SpyreModelRunnerV2", logits: torch.Tensor) -> torch.Tensor:
    padded = logits.shape[-1]
    cached = getattr(runner, "_device_random_pad_mask", None)
    if cached is None or cached.shape[0] != padded or cached.device != logits.device:
        processor = _logits_processor(runner)
        _, num_real = _shard_span(_lm_head(runner), processor)
        cached = padding_mask(padded, num_real, logits.device)
        runner._device_random_pad_mask = cached
    return cached


def _tp_size(runner: "SpyreModelRunnerV2") -> int:
    return int(runner.vllm_config.parallel_config.tensor_parallel_size)


def _tp_all_ok(ok: bool, tp_size: int) -> bool:
    """Agree a rank-local precondition over the TP group so no rank enters a
    collective alone (MIN all-reduce, the pattern device_verify/warmup use)."""
    if tp_size <= 1:
        return ok
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    flag = torch.tensor([1.0 if ok else 0.0])
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp.cpu_group)  # ty: ignore[possibly-missing-attribute]
    return float(flag) >= 1.0


def _tp_full_cols(runner: "SpyreModelRunnerV2", logits: torch.Tensor) -> int:
    """The global padded vocab width whose column ids are token ids."""
    tp_size = _tp_size(runner)
    if tp_size <= 1:
        return logits.shape[-1]
    lm_head = _lm_head(runner)
    full = getattr(lm_head, "org_vocab_size_padded", None)
    if full is None:
        raise RuntimeError("lm_head has no org_vocab_size_padded for tensor parallel")
    start, num_real = _shard_span(lm_head, _logits_processor(runner))
    if num_real > 0 and start + logits.shape[-1] > int(full):
        raise RuntimeError("a tensor-parallel logits shard exceeds the padded vocab")
    return int(full)


def sample_batch(
    runner: "SpyreModelRunnerV2", hidden_states: torch.Tensor, input_batch: Any
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    """The ``(sampler_output, num_sampled, num_rejected)`` that ``GPUModelRunner.sample``
    returns, with the ids drawn on the card. Imported here: the MRV2 modules need the
    Triton gate."""
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    from spyre_inference.custom_ops.utils import convert

    global _first_step_logged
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
    pad_mask = _pad_mask(runner, logits)
    temperature_t = torch.from_numpy(temperature)
    keys = row_keys(seeds, positions)
    if _tp_size(runner) > 1:
        lm_head = _lm_head(runner)
        start, _ = _shard_span(lm_head, processor)
        token_ids = sample_tp(
            logits,
            pad_mask,
            temperature_t,
            keys,
            start=start,
            full_cols=_tp_full_cols(runner, logits),
            compile_kernel=processor.spyre_compile_enabled,
        )
    else:
        token_ids = sample(
            logits,
            pad_mask,
            temperature_t,
            keys,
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
    if not _first_step_logged:
        _first_step_logged = True
        logger.info("Device random sampling served its first step.")
    return output, num_sampled, num_rejected


def _logits_on_card(logits: Any) -> bool:
    return isinstance(logits, torch.Tensor) and logits.device.type != "cpu"


def warm(runner: "SpyreModelRunnerV2", hidden_states: torch.Tensor) -> bool:
    """Compile the temperature-only draw at this row width. The result is discarded.

    False keeps the host sampler: the logits processor returned full CPU logits, or
    the device draw raised, as on a torch-spyre without the stateless RNG (#6916,
    #7233). With TP, the preconditions and the draw's failure are agreed across
    ranks, so no rank enters a collective alone.
    """
    tp_size = _tp_size(runner)
    prepared = None
    try:
        wrapper = cast(Any, runner.model)
        with activated():
            logits = wrapper.compute_logits(hidden_states)
        if _logits_on_card(logits):
            processor = _logits_processor(runner)
            pad_mask = _pad_mask(runner, logits)
            start, full_cols = 0, _tp_full_cols(runner, logits)
            if tp_size > 1:
                start, _ = _shard_span(_lm_head(runner), processor)
            prepared = (logits, processor, pad_mask, start, full_cols)
    except Exception:
        logger.warning("Device random sampling disabled: the draw failed in warmup.", exc_info=True)
    try:
        usable = _tp_all_ok(prepared is not None, tp_size)
    except Exception:
        logger.warning(
            "Device random sampling disabled: the tensor-parallel agreement failed.",
            exc_info=True,
        )
        return False
    if not usable or prepared is None:
        logger.info("Device random sampling is not available for this model's logits.")
        return False
    logits, processor, pad_mask, start, full_cols = prepared
    try:
        rows = logits.shape[0]
        temperature = torch.ones(rows, dtype=torch.float32)
        keys = row_keys([0] * rows, [0] * rows)
        if tp_size > 1:
            ids = sample_tp(
                logits,
                pad_mask,
                temperature,
                keys,
                start=start,
                full_cols=full_cols,
                compile_kernel=processor.spyre_compile_enabled,
            )
        else:
            ids = sample(
                logits,
                pad_mask,
                temperature,
                keys,
                compile_kernel=processor.spyre_compile_enabled,
            )
        from spyre_inference.custom_ops.utils import convert

        host_ids = convert(ids, device="cpu") if ids.device.type != "cpu" else ids
        if (
            host_ids.numel() != rows
            or int(host_ids.min()) < 0
            or int(host_ids.max()) >= int(processor.org_vocab_size)
        ):
            raise ValueError("the device draw returned an out-of-vocabulary id")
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


def _gumbel(uniform: torch.Tensor) -> torch.Tensor:
    # -log1p(-u), not -log(u): on the device float32 log near 1 is off by about
    # 2**-24, which is 0 at the largest uniform and would make that token win.
    return -torch.log(-torch.log1p(-uniform))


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
    return _argmax(values + _gumbel(uniform))


def gumbel_partial(
    logits: torch.Tensor,
    pad_mask: torch.Tensor,
    temperature: torch.Tensor,
    keys: torch.Tensor,
    full_cols: int,
    start: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One TP rank's ``(top score, local id)`` per row of its vocab shard.

    The noise is drawn over the full padded vocabulary, indexed by global token id,
    and this rank's contiguous shard columns are sliced out, so a token id has the
    same uniform on every rank (and as at TP1). The host combine takes the global
    winner with ``device_greedy.combine_shards``' NaN/lowest-id rules.
    """
    values = _masked_logits(logits, pad_mask, temperature)
    uniform = _stateless_uniform(keys, full_cols)[:, start : start + values.shape[-1]]
    scores = values + _gumbel(uniform)
    ids = _argmax(scores)
    number = scores.abs() <= float("inf")  # False only for NaN, as in _shard_argmax
    has_nan = torch.amax((~number).to(scores.dtype), dim=-1) > 0
    top = torch.amax(torch.where(number, scores, float("-inf")), dim=-1)
    return torch.where(has_nan, float("nan"), top), ids


def sample_tp(
    logits: torch.Tensor,
    pad_mask: torch.Tensor,
    temperature: torch.Tensor,
    keys: torch.Tensor,
    *,
    start: int,
    full_cols: int,
    compile_kernel: bool,
) -> torch.Tensor:
    """Each rank's local Gumbel-max partial, then the per-rank winners meet in the
    host pack/combine device greedy already owns. Returns ``[rows]`` global ids on
    the host."""
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    from spyre_inference.custom_ops.utils import convert

    rows = logits.shape[0]
    device = logits.device

    def local() -> tuple[torch.Tensor, torch.Tensor]:
        values, ids = _tp_kernel(compile_kernel)(
            logits,
            pad_mask,
            _device_temperature(temperature, device),
            convert(keys, device=device),
            full_cols,
            start,
        )
        return convert(values, device="cpu"), convert(ids, device="cpu")

    packed = device_greedy.pack_shard(local, start, rows)
    tp = get_tp_group()
    gathered = [torch.empty_like(packed) for _ in range(tp.world_size)]
    dist.all_gather(gathered, packed, group=tp.cpu_group)  # ty: ignore[possibly-missing-attribute]
    return device_greedy.combine_shards(gathered, rows)


def _tp_kernel(compile_kernel: bool) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    global _partial_compiled
    if not compile_kernel:
        return gumbel_partial
    if _partial_compiled is None:
        from vllm.platforms import current_platform

        _partial_compiled = torch.compile(
            gumbel_partial,
            backend=current_platform.simple_compile_backend,
            fullgraph=True,
            dynamic=False,
        )
    return _partial_compiled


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

        # Not @maybe_compile: a module-level function has no construction point inside
        # the vLLM config context, which is gone by warmup.
        _compiled = torch.compile(
            gumbel_max_token_ids,
            backend=current_platform.simple_compile_backend,
            fullgraph=True,
            dynamic=False,
        )
    return _compiled

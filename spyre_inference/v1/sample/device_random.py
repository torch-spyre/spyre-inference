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

Two draws, selected by ``SPYRE_DEVICE_RANDOM_DRAW``:

* ``inverse_cdf`` — one host uniform per row, then
  ``(cumsum(softmax(masked_logits / T)) < u * total).sum(-1)``.
  This is route 1 from torch-spyre #5851. The same ``u`` is the same token
  in any row. It needs device ``cumsum`` (#5853).
* ``gumbel`` — ``argmax(masked_logits / T + gumbel)``. The noise is
  ``-log(-log1p(-U))`` with ``U`` from torch-spyre's stateless Threefry
  generator (``stateless_uniform``, torch-spyre #6916 and #7233), keyed per
  row by the request's seed and the position of the token being sampled. A
  row is the same whatever else is in the batch.

Only the ``[B]`` token ids are copied back. Both draws need the fp16 upcast
(#5856). Top-k reads ``topk`` values (#5846, and #5854 when k > 128). Top-p
sorts the row (#5854). Neither draw matches the host Gumbel kernel's token
for the same seed.

Penalties, masks, logprobs, logits processors and structured outputs stay on
the host path. A batch that is not all-random stays there too.
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.logger import init_logger

from spyre_inference import envs

if TYPE_CHECKING:
    from spyre_inference.custom_ops.logits_processor import SpyreLogitsProcessor
    from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2

logger = init_logger(__name__)

_active: ContextVar[bool] = ContextVar("spyre_device_random", default=False)
_compiled: dict[str, Callable[..., torch.Tensor]] = {}


def sampling_active() -> bool:
    return _active.get()


@contextmanager
def activated() -> Generator[None]:
    token = _active.set(True)
    try:
        yield
    finally:
        _active.reset(token)


def row_uniforms(seeds: Sequence[int], positions: Sequence[int]) -> torch.Tensor:
    """One host ``u ~ Uniform[0, 1)`` per row for ``inverse_cdf``.

    A row's value is a function of its request seed and its position only, so it
    does not depend on which other rows share the step. MRV2 gives every request a
    seed (random when the user set none), so no per-request generator is needed.
    """
    mask = (1 << 64) - 1
    values = [
        np.random.default_rng([int(seed) & mask, int(pos)]).random()
        for seed, pos in zip(seeds, positions)
    ]
    return torch.tensor(values, dtype=torch.float32)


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
    if not runner.device_random_ready or input_batch.num_reqs == 0:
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
    if states is None or needs_processing is None:
        return False
    idx = input_batch.idx_mapping_np
    if sampler.get_logprobs_dims(idx) is not None:
        return False
    temperature = states.temperature.np[idx]
    if np.any(temperature == 0.0) or np.any(states.min_p.np[idx] != 0.0):
        return False
    # Top-k and top-p stay on the host: their device graph (sort, gather, mask) does not
    # compile on torch-spyre yet (``Cannot resolve target for 'index_expr'`` in
    # split_multi_ops; top-k wants #5846 and #5854, top-p the device sort of #5854).
    if np.any(states.top_k.np[idx] != states.vocab_size) or np.any(states.top_p.np[idx] != 1.0):
        return False
    # ``needs_logits_processing`` is also set by penalties, logit bias, bad words and the
    # thinking budget. Temperature is what this path applies itself, so a row that needs
    # processing for any other reason is one that differs from this.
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
    temperature = torch.from_numpy(states.temperature.np[idx].copy())
    name = selected_draw()

    with activated():
        logits = runner.model_state.compute_sample_logits(hidden_states[input_batch.logits_indices])
    processor = _logits_processor(runner)
    token_ids = sample(
        logits,
        _pad_mask(runner, logits),
        temperature,
        # One draw reads the host uniforms, the other the keys: build only what is read.
        row_uniforms(seeds, positions) if name == "inverse_cdf" else None,
        None,
        None,
        compile_kernel=processor.spyre_compile_enabled,
        draw=name,
        keys=row_keys(seeds, positions) if name == "gumbel" else None,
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
        sampled_token_ids=convert(token_ids, device="cpu").to(torch.int64).reshape(-1, 1),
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
    torch-spyre without the stateless RNG (#6916, #7233) or device cumsum (#5853).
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
            torch.rand(rows),
            None,
            None,
            compile_kernel=_logits_processor(runner).spyre_compile_enabled,
            keys=row_keys([0] * rows, [0] * rows) if selected_draw() == "gumbel" else None,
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


def _apply_top_k(logits: torch.Tensor, top_k: torch.Tensor, k_max: int) -> torch.Tensor:
    """Keep every logit tied with the k-th largest. A row whose k is the vocab is unchanged."""
    vocab = logits.shape[-1]
    no_top_k = top_k == vocab
    index = (top_k - 1).clamp(min=0).unsqueeze(1).long()
    kth = torch.topk(logits, k_max, dim=-1).values.gather(1, index)
    kth = kth.masked_fill(no_top_k.unsqueeze(1), float("-inf"))
    return logits.masked_fill(logits < kth, float("-inf"))


def _apply_top_p(logits: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
    """Nucleus mask. The token that crosses ``p`` stays, and so does the largest."""
    ascending = torch.argsort(logits, dim=-1, descending=False)
    sorted_logits = logits.gather(-1, ascending)
    cdf = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    drop_rank = cdf <= (1 - top_p.unsqueeze(1))
    drop_rank = drop_rank.clone()
    drop_rank[:, -1] = False
    rank = torch.argsort(ascending, dim=-1)
    return logits.masked_fill(drop_rank.gather(-1, rank), float("-inf"))


def _masked_logits(
    logits: torch.Tensor,
    pad_mask: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor | None,
    k_max: int,
    top_p: torch.Tensor | None,
) -> torch.Tensor:
    """Pad, temperature, top-k and top-p. Both draws start from this row."""
    # Mask the pad in the logits' dtype, then upcast. An fp32 mask of a host bool
    # does not compile on current torch-spyre; fp16 does, and #5856 covers the cast.
    values = logits.masked_fill(pad_mask, float("-inf")).float()
    values = values / temperature.unsqueeze(1)
    if top_k is not None:
        values = _apply_top_k(values, top_k, k_max)
    if top_p is not None:
        values = _apply_top_p(values, top_p)
    return values


def _inverse_cdf(logits: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
    cdf = torch.cumsum(torch.softmax(logits, dim=-1), dim=-1)
    total = torch.amax(cdf, dim=-1, keepdim=True)
    return torch.sum(cdf < uniform.unsqueeze(1) * total, dim=-1)


def inverse_cdf_token_ids(
    logits: torch.Tensor,
    pad_mask: torch.Tensor,
    temperature: torch.Tensor,
    uniform: torch.Tensor,
    top_k: torch.Tensor | None,
    k_max: int,
    top_p: torch.Tensor | None,
) -> torch.Tensor:
    """``[B, V]`` logits to ``[B]`` ids. ``pad_mask`` is ``[V]`` and broadcasts over rows."""
    values = _masked_logits(logits, pad_mask, temperature, top_k, k_max, top_p)
    return _inverse_cdf(values, uniform)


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
    top_k: torch.Tensor | None,
    k_max: int,
    top_p: torch.Tensor | None,
) -> torch.Tensor:
    """``argmax(masked_logits / T + gumbel)``. ``pad_mask`` is ``[V]``.

    ``keys`` are ``row_keys`` on the card. ``U`` is one value per score from the
    stateless Threefry generator, not the host uniform of ``inverse_cdf_token_ids``.
    """
    values = _masked_logits(logits, pad_mask, temperature, top_k, k_max, top_p)
    uniform = _stateless_uniform(keys, values.shape[-1])
    # -log1p(-u), not -log(u): on the device float32 log near 1 is off by about
    # 2**-24, which is 0 at the largest uniform and would make that token win.
    gumbel = -torch.log(-torch.log1p(-uniform))
    return _argmax(values + gumbel)


_DRAW_FNS: dict[str, Callable[..., torch.Tensor]] = {
    "inverse_cdf": inverse_cdf_token_ids,
    "gumbel": gumbel_max_token_ids,
}


def selected_draw(draw: str | None = None) -> str:
    """``SPYRE_DEVICE_RANDOM_DRAW`` unless ``draw`` is passed."""
    name = envs.SPYRE_DEVICE_RANDOM_DRAW if draw is None else draw
    if name not in _DRAW_FNS:
        choices = ", ".join(_DRAW_FNS)
        raise ValueError(f"SPYRE_DEVICE_RANDOM_DRAW must be one of {choices}, got {name!r}")
    return name


def sample(
    logits: torch.Tensor,
    pad_mask: torch.Tensor,
    temperature: torch.Tensor,
    uniform: torch.Tensor | None,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
    *,
    compile_kernel: bool,
    draw: str | None = None,
    keys: torch.Tensor | None = None,
) -> torch.Tensor:
    """Move the per-row vectors across, then run the selected draw.

    ``k_max`` is a Python int, so each distinct top-k compiles its own graph.
    Top-p does too. Those graphs are not registered with the compile guard:
    the k is only known when a request arrives. Warmup compiles the
    temperature-only graph at each row width, for the draw selected at startup.
    ``keys`` (host, from ``row_keys``) are required for ``gumbel``; ``uniform``
    is read only by ``inverse_cdf``.
    """
    device = logits.device
    temperature = temperature.to(device=device, dtype=torch.float32)
    k_max = 0
    if top_k is not None:
        # On the host: a max over the device tensor falls back to the CPU.
        k_max = int(top_k.max())
        top_k = top_k.to(device=device)
    if top_p is not None:
        top_p = top_p.to(device=device, dtype=torch.float32)
    name = selected_draw(draw)
    fn = _kernel(compile_kernel, name)
    if name == "gumbel":
        if keys is None:
            raise ValueError("the gumbel draw needs keys from row_keys")
        return fn(logits, pad_mask, temperature, keys.to(device=device), top_k, k_max, top_p)
    if uniform is None:
        raise ValueError("the inverse_cdf draw needs host uniforms from row_uniforms")
    uniform = uniform.to(device=device, dtype=torch.float32)
    return fn(logits, pad_mask, temperature, uniform, top_k, k_max, top_p)


def _kernel(compile_kernel: bool, draw: str) -> Callable[..., torch.Tensor]:
    if not compile_kernel:
        return _DRAW_FNS[draw]
    compiled = _compiled.get(draw)
    if compiled is None:
        from vllm.platforms import current_platform

        # Not @maybe_compile: SpyreLogitsProcessor already stores one compiled
        # kernel for the TP all-gather, and a second method would replace it.
        compiled = torch.compile(
            _DRAW_FNS[draw],
            backend=current_platform.simple_compile_backend,
            fullgraph=True,
            dynamic=False,
        )
        _compiled[draw] = compiled
    return compiled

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

"""Spec-decode verification from the card's reductions, for the MRV2 runner.

``mrv2_reduced_rejection`` decides each draft from unit 1's on-card verify
reductions (per logits row the top-64 values, global ids and the log-sum-exp)
instead of the [rows, vocab] logits the host rejection sampler scans, so a
greedy step's full logits never reach the host. A greedy request is decided
wholly on the card: an accepted draft is sampled as drafted, and the row where
its chain stops -- a rejection's replacement or the bonus -- is ``ids[:, 0]``,
the first-index argmax the full path's scan produces.

A sampled request always keeps one row on the host path (its residual resample
draws a gumbel over the whole vocabulary), and a request the reductions cannot
decide -- a NaN-marked reduction, a drafted token outside the top-64 -- keeps
all of them: those re-run the existing full-input kernels over a batch
compacted to just them, their device rows transferred by the clone-first form
the pod probe measured (probes/probe_row_d2h.py). Which models take this path
is fixed at load by ``model_supported`` (warmup's arming gate); which steps, by
``eligible``. The whole flow fails closed to the host sampler on any
error, and every TP rank fails alike: the reductions and the fallback's row
transfer gather on the host (each failure is carried by a status row/bit, and
the reduced decision's own failure is agreed over the TP group before the
fallback's collectives), like device greedy's assumption.
"""

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group
from vllm.logger import init_logger

from spyre_inference.custom_ops.utils import convert
from spyre_inference.v1.sample import device_greedy, device_random, device_reductions

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2
    from spyre_inference.v1.worker.spyre.model_wrapper import _SpyreModelWrapper

logger = init_logger(__name__)


def unsupported_reason(model: Any) -> str | None:
    """Why ``model_supported`` refuses, or None when it does not: warmup names a
    refused arming in its log instead of leaving the device path silently off."""
    reason = device_greedy.unsupported_reason(model)
    if reason is not None:
        return reason
    processor = getattr(model, "logits_processor", None)
    if processor is None:
        return f"{type(model).__name__} has no logits processor"
    return processor.unsupported_reason(True)


def model_supported(model: Any) -> bool:
    """Whether the model's verify reductions can come from the card: a listed
    architecture (its ``compute_logits`` is exactly the logits processor over the
    lm_head, the head this path calls directly) whose processor keeps the
    reductions exact (``SpyreLogitsProcessor.reductions_supported``)."""
    from spyre_inference.custom_ops.logits_processor import SpyreLogitsProcessor

    processor = getattr(model, "logits_processor", None)
    return (
        type(model).__name__ in device_greedy.PLAIN_COMPUTE_LOGITS
        and getattr(model, "lm_head", None) is not None
        and isinstance(processor, SpyreLogitsProcessor)
        and processor.reductions_supported()
    )


def refusal_reason(
    runner: "SpyreModelRunnerV2", input_batch: Any, grammar_output: Any
) -> str | None:
    """Why ``eligible`` refuses, or None when it does not: the named form of the
    gate, so a per-step refusal is visible in the serving log instead of silent
    (the runner's dispatch logs it whenever the reason changes)."""
    if not runner.device_reductions_ready or input_batch.num_reqs == 0:
        return "not armed (warmup refused or an empty batch)"
    if (
        input_batch.num_draft_tokens == 0
        or runner.rejection_sampler is None
        or runner.speculator is None
    ):
        # Not a verify step: upstream's plain-sampler branch serves it.
        return "not a verify step"
    # The full path's kernels raise on a watermark key; this path would silently
    # serve unwatermarked tokens, so a watermarked engine keeps the loud failure.
    if getattr(runner.rejection_sampler, "watermark_key", None) is not None:
        return "a watermarked engine"
    # The host path masks the configured token ids out of the logits before sampling.
    if getattr(runner, "masked_token_ids", None) is not None:
        return "masked token ids"
    parallel = runner.vllm_config.parallel_config
    if runner.batch_sharder is not None:
        return "a batch sharder"
    if grammar_output is not None:
        return "grammar output"
    if input_batch.has_structured_output_reqs:
        return "structured-output requests"
    # Same count on every rank, so the ranks agree on the path.
    if parallel.tensor_parallel_size > 1 and input_batch.num_reqs < device_greedy.TP_MIN_ROWS:
        return f"fewer rows than TP needs ({input_batch.num_reqs} < {device_greedy.TP_MIN_ROWS})"
    sampler = runner.sampler
    if sampler is None:
        return "no sampler"
    # Trace replay overwrites the sampled ids; a sampling mask and the NaN count
    # are computed from the full logits: none of them exist on this path.
    if getattr(sampler, "trace_replay_state", None) is not None:
        return "trace replay"
    if getattr(sampler, "return_sampling_mask", True):
        return "a requested sampling mask"
    if getattr(sampler, "compute_nans", True):
        return "a requested NaN count"
    idx = input_batch.idx_mapping_np
    reason = device_random.temperature_only_refusal(sampler, idx)
    if reason is not None:
        return reason
    if sampler.get_logprobs_dims(idx) is not None:
        return "requested logprobs"
    spec = runner.vllm_config.speculative_config
    # The reduced kernel has no synthetic-rates arm, and adaptive verification
    # re-compacts the logits rows behind cu_num_logits' back.
    if spec is None or spec.rejection_sample_method != "standard":
        return "a non-standard rejection method"
    if spec.enable_adaptive_verification:
        return "adaptive verification"
    return None


def eligible(runner: "SpyreModelRunnerV2", input_batch: Any, grammar_output: Any) -> bool:
    """True when the step is a spec-decode verification the card's reductions can
    decide, with the full-input kernels serving what they cannot.

    Fails closed: a runner or sampler without the attributes read here keeps the
    host path, as does anything that reads or edits the full logits (grammar,
    logprobs, penalties, a sampling mask, trace replay) or needs a rejection
    method the reduced kernel has no arm for."""
    return refusal_reason(runner, input_batch, grammar_output) is None


_last_refusal: str | None = None
_refusals = 0


def note_refusal(reason: str) -> None:
    """Log a per-step refusal when its reason changes: one line per transition,
    not one per step, so the log stays readable while a silent off-path is
    still impossible."""
    global _last_refusal, _refusals
    _refusals += 1
    if reason != _last_refusal:
        logger.info(
            "Device verify sampling off for this step: %s (%d steps so far).",
            reason,
            _refusals,
        )
        _last_refusal = reason


_first_step_logged = False


def sample(runner: "SpyreModelRunnerV2", hidden_states: torch.Tensor, input_batch: "InputBatch"):
    """The ``(sampler_output, num_sampled, num_rejected)`` that
    ``GPUModelRunner.sample`` returns, with the verify decisions taken on the
    card. Any failure inside falls back to the host path for the step, logged:
    the reduced path is an optimization, not a dependency. The first served step
    logs once, so a serving run shows the path engaged. Imported here as in
    device_greedy.sample: the MRV2 modules need the Triton gate."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    global _first_step_logged
    try:
        output = _sample(runner, hidden_states, input_batch)
    except Exception:
        logger.warning(
            "Device verify sampling failed; the host path serves this step.", exc_info=True
        )
        # eligible() already ruled out grammar, so the host path needs no bitmask.
        return GPUModelRunner.sample(runner, hidden_states, input_batch, None)
    if not _first_step_logged:
        _first_step_logged = True
        logger.info("Device verify sampling served its first step.")
    return output


def _agree_failed(failed: bool, tp_size: int) -> bool:
    """Whether this step failed on any TP rank: the local failure bit is MIN-reduced
    over the TP host group so every rank takes the fail-closed path together."""
    if tp_size <= 1:
        return failed
    tp = get_tp_group()
    ok = torch.tensor([0.0 if failed else 1.0])
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=tp.cpu_group)  # ty: ignore[possibly-missing-attribute]
    return float(ok) < 1.0


def _sample(runner: "SpyreModelRunnerV2", hidden_states: torch.Tensor, input_batch: Any):
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

    sampler = runner.sampler
    speculator = runner.speculator
    assert sampler is not None and speculator is not None  # eligible() checked
    cu = input_batch.cu_num_logits
    num_reqs = input_batch.num_reqs
    steps = runner.num_speculative_steps

    def decide():
        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            sampler.req_states.prefill_len.gpu,
        )
        draft_tokens = _draft_tokens(draft_sampled, cu, steps)

        temps = sampler.sampling_states.temperature.gpu[input_batch.idx_mapping]
        row_temps = sampler.sampling_states.temperature.gpu[input_batch.expanded_idx_mapping]
        seeds = sampler.sampling_states.seeds.gpu[input_batch.idx_mapping]
        model = cast("_SpyreModelWrapper", runner.model)
        values, ids, lse, logits = model.compute_verify_reductions(
            hidden_states[input_batch.logits_indices], row_temps
        )
        draft_cache = speculator.draft_logits
        # The wrapper forwards to the bare model's processor; its org_vocab_size is
        # the width _get_logits slices the full path's copy to.
        vocab = model.logits_processor.org_vocab_size
        # An all-greedy batch never reads its q (the drafts are verified by argmax
        # alone), so the draft-logprob pass is skipped outright. The check is
        # host-side, device_greedy's pattern; no device sync.
        all_greedy = bool(
            np.all(sampler.sampling_states.temperature.np[input_batch.idx_mapping_np] == 0.0)
        )
        draft_logprobs = (
            None
            if all_greedy or draft_cache is None
            else _draft_logprobs(draft_cache, input_batch.idx_mapping, draft_tokens, temps, vocab)
        )

        accept = torch.zeros(num_reqs, steps, dtype=torch.bool)
        first = torch.zeros(num_reqs, dtype=torch.int32)
        needs = torch.zeros(num_reqs, dtype=torch.bool)
        torch.ops._spyre_C.mrv2_reduced_rejection(
            [num_reqs], accept, steps, first, needs,  # ty: ignore[invalid-argument-type]
            values, device_reductions.TOPK, ids, device_reductions.TOPK, lse,  # ty: ignore[invalid-argument-type]
            draft_tokens, steps, cu, draft_logprobs, steps if draft_logprobs is not None else 0,  # ty: ignore[invalid-argument-type]
            temps, seeds, pos, device_reductions.TOPK, draft_logprobs is not None,  # ty: ignore[invalid-argument-type]
        )  # fmt: skip

        # Greedy requests are decided here: every accepted draft is sampled as
        # drafted, and the row at the stop -- a rejection's replacement or the bonus
        # -- is ids[:, 0]. The other requests' stop slot is a placeholder their
        # fallback run overwrites.
        sampled = torch.zeros(num_reqs, steps + 1, dtype=torch.int64)
        sampled[:, :steps] = torch.where(accept, draft_tokens.to(torch.int64), 0)
        # Two index spaces: rows is each stop's global logits row (the ids lookup),
        # while sampled's column is the within-request position, first itself.
        rows = cu[:-1].to(torch.int64) + first.to(torch.int64)
        sampled[torch.arange(num_reqs), first.to(torch.int64)] = ids[rows, 0]
        # What _insert_resampled_kernel leaves: the accepted length plus the
        # resampled token, before get_num_sampled_and_rejected caps prefill.
        num_sampled = first + 1
        return draft_sampled, pos, first, needs, sampled, num_sampled, vocab, logits

    tp_size = runner.vllm_config.parallel_config.tensor_parallel_size
    failure: Exception | None = None
    try:
        draft_sampled, pos, first, needs, sampled, num_sampled, vocab, logits = decide()
    except Exception as exc:
        failure = exc
    if failure is not None and tp_size <= 1:
        raise failure
    # A rank-local failure anywhere in the reduced decision (its device work,
    # the gate-fallback selection, the host kernel) is agreed before the
    # fallback's collectives: every rank raises or every rank continues.
    if _agree_failed(failure is not None, tp_size):
        raise RuntimeError(
            "The reduced verify step failed on a tensor-parallel rank; the host path serves."
        ) from failure

    _fallback(
        runner, input_batch, logits, draft_sampled, pos, first, needs, sampled, num_sampled, vocab
    )

    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num_sampled,
        input_batch.seq_lens,
        cu,
        input_batch.idx_mapping,
        runner.req_states.prefill_len.gpu,
    )
    output = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return output, num_sampled, num_rejected


def _draft_tokens(draft_sampled: torch.Tensor, cu: torch.Tensor, steps: int) -> torch.Tensor:
    """The drafts as the reduced kernel takes them, ``[reqs, steps]``: row
    ``cu[r] + s + 1`` of ``draft_sampled`` holds request r's draft s, and a
    request carrying fewer drafts pads with -1, as the family's invalid token."""
    starts = cu[:-1].to(torch.int64)
    counts = (cu[1:] - cu[:-1] - 1).to(torch.int64)
    s = torch.arange(steps)
    row = starts[:, None] + 1 + s
    inside = s < counts[:, None]
    return torch.where(inside, draft_sampled[row.clamp(max=draft_sampled.numel() - 1)], -1)


def _draft_logprobs(
    cache: Any,
    idx_mapping: torch.Tensor,
    draft_tokens: torch.Tensor,
    temps: torch.Tensor,
    vocab: int,
) -> torch.Tensor:
    """q at each drafted token, as the full path computes it: the draft cache
    row's value there over the row's logsumexp, both temperature-scaled. The
    cache row is a top-C shortlist scattered into a full-vocab row (-inf
    elsewhere), so the sum runs over the shortlist's mass alone, and the width
    is the target's real vocabulary, as rejection_sample narrows it. The row's
    logsumexp associates differently than the full path's per-block partials --
    the ~1e-6 fp32 window mrv2_reduced_rejection's header already documents.
    After a torch-spyre bump: this disappears if a future draft-logprob tensor
    exists, the way a #4327 gather fix removes the out-of-topk full rows."""
    values = cache.values
    width = min(vocab, values.size(-1))
    out = torch.zeros(draft_tokens.shape, dtype=torch.float32)
    for r, req in enumerate(idx_mapping.tolist()):
        temp = float(temps[r])
        if temp <= 0:
            continue  # a greedy request never reads its q
        row = values[int(req), :, :width] / temp
        lse = torch.logsumexp(row, dim=-1)
        token = draft_tokens[r, : row.shape[0]].to(torch.int64).clamp(min=0)
        out[r, : row.shape[0]] = row.gather(1, token.unsqueeze(1)).squeeze(-1) - lse
    return out


def _scaled_host_logits(logits: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
    """Transferred logits scaled as upstream's ``apply_sampling_params`` does before
    ``rejection_sample``: float32 rows divided by each request's positive temperature
    (a temperature-0 row stays raw)."""
    scale = device_reductions.temperature_scale(temperatures.to(torch.float32)).reshape(-1, 1)
    return logits.to(torch.float32) / scale


def _fallback(
    runner: "SpyreModelRunnerV2",
    input_batch: Any,
    logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    pos: torch.Tensor,
    first: torch.Tensor,
    needs: torch.Tensor,
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    vocab: int,
) -> None:
    """Serve the requests the card cannot finish through the existing full-input
    kernels, over batches compacted to just them.

    The compaction keeps every request's row span, the request-state ids its
    temperature and seeds index, and the absolute positions its draws key off,
    so the decisions match the uncompacted full path bit for bit. A request the
    reduced path fully decided keeps that decision: only its resample row is
    transferred, and the resample/insert kernels run over the compacted span --
    re-running mrv2_rejection for it could flip a near-tie the reduced LSE
    already decided. The exception is the resample's draft-ratio branch
    (probabilistic drafting, a mid-chain rejection of a valid draft): its LSE
    inputs exist only inside mrv2_rejection, computed from per-block partials,
    so those requests re-run the rejection too rather than mix the two paths'
    LSEs on one request."""
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    sampler = runner.sampler
    speculator = runner.speculator
    assert sampler is not None and speculator is not None  # eligible() checked
    cu = input_batch.cu_num_logits.to(torch.int64)
    starts, spans = cu[:-1], cu[1:] - cu[:-1]
    temps = sampler.sampling_states.temperature.gpu[input_batch.idx_mapping]
    has_draft = speculator.draft_logits is not None

    stop = starts + first.to(torch.int64)
    bonus = first.to(torch.int64) == spans - 1
    nxt = torch.where(bonus, stop, (stop + 1).clamp(max=draft_sampled.numel() - 1))
    full_rerun = needs | ((temps != 0) & has_draft & ~bonus & (draft_sampled[nxt] >= 0))
    resample_only = (temps != 0) & ~full_rerun

    sel = full_rerun.nonzero().flatten().tolist()
    if sel:
        # Adjacent requests hold adjacent spans, so the transfers coalesce.
        ranges: list[list[int]] = []
        for r in sel:
            if ranges and ranges[-1][0] + ranges[-1][1] == int(starts[r]):
                ranges[-1][1] += int(spans[r])
            else:
                ranges.append([int(starts[r]), int(spans[r])])
        row_temps = torch.cat([torch.full((int(spans[r]),), float(temps[r])) for r in sel])
        sampled[sel], num_sampled[sel] = rejection_sample(
            _scaled_host_logits(_transfer(runner, logits, ranges, vocab), row_temps),
            speculator.draft_logits,
            _rows_slice(draft_sampled, cu, sel),
            _compacted_cu(spans, sel),
            _rows_slice(pos, cu, sel),
            input_batch.idx_mapping[sel],
            _rows_slice(input_batch.expanded_idx_mapping, cu, sel),
            _rows_slice(input_batch.expanded_local_pos, cu, sel),
            sampler.sampling_states.temperature.gpu,
            sampler.sampling_states.seeds.gpu,
            runner.num_speculative_steps,
            use_fp64=sampler.use_fp64_gumbel,
        )

    sel = resample_only.nonzero().flatten().tolist()
    if sel:
        _resample_only(
            runner,
            input_batch,
            logits,
            draft_sampled,
            pos,
            first,
            sampled,
            num_sampled,
            cu,
            spans,
            stop,
            sel,
            vocab,
            temps,
        )


def _resample_only(
    runner: "SpyreModelRunnerV2",
    input_batch: Any,
    logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    pos: torch.Tensor,
    first: torch.Tensor,
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    cu: torch.Tensor,
    spans: torch.Tensor,
    stop: torch.Tensor,
    sel: list[int],
    vocab: int,
    temps: torch.Tensor,
) -> None:
    """The resample tail of the full path (mrv2_resample + mrv2_insert_resampled)
    over the requests the reduced path fully decided, launched exactly as
    rejection_sample launches it. Only each request's resample row is
    transferred; the rest of its span is allocated zero, which nothing reads --
    the kernels index rows through cu_num_logits and the reduced decision."""
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu

    sampler = runner.sampler
    speculator = runner.speculator
    assert sampler is not None and speculator is not None  # eligible() checked
    n = len(sel)
    cu_sel = _compacted_cu(spans, sel)
    # One transfer carries every request's resample row: one TP gather per step,
    # not one per rejecting request.
    resampled = _scaled_host_logits(
        _transfer(runner, logits, [(int(stop[r]), 1) for r in sel], vocab), temps[sel]
    )
    target = torch.zeros(int(cu_sel[-1]), vocab, dtype=resampled.dtype)
    for j, r in enumerate(sel):
        dst = int(cu_sel[j]) + int(first[r])
        target[dst : dst + 1] = resampled[j : j + 1]

    sampled_sel = sampled[sel]
    num_sampled_sel = first[sel]
    expanded = _rows_slice(input_batch.expanded_idx_mapping, cu, sel)
    values = None if speculator.draft_logits is None else speculator.draft_logits.values
    row_mapping = None if speculator.draft_logits is None else speculator.draft_logits.row_mapping
    vocab_size = vocab if values is None else min(vocab, values.size(-1))
    # Upstream's grid: cdiv over the narrowed width, not the target vocab.
    blocks = (vocab_size + 1023) // 1024
    argmax = torch.zeros(n, blocks, dtype=torch.int64)
    dtype = torch.float64 if sampler.use_fp64_gumbel else torch.float32
    local_max = torch.zeros(n, blocks, dtype=dtype)
    # The LSE inputs are read only in the draft-ratio branch, which the
    # selection here excludes by construction; zeros stand in.
    zeros = torch.zeros(n)
    rsu._resample_kernel[(n, blocks)](
        argmax, argmax.stride(0), local_max, local_max.stride(0),
        target, target.stride(0), zeros,
        values, 0 if values is None else values.stride(0),
        0 if values is None else values.stride(1), row_mapping,
        zeros, num_sampled_sel, cu_sel, expanded,
        _rows_slice(draft_sampled, cu, sel),
        sampler.sampling_states.temperature.gpu, sampler.sampling_states.seeds.gpu,
        _rows_slice(pos, cu, sel), None,
        None, 0, None, None, 0, 0,
        vocab_size, BLOCK_SIZE=1024, HAS_DRAFT_LOGITS=values is not None,
        USE_FP64=sampler.use_fp64_gumbel, USE_BLOCK_VERIFICATION=False,
        CONTEXT_WIDTH=1, WATERMARK=False, DEDUPLICATE_CONTEXTS=False,
        SKIP_MASKED_BLOCKS=False,
    )  # fmt: skip
    rsu._insert_resampled_kernel[(n,)](
        sampled_sel, sampled_sel.stride(0), num_sampled_sel,
        argmax, argmax.stride(0), local_max, local_max.stride(0), blocks,
        cu_sel, expanded, sampler.sampling_states.temperature.gpu,
        PADDED_RESAMPLE_NUM_BLOCKS=1 if blocks <= 1 else 1 << (blocks - 1).bit_length(),
        num_warps=1,
    )  # fmt: skip
    sampled[sel] = sampled_sel
    num_sampled[sel] = num_sampled_sel


def _transfer(
    runner: "SpyreModelRunnerV2",
    logits: torch.Tensor,
    ranges: list[list[int]] | list[tuple[int, int]],
    vocab: int,
) -> torch.Tensor:
    """The given contiguous row ranges of the device logits on the host, as one
    ``[rows, vocab]`` tensor (the width _get_logits slices the full path's copy
    to). Each range is cloned on the device first: an offset view's D2H is
    bitwise right but ~200x slower than a fresh tensor's (probes/probe_row_d2h.py
    P1-P6), and a cast riding a view copy is silently wrong (P7/P8), so the copy
    stays same-dtype and any cast happens on the host. The clone's source must
    also start on a stick boundary (a storage offset that is a multiple of
    elems_per_stick, 64 at fp16): any other offset cannot run as a device d2d
    copy, so torch-spyre stages the clone through the host and the recorded D2H
    still carries the view's offset. A span starting off a boundary is cloned
    from the stick below it (at most one stick of extra data) and the padding
    sliced off on the host -- P6 passed only because its offset (7 x 262144) was
    aligned, while a production span starts at cu[r] x vocab, arbitrarily
    aligned. After a torch-spyre bump, re-probe: a view D2H that is both fast
    and right would drop the clones.

    At TP > 1 every rank copies its shard of the ranges and the shards meet in
    the host all_gather, concatenated in rank order as _cpu_all_gather_logits
    does; the ranges are rank-uniform, so the gather count matches. A rank whose
    clone, convert, gather or concatenation fails still posts a zeroed block per
    range, and a status bit agreed after them makes every rank raise together --
    the failure falls back on all ranks, never a hang."""
    tp_size = runner.vllm_config.parallel_config.tensor_parallel_size
    tp = get_tp_group() if tp_size > 1 else None
    eps = None
    if logits.device.type == "spyre":
        from torch_spyre._C import get_elem_in_stick

        eps = get_elem_in_stick(logits.dtype)
    width = logits.shape[-1]
    blocks = []
    failed = False
    for start, rows in ranges:
        # A region copy, never an index gather: the gather form is what
        # torch-spyre#4327 breaks. A flat .view(-1) slice is also wrong: its
        # stick math nests Mod(row, width) inside Mod(., 64) and the device
        # compiler rejects the expression (nested-Mod limit). vLLM pads every
        # vocab to a multiple of 64 (DEFAULT_VOCAB_PADDING_SIZE), so the 2-D
        # row span below starts at a stick boundary in production; an unaligned
        # width cannot occur there but falls to the slow-but-correct plain
        # convert here rather than trusting the clone.
        try:
            view = logits[start : start + rows]
            if eps is None or width % eps == 0:
                shard = convert(view.clone(), device="cpu")
            else:
                shard = convert(view, device="cpu")
        except Exception:
            if tp is None:
                raise
            logger.warning("The logits row transfer failed on this rank.", exc_info=True)
            failed = True
            shard = torch.zeros(rows, logits.shape[-1], dtype=logits.dtype)
        if tp is None:
            blocks.append(shard)
            continue
        try:
            shards = [torch.empty_like(shard) for _ in range(tp.world_size)]
            dist.all_gather(shards, shard, group=tp.cpu_group)  # ty: ignore[possibly-missing-attribute]
            blocks.append(torch.cat(shards, dim=-1))
        except Exception:
            logger.warning("The logits row transfer failed on this rank.", exc_info=True)
            failed = True
            # Keep one block per range so every rank's later gathers line up; the
            # status all-reduce below fails the whole step on every rank.
            blocks.append(torch.zeros(rows, logits.shape[-1] * tp.world_size, dtype=logits.dtype))
    if tp is not None:
        try:
            host = blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=0)
        except Exception:
            logger.warning("The logits row transfer failed on this rank.", exc_info=True)
            failed = True
            host = None
        ok = torch.tensor([1.0 if not failed else 0.0])
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=tp.cpu_group)  # ty: ignore[possibly-missing-attribute]
        if float(ok) < 1.0 or host is None:
            raise RuntimeError("The logits row transfer failed on a tensor-parallel rank.")
        return host[:, :vocab]
    host = blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=0)
    return host[:, :vocab]


def _compacted_cu(spans: torch.Tensor, sel: list[int]) -> torch.Tensor:
    """cu_num_logits over the selected requests' spans, in batch order."""
    cu = torch.zeros(len(sel) + 1, dtype=torch.int32)
    cu[1:] = spans[sel].cumsum(0).to(torch.int32)
    return cu


def _rows_slice(t: torch.Tensor, cu: torch.Tensor, sel: list[int]) -> torch.Tensor:
    """The rows of the selected requests' spans, in batch order."""
    return torch.cat([t[int(cu[r]) : int(cu[r + 1])] for r in sel])

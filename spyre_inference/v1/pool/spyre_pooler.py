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

"""Spyre pooler: CLS/LAST via index_select, MEAN per rectangle lane or on host, L2 via rsqrt."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.logger import init_logger
from vllm.model_executor.layers.pooler.activations import PoolerNormalize
from vllm.model_executor.layers.pooler.seqwise.heads import (
    ClassifierPoolerHead,
    EmbeddingPoolerHead,
)
from vllm.model_executor.layers.pooler.seqwise.methods import (
    CLSPool,
    LastPool,
    MeanPool,
    SequencePoolingMethod,
)
from vllm.model_executor.layers.pooler.seqwise.poolers import SequencePooler
from vllm.model_executor.layers.pooler.special import DispatchPooler
from vllm.model_executor.layers.pooler.tokwise.heads import TokenClassifierPoolerHead
from vllm.model_executor.layers.pooler.tokwise.methods import AllPool
from vllm.model_executor.layers.pooler.tokwise.poolers import TokenPooler
from vllm.model_executor.models.roberta import RobertaClassificationHead
from vllm.v1.outputs import PoolerOutput
from vllm.v1.pool.metadata import PoolingCursor

from spyre_inference.custom_ops.linear import _PAD_ROWS, spyre_linear_t
from spyre_inference.custom_ops.utils import convert
from spyre_inference.v1.worker import compile_guard
from spyre_inference.v1.worker.spyre_shape_bucketer import next_bucket

logger = init_logger(__name__)


def _cpu_cast_if_needed(pooled_data, head_dtype):
    """Host cast when a Spyre tensor's dtype differs. Same-dtype is a no-op.

    On-device fp16↔fp32 is staggered garbage (torch-spyre#2971). Upstream
    ``.to(head_dtype)`` then sees a CPU tensor and does not cast again.
    """
    if head_dtype is None:
        return pooled_data
    sample = pooled_data[0] if isinstance(pooled_data, list) and pooled_data else pooled_data
    if (
        isinstance(sample, torch.Tensor)
        and sample.device.type == "spyre"
        and sample.dtype != head_dtype
    ):
        if isinstance(pooled_data, list):
            pooled_data = torch.stack(pooled_data)
        pooled_data = convert(pooled_data, "cpu").to(head_dtype)
    return pooled_data


class SpyreEmbeddingPoolerHead(EmbeddingPoolerHead):
    """D2H before ``.to(head_dtype)`` when dtype changes; rest is upstream.

    Pooling defaults ``head_dtype=float32``. Spyre fp16→fp32 cast after CLS
    corrupts embeddings; keep gather on Spyre and cast on CPU. Classifier
    heads are not wrapped: ``_set_classifier_head_dtype`` already points them
    at fp16, and ``SpyreClassifierLinear`` casts a mismatched row itself.
    """

    def forward(self, pooled_data, pooling_metadata):
        return super().forward(_cpu_cast_if_needed(pooled_data, self.head_dtype), pooling_metadata)


def _pooler_output_on_cpu(raw_pooler_output: PoolerOutput) -> PoolerOutput:
    """Materialize Spyre pooled tensors on CPU; leave host tensors unchanged."""
    if isinstance(raw_pooler_output, torch.Tensor):
        if raw_pooler_output.device.type == "spyre":
            return convert(raw_pooler_output, "cpu")
        return raw_pooler_output
    assert isinstance(raw_pooler_output, list)
    return [
        convert(t, "cpu") if isinstance(t, torch.Tensor) and t.device.type == "spyre" else t
        for t in raw_pooler_output
    ]


def copy_pooler_output_to_cpu(
    raw_pooler_output: PoolerOutput, finished_mask: list[bool]
) -> list[torch.Tensor | None]:
    """The finished requests' pooled outputs on CPU, None for the others.

    The finished-mask split of upstream's AsyncPoolingOutput (gpu/async_utils.py), after a
    Spyre→CPU ``convert``: upstream's ``.to("cpu", non_blocking=True)`` is not a valid
    Spyre D2H.
    """
    raw_pooler_output = _pooler_output_on_cpu(raw_pooler_output)
    num_reqs = len(finished_mask)
    if isinstance(raw_pooler_output, torch.Tensor):
        if raw_pooler_output.shape[0] != num_reqs:
            raise ValueError(
                "Pooler output batch size does not match finished mask size: "
                f"{raw_pooler_output.shape[0]} != {num_reqs}."
            )
        num_finished = sum(finished_mask)
        if num_finished == 0:
            return [None] * num_reqs
        if num_finished == num_reqs:
            return list(raw_pooler_output)
        finished_indices = [i for i, include in enumerate(finished_mask) if include]
        finished_outputs = raw_pooler_output.index_select(
            0, torch.tensor(finished_indices, dtype=torch.long)
        )
        partial: list[torch.Tensor | None] = [None] * num_reqs
        for i, out in zip(finished_indices, finished_outputs):
            partial[i] = out
        return partial
    if len(raw_pooler_output) != num_reqs:
        raise ValueError(
            "Pooler output batch size does not match finished mask size: "
            f"{len(raw_pooler_output)} != {num_reqs}."
        )
    return [
        out if include else None
        for out, include in zip(raw_pooler_output, finished_mask, strict=True)
    ]


def cursor_row_indices_cpu(pooling_cursor, *, last: bool) -> torch.Tensor:
    """First/last row indices from CPU counts (device cumsum slices are unsafe)."""
    counts = pooling_cursor.num_scheduled_tokens_cpu.to(torch.int64)
    ends = torch.cumsum(counts, dim=0)
    return ends - 1 if last else ends - counts


def pad_row_count_to_bucket(row_indices: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pad a per-request row index up to a power-of-two length.

    ``select_rows``' ``index_select`` specializes on the *exact* index length,
    and serving pools one row per request -- any count from 1 to
    ``max_num_seqs``. Left alone that is up to 64 graphs per body bucket, each
    compiling the first time its request count appears mid-serve. Rounding the
    count to a power of two caps it at a handful of widths that warmup can
    afford to sweep (see ``warm_pooler_row_widths``).

    Padding lanes repeat the last real row, so the extra rows are duplicates
    the caller drops; they never introduce a row that was not already pooled.
    Returns the padded index and the real row count to trim back to.
    """
    n = int(row_indices.numel())
    if n <= 1:
        return row_indices, n
    target = 1 << (n - 1).bit_length()
    if target == n:
        return row_indices, n
    return torch.cat([row_indices, row_indices[-1:].expand(target - n)]), n


def select_rows(hidden_states: torch.Tensor, row_indices: torch.Tensor) -> torch.Tensor:
    """Row gather via ``index_select``.

    ``row_indices`` may be 1-D (CLS/LAST, unpack) or ``[B, L]`` (pack), on CPU
    or already on ``hidden_states.device``. Spyre has no int64 index kernel.
    """
    flat_idx = row_indices.reshape(-1)
    device = hidden_states.device
    if device.type != "spyre":
        return torch.index_select(hidden_states, 0, flat_idx.to(device=device, dtype=torch.long))

    # A one-row gather lowers to an identity op dbo-opt cannot schedule.
    if hidden_states.shape[0] == 1 and flat_idx.numel() == 1:
        return hidden_states.clone() if hidden_states.storage_offset() != 0 else hidden_states
    indices = convert(flat_idx.to(torch.int32), device)
    return torch.index_select(hidden_states, 0, indices)


class SpyreCLSPool(CLSPool):
    """CLS via ``index_select`` (keeps upstream ``isinstance`` checks).

    Reads ``first_token_indices_gpu``, which the runner builds on the host. On a
    rectangle the runner sets it to the grid rows (sequence ``i`` at row
    ``i * extent``) and skips the unpad gather.
    """

    def __init__(self, defer_trim: bool = False) -> None:
        super().__init__()
        # Only a SpyreSequencePooler that will trim afterwards may set this;
        # see SpyreAllPool's identical note.
        self.defer_trim = defer_trim

    def forward(self, hidden_states, pooling_metadata):
        cursor = pooling_metadata.get_pooling_cursor()
        if cursor.is_partial_prefill():
            raise RuntimeError("partial prefill is not supported with CLS pooling")
        idx, n_rows = pad_row_count_to_bucket(cursor.first_token_indices_gpu)
        pooled = select_rows(hidden_states, idx)
        if self.defer_trim:
            return pooled
        return pooled[:n_rows] if pooled.shape[0] != n_rows else pooled


class SpyreLastPool(LastPool):
    """LAST via ``index_select``."""

    def __init__(self, defer_trim: bool = False) -> None:
        super().__init__()
        self.defer_trim = defer_trim

    def forward(self, hidden_states, pooling_metadata):
        cursor = pooling_metadata.get_pooling_cursor()
        idx, n_rows = pad_row_count_to_bucket(cursor_row_indices_cpu(cursor, last=True))
        pooled = select_rows(hidden_states, idx)
        if self.defer_trim:
            return pooled
        return pooled[:n_rows] if pooled.shape[0] != n_rows else pooled


@torch.compile(backend="inductor", dynamic=False)
def _mean_pool_row_mask_mul(hidden_states: torch.Tensor, row_mask: torch.Tensor) -> torch.Tensor:
    """``[T, H]`` hidden states times a ``[T, 1]`` 0/1 mask, zeroing each lane's pad rows.

    Chaining the reduce directly onto this product crashes the backend compiler
    (``dbo-opt``), so ``.contiguous()`` and the caller's ``.clone()`` keep a real
    boundary between the two kernels. The mask is per row, not ``[lanes, extent]``:
    the latter, broadcast across the hidden (stick) dim after a lane ``view``, has no
    restickify on Spyre.
    """
    return (hidden_states * row_mask).contiguous()


@torch.compile(backend="inductor", dynamic=False)
def _mean_pool_grid_reduce(prod: torch.Tensor, lens: torch.Tensor, extent: int) -> torch.Tensor:
    """fp32 round-trip mean (torch-spyre#2619) of the first ``len(lens)`` grid lanes.

    fp16 in, fp16 out, accumulating in fp32 in between; see ``SpyreMeanPool``.
    """
    grid = prod.view(-1, extent, prod.shape[-1])[: lens.shape[0]]
    return (grid.to(torch.float32).sum(dim=1) / lens).to(prod.dtype)


@torch.compile(backend="inductor", dynamic=False)
def _mean_pool_segment_matmul(weights: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """``[R, T]`` segment weights (``1/len`` over each request's rows) times ``[T, H]``.

    A bin-packed lane holds several requests, so the lane reduce does not apply. fp16: the
    device has no fp32 matmul, and the pre-scaled weights keep the partial sums small.
    """
    return torch.matmul(weights, hidden_states)


compile_guard.watch(_mean_pool_row_mask_mul, "mean-pool rectangle row mask")
compile_guard.watch(_mean_pool_grid_reduce, "mean-pool rectangle fp32 sum")
compile_guard.watch(_mean_pool_segment_matmul, "mean-pool packed segment matmul")


@dataclass
class SpyrePoolingCursor(PoolingCursor):
    """``PoolingCursor`` plus the rectangle extent; set only on a rectangular MEAN step."""

    spyre_grid_extent: int | None = None
    # Each request's first row, on a bin-packed step only.
    spyre_row_starts: list[int] | None = None


class SpyreMeanPool(MeanPool):
    """MEAN per rectangle lane on device; one packed D2H and the upstream reduce otherwise.

    On the rectangular path the runner leaves ``hidden_states`` as the grid (lane ``i``
    = sequence ``i``) and hands over a ``SpyrePoolingCursor``, so each lane reduces in
    place. The sum is torch-spyre#2619's fp16->fp32->sum->fp16 round trip inside one
    graph: a raw device fp32 sum is unsafe to move or cast (torch-spyre#2971), and an
    fp16-accumulator matmul loses precision over a deep reduction.

    Off the rectangular path (ragged steps, mixed-task batches) there is no grid, so
    the buffer goes to the host for ``MeanPool``.
    """

    def __init__(self, defer_trim: bool = False) -> None:
        super().__init__()
        self.defer_trim = defer_trim

    def forward(self, hidden_states, pooling_metadata):
        cursor = pooling_metadata.get_pooling_cursor()
        prompt_lens = cursor.prompt_lens_cpu.to(torch.int64)
        num_seqs = prompt_lens.numel()
        row_idx, n_rows = pad_row_count_to_bucket(torch.arange(num_seqs, dtype=torch.int64))
        extent = getattr(cursor, "spyre_grid_extent", None)

        if hidden_states.device.type != "spyre" or extent is None:
            # Upstream MeanPool assumes hidden_states.shape[0] == sum(prompt_lens). Crop
            # the trailing encoder pad after the D2H; on device it would be a
            # real-length gather, specialized per prompt length.
            hidden_states = convert(hidden_states, "cpu")
            total = int(prompt_lens.sum().item()) if num_seqs else 0
            if hidden_states.shape[0] > total:
                hidden_states = hidden_states[:total]
            pooled = super().forward(hidden_states, pooling_metadata)
            # Pad on the host too, so a device head still sees only bucket widths.
            return pooled[row_idx] if self.defer_trim and num_seqs else pooled

        device = hidden_states.device
        row_starts = getattr(cursor, "spyre_row_starts", None)
        if row_starts is not None:
            weights = torch.zeros(num_seqs, hidden_states.shape[0], dtype=torch.float32)
            for i, (start, n) in enumerate(zip(row_starts, prompt_lens.tolist())):
                weights[i, start : start + n] = 1.0 / max(n, 1)
            weights = convert(weights[row_idx].to(torch.float16), device)
            pooled = _mean_pool_segment_matmul(weights, hidden_states)
            if self.defer_trim:
                return pooled
            return pooled[:n_rows] if pooled.shape[0] != n_rows else pooled
        lanes = hidden_states.shape[0] // extent
        # A non-power-of-two grid can be narrower than the bucket; lanes past the real
        # count are dropped by the trim either way.
        bucket_lens = prompt_lens[row_idx][:lanes]
        lane_lens = torch.zeros(lanes, dtype=torch.int64)
        lane_lens[:num_seqs] = prompt_lens
        cols = torch.arange(extent, dtype=torch.int64)
        row_mask = (cols.unsqueeze(0) < lane_lens.unsqueeze(1)).reshape(-1, 1)
        mask = convert(row_mask.to(torch.float16), device)
        # clamp(min=1) makes a zero-length segment pool to 0 rather than upstream's
        # NaN (0/0); fine since pooling requests always have at least one token.
        lens = convert(bucket_lens.clamp(min=1).to(torch.float32).unsqueeze(1), device)

        prod = _mean_pool_row_mask_mul(hidden_states, mask).clone()
        pooled = _mean_pool_grid_reduce(prod, lens, extent)
        if self.defer_trim:
            return pooled
        return pooled[:n_rows] if pooled.shape[0] != n_rows else pooled


class SpyreSequencePooler(SequencePooler):
    """Runs the head on CLS/LAST/MEAN's bucket-padded rows; trims to the real count after.

    The poolers pad their row count to a power of two (``pad_row_count_to_bucket``).
    Trimming before the head would hand it the real count instead, so it would
    specialize per request count. Same trade as ``SpyreTokenPooler``.
    """

    def forward(self, hidden_states, pooling_metadata):
        pooled_data = self.pooling(hidden_states, pooling_metadata)
        params = pooling_metadata.pooling_params
        n_rows = len(params)
        head_metadata = pooling_metadata
        if len(pooled_data) != n_rows:
            # Upstream heads require one pooling param per row. Pad rows repeat the
            # last request's row, so they take its param too.
            head_metadata = copy.copy(pooling_metadata)
            head_metadata.pooling_params = params + params[-1:] * (len(pooled_data) - n_rows)
        pooled_data = self.head(pooled_data, head_metadata)
        return pooled_data[:n_rows] if len(pooled_data) != n_rows else pooled_data


class SpyreDispatchPooler(DispatchPooler):
    """``DispatchPooler`` that leaves ``hidden_states`` at its bucketed length.

    Upstream slices ``hidden_states`` down to the group's *real* token count
    before handing it to the sub-pooler (``DispatchPooler.forward``:
    ``hidden_states[token_offset : token_offset + num_group_tokens]``). On Spyre
    that makes ``select_rows``' ``index_select`` source shape track the prompt
    length, so ``torch.compile(dynamic=False)`` adds a specialization per distinct
    length and Dynamo rescans a growing guard chain on every later call —
    throughput decays as more distinct lengths are seen, which is why
    ``SpyrePoolingRunner.pool`` deliberately hands this a padded tensor in the
    first place. Undoing the slice here is what makes that intent hold.

    Safe because CLS and LAST address valid rows through cursor indices (CLS uses
    ``first_token_indices_gpu``; LAST derives indices from CPU counts), while MEAN
    masks each grid lane to its real length or crops to the real prefix on the
    host. None reads trailing padding.

    Only the single-task-group case is handled. With several groups each one
    starts at a nonzero token offset and upstream rebases the cursor's row
    indices onto its slice; without the slice those indices would need the offset
    added back instead, so anything else defers to upstream unchanged.
    """

    def forward(self, hidden_states, pooling_metadata):
        tasks = list(pooling_metadata.tasks)
        if (
            hidden_states.device.type != "spyre"
            or pooling_metadata.pooling_cursor is None
            or len(set(tasks)) != 1
        ):
            return super().forward(hidden_states, pooling_metadata)

        task = tasks[0]
        if not (pooler := self.poolers_by_task.get(task)):
            raise ValueError(
                f"Unsupported task: {task!r} Supported tasks: {self.get_supported_tasks()}"
            )
        # Mirror upstream's accumulation: a sub-pooler may return a stacked
        # tensor, which upstream flattens into one entry per request.
        outputs: list[torch.Tensor | None] = []
        outputs.extend(pooler(hidden_states, pooling_metadata))
        return outputs


class SpyreNormalize(PoolerNormalize):
    """L2 via ``rsqrt``; ``clamp_min`` missing. ``finfo.tiny`` keeps fp16 zeros."""

    def forward_chunk(self, pooled_data: torch.Tensor) -> torch.Tensor:
        if pooled_data.device.type != "spyre":
            return super().forward_chunk(pooled_data)

        eps = torch.finfo(pooled_data.dtype).tiny
        sumsq = pooled_data.pow(2).sum(-1, keepdim=True)
        return pooled_data * sumsq.add(eps).rsqrt()


class SpyreAllPool(AllPool):
    """Per-request rows via ``index_select``; ``torch.split`` gives unsafe views."""

    def __init__(
        self,
        enable_chunked_prefill: bool,
        defer_trim: bool = False,
        len_ladder: list[int] | None = None,
    ) -> None:
        nn.Module.__init__(self)
        self.enable_chunked_prefill = enable_chunked_prefill
        # Only a SpyreTokenPooler that will trim afterwards may set this; on its
        # own this class keeps AllPool's contract of one real-length chunk per
        # request, so an unpaired use cannot silently ship padded rows.
        self.defer_trim = defer_trim
        # Passed in from configure_pooling_for_spyre, which runs inside
        # load_model's set_current_vllm_config context. Resolving it here from
        # get_current_vllm_config() would not work: forward runs outside that
        # context (WorkerWrapperBase wraps __init__/init_device/
        # initialize_from_config, not execute_model), so the lookup raises and
        # the ladder would silently stay empty for the life of the process.
        # Empty means plain stick alignment, which still bounds the
        # specialization count but at every 64-multiple instead of the
        # powers of two.
        self.len_ladder = list(len_ladder) if len_ladder else []

    def forward(self, hidden_states, pooling_metadata):
        if self.enable_chunked_prefill:
            raise NotImplementedError(
                "chunked prefill is unsupported with token-level pooling on Spyre"
            )
        # Gather a bucketed row count, not the request's real token count: an
        # index sized on the real length makes index_select's output shape track
        # it, which adds a torch.compile specialization per distinct prompt
        # length and leaves Dynamo rescanning a growing guard chain on every
        # later call. Rows past the real length clamp to the last real row, so
        # they stay in bounds and cost only duplicate work; SpyreTokenPooler
        # drops them after the head, whose ops are all row-wise.
        counts = pooling_metadata.get_pooling_cursor().num_scheduled_tokens_cpu.tolist()
        out = []
        start = 0
        for n in counts:
            # n == 0 has no last real row to clamp onto (the clamp would index
            # start - 1), so it takes the plain path and yields an empty chunk.
            # Not reachable while chunked prefill is rejected, but the plain path
            # handled it and this keeps that.
            if self.defer_trim and n > 0:
                aligned = next_bucket(n, self.len_ladder)
                idx = start + torch.arange(aligned, dtype=torch.int64).clamp(max=n - 1)
            else:
                idx = torch.arange(start, start + n, dtype=torch.int64)
            out.append(select_rows(hidden_states, idx))
            start += n
        return out


class SpyreTokenPooler(TokenPooler):
    """Trim ``SpyreAllPool``'s bucketed rows back to real lengths, after the head.

    ``SpyreAllPool`` gathers a bucketed row count so ``index_select``'s shape does
    not track the request's token count. Every op in the token head is row-wise
    (``to(head_dtype)``, the ST projector, the last-dim slice, and
    normalize over ``dim=-1``), so the duplicate rows past the real length change
    nothing for the real ones and the head keeps running on device at a bucketed
    shape. They are dropped here instead, at the D2H every token-pooling output
    has to make anyway — a Spyre dim-0 slice view would not be safe.
    """

    def forward(self, hidden_states, pooling_metadata):
        pooled = super().forward(hidden_states, pooling_metadata)
        cursor = pooling_metadata.get_pooling_cursor()
        if cursor is None:
            return pooled
        counts = cursor.num_scheduled_tokens_cpu.tolist()
        trimmed: list[torch.Tensor | None] = []
        for item, n in zip(pooled, counts):
            if item is None:
                trimmed.append(item)
                continue
            # Unconditional, including when the shape already matches: skipping
            # the D2H for an item that happens to land on a bucket would leave
            # that one on device while its neighbours came back on CPU, and _pool
            # runs late_interaction_runner.postprocess_pooler_output before
            # copy_pooler_output_to_cpu. The runner caches the query with
            # output.clone(), keeping its device, and scoring rejects a
            # query/document device mismatch -- which a fixed-length query
            # against variable-length documents would hit routinely. convert
            # short-circuits a same-device call, so this is free on CPU.
            item = convert(item, "cpu")
            trimmed.append(item if item.shape[0] == n else item[:n])
        return trimmed


def _iter_modules(module: nn.Module):
    """``children()`` plus ``DispatchPooler.poolers_by_task``.

    That map is a plain dict, so ``modules()`` never yields the classify head.
    Its ``head_dtype`` stays the pooling default ``float32``, and
    ``pooled_data.to(float32)`` then runs on Spyre before the classifier GEMM.
    """
    seen: set[int] = set()
    stack = [module]
    while stack:
        current = stack.pop()
        if not isinstance(current, nn.Module) or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        stack.extend(current.children())
        task_poolers = getattr(current, "poolers_by_task", None)
        if task_poolers is not None:
            stack.extend(task_poolers.values())


def _downcast_module_to_fp16(module: nn.Module, spyre_device: torch.device) -> None:
    """On-device fp32→fp16 is staggered garbage (torch-spyre#2971); go via host."""
    for param in module.parameters(recurse=True):
        if param.dtype != torch.float32:
            continue
        # convert() detours a Spyre dtype change via the host (torch-spyre#2971).
        param.data = convert(param.data, spyre_device, torch.float16)


def _set_classifier_head_dtype(pooler: nn.Module) -> None:
    """Point classifier heads at fp16. Leave embed heads at their fp32 default."""
    for child in _iter_modules(pooler):
        if not isinstance(child, ClassifierPoolerHead | TokenClassifierPoolerHead):
            continue
        if child.head_dtype is not None:
            child.head_dtype = torch.float16


def prepare_fp32_head_for_spyre(
    model: nn.Module,
    pooler: nn.Module,
    spyre_device: torch.device,
    roots: list[nn.Module],
) -> None:
    """Downcast classifier weights to fp16; Spyre has no fp32 matmul (torch-spyre#1794).

    ``roots`` is the list ``configure_pooling_for_spyre`` already built. Only
    those modules are downcast. An embed projector that shares the
    ``DispatchPooler`` stays fp32 and keeps the CPU cast in its own head.
    """
    _set_classifier_head_dtype(pooler)
    for root in roots:
        _downcast_module_to_fp16(root, spyre_device)
    if getattr(model, "head_dtype", None) is not None:
        model.head_dtype = torch.float16


def _match_weight(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Convert ``x`` to ``weight``'s device/dtype, via the host for a Spyre target."""
    if x.device == weight.device and x.dtype == weight.dtype:
        return x
    if weight.device.type == "spyre":
        return convert(x, weight.device, weight.dtype)
    return x.to(device=weight.device, dtype=weight.dtype)


class SpyreClassifierLinear(nn.Linear):
    """Classifier Linear: decoder-style ``x @ Wᵀ`` on Spyre, bias in the same op.

    Isolated ``F.linear`` of a CLS row lowers as fp32 ``batchmatmul``. Store
    ``Wᵀ`` like the decoder and pad short rows. Bias stays in ``spyre_linear_t``,
    the same on-device add every decoder linear uses, so a RoBERTa dense → tanh
    → out_proj chain does not bounce through the host. Activations must already
    be fp16; a leftover fp32 row is cast on the host so the matmul stays fp16.
    """

    @classmethod
    def convert(cls, linear: nn.Linear) -> SpyreClassifierLinear:
        orig_device = linear.weight.device
        w = linear.weight.data
        if orig_device.type == "spyre":
            w = convert(w, "cpu")
        weight_t = w.t().contiguous()
        if orig_device.type == "spyre":
            weight_t = convert(weight_t, orig_device)
        else:
            weight_t = weight_t.to(device=orig_device)
        linear.__class__ = cls
        linear.weight = nn.Parameter(weight_t, requires_grad=False)
        return cast(SpyreClassifierLinear, linear)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        x = _match_weight(input, weight)
        return spyre_linear_t(x, weight, self.bias, pad_rows=True)


@torch.compile(backend="inductor", dynamic=False)
def _roberta_classifier_head_kernel(
    x: torch.Tensor,
    dense_wt: torch.Tensor,
    dense_b: torch.Tensor,
    out_wt: torch.Tensor,
    out_b: torch.Tensor,
) -> torch.Tensor:
    """Fused ``dense -> tanh -> out_proj`` for a RoBERTa-style classifier head.

    Row count is constant across both matmuls (CLS pooling leaves one row per
    request), so the short-row pad/slice (torch-spyre#4032) happens once here
    instead of once per ``spyre_linear_t`` call.
    """
    rows = x.shape[0]
    if 0 < rows < _PAD_ROWS:
        x = F.pad(x, (0, 0, 0, _PAD_ROWS - rows))
    h = torch.tanh(torch.matmul(x, dense_wt) + dense_b)
    out = torch.matmul(h, out_wt) + out_b
    if 0 < rows < _PAD_ROWS:
        out = out[:rows]
    return out


compile_guard.watch(_roberta_classifier_head_kernel, "roberta classifier head")


class SpyreRobertaClassificationHead(nn.Module):
    """Class-swap target for vLLM's ``RobertaClassificationHead``: one fused call.

    ``dense``/``out_proj`` stay ``SpyreClassifierLinear`` instances (their weight
    storage is reused directly); only this module's own ``forward`` bypasses their
    individual ``forward`` in favor of one compiled kernel.
    """

    dense: SpyreClassifierLinear
    out_proj: SpyreClassifierLinear

    @classmethod
    def convert(cls, head: RobertaClassificationHead) -> SpyreRobertaClassificationHead:
        SpyreClassifierLinear.convert(head.dense)
        SpyreClassifierLinear.convert(head.out_proj)
        head.__class__ = cls
        return cast(SpyreRobertaClassificationHead, head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dense, out_proj = self.dense, self.out_proj
        x = _match_weight(x, dense.weight)
        return _roberta_classifier_head_kernel(
            x, dense.weight, dense.bias, out_proj.weight, out_proj.bias
        )


def _classifier_roots(model: nn.Module) -> list[nn.Module]:
    """Classifier modules even when not registered in ``_modules``.

    ``_iter_modules`` yields ``model`` first and follows ``pooler``, including
    a ``DispatchPooler``'s ``poolers_by_task`` dict.
    """
    roots: dict[int, nn.Module] = {}
    for parent in _iter_modules(model):
        classifier = getattr(parent, "classifier", None)
        if isinstance(classifier, nn.Module):
            roots[id(classifier)] = classifier
    return list(roots.values())


def patch_classifier_linears_for_spyre(roots: list[nn.Module]) -> int:
    """Convert every ``nn.Linear`` under a classifier, in place.

    A ``RobertaClassificationHead`` root gets its ``dense``/``out_proj`` pair
    fused into one compiled call instead (``SpyreRobertaClassificationHead``) --
    see its docstring for why.
    """
    n = 0
    for root in roots:
        if isinstance(root, RobertaClassificationHead):
            SpyreRobertaClassificationHead.convert(root)
            n += 2
            continue
        candidates = [root] if isinstance(root, nn.Linear) else list(root.modules())
        for child in candidates:
            if type(child) is nn.Linear:
                SpyreClassifierLinear.convert(child)
                n += 1
    return n


class SpyreCpuClassifier(nn.Module):
    """D2H wrapper for a classifier the model applies in its own forward.

    Token-classification models call ``self.classifier`` themselves, so moving it
    to CPU with the pooler leaves it receiving Spyre activations.
    """

    def __init__(self, classifier: nn.Module) -> None:
        super().__init__()
        self.classifier = classifier
        self.param_dtype = next(classifier.parameters()).dtype

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.classifier(convert(hidden_states, "cpu").to(self.param_dtype))


def run_pooling_tail_on_cpu(model: nn.Module, pooler: nn.Module) -> None:
    """Move pooler and classifier to CPU, wrapping a model-applied classifier."""
    pooler.to("cpu")
    classifier = getattr(model, "classifier", None)
    if classifier is None or isinstance(classifier, SpyreCpuClassifier):
        return
    # A reranker head owns the classifier and applies it after the pooler moves;
    # anything else is applied by the model itself and needs the D2H wrapper.
    owned = any(getattr(m, "classifier", None) is classifier for m in pooler.modules())
    classifier.to("cpu")
    if owned:
        return
    # An on-device fp16->fp32 cast returns wrong data, so neutralize the model's
    # head_dtype cast and upcast on the host instead.
    if getattr(model, "head_dtype", None) is not None:
        model.head_dtype = torch.float16
    model.classifier = SpyreCpuClassifier(classifier)


def _module_has_float32_params(module: nn.Module) -> bool:
    return any(p.dtype == torch.float32 for p in module.parameters())


def patch_normalize_for_spyre(pooler: nn.Module) -> int:
    """Replace ``PoolerNormalize`` with ``SpyreNormalize``.

    Walks with ``_iter_modules`` so a ``DispatchPooler``'s ``poolers_by_task``
    dict is visible. Snapshot first: the walk must not follow a child this
    loop has just replaced.
    """
    num_patched = 0
    for module in list(_iter_modules(pooler)):
        for name, child in list(module.named_children()):
            if isinstance(child, PoolerNormalize) and not isinstance(child, SpyreNormalize):
                setattr(module, name, SpyreNormalize())
                num_patched += 1
    return num_patched


def patch_embedding_heads_for_spyre(pooler: nn.Module) -> int:
    """Swap ``EmbeddingPoolerHead`` so fp32 ``head_dtype`` cast runs on CPU.

    Same ``_iter_modules`` walk as ``patch_normalize_for_spyre``.
    """
    num_patched = 0
    for module in list(_iter_modules(pooler)):
        for name, child in list(module.named_children()):
            if isinstance(child, EmbeddingPoolerHead) and not isinstance(
                child, SpyreEmbeddingPoolerHead
            ):
                setattr(
                    module,
                    name,
                    SpyreEmbeddingPoolerHead(
                        projector=child.projector,
                        head_dtype=child.head_dtype,
                        activation=child.activation,
                    ),
                )
                num_patched += 1
    return num_patched


def patch_pooler_for_spyre(
    pooler: nn.Module, len_ladder: list[int] | None = None
) -> tuple[int, list[str]]:
    """Install Spyre CLS, LAST, MEAN, and token AllPool. Returns ``(n_patched, unsupported)``.

    A pooler class this does not recognise is reported as unsupported rather than
    ignored: returning ``(0, [])`` for it made it invisible to both of
    ``configure_pooling_for_spyre``'s gates, so a DispatchPooler with one patched
    sub-pooler and one unrecognised one passed, and the SpyreDispatchPooler swap
    then handed the unrecognised one padded ``hidden_states``.
    """
    num_patched = 0
    unsupported: list[str] = []

    if isinstance(pooler, SequencePooler):
        pooling = pooler.pooling
        if isinstance(pooling, SpyreCLSPool | SpyreLastPool | SpyreMeanPool):
            num_patched += 1  # already swapped (shared under DispatchPooler)
        elif isinstance(pooling, CLSPool):
            pooler.pooling = SpyreCLSPool()
            num_patched += 1
        elif isinstance(pooling, LastPool):
            pooler.pooling = SpyreLastPool()
            num_patched += 1
        elif isinstance(pooling, MeanPool):
            pooler.pooling = SpyreMeanPool()
            num_patched += 1
        elif isinstance(pooling, SequencePoolingMethod):
            unsupported.append(type(pooling).__name__)
        # Bucketing the pool is only safe when something trims afterwards, so
        # the two are switched on together and never independently (mirrors
        # SpyreAllPool/SpyreTokenPooler below).
        pooling_types = SpyreCLSPool | SpyreLastPool | SpyreMeanPool
        if isinstance(pooler.pooling, pooling_types) and type(pooler) is SequencePooler:
            pooler.__class__ = SpyreSequencePooler
            pooler.pooling.defer_trim = True
    elif isinstance(pooler, TokenPooler):
        pooling = pooler.pooling
        if isinstance(pooling, SpyreAllPool):
            num_patched += 1
        elif type(pooling) is AllPool:
            pooler.pooling = SpyreAllPool(pooling.enable_chunked_prefill, len_ladder=len_ladder)
            num_patched += 1
        else:
            unsupported.append(type(pooling).__name__)
        # Bucketing the gather is only safe when something trims afterwards, so
        # the two are switched on together and never independently.
        if isinstance(pooler.pooling, SpyreAllPool) and type(pooler) is TokenPooler:
            pooler.__class__ = SpyreTokenPooler
            pooler.pooling.defer_trim = True
    elif isinstance(pooler, DispatchPooler):
        for sub in pooler.poolers_by_task.values():
            sub_patched, sub_unsupported = patch_pooler_for_spyre(sub, len_ladder)
            num_patched += sub_patched
            unsupported.extend(sub_unsupported)
    else:
        unsupported.append(type(pooler).__name__)

    return num_patched, unsupported


def configure_pooling_for_spyre(
    model: nn.Module, spyre_device: torch.device, len_ladder: Sequence[int] | None = None
) -> bool:
    """Patch CLS/LAST/MEAN/token AllPool. True if hidden states stay on Spyre.

    CLS/LAST gather on device. MEAN reduces each rectangle lane on device and
    falls back to a host reduce off the rectangular path -- see ``SpyreMeanPool``.
    Classifier / reranker heads are downcast to fp16 (no native fp32 matmul,
    torch-spyre#1794). False if the pooling method is unknown.

    ``len_ladder`` is ``encoder_len_ladder``: the declared padded prompt lengths (powers
    of two from one stick to ``max_model_len``), which are the only per-request widths
    ``SpyreAllPool``'s bucketed gather can see. Not the body's ``compile_sizes``, which is
    one entry. Passed in rather than re-derived here because only the caller is guaranteed
    to run inside a ``set_current_vllm_config`` context; without it token pooling falls
    back to plain stick alignment.
    """
    pooler = getattr(model, "pooler", None)
    if pooler is None:
        logger.info("Pooling: model has no pooler; leaving outputs on CPU")
        return False

    ladder = sorted(set(len_ladder)) if len_ladder else []
    num_patched, unsupported = patch_pooler_for_spyre(pooler, ladder)
    if unsupported or num_patched == 0:
        reason = ", ".join(sorted(set(unsupported))) if unsupported else type(pooler).__name__
        logger.info(
            "Pooling: %s has no Spyre path; running the pooler on CPU",
            reason,
        )
        run_pooling_tail_on_cpu(model, pooler)
        return False

    classifier = getattr(model, "classifier", None)
    token_level = any(isinstance(m, SpyreAllPool) for m in pooler.modules())
    if token_level and not ladder:
        logger.warning(
            "Pooling: token pooling got no declared prompt lengths, so its gather "
            "rounds row counts to every 64-multiple rather than to the declared "
            "lengths, compiling more shapes than necessary"
        )
    roots = _classifier_roots(model)
    n_classifier_gemms = 0
    if token_level or roots:
        prepare_fp32_head_for_spyre(model, pooler, spyre_device, roots)
        n_classifier_gemms = patch_classifier_linears_for_spyre(roots)
        if n_classifier_gemms:
            logger.info(
                "Pooling: downcast %d classifier Linear(s) to fp16 (GEMM and bias on Spyre)",
                n_classifier_gemms,
            )

    # Leftover fp32 (embed projector, no classifier) still has no Spyre matmul.
    fp32_head = _module_has_float32_params(pooler) or (
        classifier is not None and _module_has_float32_params(classifier)
    )
    if fp32_head:
        run_pooling_tail_on_cpu(model, pooler)
        logger.info("Pooling: leftover FP32 weights have no Spyre matmul; running pooler on CPU")
        return False

    num_norm = patch_normalize_for_spyre(pooler)
    num_heads = patch_embedding_heads_for_spyre(pooler)
    # Keep hidden_states bucketed through the dispatcher; see SpyreDispatchPooler.
    if type(pooler) is DispatchPooler:
        pooler.__class__ = SpyreDispatchPooler
    staying = ["hidden states"]
    if classifier is not None:
        staying.append("classifier")
    logger.info(
        "Pooling: %s stay on %s (%d method(s), %d normalize, %d embed heads, %d classifier GEMMs)",
        ", ".join(staying),
        spyre_device,
        num_patched,
        num_norm,
        num_heads,
        n_classifier_gemms,
    )
    return True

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

"""Paged KV-cache attention backend for Spyre: a dense head-major page tensor and online softmax.

A page is stored as ``[num_kv_heads, block_size, head_size]``, which needs no permute before
the matmuls and pays for it in the KV write, whose per-token destinations are one head apart
rather than contiguous. Every decode row, one sequence included, runs ``batched_decode``,
which gathers whole LX-resident pages; ``page_attn_prefill`` serves the per-sequence loop.
"""

import contextlib
import functools
import math
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, TypeVar, cast

import torch
from torch.fx.experimental import _config as fx_config
from vllm.config import VllmConfig, get_current_vllm_config, get_current_vllm_config_or_none
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import is_global_first_rank
from vllm.logger import init_logger
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
    max_decode_query_len,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from spyre_inference import envs
from spyre_inference.custom_ops.utils import convert, row_outermost_layout
from spyre_inference.v1.attention import attn_layer
from spyre_inference.v1.attention.ops.batched_decode import (
    batched_decode_kernel,
    pack_multi_query,
    unpack_multi_query,
)
from spyre_inference.v1.attention.ops.layout import (
    INT32_ELEMS_PER_STICK,
    head_major_kv_layout,
    temporary_chunk_major_page_index_layout,
)
from spyre_inference.v1.attention.ops.page_attn_prefill import (
    page_attn_prefill_kernel,
)
from spyre_inference.v1.attention.ops.reshape_and_cache import (
    reshape_and_cache_kernel,
)
from spyre_inference.v1.attention.spyre_attn_bucketer import (
    PREFILL_PAGE_GRANULARITY,
    BatchedDecodePlan,
    DynamicRange,
    SharedSlotPlan,
    SpyreAttnBatchedDecodeBucket,
    SpyreAttnBucket,
    SpyreAttnBucketer,
    calls_cost,
)
from spyre_inference.v1.worker import compile_guard

if TYPE_CHECKING:
    from spyre_inference.v1.attention.backends.spyre_encoder_attn import (
        EncoderGroupPlan,
        EncoderRectPlan,
    )

logger = init_logger(__name__)

# Attention types with no KV cache, served by the encoder path.
ENCODER_ATTN_TYPES = (AttentionType.ENCODER, AttentionType.ENCODER_ONLY)

# When set, wraps forward(), _online_softmax_attention() and the batched
# decode K/V/mask gather blocks in torch.profiler.record_function spans for
# kineto trace capture. Off by default: the spans are not free, so a profiled
# run is not wall-clock comparable to a default one.
_ATTN_PROFILING = envs.SPYRE_ATTN_PROFILING


def _record_function(name: str):
    def decorator(fn):
        if not _ATTN_PROFILING:
            return fn

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with torch.profiler.record_function(name):
                return fn(*args, **kwargs)

        return wrapper

    return decorator


@contextlib.contextmanager
def _record_block(name: str):
    """Gated counterpart to _record_function for inline blocks.

    Same SPYRE_ATTN_PROFILING gate; a no-op when profiling is off so the
    span carries no cost on the default path.
    """
    if not _ATTN_PROFILING:
        yield
        return
    with torch.profiler.record_function(name):
        yield


# What one extra grouped dispatch costs, in kernel chunks. The groups chosen barely change
# between 0 and 4, at either granite-8b TP1 or TP4 head counts, so it is not a knob.
_GROUP_DISPATCH_CHUNKS: int = 2
# Verification-shaped requests the batched verify path left to the per-sequence loop, per
# KV cache group (keyed by its first layer name). Diagnostics only; counts include the few
# warmup variant builds.
_VERIFY_FALLBACKS: dict[str, Counter[str]] = {}
_VERIFY_FALLBACK_LOG_STEPS = 1000


@dataclass
class BatchedDecodeGroup:
    num_seqs: int
    rows_cpu: torch.Tensor
    padded_num_seqs: int
    blocks_per_chunk: int
    padded_batch_blocks: int
    rep_row_ids_cpu: torch.Tensor
    chunk_page_ids_cpu: torch.Tensor
    mask_by_chunk_cpu: torch.Tensor
    chunk_range: DynamicRange | None
    shared_slot_seqs: int | None = None
    slot_onehot_cpu: torch.Tensor | None = None
    rows_dev: torch.Tensor | None = None
    metadata: "SpyreAttentionMetadata | None" = None


class SpyrePagedKVCache(NamedTuple):
    """Per-layer paged KV cache for the Spyre backend.

    Each field is one dense [num_blocks, num_kv_heads, block_size, head_size] tensor on
    the Spyre device, the shape `SpyreAttentionBackend.get_kv_cache_shape` advertises.

    NamedTuple (not dataclass) because it is a tuple at runtime, so unpacking
    (`k_pages, v_pages = cache`) traces cleanly under Dynamo without relying on
    attribute access on a custom object.

    Allocated by the runner's KV cache init (`v1/worker/spyre/kv_cache.py`) and
    consumed by `SpyreAttentionImpl.forward`. vLLM's `bind_kv_cache` types
    the relay path as `dict[str, torch.Tensor]`; see the suppression at the
    `bind_kv_cache(...)` call site for why that type-hole is benign.
    """

    k_pages: torch.Tensor
    v_pages: torch.Tensor


def _to_device_with_page_range(
    host: torch.Tensor, page_range: DynamicRange, device: torch.device
) -> torch.Tensor:
    """Copy ``host``, one row per page, to ``device`` with a dynamic page count.

    The device buffer is allocated for ``page_range["max"]`` pages, so every page count
    gets the same device layout and reuses one compiled kernel. The full buffer is
    copied and then shrunk to ``host``'s length, since copying only part of it is several
    times slower (torch-spyre#6026).
    """
    # CPU unit tests run this path too, and only a copy to Spyre takes `dynamic=`.
    if device.type != "spyre":
        return convert(host, device=device)
    padded = host.new_zeros((page_range["max"], *host.shape[1:]))
    padded[: host.shape[0]] = host
    return convert(padded, device=device, dynamic={0: page_range}).resize_(host.shape)


def _mirror_mask_stack(
    attn_metadata: "SpyreAttentionMetadata", seq_idx: int, device: torch.device
) -> torch.Tensor:
    """Return one sequence's device mask stack, mirroring it at most once per step."""
    stacks_cpu = attn_metadata.attention_mask_stacks
    assert stacks_cpu is not None, "attention_mask_stacks must come from the metadata builder"
    stack_cpu = stacks_cpu[seq_idx]
    assert stack_cpu.numel(), "an empty mask stack must be skipped before mirroring"

    stacks_device = attn_metadata.attention_mask_stacks_device
    if stacks_device is None:
        stacks_device = [None] * attn_metadata.num_seqs
        attn_metadata.attention_mask_stacks_device = stacks_device

    stack_device = stacks_device[seq_idx]
    if stack_device is None:
        _, query_rows, block_size = stack_cpu.shape
        # Singleton strides must match between recorded and serving masks.
        stack_cpu = stack_cpu.contiguous().as_strided(
            stack_cpu.shape, (query_rows * block_size, block_size, 1)
        )
        page_range = attn_metadata.seq_page_range(seq_idx)
        if page_range is not None and device.type == "spyre":
            # Pages outermost make the real pages a prefix of the reservation, so only they
            # are copied; the default layout scatters them (torch-spyre#6026).
            layout = row_outermost_layout(
                (page_range["max"], query_rows, block_size), stack_cpu.dtype
            )
            stack_device = convert(
                stack_cpu, device=device, device_layout=layout, dynamic={0: page_range}
            )
        else:
            # `convert` copies, so even a nonzero-offset host view arrives contiguous at
            # offset 0, ready for an in-graph dim-0 slice.
            stack_device = convert(stack_cpu, device=device)
        stacks_device[seq_idx] = stack_device
    return stack_device


def _build_query_row_tables(
    attn_metadata: "SpyreAttentionMetadata", device: torch.device
) -> list[torch.Tensor]:
    """Build query gather/dest row tables for the whole batch.

    Each row is converted on its own rather than as a row of one 2-D table:
    slicing a batched device tensor hits spyre::copy_from_d2d, which recompiles
    per (shape, src_off, dst_off).
    """
    num_seqs = attn_metadata.num_seqs
    starts = attn_metadata.query_start_loc[:num_seqs].cpu()
    lens = attn_metadata.query_start_loc[1 : num_seqs + 1].cpu() - starts
    aligned_query_lens = attn_metadata.aligned_query_lens
    tables = []
    for s, aligned in enumerate(aligned_query_lens):
        # Width the recorder traced for this query length, not the batch max.
        last_real = max(int(lens[s]) - 1, 0)
        row = (starts[s] + torch.arange(aligned).clamp(max=last_real)).to(torch.int32)
        tables.append(convert(row, device=device))
    return tables


def _walked_pages(
    page_index_table: torch.Tensor,
    mask_stack: torch.Tensor,
    page_range: DynamicRange | None,
) -> int:
    """Return the number of pages the kernel loops over, ``page_index_table``'s length.

    With a ``page_range`` that length is symbolic during tracing. The checks give the
    compiler its bounds, tell it that ``mask_stack`` has the same length and, with a
    granularity above 1, that the length is a multiple of it. One compiled kernel then
    runs every page count in the range.
    """
    num_blocks = page_index_table.shape[0]
    if page_range is not None:
        torch._check(num_blocks >= page_range["min"])
        torch._check(num_blocks <= page_range["max"])
        torch._check(mask_stack.shape[0] == num_blocks)
        if page_range["granularity"] > 1:
            torch._check(num_blocks % page_range["granularity"] == 0)
    return num_blocks


def page_attn_prefill(
    *,
    page_index_table: torch.Tensor,
    mask_stack: torch.Tensor,
    page_range: DynamicRange | None,
    **kwargs: Any,
) -> torch.Tensor:
    """Run ``page_attn_prefill_kernel`` over every page in ``page_index_table``."""
    return page_attn_prefill_kernel(
        page_index_table=page_index_table,
        mask_stack=mask_stack,
        num_blocks=_walked_pages(page_index_table, mask_stack, page_range),
        **kwargs,
    )


def batched_decode(
    *,
    chunk_page_ids: torch.Tensor,
    mask_by_chunk: torch.Tensor,
    chunk_range: DynamicRange | None,
    slot_onehot: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Run ``batched_decode_kernel`` once per chunk in ``chunk_page_ids``."""
    # The kernel loops over chunks the way the per-sequence kernels loop over pages, so
    # the same checks bound a dynamic chunk count.
    _walked_pages(chunk_page_ids, mask_by_chunk, chunk_range)
    return batched_decode_kernel(
        chunk_page_ids=chunk_page_ids,
        mask_by_chunk=mask_by_chunk,
        entry_local=(
            slot_onehot is not None or chunk_range is not None or chunk_page_ids.shape[0] > 1
        ),
        slot_onehot=slot_onehot,
        **kwargs,
    )


def _compile_with_dynamic_count(
    fn: Callable[..., torch.Tensor], range_arg: str
) -> Callable[..., torch.Tensor]:
    """``torch.compile`` ``fn``, whose trip count may vary over its ``range_arg`` range.

    Dynamo traces a size of 1 as a constant, so a graph traced at another size guards the
    count at 2 or more and recompiles for one page or chunk. With a range, ``fn`` therefore
    traces size-obliviously: the count starts at 0 and only the range's own checks bound
    it. The count is the only size these kernels leave dynamic. The inductor caches do not
    key on this setting, so an artifact traced without it keeps the floor.
    """
    compiled = torch.compile(fn, dynamic=False, fullgraph=True)

    @functools.wraps(fn)
    def run(**kwargs: Any) -> torch.Tensor:
        if kwargs[range_arg] is None:
            return compiled(**kwargs)
        with fx_config.patch(backed_size_oblivious=True):
            return compiled(**kwargs)

    return run


# Attention compiles separately from the model's fullgraph capture, which can't
# hold the per-sequence Python loop around these. ``for_each_tile`` needs fullgraph.
# Compiled even under --enforce-eager: the eager page gather fails (torch-spyre#4334).
_page_attn_prefill_compiled = _compile_with_dynamic_count(page_attn_prefill, "page_range")
_batched_decode_compiled = _compile_with_dynamic_count(batched_decode, "chunk_range")


# Compiled: eager index_copy_ rejects the int32 row index that convert() uploads.
def _scatter_rows_kernel(dst: torch.Tensor, rows: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    dst.index_copy_(0, rows, src[: rows.shape[0]])
    return dst


_scatter_rows_compiled = torch.compile(_scatter_rows_kernel, dynamic=False)

# Compiled: eager index_copy_ rejects the int32 rows that convert() uploads, and the
# pack's permute must stay in-graph. The verify path chains three compiled artifacts
# (pack / the batched walk / the unpack): the fused single graph trips an assertion
# inside torch-spyre's compiler (bench_probe_5b), so the chain is the shipping shape.
_pack_multi_query_compiled = torch.compile(pack_multi_query, dynamic=False, fullgraph=True)
_unpack_multi_query_compiled = torch.compile(unpack_multi_query, dynamic=False, fullgraph=True)


def _without_sdsc_reuse(fn):
    """Compile ``fn`` with one SDSC per op: reusing one in a bundle that scatters faults
    the card (torch-spyre#7169), which the fp8 store hits. Scoped to this graph so other
    compiles keep reuse. The kernel cache is bypassed too: its key ignores sdsc_cache.
    Probe: test_spyre_fp8_store_with_sdsc_reuse_faults."""

    @functools.wraps(fn)
    def run(*args, **kwargs):
        from torch_spyre._inductor import config as spyre_config

        with spyre_config.patch(sdsc_cache=False, spyre_kernel_cache=False):
            return fn(*args, **kwargs)

    return run


# Warmup's recorder covers these, so a compile afterwards is a coverage gap.
compile_guard.watch(page_attn_prefill, "page attention prefill kernel")
compile_guard.watch(batched_decode, "batched decode kernel")
compile_guard.watch(pack_multi_query, "batched verify pack")
compile_guard.watch(unpack_multi_query, "batched verify unpack")
compile_guard.watch(_scatter_rows_kernel, "grouped decode store")
compile_guard.watch(reshape_and_cache_kernel, "reshape_and_cache kernel")

# Stored as float8_e4m3fn with one per-tensor (k_scale, v_scale) pair per layer.
FP8_KV_CACHE_DTYPES = ("fp8", "fp8_e4m3")

_SPYRE_CORES = 32
_LX_ATTN_CORES = 8
_PAGE_GROUP = 8
_PAGE_GROUP_MAX_QUERY_WIDTH = 1024
_T = TypeVar("_T")
_F = TypeVar("_F", bound=Callable[..., Any])


def _groups_prefill_pages(num_heads: int, head_size: int) -> bool:
    # Measured: grouping helps every shape up to num_heads * head_size = 1024 and regresses some
    # beyond it.
    return num_heads * head_size <= _PAGE_GROUP_MAX_QUERY_WIDTH


def _prefill_page_group(num_blocks: int, num_heads: int, head_size: int) -> int:
    if not _groups_prefill_pages(num_heads, head_size):
        return 1
    # A divisor of num_blocks itself, which need not be a multiple of the group. At most a
    # quarter of it: a group over most of a short context is slower.
    return math.gcd(_PAGE_GROUP, num_blocks, max(1, num_blocks // 4))


def _prefill_page_group_for_range(page_range: DynamicRange, num_heads: int, head_size: int) -> int:
    """Return the prefill page group for a page range: a divisor of its granularity, so it
    divides every page count in the range."""
    if not _groups_prefill_pages(num_heads, head_size):
        return 1
    return math.gcd(_PAGE_GROUP, page_range["granularity"])


def _lx_max_cores(output_units: int) -> int:
    """Core cap for one LX attention compile, 0 for uncapped.

    Capping is needed only when the bmm's output axes (num_kv_heads * padded_query_len)
    cannot fill the cores alone, since filling them then means K-splitting the reduction
    and a gather cannot mirror a split on a value table's data dim.
    """
    override = envs.SPYRE_ATTN_MAX_CORES
    if override:
        return override
    return 0 if output_units >= _SPYRE_CORES else _LX_ATTN_CORES


def _run_with_capped_cores(output_units: int, fn: Callable[..., _T], /, *args, **kwargs) -> _T:
    # work_division reads config.sencores per compile, which is what keeps the rest of
    # the model uncapped.
    max_cores = _lx_max_cores(output_units)
    if not max_cores:
        return fn(*args, **kwargs)
    from torch_spyre._inductor import config as ts_config

    def run():
        ts_config.sencores = max_cores
        return fn(*args, **kwargs)

    # Config overrides are context-local; leave the caller's unset state intact.
    return copy_context().run(run)


def _page_index_tables(
    block_table: torch.Tensor,
    num_active: list[int],
    active_block_indices: list[list[int]] | None,
    real_num_blocks: list[int],
) -> list[torch.Tensor]:
    tables = []
    for s, n in enumerate(num_active):
        if active_block_indices is not None:
            blocks_s = active_block_indices[s]
        else:
            # Pad with the last real page, as forward() does: rounding the count up to
            # the range's minimum or granularity, or to the num_blocks bucket, can take
            # it past the block table's width.
            real = real_num_blocks[s]
            blocks_s = list(range(real)) + [real - 1] * (n - real)
        table = torch.zeros(n, INT32_ELEMS_PER_STICK, dtype=torch.int32)
        table[:, 0] = block_table[s, blocks_s]
        tables.append(table)
    return tables


def _chunk_page_ids(
    members: list[int],
    b_seqs: int,
    padded_batch_blocks: int,
    decode_blocks: list[int],
    block_table: torch.Tensor,
    active_block_indices: list | None,
) -> torch.Tensor:
    """[padded_batch_blocks, b_seqs] page IDs, block-slot major; padding gathers page 0."""
    n = len(members)
    block_ids_padded = torch.zeros(padded_batch_blocks, b_seqs, dtype=torch.int32)
    bt = block_table[members].to(torch.int32)
    if active_block_indices is None:
        n_use_list = [min(nb, padded_batch_blocks) for nb in decode_blocks]
        w = min(padded_batch_blocks, bt.shape[1])
        cols = torch.arange(w)
        in_range = cols.unsqueeze(0) < torch.tensor(n_use_list, dtype=torch.int64).unsqueeze(1)
        block_ids_padded[:w, :n] = (bt[:, :w] * in_range).t()
    else:
        # Position i is the i-th ACTIVE block, matching the mask tiles.
        for s, m in enumerate(members):
            abs_blocks = active_block_indices[m]
            n_use = min(len(abs_blocks), padded_batch_blocks)
            for b, abs_b in enumerate(abs_blocks[:n_use]):
                block_ids_padded[b, s] = bt[s, abs_b]
    return block_ids_padded


def _shared_slot_page_ids(
    members: list[int],
    plan: SharedSlotPlan,
    slots: int,
    blocks_per_seq: list[int],
    block_table: torch.Tensor,
    active_block_indices: list | None,
) -> torch.Tensor:
    """[plan.num_chunks * slots, 1] page IDs: member i's pages fill its plan.slots[i]
    consecutive slots, chunk by chunk; a spare slot gathers page 0."""
    page_ids = torch.zeros(plan.num_chunks, slots, dtype=torch.int32)
    first = 0
    for m, width in zip(members, plan.slots, strict=True):
        n_blocks = blocks_per_seq[m]
        # Position i is the i-th ACTIVE block, matching the mask tiles.
        cols = slice(n_blocks) if active_block_indices is None else active_block_indices[m]
        seq_pages = torch.zeros(plan.num_chunks * width, dtype=torch.int32)
        seq_pages[:n_blocks] = block_table[m, cols]
        page_ids[:, first : first + width] = seq_pages.reshape(plan.num_chunks, width)
        first += width
    return page_ids.reshape(plan.num_chunks * slots, 1)


# Until vLLM's V2 runner reuses metadata for every builder that sets
# supports_update_block_table, not only for Mamba groups (vllm-project/vllm#70132).
# Then delete this, reuse_metadata_across_groups and SpyreDefaultModelState.prepare_attn.
_reused_metadata: ContextVar[dict | None] = ContextVar("spyre_reused_metadata", default=None)


@contextlib.contextmanager
def reuse_metadata_across_groups() -> Iterator[None]:
    """Within the scope, build() derives a builder's metadata from the one an earlier
    builder of the same spec and type built, as vLLM's build_attn_metadata would."""
    token = _reused_metadata.set({})
    try:
        yield
    finally:
        _reused_metadata.reset(token)


def _reuses_metadata_across_groups(build: _F) -> _F:
    @functools.wraps(build)
    def wrapper(
        self: "SpyreAttentionMetadataBuilder",
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        per_seq_only: bool = False,
        **kwargs: Any,
    ) -> "SpyreAttentionMetadata":
        reused = _reused_metadata.get()
        if reused is None or per_seq_only or not self.supports_update_block_table:
            return build(
                self, common_prefix_len, common_attn_metadata, fast_build, per_seq_only, **kwargs
            )
        key = (self.kv_cache_spec, type(self), self.sliding_window)
        if key in reused:
            return self.update_block_table(
                reused[key],
                common_attn_metadata.block_table_tensor,
                common_attn_metadata.slot_mapping,
            )
        reused[key] = build(self, common_prefix_len, common_attn_metadata, fast_build, **kwargs)
        return reused[key]

    return cast(_F, wrapper)


@dataclass
class SpyreAttentionMetadata(AttentionMetadata):
    """Metadata for paged online-softmax attention on Spyre."""

    # Total real (non-padding) tokens across all sequences. Used to slice
    # q/k/v to actual tokens before processing (input may have padding).
    num_actual_tokens: int

    # Number of sequences in this batch.
    num_seqs: int

    # Maximum query length among all sequences (raw, unaligned).
    max_query_len: int

    # Maximum KV sequence length among all sequences (raw, unaligned).
    max_seq_len: int

    # Per-sequence KV lengths. [num_seqs]
    seq_lens: torch.Tensor

    # Cumulative query lengths for varlen layout. query_start_loc[i]
    # is the start offset of sequence i in the flat q/k/v buffer.
    # [num_seqs + 1], last entry = total tokens.
    query_start_loc: torch.Tensor

    # Block table mapping logical blocks to physical pages.
    # [num_seqs, max_num_blocks_per_seq]
    block_table: torch.Tensor

    # Number of KV tokens per physical page.
    block_size: int

    # Flat mapping from token index to its position in the KV cache
    # (physical_block_index * block_size + block_offset). [num_actual_tokens]
    slot_mapping: torch.Tensor

    # True when causal masking is needed (prefill/mixed, i.e. max_query_len > 1).
    # Decode steps (max_query_len=1) don't need explicit causal masking because
    # the online softmax over KV pages naturally only attends to past tokens.
    # Encoder-only metadata carries upstream's per-group flag as is (see build()).
    apply_causal_mask: bool = False
    causal: bool = True

    # Number of KV heads (for GQA).
    num_kv_heads: int = 0

    # Number of query heads.
    num_heads: int = 0

    # Additive attention mask, one CPU tensor per sequence: that sequence's per-block
    # mask *tiles* stacked along dim 0, shaped
    # [num_active, aligned_query_lens[seq_idx], block_size]. Row i is the tile for the
    # i-th ACTIVE block -- a position within active_block_indices[seq_idx], not an
    # absolute block index, though the two coincide when sliding_window is None.
    # The stack is the unit of transfer (one H2D per sequence); the tile is what a
    # kernel adds to one block's scores, narrowed back out in-graph -- `mask_stack[i]`
    # under a Python page loop, a dim-0 window under a tiled one. So the block axis
    # stays dim 0, and the split is per sequence rather than one batch-wide tensor:
    # aligned_query_lens differs across sequences.
    attention_mask_stacks: list[torch.Tensor] | None = None

    # For each sequence: absolute block indices whose mask is not fully
    # `-inf` (blocks that contribute to at least one query's attention).
    # None means all blocks are active (sliding_window is None, or the
    # window covers the whole sequence). When set, len(active_block_indices[s])
    # matches attention_mask_stacks[s].shape[0].
    active_block_indices: list[list[int]] | None = None

    # Per-sequence query_len rounded up onto the bucketer's query buckets
    # (1 for a decoding sequence), for stable kernel compilation.
    aligned_query_lens: list[int] = field(default_factory=list)

    # Per-sequence padded active-block count, rounded up onto the recorder's
    # buckets; equals attention_mask_stacks[s].shape[0]. None on the sliding-window
    # path, which pads the count of its active blocks instead (see build()).
    padded_num_blocks: list[int] | None = None

    # Gather indices for the paged attention loop, one row per active block:
    # [num_seqs, max_active_blocks, INT32_ELEMS_PER_STICK] int32 with the page
    # index at [s, b, 0]. Each index needs its own stick-wide row to compile,
    # which is why block_table cannot serve as the index.
    # One table per sequence at its own active-block count, materialized once per
    # step: a batch-max width would put max(num_active) into the kernel's guards.
    page_index_tables_cpu: list[torch.Tensor] | None = None

    # Per sequence, the device index table each kernel gathers pages with, built from
    # page_index_tables_cpu on the step's first layer since the builder's device is CPU.
    # Its shape is the kernel's business, so a caller driving two impls over one step's
    # metadata has to clear this between them.
    kernel_index_tables: list | None = None

    # Absolute query rows per sequence: gather sources in `query`, and store
    # destinations in `output`. One offset-0 tensor each, as above. Rows past
    # query_len repeat the sequence's last real row; the mask discards them.
    query_row_tables: list[torch.Tensor] | None = None

    # Device mirror of attention_mask_stacks, filled lazily per sequence by the first
    # layer whose per-sequence kernel reads it. None entries have not been mirrored yet.
    attention_mask_stacks_device: list[torch.Tensor | None] | None = None

    # The range of page counts the page index tables and mask stacks are copied to the
    # device with. None when page counts are rounded up to the num_blocks buckets instead.
    page_range: DynamicRange | None = None
    # The same for a prefill sequence (aligned query length > 1), whose page counts are
    # multiples of the prefill page group.
    prefill_page_range: DynamicRange | None = None

    # Batched-decode precomputes. None-valued when the batch is ineligible
    # (callers fall back to the per-seq loop). entries = B_seqs * blocks_per_chunk.
    num_decode_seqs: int = 0  # leading decode-only seqs; == num_seqs for pure-decode batches
    num_decode_tokens: int = 0  # == num_decode_seqs since each decode contributes one token
    decode_uniformity: float = 0.0  # mean/max decode block count; 0.0 when batched path ineligible
    padded_num_seqs: int | None = None
    padded_batch_blocks: int | None = None
    blocks_per_chunk: int | None = None
    rep_row_ids_cpu: torch.Tensor | None = None  # [entries] int32
    rep_row_ids_dev: torch.Tensor | None = None
    chunk_page_ids_cpu: torch.Tensor | None = None  # [padded_batch_blocks, B_seqs] int32
    chunk_page_ids_dev: torch.Tensor | None = None
    # [padded_batch_blocks, B_seqs, KV or 1, 1, block] fp16; the KV extent is 1 unless the
    # tiled walk needs it materialized (see the construction site).
    mask_by_chunk_cpu: torch.Tensor | None = None
    mask_by_chunk_dev: torch.Tensor | None = None
    # The chunk counts this batch's dynamic kernel runs; the chunk index and mask are
    # copied to the device with this range. None for a kernel with a fixed chunk count.
    chunk_range: DynamicRange | None = None
    # Shared-slot mode: the gather is the B=1, J=slots one above, and the kernel writes
    # shared_slot_seqs output rows. None otherwise.
    shared_slot_seqs: int | None = None
    # [slots, shared_slot_seqs, 1, 1, 1] model dtype: the rows each block slot counts towards.
    slot_onehot_cpu: torch.Tensor | None = None
    slot_onehot_dev: torch.Tensor | None = None
    decode_groups: list[BatchedDecodeGroup] | None = None

    # Batched multi-query verify precomputes: the non-decode remainder of a step when
    # it is one uniform causal group at the warmed verify width (spec decode's K+1
    # token blocks). None-valued when the batch is ineligible; callers fall back to
    # the per-seq loop. The impl dispatches this group after the decode prefix.
    verify_query_len: int | None = None  # the padded width R the group runs at
    verify_num_seqs: int | None = None  # real sequences in the group
    verify_padded_num_seqs: int | None = None
    verify_blocks_per_chunk: int | None = None
    verify_chunk_range: DynamicRange | None = None
    # [entries * R] int32: each entry's R query rows, padded rows repeating the
    # sequence's last real row. Entry order (slot, seq), as the decode gather's.
    verify_gather_rows_cpu: torch.Tensor | None = None
    verify_gather_rows_dev: torch.Tensor | None = None
    # [padded_batch_blocks, B_seqs] int32, the decode layout: page ids in sequence
    # order, padding page 0.
    verify_chunk_page_ids_cpu: torch.Tensor | None = None
    verify_chunk_page_ids_dev: torch.Tensor | None = None
    # [padded_batch_blocks, B_seqs, 1, Q, block] additive band: 0 where a query row's
    # cutoff admits the position, -inf where not. Q = gqa * R, gqa-major over tokens.
    verify_band_cpu: torch.Tensor | None = None
    verify_band_dev: torch.Tensor | None = None
    # [n * R * num_heads] int32: destination rows in dst-as-[rows*H, head] order.
    verify_scatter_rows_cpu: torch.Tensor | None = None
    verify_scatter_rows_dev: torch.Tensor | None = None
    # [B_seqs * R * num_heads] int32: dest (seq, token, head) -> src (seq, kv, gqa,
    # token); depends only on shapes, cached per bucket on the builder.
    verify_unpack_rows_cpu: torch.Tensor | None = None
    verify_unpack_rows_dev: torch.Tensor | None = None

    # Which one it is *is* the path selection: one rectangle for the dense path, a list
    # of groups for the ragged one. Imported under TYPE_CHECKING only -- the encoder
    # backend imports from this module, not the other way round.
    encoder_plan: "EncoderRectPlan | list[EncoderGroupPlan] | None" = None

    @property
    def query_lens(self) -> torch.Tensor:
        """Per-sequence query lengths, derived from query_start_loc. [num_seqs]"""
        return self.query_start_loc[1:] - self.query_start_loc[:-1]

    @property
    def batched_out_rows(self) -> int | None:
        """The output rows the batched kernel writes, from row 0."""
        return self.shared_slot_seqs or self.padded_num_seqs

    def seq_page_range(self, seq_idx: int) -> DynamicRange | None:
        """Return the page range sequence ``seq_idx``'s page table and mask stack are
        copied to the device with."""
        if self.page_range is not None and self.aligned_query_lens[seq_idx] > 1:
            return self.prefill_page_range
        return self.page_range


class SpyreAttentionMetadataBuilder(AttentionMetadataBuilder[SpyreAttentionMetadata]):
    """Builds attention metadata on the host: per-sequence query buckets, mask tiles and
    page-index tables, the batched-decode precomputes, and the published slot mapping."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # The attn_bucketer below derives its buckets from cache_config's block
        # size, so a disagreement here would miss the recorded set.
        assert kv_cache_spec.block_size == vllm_config.cache_config.block_size, (
            f"kv cache spec block_size={kv_cache_spec.block_size} disagrees with "
            f"cache_config.block_size={vllm_config.cache_config.block_size}; the "
            "attention padding buckets are derived from the latter."
        )
        self.block_size = kv_cache_spec.block_size
        self.head_size = kv_cache_spec.head_size
        # Window and attention type come from the layers, not the spec: vLLM 0.35 keeps
        # them only there once the planner promotes sliding layers to full allocation.
        static_ctx = vllm_config.compilation_config.static_forward_context
        # vLLM's own backend tests build a builder over unregistered placeholder names.
        own_layers = [static_ctx[name] for name in layer_names if name in static_ctx]
        windows = {getattr(layer, "sliding_window", None) for layer in own_layers}
        # Upstream builds builders for a mixed-window group before our split replaces it,
        # so such a builder is only an error once it builds.
        self._mixed_windows = windows if len(windows) > 1 else None
        # No KV cache, so build() skips every block-, page- and tile-shaped field.
        self._encoder_only = bool(own_layers) and all(
            layer.attn_type in ENCODER_ATTN_TYPES for layer in own_layers
        )
        # Real requests satisfy query_len == seq_len <= max_model_len; build()
        # clamps to this when a pooling model's dummy warmup batch does not.
        self._is_pooling = vllm_config.model_config.runner_type == "pooling"
        self._max_model_len = vllm_config.model_config.max_model_len
        self.sliding_window = windows.pop() if len(windows) == 1 else None
        # Set for a draft's groups: one KV group can hold both causal and non-causal
        # draft layers, so upstream's per-KV-group causality can't reach them.
        self.causal_override: bool | None = None
        # Set for the groups split_by_window makes, which share one spec across windows.
        self.window_split = False
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive, got {self.sliding_window}")

        # Validate block_size alignment: Spyre stick size is 128 bytes (64 fp16 elements).
        # block_size must be a multiple of 64 to avoid restickification errors during
        # torch.compile.
        if self.block_size % 64 != 0:
            raise ValueError(
                f"block_size must be a multiple of 64 for the Spyre paged attention "
                f"backend. Got block_size={self.block_size}, head_size={self.head_size}. "
            )

        model_config = vllm_config.model_config
        self.num_heads = model_config.get_num_attention_heads(vllm_config.parallel_config)
        # From the spec, like block_size and head_size above: gemma-4 resolves KV heads
        # per layer, so this group's count need not be the model-level one.
        self.num_kv_heads = kv_cache_spec.num_kv_heads
        # `model_config.dtype` is typed `ModelDType | torch.dtype`, but
        # `TorchSpyrePlatform.check_and_update_config` rejects anything but
        # `torch.float16`/`torch.bfloat16` upstream, so it's always a real
        # torch.dtype here.
        assert isinstance(model_config.dtype, torch.dtype)
        self.model_dtype: torch.dtype = model_config.dtype

        # Shared zero tiles for interior active blocks, whose mask is all-zeros.
        # Keyed by query width: a mixed batch pads its sequences to several.
        self._zero_tiles: dict[int, torch.Tensor] = {}
        # Shared fully-masked tiles for the sliding-window path's padded blocks.
        self._masked_tiles: dict[int, torch.Tensor] = {}

        self._slot_mapping = attn_layer.install(own_layers)
        # Imported here, not at module scope: spyre_encoder_attn imports this module.
        from spyre_inference.v1.attention.backends.spyre_encoder_attn import install_encoder

        self._encoder_grid = install_encoder(own_layers)

        # record_graphs() enumerates this same instance, so the buckets warmup
        # compiles are exactly the ones build() can round onto.
        spec_config = vllm_config.speculative_config
        self._attn_bucketer = SpyreAttnBucketer(
            vllm_config,
            declare_pages=not self._encoder_only,
            # Prefill rounds its page counts to the page group it gathers per trip; a query too
            # wide to group walks one page per trip, so its counts need no rounding.
            prefill_granularity=(
                PREFILL_PAGE_GRANULARITY
                if _groups_prefill_pages(self.num_heads, self.head_size)
                else 1
            ),
            sliding_window=self.sliding_window,
            kv_row=(self.num_kv_heads, self.head_size),
            # Set from the KV cache config before the builders exist. A layer's pages are this
            # many blocks times its kernel blocks per block, so never fewer.
            kv_pages=vllm_config.cache_config.num_gpu_blocks,
            # Spec verify blocks run one uniform multi-query group per step; the
            # bucketer warms their width so dispatch never compiles mid-serving.
            # max_decode_query_len includes a speculator's extra drafting slots.
            verify_query_len=(
                max_decode_query_len(vllm_config)
                if spec_config is not None and spec_config.num_speculative_tokens is not None
                else None
            ),
        )
        # The verify unpack's row permutation depends only on shapes; one per bucket.
        self._verify_unpack_rows_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._verify_group = layer_names[0] if layer_names else ""
        self.verify_fallback_stats = _VERIFY_FALLBACKS.setdefault(self._verify_group, Counter())

        self._init_reorder_batch_threshold(reorder_batch_threshold=1)

    @property
    def attn_bucketer(self) -> SpyreAttnBucketer:
        return self._attn_bucketer

    def _get_zero_tile(self, aligned_query_len: int) -> torch.Tensor:
        """Return (or create) the shared all-zero mask tile for interior blocks.

        The returned tensor is reused by reference across all interior blocks
        of every sequence padded to this width. Callers must treat it as
        read-only: any in-place mutation would corrupt every interior tile
        simultaneously. This is safe today because attention kernels only read
        mask tiles.
        """
        tile = self._zero_tiles.get(aligned_query_len)
        if tile is None:
            tile = torch.zeros((aligned_query_len, self.block_size), dtype=self.model_dtype)
            self._zero_tiles[aligned_query_len] = tile
        return tile

    def _pad_num_blocks(self, num_blocks: int, prefill: bool = False) -> int:
        """Round an active-block count up onto the recorder's num_blocks buckets, or onto
        the declared page count with a page range.

        block_table is allocated at width ceil(max_model_len / block_size) for
        the engine's lifetime, so the padded bucket always fits.
        """
        if num_blocks == 0:
            # A fully-masked padded tile would divide by a zero softmax
            # denominator, so zero real blocks must stay zero.
            return 0
        bucketer = self._attn_bucketer
        if bucketer.page_range is not None:
            page_range = bucketer.prefill_page_range if prefill else bucketer.page_range
            assert page_range is not None
            padded: int | None = bucketer.find_declared_pages(num_blocks, prefill)
            largest = page_range["max"]
        else:
            padded = bucketer.find_blocks_bucket(num_blocks, prefill)
            largest = bucketer.blocks_buckets(prefill)[-1]
        # The buckets and the page range cover ceil(max_model_len / block_size), or under a
        # sliding window the pages it touches, and the scheduler bounds seq_lens by
        # max_model_len. Encoder-only builds, whose profiling seq_lens come from the token
        # budget instead, never reach here.
        assert padded is not None and padded <= largest, (
            f"num_blocks={num_blocks} exceeds the largest recorded bucket {largest}, which "
            f"should cover every page count a sequence walks."
        )
        assert padded >= num_blocks
        return padded

    def _get_masked_tile(self, aligned_query_len: int) -> torch.Tensor:
        """Shared fully-masked tile for padded blocks, read-only like _get_zero_tile.

        finfo.min rather than zeros: batched decode's mask_by_chunk copies these
        tiles verbatim into padded slots, where a zero tile would make padding attend.
        """
        tile = self._masked_tiles.get(aligned_query_len)
        if tile is None:
            tile = torch.full(
                (aligned_query_len, self.block_size),
                torch.finfo(self.model_dtype).min,
                dtype=self.model_dtype,
            )
            self._masked_tiles[aligned_query_len] = tile
        return tile

    def _build_attention_mask(
        self,
        seq_lens: torch.Tensor,
        query_lens: torch.Tensor,
        apply_causal_mask: bool,
        aligned_query_len: int,
        aligned_max_seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Build additive attention mask on Spyre for the non-sliding-window path.

        Vectorized over the sequences it is given, so a caller with several
        query widths in one batch calls it once per width rather than padding
        every sequence to the widest.

        Sliding-window sequences take a different path: see
        _build_active_tiles_with_skip.

        Returns:
            - mask: [len(seq_lens), aligned_query_len, aligned_max_seq_len] additive mask
        """
        assert self.sliding_window is None

        q_pos = torch.arange(aligned_query_len, device=device)
        kv_pos = torch.arange(aligned_max_seq_len, device=device)

        # Padded query rows are clamped to query_len - 1 rather than masked out, so
        # they reproduce the last real row. _build_query_row_tables clamps the gather
        # identically, so they also receive the same query vector.
        q_pos = torch.minimum(q_pos.unsqueeze(0), (query_lens - 1).clamp(min=0).unsqueeze(1))
        kv_valid = kv_pos.unsqueeze(0) < seq_lens.unsqueeze(1)
        attend = kv_valid.unsqueeze(1).expand(-1, aligned_query_len, -1)

        # Causal mask: prevent attending to future tokens during generation
        if apply_causal_mask:
            context_lens = seq_lens - query_lens
            causal_limit = (context_lens.unsqueeze(1) + q_pos).unsqueeze(2)
            kv_pos_exp = kv_pos.unsqueeze(0).unsqueeze(0)
            causal_ok = kv_pos_exp <= causal_limit
            attend = attend & causal_ok

        # Convert to additive mask: finfo.min for masked positions, 0 for valid
        mask_bool = ~attend

        mask_additive = torch.where(
            mask_bool,
            torch.tensor(torch.finfo(self.model_dtype).min, dtype=self.model_dtype, device=device),
            torch.tensor(0.0, dtype=self.model_dtype, device=device),
        )

        return mask_additive

    def _build_single_tile(
        self,
        block_idx: int,
        kv_len: int,
        query_len: int,
        context_len: int,
        aligned_query_len: int,
        apply_causal_mask: bool,
    ) -> torch.Tensor:
        """Build the additive mask tile for one (sequence, block) pair.

        Returns a [aligned_query_len, block_size] CPU tensor.

        Only called for boundary blocks that require real mask content:
          - lower-boundary blocks (window-start cutoff falls inside them for
            at least one query), and
          - the upper-boundary block (last block: KV padding, plus causal
            during prefill).
        Interior blocks reuse the shared zero tile instead.
        """
        block_size = self.block_size
        mask_min = torch.finfo(self.model_dtype).min

        # KV positions covered by this block. May extend past kv_len (handled
        # by the kv_valid mask below).
        kv_start = block_idx * block_size
        kv_end = kv_start + block_size

        q_pos = torch.arange(aligned_query_len)  # [aligned_query_len]
        kv_pos = torch.arange(kv_start, kv_end)  # [block_size]

        # Padded query rows are clamped to query_len - 1, matching the gather in
        # _build_query_row_tables; see _build_attention_mask.
        q_pos = q_pos.clamp(max=max(query_len - 1, 0))
        kv_valid = kv_pos < kv_len  # [block_size]
        attend = kv_valid.unsqueeze(0).expand(aligned_query_len, -1)  # [Q, B]

        # Causal mask (prefill only): query at absolute position
        # context_len + q_pos can only attend to KV positions <= that value.
        if apply_causal_mask:
            causal_limit = context_len + q_pos  # [aligned_query_len]
            attend = attend & (kv_pos.unsqueeze(0) <= causal_limit.unsqueeze(1))

        # Sliding window: per-query window_start.
        assert self.sliding_window is not None
        abs_q_pos = context_len + q_pos  # [aligned_query_len]
        window_start = (abs_q_pos - self.sliding_window + 1).clamp(min=0)
        attend = attend & (kv_pos.unsqueeze(0) >= window_start.unsqueeze(1))
        if not apply_causal_mask:
            attend = attend & (kv_pos.unsqueeze(0) < (abs_q_pos + self.sliding_window).unsqueeze(1))

        mask_bool = ~attend
        return torch.where(
            mask_bool,
            torch.tensor(mask_min, dtype=self.model_dtype),
            torch.tensor(0.0, dtype=self.model_dtype),
        )

    def _build_active_tiles_with_skip(
        self,
        kv_len: int,
        query_len: int,
        context_len: int,
        aligned_query_len: int,
        apply_causal_mask: bool,
    ) -> tuple[list[int], list[torch.Tensor]]:
        """Return (active_block_indices, mask_tiles) using arithmetic block-skip.

        active_block_indices: absolute block indices whose mask contributes
        to at least one query's attention (i.e. inside the window of the
        earliest query).
        mask_tiles: one tile per active block, in the same order.

        Block classification:
          - [0, first_active):
                entirely outside every query's window; skipped.
          - [first_active, last_lower_boundary]:
                lower-boundary blocks — the window cutoff falls inside them
                for at least one query. Real tile with per-query-row cutoffs.
                In decode (query_len == 1) this collapses to a single block.
          - (last_lower_boundary, last_causal_interior]:
                interior blocks — fully inside every query's window AND fully
                below the earliest query's causal limit. Mask is all-zero.
          - (last_causal_interior, last_block):
                causal-boundary blocks — inside every window, but early
                queries have causal cutoffs falling inside them (prefill
                only). Real tile.
          - last_block:
                upper-boundary block — always has KV padding (and causal
                cutoffs during prefill). Real tile.

        When any of the boundary ranges overlap (short kv_len, single-block
        sequence, etc.) real tiles are built for the union — never zero tiles.
        """
        assert self.sliding_window is not None
        block_size = self.block_size
        num_blocks = (kv_len + block_size - 1) // block_size

        # Earliest query (q_pos=0) has window
        # [max(0, context_len - W + 1), context_len].
        # Latest query (q_pos=query_len-1) has window
        # [max(0, kv_len - W), kv_len - 1].
        # A block is fully outside every query's window when its highest KV
        # position is below the earliest query's window start.
        # NOTE: using the EARLIEST query's window (not the latest, kv_len - W)
        # is required for prefill correctness. In a prefill batch with
        # query_len > 1, early queries have earlier windows and their
        # in-window blocks would otherwise be incorrectly dropped. For decode
        # (query_len == 1) both formulas coincide.
        earliest_window_start = max(0, context_len - self.sliding_window + 1)
        latest_window_start = max(0, kv_len - self.sliding_window)

        first_active = earliest_window_start // block_size
        # Every block from first_active up to the block containing the
        # latest window start can have a per-query cutoff falling inside it.
        last_lower_boundary = latest_window_start // block_size
        # A block is fully below the earliest query's causal limit
        # (abs_pos = context_len) iff (b + 1) * block_size - 1 <= context_len.
        # Non-causal sliding attention has a symmetric right boundary.
        if apply_causal_mask:
            last_causal_interior = (context_len + 1) // block_size - 1
        else:
            last_causal_interior = (context_len + self.sliding_window) // block_size - 1
        last_block = num_blocks - 1

        active_bs = list(range(first_active, num_blocks))
        if not active_bs:
            return [], []

        zero_tile = self._get_zero_tile(aligned_query_len)
        tiles: list[torch.Tensor] = []

        for b in active_bs:
            is_lower_boundary = b <= last_lower_boundary
            is_upper_boundary = (b == last_block) and not is_lower_boundary
            is_causal_boundary = b > last_causal_interior and b != last_block
            if is_lower_boundary or is_upper_boundary or is_causal_boundary:
                tiles.append(
                    self._build_single_tile(
                        b,
                        kv_len,
                        query_len,
                        context_len,
                        aligned_query_len,
                        apply_causal_mask,
                    )
                )
            else:
                # Interior block: entirely within every query's window,
                # entirely filled with valid KV tokens, and (for prefill)
                # entirely below the earliest query's causal limit.
                # Mask is all-zero.
                tiles.append(zero_tile)

        return active_bs, tiles

    @_reuses_metadata_across_groups
    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        per_seq_only: bool = False,
        window_pages: int | None = None,
    ) -> SpyreAttentionMetadata:
        """Build attention metadata from common metadata.

        ``window_pages`` pads a sliding window's sequences to that many pages instead of
        their own count, as warmup records them.
        """
        if self._mixed_windows is not None:
            raise ValueError(
                f"layers of one attention group disagree on sliding_window: {self._mixed_windows}"
            )

        seq_lens = common_attn_metadata.seq_lens
        query_start_loc = common_attn_metadata.query_start_loc
        max_seq_len = common_attn_metadata.max_seq_len
        max_query_len = common_attn_metadata.max_query_len
        block_table = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping
        causal = common_attn_metadata.causal
        if isinstance(causal, torch.Tensor):
            causal = bool(causal.item())

        if self._encoder_only:
            # Everything below is KV-cache state -- block counts, per-block mask
            # tiles, page-index tables, batched-decode precomputes -- and
            # SpyreEncoderAttentionImpl reads none of it, deriving its own packed
            # grid from seq_lens and query_start_loc. Besides the per-step waste,
            # _pad_num_blocks would reject the batch: its bucket comes from
            # max_model_len while a pooling model's body buckets come from
            # max_num_batched_tokens, and warmup profiles every sequence at the full
            # body size (a 256-token sentence-transformer asks for 512).
            #
            # Causality is the group's flag: EncoderOnlyAttention's builder clears it,
            # CausalEncoderOnlyAttention's (CLIP text, models/clip.py) sets it.
            return SpyreAttentionMetadata(
                num_actual_tokens=common_attn_metadata.num_actual_tokens,
                num_seqs=common_attn_metadata.num_reqs,
                max_query_len=max_query_len,
                max_seq_len=max_seq_len,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                block_table=block_table,
                block_size=self.block_size,
                slot_mapping=slot_mapping,
                num_kv_heads=self.num_kv_heads,
                num_heads=self.num_heads,
                apply_causal_mask=causal,
            )

        # Batch-level flag: True iff the batch contains at least one prefill
        # sequence (max_query_len > 1). For decode sequences (query_len == 1)
        # in a mixed batch, the causal constraint is subsumed by the KV
        # validity mask (the single query at position context_len can only
        # attend to KV positions [0, kv_len) = [0, context_len]), so applying
        # the causal mask to them is a correct no-op.
        if self.causal_override is not None:
            causal = self.causal_override
        apply_causal_mask = causal and max_query_len > 1

        num_seqs = common_attn_metadata.num_reqs
        query_lens = query_start_loc[1 : num_seqs + 1] - query_start_loc[:num_seqs]

        if self._is_pooling:
            # Real requests satisfy query_len == seq_len <= max_model_len (see
            # __init__); vLLM's warmup dummy batch does not, which crashes the
            # block-count bucket lookup below for a decoder-typed layer.
            seq_lens = seq_lens.clamp(max=self._max_model_len)
            query_lens = query_lens.clamp(max=self._max_model_len)
            max_seq_len = min(max_seq_len, self._max_model_len)

        aligned_query_lens: list[int] = []
        for query_len in query_lens.tolist():
            if query_len <= 1:
                aligned_query_lens.append(1)
                continue
            # Round to a recorded bucket so the kernel this sequence needs was
            # already compiled during warmup. The top query bucket is at least
            # max_num_batched_tokens, so a miss here means a batch outside the
            # scheduler's own contract; asserted rather than left unpadded,
            # since this sizes the mask tiles and query-row gather.
            aligned = self._attn_bucketer.find_query_bucket(query_len)
            assert aligned is not None, (
                f"no query bucket for query_len={query_len}; top bucket is "
                f"{self._attn_bucketer.query_buckets[-1]}, which should be at least "
                f"max_num_batched_tokens."
            )
            aligned_query_lens.append(aligned)

        block_size = self.block_size
        attention_mask_stacks: list[torch.Tensor] = []
        active_block_indices: list[list[int]] | None = None

        padded_num_blocks: list[int] | None = None
        real_num_blocks: list[int] = []

        if self.sliding_window is None:
            # seq_lens itself is NOT padded: it feeds the mask's kv_valid cutoff
            # and causal context_len, which need the true length. The padded
            # block count is carried separately.
            for s in range(num_seqs):
                n = (int(seq_lens[s].item()) + block_size - 1) // block_size
                real_num_blocks.append(n)
            padded_num_blocks = [
                self._pad_num_blocks(n, aligned_query_lens[s] > 1)
                for s, n in enumerate(real_num_blocks)
            ]

            # Padded tiles need no special construction — kv_valid = kv_pos <
            # seq_lens already emits finfo.min past the true length.
            attention_mask_stacks = [
                torch.empty(0, aligned, block_size, dtype=self.model_dtype)
                for aligned in aligned_query_lens
            ]
            for aligned_query_len in sorted(set(aligned_query_lens)):
                group = [s for s in range(num_seqs) if aligned_query_lens[s] == aligned_query_len]
                mask_cpu = self._build_attention_mask(
                    seq_lens[group],
                    query_lens[group],
                    # Width 1 is exactly the query_len == 1 sequences, whose causal
                    # constraint is subsumed by the kv_valid cutoff.
                    apply_causal_mask and aligned_query_len > 1,
                    aligned_query_len,
                    # Covers every block forward() iterates for these sequences.
                    max(padded_num_blocks[s] for s in group) * block_size,
                    torch.device("cpu"),
                )
                if aligned_query_len == 1:
                    tiles_by_block = mask_cpu.reshape(
                        len(group), mask_cpu.shape[-1] // block_size, 1, block_size
                    )
                    for row, s in enumerate(group):
                        attention_mask_stacks[s] = tiles_by_block[row][: padded_num_blocks[s]]
                    continue
                for row, s in enumerate(group):
                    attention_mask_stacks[s] = (
                        mask_cpu[row]
                        .reshape(aligned_query_len, -1, block_size)
                        .transpose(0, 1)[: padded_num_blocks[s]]
                        .contiguous()
                    )
            # active_block_indices stays None, so forward iterates all blocks.
        else:
            # Sliding window: arithmetic block-skip. Blocks entirely outside
            # every query's window are dropped; interior blocks share a
            # zero mask tile; only boundary blocks get real per-query cutoffs.
            # The active count is padded like a page count, into the page range or up to
            # the bucket, both bounded by the pages the window touches.
            # padded_num_blocks stays None so forward() keeps gathering through
            # active_block_indices.
            active_block_indices = []
            query_lens_list = query_lens.tolist()
            seq_lens_list = seq_lens.tolist()

            for s in range(num_seqs):
                kv_len_s = int(seq_lens_list[s])
                query_len_s = int(query_lens_list[s])
                context_len_s = kv_len_s - query_len_s

                active_bs, tiles = self._build_active_tiles_with_skip(
                    kv_len_s,
                    query_len_s,
                    context_len_s,
                    aligned_query_lens[s],
                    apply_causal_mask and aligned_query_lens[s] > 1,
                )
                if active_bs:
                    # Repeat the last real block rather than inventing an index: the
                    # column is gathered from block_table, where out-of-range would
                    # fault. Its tile is fully masked, so the duplicate contributes
                    # exp(finfo.min - max) == 0.
                    num_padded = window_pages or self._pad_num_blocks(
                        len(active_bs), aligned_query_lens[s] > 1
                    )
                    assert len(active_bs) <= num_padded, (
                        f"{len(active_bs)} active blocks exceed the {num_padded} they pad to "
                        f"(kv_len={kv_len_s}, query_len={query_len_s})"
                    )
                    if len(active_bs) < num_padded:
                        masked_tile = self._get_masked_tile(aligned_query_lens[s])
                        pad = num_padded - len(active_bs)
                        active_bs = active_bs + [active_bs[-1]] * pad
                        tiles = tiles + [masked_tile] * pad
                active_block_indices.append(active_bs)
                # Interior blocks share one zero tile by reference; the stack copies it out.
                attention_mask_stacks.append(
                    torch.stack(tiles)
                    if tiles
                    # Padding an empty stack would zero the softmax denominator;
                    # forward() writes zeros for these instead.
                    else torch.empty(0, aligned_query_lens[s], block_size, dtype=self.model_dtype)
                )

        # Sized per sequence, each its own allocation: a batch-max width becomes a
        # Dynamo guard the key cannot carry.
        num_active = [int(stack.shape[0]) for stack in attention_mask_stacks]
        page_index_tables_cpu = _page_index_tables(
            block_table,
            num_active,
            active_block_indices,
            real_num_blocks,
        )

        # Padded to match key/value by upstream once forward_includes_kv_cache_update is
        # False, so the traced write keeps one shape per bucket, not one per token count.
        self.publish_slot_mapping(slot_mapping)

        num_decode_seqs, _, num_decode_tokens, _ = split_decodes_and_prefills(
            common_attn_metadata,
            # A one-token extend is a decode to attention: its causal mask is the kv cutoff.
            decode_threshold=1,
        )
        padded_num_seqs = None
        padded_batch_blocks = None
        blocks_per_chunk = None
        rep_row_ids_cpu = None
        chunk_page_ids_cpu = None
        mask_by_chunk_cpu = None
        chunk_range = None
        shared_slot_seqs = None
        slot_onehot_cpu = None
        decode_groups = None
        decode_uniformity = 0.0
        if not per_seq_only and num_decode_seqs > 0:
            # Real counts for the decode prefix only — same reasoning as before.
            blocks_per_seq = real_num_blocks if active_block_indices is None else num_active

            decode_blocks = blocks_per_seq[:num_decode_seqs]
            plan = self._batched_decode_call_plan(decode_blocks)
            rest = (
                blocks_per_seq,
                block_table,
                query_start_loc,
                active_block_indices,
                attention_mask_stacks,
            )
            # Mean/max block count: how uniform the contexts are, independent of
            # bucket round-up.
            uniformity = (sum(decode_blocks) / num_decode_seqs) / max(1, max(decode_blocks))
            if plan is None:
                # Past SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS: the batch splits into calls that fit,
                # whether or not jagged grouping is on.
                decode_groups = self._batched_decode_groups(decode_blocks, *rest)
                if decode_groups is not None:
                    decode_uniformity = uniformity
            else:
                decode_uniformity = uniformity
                prefix = list(range(num_decode_seqs))
                if isinstance(plan, SharedSlotPlan):
                    shared_slot_seqs = self._attn_bucketer.shared_slot_seqs
                    fields, slot_onehot_cpu = self._shared_slot_tensors(prefix, plan, *rest)
                else:
                    fields = self._batched_decode_tensors(prefix, plan, *rest)
                (
                    padded_num_seqs,
                    blocks_per_chunk,
                    padded_batch_blocks,
                    rep_row_ids_cpu,
                    chunk_page_ids_cpu,
                    mask_by_chunk_cpu,
                ) = fields
                chunk_range = plan.chunk_range
                assert query_start_loc[:num_decode_seqs].tolist() == prefix
                # Grouping keeps two groups apart only to save more than a dispatch's chunks,
                # and no part of a batch takes more chunks than the whole, so a shared-slot
                # call of at most 2 + _GROUP_DISPATCH_CHUNKS chunks always stays one call.
                may_split = not isinstance(plan, SharedSlotPlan) or (
                    plan.num_chunks > 2 + _GROUP_DISPATCH_CHUNKS
                )
                if envs.SPYRE_JAGGED_DECODE and decode_uniformity < 1.0 and may_split:
                    decode_groups = self._batched_decode_groups(decode_blocks, *rest)

        # Spec-decode verify: the non-decode remainder when it is one uniform causal
        # group at the warmed width. The impl dispatches it after the decode prefix;
        # anything else keeps the per-sequence loop. The gate mirrors the recorder's:
        # uniform at the bucket width, target-side (a draft sets causal_override),
        # causal; sliding-window groups are planned too (their band mask carries the
        # lower window cutoff and their pages the active suffix). A trailing prefill
        # chunk at exactly this width matches too and is correct under the same cutoff
        # semantics.
        verify: dict[str, Any] = {}
        bucket_width = self._attn_bucketer.verify_query_bucket
        members = list(range(num_decode_seqs, num_seqs))
        if (
            not per_seq_only
            and bucket_width is not None
            and members
            and self.causal_override is None
            and apply_causal_mask
            and all(a == bucket_width for a in aligned_query_lens[num_decode_seqs:])
        ):
            verify = (
                self._plan_batched_verify(
                    members,
                    bucket_width,
                    query_lens,
                    seq_lens,
                    query_start_loc,
                    real_num_blocks,
                    block_table,
                    active_block_indices,
                )
                or {}
            )
        if bucket_width is not None and not per_seq_only and self.causal_override is None:
            requested = sum(
                1
                for aligned, ql in zip(
                    aligned_query_lens[num_decode_seqs:],
                    query_lens[num_decode_seqs:].tolist(),
                    strict=True,
                )
                if aligned == bucket_width and 0 < ql <= bucket_width
            )
            if requested:
                self._count_verify_fallbacks(requested, len(members) if verify else 0)

        return SpyreAttentionMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            num_seqs=common_attn_metadata.num_reqs,
            max_query_len=max_query_len,
            max_seq_len=max_seq_len,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            block_table=block_table,
            block_size=self.block_size,
            slot_mapping=slot_mapping,
            apply_causal_mask=apply_causal_mask,
            causal=causal,
            num_kv_heads=self.num_kv_heads,
            num_heads=self.num_heads,
            attention_mask_stacks=attention_mask_stacks,
            active_block_indices=active_block_indices,
            page_index_tables_cpu=page_index_tables_cpu,
            aligned_query_lens=aligned_query_lens,
            padded_num_blocks=padded_num_blocks,
            page_range=self._attn_bucketer.page_range,
            prefill_page_range=self._attn_bucketer.prefill_page_range,
            num_decode_seqs=num_decode_seqs,
            num_decode_tokens=num_decode_tokens,
            decode_uniformity=decode_uniformity,
            padded_num_seqs=padded_num_seqs,
            padded_batch_blocks=padded_batch_blocks,
            blocks_per_chunk=blocks_per_chunk,
            rep_row_ids_cpu=rep_row_ids_cpu,
            chunk_page_ids_cpu=chunk_page_ids_cpu,
            mask_by_chunk_cpu=mask_by_chunk_cpu,
            chunk_range=chunk_range,
            shared_slot_seqs=shared_slot_seqs,
            slot_onehot_cpu=slot_onehot_cpu,
            decode_groups=decode_groups,
            **verify,
        )

    def _batched_decode_call_plan(
        self, blocks: list[int]
    ) -> BatchedDecodePlan | SharedSlotPlan | None:
        """How to run one batched call over sequences of ``blocks`` pages: on the shared-slot
        kernels when they take this many sequences, else on its num_seqs bucket's kernels.
        None when one call cannot run it: past ``SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS`` or without
        a kernel for its bucket."""
        bucketer = self._attn_bucketer
        slot_plan = bucketer.shared_slot_plan(blocks)
        if slot_plan is not None or len(blocks) <= (bucketer.shared_slot_seqs or 0):
            return slot_plan
        b_seqs = bucketer.find_sequence_bucket(len(blocks))
        return None if b_seqs is None else bucketer.batched_decode_plan(b_seqs, max(blocks))

    def _shared_slot_tensors(
        self,
        members: list[int],
        plan: SharedSlotPlan,
        blocks_per_seq: list[int],
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        active_block_indices: list | None,
        attention_mask_stacks: list[torch.Tensor],
    ) -> tuple[tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        """The shared-slot kernel's inputs, in the batched kernel's layout at B=1 and
        J=slots, and the ``[slots, rows, 1, 1, 1]`` one-hot that merges them.

        Member i takes ``plan.slots[i]`` consecutive block slots, and at chunk c its slot k
        reads block ``c * plan.slots[i] + k``. A spare slot reads page 0 under an all--inf
        mask and is in no row. A row past the members sums row 0's slots, so it is finite.
        """
        slots = self._attn_bucketer.shared_slots
        rows = self._attn_bucketer.shared_slot_seqs
        assert rows is not None and len(members) <= rows
        num_chunks = plan.num_chunks
        block_size = self.block_size
        rep_row_ids = torch.zeros(slots, dtype=torch.int32)
        slot_onehot = torch.zeros(slots, rows, dtype=self.model_dtype)
        mask = torch.full((num_chunks, slots, block_size), float("-inf"), dtype=self.model_dtype)
        first = 0
        for row, (m, width) in enumerate(zip(members, plan.slots, strict=True)):
            n_blocks = blocks_per_seq[m]
            span = num_chunks * width
            assert n_blocks <= span
            seq_mask = mask.new_full((span, block_size), float("-inf"))
            seq_mask[:n_blocks] = attention_mask_stacks[m][:n_blocks, 0]
            own = slice(first, first + width)
            mask[:, own] = seq_mask.reshape(num_chunks, width, block_size)
            rep_row_ids[own] = int(query_start_loc[m])
            slot_onehot[own, row] = 1
            first += width
        slot_onehot[:, len(members) :] = slot_onehot[:, :1]
        # The KV axis is materialized, as in _batched_decode_tensors.
        mask_by_chunk = (
            mask.reshape(num_chunks * slots, 1, 1, 1, block_size)
            .expand(-1, -1, self.num_kv_heads, -1, -1)
            .contiguous()
        )
        fields = (
            1,
            slots,
            num_chunks * slots,
            rep_row_ids,
            _shared_slot_page_ids(
                members, plan, slots, blocks_per_seq, block_table, active_block_indices
            ),
            mask_by_chunk,
        )
        # The carry's rank, so every input of the merge's pointwise ops has it too.
        return fields, slot_onehot.reshape(slots, rows, 1, 1, 1)

    def _batched_decode_tensors(
        self,
        members: list[int],
        plan: BatchedDecodePlan,
        blocks_per_seq: list[int],
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        active_block_indices: list | None,
        attention_mask_stacks: list[torch.Tensor],
    ) -> tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor]:
        block_size = self.block_size
        n = len(members)
        b_seqs = self._attn_bucketer.find_sequence_bucket(n)
        assert b_seqs is not None
        decode_blocks = [blocks_per_seq[m] for m in members]
        # Padding columns gather page 0 under an all--inf mask and
        # contribute zero; chunk 0 still holds every real row's block 0,
        # so the running max stays finite.
        b_blocks = plan.num_blocks
        blocks_per_chunk = plan.blocks_per_chunk
        num_chunks = plan.num_chunks
        padded_batch_blocks = num_chunks * blocks_per_chunk
        assert padded_batch_blocks >= b_blocks
        query_row_ids = torch.zeros(b_seqs, dtype=torch.int32)
        query_row_ids[:n] = query_start_loc[members].to(torch.int32)
        # Entry order (j, s), block-slot major, matching chunk_page_ids and the mask.
        rep_row_ids_cpu = query_row_ids.repeat(blocks_per_chunk)

        # Kept whole at offset 0: both walks narrow the block axis in-graph, so
        # this is one transfer per step rather than one per chunk.
        chunk_page_ids_cpu = _chunk_page_ids(
            members,
            b_seqs,
            padded_batch_blocks,
            decode_blocks,
            block_table,
            active_block_indices,
        )

        # -inf on padded rows/blocks and past-kv-len positions; 0 on
        # valid positions. The kernel broadcasts the mask to KV heads.
        mask_bs_bb = torch.full(
            (b_seqs, padded_batch_blocks, block_size),
            float("-inf"),
            dtype=self.model_dtype,
        )
        for s, m in enumerate(members):
            # Under a window n_use spans the padded slots too, so they are
            # filled from those tiles; correct only because they are finfo.min.
            n_use = min(blocks_per_seq[m], b_blocks)
            if n_use:
                mask_bs_bb[s, :n_use] = attention_mask_stacks[m][:n_use, 0]
        # A row past the batch is -inf in every block, so its softmax is NaN and
        # the in-graph store would publish it. A real row always has a valid
        # block 0, so its padded blocks can stay -inf and contribute zero.
        # Holds under a window too: first_active <= num_blocks - 1.
        mask_bs_bb[n:, 0] = torch.finfo(self.model_dtype).min
        # Block-major, so each blocks_per_chunk tile is contiguous. The KV axis
        # is materialized: the tiled body cannot propagate a broadcast window's
        # layout through a trip.
        mask_by_chunk_cpu = (
            mask_bs_bb.transpose(0, 1)
            .unsqueeze(2)
            .unsqueeze(3)
            .expand(padded_batch_blocks, b_seqs, self.num_kv_heads, 1, block_size)
            .contiguous()
        )
        return (
            b_seqs,
            blocks_per_chunk,
            padded_batch_blocks,
            rep_row_ids_cpu,
            chunk_page_ids_cpu,
            mask_by_chunk_cpu,
        )

    def _verify_unpack_rows(self, b_seqs: int, width: int) -> torch.Tensor:
        """Dest (seq, token, head) -> src (seq, kv head, group, token) row map.

        The unpack's permutation depends only on shapes, so one per
        (num_seqs bucket, verify width) is built once and reused every step.
        """
        key = (b_seqs, width)
        rows = self._verify_unpack_rows_cache.get(key)
        if rows is None:
            gqa = self.num_heads // self.num_kv_heads
            q = gqa * width
            s_idx, t_idx, h_idx = torch.meshgrid(
                torch.arange(b_seqs),
                torch.arange(width),
                torch.arange(self.num_heads),
                indexing="ij",
            )
            kv, g = h_idx // gqa, h_idx % gqa
            rows = (
                (s_idx * (self.num_kv_heads * q) + kv * q + g * width + t_idx)
                .reshape(-1)
                .to(torch.int32)
            )
            self._verify_unpack_rows_cache[key] = rows
        return rows

    def _plan_batched_verify(
        self,
        members: list[int],
        width: int,
        query_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        real_num_blocks: list[int],
        block_table: torch.Tensor,
        active_block_indices: list[list[int]] | None = None,
    ) -> dict[str, Any] | None:
        """The verify group's batched tensors, or None when no plan holds it.

        Plain-family only: the shared-slot layout (sequence-agnostic block slots and a
        one-hot merge) does not fit the band mask or the row tables. The sequence bucket
        is the smallest one whose packed gather index (bucket * width int32 elements)
        fills whole int32 sticks; without one the per-sequence loop serves the group.
        Sliding-window groups are planned from their active page suffix, with the band's
        lower cutoff at each row's window start. For unwindowed groups the cutoffs use
        the REAL query length with the per-seq path's clamp (padded rows replicate the
        last real row), so no query row is ever fully masked and both kernel branches
        stay finite.
        """
        bucketer = self._attn_bucketer
        n = len(members)
        b_seqs = bucketer.verify_sequence_bucket(n, width)
        if b_seqs is None:
            return None
        window = self.sliding_window
        if window is None:
            blocks = [real_num_blocks[m] for m in members]
            first_active_pages = [0] * b_seqs
        else:
            assert active_block_indices is not None
            blocks = [len(active_block_indices[m]) for m in members]
            first_active_pages = [
                int(active_block_indices[m][0]) if active_block_indices[m] else 0 for m in members
            ] + [0] * (b_seqs - n)
        plan = bucketer.batched_decode_plan(b_seqs, max(blocks), verify=True)
        if plan is None:
            return None
        blocks_per_chunk = plan.blocks_per_chunk
        pbb = plan.num_chunks * blocks_per_chunk
        gqa = self.num_heads // self.num_kv_heads
        q_width = gqa * width
        block_size = self.block_size

        block_ids = _chunk_page_ids(members, b_seqs, pbb, blocks, block_table, active_block_indices)

        # Gather rows [b_seqs * width]: each sequence's rows once, in sequence order
        # (pack repeats the tile per chunk, chunk-major); padded rows repeat the
        # sequence's last real row and padded sequence slots read row 0. The index
        # stays below the staging buffer's row count (torch-spyre#4033) and its length
        # fills whole int32 sticks by the sequence bucket's choice.
        starts = query_start_loc[members]
        qls = [int(query_lens[m]) for m in members]
        gather = torch.zeros(b_seqs * width, dtype=torch.int32)
        for s in range(n):
            row = (starts[s] + torch.arange(width).clamp(max=qls[s] - 1)).to(torch.int32)
            base = s * width
            gather[base : base + width] = row

        # The band [pbb, b_seqs, 1, q_width, block]: 0 where the position is visible,
        # -inf where not. Cutoffs from the real query length, clamped; a sliding window
        # also hides positions before the row's window start. Built directly in the
        # model dtype: a float32 torch.where plus the cast would hold a second, doubled
        # mask per step (the band is tens of MiB at long context).
        cutoffs = torch.ones(b_seqs, q_width, dtype=torch.int32)
        for s in range(n):
            t = torch.arange(width).clamp(max=qls[s] - 1)
            cut = (int(seq_lens[members[s]]) - qls[s] + t + 1).to(torch.int32)
            cutoffs[s] = cut.repeat(gqa)
        pos = torch.arange(pbb, dtype=torch.int32).reshape(pbb, 1, 1, 1, 1) * block_size + (
            torch.arange(block_size, dtype=torch.int32).reshape(1, 1, 1, 1, -1)
        )
        zero = torch.zeros((), dtype=self.model_dtype)
        neg_inf = torch.full((), float("-inf"), dtype=self.model_dtype)
        cut = cutoffs.reshape(1, b_seqs, 1, q_width, 1)
        if window is None:
            band = torch.where(pos < cut, zero, neg_inf)
        else:
            base_pos = (
                torch.tensor(first_active_pages, dtype=torch.int32).reshape(1, b_seqs, 1, 1, 1)
                * block_size
            )
            abs_pos = pos.reshape(pbb, 1, 1, 1, block_size) + base_pos
            band = torch.where((abs_pos < cut) & (abs_pos >= cut - window), zero, neg_inf)

        # Scatter rows into dst read as [rows * H, head], padded to the bucket so the
        # compiled unpack sees one shape per bucket (the grouped-decode store pads the
        # same way). The spare rows land past the batch's real rows, which nothing
        # reads: total tokens never exceed max_num_batched_tokens, and the staging
        # buffer holds one row more than that.
        scatter = torch.cat(
            [
                ((starts[s] + torch.arange(width).clamp(max=qls[s] - 1)) * self.num_heads)
                .repeat_interleave(self.num_heads)
                .add(torch.arange(self.num_heads).repeat(width))
                .to(torch.int32)
                for s in range(n)
            ]
        )
        scratch = int(query_start_loc[-1]) * self.num_heads
        pad = (scratch + torch.arange(self.num_heads)).repeat((b_seqs - n) * width)
        scatter = torch.cat([scatter, pad.to(torch.int32)])
        return {
            "verify_query_len": width,
            "verify_num_seqs": n,
            "verify_padded_num_seqs": b_seqs,
            "verify_blocks_per_chunk": blocks_per_chunk,
            "verify_chunk_range": plan.chunk_range,
            "verify_gather_rows_cpu": gather,
            "verify_chunk_page_ids_cpu": block_ids,
            "verify_band_cpu": band,
            "verify_scatter_rows_cpu": scatter,
            "verify_unpack_rows_cpu": self._verify_unpack_rows(b_seqs, width),
        }

    def _count_verify_fallbacks(self, requested: int, served: int) -> None:
        """Count verification-shaped requests the batched verify path did not serve."""
        stats = self.verify_fallback_stats
        stats["steps"] += 1
        left = requested - served
        if left > 0:
            stats["fallback_steps"] += 1
            stats["fallback_seqs"] += left
        # One line for every group, from the first group that has counted, on the first rank.
        if stats["steps"] % _VERIFY_FALLBACK_LOG_STEPS or not is_global_first_rank():
            return
        first = next((g for g, c in _VERIFY_FALLBACKS.items() if c["steps"] > 0), None)
        if self._verify_group != first:
            return
        groups = [
            f"{group}: {c['fallback_steps']} of {c['steps']} steps, {c['fallback_seqs']} requests"
            for group, c in _VERIFY_FALLBACKS.items()
            if c["fallback_steps"]
        ]
        if groups:
            logger.info("batched verify fell back to the per-seq loop: %s", "; ".join(groups))

    def _bucket_groups(
        self,
        decode_blocks: list[int],
        group_plan: Callable[[list[int]], "BatchedDecodePlan | SharedSlotPlan | None"],
        chunks: Callable[[list[int]], int | None],
    ) -> list[list[int]] | None:
        """Groups by power-of-two block count, a group past one shared-slot call split into
        calls that fit, then neighbours merged while one call runs them in at most
        ``_GROUP_DISPATCH_CHUNKS`` more chunks than two. None when a group has no kernel."""
        bucketer = self._attn_bucketer
        # One seed group per power-of-two block count.
        by_bucket: dict[int, list[int]] = {}
        for s, nb in enumerate(decode_blocks):
            by_bucket.setdefault((max(nb, 1) - 1).bit_length(), []).append(s)
        groups = []
        for k in sorted(by_bucket, reverse=True):
            members = by_bucket[k]
            if group_plan(members) is not None:
                groups.append(members)
                continue
            # Past one shared-slot call's chunks (SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS).
            # First fit, not the cheapest split: the merges below are greedy, so a cheaper part
            # here can leave the batch costlier. The cheapest split is its own candidate.
            parts = bucketer.shared_slot_call_groups(
                [decode_blocks[m] for m in members], _GROUP_DISPATCH_CHUNKS, first_fit_only=True
            )
            if parts is None:
                return None
            groups.extend([members[j] for j in part] for part in parts)
        merged = True
        while merged and len(groups) > 1:
            merged = False
            for i in range(len(groups) - 1):
                ca, cb, cab = (
                    chunks(groups[i]),
                    chunks(groups[i + 1]),
                    chunks(groups[i] + groups[i + 1]),
                )
                if ca is None or cb is None:
                    return None
                if cab is not None and cab <= ca + cb + _GROUP_DISPATCH_CHUNKS:
                    groups[i : i + 2] = [groups[i] + groups[i + 1]]
                    merged = True
                    break
        return groups

    def _batched_decode_groups(
        self,
        decode_blocks: list[int],
        blocks_per_seq: list[int],
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        active_block_indices: list | None,
        attention_mask_stacks: list[torch.Tensor],
    ) -> "list[BatchedDecodeGroup] | None":
        """The decode sequences grouped into batched calls, one list of indices per call. None
        when one call runs them all, or when a group has no kernel.

        For a batch the shared-slot kernels take (at most ``shared_slot_seqs`` sequences), two
        groupings are compared: by power-of-two page count (``_bucket_groups``) and the split
        ``shared_slot_call_groups`` finds. The one with fewer chunks wins, counting
        ``_GROUP_DISPATCH_CHUNKS`` for each call, and on a tie the power-of-two grouping. A
        larger batch is grouped by page count.
        """
        bucketer = self._attn_bucketer

        def group_plan(members: list[int]) -> BatchedDecodePlan | SharedSlotPlan | None:
            return self._batched_decode_call_plan([decode_blocks[m] for m in members])

        def chunks(members: list[int]) -> int | None:
            plan = group_plan(members)
            return None if plan is None else plan.num_chunks

        if len(decode_blocks) <= (bucketer.shared_slot_seqs or 0):
            # min() keeps the first of equal costs, so a tie keeps the power-of-two grouping.
            candidates = [
                g
                for g in (
                    self._bucket_groups(decode_blocks, group_plan, chunks),
                    bucketer.shared_slot_call_groups(decode_blocks, _GROUP_DISPATCH_CHUNKS),
                )
                if g is not None
            ]
            if not candidates:
                return None
            groups = min(
                candidates, key=lambda calls: calls_cost(calls, chunks, _GROUP_DISPATCH_CHUNKS)
            )
        else:
            groups = self._bucket_groups(decode_blocks, group_plan, chunks)
            if groups is None:
                return None
        if len(groups) == 1:
            return None
        out = []
        rest = (
            blocks_per_seq,
            block_table,
            query_start_loc,
            active_block_indices,
            attention_mask_stacks,
        )
        for members in groups:
            members.sort()
            plan = group_plan(members)
            assert plan is not None
            shared_slot_seqs = slot_onehot = None
            if isinstance(plan, SharedSlotPlan):
                shared_slot_seqs = bucketer.shared_slot_seqs
                fields, slot_onehot = self._shared_slot_tensors(members, plan, *rest)
            else:
                fields = self._batched_decode_tensors(members, plan, *rest)
            out.append(
                BatchedDecodeGroup(
                    len(members),
                    torch.tensor(members, dtype=torch.int32),
                    *fields,
                    chunk_range=plan.chunk_range,
                    shared_slot_seqs=shared_slot_seqs,
                    slot_onehot_cpu=slot_onehot,
                )
            )
        return out

    def publish_slot_mapping(self, slot_mapping: torch.Tensor) -> None:
        """Set the KV-write slots this builder's layers read on their next forward."""
        self._slot_mapping.publish(slot_mapping)

    @property
    def supports_update_block_table(self) -> bool:
        # vLLM reuses metadata across groups keyed on spec and builder type, which
        # leaves out a draft's causal_override and a window-split group's window.
        return self.causal_override is None and not self.window_split

    def update_block_table(
        self,
        metadata: SpyreAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> SpyreAttentionMetadata:
        """``metadata``, built for this batch by a builder of this one's spec and not yet
        run, rebound to another group's block table: the page IDs are rebuilt as build()
        builds them, the masks and row tables are shared."""
        assert metadata.attention_mask_stacks is not None
        assert metadata.num_kv_heads == self.num_kv_heads
        assert (metadata.active_block_indices is None) == (self.sliding_window is None)
        self.publish_slot_mapping(slot_mapping)
        block_size = self.block_size
        num_active = [int(stack.shape[0]) for stack in metadata.attention_mask_stacks]
        active = metadata.active_block_indices
        real_num_blocks = [
            (int(n) + block_size - 1) // block_size
            for n in metadata.seq_lens[: metadata.num_seqs].tolist()
        ]
        blocks_per_seq = real_num_blocks if active is None else num_active
        bucketer = self._attn_bucketer

        def chunk_page_ids(
            call: SpyreAttentionMetadata | BatchedDecodeGroup, members: list[int]
        ) -> torch.Tensor:
            # In the layout build() gave this call.
            blocks = [blocks_per_seq[m] for m in members]
            if call.shared_slot_seqs is not None:
                plan = bucketer.shared_slot_plan(blocks)
                assert plan is not None
                return _shared_slot_page_ids(
                    members, plan, bucketer.shared_slots, blocks_per_seq, blk_table, active
                )
            assert call.padded_num_seqs is not None and call.padded_batch_blocks is not None
            return _chunk_page_ids(
                members, call.padded_num_seqs, call.padded_batch_blocks, blocks, blk_table, active
            )

        chunk_page_ids_cpu = None
        if metadata.padded_num_seqs is not None:
            chunk_page_ids_cpu = chunk_page_ids(metadata, list(range(metadata.num_decode_seqs)))
        decode_groups = None
        if metadata.decode_groups is not None:
            decode_groups = [
                replace(g, chunk_page_ids_cpu=chunk_page_ids(g, g.rows_cpu.tolist()))
                for g in metadata.decode_groups
            ]
        verify_chunk_page_ids_cpu = None
        if metadata.verify_chunk_page_ids_cpu is not None:
            # The verify group is the trailing sequences; its page table is rebuilt
            # as _plan_batched_verify builds it (the band mask and row tables depend
            # only on positions, so they stay shared).
            verify_num_seqs = metadata.verify_num_seqs
            b_seqs = metadata.verify_padded_num_seqs
            assert verify_num_seqs is not None and b_seqs is not None
            members = list(
                range(metadata.num_decode_seqs, metadata.num_decode_seqs + verify_num_seqs)
            )
            pbb = metadata.verify_chunk_page_ids_cpu.shape[0]
            blocks = [blocks_per_seq[m] for m in members]
            verify_chunk_page_ids_cpu = _chunk_page_ids(
                members, b_seqs, pbb, blocks, blk_table, active
            )
        return replace(
            metadata,
            block_table=blk_table,
            slot_mapping=slot_mapping,
            page_index_tables_cpu=_page_index_tables(
                blk_table,
                num_active,
                active,
                real_num_blocks,
            ),
            chunk_page_ids_cpu=chunk_page_ids_cpu,
            decode_groups=decode_groups,
            verify_chunk_page_ids_cpu=verify_chunk_page_ids_cpu,
        )

    def build_for_variant(
        self, bucket: SpyreAttnBucket, causal: bool = True
    ) -> SpyreAttentionMetadata:
        """Metadata for the one-sequence batch that runs ``bucket`` through the per-seq loop.

        A variant stands for every request of its shape, prefill or decode alike: the loop
        picks its kernel by query width and block count alone. A sliding window walks fewer
        pages than ``bucket.num_blocks``, so it pads up to them: torch-spyre then traces
        every kernel at the end of its range.
        """
        query_len = self._attn_bucketer.min_real_query_len(bucket.padded_query_len)
        kv_len = bucket.num_blocks * self.block_size
        assert query_len <= kv_len, f"{bucket} pairs a query length no sequence can reach"
        query_start_loc = torch.tensor([0, query_len], dtype=torch.int32)
        # Every block points at page 0, vLLM's null block: nothing real is read.
        return self.build(
            common_prefix_len=0,
            common_attn_metadata=CommonAttentionMetadata(
                query_start_loc=query_start_loc,
                query_start_loc_cpu=query_start_loc,
                seq_lens=torch.tensor([kv_len], dtype=torch.int32),
                num_reqs=1,
                num_actual_tokens=query_len,
                max_query_len=query_len,
                max_seq_len=kv_len,
                block_table_tensor=torch.zeros(1, bucket.num_blocks, dtype=torch.int32),
                slot_mapping=torch.zeros(query_len, dtype=torch.int64),
                causal=causal,
            ),
            per_seq_only=True,
            window_pages=bucket.num_blocks,
        )

    def build_for_batched_decode_variant(
        self, bucket: SpyreAttnBatchedDecodeBucket
    ) -> SpyreAttentionMetadata:
        """Metadata for the all-decode batch that dispatches to ``bucket``.

        ``num_seqs`` sequences of one query token each, all at the same length, so
        ``find_sequence_bucket`` and ``find_batched_blocks_bucket`` return the bucket's own
        values and ``decode_uniformity`` is 1. For a shared-slot bucket that is
        ``shared_slot_seqs`` sequences, which at its ``num_blocks`` need its chunk count.
        A sliding window pads them up to ``bucket.num_blocks``, as ``build_for_variant`` does.
        """
        num_seqs = bucket.num_seqs
        kv_len = bucket.num_blocks * self.block_size
        query_start_loc = torch.arange(num_seqs + 1, dtype=torch.int32)
        metadata = self.build(
            common_prefix_len=0,
            common_attn_metadata=CommonAttentionMetadata(
                query_start_loc=query_start_loc,
                query_start_loc_cpu=query_start_loc,
                seq_lens=torch.full((num_seqs,), kv_len, dtype=torch.int32),
                num_reqs=num_seqs,
                num_actual_tokens=num_seqs,
                max_query_len=1,
                max_seq_len=kv_len,
                # Every block points at page 0, vLLM's null block: nothing real is read.
                # As wide as build()'s per-seq padding, which a large-batch bucket can sit below.
                block_table_tensor=torch.zeros(
                    num_seqs, self._pad_num_blocks(bucket.num_blocks), dtype=torch.int32
                ),
                slot_mapping=torch.zeros(num_seqs, dtype=torch.int64),
                causal=True,
                is_prefilling=torch.zeros(num_seqs, dtype=torch.bool),
            ),
            window_pages=bucket.num_blocks,
        )
        assert metadata.padded_num_seqs is not None, (
            f"build() declined the batched path for {bucket}; the recorded variant would "
            "not be the one dispatch reaches"
        )
        return metadata

    def build_for_batched_verify_variant(
        self, bucket: SpyreAttnBatchedDecodeBucket
    ) -> SpyreAttentionMetadata:
        """Metadata for the all-verify batch that dispatches to ``bucket``.

        ``num_seqs`` sequences of ``query_len`` tokens each, all at one length, so the
        verify plan lands on the bucket's own values. Every block points at page 0,
        vLLM's null block: nothing real is read.
        """
        num_seqs = bucket.num_seqs
        width = bucket.query_len
        kv_len = bucket.num_blocks * self.block_size
        query_start_loc = torch.arange(num_seqs + 1, dtype=torch.int32) * width
        metadata = self.build(
            common_prefix_len=0,
            common_attn_metadata=CommonAttentionMetadata(
                query_start_loc=query_start_loc,
                query_start_loc_cpu=query_start_loc,
                seq_lens=torch.full((num_seqs,), kv_len, dtype=torch.int32),
                num_reqs=num_seqs,
                num_actual_tokens=num_seqs * width,
                max_query_len=width,
                max_seq_len=kv_len,
                block_table_tensor=torch.zeros(
                    num_seqs, self._pad_num_blocks(bucket.num_blocks), dtype=torch.int32
                ),
                slot_mapping=torch.zeros(num_seqs * width, dtype=torch.int64),
                causal=True,
                is_prefilling=torch.zeros(num_seqs, dtype=torch.bool),
            ),
            window_pages=bucket.num_blocks,
        )
        assert metadata.verify_padded_num_seqs is not None, (
            f"build() declined the verify path for {bucket}; the recorded variant would "
            "not be the one dispatch reaches"
        )
        return metadata


class SpyreAttentionBackend(AttentionBackend):
    """Paged KV-cache attention backend for Spyre."""

    accept_output_buffer: bool = True
    # False tells upstream the attention op does not write KV; attn_layer.py does, and
    # upstream inserts its own unified_kv_cache_update for layers attn_layer declines.
    forward_includes_kv_cache_update: bool = False
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        # Not reachable from an engine run today: the platform sets float16 for every
        # model, overwriting even an explicit `--dtype bfloat16`.
        torch.bfloat16,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        *FP8_KV_CACHE_DTYPES,
    ]

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        # Pages, buckets and recorded kernels exist for cache_config.block_size only;
        # upstream splits a larger manager block into it. Without a config, the 128-byte
        # stick (64 fp16 elements) is the only constraint.
        config = get_current_vllm_config_or_none()
        if config is None:
            return [MultipleOf(64)]
        return [config.cache_config.block_size]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # allocate_spyre_kv_caches and the sizing replay take a KVCacheTensor's block
        # stride as one layer's page, which holds only for a layer-outer layout.
        return (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC)

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type["SpyreAttentionImpl"]:
        return SpyreAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["SpyreAttentionMetadataBuilder"]:
        return SpyreAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        # K and V are separate tensors in SpyrePagedKVCache, each with this shape. Not an
        # upstream hook any more; Spyre's own source of truth for the page shape.
        return (num_blocks, num_kv_heads, block_size, head_size)

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        # Spyre stick size is 128 bytes; tensors are transferred as float16 (2 bytes),
        # so head_size must be a multiple of 64 (= 128 / 2) to satisfy stick alignment.
        return head_size % 64 == 0

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        if kv_cache_dtype is None:
            return True
        return kv_cache_dtype in cls.supported_kv_cache_dtypes


class SpyreAttentionImpl(AttentionImpl[SpyreAttentionMetadata]):
    """Online-softmax paged attention over a ``[num_blocks, KV, block_size, D]`` cache.

    Pages are read by indirect access, indexing the dense tensor with a device-resident
    page index. A float8 cache stores ``K / k_scale`` and ``V / v_scale``, dequantized on
    read.

    The KV store and the attention kernels are always compiled, under --enforce-eager
    too: the page gather is a 2-D subscript, and eager aten.index takes only a single
    1-D index (torch-spyre#4334, tracked by test_spyre_indirect_page_gather_2d_index).
    """

    # False for layers that keep no KV cache (encoder self-attention).
    keeps_kv_cache: ClassVar[bool] = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        if sinks is not None and sinks.shape != (num_heads,):
            raise ValueError(
                f"attention sinks must have one logit per query head ({num_heads}), "
                f"got shape {tuple(sinks.shape)}"
            )
        self._sinks_source = sinks
        self._sinks_device: torch.Tensor | None = None
        # Backstop for the platform's `uses_alibi` check, which is a heuristic over HF config.
        if alibi_slopes is not None:
            raise NotImplementedError("ALiBi is not supported by the Spyre attention backends.")
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.num_queries_per_kv = num_heads // num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type

        # TorchSpyrePlatform.check_and_update_config enforces float16 or bfloat16.
        _dtype = get_current_vllm_config().model_config.dtype
        self.model_dtype: torch.dtype = _dtype if isinstance(_dtype, torch.dtype) else torch.float16

        model_dtype_str = str(self.model_dtype).removeprefix("torch.")
        fp8_requested = kv_cache_dtype in FP8_KV_CACHE_DTYPES
        self.kv_cache_fp8 = fp8_requested and self.keeps_kv_cache
        # Upstream sizes every other quantized dtype (fp8_e5m2, fp8_inc, nvfp4, ...) as
        # uint8 bytes too, which allocate_pages would silently store as e4m3.
        if not fp8_requested and kv_cache_dtype not in ("auto", "float16", "bfloat16"):
            raise ValueError(
                f"kv_cache_dtype={kv_cache_dtype} is not supported on Spyre; use 'auto', "
                f"'{model_dtype_str}' or one of {', '.join(FP8_KV_CACHE_DTYPES)} "
                "(float8 e4m3)."
            )
        if self.kv_cache_fp8:
            # A float8 stick holds 128 elements.
            if head_size % 128:
                raise ValueError(
                    f"kv_cache_dtype={kv_cache_dtype} needs head_size % 128 == 0, got {head_size}."
                )
        # The kernels read a page at model dtype and Spyre has no cast on the way in, so
        # the two 2-byte dtypes are not interchangeable per-cache. A layer without a cache
        # has nothing to apply an fp8 dtype to; upstream passes the engine-wide one.
        elif not fp8_requested and kv_cache_dtype not in ("auto", model_dtype_str):
            raise ValueError(
                f"kv_cache_dtype={kv_cache_dtype} does not match the model dtype "
                f"{self.model_dtype} on Spyre; use 'auto'."
            )
        # Per-layer (k_scale, v_scale); see `prepare_kv_scales`.
        self._kv_scales: tuple[float, float] | None = None

        # Normalise the API's Optional[float] into a plain float so the kernel
        # can bake it as a closure constant. logits_soft_cap == 0.0 disables
        # soft-capping (kernel takes the same path as upstream).
        self.logits_soft_cap: float = 0.0 if logits_soft_cap is None else float(logits_soft_cap)

        # At construction: forward() runs past a custom-op boundary that loses the config.
        self.block_size: int = get_current_vllm_config().cache_config.block_size

        # Always compiled: eager index_copy_ rejects an int32 index and falls
        # back to CPU with an int64 one.
        self._reshape_fn = torch.compile(reshape_and_cache_kernel, dynamic=False)
        if self.kv_cache_fp8:
            self._reshape_fn = _without_sdsc_reuse(self._reshape_fn)
        self._decode_fn = _batched_decode_compiled

        self._kv_slots: SpyrePagedKVCache | None = None

        # Constant for the run, so the kernel's arguments never carry the model
        # graph's token count. The +1 keeps every gather a strict subset: selecting
        # a whole source faults the device (torch-spyre#4033).
        self.staging_rows: int = (
            get_current_vllm_config().scheduler_config.max_num_batched_tokens + 1
        )
        self._staging: tuple[torch.Tensor, torch.Tensor] | None = None
        self._group_staging: torch.Tensor | None = None

        logger.debug_once(
            "Using SpyreAttentionBackend with a head-major paged KV cache, LX-resident pages"
        )

    def _staging_buffers(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Constant-shaped query and output buffers the kernel is called on.

        The kernel cannot take the caller's buffers: their row count is the model
        graph's token bucket, which Dynamo then guards on, so no recorded variant
        ever matches. A bucket-sized view of them does not help either -- the view
        is what carries the guarded row count. Allocated whole and reused, at one
        size for the whole run.

        Row-outermost: the kernels gather from and scatter into the row axis, which the
        default tiled layout would relayout whole per call.
        """
        if self._staging is None:
            shape = (self.staging_rows, self.num_heads, self.head_size)
            layout = row_outermost_layout(shape, self.model_dtype)
            self._staging = (
                convert(
                    torch.zeros(shape, dtype=self.model_dtype),
                    device,
                    device_layout=layout,
                ),
                convert(
                    torch.zeros(shape, dtype=self.model_dtype),
                    device,
                    device_layout=layout,
                ),
            )
            # Each grouped dispatch writes its batch here before the scatter into
            # out_staging; same shape and layout, so it matches the recorded variants. A
            # shared-slot chunk cap splits calls too.
            if envs.SPYRE_JAGGED_DECODE or envs.SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS > 0:
                self._group_staging = convert(
                    torch.zeros(shape, dtype=self.model_dtype), device, device_layout=layout
                )
        return self._staging

    def staging_buffers(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Public accessor so ``attn_layer`` can stage inside the traced graph."""
        return self._staging_buffers(device)

    def _device_sinks(self, device: torch.device) -> torch.Tensor | None:
        """The layer's sink logits as ``[num_kv_heads, num_queries_per_kv, 1]`` on ``device``.

        Kv-major, matching the kernels' head order. Built on first use and dropped by
        ``process_weights_after_loading``. ``model.to("spyre")`` keeps the parameter object,
        so the source is the tensor a reload writes.
        """
        if self._sinks_source is None:
            return None
        if self._sinks_device is None:
            sinks = convert(self._sinks_source, device="cpu", dtype=self.model_dtype)
            self._sinks_device = convert(
                sinks.reshape(self.num_kv_heads, self.num_queries_per_kv, 1), device
            )
        return self._sinks_device

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        # Loaded (or reloaded) weights replace the sink values; rebuild on next use.
        self._sinks_device = None

    def _assert_query_fits_staging(self, padded_query_len: int) -> None:
        assert padded_query_len < self.staging_rows, (
            f"padded_query_len={padded_query_len} needs a query buffer wider than "
            "itself; a gather selecting its whole source faults the device"
        )

    def _batched_decode_preconditions_met(
        self, attn_metadata: "SpyreAttentionMetadata", kv_pages: torch.Tensor
    ) -> bool:
        # Layer 0's builder gates on the decode count and the bucket lattice.
        if attn_metadata.padded_num_seqs is None:
            return False
        assert attn_metadata.blocks_per_chunk is not None
        # The recorder's bound: a gather of the whole cache faults the device
        # (torch-spyre#4033), so warmup skips these variants and the per-seq loop serves them.
        return attn_metadata.padded_num_seqs * attn_metadata.blocks_per_chunk < kv_pages.shape[0]

    def _batched_verify_preconditions_met(
        self, attn_metadata: "SpyreAttentionMetadata", kv_pages: torch.Tensor
    ) -> bool:
        # The builder's gate (uniform width, causal, target-side) is encoded by the
        # verify fields being present; this adds the impl's own bounds.
        if attn_metadata.verify_padded_num_seqs is None:
            return False
        width = attn_metadata.verify_query_len
        assert width is not None
        # The recorder only warms buckets whose padded token count fits the staging
        # buffers; a real group can schedule below that while its bucket does not,
        # so decline here rather than compile mid-serving. Strict: the pack gather's
        # b_seqs * width index must stay a strict subset of the staging source.
        if attn_metadata.verify_padded_num_seqs * width >= self.staging_rows:
            return False
        assert attn_metadata.verify_blocks_per_chunk is not None
        # The recorder's bound, as decode's (torch-spyre#4033).
        return (
            attn_metadata.verify_padded_num_seqs * attn_metadata.verify_blocks_per_chunk
            < kv_pages.shape[0]
        )

    def _run_batched_verify(
        self,
        query_dev: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        attn_metadata: "SpyreAttentionMetadata",
        output: torch.Tensor,
    ) -> None:
        """One batched call over the verify group: pack, walk, unpack — three chained
        compiled artifacts (the fused graph trips an assertion inside torch-spyre's
        compiler; bench_probe_5b). The walk reuses the batched-decode wrapper with a
        pre-packed query, the band as its mask and the merged width as its query axis.
        """
        b_seqs = attn_metadata.verify_padded_num_seqs
        blocks_per_chunk = attn_metadata.verify_blocks_per_chunk
        width = attn_metadata.verify_query_len
        assert b_seqs is not None and blocks_per_chunk is not None and width is not None
        if attn_metadata.verify_band_dev is None:
            self._mirror_batched_verify_indices(attn_metadata, k_pages.device)
        assert attn_metadata.verify_gather_rows_dev is not None
        assert attn_metadata.verify_chunk_page_ids_dev is not None
        assert attn_metadata.verify_band_dev is not None
        assert attn_metadata.verify_scatter_rows_dev is not None
        assert attn_metadata.verify_unpack_rows_dev is not None
        # The kernels write the staging buffers warmup recorded with.
        q_staging, _ = self._staging_buffers(query_dev.device)
        assert query_dev is q_staging, "batched verify runs on the staging buffers only"
        assert output.shape == q_staging.shape and output.dtype == q_staging.dtype

        q = _pack_multi_query_compiled(
            query_dev,
            attn_metadata.verify_gather_rows_dev,
            entries=blocks_per_chunk * b_seqs,
            query_len=width,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            chunks=blocks_per_chunk,
        )
        scale, v_scale = self._read_scales()
        sinks = self._device_sinks(k_pages.device)
        if sinks is not None:
            # Per-head sinks tiled over each head's verify tokens: the merged query
            # axis is qpk-major, index = group * width + token.
            gqa = self.num_heads // self.num_kv_heads
            sinks = (
                sinks.unsqueeze(2)
                .expand(self.num_kv_heads, gqa, width, 1)
                .reshape(self.num_kv_heads, gqa * width, 1)
            )
        attn = _run_with_capped_cores(
            b_seqs * blocks_per_chunk * self.num_kv_heads,
            self._decode_fn,
            query=q,
            rep_row_ids=None,
            k_pages=k_pages,
            v_pages=v_pages,
            chunk_page_ids=attn_metadata.verify_chunk_page_ids_dev,
            mask_by_chunk=attn_metadata.verify_band_dev,
            chunk_range=attn_metadata.verify_chunk_range,
            scale=scale,
            num_seqs=b_seqs,
            blocks_per_chunk=blocks_per_chunk,
            num_kv_heads=self.num_kv_heads,
            num_queries_per_kv=(self.num_heads // self.num_kv_heads) * width,
            block_size=attn_metadata.block_size,
            head_size=self.head_size,
            logits_soft_cap=self.logits_soft_cap,
            out=None,
            v_scale=v_scale,
            sinks=sinks,
        )
        _unpack_multi_query_compiled(
            attn,
            attn_metadata.verify_unpack_rows_dev,
            attn_metadata.verify_scatter_rows_dev,
            output,
            head_size=self.head_size,
        )

    # `kv_cache` widens the base's `torch.Tensor` to `SpyrePagedKVCache`,
    # which the runner's KV cache init (`v1/worker/spyre/kv_cache.py`) allocates
    # and `bind_kv_cache` smuggles through a dict typed `dict[str, Tensor]`.
    # The matching pair of overrides preserves the runtime contract; ty
    # cannot see the co-evolution.
    @_record_function("spyre_attn::forward")
    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,  # [num_tokens, num_heads, head_size]
        key: torch.Tensor,  # [num_tokens, num_kv_heads, head_size]
        value: torch.Tensor,  # [num_tokens, num_kv_heads, head_size]
        kv_cache: SpyrePagedKVCache,
        attn_metadata: SpyreAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return output

        k_pages, v_pages = kv_cache
        _target_device = k_pages.device

        # The mask stacks are mirrored lazily, by the only code that reads them: when
        # the batched kernel covers every decode sequence the per-sequence loop never
        # runs, and transferring for it would be pure waste.

        # The KV write is not here: attn_layer.py traces it for the layers it splits,
        # and upstream's own unified_kv_cache_update op covers the rest.

        # Mirror batched-decode precomputes to device once per step, only for
        # layers whose impl can actually use the batched kernel (skips eager attention).
        if (
            not self._grouped_decode_preconditions_met(attn_metadata, k_pages)
            and self._batched_decode_preconditions_met(attn_metadata, k_pages)
            and attn_metadata.rep_row_ids_dev is None
        ):
            self._mirror_batched_decode_indices(attn_metadata, _target_device)

        output = self._online_softmax_attention(
            query,
            k_pages,
            v_pages,
            attn_metadata,
            output,
            _target_device,
        )

        return output

    def graph_key(self) -> tuple:
        """The kernel arguments that may differ between layers of one attention group."""
        return (
            self.num_heads,
            self.scale,
            self.logits_soft_cap,
            self._kv_scales,
            self._sinks_source is not None,
        )

    def record_graphs(
        self,
        layer: AttentionLayer,
        kv_cache: SpyrePagedKVCache,
        builder: "SpyreAttentionMetadataBuilder",
        *,
        causal: bool = True,
    ) -> int:
        """Compile every attention variant the builder's bucketer enumerates.

        Called from warmup, after the KV cache exists, since the kernel
        ``index_select``s real pages. A failing variant is logged and skipped, not
        raised, so it cannot take down engine startup; dispatch then compiles it on
        first use.
        """
        num_pages = kv_cache[0].shape[0]
        bucketer = builder.attn_bucketer
        variants = bucketer.variants()
        decode_variants = bucketer.shared_slot_variants() + bucketer.batched_decode_variants()
        # Verify variants warm only where dispatch can reach them: target-side
        # builders (a draft's groups set causal_override, and build() gates on it
        # being None) and within the staging width — a verify variant's batch holds
        # num_seqs * query_len token rows. Windowed groups and sinks are served too.
        verify_variants = bucketer.verify_variants() if builder.causal_override is None else []
        # Strict: the pack gather's index (b_seqs * query_len rows) must stay below
        # the staging buffer's row count (torch-spyre#4033).
        verify_variants = [
            v for v in verify_variants if v.num_seqs * v.query_len < self.staging_rows
        ]
        t_start = time.time()

        # Belt-and-suspenders: platform._raise_dynamo_recompile_limits already
        # raises this globally, but bump it here too in case that hasn't run.
        prev_limit = torch._dynamo.config.accumulated_recompile_limit
        torch._dynamo.config.accumulated_recompile_limit = max(  # ty: ignore[invalid-assignment]
            prev_limit,
            4 * (len(variants) + len(decode_variants) + len(verify_variants)) + 64,
        )

        logger.info(
            "Recording %d per-seq + %d batched-decode + %d verify attention variants for layer...",
            len(variants),
            len(decode_variants),
            len(verify_variants),
        )
        try:
            recorded = self._record_all(variants, layer, kv_cache, builder, num_pages, causal)
            recorded_decode = self._record_batched_all(
                decode_variants + verify_variants, layer, kv_cache, builder, num_pages
            )
        finally:
            torch._dynamo.config.accumulated_recompile_limit = prev_limit

        if recorded == 0 and variants:
            # Recording nothing is a broken pass, not a degenerate bucket set: the
            # fallback is a full Inductor compile on every shape mid-serving.
            logger.warning_once(
                "Recorded none of the %d attention variants; every shape will compile "
                "on first use. The per-variant warnings above carry the reason.",
                len(variants),
            )
        logger.info(
            "Recorded %d/%d per-seq and %d/%d batched-decode attention variants in %.2fs.",
            recorded,
            len(variants),
            recorded_decode,
            len(decode_variants) + len(verify_variants),
            time.time() - t_start,
        )
        return recorded + recorded_decode

    def _record_all(
        self,
        variants: "list[SpyreAttnBucket]",
        layer: AttentionLayer,
        kv_cache: SpyrePagedKVCache,
        builder: "SpyreAttentionMetadataBuilder",
        num_pages: int,
        causal: bool,
    ) -> int:
        recorded: set[SpyreAttnBucket] = set()
        for i, bucket in enumerate(variants, start=1):
            if bucket.num_blocks > num_pages:
                # The buckets are sized from max_model_len; a memory-constrained cache
                # allocates fewer pages than that many distinct blocks to gather.
                continue
            t0 = time.time()
            try:
                realized = self._record_one(
                    bucket, layer, kv_cache, builder, recorded, causal=causal
                )
            except Exception:
                logger.warning(
                    "Attention variant %s failed to record; it will compile on first use instead.",
                    bucket,
                    exc_info=True,
                )
                continue
            if realized is None:
                continue
            recorded.add(realized)
            logger.debug(
                "  [%d/%d] recorded %s in %.2fs",
                i,
                len(variants),
                realized,
                time.time() - t0,
            )
        return len(recorded)

    def _record_one(
        self,
        bucket: "SpyreAttnBucket",
        layer: AttentionLayer,
        kv_cache: SpyrePagedKVCache,
        builder: "SpyreAttentionMetadataBuilder",
        recorded: "set[SpyreAttnBucket]",
        *,
        causal: bool = True,
    ) -> "SpyreAttnBucket | None":
        """Trace the kernel ``bucket`` needs; None if ``build()`` realized one already traced."""
        attn_metadata = builder.build_for_variant(bucket, causal=causal)
        assert attn_metadata.attention_mask_stacks is not None
        realized = SpyreAttnBucket(
            num_blocks=int(attn_metadata.attention_mask_stacks[0].shape[0]),
            padded_query_len=attn_metadata.aligned_query_lens[0],
        )
        # build() rounds onto the bucketer's own buckets, or with a page range onto its page
        # counts, so a mismatch means the two have drifted and dispatch can ask for a kernel
        # warmup never recorded.
        expected = bucket
        if builder.attn_bucketer.page_range is not None:
            expected = replace(
                bucket,
                num_blocks=builder.attn_bucketer.find_declared_pages(
                    bucket.num_blocks, prefill=bucket.padded_query_len > 1
                ),
            )
        if realized != expected:
            logger.warning(
                "Attention variant %s realized as %s; the bucketer and build() have "
                "diverged and some shapes will compile on first use.",
                bucket,
                realized,
            )
        if realized in recorded:
            return None

        # The staging buffers take the same pre-staged path attn_layer takes, so no
        # extra copies get traced. key/value are unused: attn_layer does the KV write.
        q_staging, out_staging = self._staging_buffers(kv_cache[0].device)
        self.forward(layer, q_staging, q_staging, q_staging, kv_cache, attn_metadata, out_staging)
        return realized

    def _record_batched_all(
        self,
        variants: "list[SpyreAttnBatchedDecodeBucket]",
        layer: AttentionLayer,
        kv_cache: SpyrePagedKVCache,
        builder: "SpyreAttentionMetadataBuilder",
        num_pages: int,
    ) -> int:
        # Checked once, outside the try below: the store these recordings trace needs
        # staging wider than the widest bucket's token rows — a verify variant holds
        # num_seqs * query_len of them, and its query gather must be a strict subset
        # of the staging source — and swallowing that would leave dispatch tracing
        # the fallback scatter instead.
        widest = max((v.num_seqs * v.query_len for v in variants), default=0)
        assert self.staging_rows > widest, (
            f"staging buffers hold {self.staging_rows} rows, not more than the widest "
            f"variant's {widest} token rows; the recorded variants would not be the "
            "ones dispatch reaches"
        )

        recorded: set[tuple[int, int, int, bool, bool, int]] = set()
        for i, bucket in enumerate(variants, start=1):
            t0 = time.time()
            try:
                realized = self._record_batched_one(
                    bucket, layer, kv_cache, builder, recorded, num_pages
                )
            except Exception:
                logger.warning(
                    "Batched decode variant %s failed to record; it will compile on first "
                    "use instead.",
                    bucket,
                    exc_info=True,
                )
                continue
            if realized is None:
                continue
            recorded.add(realized)
            logger.debug(
                "  [%d/%d] recorded %s in %.2fs",
                i,
                len(variants),
                realized,
                time.time() - t0,
            )
        if envs.SPYRE_JAGGED_DECODE or builder.attn_bucketer.splits_shared_slot_calls:
            self._record_group_scatter(sorted({v.num_seqs for v in variants}), kv_cache)
        return len(recorded)

    def _record_group_scatter(self, seq_buckets: list[int], kv_cache: SpyrePagedKVCache) -> None:
        device = kv_cache[0].device
        _, out_staging = self._staging_buffers(device)
        group_out = self._group_staging
        assert group_out is not None
        for b in seq_buckets:
            rows = convert(self._group_store_rows([], b), device=device)
            _scatter_rows_compiled(out_staging, rows, group_out)

    def _record_batched_one(
        self,
        bucket: "SpyreAttnBatchedDecodeBucket",
        layer: AttentionLayer,
        kv_cache: SpyrePagedKVCache,
        builder: "SpyreAttentionMetadataBuilder",
        recorded: "set[tuple[int, int, int, bool, bool, int]]",
        num_pages: int,
    ) -> "tuple[int, int, int, bool, bool, int] | None":
        """Trace the batched kernel ``bucket`` needs; None if already traced or unreachable.

        Returns the ``(num_seqs, blocks_per_chunk, num_chunks, dynamic_chunks,
        shared_slots, query_len)`` key the metadata ``build()`` produced actually
        dispatches on, not ``bucket``'s own; num_seqs is the output row count.
        """
        if bucket.query_len > 1:
            attn_metadata = builder.build_for_batched_verify_variant(bucket)
            assert attn_metadata.verify_padded_num_seqs is not None
            assert attn_metadata.verify_blocks_per_chunk is not None
            assert attn_metadata.verify_chunk_page_ids_cpu is not None
            realized = (
                attn_metadata.verify_padded_num_seqs,
                attn_metadata.verify_blocks_per_chunk,
                attn_metadata.verify_chunk_page_ids_cpu.shape[0]
                // attn_metadata.verify_blocks_per_chunk,
                attn_metadata.verify_chunk_range is not None,
                False,
                bucket.query_len,
            )
            gather_rows = (
                attn_metadata.verify_padded_num_seqs * attn_metadata.verify_blocks_per_chunk
            )
        else:
            attn_metadata = builder.build_for_batched_decode_variant(bucket)
            assert attn_metadata.batched_out_rows is not None
            assert attn_metadata.padded_num_seqs is not None
            assert attn_metadata.blocks_per_chunk is not None
            assert attn_metadata.chunk_page_ids_cpu is not None
            realized = (
                attn_metadata.batched_out_rows,
                attn_metadata.blocks_per_chunk,
                attn_metadata.chunk_page_ids_cpu.shape[0] // attn_metadata.blocks_per_chunk,
                attn_metadata.chunk_range is not None,
                attn_metadata.shared_slot_seqs is not None,
                1,
            )
            gather_rows = attn_metadata.padded_num_seqs * attn_metadata.blocks_per_chunk
        # build() rounds onto the bucketer's own buckets, so a mismatch means the two have
        # drifted and dispatch can ask for a kernel warmup never recorded.
        requested = (
            bucket.num_seqs,
            bucket.blocks_per_chunk,
            bucket.num_chunks,
            bucket.dynamic_chunks,
            bucket.shared_slots,
            bucket.query_len,
        )
        if realized != requested:
            logger.warning(
                "Batched decode variant %s realized as %s; the bucketer and build() have "
                "diverged and some shapes will compile on first use.",
                requested,
                realized,
            )
        # The kernel gathers `entries` pages per chunk, not num_blocks of them, and
        # selecting a whole source faults the device (torch-spyre#4033). This keys on
        # what build() realized, to skip only the variants dispatch cannot reach either.
        if gather_rows >= num_pages:
            return None
        if realized in recorded:
            return None

        q_staging, out_staging = self._staging_buffers(kv_cache[0].device)
        self.forward(layer, q_staging, q_staging, q_staging, kv_cache, attn_metadata, out_staging)
        return realized

    @classmethod
    def allocate_pages(
        cls, num_blocks: int, spec: AttentionSpec, device: torch.device
    ) -> SpyrePagedKVCache:
        """Allocate the paged K/V tensors in the layout this impl's kernels read."""
        dtype, shape, layout = cls._page_geometry(num_blocks, spec)

        def _zeroed():
            return torch.empty(shape, dtype=dtype, device=device, device_layout=layout).zero_()  # ty: ignore[no-matching-overload]

        return SpyrePagedKVCache(_zeroed(), _zeroed())

    @classmethod
    def view_pages(
        cls, pages: SpyrePagedKVCache, num_blocks: int, spec: AttentionSpec
    ) -> SpyrePagedKVCache:
        """``pages``' storage in this impl's page layout for ``spec``.

        Page rows are outermost and dense, so block ``b`` covers the same bytes in every
        page shape of the same size, as upstream's KV cache group overlay requires.
        """
        from torch_spyre._C import (
            as_strided_with_layout,
            get_device_size_in_bytes,
            get_spyre_tensor_layout,
        )

        dtype, shape, layout = cls._page_geometry(num_blocks, spec)
        stride = torch.empty(shape, device="meta").stride()

        def _view(base: torch.Tensor) -> torch.Tensor:
            have = get_device_size_in_bytes(get_spyre_tensor_layout(base))
            need = get_device_size_in_bytes(layout)
            if base.dtype != dtype or have != need:
                raise ValueError(
                    f"KV pages {tuple(base.shape)} {base.dtype} ({have} device bytes) cannot "
                    f"be viewed as {shape} {dtype} ({need} device bytes)."
                )
            return as_strided_with_layout(base, shape, stride, 0, layout)

        return SpyrePagedKVCache(
            k_pages=_view(pages.k_pages),
            v_pages=_view(pages.v_pages),
        )

    @staticmethod
    def _page_geometry(num_blocks: int, spec: AttentionSpec):
        # Upstream sizes an fp8 cache as uint8 bytes; the pages hold e4m3 values.
        dtype = torch.float8_e4m3fn if spec.dtype == torch.uint8 else spec.dtype
        layout = head_major_kv_layout(
            num_blocks * spec.num_kv_heads, spec.block_size, spec.head_size, dtype
        )
        return dtype, (num_blocks, spec.num_kv_heads, spec.block_size, spec.head_size), layout

    def _kernel_kv_scales(self) -> tuple[float | None, float | None]:
        """The (k_scale, v_scale) store arguments; both None for a model-dtype cache."""
        if not self.kv_cache_fp8:
            return None, None
        assert self._kv_scales is not None, (
            "KV scales unresolved: the runner reads them at load (resolve_kv_scales)"
        )
        return self._kv_scales

    def _read_scales(self) -> tuple[float, float | None]:
        """The softmax scale with k_scale folded in, and the kernels' v_scale (None if unscaled)."""
        if not self.kv_cache_fp8:
            return self.scale, None
        k_scale, v_scale = self._kernel_kv_scales()
        assert k_scale is not None
        return self.scale * k_scale, v_scale

    def kv_write_index(self, slot_mapping: torch.Tensor, device: torch.device) -> torch.Tensor:
        """``[KV, T]``: head h of the token at ``block * block_size + offset`` lives at row
        ``(block * num_kv_heads + h) * block_size + offset``."""
        block = torch.div(slot_mapping, self.block_size, rounding_mode="floor")
        base = block * self.num_kv_heads * self.block_size + slot_mapping % self.block_size
        heads = torch.arange(self.num_kv_heads).unsqueeze(1) * self.block_size
        return convert(base.unsqueeze(0) + heads, device=device)

    def kv_slot_views(self, kv_cache: SpyrePagedKVCache) -> SpyrePagedKVCache:
        """One row per (block, kv_head, token), which is what ``kv_write_index`` indexes.

        Built once outside any graph: Inductor cannot lower a store through a view of a
        Spyre-layout tensor created inside a graph.
        """
        if self._kv_slots is None:
            k_pages, v_pages = kv_cache
            shape = (-1, k_pages.shape[3])
            self._kv_slots = SpyrePagedKVCache(k_pages.view(shape), v_pages.view(shape))
        return self._kv_slots

    def prepare_kv_scales(self, layer: AttentionLayer | None) -> None:
        """Read the layer's float8 KV scales as floats (a [1] tensor fails torch-spyre's
        pointwise layout pass). The runner calls it at load and after a reload."""
        if not self.kv_cache_fp8:
            return
        # Set by upstream after weight loading.
        self._kv_scales = (
            float(getattr(layer, "_k_scale_float", 1.0)),
            float(getattr(layer, "_v_scale_float", 1.0)),
        )

    def do_kv_cache_update(
        self,
        layer: AttentionLayer | None,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: SpyrePagedKVCache,
        slot_mapping: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter new K/V tokens into their cache rows; ``slot_mapping`` is the ``[KV, T]``
        index from ``kv_write_index``.

        Returns the mutated K row view, which the caller hands to the attention op to
        order the scatter before the read.
        """
        # A source on the wrong device falls back to CPU silently, without raising.
        assert key.device.type == kv_cache[0].device.type, (
            f"kv cache update source is on {key.device.type}, pages on {kv_cache[0].device.type}"
        )
        k_rows, v_rows = self.kv_slot_views(kv_cache)
        k_scale, v_scale = self._kernel_kv_scales()
        self._reshape_fn(key, value, k_rows, v_rows, slot_mapping, k_scale=k_scale, v_scale=v_scale)
        # Only k_rows is returned; Inductor fuses the stores into one kernel, so
        # ordering the read after it covers the V write too.
        return k_rows

    def _run_batched_decode_dispatch(
        self,
        query_dev: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        attn_metadata: SpyreAttentionMetadata,
        output: torch.Tensor,
    ) -> None:
        # Spyre-lowering shapes drive several structural choices here: K/V/q keep
        # (entries, KV) as the two batch axes lower_bmm allows; for_each_tile keeps
        # each chunk block-major to avoid an int32 index relayout; and the kernel writes
        # decode row i to staging row i, valid because the decode prefix's query rows are
        # range(num_decode_seqs) (asserted in the builder).
        b_seqs = attn_metadata.padded_num_seqs
        blocks_per_chunk = attn_metadata.blocks_per_chunk
        block_size = attn_metadata.block_size

        assert b_seqs is not None and blocks_per_chunk is not None
        assert attn_metadata.rep_row_ids_dev is not None
        assert attn_metadata.chunk_page_ids_dev is not None
        assert attn_metadata.mask_by_chunk_dev is not None
        assert (attn_metadata.shared_slot_seqs is None) == (attn_metadata.slot_onehot_dev is None)
        # The kernel's store writes out[:out_rows] -- the seq bucket or the shared-slot rows,
        # not the real count -- into the staging buffers warmup recorded with.
        q_staging, _ = self._staging_buffers(query_dev.device)
        assert query_dev is q_staging, "batched decode runs on the staging buffers only"
        assert output.shape == q_staging.shape and output.dtype == q_staging.dtype

        self._run_batched_decode(
            query_dev,
            attn_metadata.rep_row_ids_dev,
            k_pages,
            v_pages,
            attn_metadata.chunk_page_ids_dev,
            attn_metadata.mask_by_chunk_dev,
            attn_metadata.chunk_range,
            b_seqs,
            blocks_per_chunk,
            block_size,
            output,
            attn_metadata.slot_onehot_dev,
        )

    def _grouped_decode_preconditions_met(
        self, attn_metadata: "SpyreAttentionMetadata", kv_pages: torch.Tensor
    ) -> bool:
        groups = attn_metadata.decode_groups
        if groups is None:
            return False
        # The recorder's bound, per group (torch-spyre#4033).
        return all(g.padded_num_seqs * g.blocks_per_chunk < kv_pages.shape[0] for g in groups)

    def _run_grouped_decode(
        self,
        query_dev: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        attn_metadata: SpyreAttentionMetadata,
        output: torch.Tensor,
        device: torch.device,
    ) -> None:
        assert attn_metadata.decode_groups is not None
        _, out_staging = self._staging_buffers(device)
        group_out = self._group_staging
        assert group_out is not None
        assert output is out_staging, "grouped decode runs on the staging buffers only"
        for group in attn_metadata.decode_groups:
            if group.metadata is None:
                group.metadata = replace(
                    attn_metadata,
                    num_decode_seqs=group.num_seqs,
                    padded_num_seqs=group.padded_num_seqs,
                    blocks_per_chunk=group.blocks_per_chunk,
                    padded_batch_blocks=group.padded_batch_blocks,
                    rep_row_ids_cpu=group.rep_row_ids_cpu,
                    rep_row_ids_dev=None,
                    chunk_page_ids_cpu=group.chunk_page_ids_cpu,
                    chunk_page_ids_dev=None,
                    mask_by_chunk_cpu=group.mask_by_chunk_cpu,
                    mask_by_chunk_dev=None,
                    chunk_range=group.chunk_range,
                    shared_slot_seqs=group.shared_slot_seqs,
                    slot_onehot_cpu=group.slot_onehot_cpu,
                    slot_onehot_dev=None,
                    decode_groups=None,
                )
                self._mirror_batched_decode_indices(group.metadata, device)
                group.rows_dev = convert(
                    self._group_store_rows(
                        group.rows_cpu.tolist(), group.shared_slot_seqs or group.padded_num_seqs
                    ),
                    device=device,
                )
            self._run_batched_decode_dispatch(
                query_dev, k_pages, v_pages, group.metadata, group_out
            )
            assert group.rows_dev is not None
            _scatter_rows_compiled(output, group.rows_dev, group_out)

    def _group_store_rows(self, rows: list[int], padded_num_seqs: int) -> torch.Tensor:
        # Padded to the seq bucket so the store compiles once per bucket. Padding writes the
        # spare last row: any row below it may hold another group's output.
        scratch = self.staging_rows - 1
        assert all(r < scratch for r in rows), f"decode rows {rows} reach the scratch row {scratch}"
        return torch.tensor(rows + [scratch] * (padded_num_seqs - len(rows)), dtype=torch.int32)

    @staticmethod
    def _mirror_chunked_indices(
        chunk_page_ids_cpu: torch.Tensor,
        mask_cpu: torch.Tensor,
        b: int,
        bpc: int,
        chunk_range: DynamicRange | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The chunked device upload both batched paths share: page ids reshaped to
        [c, e, 1] (torch-spyre#4603: each page ID gets its own stick) and the mask
        split per chunk, both with the chunk axis outermost under a range
        (torch-spyre#6026: copying part of a chunk-spread buffer is slower than
        copying all of it)."""
        e = bpc * b
        c = chunk_page_ids_cpu.shape[0] // bpc
        idx = chunk_page_ids_cpu.reshape(c, bpc, b).reshape(c, e, 1).to(torch.int32).contiguous()
        mask = mask_cpu.reshape(c, bpc, b, *mask_cpu.shape[2:])
        # CPU unit tests run this path too, and only a copy to Spyre takes `dynamic=`.
        if chunk_range is not None and device.type == "spyre":
            idx_layout = temporary_chunk_major_page_index_layout(chunk_range["max"], e)
            mask_layout = row_outermost_layout((chunk_range["max"], *mask.shape[1:]), mask.dtype)
            # The mask's last dim is block_size, a multiple of 64, so it is whole sticks.
            assert mask_layout is not None
            dynamic = {0: chunk_range}
            return (
                idx.to(device, dynamic=dynamic, device_layout=idx_layout),  # ty: ignore[no-matching-overload]
                mask.to(device, dynamic=dynamic, device_layout=mask_layout),  # ty: ignore[no-matching-overload]
            )
        return (
            convert(
                idx, device=device, device_layout=temporary_chunk_major_page_index_layout(c, e)
            ),
            convert(mask, device=device),
        )

    def _mirror_batched_decode_indices(
        self, attn_metadata: "SpyreAttentionMetadata", device: torch.device
    ) -> None:
        assert attn_metadata.rep_row_ids_cpu is not None
        assert attn_metadata.chunk_page_ids_cpu is not None
        assert attn_metadata.mask_by_chunk_cpu is not None
        attn_metadata.rep_row_ids_dev = convert(attn_metadata.rep_row_ids_cpu, device=device)
        if attn_metadata.shared_slot_seqs is not None:
            assert attn_metadata.slot_onehot_cpu is not None
            attn_metadata.slot_onehot_dev = convert(attn_metadata.slot_onehot_cpu, device=device)
        assert attn_metadata.padded_num_seqs is not None
        assert attn_metadata.blocks_per_chunk is not None
        (
            attn_metadata.chunk_page_ids_dev,
            attn_metadata.mask_by_chunk_dev,
        ) = self._mirror_chunked_indices(
            attn_metadata.chunk_page_ids_cpu,
            attn_metadata.mask_by_chunk_cpu,
            attn_metadata.padded_num_seqs,
            attn_metadata.blocks_per_chunk,
            attn_metadata.chunk_range,
            device,
        )

    def _mirror_batched_verify_indices(
        self, attn_metadata: "SpyreAttentionMetadata", device: torch.device
    ) -> None:
        assert attn_metadata.verify_gather_rows_cpu is not None
        assert attn_metadata.verify_scatter_rows_cpu is not None
        assert attn_metadata.verify_unpack_rows_cpu is not None
        assert attn_metadata.verify_chunk_page_ids_cpu is not None
        assert attn_metadata.verify_band_cpu is not None
        attn_metadata.verify_gather_rows_dev = convert(
            attn_metadata.verify_gather_rows_cpu, device=device
        )
        attn_metadata.verify_scatter_rows_dev = convert(
            attn_metadata.verify_scatter_rows_cpu, device=device
        )
        attn_metadata.verify_unpack_rows_dev = convert(
            attn_metadata.verify_unpack_rows_cpu, device=device
        )
        assert attn_metadata.verify_padded_num_seqs is not None
        assert attn_metadata.verify_blocks_per_chunk is not None
        (
            attn_metadata.verify_chunk_page_ids_dev,
            attn_metadata.verify_band_dev,
        ) = self._mirror_chunked_indices(
            attn_metadata.verify_chunk_page_ids_cpu,
            attn_metadata.verify_band_cpu,
            attn_metadata.verify_padded_num_seqs,
            attn_metadata.verify_blocks_per_chunk,
            attn_metadata.verify_chunk_range,
            device,
        )

    def _run_batched_decode(
        self,
        query_dev: torch.Tensor,
        rep_row_ids: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        chunk_index_tables: torch.Tensor,
        mask_by_chunk: torch.Tensor,
        chunk_range: DynamicRange | None,
        b_seqs: int,
        blocks_per_chunk: int,
        block_size: int,
        out: torch.Tensor,
        slot_onehot: torch.Tensor | None = None,
    ) -> None:
        scale, v_scale = self._read_scales()
        _run_with_capped_cores(
            b_seqs * blocks_per_chunk * self.num_kv_heads,
            self._decode_fn,
            query=query_dev,
            rep_row_ids=rep_row_ids,
            k_pages=k_pages,
            v_pages=v_pages,
            chunk_page_ids=chunk_index_tables,
            mask_by_chunk=mask_by_chunk,
            chunk_range=chunk_range,
            scale=scale,
            num_seqs=b_seqs,
            blocks_per_chunk=blocks_per_chunk,
            num_kv_heads=self.num_kv_heads,
            num_queries_per_kv=self.num_queries_per_kv,
            block_size=block_size,
            head_size=self.head_size,
            logits_soft_cap=self.logits_soft_cap,
            out=out,
            v_scale=v_scale,
            sinks=self._device_sinks(query_dev.device),
            slot_onehot=slot_onehot,
        )

    def build_index_tables(
        self, attn_metadata: "SpyreAttentionMetadata", device: torch.device
    ) -> list:
        """Per sequence, the device index table this impl's kernel gathers pages with."""
        tables_cpu = attn_metadata.page_index_tables_cpu
        assert tables_cpu is not None, "page_index_tables_cpu must come from the builder"
        tables = []
        for s, table in enumerate(tables_cpu):
            page_range = attn_metadata.seq_page_range(s)
            if page_range is not None:
                tables.append(_to_device_with_page_range(table, page_range, device))
            else:
                # Fresh offset-0 allocations (torch-spyre#3770).
                tables.append(convert(table, device=device))
        return tables

    def index_tables(self, attn_metadata: "SpyreAttentionMetadata", device: torch.device) -> list:
        """`build_index_tables`, memoized so only the step's first layer pays for it."""
        if attn_metadata.kernel_index_tables is None:
            attn_metadata.kernel_index_tables = self.build_index_tables(attn_metadata, device)
        return attn_metadata.kernel_index_tables

    def _run_page_attn(
        self,
        query: torch.Tensor,
        row_table: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        index_table: torch.Tensor,
        mask_stack: torch.Tensor,
        num_blocks: int,
        page_range: DynamicRange | None,
        padded_query_len: int,
        out: torch.Tensor,
    ) -> torch.Tensor:
        # The kernel indexes `row_table` whole rather than slicing it to padded_query_len,
        # so a wrong width is a shape mismatch at trace time — a surprise compile in the
        # serving path.
        assert row_table.shape == (padded_query_len,), (
            f"row table {tuple(row_table.shape)} must be 1D of padded_query_len {padded_query_len}"
        )
        # The kernel tiles `index_table` on dim 0, so a short table is a trip-count
        # mismatch rather than a shape error.
        assert index_table.shape[0] == num_blocks, (
            f"index table has {index_table.shape[0]} rows for {num_blocks} blocks"
        )
        scale, v_scale = self._read_scales()
        return _run_with_capped_cores(
            self.num_kv_heads * padded_query_len,
            _page_attn_prefill_compiled,
            query=query,
            query_row_index=row_table,
            k_pages=k_pages,
            v_pages=v_pages,
            page_index_table=index_table,
            mask_stack=mask_stack,
            scale=scale,
            page_range=page_range,
            padded_query_len=padded_query_len,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            logits_soft_cap=self.logits_soft_cap,
            out=out,
            v_scale=v_scale,
            sinks=self._device_sinks(query.device),
            page_group=_prefill_page_group_for_range(page_range, self.num_heads, self.head_size)
            if page_range is not None
            else _prefill_page_group(num_blocks, self.num_heads, self.head_size),
        )

    @_record_function("spyre_attn::online_softmax")
    def _online_softmax_attention(
        self,
        query_dev: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        attn_metadata: SpyreAttentionMetadata,
        output: torch.Tensor,
        _target_device: torch.device,
    ) -> torch.Tensor:
        """FlashAttention-style online softmax iterating over KV pages (varlen).

        Handles multiple sequences using query_start_loc for the varlen layout.
        k_pages/v_pages are dense [num_blocks, num_kv_heads, block_size,
        head_size] tensors on Spyre, read through the kernels' page gathers.

        Writes results directly into the caller's output buffer in-place.

        The whole query buffer is passed through; each kernel gathers its own
        sequence's rows and reshapes them to the 4D form it expects.

        Args:
            query_dev: Query on the target device, [num_tokens, num_heads, D].
        """
        block_size = attn_metadata.block_size

        num_seqs = attn_metadata.num_seqs
        query_start_loc = attn_metadata.query_start_loc
        seq_lens = attn_metadata.seq_lens
        active_block_indices_all = attn_metadata.active_block_indices
        padded_num_blocks = attn_metadata.padded_num_blocks
        aligned_query_lens = attn_metadata.aligned_query_lens

        # Every kernel runs on the staging buffers warmup records with; a query attn_layer
        # did not stage is copied in, in batch order so query_start_loc offsets apply.
        q_staging, out_staging = self._staging_buffers(_target_device)
        pre_staged = query_dev is q_staging
        batch_rows = self.staging_rows
        if not pre_staged:
            batch_rows = query_dev.shape[0]
            assert batch_rows <= self.staging_rows, (
                f"batch has {batch_rows} rows, above max_num_batched_tokens="
                f"{self.staging_rows}; the staging buffers cannot hold it"
            )
            q_staging[:batch_rows] = query_dev

        num_decode_seqs = attn_metadata.num_decode_seqs
        batched_done = False
        if self._grouped_decode_preconditions_met(attn_metadata, k_pages):
            self._run_grouped_decode(
                q_staging, k_pages, v_pages, attn_metadata, out_staging, _target_device
            )
            batched_done = True
        elif self._batched_decode_preconditions_met(attn_metadata, k_pages):
            self._run_batched_decode_dispatch(
                q_staging, k_pages, v_pages, attn_metadata, out_staging
            )
            batched_done = True
        # After the decode branches: their padded positional writes (out_staging rows
        # past the real decode count) must not land on rows the verify scatter wrote.
        # Verify also requires the decode prefix to have taken a batched path (or to
        # be empty): otherwise the per-seq loop below must serve it, and that loop
        # runs to num_seqs — so a fallback decode prefix takes verify with it.
        verify_done = (batched_done or num_decode_seqs == 0) and (
            self._batched_verify_preconditions_met(attn_metadata, k_pages)
        )
        if verify_done:
            self._run_batched_verify(q_staging, k_pages, v_pages, attn_metadata, out_staging)
        if verify_done or (batched_done and num_decode_seqs == num_seqs):
            if not pre_staged:
                output.copy_(out_staging[:batch_rows])
            return output

        # Past the early return: only the per-sequence loop reads these tables.
        # Entries are filled at their read site below: in a mixed batch, the decode
        # prefix was already served by the batched kernel and needs no mask transfer.
        index_tables = self.index_tables(attn_metadata, _target_device)

        self._assert_query_fits_staging(max(aligned_query_lens, default=1))

        # In a mixed batch, skip the decode rows already written by the batched kernel,
        # and everything once the verify group has covered the remainder.
        seq_start = num_seqs if verify_done else (num_decode_seqs if batched_done else 0)

        for seq_idx in range(seq_start, num_seqs):
            # Most-naive implementation: no parallelization
            # over sequences or GQA optimization
            q_start = int(query_start_loc[seq_idx].item())
            q_end = int(query_start_loc[seq_idx + 1].item())
            kv_len = int(seq_lens[seq_idx].item())

            # Restrict to active (non-fully-masked) blocks when sliding window
            # is set. Otherwise all blocks are active, padded up onto the
            # recorder's buckets by build() (trailing padded blocks are fully
            # masked, hence inert), so the num_blocks key below hits a variant
            # warmup already traced.
            if active_block_indices_all is not None:
                active_bs = active_block_indices_all[seq_idx]
            elif padded_num_blocks is not None:
                # Repeat the last real block rather than counting past it, as the
                # sliding-window branch does: block_table is only
                # ceil(max_model_len / block_size) wide, which a floored bucket exceeds.
                real_bs = (kv_len + block_size - 1) // block_size
                active_bs = list(range(real_bs)) + [real_bs - 1] * (
                    padded_num_blocks[seq_idx] - real_bs
                )
            else:
                active_bs = list(range((kv_len + block_size - 1) // block_size))

            if len(active_bs) == 0:
                # Every KV position is outside every query's window. Attention
                # over the empty set is undefined; write zeros.
                out_staging[q_start:q_end] = 0.0
                continue

            # Wider than the kernel's num_blocks, so its shape is a Dynamo guard the
            # cache key misses. Narrowing belongs before the convert, not here.
            index_table = index_tables[seq_idx]
            mask_stack = _mirror_mask_stack(attn_metadata, seq_idx, _target_device)
            page_range = attn_metadata.seq_page_range(seq_idx)
            # With a page range the stack already has exactly len(active_bs) tiles, and
            # slicing it would drop the range.
            if page_range is None:
                # Indexed by position within active_bs; a prefix keeps storage_offset 0.
                mask_stack = mask_stack[: len(active_bs)]
            # A short slice here would silently hand the kernel a wrong shape.
            assert mask_stack.shape[0] == len(active_bs)
            assert index_table.shape[0] == len(active_bs)

            if attn_metadata.query_row_tables is None:
                attn_metadata.query_row_tables = _build_query_row_tables(
                    attn_metadata, _target_device
                )
            row_table = attn_metadata.query_row_tables[seq_idx]

            # Run attention on target device
            result = self._run_page_attn(
                q_staging,
                row_table,
                k_pages,
                v_pages,
                index_table,
                mask_stack,
                len(active_bs),
                page_range,
                aligned_query_lens[seq_idx],
                out_staging,
            )
            assert result.dtype == output.dtype

        # The kernels wrote `out_staging`; copy it back once.
        if not pre_staged:
            output.copy_(out_staging[:batch_rows])

        return output


def allocate_staging_buffers(
    static_forward_context: dict[str, object], device: torch.device
) -> None:
    """Allocate every attention layer's staging buffers before anything is traced.

    ``attn_layer`` reaches them from inside the block graph, so a lazy allocation
    check would become one of that graph's guards: True while warmup compiles and
    False once serving starts, which recompiles every block.
    """
    for layer in static_forward_context.values():
        impl = getattr(layer, "impl", None)
        if isinstance(impl, SpyreAttentionImpl):
            impl.staging_buffers(device)

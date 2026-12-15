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

"""Bucketer for the attention kernel's compiled variants.

Dynamo specializes the attention kernel on ``(num_blocks, padded_query_len)``,
compiling on first use, which would put a full Inductor compile in the serving
path. This module enumerates the pairs a run can reach so warmup can record them
all up front.

Separate from ``SpyreShapeBucketer``, which dispatches a single ``num_tokens``
int for the model graph; a per-sequence attention variant is 2-D (kv_len and
query_len buckets).

The batched decode kernel runs all decode sequences of a step in one call and
specializes on its own key, ``(num_seqs, blocks_per_chunk, num_chunks)``, hence a
second bucket type and enumerator. Up to ``shared_slot_seqs`` sequences run on the
shared-slot kernels instead, whose key leaves ``num_seqs`` out.

Vocabulary:

- A *bucket* is one padded size a runtime length rounds up onto; the sorted list of
  them for one axis is that axis's *buckets*; the spacing between consecutive buckets
  is the *bucket step*.
- A *page* (also *block*) is one KV cache block: ``block_size`` tokens of one sequence.
- A *chunk* is what the batched decode kernel reads in one loop step: the next
  ``blocks_per_chunk`` pages of every sequence in the batch. ``_chunk_width`` picks
  ``blocks_per_chunk`` so that a chunk holds about 32 pages, one per core, and at least
  one page of each sequence. A batch runs as many chunks as its longest sequence needs;
  shorter sequences are masked past their end.
- A *block slot* is one of a chunk's pages. Each block slot keeps its own running
  softmax across chunks, and a sequence's block slots merge after the last one. The
  per-bucket kernels give every sequence ``blocks_per_chunk`` of them. The *shared-slot*
  kernels instead share ``shared_slots`` of them (64, or 32 for a layer group whose KV row is
  too wide for two pages per core) among up to ``shared_slot_seqs`` sequences, each step and
  by length, so they do not depend on the batch size. The per-sequence prefill kernel's
  counterpart is its *page group*, ``page_group`` pages of one sequence per loop step.
  Neither is related to vLLM's chunked prefill, which splits a prompt's tokens across
  scheduler steps.
- A *dynamic* kernel is compiled for a range of sizes (a ``DynamicRange``) instead of
  one, so one compiled kernel runs every page count or chunk count in that range.
"""

from __future__ import annotations

import bisect
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple, TypedDict

from vllm.config import VllmConfig
from vllm.logger import init_logger

from spyre_inference import envs
from spyre_inference.v1.worker.spyre_shape_bucketer import _align_up_pow2

logger = init_logger(__name__)

# Spacing of the default query buckets above the decode bucket, capped against
# max_num_batched_tokens. Every non-decode batch pads its query length up to a
# multiple of this.
_DEFAULT_QUERY_BUCKET_STEP = 512

# Cores available to split a gather's entry axis across.
_SPYRE_CORE_COUNT = 32

# Block slots per shared-slot chunk, as whole pages per core: an uneven split costs a full
# chunk for a partial gather. Each chunk has a fixed cost, so two pages per core halve a long
# context's chunks, as long as both of a core's K and V pages fit on chip.
_MAX_SLOTS_PER_CORE = 2
# Head elements (num_kv_heads * head_size, per page) one core may gather per chunk before a
# second page per core turns slower than one: the largest row measured faster at two.
_CORE_ROW_BUDGET = 2 * 8 * 128

# Distinct prefix pages one cascade prefix chunk gathers: one per core, the same rule
# ``_chunk_width`` applies to the plain walk. The query rows ride the matmul's M axis rather
# than a batch axis of their own, so a chunk's cost grows with the pages, not the batch.
# Measured fastest at every batch size from 2 to 32; two pages per core spills.
_CASCADE_CHUNK_ENTRIES = _SPYRE_CORE_COUNT


def cascade_chunk_entries(num_pages: int | None = None) -> int:
    """Distinct prefix pages one cascade chunk gathers.

    With ``num_pages``, the KV cache's page count, fewer than the cache has pages: a gather
    of the whole cache faults the device (torch-spyre#4033).
    """
    if num_pages is None:
        return _CASCADE_CHUNK_ENTRIES
    return min(_CASCADE_CHUNK_ENTRIES, max(1, num_pages - 1))


def shared_block_slots(num_kv_heads: int, head_size: int, num_pages: int | None = None) -> int:
    """Block slots per shared-slot chunk for a layer group of this per-card KV shape: two
    pages per core while both fit the core's budget, one otherwise.

    With ``num_pages``, the KV cache's page count, also fewer slots than the cache has pages
    while one page per core is left: a chunk gathers one page per slot, and a gather of the
    whole cache faults the device (torch-spyre#4033).
    """
    per_core = _MAX_SLOTS_PER_CORE
    while per_core > 1 and (
        per_core * num_kv_heads * head_size > _CORE_ROW_BUDGET
        or (num_pages is not None and per_core * _SPYRE_CORE_COUNT >= num_pages)
    ):
        per_core //= 2
    return per_core * _SPYRE_CORE_COUNT


class DynamicRange(TypedDict):
    """The sizes one dynamic kernel is compiled for: ``min`` to ``max`` in steps of
    ``granularity``. A dict, since it is passed as is to torch-spyre's
    ``tensor.to("spyre", dynamic={dim: ...})``."""

    min: int
    max: int
    granularity: int


def _chunk_width(b_seqs: int) -> int:
    """The pages per sequence in one chunk: ``32 // b_seqs``, so that a chunk gives each
    of the 32 cores one page, but at least 1."""
    return max(1, _SPYRE_CORE_COUNT // b_seqs)


def batched_decode_chunking(b_seqs: int, b_blocks: int) -> tuple[int, int]:
    """``(blocks_per_chunk, num_chunks)`` for a bucketed ``(num_seqs, num_blocks)`` pair.

    ``entries = b_seqs * blocks_per_chunk`` targets the cores: fewer under-fills
    them, more than one stick's worth hits a backend axis-merge limit. The block
    axis pads up to a whole chunk, so ``blocks_per_chunk * num_chunks >= b_blocks``.
    """
    blocks_per_chunk = min(_chunk_width(b_seqs), b_blocks)
    num_chunks = (b_blocks + blocks_per_chunk - 1) // blocks_per_chunk
    return blocks_per_chunk, num_chunks


def share_block_slots(blocks: list[int], slots: int) -> tuple[int, list[int]]:
    """The fewest chunks C with ``sum(ceil(b / C)) <= slots``, and each sequence's block slots.

    Sequence i takes at least ``ceil(blocks[i] / C)`` consecutive block slots. The slots left
    over are dealt one at a time, round-robin, to the sequences that take all C chunks, the
    longest first, at most one slot per block so each slot still reads a real block. Every
    sequence needs at least one block and one block slot.
    """
    assert blocks and min(blocks) >= 1 and len(blocks) <= slots, (blocks, slots)
    lo, hi = -(-sum(blocks) // slots), max(blocks)
    while lo < hi:
        mid = (lo + hi) // 2
        if sum(-(-b // mid) for b in blocks) <= slots:
            hi = mid
        else:
            lo = mid + 1
    widths = [-(-b // lo) for b in blocks]
    spare = slots - sum(widths)
    if spare:
        longest = sorted(
            (i for i, b in enumerate(blocks) if -(-b // widths[i]) == lo), key=lambda i: -blocks[i]
        )
        while spare and (open_members := [i for i in longest if widths[i] < blocks[i]]):
            for i in open_members[:spare]:
                widths[i] += 1
            spare -= min(spare, len(open_members))
    return lo, widths


def calls_cost(
    calls: list[list[int]], chunks: Callable[[list[int]], int | None], call_chunks: int
) -> int:
    """The chunks a split into batched calls runs, counting ``call_chunks`` more for each call.
    ``chunks`` gives one call's chunk count; every call of the split must have one."""
    total = call_chunks * len(calls)
    for call in calls:
        n = chunks(call)
        assert n is not None, call
        total += n
    return total


@dataclass(frozen=True)
class SpyreAttnBucket:
    """One recordable per-sequence attention kernel variant.

    Fields are the values the kernel specializes on, so a recorded bucket and a
    runtime dispatch reach the same Dynamo entry.
    """

    num_blocks: int
    padded_query_len: int


@dataclass(frozen=True)
class SpyreAttnBatchedDecodeBucket:
    """One recordable batched decode kernel variant.

    The kernel specializes on ``num_seqs``, ``blocks_per_chunk`` and
    ``num_chunks`` (derived from the logical block-axis tensor extent). A dynamic kernel
    (``dynamic_chunks``) runs every chunk count in its range; ``num_chunks`` is then the
    count warmup records it at.
    ``num_blocks`` is the bucket they were derived from, kept so the recorder can
    skip a bucket that outruns the KV allocation.
    """

    num_seqs: int
    num_blocks: int
    blocks_per_chunk: int
    num_chunks: int
    dynamic_chunks: bool = False
    # A shared-slot kernel: num_seqs is its output row count, blocks_per_chunk its block slots,
    # and it serves every batch of up to num_seqs sequences.
    shared_slots: bool = False


@dataclass(frozen=True)
class SpyreAttnCascadeBucket:
    """One recordable cascade decode variant: a prefix walk and the suffix walk it seeds.

    The prefix kernel specializes on ``num_seqs`` (the query rows it widens its M axis to)
    and ``entries`` (the distinct prefix pages one chunk gathers); the suffix kernel is the
    batched decode kernel at ``num_seqs`` and ``blocks_per_chunk`` with a seeded carry. Both
    chunk counts are dynamic, so they are the counts warmup records them at.
    """

    num_seqs: int
    prefix_blocks: int
    suffix_blocks: int
    entries: int
    blocks_per_chunk: int
    prefix_chunks: int
    suffix_chunks: int


class BatchedDecodePlan(NamedTuple):
    """How ``build()`` splits one batched decode call into chunks.

    ``num_blocks`` is the page count the call covers: the padded count for a kernel with a
    fixed chunk count, the longest sequence's own page count for a dynamic one. The call
    runs ``num_chunks`` chunks of ``blocks_per_chunk`` pages. ``chunk_range`` is the
    range of chunk counts a dynamic kernel runs, None for a fixed one.
    """

    num_blocks: int
    blocks_per_chunk: int
    num_chunks: int
    chunk_range: DynamicRange | None


class SharedSlotPlan(NamedTuple):
    """How ``build()`` splits one shared-slot call into chunks: its chunk count, the chunk
    range of the dynamic kernel that runs it, and each sequence's block slots."""

    num_chunks: int
    chunk_range: DynamicRange
    slots: list[int]


class CascadePlan(NamedTuple):
    """How ``build()`` runs the shared-prefix walk of a cascade decode call.

    The walk covers ``num_blocks`` prefix pages in ``num_chunks`` chunks of ``entries``
    distinct pages, with the query operand widened to ``num_seqs`` rows (the num_seqs
    bucket). ``chunk_range`` is the dynamic kernel's chunk range, so one kernel per
    num_seqs bucket serves every prefix length; None when every prefix fits one chunk,
    which a static kernel then runs.
    """

    num_seqs: int
    num_blocks: int
    entries: int
    num_chunks: int
    chunk_range: DynamicRange | None


def _parse_buckets(raw: str | None) -> list[int] | None:
    """Parse a comma-separated env-var bucket list, or None when unset/empty."""
    if not raw:
        return None
    values = sorted({int(part) for part in raw.split(",") if part.strip()})
    if not values or values[0] < 1:
        raise ValueError(f"bucket entries must be >= 1, got {raw!r}")
    return values


def _powers_of_two_up_to(n: int, start: int = 1) -> tuple[int, ...]:
    """Powers of 2 in [start, n] (start rounded up to a power of 2), plus n itself."""
    if n < 1:
        return ()
    v = 1
    while v < start:
        v *= 2
    result = []
    while v < n:
        result.append(v)
        v *= 2
    result.append(n)
    return tuple(result)


def _window_pages(sliding_window: int, query_len: int, block_size: int) -> int:
    """The most pages ``query_len`` queries read under ``sliding_window``.

    Their windows span ``sliding_window + query_len - 1`` positions, which need not start
    on a page boundary, so they can touch one page more than they fill.
    """
    return -(-(sliding_window + query_len - 1) // block_size) + 1


def _declared_page_range(max_pages: int) -> DynamicRange | None:
    """Return the range of page counts one per-sequence kernel is compiled for.

    Returns None for a single page, which every sequence then runs.
    """
    from torch_spyre._inductor import config as ts_config
    from torch_spyre._inductor import pass_utils

    if not hasattr(pass_utils, "declared_dims"):
        raise RuntimeError(
            "This torch-spyre cannot run for_each_tile over a dynamic number of tiles "
            "(torch-spyre#6066), which the per-sequence attention kernels need. "
            "Upgrade torch-spyre."
        )
    # With min == max the size is a constant, which fails to trace.
    if max_pages <= 1:
        return None
    # No kernel branches on the page count, so it may drop below torch-spyre's floor.
    ts_config.min_reserved_dim_size = 1
    ts_config.max_buckets = max(ts_config.max_buckets, max_pages)
    return {"min": 1, "max": max_pages, "granularity": 1}


# Prefill reads this many pages per loop step, so its page counts are multiples of it.
PREFILL_PAGE_GRANULARITY = 8
# A prefill walk of one page lets that page's unused slots into the output
# (tests/e2e/test_kv_cache_determinism.py), so prefill covers at least two pages.
MIN_PREFILL_PAGES = 2


def _prefill_page_range(
    page_range: DynamicRange, granularity: int = PREFILL_PAGE_GRANULARITY
) -> DynamicRange:
    """Return ``page_range`` with its bounds rounded up to multiples of ``granularity``.

    Returns ``page_range`` unchanged when the granularity is 1 or the rounded range holds a
    single page count.
    """
    from torch_spyre._inductor import config as ts_config

    g = granularity
    if g == 1:
        return page_range
    min_pages = -(-page_range["min"] // g) * g
    max_pages = -(-page_range["max"] // g) * g
    if not min_pages < max_pages:
        return page_range
    ts_config.max_buckets = max(ts_config.max_buckets, max_pages)
    return {"min": min_pages, "max": max_pages, "granularity": g}


def _declared_chunk_ranges(
    page_range: DynamicRange, num_seqs_buckets: list[int]
) -> dict[int, DynamicRange]:
    """For each num_seqs bucket, the chunk counts its dynamic batched decode kernel runs:
    from the chunks ``page_range["min"]`` pages need up to those ``page_range["max"]``
    pages need.

    A bucket that never needs more than its minimum gets no entry and pads every call to
    ``page_range["max"]`` pages.
    """
    ranges: dict[int, DynamicRange] = {}
    for num_seqs in num_seqs_buckets:
        width = _chunk_width(num_seqs)
        min_chunks = -(-page_range["min"] // width)
        max_chunks = -(-page_range["max"] // width)
        # A range needs at least two sizes; a range with min == max does not compile.
        if min_chunks < max_chunks:
            ranges[num_seqs] = {"min": min_chunks, "max": max_chunks, "granularity": 1}
    return ranges


def _shared_slot_chunk_range(
    page_range: DynamicRange, num_seqs: int, slots: int, cap: int = 0
) -> DynamicRange | None:
    """The chunk counts the dynamic shared-slot kernel runs: from one chunk up to what
    ``num_seqs`` sequences of ``page_range["max"]`` pages need, so one kernel serves every
    such batch, but at most ``cap`` (``SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS``) when it is
    positive. A batch past the cap runs as several calls. A sequence cannot be split across
    calls, so the cap is raised to what one sequence of ``page_range["max"]`` pages needs,
    if it is below.

    None, and logged, when the range would hold one count; batched decode then keeps one
    kernel per num_seqs bucket.
    """
    min_chunks = 1
    max_chunks = -(-page_range["max"] // (slots // num_seqs))
    if 0 < cap < max_chunks:
        one_seq = -(-page_range["max"] // slots)
        if cap < one_seq:
            logger.warning_once(
                "SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS=%d is below the %d chunks one sequence at "
                "max_model_len needs, which no call can split; capping at %d instead.",
                cap,
                one_seq,
                one_seq,
            )
        max_chunks = max(cap, one_seq)
    if not min_chunks < max_chunks:
        logger.info_once(
            "No shared-slot batched decode: %d sequences of %d pages fit in %d chunks, not "
            "above the minimum of %d.",
            num_seqs,
            page_range["max"],
            max_chunks,
            min_chunks,
        )
        return None
    return {"min": min_chunks, "max": max_chunks, "granularity": 1}


def _cascade_suffix_widths(num_seqs: int) -> tuple[int, ...]:
    """The pages per sequence a cascade suffix chunk may hold, narrowest first.

    Two: one page per core, as ``_chunk_width`` gives the plain per-bucket walk, and two per
    core, as the shared-slot walk gathers. The wide one runs half the chunks over a long
    suffix, which measured faster at every batch size and context length; the narrow one
    wastes less on a short suffix, which is cascade's best case (a long shared prefix leaves
    little behind). ``cascade_suffix_plan`` picks whichever pads least, and warmup records
    both. Four pages per core spills.
    """
    narrow = _chunk_width(num_seqs)
    wide = max(1, _MAX_SLOTS_PER_CORE * _SPYRE_CORE_COUNT // num_seqs)
    return (narrow,) if narrow == wide else (narrow, wide)


def _resolve_buckets(
    raw: str | None, limit: int, name: str, default: Callable[[], list[int]]
) -> list[int]:
    """One axis's buckets: the env override clamped to ``limit``, else ``default()``.

    ``limit`` bounds the lengths the engine can schedule (max_num_batched_tokens for
    query). Entries above it are unreachable, so they are dropped, and ``limit`` itself
    is added when missing.
    """
    buckets = _parse_buckets(raw)
    if buckets is None:
        return default()
    kept = [b for b in buckets if b <= limit]
    if len(kept) != len(buckets):
        logger.warning(
            "%s lists %s above the %d it must cover; dropping them as unreachable.",
            name,
            [b for b in buckets if b > limit],
            limit,
        )
    if not kept or kept[-1] < limit:
        logger.warning(
            "%s does not cover %d; appending it. Lengths in (%d, %d] would otherwise "
            "have no recorded bucket and would compile an attention kernel in the "
            "serving path.",
            name,
            limit,
            kept[-1] if kept else 0,
            limit,
        )
        kept.append(limit)
    return kept


class SpyreAttnBucketer:
    """Enumerates the attention variants to record, and rounds lengths onto them.

    Both axes round *up*: a runtime length lands on the smallest recorded
    bucket that fits it, matching ``SpyreShapeBucketer.find_bucket``. Over-max
    returns None, and the caller falls back to compiling on demand.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        declare_pages: bool = False,
        prefill_granularity: int = PREFILL_PAGE_GRANULARITY,
        sliding_window: int | None = None,
        kv_row: tuple[int, int] | None = None,
        kv_pages: int | None = None,
    ) -> None:
        """``kv_row`` is the layer group's per-card ``(num_kv_heads, head_size)`` and
        ``kv_pages`` the KV cache's page count, if known, from which ``shared_block_slots``
        sets the shared-slot kernels' block slots. A cache with no more pages than 32 slots
        gets no shared-slot kernel. A page range is what gives those kernels, so
        ``declare_pages`` needs ``kv_row``."""
        assert kv_row is not None or not declare_pages, "declare_pages needs the KV row"
        block_size = vllm_config.cache_config.block_size
        self.block_size = block_size
        max_model_len = vllm_config.model_config.max_model_len
        max_batched = vllm_config.scheduler_config.max_num_batched_tokens

        # A pooling request's query_len is its own context_len, so it can't
        # exceed max_model_len even when max_num_batched_tokens is larger (unlike
        # a decoder's chunked-prefill step). Without this cap, warmup could record
        # a query bucket with no matching num_blocks bucket, crashing with
        # "num_blocks=N exceeds the largest recorded bucket". Stick-aligned via
        # _align_up_pow2 to match the encoder shape ladder's padding (CLIP: 77 -> 128).
        if vllm_config.model_config.runner_type == "pooling":
            max_batched = min(max_batched, _align_up_pow2(max_model_len))

        # Powers of two up to max_num_seqs, the batch sizes the batched decode kernel can
        # be asked for.
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self._num_seqs_buckets: list[int] = list(_powers_of_two_up_to(max_num_seqs))
        if os.environ.get("SPYRE_ATTN_NUM_SEQS_BUCKETS"):
            logger.warning_once(
                "SPYRE_ATTN_NUM_SEQS_BUCKETS is no longer read (#1896); the num_seqs buckets "
                "are powers of two up to max_num_seqs: %s.",
                ",".join(map(str, self._num_seqs_buckets)),
            )

        # Default: [1] (the decode-only batch, exempt from query padding by
        # build()) then multiples of a step up to max_num_batched_tokens, the
        # query lengths a prefill pads up to.
        step = min(_DEFAULT_QUERY_BUCKET_STEP, max_batched)
        self._query_buckets: list[int] = _resolve_buckets(
            envs.SPYRE_ATTN_QUERY_BUCKETS,
            max_batched,
            "SPYRE_ATTN_QUERY_BUCKETS",
            lambda: sorted({1, *range(step, max_batched + 1, step), max_batched}),
        )

        # num_blocks is what the kernel specializes on: the most pages a sequence walks,
        # those of max_model_len, or under a sliding window those its widest query's
        # windows touch. A decode sequence's one-token window touches fewer.
        context_pages = (max_model_len + block_size - 1) // block_size
        decode_pages = prefill_pages = context_pages
        if sliding_window is not None:
            decode_pages = min(context_pages, _window_pages(sliding_window, 1, block_size))
            prefill_pages = min(
                context_pages, _window_pages(sliding_window, self._query_buckets[-1], block_size)
            )
        self._prefill_blocks_buckets: list[int] = [prefill_pages]
        self._decode_blocks_buckets: list[int] = [decode_pages]

        # With a page range, the per-sequence kernels take the page count at run time
        # instead of padding to the bucket.
        self._page_range: DynamicRange | None = None
        self._prefill_page_range: DynamicRange | None = None
        if declare_pages:
            self._page_range = _declared_page_range(decode_pages)
        if self._page_range is not None:
            if sliding_window is None:
                self._prefill_page_range = _prefill_page_range(
                    self._page_range, prefill_granularity
                )
            else:
                self._prefill_page_range = _declared_page_range(prefill_pages)

        # Up to this many decode sequences share a chunk's block slots by length, so the one
        # kernel that runs them does not depend on the batch size. Per layer group, so the
        # builder that dispatches and the recorder that walks this instance agree on every
        # group's chunks.
        self._shared_slots: int | None = None
        self._shared_slot_seqs = 0
        self._shared_slot_chunk_range: DynamicRange | None = None
        if self._page_range is not None:
            assert kv_row is not None
            slots = shared_block_slots(*kv_row, num_pages=kv_pages)
            if kv_pages is not None and slots >= kv_pages:
                logger.info_once(
                    "No shared-slot batched decode: one chunk's %d block slots would gather "
                    "the whole %d-page KV cache (torch-spyre#4033).",
                    slots,
                    kv_pages,
                )
            else:
                self._shared_slots = slots
                self._shared_slot_seqs = min(slots, max_num_seqs)
                self._shared_slot_chunk_range = _shared_slot_chunk_range(
                    self._page_range,
                    self._shared_slot_seqs,
                    slots,
                    envs.SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS,
                )
        if self._shared_slot_chunk_range is not None:
            logger.info(
                "SpyreAttnBucketer: batched decode of up to %d sequences shares the %d block "
                "slots of %d to %d chunks per call.",
                self._shared_slot_seqs,
                self._shared_slots,
                self._shared_slot_chunk_range["min"],
                self._shared_slot_chunk_range["max"],
            )

        # The batch sizes the shared-slot kernel does not take, above shared_slot_seqs or all
        # of them without it, get one dynamic per-bucket kernel each, for every chunk count.
        self._chunk_ranges: dict[int, DynamicRange] = {}
        if self._page_range is not None:
            served = self.shared_slot_seqs or 0
            self._chunk_ranges = _declared_chunk_ranges(
                self._page_range, [n for n in self._num_seqs_buckets if n > served]
            )

        logger.info(
            "SpyreAttnBucketer: %d query buckets [%d..%d], at most %d pages for decode, %d "
            "for prefill",
            len(self._query_buckets),
            self._query_buckets[0],
            self._query_buckets[-1],
            decode_pages,
            prefill_pages,
        )

        # Cascade decode's prefix walk, per num_seqs bucket: one chunk gathers
        # ``cascade_chunk_entries`` distinct prefix pages, each carrying all the bucket's
        # query rows, and one dynamic kernel per bucket covers every prefix length.
        self._cascade_entries: dict[int, int] = {}
        self._cascade_chunk_ranges: dict[int, DynamicRange | None] = {}
        self._cascade_suffix_ranges: dict[int, dict[int, DynamicRange]] = {}
        if envs.SPYRE_ATTN_CASCADE and self._page_range is not None:
            # The suffix runs the per-bucket batched kernel, which without cascade exists
            # only above shared_slot_seqs: a cascade call cannot use the shared-slot kernels,
            # whose carry the prefix state has no slot of its own in. It has its own chunk
            # widths (see _cascade_suffix_widths), so one range per width per bucket.
            pages = self._page_range["max"]
            for num_seqs in self._num_seqs_buckets:
                if num_seqs < 2:
                    continue
                by_width: dict[int, DynamicRange] = {}
                for width in _cascade_suffix_widths(num_seqs):
                    max_chunks = -(-pages // width)
                    # A range needs at least two sizes, and without one every suffix call
                    # would pad to the declared page count.
                    if max_chunks > 1:
                        by_width[width] = {"min": 1, "max": max_chunks, "granularity": 1}
                if by_width:
                    self._cascade_suffix_ranges[num_seqs] = by_width
            entries = cascade_chunk_entries(num_pages=kv_pages)
            max_chunks = -(-pages // entries)
            # A range needs at least two sizes; a prefix that always fits one chunk runs a
            # static kernel at that one count instead.
            chunk_range: DynamicRange | None = None
            if max_chunks > 1:
                chunk_range = {"min": 1, "max": max_chunks, "granularity": 1}
            for num_seqs in self._cascade_suffix_ranges:
                self._cascade_entries[num_seqs] = entries
                self._cascade_chunk_ranges[num_seqs] = chunk_range
            if self._cascade_entries:
                logger.info(
                    "SpyreAttnBucketer: cascade decode reads a shared prefix of up to %d "
                    "pages as %d distinct pages per chunk, over up to %d chunks.",
                    pages,
                    entries,
                    max_chunks,
                )

    @property
    def query_buckets(self) -> list[int]:
        return self._query_buckets

    def blocks_buckets(self, prefill: bool = False) -> list[int]:
        """The num_blocks buckets of a decode sequence, or of a prefill sequence (query width
        > 1). They differ only under a sliding window, which lets a prefill walk more pages."""
        return self._prefill_blocks_buckets if prefill else self._decode_blocks_buckets

    @property
    def num_seqs_buckets(self) -> list[int]:
        return self._num_seqs_buckets

    def find_query_bucket(self, query_len: int) -> int | None:
        return self._round_up(query_len, self._query_buckets)

    def find_sequence_bucket(self, num_seqs: int) -> int | None:
        return self._round_up(num_seqs, self._num_seqs_buckets)

    def find_blocks_bucket(self, num_blocks: int, prefill: bool = False) -> int | None:
        """``num_blocks`` rounded up onto ``blocks_buckets(prefill)``."""
        return self._round_up(num_blocks, self.blocks_buckets(prefill))

    @property
    def page_range(self) -> DynamicRange | None:
        """The ``min``, ``max`` and ``granularity`` of the page count one per-sequence
        kernel runs a decode sequence at. None when page counts are rounded up onto the
        num_blocks buckets."""
        return self._page_range

    @property
    def prefill_page_range(self) -> DynamicRange | None:
        """``page_range`` for a prefill sequence (query width > 1): in multiples of the prefill
        granularity (1 for a query too wide to group pages), or under a sliding window up to the
        pages its widest query's windows touch."""
        return self._prefill_page_range

    def find_declared_pages(self, num_blocks: int, prefill: bool = False) -> int:
        """The page count a sequence of ``num_blocks`` pages runs at: its own, rounded up
        to the range granularity, or the range minimum if that is larger. A prefill runs at
        least ``MIN_PREFILL_PAGES``."""
        page_range = self._prefill_page_range if prefill else self._page_range
        assert page_range is not None
        g = page_range["granularity"]
        floor = max(page_range["min"], MIN_PREFILL_PAGES) if prefill else page_range["min"]
        return max(-(-num_blocks // g) * g, floor)

    def batched_blocks_buckets(self, num_seqs_bucket: int) -> list[int]:
        """The num_blocks buckets batched decode records and dispatches onto at this batch size."""
        return self.blocks_buckets()

    def find_batched_blocks_bucket(self, num_blocks: int, num_seqs_bucket: int) -> int | None:
        return self._round_up(num_blocks, self.batched_blocks_buckets(num_seqs_bucket))

    def batched_decode_plan(
        self, num_seqs_bucket: int, num_blocks: int
    ) -> BatchedDecodePlan | None:
        """How to run a batched decode call whose longest sequence has ``num_blocks`` pages.

        - If this bucket has no chunk range, the call is padded to its num_blocks bucket and
          runs the kernel compiled for that bucket.
        - Otherwise it runs the bucket's dynamic kernel with just enough chunks for
          ``num_blocks``, and at least ``chunk_range["min"]``.

        Returns None if no num_blocks bucket holds ``num_blocks``.
        """
        b_blocks = self.find_batched_blocks_bucket(num_blocks, num_seqs_bucket)
        if b_blocks is None:
            return None
        chunk_range = self._chunk_ranges.get(num_seqs_bucket)
        if chunk_range is None:
            return BatchedDecodePlan(
                b_blocks, *batched_decode_chunking(num_seqs_bucket, b_blocks), None
            )
        width = _chunk_width(num_seqs_bucket)
        num_chunks = max(-(-num_blocks // width), chunk_range["min"])
        return BatchedDecodePlan(num_blocks, width, num_chunks, chunk_range)

    @property
    def shared_slots(self) -> int:
        """The block slots of one shared-slot chunk; only a bucketer with a page range has
        them."""
        assert self._shared_slots is not None, "no shared-slot kernels without a page range"
        return self._shared_slots

    @property
    def shared_slot_seqs(self) -> int | None:
        """The most decode sequences one shared-slot call serves, None without the kernels."""
        return None if self._shared_slot_chunk_range is None else self._shared_slot_seqs

    @property
    def shared_slot_chunk_range(self) -> DynamicRange | None:
        """The ``min``, ``max`` and ``granularity`` of the dynamic shared-slot kernel's chunks."""
        return self._shared_slot_chunk_range

    @property
    def splits_shared_slot_calls(self) -> bool:
        """Whether some batch of up to ``shared_slot_seqs`` sequences needs several calls."""
        if self._shared_slot_chunk_range is None:
            return False
        assert self._page_range is not None
        return self.shared_slot_plan([self._page_range["max"]] * self._shared_slot_seqs) is None

    def shared_slot_plan(self, blocks: list[int]) -> SharedSlotPlan | None:
        """The layout of a shared-slot call over sequences of ``blocks`` blocks each, or None
        without shared-slot kernels, when the call has more than ``shared_slot_seqs``
        sequences, or when it needs more chunks than the range ends at, which only
        ``SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS`` makes possible (see ``shared_slot_call_groups``).

        Every call takes the dynamic kernel, at no fewer chunks than its range minimum.
        """
        chunk_range = self._shared_slot_chunk_range
        if chunk_range is None or len(blocks) > self._shared_slot_seqs:
            return None
        # A sequence with no blocks still takes a block slot, fully masked, so its row is
        # finite.
        num_chunks, slots = share_block_slots([max(1, b) for b in blocks], self.shared_slots)
        if num_chunks > chunk_range["max"]:
            return None
        return SharedSlotPlan(max(num_chunks, chunk_range["min"]), chunk_range, slots)

    def shared_slot_call_groups(
        self, blocks: list[int], call_chunks: int, *, first_fit_only: bool = False
    ) -> list[list[int]] | None:
        """Split a decode batch into shared-slot calls that run as few chunks as possible.

        ``blocks`` is each sequence's page count. Returns the sequence indices of each call, or
        None when there are no shared-slot kernels or more sequences than one call takes.

        A call runs enough chunks for its longest sequences, and every sequence in it waits
        through all of them, so splits that keep the long sequences apart tend to run fewer
        chunks. Two kinds of split are tried, both placing the sequences longest first:

        - first fit: each sequence joins the first call it fits in;
        - balanced, for each call count from 1 to one more than first fit used: each sequence
          joins the call with the fewest pages so far that it still fits in.

        The split with the fewest chunks wins, counting ``call_chunks`` more for each call;
        first fit wins a tie. A sequence fits a call if the call, with it added, still runs
        within the chunk cap. A sequence on its own always fits: the cap is never below what
        one max_model_len sequence needs. With ``first_fit_only``, the first-fit split alone.
        """
        chunk_range = self._shared_slot_chunk_range
        if chunk_range is None or len(blocks) > self._shared_slot_seqs:
            return None
        order = sorted(range(len(blocks)), key=lambda i: -blocks[i])
        # A sequence's block slots only shrink as the chunk count grows, so a call runs within
        # the cap exactly when its sequences' block slots at the cap fit in the call's slots.
        cap = chunk_range["max"]
        need = [-(-max(1, b) // cap) for b in blocks]

        def fits(call: list[int], used: int, i: int) -> bool:
            return len(call) < self._shared_slot_seqs and used + need[i] <= self.shared_slots

        def chunks(call: list[int]) -> int | None:
            plan = self.shared_slot_plan([blocks[j] for j in call])
            return None if plan is None else plan.num_chunks

        first_fit: list[list[int]] = []
        used: list[int] = []
        for i in order:
            c = next((c for c, call in enumerate(first_fit) if fits(call, used[c], i)), None)
            if c is None:
                first_fit.append([i])
                used.append(need[i])
            else:
                first_fit[c].append(i)
                used[c] += need[i]
        if first_fit_only:
            return first_fit
        candidates = [first_fit]
        for num_calls in range(1, len(first_fit) + 2):
            balanced = self._balanced_calls(order, blocks, need, num_calls, fits)
            if balanced is not None:
                candidates.append(balanced)
        return min(candidates, key=lambda calls: calls_cost(calls, chunks, call_chunks))

    @staticmethod
    def _balanced_calls(
        order: list[int],
        blocks: list[int],
        need: list[int],
        num_calls: int,
        fits: Callable[[list[int], int, int], bool],
    ) -> list[list[int]] | None:
        """Place the sequences of ``order`` onto ``num_calls`` calls, in that order, each on
        the call with the fewest pages so far that it still fits in. ``need[i]`` is the block
        slots sequence i takes at the chunk cap. Returns the non-empty calls, or None when a
        sequence fits in none of them."""
        calls: list[list[int]] = [[] for _ in range(num_calls)]
        pages = [0] * num_calls
        used = [0] * num_calls
        for i in order:
            for c in sorted(range(num_calls), key=lambda c: pages[c]):
                if fits(calls[c], used[c], i):
                    calls[c].append(i)
                    pages[c] += blocks[i]
                    used[c] += need[i]
                    break
            else:
                return None
        return [call for call in calls if call]

    def min_real_query_len(self, padded_query_len: int) -> int:
        """Smallest runtime query_len that rounds up onto ``padded_query_len``."""
        idx = bisect.bisect_left(self._query_buckets, padded_query_len)
        return self._query_buckets[idx - 1] + 1 if idx else 1

    @staticmethod
    def _round_up(n: int, buckets: list[int]) -> int | None:
        idx = bisect.bisect_left(buckets, n)
        return buckets[idx] if idx < len(buckets) else None

    def variants(self) -> list[SpyreAttnBucket]:
        """Every variant worth recording, largest first: one per query bucket, at the
        most pages its sequences walk. With a page range that kernel runs every page
        count below it too.

        ``kv_len >= query_len`` always, so a query bucket whose queries cannot fit in
        that many pages is skipped. Requires the backend to round each sequence's own
        query_len, so the bound holds per sequence and not against a batch max.
        The bound is on the *smallest real* query_len that reaches a bucket, not
        the bucket itself, since a 2-token query on a 1-block sequence still
        dispatches to a large padded bucket; bounding by the bucket would prune
        that variant and put a compile back in the serving path.
        """
        out: list[SpyreAttnBucket] = []
        for padded_query_len in sorted(self._query_buckets, reverse=True):
            num_blocks = self.blocks_buckets(prefill=padded_query_len > 1)[-1]
            if self.min_real_query_len(padded_query_len) > num_blocks * self.block_size:
                continue
            out.append(SpyreAttnBucket(num_blocks=num_blocks, padded_query_len=padded_query_len))
        return out

    def batched_decode_variants(self) -> list[SpyreAttnBatchedDecodeBucket]:
        """Every batched decode variant worth recording, largest first.

        Each num_seqs bucket against its own ``batched_blocks_buckets``: unlike
        ``variants()`` there is no inter-axis bound to exploit, since a decode
        batch of any size can sit at any context length. With a chunk range, the kernel
        recorded at the largest of them runs every smaller chunk count too. With the
        shared-slot kernels, only the buckets above ``shared_slot_seqs``.
        """
        shared_slot_seqs = self.shared_slot_seqs or 0
        pairs = []
        for num_seqs in self._num_seqs_buckets:
            if num_seqs <= shared_slot_seqs:
                continue
            pairs.extend((nb, num_seqs) for nb in self.batched_blocks_buckets(num_seqs))
        out: list[SpyreAttnBatchedDecodeBucket] = []
        for num_blocks, num_seqs in sorted(pairs, reverse=True):
            plan = self.batched_decode_plan(num_seqs, num_blocks)
            assert plan is not None
            out.append(
                SpyreAttnBatchedDecodeBucket(
                    num_seqs=num_seqs,
                    num_blocks=plan.num_blocks,
                    blocks_per_chunk=plan.blocks_per_chunk,
                    num_chunks=plan.num_chunks,
                    dynamic_chunks=plan.chunk_range is not None,
                )
            )
        return out

    def shared_slot_variants(self) -> list[SpyreAttnBatchedDecodeBucket]:
        """The dynamic shared-slot kernel, recorded at ``shared_slot_seqs`` sequences that
        fill its most chunks; empty without shared-slot kernels."""
        num_seqs = self.shared_slot_seqs
        if num_seqs is None:
            return []
        assert self._page_range is not None and self._shared_slot_chunk_range is not None
        full_call_blocks = self._shared_slot_chunk_range["max"] * (self.shared_slots // num_seqs)
        num_blocks = min(self._page_range["max"], full_call_blocks)
        plan = self.shared_slot_plan([num_blocks] * num_seqs)
        assert plan is not None
        return [
            SpyreAttnBatchedDecodeBucket(
                num_seqs=num_seqs,
                num_blocks=num_blocks,
                blocks_per_chunk=self.shared_slots,
                num_chunks=plan.num_chunks,
                dynamic_chunks=True,
                shared_slots=True,
            )
        ]

    @property
    def cascade_entries(self) -> dict[int, int]:
        """Per num_seqs bucket, the distinct prefix pages one cascade chunk gathers. Empty
        without cascade kernels (``SPYRE_ATTN_CASCADE`` off, or no page range)."""
        return self._cascade_entries

    def cascade_plan(self, num_seqs: int, prefix_blocks: int) -> CascadePlan | None:
        """How to walk a shared prefix of ``prefix_blocks`` pages for ``num_seqs`` sequences.

        The walk runs the num_seqs bucket's prefix kernel over just enough chunks, and at
        least the chunk range's minimum. None without cascade kernels, below two sequences
        (one has nothing to share a prefix with), when the batch has no num_seqs bucket, or
        when the prefix outruns the declared page range.
        """
        if prefix_blocks < 1 or num_seqs < 2:
            return None
        b_seqs = self.find_sequence_bucket(num_seqs)
        if b_seqs is None or b_seqs not in self._cascade_entries:
            return None
        entries = self._cascade_entries[b_seqs]
        chunk_range = self._cascade_chunk_ranges[b_seqs]
        num_chunks = -(-prefix_blocks // entries)
        if chunk_range is None:
            # One chunk covers every declared page count; a longer prefix cannot occur.
            return None if num_chunks > 1 else CascadePlan(b_seqs, prefix_blocks, entries, 1, None)
        num_chunks = max(num_chunks, chunk_range["min"])
        if num_chunks > chunk_range["max"]:
            return None
        return CascadePlan(b_seqs, prefix_blocks, entries, num_chunks, chunk_range)

    def cascade_suffix_plan(
        self, num_seqs_bucket: int, num_blocks: int, width: int | None = None
    ) -> BatchedDecodePlan:
        """How the suffix of a cascade call runs: the num_seqs bucket's dynamic kernel, at
        whichever ``_cascade_suffix_widths`` entry gathers the fewest pages for
        ``num_blocks``, the widest on a tie (it runs fewer chunks for the same gathers).

        ``width`` pins the chunk width instead, which the recorder uses to realize one
        variant's own.

        Unlike ``batched_decode_plan`` this never falls back to a fixed chunk count padded
        to the num_blocks bucket, and it covers the small buckets the shared-slot kernels
        serve without cascade: the prefix state seeds a block slot, which the shared-slot
        carry has no room for.
        """
        ranges = self._cascade_suffix_ranges[num_seqs_bucket]
        best: BatchedDecodePlan | None = None
        for w, chunk_range in sorted(ranges.items()):
            if width is not None and w != width:
                continue
            num_chunks = max(-(-num_blocks // w), chunk_range["min"])
            if num_chunks > chunk_range["max"]:
                continue
            plan = BatchedDecodePlan(num_blocks, w, num_chunks, chunk_range)
            if best is None or num_chunks * w <= best.num_chunks * best.blocks_per_chunk:
                best = plan
        assert best is not None, (num_seqs_bucket, num_blocks, width)
        return best

    def cascade_variants(self) -> list[SpyreAttnCascadeBucket]:
        """Every cascade decode variant worth recording, largest first. Empty without
        cascade kernels.

        Both of a call's kernels are dynamic over their chunk range, and one forward records
        the pair a batch's split asks for, so each num_seqs bucket needs a split per suffix
        width that reaches the end of both ranges. The splits below are the extremes: the
        whole context shared (the prefix at its most chunks, the suffix at its fewest) and
        one page shared (the other way round). Every smaller count of either, and every split
        in between, then runs on a kernel recorded here.
        """
        if not self._cascade_entries:
            return []
        assert self._page_range is not None
        pages = self._page_range["max"]
        out: list[SpyreAttnCascadeBucket] = []
        for num_seqs in sorted(self._cascade_entries, reverse=True):
            widths = self._cascade_suffix_ranges[num_seqs]
            for prefix_blocks, suffix_blocks in ((pages, 0), (1, pages - 1)):
                prefix = self.cascade_plan(num_seqs, prefix_blocks)
                if prefix is None:
                    continue
                for width, chunk_range in sorted(widths.items()):
                    suffix_chunks = max(-(-max(1, suffix_blocks) // width), chunk_range["min"])
                    if suffix_chunks > chunk_range["max"]:
                        continue
                    bucket = SpyreAttnCascadeBucket(
                        num_seqs=num_seqs,
                        prefix_blocks=prefix_blocks,
                        suffix_blocks=suffix_blocks,
                        entries=prefix.entries,
                        blocks_per_chunk=width,
                        prefix_chunks=prefix.num_chunks,
                        suffix_chunks=suffix_chunks,
                    )
                    if bucket not in out:
                        out.append(bucket)
        return out

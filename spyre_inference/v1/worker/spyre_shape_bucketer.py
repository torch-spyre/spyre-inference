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

"""Spyre shape bucketer for compilation warmup and runtime dispatch.

Body (1D, decoder): sorted ``compile_sizes`` token counts; pad the packed batch to
the nearest bucket ``>=`` actual ``num_tokens``. Linear / LN compile on ``[T, …]``.

Pooling pads each step to a body of ``R`` rows (see ``encoder_body_budgets``). A model
whose context fits in 2048 rows has one body, the token budget. A longer model (bge-m3
at 8K) keeps that 2048-row body for steps that fit it and adds a body per larger
power of two up to ``max_model_len``. One 8K body would pad a short request out to
8192 rows and shrink the long rectangles until a multi-document batch missed them.

Each body is its own buffer size, so a rectangle and a ragged group are compiled per
body: both kernels take the buffer as an argument. Steps pick the smallest body that
holds their token count, then a rectangle of that body or the ragged path inside it.

On top of each body sit two shape families, both derived from a single power-of-two
length ladder:

* ``encoder_rectangles`` -- the rectangular path. One ``(L, B)`` per length a step
  on that body can reach, ``B = R // L``, so the grid is exactly that body and a
  batch needs no per-layer movement. A short length on a larger body is left out:
  the step pads to the smallest body that holds it, and never gets there.
* ``encoder_group_shapes`` -- the ragged path of the largest body, for batches too wide
  for a rectangle. One ``(width, extent)`` per group of equal-extent requests. The other
  bodies' groups are on ``EncoderShapeTables.tier_groups``.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import torch
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, next_power_of_2

from spyre_inference import envs

logger = init_logger(__name__)

# Spyre stick (64 fp16 elements), and the encoder attention KV block width.
ENCODER_SEQ_ALIGNMENT = 64

# Measured throughput peak for a pooling body. The platform caps
# ``max_num_batched_tokens`` at this for models that fit; longer models keep it as
# the smallest body and only step up when the batch does not. One constant: the
# platform reads it from here, so the cap and the tier ladder cannot drift.
POOLING_FAST_BODY_ROWS = 2048

# Bin-packing's shortest declared extent: each extent is another compiled block graph, and
# shorter requests share these lanes instead.
ENCODER_PACK_EXTENT = 512


def pooling_default_max_num_seqs(max_model_len: int) -> int:
    """The max-length sequences the fast body holds: a full step fills the body and always
    fits the rectangle at the longest extent, so the ragged path is unreachable.
    Under ``SPYRE_ENCODER_BINPACK``, the body's rows over the shortest aligned length."""
    if envs.SPYRE_ENCODER_BINPACK:
        return POOLING_FAST_BODY_ROWS // ENCODER_SEQ_ALIGNMENT
    return max(1, POOLING_FAST_BODY_ROWS // _align_up_pow2(max_model_len))


def _align_up(n: int, align: int = ENCODER_SEQ_ALIGNMENT) -> int:
    return max(align, (n + align - 1) // align * align)


def _align_up_pow2(n: int) -> int:
    """Round up to a whole *power-of-two* number of sticks, not just a whole stick.

    Every declared length and the budget are rounded this way, which is what makes each
    length divide the budget: all of them are ``64 * 2**k``, so the smaller always
    divides the larger, and ``budget // length`` never truncates. A rectangle reinterprets
    the body buffer via ``view``, so a truncated width would not cover it.

    ``_alignment_units_for`` rounds a request's own extent the same way, so the ladder
    declares exactly the extents a request can be assigned -- no dead entry, and none
    missing.
    """
    return ENCODER_SEQ_ALIGNMENT * next_power_of_2(cdiv(n, ENCODER_SEQ_ALIGNMENT))


def powers_of_two_up_to(n: int, start: int = 1) -> tuple[int, ...]:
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


def _floor_pow2(n: int) -> int:
    return 1 << (max(1, int(n)).bit_length() - 1)


def next_bucket(n: int, buckets: list[int]) -> int:
    """Smallest bucket ``>= n``. If ``n`` exceeds every bucket, stick-align ``n``."""
    if n < 1:
        n = 1
    ordered = sorted({b for b in buckets if b > 0})
    for bucket in ordered:
        if bucket >= n:
            return bucket
    return _align_up(n)


@dataclass(frozen=True)
class EncoderShapeTables:
    """Every encoder shape a pooling run can reach, derived from the engine limits."""

    budget: int
    """Largest body: one max-length sequence has to fit, and the scheduler token cap."""
    lengths: tuple[int, ...]
    """The length ladder: powers of two from one stick up to ``max_model_len``."""
    rectangles: tuple[tuple[int, int], ...]
    """Rectangular path ``(L, B)`` across every body. ``L * B`` is that rectangle's body."""
    groups: tuple[tuple[int, int], ...]
    """Ragged-path ``(width, extent)`` pairs for the largest body.

    A *group* is the unit the ragged path splits a batch into: the requests that share one
    padded extent, dispatched together as a single ``width``-wide kernel call. So one
    ragged step usually has several groups, and these pairs are every group shape it can
    produce. Empty when no batch can miss the rectangular path.
    """
    budgets: tuple[int, ...]
    """Body row counts, ascending. A step pads to the smallest one that holds it."""
    tier_groups: tuple[tuple[int, tuple[tuple[int, int], ...]], ...]
    """``(body rows, ragged groups)`` for every body, including ones with no groups."""
    packed: tuple[tuple[int, int], ...] = ()
    """Per body, at most one of ``rectangles`` whose lanes requests share under a block mask.
    Empty unless ``SPYRE_ENCODER_BINPACK``."""


def encoder_shape_tables(vllm_config: VllmConfig) -> EncoderShapeTables:
    """Resolve the length ladder and both shape families for this config.

    The platform hook, the runner and every attention layer re-derive these from the same
    config, so a 12-layer model paid for the derivation 14 times at startup. Cached on the
    limits it actually reads (env override included) rather than on the unhashable config.
    """
    return _encoder_shape_tables(
        int(vllm_config.model_config.max_model_len),
        int(vllm_config.scheduler_config.max_num_batched_tokens),
        max(1, int(vllm_config.scheduler_config.max_num_seqs)),
        envs.SPYRE_ATTN_QUERY_BUCKETS,
        envs.SPYRE_ENCODER_RAGGED,
        envs.SPYRE_ENCODER_BINPACK,
    )


@lru_cache(maxsize=8)
def _encoder_shape_tables(
    max_model_len: int,
    max_num_batched_tokens: int,
    max_num_seqs: int,
    query_buckets_override: str | None,
    ragged_only: bool = False,
    binpack: bool = False,
) -> EncoderShapeTables:
    del query_buckets_override  # read from envs below; a cache key only
    lengths = _encoder_lengths(max_model_len)
    budgets = encoder_body_budgets(max_model_len, max_num_batched_tokens, max_num_seqs)
    # Bin-packing declares no ragged groups (admission keeps every step on a rectangle) and
    # no extent below ENCODER_PACK_EXTENT.
    binpack = binpack and not ragged_only
    shortest = min(ENCODER_PACK_EXTENT, lengths[-1]) if binpack else 0
    packed: list[tuple[int, int]] = []

    # `budget // length`, not `min(max_num_seqs, budget // length)`: the rectangle is
    # the *physical* grid of that body. Where `max_num_seqs` is the smaller of the two,
    # the surplus lanes are batch padding -- one attendable key each, output never read.
    # They cost only attention rows, and only at the short lengths where attention is cheapest.
    rectangles: list[tuple[int, int]] = []
    tier_groups: list[tuple[int, tuple[tuple[int, int], ...]]] = []
    previous = 0
    for budget in budgets:
        # A step reaches this body only once its token count passes the previous
        # one. An extent whose fullest batch (``max_num_seqs`` sequences of that
        # length) still fits below stays on the smaller body, so its rectangle
        # and ragged groups here would compile and never dispatch.
        usable = tuple(
            length
            for length in lengths
            if shortest <= length <= budget
            and budget % length == 0
            and _extent_reaches_body(length, previous, max_num_seqs)
        )
        if not ragged_only:
            rectangles.extend((length, budget // length) for length in usable)
        # Packing pays only where a batch can outnumber the lanes, and only at the shortest
        # extent: a block mask over longer lanes costs far more than it does over 512 rows.
        if binpack and usable and 1 < budget // usable[0] < max_num_seqs:
            packed.append((usable[0], budget // usable[0]))
        groups = (
            ()
            if binpack or not usable
            else _encoder_groups(usable, budget, max_num_seqs, ragged_only)
        )
        tier_groups.append((budget, groups))
        previous = budget

    return EncoderShapeTables(
        budget=budgets[-1],
        lengths=lengths,
        rectangles=tuple(rectangles),
        groups=tier_groups[-1][1],
        budgets=budgets,
        tier_groups=tuple(tier_groups),
        packed=tuple(packed),
    )


def _encoder_lengths(max_model_len: int) -> tuple[int, ...]:
    """Stick-aligned powers of two from one stick up to ``max_model_len``.

    ``SPYRE_ATTN_QUERY_BUCKETS`` overrides, clamped the same way the decoder's
    ladders are: entries above ``max_model_len`` are dropped as unreachable and the
    limit is appended when missing, so every schedulable length has a bucket.

    It is the only knob over either shape family, because both are derived from this
    ladder: one rectangle per entry, and one group width family per entry. Fewer, coarser
    entries mean a shorter warmup and more padding per request; there is deliberately no
    separate override for the groups, which would let the two families disagree.

    The limit is rounded *up*, to a power-of-two stick count (``_align_up_pow2``). An
    extent is a matmul dimension, so it cannot be the raw ``max_model_len`` when that is
    not a whole number of sticks, and rounding down would leave the longest requests
    uncovered. Power-of-two rather than merely stick-aligned so that every entry divides
    the budget -- see ``_align_up_pow2``.
    """
    limit = _align_up_pow2(max_model_len)
    override = envs.SPYRE_ATTN_QUERY_BUCKETS
    if override:
        raw = {_align_up_pow2(int(v)) for v in override.split(",") if v.strip() and int(v) > 0}
        kept = sorted(v for v in raw if v <= limit)
        dropped = sorted(v for v in raw if v > limit)
        if dropped:
            logger.warning(
                "SPYRE_ATTN_QUERY_BUCKETS entries %s exceed max_model_len %d and are "
                "unreachable for a pooling batch; dropping.",
                dropped,
                max_model_len,
            )
        if limit not in kept:
            kept.append(limit)
        return tuple(kept)

    ladder: list[int] = []
    size = ENCODER_SEQ_ALIGNMENT
    while size < limit:
        ladder.append(size)
        size *= 2
    ladder.append(limit)
    return tuple(ladder)


def _extent_reaches_body(length: int, previous: int, max_num_seqs: int) -> bool:
    """Whether a batch of extent ``length`` can be padded onto this body.

    The smallest body has no previous tier, so every length that divides it is
    reachable. A later body is used only above ``previous`` tokens, and a batch
    of this extent holds at most ``max_num_seqs * length``.
    """
    if previous <= 0:
        return True
    return max_num_seqs * length > previous


def _encoder_groups(
    lengths: tuple[int, ...], budget: int, max_num_seqs: int, ragged_only: bool = False
) -> tuple[tuple[int, int], ...]:
    """Ragged-path ``(width, extent)`` pairs, widths powers of two up to ``B(e)``.

    Empty when the rectangular path cannot miss. Dispatch takes the ragged path only when
    ``num_seqs > budget // L``, and ``L`` is largest -- so ``budget // L`` smallest --
    at the top of the ladder; if ``max_num_seqs`` does not exceed that, no schedulable
    batch reaches this family and warming it would compile the most expensive graphs
    in the run for nothing.

    Several widths per extent, unlike the rectangular path's one: a ragged-path step has
    several groups, and padding each up to ``B(e)`` would cost ``budget`` rows per
    group rather than per step. ``ragged_only`` (``SPYRE_ENCODER_RAGGED``) keeps the family
    even then, since every batch takes it.
    """
    if not ragged_only and max_num_seqs <= budget // lengths[-1]:
        return ()
    pairs: list[tuple[int, int]] = []
    for extent in lengths:
        cap = _floor_pow2(min(max_num_seqs, budget // extent))
        width = 1
        while width <= cap:
            pairs.append((width, extent))
            width *= 2
    return tuple(pairs)


def encoder_body_budgets(
    max_model_len: int, max_num_batched_tokens: int, max_num_seqs: int
) -> tuple[int, ...]:
    """Body row counts, smallest first.

    The largest starts as ``encoder_budget_rows`` and is then clamped. A body past
    the aligned model length — 16K rows for an 8K model — is the regression the
    fast body exists to avoid. A short model still packs inside the fast body.
    When the result is within ``POOLING_FAST_BODY_ROWS`` there is one body, which
    is what every pooling model at 512 context already runs.

    Past that, a single body of ``max_model_len`` rows is what makes bge-reranker-v2-m3
    miss the rectangle at long context. vLLM raises ``max_num_batched_tokens`` to the
    model length (8K), the floor above then makes every step an 8K buffer, and ``B =
    R / L`` at ``L`` of 4096 or 8192 is 2 or 1, so a batch of long documents is wider
    than the rectangle and takes the ragged path. Shorter bodies keep a request that
    fits in 2K on the fast rectangle, and a single document in (2K, 4K] on a 4K
    rectangle instead of an 8K buffer with a padded twin sequence.
    """
    full = encoder_budget_rows(max_model_len, max_num_batched_tokens, max_num_seqs)
    # One max-length sequence already fits in the aligned model length. A body
    # past that (an 8K model asked for 16K tokens) is the regression the fast
    # body exists to avoid, and this must hold without the platform capping
    # tokens first. A short model still packs inside the fast body: 512 tokens
    # of budget stays 2048, which is not past that body.
    longest = _align_up_pow2(max_model_len)
    if full > longest:
        full = max(longest, min(full, POOLING_FAST_BODY_ROWS))
    if full <= POOLING_FAST_BODY_ROWS:
        return (full,)

    # Each smaller body is the power of two itself. The loop only runs while
    # ``size < full``, and ``full`` never exceeds ``max_num_seqs`` times the model
    # length, so ``encoder_budget_rows`` of this size returns ``size``.
    tiers: list[int] = []
    size = POOLING_FAST_BODY_ROWS
    while size < full:
        tiers.append(size)
        size *= 2
    tiers.append(full)
    return tuple(tiers)


def encoder_budget_rows(max_model_len: int, max_num_batched_tokens: int, max_num_seqs: int) -> int:
    """``R``: the pooling body's row count, and the cap on one attention dispatch.

    Floored at the top of the length ladder: encoder prefill cannot be chunked, so a
    budget below the longest declared length head-of-line blocks the scheduler forever
    -- and no rectangle would hold even one max-length sequence.

    Capped at ``max_num_seqs`` sequences of that length, which is the most tokens a
    step can carry. Without it a narrow engine pays the full budget in body rows on
    every step: one 64-token request against a 2048-token budget would run the body on
    2048 rows, since a rectangle is always the whole buffer.

    Floored to a whole multiple of that longest length, so every declared length divides
    it and no rectangle's ``length * batch`` truncates below the body. That is the only
    place a user-supplied ``max_num_batched_tokens`` is rounded, so an awkward one costs
    rows rather than correctness.

    A formula rather than a field on the tables because ``check_and_update_config``
    needs it before the config the tables memoise on is final.
    """
    longest = _align_up_pow2(max_model_len)
    rows = min(int(max_num_batched_tokens), max(1, int(max_num_seqs)) * longest)
    return max(longest, rows // longest * longest)


def encoder_len_ladder(vllm_config: VllmConfig) -> list[int]:
    """The declared prompt lengths."""
    return list(encoder_shape_tables(vllm_config).lengths)


def encoder_width_for(length: int, vllm_config: VllmConfig) -> int:
    """Widest batch of ``length``-token sequences the largest body allows.

    Divides ``tables.budget``, the scheduler token cap, not the smaller body a short
    step pads to. A length of 100 on tiers ``(2048, 4096, 8192)`` is ``8192 // 100``
    here; the 2048-row rectangle for that length is ``2048 // 100``.
    """
    tables = encoder_shape_tables(vllm_config)
    return min(int(vllm_config.scheduler_config.max_num_seqs), tables.budget // max(1, length))


def encoder_rectangles(vllm_config: VllmConfig) -> list[tuple[int, int]]:
    """Rectangular-path ``(L, B)`` table."""
    return list(encoder_shape_tables(vllm_config).rectangles)


def encoder_group_shapes(vllm_config: VllmConfig) -> list[tuple[int, int]]:
    """Ragged-path ``(width, extent)`` table; empty when the rectangular path cannot miss."""
    return list(encoder_shape_tables(vllm_config).groups)


def group_width_caps(groups: Sequence[tuple[int, int]]) -> dict[int, int]:
    """Widest declared group width per extent -- what a group is chunked down to."""
    caps: dict[int, int] = {}
    for width, extent in groups:
        caps[extent] = max(caps.get(extent, 1), width)
    return caps


def encoder_rectangle_for_batch(
    num_seqs: int,
    max_len: int,
    rectangles: Sequence[tuple[int, int]],
) -> tuple[int, int] | None:
    """The ``(extent, width)`` this batch runs in, or ``None`` to take the ragged path.

    Takes the shortest declared length that covers ``max_len``, and only if the batch is
    no wider than that length's rectangle -- a longer length would pad every sequence
    further, and a wider batch has no lane to put the extra sequences in.

    ``None`` is a routine outcome, not an error: the scheduler is upstream's, so the
    backend cannot refuse a batch and must have a path for every one it can form.
    """
    if num_seqs < 1 or max_len < 1:
        return None
    for length, batch in rectangles:
        if length >= max_len:
            return (length, batch) if num_seqs <= batch else None
    return None


# A bin-packed lane's requests take segment ids 0 .. N-1 and its pad rows the last id.
ENCODER_LANE_SEGMENTS = 64


def encoder_pack(
    query_lens: Sequence[int], rectangles: Sequence[tuple[int, int]]
) -> tuple[int, int, list[int]] | None:
    """First-fit decreasing into the shortest-extent rectangle that holds the batch, at most
    ``ENCODER_LANE_SEGMENTS - 1`` requests per lane: ``(extent, width, row_starts)`` or None."""
    lens = list(query_lens)
    if not lens or min(lens) < 1:
        return None
    order = sorted(range(len(lens)), key=lambda i: -lens[i])
    for extent, width in sorted(rectangles):
        if extent < lens[order[0]]:
            continue
        free = [extent] * width
        held = [0] * width
        starts = [0] * len(lens)
        for i in order:
            lane = next(
                (
                    b
                    for b in range(width)
                    if free[b] >= lens[i] and held[b] < ENCODER_LANE_SEGMENTS - 1
                ),
                None,
            )
            if lane is None:
                break
            starts[i] = lane * extent + extent - free[lane]
            free[lane] -= lens[i]
            held[lane] += 1
        else:
            return extent, width, starts
    return None


def encoder_step_fits(lens: Sequence[int], tables: EncoderShapeTables) -> bool:
    """Whether ``lens`` lie on a rectangle of the smallest body that holds them, one per lane
    or packed: the rule admission enforces and the worker splits by."""
    total = sum(lens)
    body = next((b for b in tables.budgets if b >= total), None)
    if body is None or not lens:
        return False
    on_body = [r for r in tables.rectangles if r[0] * r[1] == body]
    if encoder_rectangle_for_batch(len(lens), max(lens), on_body) is not None:
        return True
    return encoder_pack(lens, [r for r in tables.packed if r[0] * r[1] == body]) is not None


def encoder_step_parts(lens: Sequence[int], tables: EncoderShapeTables) -> list[tuple[int, int]]:
    """Consecutive ``[start, stop)`` runs that each fit, each the longest that does: fit is not
    monotonic in the count, since a longer run may reach a larger body."""
    parts: list[tuple[int, int]] = []
    start = 0
    while start < len(lens):
        stop = next(
            (s for s in range(len(lens), start, -1) if encoder_step_fits(lens[start:s], tables)),
            None,
        )
        if stop is None:
            raise ValueError(f"a {lens[start]}-token request fits no declared rectangle")
        parts.append((start, stop))
        start = stop
    return parts


def encoder_lane_starts(num_seqs: int, extent: int) -> list[int]:
    """Row starts of the one-request-per-lane grid."""
    return [seq_idx * extent for seq_idx in range(num_seqs)]


def encoder_dense_row_indices(
    query_lens: Sequence[int], len_bucket: int, row_starts: Sequence[int] | None = None
) -> torch.Tensor:
    """Dense row of every packed token: ``row_starts[seq] + offset within the sequence``.

    ``row_starts`` defaults to one request per lane (``seq_idx * L``). Both directions of
    the grid build these rows inline in Python; this is the independent statement of the
    layout the round-trip test gathers with.
    """
    if row_starts is not None:
        rows = [r for start, n in zip(row_starts, query_lens) for r in range(start, start + n)]
        return torch.tensor(rows, dtype=torch.int64)
    lens = torch.as_tensor(list(query_lens), dtype=torch.int64)
    if lens.numel() == 0:
        return torch.empty(0, dtype=torch.int64)
    if int(lens.max()) > len_bucket:
        raise ValueError(f"a query length exceeds len_bucket={len_bucket}: {list(query_lens)}")
    # Each sequence's rows shift by a constant, so one `repeat_interleave` of the
    # per-sequence shift beats gathering a start per token.
    packed_starts = torch.cumsum(lens, 0) - lens
    shifts = torch.arange(lens.numel(), dtype=torch.int64) * len_bucket - packed_starts
    packed = torch.arange(int(lens.sum()), dtype=torch.int64)
    return packed + torch.repeat_interleave(shifts, lens)


def encoder_cls_rows(num_seqs: int, extent: int) -> list[int]:
    """CLS row of each sequence in a rectangular grid: sequence ``i`` starts at ``i * extent``."""
    return encoder_lane_starts(num_seqs, extent)


def expand_packed_to_encoder_grid(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    query_lens: Sequence[int],
    batch_bucket: int,
    len_bucket: int,
    pad_token_id: int = 0,
    position_offset: int = 0,
    row_starts: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lay each sequence out at its row start in the ``[B*L]`` grid; return two tensors.

    ``row_starts`` defaults to one sequence per lane. Pad rows are ``pad_token_id`` with
    position ``row % L`` (a lane's own offset), which continues a lane-leading sequence's
    positions from its true length. ``position_offset`` is RoBERTa's ``padding_idx + 1``,
    added here while the values are still a Python list so the embedding gather never
    round-trips them through the host.
    """
    if row_starts is None:
        if len(query_lens) > batch_bucket:
            raise ValueError(f"num_seqs={len(query_lens)} exceeds batch_bucket={batch_bucket}")
        row_starts = encoder_lane_starts(len(query_lens), len_bucket)

    # Host Python, not tensor ops: every extra CPU aten op on the per-step path
    # lengthens the shared eager-op guard chain and costs more than the loop (#981).
    id_list = input_ids.tolist()
    pos_list = positions.tolist()
    total = batch_bucket * len_bucket
    padded_ids = [int(pad_token_id)] * total
    padded_pos = [offset + position_offset for offset in range(len_bucket)] * batch_bucket
    src = 0
    for dst, length in zip(row_starts, query_lens):
        padded_ids[dst : dst + length] = id_list[src : src + length]
        padded_pos[dst : dst + length] = [
            int(pos) + position_offset for pos in pos_list[src : src + length]
        ]
        src += length
    return (
        torch.tensor(padded_ids, dtype=input_ids.dtype),
        torch.tensor(padded_pos, dtype=positions.dtype),
    )


def expand_packed_token_types(
    token_type_ids: torch.Tensor,
    query_lens: Sequence[int],
    batch_bucket: int,
    len_bucket: int,
    row_starts: Sequence[int] | None = None,
) -> torch.Tensor:
    """Scatter packed segment ids into the ``[B*L]`` grid; every pad slot is segment 0.

    One value per packed token, so it takes the same layout as ``input_ids``. Left packed
    it would pair each sequence's segment ids with another sequence's tokens, and
    silently: the buffer still matches ``input_ids`` in shape, so the all-zeros fallback
    in ``spyre_token_type_ids_for`` never fires.
    """
    values = token_type_ids.tolist()
    grid = [0] * (batch_bucket * len_bucket)
    if row_starts is None:
        row_starts = encoder_lane_starts(len(query_lens), len_bucket)
    src = 0
    for dst, length in zip(row_starts, query_lens):
        grid[dst : dst + length] = values[src : src + length]
        src += length
    return torch.tensor(grid, dtype=token_type_ids.dtype)


def encoder_grid_source_rows(
    query_lens: Sequence[int],
    batch_bucket: int,
    len_bucket: int,
    row_starts: Sequence[int] | None = None,
) -> list[int]:
    """Packed row each ``[B*L]`` grid row reads from; every pad row reads row 0.

    The inverse of ``encoder_dense_row_indices``, as a gather index rather than a
    scatter, so a multimodal pooling model (e.g. CLIP) whose preprocessing produces
    embeddings can build its grid with one ``index_select`` on the device. Pad rows
    carry a real token's embedding rather than zeros: they are masked out of attention
    and never pooled, so only finiteness matters.
    """
    if row_starts is None:
        if len(query_lens) > batch_bucket:
            raise ValueError(f"num_seqs={len(query_lens)} exceeds batch_bucket={batch_bucket}")
        row_starts = encoder_lane_starts(len(query_lens), len_bucket)
    rows = [0] * (batch_bucket * len_bucket)
    src = 0
    for dst, length in zip(row_starts, query_lens):
        if length > len_bucket:
            raise ValueError(f"a query length exceeds len_bucket={len_bucket}: {list(query_lens)}")
        rows[dst : dst + length] = range(src, src + length)
        src += length
    return rows


def logits_row_buckets(
    bucket_sizes: Sequence[int], max_num_reqs: int, num_speculative_tokens: int = 0
) -> list[int]:
    """LM-head row widths, including every draft position and the bonus row."""
    cap = max(1, max_num_reqs * (num_speculative_tokens + 1))
    return sorted({min(size, cap) for size in bucket_sizes if size > 0})


@dataclass(frozen=True)
class SpyreBucketDescriptor:
    """Descriptor for a 1D (decoder) compilation bucket."""

    actual_num_tokens: int
    padded_num_tokens: int


class SpyreShapeBucketer:
    """Dispatches runtime batches to pre-compiled 1D body token buckets."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        compilation_config = vllm_config.compilation_config
        sizes: list[int] = [int(s) for s in (compilation_config.compile_sizes or [])]
        self._bucket_sizes = sorted(sizes)
        self._max_bucket_size = self._bucket_sizes[-1] if self._bucket_sizes else 0
        logger.info(
            "SpyreShapeBucketer initialized with %d body token buckets: min=%d, max=%d",
            len(self._bucket_sizes),
            self._bucket_sizes[0] if self._bucket_sizes else 0,
            self._max_bucket_size,
        )

    @classmethod
    def for_config(cls, vllm_config: VllmConfig) -> SpyreShapeBucketer | None:
        """The runner's bucketer for 1D body token sizes, or None when it needs none.

        Decoder and pooling share 1D ``compile_sizes``. Pooling has one entry per
        body, and a step pads to the smallest that holds its token count.

        Pooling keeps a bucketer in eager *and* compile so *runtime* always
        1D-pads the body. Decoder skips a bucketer when eager because 1D pad
        exists only to hit compiled graphs.
        """
        if vllm_config.model_config.runner_type == "pooling":
            return cls.for_pooling(vllm_config)

        if vllm_config.model_config.enforce_eager:
            logger.info("Graph Recorder disabled (enforce_eager=True)")
            return None

        if not vllm_config.compilation_config.compile_sizes:
            logger.info("Graph Recorder disabled (no compile_sizes configured)")
            return None

        return cls(vllm_config)

    @classmethod
    def for_pooling(cls, vllm_config: VllmConfig) -> SpyreShapeBucketer | None:
        """Pooling bucketer: one bucket per body, from ``compile_sizes``.

        A step pads to the smallest bucket that holds its token count. Encoder
        attention shapes live on the tables above, not here. A user-set
        ``compile_sizes`` is the list of bodies serving will pad to.
        """
        model_config = vllm_config.model_config
        if getattr(model_config, "runner_type", None) != "pooling":
            return None
        compile_sizes = [int(s) for s in (vllm_config.compilation_config.compile_sizes or [])]
        if not compile_sizes:
            return None
        return cls(vllm_config)

    @property
    def bucket_sizes(self) -> list[int]:
        return self._bucket_sizes

    @property
    def max_bucket_size(self) -> int:
        return self._max_bucket_size

    def find_bucket(self, num_tokens: int) -> int | None:
        """Find the smallest 1D bucket size >= num_tokens.

        Returns None if num_tokens exceeds the largest compiled bucket.
        The caller (execute_model) handles the None case by running the
        forward pass without bucket padding, which may trigger Dynamo
        recompilation for the unseen shape.
        """
        idx = bisect.bisect_left(self._bucket_sizes, num_tokens)
        if idx < len(self._bucket_sizes):
            return self._bucket_sizes[idx]
        return None

    def dispatch(self, num_tokens: int) -> SpyreBucketDescriptor | None:
        """Compute padded batch descriptor for the given token count.

        Returns None if no suitable bucket exists.
        """
        padded = self.find_bucket(num_tokens)
        if padded is None:
            return None
        return SpyreBucketDescriptor(
            actual_num_tokens=num_tokens,
            padded_num_tokens=padded,
        )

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
power of two up to ``max_model_len``, so a short request never pads out to 8192 rows.
Each request starts on a 64-row tile boundary of its body (``EncoderRows``): encoder
attention runs the decoder's kernels over those tiles, and its shapes depend on the
body alone.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, next_power_of_2

from spyre_inference import envs

logger = init_logger(__name__)

# Spyre stick (64 fp16 elements), and the encoder's tile and page height.
ENCODER_SEQ_ALIGNMENT = 64

# Measured throughput peak for a pooling body. The platform caps
# ``max_num_batched_tokens`` at this for models that fit; longer models keep it as
# the smallest body and only step up when the batch does not. One constant: the
# platform reads it from here, so the cap and the tier ladder cannot drift.
POOLING_FAST_BODY_ROWS = 2048

# The rows of one encoder query tile and of one K/V page. Every request starts on a tile
# boundary of the body.
ENCODER_TILE_ROWS = ENCODER_SEQ_ALIGNMENT


def pooling_default_max_num_seqs() -> int:
    """One request per tile of the fast body: a request needs only its own tiles."""
    return POOLING_FAST_BODY_ROWS // ENCODER_TILE_ROWS


def encoder_tile_rows(query_lens: Sequence[int]) -> int:
    """Body rows ``query_lens`` take with every request starting on a tile boundary."""
    return sum(cdiv(n, ENCODER_TILE_ROWS) for n in query_lens) * ENCODER_TILE_ROWS


def encoder_bodies(vllm_config: VllmConfig) -> tuple[int, ...]:
    """The body row counts a pooling step pads to, ascending: ``compile_sizes``, which the
    platform sets to ``encoder_body_budgets`` unless the user gave a list."""
    return tuple(sorted(int(s) for s in vllm_config.compilation_config.compile_sizes or ()))


@dataclass(frozen=True)
class EncoderRows:
    """Where an encoder step's requests sit in its body: request ``i`` holds rows
    ``starts[i] : starts[i] + query_lens[i]`` of ``rows``, and each starts on the next tile
    boundary, so its span is its length rounded up to a tile. Every other body row is
    padding: its output is finite and never read.
    """

    starts: tuple[int, ...]
    query_lens: tuple[int, ...]
    rows: int

    @classmethod
    def tiles(cls, query_lens: Sequence[int], rows: int) -> EncoderRows:
        used = encoder_tile_rows(query_lens)
        if used > rows:
            raise ValueError(
                f"requests of {list(query_lens)} tokens need {used} rows, body has {rows}"
            )
        starts, row = [], 0
        for n in query_lens:
            starts.append(row)
            row += cdiv(n, ENCODER_TILE_ROWS) * ENCODER_TILE_ROWS
        return cls(tuple(starts), tuple(query_lens), rows)

    @property
    def num_tokens(self) -> int:
        return sum(self.query_lens)

    def span_ends(self) -> list[int]:
        return [
            s + cdiv(n, ENCODER_TILE_ROWS) * ENCODER_TILE_ROWS
            for s, n in zip(self.starts, self.query_lens)
        ]

    def dense_rows(self) -> list[int]:
        """Body row of every packed token."""
        return [s + j for s, n in zip(self.starts, self.query_lens) for j in range(n)]

    def is_packed(self) -> bool:
        """Whether every token already sits at its packed row, so laying out is a no-op."""
        packed = 0
        for s, n in zip(self.starts, self.query_lens):
            if s != packed:
                return False
            packed += n
        return True

    def source_rows(self) -> list[int]:
        """Packed row each body row reads from; every pad row reads row 0."""
        rows = [0] * self.rows
        src = 0
        for s, n in zip(self.starts, self.query_lens):
            rows[s : s + n] = range(src, src + n)
            src += n
        return rows


def expand_packed_to_rows(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    layout: EncoderRows,
    pad_token_id: int = 0,
    position_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lay packed ids and positions out as ``layout``; return two ``[layout.rows]`` tensors.

    A request's pad rows continue its positions from its true length. Rows past the last
    request are ``pad_token_id`` with positions counting up from 0 every tile.
    ``position_offset`` is RoBERTa's ``padding_idx + 1``, added here while the values are
    still a Python list so the embedding gather never round-trips them through the host.
    """
    # Host Python, not tensor ops: every extra CPU aten op on the per-step path
    # lengthens the shared eager-op guard chain and costs more than the loop (#981).
    id_list = input_ids.tolist()
    pos_list = positions.tolist()
    padded_ids = [int(pad_token_id)] * layout.rows
    padded_pos = [0] * layout.rows
    src = 0
    free = 0
    for start, length, end in zip(layout.starts, layout.query_lens, layout.span_ends()):
        padded_ids[start : start + length] = id_list[src : src + length]
        padded_pos[start : start + length] = [
            int(pos) + position_offset for pos in pos_list[src : src + length]
        ]
        for offset in range(length, end - start):
            padded_pos[start + offset] = offset + position_offset
        src += length
        free = end
    for row in range(free, layout.rows):
        padded_pos[row] = (row - free) % ENCODER_TILE_ROWS + position_offset
    return (
        torch.tensor(padded_ids, dtype=input_ids.dtype),
        torch.tensor(padded_pos, dtype=positions.dtype),
    )


def expand_token_types_to_rows(token_type_ids: torch.Tensor, layout: EncoderRows) -> torch.Tensor:
    """Scatter packed segment ids into ``layout``'s rows; every pad row is segment 0.

    One value per packed token, so it takes the same layout as ``input_ids``. Left packed
    it would pair each sequence's segment ids with another sequence's tokens, and
    silently: the buffer still matches ``input_ids`` in shape, so the all-zeros fallback
    in ``spyre_token_type_ids_for`` never fires.
    """
    values = token_type_ids.tolist()
    rows = [0] * layout.rows
    src = 0
    for start, length in zip(layout.starts, layout.query_lens):
        rows[start : start + length] = values[src : src + length]
        src += length
    return torch.tensor(rows, dtype=token_type_ids.dtype)


def _align_up(n: int, align: int = ENCODER_SEQ_ALIGNMENT) -> int:
    return max(align, (n + align - 1) // align * align)


def _align_up_pow2(n: int) -> int:
    """Round up to a whole *power-of-two* number of sticks, not just a whole stick.

    Every declared length and the body are rounded this way: all of them are
    ``64 * 2**k``, so the smaller always divides the larger.
    """
    return ENCODER_SEQ_ALIGNMENT * next_power_of_2(cdiv(n, ENCODER_SEQ_ALIGNMENT))


def next_bucket(n: int, buckets: list[int]) -> int:
    """Smallest bucket ``>= n``. If ``n`` exceeds every bucket, stick-align ``n``."""
    if n < 1:
        n = 1
    ordered = sorted({b for b in buckets if b > 0})
    for bucket in ordered:
        if bucket >= n:
            return bucket
    return _align_up(n)


def _encoder_lengths(max_model_len: int) -> tuple[int, ...]:
    """Stick-aligned powers of two from one stick up to ``max_model_len``: the widths token
    pooling (``SpyreAllPool``) rounds a request onto.

    ``SPYRE_ATTN_QUERY_BUCKETS`` overrides, clamped the same way the decoder's
    ladders are: entries above ``max_model_len`` are dropped as unreachable and the
    limit is appended when missing, so every schedulable length has a bucket.

    The limit is rounded *up*, to a power-of-two stick count (``_align_up_pow2``):
    rounding down would leave the longest requests uncovered.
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


def encoder_body_budgets(
    max_model_len: int, max_num_batched_tokens: int, max_num_seqs: int
) -> tuple[int, ...]:
    """Body row counts, smallest first.

    The largest starts as ``encoder_budget_rows`` and is then clamped. A body past
    the aligned model length — 16K rows for an 8K model — is the regression the
    fast body exists to avoid. A short model still packs inside the fast body.
    When the result is within ``POOLING_FAST_BODY_ROWS`` there is one body, which
    is what every pooling model at 512 context already runs.

    Past that, one body per power of two: vLLM raises ``max_num_batched_tokens`` to the
    model length (8K for bge-m3), and a single 8K body would run every step, short queries
    included, through 8192 rows of linears.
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

    Floored at ``max_model_len`` rounded to a power-of-two stick count: encoder prefill
    cannot be chunked, so a budget below the longest request head-of-line blocks the
    scheduler forever.

    Capped at ``max_num_seqs`` sequences of that length, which is the most tokens a
    step can carry. Without it a narrow engine pays the full budget in body rows on
    every step: one 64-token request against a 2048-token budget would run the body on
    2048 rows.

    Floored to a whole multiple of that longest length, which keeps the body a whole
    number of tiles. That is the only place a user-supplied ``max_num_batched_tokens`` is
    rounded, so an awkward one costs rows rather than correctness.
    """
    longest = _align_up_pow2(max_model_len)
    rows = min(int(max_num_batched_tokens), max(1, int(max_num_seqs)) * longest)
    return max(longest, rows // longest * longest)


def encoder_len_ladder(vllm_config: VllmConfig) -> list[int]:
    """The declared prompt lengths token pooling (``SpyreAllPool``) rounds a request onto."""
    return list(_encoder_lengths(int(vllm_config.model_config.max_model_len)))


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

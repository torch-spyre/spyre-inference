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


"""Encoder-only self-attention for Spyre, without a KV cache.

Selected by ``TorchSpyrePlatform.get_attn_backend_cls`` for ENCODER/ENCODER_ONLY layers. Every
request of a step starts on a 64-row tile boundary of the step's body (``EncoderRows.tiles``).
Inside the block graph each layer cuts its Q into query tiles and its K and V into 64-row
head-major pages, the shape of a KV cache page, and calls the opaque
``unified_attention_with_output``:

every request runs on the decoder's ``batched_decode_kernel``: one block slot per query tile,
the tile's 64 rows on the query-head axis (``num_queries_per_kv``), the chunk count a declared
range. Short requests share calls, and tile j reads page c of its own request in chunk c. A
request of more than ``ENCODER_LONG_PAGES`` pages gets calls of its own in the kernel's
shared-page mode: all their tiles read the same ``ENCODER_SHARED_PAGES`` pages per chunk, gathered
once. A call covers at most ``ENCODER_SLOT_GROUP_TILES`` tiles.

The kernels do not depend on the batch, so a body compiles one block graph and one attention
kernel per kind of call for every mix of requests. Their tables are built on the host before
the forward (``plan_encoder_step``), uploaded once and shared by every layer.
"""

from __future__ import annotations

import types
from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar, cast

import torch
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import Attention
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import _encode_layer_name
from vllm.v1.attention.backend import AttentionLayer, AttentionType

from spyre_inference.custom_ops.utils import convert, row_outermost_layout
from spyre_inference.v1.attention.backends.spyre_attn import (
    SpyreAttentionBackend,
    SpyreAttentionImpl,
    SpyreAttentionMetadata,
    SpyrePagedKVCache,
    _batched_decode_compiled,
    _compile_with_dynamic_count,
    _run_with_capped_cores,
    _scatter_rows_compiled,
    batched_decode,
)
from spyre_inference.v1.attention.ops.layout import (
    head_major_kv_layout,
    temporary_chunk_major_page_index_layout,
)
from spyre_inference.v1.attention.spyre_attn_bucketer import DynamicRange
from spyre_inference.v1.worker.spyre_shape_bucketer import (
    ENCODER_TILE_ROWS,
    EncoderRows,
    encoder_bodies,
)

logger = init_logger(__name__)

# Query tiles per block-slot call, one per core. A wider body runs its tiles in calls of
# this many: a call over all 128 tiles of an 8192-row body is 11x slower than four of 32.
ENCODER_SLOT_GROUP_TILES = 32
# A request of more pages gets calls of its own, in which every tile reads the same pages:
# one page gather per trip instead of one copy per tile (31 of 32 copies redundant).
ENCODER_LONG_PAGES = 8
# Pages such a call reads per trip, along the key axis. Fewer trips amortize the per-trip
# query and state traffic; four pages of 32 tiles x 16 heads overflow LX.
ENCODER_SHARED_PAGES = 2


@dataclass(frozen=True)
class EncoderBodyShapes:
    """What the attention kernels of one body run, for a model of ``max_model_len``."""

    rows: int
    chunk_range: DynamicRange | None
    """Chunk counts of a call over short requests; None when it always runs one chunk."""
    shared_range: DynamicRange | None
    """Chunk counts of a long request's calls; None when no request on this body is long."""


def _chunk_range(max_chunks: int) -> DynamicRange | None:
    # With min == max the size is a constant, which fails to trace.
    if max_chunks <= 1:
        return None
    from torch_spyre._inductor import config as ts_config

    # No kernel branches on the chunk count, so it may drop below torch-spyre's floor.
    ts_config.min_reserved_dim_size = 1
    ts_config.max_buckets = max(ts_config.max_buckets, max_chunks)
    return {"min": 1, "max": max_chunks, "granularity": 1}


def encoder_body_shapes(max_model_len: int, rows: int) -> EncoderBodyShapes:
    max_pages = min(cdiv(max_model_len, ENCODER_TILE_ROWS), rows // ENCODER_TILE_ROWS)
    long = max_pages > ENCODER_LONG_PAGES
    return EncoderBodyShapes(
        rows,
        _chunk_range(min(max_pages, ENCODER_LONG_PAGES)),
        _chunk_range(cdiv(max_pages, ENCODER_SHARED_PAGES)) if long else None,
    )


@dataclass
class EncoderSlotGroup:
    """One block-slot call over up to ``ENCODER_SLOT_GROUP_TILES`` query tiles."""

    tile_ids: torch.Tensor
    """``[tiles]`` int32: the query tiles the call reads, and where its output tiles go."""
    chunk_page_ids: torch.Tensor
    """``[C, tiles, 1]`` int32, one page id per stick; ``[C, P, 1]`` when shared."""
    mask_by_chunk: torch.Tensor
    """``[C, 1, tiles, KV, rows, keys]``: rows 1, or the tile's query rows when causal."""
    shared: bool
    """Every tile reads the same ``ENCODER_SHARED_PAGES`` pages per chunk: one request's."""
    in_place: bool
    """Its tiles are a narrow body's, in order: it writes the output tiles directly."""


@dataclass
class EncoderAttnPlan:
    """One step's encoder attention, shared by every layer of the step."""

    layout: EncoderRows
    shapes: EncoderBodyShapes
    slot_groups: list[EncoderSlotGroup]
    """Empty on an inline body's step of one-tile requests, which reads only its own-page mask
    (``EncoderInlineStep``)."""


@dataclass
class EncoderCallTables:
    """One call's tables on the host (see ``EncoderSlotGroup``)."""

    tiles: list[int]
    ids: torch.Tensor
    """``[C, tiles]``, or ``[C, ENCODER_SHARED_PAGES]`` when shared."""
    mask: torch.Tensor
    """``[C, tiles, KV, rows, keys]``."""
    shared: bool


def _call_tables(entries, shared, n_tiles, num_kv_heads, queries_per_kv, causal, dtype):
    """``entries``: per tile ``(tile, first page, pages, tokens, index in its request)``; a filler
    tile has 0 pages. Tile j reads page c of its request in chunk c (shared: pages
    ``c * P ... c * P + P - 1`` of the call's one request), under a mask of its request's keys
    (causal: up to its own rows, repeated for each query head of a KV head). A chunk past
    its walk is -inf; a filler's first chunk is finfo.min, so its softmax stays finite."""
    rows_t = ENCODER_TILE_ROWS
    P = ENCODER_SHARED_PAGES if shared else 1
    tiles = [e[0] for e in entries]
    first, pages, length, index = (torch.tensor([e[i] for e in entries]) for i in range(1, 5))
    walk = torch.where(pages > 0, index + 1 if causal else pages, 0)
    num_chunks = max(1, cdiv(int(walk.max()), P))
    rel = torch.arange(num_chunks).view(-1, 1) * P + torch.arange(P).view(1, -1)
    if shared:
        f, n_pages = int(first[pages > 0][0]), int(pages[pages > 0][0])
        ids = torch.where(rel < n_pages, f + rel, f).to(torch.int32)
    else:
        ids = torch.where(rel < walk.view(1, -1), first.view(1, -1) + rel, 0).to(torch.int32)
    slot_page = rel.repeat_interleave(rows_t, dim=1)
    key_pos = slot_page * rows_t + torch.arange(rows_t).repeat(P).view(1, -1)
    live = slot_page.unsqueeze(1) < walk.view(1, -1, 1)
    attend = (live & (key_pos.unsqueeze(1) < length.view(1, -1, 1))).unsqueeze(2)
    if causal:
        query_rows = index.view(1, -1, 1, 1) * rows_t + torch.arange(rows_t).view(1, 1, -1, 1)
        attend = (attend & (key_pos.view(num_chunks, 1, 1, -1) <= query_rows)).repeat(
            1, 1, queries_per_kv, 1
        )
    mask = torch.where(attend, 0.0, float("-inf")).to(dtype)
    mask[0, walk == 0] = torch.finfo(dtype).min
    mask = mask.unsqueeze(2).expand(-1, -1, num_kv_heads, -1, -1).contiguous()
    return EncoderCallTables(tiles, ids, mask, shared)


def encoder_slot_tables(
    layout: EncoderRows,
    num_kv_heads: int,
    queries_per_kv: int,
    causal: bool,
    dtype: torch.dtype,
) -> list[EncoderCallTables]:
    """The step's block-slot calls on the host: each long request's tiles in calls of their
    own, then the short requests' tiles packed into calls. A call is filled up to
    ``ENCODER_SLOT_GROUP_TILES`` with the body's free tiles, then with the spare one, so a
    body of short requests keeps its tiles in order. The KV axis of a mask is materialized, as
    the decoder's: a broadcast window's layout cannot cross a trip."""
    rows_t = ENCODER_TILE_ROWS
    n_tiles = layout.rows // rows_t
    width = min(n_tiles, ENCODER_SLOT_GROUP_TILES)
    owned: set[int] = set()
    long_calls, short = [], []
    for start, n in zip(layout.starts, layout.query_lens):
        first, pages = start // rows_t, cdiv(n, rows_t)
        owned.update(range(first, first + pages))
        tiles = [(first + i, first, pages, n, i) for i in range(pages)]
        if pages > ENCODER_LONG_PAGES:
            long_calls += [tiles[lo : lo + width] for lo in range(0, pages, width)]
        else:
            short += tiles
    free = iter(b for b in range(n_tiles) if b not in owned)

    def filled(entries):
        return sorted(
            entries + [(next(free, n_tiles), 0, 0, 0, 0) for _ in range(width - len(entries))]
        )

    calls = [filled(c) for c in long_calls]
    shared = [True] * len(calls)
    for lo in range(0, len(short), width):
        calls.append(filled(short[lo : lo + width]))
        shared.append(False)
    return [
        _call_tables(c, sh, n_tiles, num_kv_heads, queries_per_kv, causal, dtype)
        for c, sh in zip(calls, shared)
    ]


def _upload_slot_tables(
    ids: torch.Tensor,
    mask: torch.Tensor,
    chunk_range: DynamicRange | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The decoder's batched-decode upload (``_mirror_batched_decode_indices``) at B = tiles."""
    num_chunks, n_tiles = ids.shape
    idx = ids.reshape(num_chunks, n_tiles, 1).contiguous()
    by_chunk = mask.reshape(num_chunks, 1, *mask.shape[1:])
    # CPU unit tests run this path too, and only a copy to Spyre takes a layout or `dynamic=`.
    if device.type != "spyre":
        return convert(idx, device), convert(by_chunk, device)
    if chunk_range is None:
        idx_layout = temporary_chunk_major_page_index_layout(num_chunks, n_tiles)
        return convert(idx, device, device_layout=idx_layout), convert(by_chunk, device)
    # Chunk axis outermost: the reservation holds chunk_range["max"] chunks and only this
    # step's leading ones are copied (torch-spyre#6026).
    dynamic = {0: chunk_range}
    idx_layout = temporary_chunk_major_page_index_layout(chunk_range["max"], n_tiles)
    mask_layout = row_outermost_layout((chunk_range["max"], *by_chunk.shape[1:]), mask.dtype)
    return (
        idx.to(device, dynamic=dynamic, device_layout=idx_layout),  # ty: ignore[no-matching-overload]
        by_chunk.to(device, dynamic=dynamic, device_layout=mask_layout),  # ty: ignore[no-matching-overload]
    )


def _upload_call(
    call: EncoderCallTables, shapes: EncoderBodyShapes, device: torch.device
) -> EncoderSlotGroup:
    chunk_range = shapes.shared_range if call.shared else shapes.chunk_range
    ids_dev, mask_dev = _upload_slot_tables(call.ids, call.mask, chunk_range, device)
    tiles = convert(torch.tensor(call.tiles, dtype=torch.int32), device)
    in_place = not call.shared and call.tiles == list(range(shapes.rows // ENCODER_TILE_ROWS))
    return EncoderSlotGroup(tiles, ids_dev, mask_dev, call.shared, in_place)


def encoder_request_lens(attn_metadata: SpyreAttentionMetadata) -> list[int]:
    """Every request's token count, in batch order, from ``query_start_loc``.

    ``query_start_loc``, not ``seq_lens``: query length *is* kv length here, and
    upstream's ``_dummy_run`` puts the whole padded token count in ``seq_lens``.
    """
    starts = attn_metadata.query_start_loc.cpu().tolist()
    num_tokens = attn_metadata.num_actual_tokens
    lens = [
        min(int(starts[i + 1]), num_tokens) - int(starts[i]) for i in range(attn_metadata.num_seqs)
    ]
    if any(n <= 0 for n in lens):
        raise RuntimeError(f"an encoder request has no token in this step: {lens}")
    return lens


def forced_encoder_lens(max_model_len: int, rows: int, *, kind: str = "work") -> list[int]:
    """Warmup's requests for a ``rows`` body, whole tiles each, so the layout is the packed
    body itself. ``work``: short requests at their most chunks and, where requests can be
    long, one long request filling the rest, so both kinds of call compile. ``short``: short
    requests only, at their most chunks. ``one_tile``: a request per tile. The last two reach
    an inline body's other block graphs (``inline_warmup_kinds``)."""
    if kind not in ("work", "short", "one_tile"):
        raise ValueError(f"unknown forced plan {kind!r}")
    rows_t = ENCODER_TILE_ROWS
    if kind == "one_tile":
        return [rows_t] * (rows // rows_t)
    longest = min(cdiv(max_model_len, rows_t) * rows_t, rows)
    short = ENCODER_LONG_PAGES * rows_t
    if kind == "short":
        longest = min(longest, short)
    elif longest > short:
        if rows - short <= short:
            short = rows_t
        return [short, min(longest, rows - short)]
    return [longest] * (rows // longest) + ([rows % longest] if rows % longest else [])


def inline_body(shapes: EncoderBodyShapes) -> bool:
    """Whether this body's tiles fit one call, so that a step without a long request is one
    in-place call and its block graph calls the kernel itself (``_inline_attention``). A step
    with a long request runs its calls behind the opaque op."""
    return shapes.rows // ENCODER_TILE_ROWS <= ENCODER_SLOT_GROUP_TILES


def inline_warmup_kinds(shapes: EncoderBodyShapes) -> tuple[str, ...]:
    """The forced plans warmup runs on this body beyond ``work``, one per further block graph
    (``EncoderInlineStep.mode``): short requests where ``work`` plans a long one, and a
    request per tile."""
    if not inline_body(shapes):
        return ()
    return ("short", "one_tile") if shapes.shared_range is not None else ("one_tile",)


@dataclass
class EncoderInlineStep:
    """The current step's mode and tables on an inline body, read by its block graph.

    One object per body for the life of the process, its tensors replaced every step, so the
    graph's guards see the same object and only tensor properties.
    """

    shapes: EncoderBodyShapes
    tile_ids: torch.Tensor
    """``[tiles]`` int32: the body's tiles in order."""
    empty_ids: torch.Tensor
    """``[0, tiles, 1]``: no chunk left to walk, for a step of one-tile requests."""
    empty_mask: torch.Tensor
    """``[0, 1, tiles, KV, rows, 64]``, the same."""
    mode: str = "walk"
    """Which block graph the step runs, one per mode. ``one_tile``: every request fits one
    tile; the graph attends each tile to its own page and the kernel walks nothing more
    (``empty_ids``). ``walk``: one in-place call walking every tile's pages. ``opaque``: a long
    request's calls, behind the opaque op."""
    chunk_page_ids: torch.Tensor | None = None
    """``[C, tiles, 1]`` over the body's chunk range, in ``walk``."""
    mask_by_chunk: torch.Tensor | None = None
    own_mask: torch.Tensor | None = None
    """``[tiles, 1, rows, 64]``: each tile's own page, in ``one_tile`` (``_own_page_mask``)."""


_inline_steps: dict[int, EncoderInlineStep] = {}


def _own_page_mask(
    layout: EncoderRows, queries_per_kv: int, causal: bool, dtype: torch.dtype
) -> torch.Tensor:
    """Each tile's own keys on a step of one-tile requests, broadcast over the KV heads:
    ``[tiles, 1, rows, 64]``, rows 1 or, when causal, the tile's query rows. A tile without a
    request attends its own pad keys, so its rows stay finite."""
    rows_t = ENCODER_TILE_ROWS
    lens = torch.full((layout.rows // rows_t,), rows_t)
    lens[torch.tensor(layout.starts) // rows_t] = torch.tensor(layout.query_lens)
    keys = torch.arange(rows_t)
    attend = (keys < lens.view(-1, 1)).view(-1, 1, 1, rows_t)
    if causal:
        attend = attend & (keys <= torch.arange(rows_t).repeat(queries_per_kv).view(-1, 1))
    return torch.where(attend, 0.0, float("-inf")).to(dtype)


def _inline_step(
    shapes: EncoderBodyShapes, mask_shape: tuple[int, ...], dtype: torch.dtype, device
) -> EncoderInlineStep:
    """The body's record, created on its first step and again only if its shapes or the
    kernel's mask shape (``[0, 1, tiles, KV, rows, 64]``) change."""
    step = _inline_steps.get(shapes.rows)
    if step is not None and step.shapes == shapes and tuple(step.empty_mask.shape) == mask_shape:
        return step
    n_tiles = shapes.rows // ENCODER_TILE_ROWS
    empty_ids = torch.zeros(0, n_tiles, 1, dtype=torch.int32)
    if device.type == "spyre":
        layout_0 = temporary_chunk_major_page_index_layout(0, n_tiles)
        empty_ids_dev = convert(empty_ids, device, device_layout=layout_0)
    else:
        empty_ids_dev = convert(empty_ids, device)
    # The block graph traces the kernel over the body's declared chunk range, as
    # _compile_with_dynamic_count does for a kernel of its own: size-obliviously.
    from torch.fx.experimental import _config as fx_config

    fx_config.backed_size_oblivious = True
    step = EncoderInlineStep(
        shapes=shapes,
        tile_ids=convert(torch.arange(n_tiles, dtype=torch.int32), device),
        empty_ids=empty_ids_dev,
        empty_mask=convert(torch.zeros(mask_shape, dtype=dtype), device),
    )
    _inline_steps[shapes.rows] = step
    return step


def _plan_inline_step(
    shapes: EncoderBodyShapes,
    layout: EncoderRows,
    num_kv_heads: int,
    queries_per_kv: int,
    causal: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> list[EncoderSlotGroup]:
    """A step on an inline body. One of one-tile requests uploads only its own-page mask. One
    without a long request is one in-place call, whose tables the block graph reads. One with
    a long request runs its calls behind the opaque op."""
    rows = queries_per_kv * ENCODER_TILE_ROWS if causal else 1
    n_tiles = shapes.rows // ENCODER_TILE_ROWS
    step = _inline_step(
        shapes, (0, 1, n_tiles, num_kv_heads, rows, ENCODER_TILE_ROWS), dtype, device
    )
    if all(n <= ENCODER_TILE_ROWS for n in layout.query_lens):
        step.mode = "one_tile"
        step.own_mask = convert(_own_page_mask(layout, queries_per_kv, causal, dtype), device)
        return []
    calls = encoder_slot_tables(layout, num_kv_heads, queries_per_kv, causal, dtype)
    groups = [_upload_call(call, shapes, device) for call in calls]
    if len(groups) == 1 and groups[0].in_place and not groups[0].shared:
        step.mode = "walk"
        step.chunk_page_ids, step.mask_by_chunk = groups[0].chunk_page_ids, groups[0].mask_by_chunk
    else:
        step.mode = "opaque"
    return groups


def plan_encoder_step(
    metadatas: Iterable[object],
    *,
    shapes: EncoderBodyShapes,
    device: torch.device,
    dtype: torch.dtype,
    forced_lens: list[int] | None = None,
) -> EncoderAttnPlan | None:
    """Give each encoder metadata object a plan with its own causality; return the last.

    Module-level and query-free so the runner calls it before the model runs: inside a traced
    region its D2H reads and H2D uploads would become graph nodes. Every group shares one
    layout; only the masks depend on causality.
    """
    plan = None
    by_causality: dict[bool, EncoderAttnPlan] = {}
    seen: set[int] = set()
    for md in metadatas:
        if id(md) in seen or not hasattr(md, "encoder_plan"):
            continue
        seen.add(id(md))
        encoder_md = cast(SpyreAttentionMetadata, md)
        causal = encoder_md.apply_causal_mask
        plan = by_causality.get(causal)
        if plan is None:
            lens = forced_lens if forced_lens is not None else encoder_request_lens(encoder_md)
            layout = EncoderRows.tiles(lens, shapes.rows)
            queries_per_kv = max(1, encoder_md.num_heads // max(1, encoder_md.num_kv_heads))
            kv_heads = encoder_md.num_kv_heads
            if inline_body(shapes):
                slot_groups = _plan_inline_step(
                    shapes, layout, kv_heads, queries_per_kv, causal, dtype, device
                )
            else:
                _inline_steps.pop(shapes.rows, None)
                calls = encoder_slot_tables(layout, kv_heads, queries_per_kv, causal, dtype)
                slot_groups = [_upload_call(call, shapes, device) for call in calls]
            plan = EncoderAttnPlan(layout, shapes, slot_groups)
            by_causality[causal] = plan
        encoder_md.encoder_plan = plan
    if len(by_causality) > 1 and inline_body(shapes):
        raise NotImplementedError(
            "an inline body's block graph reads one step's tables, so its encoder layers must "
            "share one causality"
        )
    return plan


@dataclass(frozen=True)
class EncoderBuffers:
    """A body's query tiles, K and V pages and output tiles, and the output of one
    block-slot call that is scattered into place. Shared by every layer: they run one after
    another on one stream.

    One tile more than the body: a gather selecting its whole source faults the device
    (torch-spyre#4033). Tiles are row-outermost and pages head-major, the KV cache's layout,
    so the kernel gathers whole tiles and pages.
    """

    q_tiles: torch.Tensor
    k_pages: torch.Tensor
    v_pages: torch.Tensor
    out_tiles: torch.Tensor
    group_out: torch.Tensor


_buffers: dict[tuple, EncoderBuffers] = {}


def encoder_buffers(
    shapes: EncoderBodyShapes,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> EncoderBuffers:
    key = (shapes.rows, num_heads, num_kv_heads, head_size, dtype, device)
    if key not in _buffers:
        rows_t = ENCODER_TILE_ROWS
        n_tiles = shapes.rows // rows_t + 1
        tile_shape = (n_tiles, num_heads * rows_t, head_size)
        page_shape = (n_tiles, num_kv_heads, rows_t, head_size)
        width = min(shapes.rows // rows_t, ENCODER_SLOT_GROUP_TILES)
        group_shape = (width + 1, num_heads * rows_t, head_size)
        spyre = device.type == "spyre"

        def alloc(shape, layout):
            return convert(torch.zeros(shape, dtype=dtype), device, device_layout=layout)

        def tiles(shape):
            return alloc(shape, row_outermost_layout(shape, dtype) if spyre else None)

        page_layout = (
            head_major_kv_layout(n_tiles * num_kv_heads, rows_t, head_size, dtype)
            if spyre
            else None
        )
        _buffers[key] = EncoderBuffers(
            q_tiles=tiles(tile_shape),
            k_pages=alloc(page_shape, page_layout),
            v_pages=alloc(page_shape, page_layout),
            out_tiles=tiles(tile_shape),
            group_out=tiles(group_shape),
        )
    return _buffers[key]


class SpyreEncoderAttentionImpl(SpyreAttentionImpl):
    """Encoder self-attention (no KV cache): ``forward`` is reached with the query tiles
    ``[heads * 64, D]``, the K/V pages and the output tiles, and runs block slots over them."""

    keeps_kv_cache: ClassVar[bool] = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Upstream checks supports_sink() on CUDA/ROCm only, and these kernels never read
        # the sinks (openai_privacy_filter passes them), so this is the only guard.
        if self._sinks_source is not None:
            raise NotImplementedError("Spyre encoder attention does not support attention sinks")
        # get_current_vllm_config() only works at construction time; forward() runs
        # through a custom-op boundary that loses the context.
        config = get_current_vllm_config()
        max_model_len = int(config.model_config.max_model_len)
        self._shapes = {
            rows: encoder_body_shapes(max_model_len, rows) for rows in encoder_bodies(config)
        }
        self._buffers: dict[int, EncoderBuffers] = {}

    def record_graphs(self, *args, **kwargs) -> int:
        """Nothing to page: warmup traces the kernel through its forced plans."""
        return 0

    def staging_buffers(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Every body's tiles and pages, allocated before anything is traced
        (``allocate_staging_buffers``): the traced forward reads them, and an allocation inside
        it would be one of the block graph's guards."""
        if not self._shapes:
            raise RuntimeError("encoder attention has no body: compile_sizes is empty")
        for rows, shapes in self._shapes.items():
            self._buffers[rows] = encoder_buffers(
                shapes, self.num_heads, self.num_kv_heads, self.head_size, self.model_dtype, device
            )
        last = self._buffers[max(self._buffers)]
        return last.q_tiles, last.out_tiles

    def buffers_for(self, rows: int) -> EncoderBuffers:
        if rows not in self._buffers:
            raise RuntimeError(
                f"a {rows}-row encoder step is not a declared body {sorted(self._shapes)}"
            )
        return self._buffers[rows]

    def forward(  # ty: ignore[invalid-method-override]
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: SpyrePagedKVCache,
        attn_metadata: SpyreAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, kv_cache, output_scale, output_block_scale
        if attn_metadata is None:
            return output
        plan = attn_metadata.encoder_plan
        if plan is None:
            raise RuntimeError(
                "encoder attention ran without a plan; the encoder model state builds one per step"
            )
        self._run_slots(plan, self._buffers[plan.layout.rows], query, key, value, output)
        return output

    def _run_slots(
        self,
        plan: EncoderAttnPlan,
        buffers: EncoderBuffers,
        q_tiles: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        out_tiles: torch.Tensor,
    ) -> None:
        for group in plan.slot_groups:
            n_tiles = group.tile_ids.shape[0]
            # A call over a narrow body's tiles in order writes them in place; any other call
            # writes its own rows, scattered into place as grouped decode does.
            out = out_tiles if group.in_place else buffers.group_out
            _run_with_capped_cores(
                n_tiles * self.num_kv_heads,
                _batched_decode_compiled,
                query=q_tiles,
                rep_row_ids=group.tile_ids,
                k_pages=k_pages,
                v_pages=v_pages,
                chunk_page_ids=group.chunk_page_ids,
                mask_by_chunk=group.mask_by_chunk,
                chunk_range=plan.shapes.shared_range if group.shared else plan.shapes.chunk_range,
                scale=self.scale,
                num_seqs=n_tiles,
                blocks_per_chunk=1,
                num_kv_heads=self.num_kv_heads,
                num_queries_per_kv=self.num_queries_per_kv * ENCODER_TILE_ROWS,
                block_size=ENCODER_TILE_ROWS,
                head_size=self.head_size,
                logits_soft_cap=self.logits_soft_cap,
                out=out,
                v_scale=None,
                sinks=None,
                slot_onehot=None,
                shared_pages=ENCODER_SHARED_PAGES if group.shared else 0,
            )
            if not group.in_place:
                _scatter_rows_compiled(out_tiles, group.tile_ids, out)


class SpyreEncoderAttentionBackend(SpyreAttentionBackend):
    """Encoder-only (no KV cache) variant of the Spyre backend."""

    # These layers have no KV cache, but vLLM still hands encoder-only specs a
    # zero-filled slot mapping, so upstream must skip `unified_kv_cache_update` entirely.
    forward_includes_kv_cache_update: bool = True

    @staticmethod
    def get_impl_cls() -> type[SpyreEncoderAttentionImpl]:
        return SpyreEncoderAttentionImpl


def _to_tiles_and_pages(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_tiles: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
) -> None:
    """Write this layer's Q as query tiles ``[heads * 64, D]`` and its K/V as head-major pages
    ``[KV, 64, D]``. Inside a block graph Inductor folds these into the projections' output."""
    rows_t = ENCODER_TILE_ROWS
    n = query.shape[0] // rows_t
    q_tiles[:n] = (
        query.view(n, rows_t, num_heads, head_size)
        .transpose(1, 2)
        .reshape(n, num_heads * rows_t, head_size)
    )
    k_pages[:n] = key.view(n, rows_t, num_kv_heads, head_size).transpose(1, 2)
    v_pages[:n] = value.view(n, rows_t, num_kv_heads, head_size).transpose(1, 2)


def _from_tiles(out_tiles: torch.Tensor, rows: int, num_heads: int, head_size: int) -> torch.Tensor:
    n = rows // ENCODER_TILE_ROWS
    return (
        out_tiles[:n]
        .view(n, num_heads, ENCODER_TILE_ROWS, head_size)
        .transpose(1, 2)
        .reshape(rows, num_heads * head_size)
    )


# Compiled so an eager forward runs them as graphs too; inside a traced block they inline.
_to_tiles_and_pages_compiled = torch.compile(_to_tiles_and_pages, dynamic=False)
_from_tiles_compiled = torch.compile(_from_tiles, dynamic=False)


def _own_page_state(
    q_tiles, k_pages, v_pages, own_mask, scale, logits_soft_cap, n, kv_heads, rows_q, dim
):
    """Each tile attended to its own page: (max, sum, weighted output) in the kernel's per-slot
    shapes ``[1, n, KV, rows_q, .]``, where ``rows_q`` is the tile's query rows of a KV head."""
    scores = torch.matmul(q_tiles.view(n, kv_heads, rows_q, dim), k_pages.transpose(-2, -1)) * scale
    if logits_soft_cap > 0.0:
        scores = torch.tanh(scores / logits_soft_cap) * logits_soft_cap
    scores = scores + own_mask
    m = torch.amax(scores, dim=-1, keepdim=True)
    p = torch.exp(scores - m)
    return (
        m.reshape(1, n, kv_heads, rows_q, 1),
        p.sum(dim=-1, keepdim=True).reshape(1, n, kv_heads, rows_q, 1),
        torch.matmul(p, v_pages).reshape(1, n, kv_heads, rows_q, dim),
    )


def _inline_attention(
    *,
    query,
    key,
    value,
    tile_ids,
    chunk_page_ids,
    mask_by_chunk,
    chunk_range,
    own_mask,
    scale,
    logits_soft_cap,
    num_heads,
    num_kv_heads,
    head_size,
):
    """Block slots as part of the block graph: the body's tiles in one in-place call.

    With ``own_mask`` (every request one tile) each tile's own page is attended here and the
    kernel continues from that state over ``chunk_page_ids``, which then holds no chunk, so it
    runs no loop. Otherwise the kernel walks every tile's pages over the chunk range.
    """
    rows = query.shape[0]
    rows_t = ENCODER_TILE_ROWS
    n = rows // rows_t
    rows_q = num_heads // num_kv_heads * rows_t
    q_tiles = (
        query.view(n, rows_t, num_heads, head_size)
        .transpose(1, 2)
        .reshape(n, num_heads * rows_t, head_size)
    )
    k_pages = key.view(n, rows_t, num_kv_heads, head_size).transpose(1, 2)
    v_pages = value.view(n, rows_t, num_kv_heads, head_size).transpose(1, 2)
    init_state = None
    if own_mask is not None:
        init_state = _own_page_state(
            q_tiles,
            k_pages,
            v_pages,
            own_mask,
            scale,
            logits_soft_cap,
            n,
            num_kv_heads,
            rows_q,
            head_size,
        )
    out = batched_decode(
        query=q_tiles,
        rep_row_ids=tile_ids,
        k_pages=k_pages,
        v_pages=v_pages,
        chunk_page_ids=chunk_page_ids,
        mask_by_chunk=mask_by_chunk,
        chunk_range=chunk_range,
        scale=scale,
        num_seqs=n,
        blocks_per_chunk=1,
        num_kv_heads=num_kv_heads,
        num_queries_per_kv=rows_q,
        block_size=rows_t,
        head_size=head_size,
        logits_soft_cap=logits_soft_cap,
        out=None,
        v_scale=None,
        sinks=None,
        init_state=init_state,
    )
    return _from_tiles(out, rows, num_heads, head_size)


# An eager forward runs it as its own graph; a traced block calls it raw, so it inlines.
_inline_attention_compiled = _compile_with_dynamic_count(_inline_attention, "chunk_range")


def _run_inline(step: EncoderInlineStep, impl, query, key, value, heads, kv_heads, dim):
    if step.mode == "one_tile":
        tables = dict(
            chunk_page_ids=step.empty_ids,
            mask_by_chunk=step.empty_mask,
            chunk_range=None,
            own_mask=step.own_mask,
        )
    else:
        tables = dict(
            chunk_page_ids=step.chunk_page_ids,
            mask_by_chunk=step.mask_by_chunk,
            chunk_range=step.shapes.chunk_range,
            own_mask=None,
        )
    fn = _inline_attention if torch.compiler.is_compiling() else _inline_attention_compiled
    return fn(
        query=query,
        key=key,
        value=value,
        tile_ids=step.tile_ids,
        scale=impl.scale,
        logits_soft_cap=impl.logits_soft_cap,
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_size=dim,
        **tables,
    )


def _spyre_encoder_attention_forward(
    self: Attention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output_shape: torch.Size | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Tiles and pages, the opaque op, tiles back to rows; on an inline body
    (``inline_body``), unless the step holds a long request, the kernel itself, inside the
    block graph.

    Only the plan differs between steps, so one block graph per mode serves every batch: the
    opaque op, the inline walk, and a step of one-tile requests, which attends each tile to its
    own page and walks nothing more (``EncoderInlineStep.mode``).
    """
    if output_dtype not in (None, query.dtype) or output_shape is not None:
        raise NotImplementedError("Spyre encoder attention returns its query's shape and dtype")
    impl = cast(SpyreEncoderAttentionImpl, self.impl)
    heads, kv_heads, dim = self.num_heads, self.num_kv_heads, self.head_size
    rows = query.shape[0]
    step = _inline_steps.get(rows)
    if step is not None and step.mode != "opaque":
        return _run_inline(
            step,
            impl,
            query.view(rows, heads, dim),
            key.view(rows, kv_heads, dim),
            value.view(rows, kv_heads, dim),
            heads,
            kv_heads,
            dim,
        )
    bufs = impl.buffers_for(rows)
    query = query.view(rows, heads, dim)
    key = key.view(rows, kv_heads, dim)
    value = value.view(rows, kv_heads, dim)
    _to_tiles_and_pages_compiled(
        query, key, value, bufs.q_tiles, bufs.k_pages, bufs.v_pages, heads, kv_heads, dim
    )
    torch.ops.vllm.unified_attention_with_output(
        bufs.q_tiles,  # ty: ignore[invalid-argument-type]
        bufs.k_pages,  # ty: ignore[invalid-argument-type]
        bufs.v_pages,  # ty: ignore[invalid-argument-type]
        bufs.out_tiles,  # ty: ignore[invalid-argument-type]
        _encode_layer_name(self.layer_name),  # ty: ignore[invalid-argument-type]
    )
    return _from_tiles_compiled(bufs.out_tiles, rows, heads, dim)


def _refusal(layer: Attention) -> str | None:
    if not isinstance(layer.impl, SpyreEncoderAttentionImpl):
        return f"impl is {type(layer.impl).__name__}, not the Spyre encoder impl"
    if layer.head_size != layer.head_size_v:
        return f"head_size {layer.head_size} != head_size_v {layer.head_size_v}"
    if layer.head_size % ENCODER_TILE_ROWS:
        return (
            f"head_size {layer.head_size} is not a whole stick; the platform pads pooling "
            "models' heads to 64"
        )
    if layer.num_heads % layer.num_kv_heads:
        return f"{layer.num_heads} query heads do not divide over {layer.num_kv_heads} KV heads"
    return None


def install_encoder(layers: Iterable[Attention]) -> None:
    """Bind the encoder forward onto every encoder layer."""
    encoder = [
        layer
        for layer in layers
        if layer.attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY)
    ]
    for layer in encoder:
        refusal = _refusal(layer)
        if refusal is not None:
            raise NotImplementedError(
                f"Spyre encoder attention cannot run {layer.layer_name}: {refusal}"
            )
        layer.forward = types.MethodType(  # ty: ignore[invalid-assignment]
            _spyre_encoder_attention_forward, layer
        )
    if encoder:
        logger.info("Encoder attention runs on block slots for %d layers.", len(encoder))

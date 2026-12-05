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

every request runs on the decoder's ``batched_decode_kernel``, unchanged: one block slot per
query tile, the tile's 64 rows on the query-head axis (``num_queries_per_kv``), chunk c reading
page c of the tile's request, the chunk count a declared range up to the longest request's
pages. A body wider than ``ENCODER_SLOT_GROUP_TILES`` tiles runs them in groups.

The kernel does not depend on the batch, so a body compiles one block graph and one attention
kernel for every mix of requests. Its tables are built on the host before the forward
(``plan_encoder_step``), uploaded once and shared by every layer.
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
    _run_with_capped_cores,
    _scatter_rows_compiled,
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

# Query tiles per block-slot call, one per core. A wider body runs its tiles in groups of
# this many: a call over all 128 tiles of an 8192-row body is 11x slower than four of 32.
ENCODER_SLOT_GROUP_TILES = 32


@dataclass(frozen=True)
class EncoderBodyShapes:
    """What the attention kernels of one body run, for a model of ``max_model_len``."""

    rows: int
    chunk_range: DynamicRange | None
    """Block-slot chunk counts; None when a step always runs one chunk."""

    @property
    def grouped(self) -> bool:
        return self.rows // ENCODER_TILE_ROWS > ENCODER_SLOT_GROUP_TILES


def encoder_body_shapes(max_model_len: int, rows: int) -> EncoderBodyShapes:
    max_chunks = min(cdiv(max_model_len, ENCODER_TILE_ROWS), rows // ENCODER_TILE_ROWS)
    chunk_range: DynamicRange | None = None
    # With min == max the size is a constant, which fails to trace.
    if max_chunks > 1:
        from torch_spyre._inductor import config as ts_config

        # No kernel branches on the chunk count, so it may drop below torch-spyre's floor.
        ts_config.min_reserved_dim_size = 1
        ts_config.max_buckets = max(ts_config.max_buckets, max_chunks)
        chunk_range = {"min": 1, "max": max_chunks, "granularity": 1}
    return EncoderBodyShapes(rows, chunk_range)


@dataclass
class EncoderSlotGroup:
    """One block-slot call over up to ``ENCODER_SLOT_GROUP_TILES`` consecutive query tiles."""

    tile_ids: torch.Tensor
    """``[tiles]`` int32: the tiles it gathers and, on a wide body, scatters its output to."""
    chunk_page_ids: torch.Tensor
    """``[C, tiles, 1]`` int32, one page id per stick."""
    mask_by_chunk: torch.Tensor
    """``[C, 1, tiles, KV, rows, 64]``: rows 1, or the tile's query rows when causal."""


@dataclass
class EncoderAttnPlan:
    """One step's encoder attention, shared by every layer of the step."""

    layout: EncoderRows
    shapes: EncoderBodyShapes
    slot_groups: list[EncoderSlotGroup]
    """Only groups holding a request; one group of every tile on a narrow body."""


def encoder_slot_tables(
    layout: EncoderRows,
    num_kv_heads: int,
    queries_per_kv: int,
    causal: bool,
    dtype: torch.dtype,
) -> list[tuple[list[int], torch.Tensor, torch.Tensor]]:
    """Per group of query tiles holding a request: its tile ids, page ids ``[C, tiles]`` and
    additive masks ``[C, tiles, KV, rows, 64]``, on the host.

    Tile b, the i-th of a request of n tokens, reads the request's page c in chunk c, for every
    page (causal: pages 0..i, with a per-row mask, repeated for each query head of a KV head).
    Its other chunks read page 0 under -inf. A tile no request owns reads page 0 under
    finfo.min, so its softmax stays finite; its output is never read. The KV axis is
    materialized, as the decoder's: a broadcast window's layout cannot cross a trip.
    """
    rows_t = ENCODER_TILE_ROWS
    n_tiles = layout.rows // rows_t
    first = [0] * n_tiles
    walk = [0] * n_tiles
    length = [0] * n_tiles
    index = [0] * n_tiles
    for start, n in zip(layout.starts, layout.query_lens):
        pages = cdiv(n, rows_t)
        for i in range(pages):
            b = start // rows_t + i
            first[b], walk[b], length[b], index[b] = (
                start // rows_t,
                i + 1 if causal else pages,
                n,
                i,
            )
    width = min(n_tiles, ENCODER_SLOT_GROUP_TILES)
    groups = []
    for lo in range(0, n_tiles, width):
        own = slice(lo, lo + width)
        num_chunks = max(walk[own])
        if num_chunks == 0:
            continue
        chunk = torch.arange(num_chunks).view(-1, 1)
        live = chunk < torch.tensor(walk[own]).view(1, -1)
        ids = torch.where(live, torch.tensor(first[own]).view(1, -1) + chunk, 0).to(torch.int32)
        keys = (chunk * rows_t).view(-1, 1, 1) + torch.arange(rows_t).view(1, 1, -1)
        attend = live.unsqueeze(-1) & (keys < torch.tensor(length[own]).view(1, -1, 1))
        attend = attend.unsqueeze(2)
        if causal:
            query_rows = torch.tensor(index[own]).view(1, -1, 1, 1) * rows_t + torch.arange(
                rows_t
            ).view(1, 1, -1, 1)
            attend = (attend & (keys.unsqueeze(2) <= query_rows)).repeat(1, 1, queries_per_kv, 1)
        mask = torch.where(attend, 0.0, float("-inf")).to(dtype)
        mask[0, torch.tensor([w == 0 for w in walk[own]])] = torch.finfo(dtype).min
        mask = mask.unsqueeze(2).expand(-1, -1, num_kv_heads, -1, -1).contiguous()
        groups.append((list(range(lo, lo + width)), ids, mask))
    return groups


def _upload_slot_tables(
    ids: torch.Tensor,
    mask: torch.Tensor,
    chunk_range: DynamicRange | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The decoder's batched-decode upload (``_mirror_batched_decode_indices``) at B = tiles."""
    num_chunks, n_tiles = ids.shape
    idx = ids.reshape(num_chunks, n_tiles, 1).contiguous()
    by_chunk = mask.reshape(num_chunks, 1, n_tiles, *mask.shape[2:])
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


def forced_encoder_lens(max_model_len: int, rows: int) -> list[int]:
    """Warmup's requests for a ``rows`` body, whole tiles each, so the layout is the packed
    body itself and block slots run their most chunks."""
    longest = min(cdiv(max_model_len, ENCODER_TILE_ROWS) * ENCODER_TILE_ROWS, rows)
    return [longest] * (rows // longest) + ([rows % longest] if rows % longest else [])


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
            slot_groups = []
            for tiles, ids, mask in encoder_slot_tables(
                layout, encoder_md.num_kv_heads, queries_per_kv, causal, dtype
            ):
                ids_dev, mask_dev = _upload_slot_tables(ids, mask, shapes.chunk_range, device)
                tile_ids = convert(torch.tensor(tiles, dtype=torch.int32), device)
                slot_groups.append(EncoderSlotGroup(tile_ids, ids_dev, mask_dev))
            plan = EncoderAttnPlan(layout, shapes, slot_groups)
            by_causality[causal] = plan
        encoder_md.encoder_plan = plan
    return plan


@dataclass(frozen=True)
class EncoderBuffers:
    """A body's query tiles, K and V pages and output tiles; and on a wide body the output
    rows of one block-slot group. Shared by every layer: they run one after another on one
    stream.

    One tile more than the body: a gather selecting its whole source faults the device
    (torch-spyre#4033). Tiles are row-outermost and pages head-major, the KV cache's layout,
    so the kernel gathers whole tiles and pages.
    """

    q_tiles: torch.Tensor
    k_pages: torch.Tensor
    v_pages: torch.Tensor
    out_tiles: torch.Tensor
    group_out: torch.Tensor | None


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
        group_shape = (ENCODER_SLOT_GROUP_TILES + 1, num_heads * rows_t, head_size)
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
            group_out=tiles(group_shape) if shapes.grouped else None,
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
        grouped = plan.shapes.grouped
        for group in plan.slot_groups:
            n_tiles = group.tile_ids.shape[0]
            # A narrow body's one group writes the output tiles in place; a wide body's groups
            # write their own rows, scattered into place as grouped decode does.
            out = buffers.group_out if grouped else out_tiles
            assert out is not None
            _run_with_capped_cores(
                n_tiles * self.num_kv_heads,
                _batched_decode_compiled,
                query=q_tiles,
                rep_row_ids=group.tile_ids,
                k_pages=k_pages,
                v_pages=v_pages,
                chunk_page_ids=group.chunk_page_ids,
                mask_by_chunk=group.mask_by_chunk,
                chunk_range=plan.shapes.chunk_range,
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
            )
            if grouped:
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


def _spyre_encoder_attention_forward(
    self: Attention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output_shape: torch.Size | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Tiles and pages, the opaque op, tiles back to rows.

    Every step runs the same graph; only the plan the op reads differs, so one block graph per
    body serves every batch.
    """
    if output_dtype not in (None, query.dtype) or output_shape is not None:
        raise NotImplementedError("Spyre encoder attention returns its query's shape and dtype")
    impl = cast(SpyreEncoderAttentionImpl, self.impl)
    heads, kv_heads, dim = self.num_heads, self.num_kv_heads, self.head_size
    rows = query.shape[0]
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

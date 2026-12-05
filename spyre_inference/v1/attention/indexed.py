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

"""Paged attention under an indexer's top-k selection (DSA, QSA).

Upstream runs these sparse attentions as a top-k index list feeding a sparse kernel.
Here the selection is an additive mask on the unchanged paged walk, the "masked MHA"
form: no page is skipped, so nothing is saved, but the head-major kernels, buckets and
warmup recorder serve the layer as they are.

- The block graph writes the indexer's per-token inputs (queries, head weights) to
  ``IndexStaging`` buffers, constant-shaped so no kernel guards on the step's token
  count. ``attn_layer`` passes them to the opaque attention as ``extra_inputs``, which
  orders those writes before the read.
- ``SpyreIndexedAttentionImpl`` turns them into each sequence's mask stack
  (``index_mask``) before the dense kernel runs. A walk that cannot hold more than the
  selection keeps everything, so it is the dense model and skips the mask.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import torch

from spyre_inference.custom_ops.utils import convert, row_outermost_layout
from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionImpl

if TYPE_CHECKING:
    from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionMetadata
    from spyre_inference.v1.attention.spyre_attn_bucketer import DynamicRange


class IndexStaging:
    """Constant-shaped device buffers the block graph writes a step's index inputs to.

    One set serves every layer of a shape: each layer writes them and its attention
    reads them before the next layer runs. Rows are absolute token rows, as in the
    query staging, and outermost, as the kernels gather them by row.
    """

    def __init__(self, shapes: tuple[tuple[int, ...], ...], dtype: torch.dtype):
        self.shapes = shapes
        self.dtype = dtype
        self._buffers: tuple[torch.Tensor, ...] | None = None

    @staticmethod
    @cache
    def shared(shapes: tuple[tuple[int, ...], ...], dtype: torch.dtype) -> IndexStaging:
        return IndexStaging(shapes, dtype)

    def buffers(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        if self._buffers is None:
            self._buffers = tuple(
                convert(
                    torch.zeros(shape, dtype=self.dtype),
                    device,
                    device_layout=(
                        row_outermost_layout(shape, self.dtype) if device.type == "spyre" else None
                    ),
                )
                for shape in self.shapes
            )
        return self._buffers


class SpyreIndexedAttentionImpl(SpyreAttentionImpl):
    """Head-major paged attention with each sequence's mask from ``index_mask``.

    Subclasses implement ``index_mask``. ``dense_up_to`` is the longest KV length the
    selection keeps whole; a walk no longer than it runs unmasked, and so may batched
    decode, which builds its mask on the host.
    """

    def __init__(
        self,
        *args,
        dense_up_to: int,
        index_staging: IndexStaging | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.kv_cache_fp8:
            raise NotImplementedError(f"{type(self).__name__} does not support an fp8 KV cache.")
        self.dense_up_to = dense_up_to
        self.index_staging = index_staging
        self._call: tuple[SpyreAttentionMetadata, tuple[torch.Tensor, ...] | None] | None = None
        self._recording = False

    def index_mask(
        self,
        attn_metadata: SpyreAttentionMetadata,
        index_inputs: tuple[torch.Tensor, ...] | None,
        row_table: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        index_table: torch.Tensor,
        mask_stack: torch.Tensor,
        num_blocks: int,
        page_range: DynamicRange | None,
    ) -> torch.Tensor:
        """The sequence's mask stack with everything the indexer drops masked."""
        raise NotImplementedError

    def _walk_is_dense(self, num_blocks: int, page_range: DynamicRange | None) -> bool:
        if self._recording:
            # Warmup traces the mask kernel too: a declared page count serves every walk,
            # a padded one only its own bucket.
            return page_range is None and num_blocks * self.block_size <= self.dense_up_to
        return num_blocks * self.block_size <= self.dense_up_to

    def _decode_is_dense(self, attn_metadata: SpyreAttentionMetadata) -> bool:
        num_decodes = attn_metadata.num_decode_seqs
        if not num_decodes:
            return True
        return int(attn_metadata.seq_lens[:num_decodes].max()) <= self.dense_up_to

    def _batched_decode_preconditions_met(self, attn_metadata, kv_pages) -> bool:
        return self._decode_is_dense(attn_metadata) and super()._batched_decode_preconditions_met(
            attn_metadata, kv_pages
        )

    def _grouped_decode_preconditions_met(self, attn_metadata, kv_pages) -> bool:
        return self._decode_is_dense(attn_metadata) and super()._grouped_decode_preconditions_met(
            attn_metadata, kv_pages
        )

    def record_graphs(self, layer, kv_cache, builder, **kwargs) -> int:
        self._recording = True
        try:
            return super().record_graphs(layer, kv_cache, builder, **kwargs)
        finally:
            self._recording = False

    def staging_buffers(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        # Allocated with the query staging, before any trace (see allocate_staging_buffers).
        if self.index_staging is not None:
            self.index_staging.buffers(device)
        return super().staging_buffers(device)

    def forward(  # ty: ignore[invalid-method-override]
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
        extra_inputs: list[torch.Tensor] | None = None,
    ):
        if attn_metadata is None:
            return output
        index_inputs = None
        if self.index_staging is not None:
            # Warmup's recorder calls without them; the staging buffers stand in.
            index_inputs = (
                tuple(extra_inputs)
                if extra_inputs
                else self.index_staging.buffers(kv_cache[0].device)
            )
        self._call = (attn_metadata, index_inputs)
        try:
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
        finally:
            self._call = None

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
        assert self._call is not None, "the per-sequence walk ran outside forward()"
        if not self._walk_is_dense(num_blocks, page_range):
            attn_metadata, index_inputs = self._call
            mask_stack = self.index_mask(
                attn_metadata,
                index_inputs,
                row_table,
                k_pages,
                v_pages,
                index_table,
                mask_stack,
                num_blocks,
                page_range,
            )
        return super()._run_page_attn(
            query,
            row_table,
            k_pages,
            v_pages,
            index_table,
            mask_stack,
            num_blocks,
            page_range,
            padded_query_len,
            out,
        )

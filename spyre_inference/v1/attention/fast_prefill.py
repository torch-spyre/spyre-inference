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

"""KV-sharing fast prefill (YOCO) on Spyre.

The card has no int64 gather, so the builder works out the logits rows and their
positions on the host. Upstream keys attention groups by backend class, so the shared
layers get groups of their own; on a step without prefill they share the base group's
build through ``reuse_metadata_across_groups``.
"""

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.v1.attention.backend import (
    AttentionBackend,
    CommonAttentionMetadata,
    subclass_attention_backend,
)
from vllm.v1.attention.backends.utils import make_kv_sharing_fast_prefill_common_attn_metadata
from vllm.v1.worker.gpu import attn_utils as upstream_attn_utils


@dataclass(frozen=True)
class FastPrefillRows:
    """The token rows a fast prefill step's cross-decoder runs on, all on the host."""

    # Padded to the body bucket by repeating the last row.
    indices: torch.Tensor
    positions: torch.Tensor
    num_rows: int
    # Unpadded.
    num_tokens: int

    @property
    def logits_indices(self) -> torch.Tensor:
        return self.indices[: self.num_rows]


def fast_prefill_rows(metadata: CommonAttentionMetadata) -> FastPrefillRows | None:
    """The rows for this step, or None when it runs the cross-decoder on every token."""
    # Mirrors make_kv_sharing_fast_prefill_common_attn_metadata's own early returns.
    if (
        metadata.max_query_len == 1
        or metadata.logits_indices_padded is None
        or metadata.num_logits_indices is None
    ):
        return None
    indices = metadata.logits_indices_padded.cpu().to(torch.int64)
    query_start_loc = metadata.query_start_loc_cpu[: metadata.num_reqs + 1].to(torch.int64)
    seq_lens = metadata.seq_lens.cpu()[: metadata.num_reqs].to(torch.int64)
    # A request's scheduled tokens end at position seq_len - 1, at row query_start_loc[r + 1] - 1.
    request = torch.bucketize(indices, query_start_loc[1:], right=True)
    positions = seq_lens[request] - query_start_loc[request + 1] + indices
    return FastPrefillRows(
        indices=indices,
        positions=positions,
        num_rows=metadata.num_logits_indices,
        num_tokens=metadata.num_actual_tokens,
    )


def logits_rows() -> FastPrefillRows | None:
    """The rows the step's fast prefill layers run on, from its forward context."""
    if not is_forward_context_available():
        return None
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return None
    for metadata in attn_metadata.values():
        rows = getattr(metadata, "fast_prefill_rows", None)
        if rows is not None:
            return rows
    return None


def create_spyre_fast_prefill_backend(
    prefix: str, underlying_attn_backend: type[AttentionBackend]
) -> type[AttentionBackend]:
    """Upstream's ``create_fast_prefill_custom_backend`` for the Spyre builder."""
    underlying_builder = underlying_attn_backend.get_builder_cls()

    class SpyreFastPrefillAttentionBuilder(underlying_builder):
        spyre_underlying_builder = underlying_builder

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False, **kwargs):
            rows = fast_prefill_rows(common_attn_metadata)
            if rows is None:
                return super().build(common_prefix_len, common_attn_metadata, fast_build, **kwargs)
            reduced = make_kv_sharing_fast_prefill_common_attn_metadata(common_attn_metadata)
            # Unwrapped, so the reduced build is never shared with the base group.
            build = getattr(underlying_builder.build, "__wrapped__", underlying_builder.build)
            metadata = build(self, common_prefix_len, reduced, fast_build, **kwargs)
            metadata.fast_prefill_rows = rows
            return metadata

    return subclass_attention_backend(
        name_prefix=prefix,
        attention_backend_cls=underlying_attn_backend,
        builder_cls=SpyreFastPrefillAttentionBuilder,
    )


@contextlib.contextmanager
def spyre_fast_prefill_backends() -> Iterator[None]:
    """Have upstream's init_attn_backend wrap fast prefill layers with the Spyre builder."""
    original = upstream_attn_utils.create_fast_prefill_custom_backend
    upstream_attn_utils.create_fast_prefill_custom_backend = (  # ty: ignore[invalid-assignment]
        create_spyre_fast_prefill_backend
    )
    try:
        yield
    finally:
        upstream_attn_utils.create_fast_prefill_custom_backend = original

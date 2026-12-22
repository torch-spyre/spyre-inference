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
layers get groups of their own; on a step without prefill they reuse the base build.
"""

import contextlib
import dataclasses
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
from vllm.v1.attention.backend import (
    AttentionBackend,
    CommonAttentionMetadata,
    subclass_attention_backend,
)
from vllm.v1.attention.backends.utils import make_kv_sharing_fast_prefill_common_attn_metadata
from vllm.v1.worker.gpu import attn_utils as upstream_attn_utils
from vllm.v1.worker.utils import AttentionGroup

# A base builder's metadata serves a fast prefill builder only if these agree.
_PAIRING_ATTRS = (
    "sliding_window",
    "num_heads",
    "num_kv_heads",
    "head_size",
    "block_size",
    "causal_override",
)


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


@dataclass
class _LastBuild:
    common: CommonAttentionMetadata
    args: tuple[Any, ...]
    metadata: Any


def _same_step(a: CommonAttentionMetadata, b: CommonAttentionMetadata) -> bool:
    # Upstream hands each group a copy whose block table is remapped to its kernel block size.
    if a is b:
        return True
    for field in dataclasses.fields(a):
        # Private fields are caches a build may fill in, derived from the rest.
        if field.name.startswith("_"):
            continue
        x, y = getattr(a, field.name), getattr(b, field.name)
        if x is y:
            continue
        if field.name == "block_table_tensor":
            if x.shape == y.shape and torch.equal(x, y):
                continue
            return False
        if not (isinstance(x, (bool, int, float, str)) and type(x) is type(y) and x == y):
            return False
    return True


def _remember_builds(builder: Any) -> None:
    if "spyre_last_build" in vars(builder):
        return
    build = builder.build
    builder.spyre_last_build = None

    def remembering_build(common_prefix_len, common_attn_metadata, fast_build=False, **kwargs):
        metadata = build(common_prefix_len, common_attn_metadata, fast_build, **kwargs)
        builder.spyre_last_build = _LastBuild(
            common_attn_metadata, (common_prefix_len, fast_build, kwargs), metadata
        )
        return metadata

    builder.build = remembering_build


def create_spyre_fast_prefill_backend(
    prefix: str, underlying_attn_backend: type[AttentionBackend]
) -> type[AttentionBackend]:
    """Upstream's ``create_fast_prefill_custom_backend`` for the Spyre builder."""
    underlying_builder = underlying_attn_backend.get_builder_cls()

    class SpyreFastPrefillAttentionBuilder(underlying_builder):
        spyre_underlying_builder = underlying_builder
        spyre_reuse_from: Any = None

        def _reuse(self, common_attn_metadata, args) -> Any:
            base = self.spyre_reuse_from
            last = base.spyre_last_build if base is not None else None
            if (
                last is None
                or last.args != args
                or not _same_step(last.common, common_attn_metadata)
            ):
                return None
            # One use per base build, so a later step can't match on reused buffers.
            base.spyre_last_build = None
            # The shared layers never write, but their traced forward guards on slots existing.
            self._slot_mapping.mirror(base._slot_mapping)
            return last.metadata

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False, **kwargs):
            rows = fast_prefill_rows(common_attn_metadata)
            if rows is None:
                reused = self._reuse(common_attn_metadata, (common_prefix_len, fast_build, kwargs))
                if reused is not None:
                    return reused
            else:
                common_attn_metadata = make_kv_sharing_fast_prefill_common_attn_metadata(
                    common_attn_metadata
                )
            metadata = super().build(common_prefix_len, common_attn_metadata, fast_build, **kwargs)
            metadata.fast_prefill_rows = rows
            return metadata

    return subclass_attention_backend(
        name_prefix=prefix,
        attention_backend_cls=underlying_attn_backend,
        builder_cls=SpyreFastPrefillAttentionBuilder,
    )


def _pairs(fast_group: AttentionGroup, base_group: AttentionGroup) -> bool:
    if (
        base_group.kv_cache_spec != fast_group.kv_cache_spec
        or base_group.kernel_block_size != fast_group.kernel_block_size
        or len(base_group.metadata_builders) != len(fast_group.metadata_builders)
    ):
        return False
    return all(
        type(base) is type(fast).spyre_underlying_builder
        and all(getattr(base, a, None) == getattr(fast, a, None) for a in _PAIRING_ATTRS)
        for base, fast in zip(base_group.metadata_builders, fast_group.metadata_builders)
    )


def pair_with_base_builders(attn_groups: list[list[AttentionGroup]]) -> int:
    """Pair each fast prefill group with a base group over the same KV, window and heads."""
    paired = 0
    for groups in attn_groups:
        fast_ids = {
            id(g)
            for g in groups
            if g.metadata_builders
            and hasattr(type(g.metadata_builders[0]), "spyre_underlying_builder")
        }
        for fast_group in (g for g in groups if id(g) in fast_ids):
            base_group = next(
                (g for g in groups if id(g) not in fast_ids and _pairs(fast_group, g)), None
            )
            if base_group is None:
                continue
            for base, fast in zip(base_group.metadata_builders, fast_group.metadata_builders):
                _remember_builds(base)
                fast.spyre_reuse_from = base
            paired += 1
    return paired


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

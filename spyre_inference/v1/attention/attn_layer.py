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

"""Spyre ``Attention.forward``: the KV write is traced, the attention core stays opaque.

``install()``, called from the attention metadata builder, binds the forward below onto
each eligible layer instance; every other ``Attention`` keeps upstream's forward and its
``unified_kv_cache_update`` op. The core must stay opaque: its per-sequence Python loop
cannot be captured with ``fullgraph=True``.
"""

import functools
import types
import weakref
from collections.abc import Iterable
from typing import cast

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import Attention, get_attention_context
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import AttentionType

from spyre_inference.custom_ops.utils import convert

logger = init_logger(__name__)

# vLLM reserves block 0 as `BlockPool.null_block`, so no sequence is ever given its
# slots. `index_copy_` has no skip index, so they absorb writes with nowhere to go.
_NULL_SLOT = 0


class SlotMapping:
    """This step's slot mapping on device, shared by every split layer."""

    def __init__(self, layers: list[Attention]) -> None:
        self._layers = layers
        self._device: torch.device | None = None
        # One tensor, or one per KV head: whatever the impl's KV store indexes by.
        self.slots: torch.Tensor | list[torch.Tensor] | None = None
        # The slot itself, block * block_size + offset, for a one-row-per-token store
        # beside the KV pages; published only if an impl keeps one (uses_slot_rows).
        self.rows: torch.Tensor | None = None

    def _resolve_device(self) -> torch.device | None:
        if self._device is None:
            # `install` runs before bind_kv_cache, so a layer whose cache never arrives
            # still has the empty default and indexing it would raise.
            self._layers = [layer for layer in self._layers if len(layer.kv_cache) > 0]
            if not self._layers:
                return None
            self._device = self._layers[0].kv_cache[0].device
            # Must exist before tracing; see SpyreAttentionImpl.kv_slot_views.
            for layer in self._layers:
                layer.impl.kv_slot_views(layer.kv_cache)  # ty: ignore[possibly-missing-attribute]
        return self._device

    def _write_index(self, slot_mapping: torch.Tensor, device: torch.device):
        """The device-side KV store index in this group's cache layout."""
        if any(getattr(layer.impl, "uses_slot_rows", False) for layer in self._layers):
            self.rows = convert(slot_mapping.to(torch.int64), device=device)
        return self._layers[0].impl.kv_write_index(slot_mapping, device)  # ty: ignore[possibly-missing-attribute]

    def publish(self, slot_mapping: torch.Tensor) -> None:
        """Mirror a step's host slot mapping to device for the traced write to read."""
        device = self._resolve_device()
        if device is None:
            return
        self.slots = self._write_index(slot_mapping.clamp(min=_NULL_SLOT), device)

    def publish_null(self, num_tokens: int) -> None:
        device = self._resolve_device()
        if device is None:
            return
        self.slots = self._write_index(
            torch.full((num_tokens,), _NULL_SLOT, dtype=torch.int64), device
        )


_holders: weakref.WeakSet[SlotMapping] = weakref.WeakSet()


def publish_null_slots(num_tokens: int) -> None:
    """Point every token at the null block ahead of a run that builds no metadata.

    Warmup would otherwise trace a second graph without the KV write, and a dummy run
    after real inference would scatter into whichever step's slots ran last.
    """
    for holder in _holders:
        holder.publish_null(num_tokens)


def _attention_with_extra_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    extra_inputs: list[torch.Tensor],
    layer_name: LayerNameType,
    kv_cache_dummy_dep: torch.Tensor | None = None,
) -> None:
    """``unified_attention_with_output`` plus tensors the impl reads beside q, k and v.

    Passing them as op arguments orders their in-graph writes before the opaque read.
    """
    del kv_cache_dummy_dep
    attn_metadata, layer, kv_cache, _ = get_attention_context(_resolve_layer_name(layer_name))
    layer.impl.forward(  # ty: ignore[unknown-argument]
        layer, query, key, value, kv_cache, attn_metadata, output=output, extra_inputs=extra_inputs
    )


def _attention_with_extra_inputs_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    extra_inputs: list[torch.Tensor],
    layer_name: LayerNameType,
    kv_cache_dummy_dep: torch.Tensor | None = None,
) -> None:
    return


@functools.cache
def _register_extra_inputs_op() -> None:
    direct_register_custom_op(
        op_name="spyre_attention_with_extra_inputs",
        op_func=_attention_with_extra_inputs,
        mutates_args=["output"],
        fake_impl=_attention_with_extra_inputs_fake,
    )


def _spyre_attention_forward(
    self: Attention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output_shape: torch.Size | None = None,
    output_dtype: torch.dtype | None = None,
    extra_inputs: list[torch.Tensor] | None = None,
    extra_kv: torch.Tensor | None = None,
) -> torch.Tensor:
    """Upstream's ``Attention.forward`` with the KV write traced.

    ``extra_inputs`` reach the impl's ``forward``. ``extra_kv`` is a per-token row the
    impl stores beside the KV pages (``do_extra_kv_update``), at the published slot rows.
    """
    if output_dtype is None:
        output_dtype = query.dtype
    if output_shape is None:
        output_shape = torch.Size((query.shape[0], self.num_heads * self.head_size_v))
    output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
    hidden_size = output_shape[-1]

    query = query.view(-1, self.num_heads, self.head_size)
    output = output.view(-1, self.num_heads, self.head_size_v)
    if key is not None:
        key = key.view(-1, self.num_kv_heads, self.head_size)
    if value is not None:
        value = value.view(-1, self.num_kv_heads, self.head_size_v)

    dep = None
    holder = cast(SlotMapping, self.spyre_slots)
    slots = holder.slots
    extra_inputs = list(extra_inputs or ())
    # A KV-sharing layer reads its target's cache and must never write it. Its read needs
    # no `dep`: vLLM requires the target to be an earlier layer, so the read's query
    # already depends on the target's attention output, which `dep` orders after the write.
    if (
        slots is not None
        and key is not None
        and value is not None
        and self.kv_sharing_target_layer_name is None
    ):
        # `dep` makes "scatter before read" a real data dependency, which is otherwise
        # invisible because the op reaches its cache through the forward context.
        dep = self.impl.do_kv_cache_update(self, key, value, self.kv_cache, slots)
        if extra_kv is not None:
            assert holder.rows is not None, "extra_kv needs an impl with uses_slot_rows"
            # An op argument too, for the same reason as `dep`.
            extra_inputs.append(self.impl.do_extra_kv_update(extra_kv, holder.rows))  # ty: ignore[unresolved-attribute]

    # Staged here, not in the impl: the copies are then traced into the block
    # graph, which warmup already compiles at every token bucket.
    staging = getattr(self.impl, "staging_buffers", None)
    buffers = staging(query.device) if staging is not None else None
    rows = query.shape[0]
    if buffers is None:
        q_in, out_buf = query, output
    else:
        q_in, out_buf = buffers
        q_in[:rows] = query

    if extra_inputs:
        torch.ops.vllm.spyre_attention_with_extra_inputs(
            q_in,  # ty: ignore[invalid-argument-type]
            key,  # ty: ignore[invalid-argument-type]
            value,  # ty: ignore[invalid-argument-type]
            out_buf,  # ty: ignore[invalid-argument-type]
            extra_inputs,  # ty: ignore[invalid-argument-type]
            _encode_layer_name(self.layer_name),  # ty: ignore[invalid-argument-type]
            kv_cache_dummy_dep=dep,  # ty: ignore[invalid-argument-type]
        )
    else:
        torch.ops.vllm.unified_attention_with_output(
            q_in,  # ty: ignore[invalid-argument-type]
            key,  # ty: ignore[invalid-argument-type]
            value,  # ty: ignore[invalid-argument-type]
            out_buf,  # ty: ignore[invalid-argument-type]
            _encode_layer_name(self.layer_name),  # ty: ignore[invalid-argument-type]
            kv_cache_dummy_dep=dep,  # ty: ignore[invalid-argument-type]
        )
    if buffers is not None:
        output.copy_(out_buf[:rows])
    return output.view(-1, hidden_size)


def _can_split(layer: Attention) -> bool:
    """Only Spyre paged attention, and only where upstream's own prologue is a no-op."""
    return (
        # Encoder-only impls inherit `do_kv_cache_update` from the paged one and would
        # otherwise scatter into an unbound cache.
        layer.attn_type == AttentionType.DECODER
        and hasattr(layer.impl, "do_kv_cache_update")
        and layer.query_quant is None
    )


def install(layers: Iterable[Attention]) -> SlotMapping:
    """Opt eligible layers into the traced KV write; returns their shared slot holder."""
    split = [layer for layer in layers if _can_split(layer)]
    _register_extra_inputs_op()
    slot_mapping = SlotMapping(split)
    _holders.add(slot_mapping)

    for layer in split:
        layer.spyre_slots = slot_mapping  # ty: ignore[invalid-assignment]
        layer.forward = types.MethodType(  # ty: ignore[invalid-assignment]
            _spyre_attention_forward, layer
        )

    if split:
        logger.info(
            "Scattering the KV cache inside the outer graph for %d attention layers.",
            len(split),
        )
    return slot_mapping

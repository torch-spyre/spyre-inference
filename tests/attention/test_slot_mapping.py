# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law and agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SlotMapping: the slot-mapping mirror the traced KV write reads (host only).

Every split attention layer scatters its step's slot mapping onto the device
through this holder. The tests pin the clamp to the null slot, the resolve of
the device from a bound cache, the staging of ``kv_slot_views``, and the
``publish_null_slots`` fan-out; none of these need a card.
"""

from types import MethodType
from unittest.mock import Mock, patch

import torch
from vllm.v1.attention.backend import AttentionType

from spyre_inference.v1.attention import attn_layer

_NULL_SLOT = attn_layer._NULL_SLOT


class _StubAttentionLayer:
    """Enough of `Attention` for `attn_layer.install` to decide and patch."""

    def __init__(self, attn_type: str, *, bound: bool = True):
        self.attn_type = attn_type
        self.impl = Mock(spec=["do_kv_cache_update", "kv_slot_views", "kv_write_index"])
        self.kv_sharing_target_layer_name = None
        self.query_quant = None
        self.kv_cache: list[torch.Tensor] = (
            [torch.zeros(2, 1, 1, 4, dtype=torch.float16)] if bound else []
        )


def _bound_layer() -> _StubAttentionLayer:
    return _StubAttentionLayer(AttentionType.DECODER, bound=True)


def test_publish_clamps_negative_slots_to_the_null_slot():
    layer = _bound_layer()
    sentinel = torch.zeros(4, dtype=torch.int64)
    layer.impl.kv_write_index.return_value = sentinel
    holder = attn_layer.SlotMapping([layer])

    holder.publish(torch.tensor([-3, -1, 5, 0]))

    args, _ = layer.impl.kv_write_index.call_args
    assert torch.equal(args[0], torch.tensor([_NULL_SLOT, _NULL_SLOT, 5, 0]))
    assert args[1] == torch.device("cpu")
    assert holder.slots is sentinel


def test_publish_stages_no_index_when_no_layer_has_a_cache_bound():
    layer = _StubAttentionLayer(AttentionType.DECODER, bound=False)
    holder = attn_layer.SlotMapping([layer])

    holder.publish(torch.tensor([1, 2]))

    layer.impl.kv_write_index.assert_not_called()
    assert holder.slots is None


def test_unbound_layers_are_dropped_before_the_device_is_resolved():
    unbound = _StubAttentionLayer(AttentionType.DECODER, bound=False)
    bound = _bound_layer()
    holder = attn_layer.SlotMapping([unbound, bound])

    holder.publish(torch.tensor([1]))

    bound.impl.kv_slot_views.assert_called_once_with(bound.kv_cache)
    bound.impl.kv_write_index.assert_called_once()
    unbound.impl.kv_slot_views.assert_not_called()
    unbound.impl.kv_write_index.assert_not_called()


def test_the_device_is_resolved_once():
    layer = _bound_layer()
    holder = attn_layer.SlotMapping([layer])

    holder.publish(torch.tensor([1]))
    holder.publish_null(2)

    layer.impl.kv_slot_views.assert_called_once_with(layer.kv_cache)
    assert layer.impl.kv_write_index.call_count == 2


def test_publish_null_fills_every_token_with_the_null_slot():
    layer = _bound_layer()
    holder = attn_layer.SlotMapping([layer])

    holder.publish_null(5)

    args, _ = layer.impl.kv_write_index.call_args
    assert torch.equal(args[0], torch.full((5,), _NULL_SLOT, dtype=torch.int64))
    assert holder.slots is layer.impl.kv_write_index.return_value


def test_publish_null_slots_updates_every_live_holder():
    first, second = _bound_layer(), _bound_layer()
    first_holder = attn_layer.install([first])
    second_holder = attn_layer.install([second])
    try:
        attn_layer.publish_null_slots(3)
    finally:
        attn_layer._holders.discard(first_holder)
        attn_layer._holders.discard(second_holder)

    for layer in (first, second):
        args, _ = layer.impl.kv_write_index.call_args
        assert torch.equal(args[0], torch.full((3,), _NULL_SLOT, dtype=torch.int64))
    assert first_holder.slots is first.impl.kv_write_index.return_value
    assert second_holder.slots is second.impl.kv_write_index.return_value


def test_install_skips_a_layer_with_query_quant():
    layer = _StubAttentionLayer(AttentionType.DECODER)
    layer.query_quant = Mock()
    holder = attn_layer.install([layer])
    try:
        holder.publish_null(2)
        assert not hasattr(layer, "spyre_slots")
        layer.impl.kv_write_index.assert_not_called()
        assert holder.slots is None
    finally:
        attn_layer._holders.discard(holder)


def test_install_skips_a_layer_whose_impl_has_no_kv_write():
    layer = _StubAttentionLayer(AttentionType.DECODER)
    layer.impl = Mock(spec=["kv_slot_views", "kv_write_index"])
    holder = attn_layer.install([layer])
    try:
        holder.publish_null(2)
        assert not hasattr(layer, "spyre_slots")
        layer.impl.kv_write_index.assert_not_called()
        assert holder.slots is None
    finally:
        attn_layer._holders.discard(holder)


def test_forward_stages_the_kv_write_before_the_kernel():
    layer = _StubAttentionLayer(AttentionType.DECODER)
    layer.num_heads, layer.num_kv_heads = 2, 1
    layer.head_size, layer.head_size_v = 4, 4
    layer.layer_name = "layers.0.self_attn.attn"
    layer.impl.do_kv_cache_update.return_value = "dep"
    holder = attn_layer.install([layer])
    try:
        holder.slots = torch.zeros(3, dtype=torch.int64)
        seen = []
        with patch.object(
            torch.ops.vllm,
            "unified_attention_with_output",
            lambda q, k, v, out, name, **kw: seen.append(kw),
            create=True,
        ):
            out = MethodType(attn_layer._spyre_attention_forward, layer)(
                torch.ones(3, 8), torch.ones(3, 4), torch.ones(3, 4)
            )
    finally:
        attn_layer._holders.discard(holder)

    layer.impl.do_kv_cache_update.assert_called_once()
    assert seen[0]["kv_cache_dummy_dep"] == "dep"
    assert out.shape == (3, 8)

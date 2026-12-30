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

"""attn_layer's host-side contract: which layers are opted into the traced KV write,
and how a step's slot mapping is mirrored onto the device."""

from types import MethodType
from unittest.mock import Mock, patch

import torch
from vllm.v1.attention.backend import AttentionType

from spyre_inference.v1.attention import attn_layer

_IMPL_SYMBOLS = ["do_kv_cache_update", "kv_slot_views", "kv_write_index"]


class _StubAttentionLayer:
    """Enough of `Attention` for `install` and `SlotMapping` to decide and mirror."""

    def __init__(self, attn_type=AttentionType.DECODER, bound: bool = True):
        self.attn_type = attn_type
        self.impl = Mock(spec=_IMPL_SYMBOLS)
        self.kv_sharing_target_layer_name = None
        self.query_quant = None
        self.kv_cache = [torch.zeros(2, dtype=torch.float16)] if bound else []


def _bound_decoder() -> _StubAttentionLayer:
    layer = _StubAttentionLayer(AttentionType.DECODER, bound=True)
    layer.impl.kv_write_index.side_effect = lambda slots, device: (device, slots)
    return layer


def test_install_opts_in_only_eligible_layers():
    eligible = _bound_decoder()
    encoder = _StubAttentionLayer(AttentionType.ENCODER_ONLY)
    quant = _StubAttentionLayer(AttentionType.DECODER)
    quant.query_quant = object()
    no_update = _StubAttentionLayer(AttentionType.DECODER)
    no_update.impl = Mock(spec=["kv_slot_views", "kv_write_index"])

    holder = attn_layer.install([eligible, encoder, quant, no_update])

    assert eligible.spyre_slots is holder
    assert eligible.forward.__func__ is attn_layer._spyre_attention_forward
    for refused in (encoder, quant, no_update):
        assert not hasattr(refused, "spyre_slots")
        assert not hasattr(refused, "forward")


def test_publish_clamps_negative_slots_onto_the_null_block():
    layer = _bound_decoder()
    holder = attn_layer.install([layer])

    holder.publish(torch.tensor([-3, 0, 7, -1]))

    (slots, device), _ = layer.impl.kv_write_index.call_args
    assert device == torch.device("cpu")
    assert torch.equal(slots, torch.tensor([0, 0, 7, 0]))
    stored_device, stored_slots = holder.slots
    assert stored_device == torch.device("cpu")
    assert stored_slots is slots


def test_publish_without_a_bound_cache_stays_none():
    layer = _StubAttentionLayer(AttentionType.DECODER, bound=False)
    holder = attn_layer.install([layer])

    holder.publish(torch.tensor([1, 2]))

    assert holder.slots is None
    layer.impl.kv_write_index.assert_not_called()


def test_resolve_device_drops_unbound_layers_and_binds_views_once_per_layer():
    unbound = _StubAttentionLayer(AttentionType.DECODER, bound=False)
    bound = _bound_decoder()
    # The unbound layer is first: the index tensor must come from the surviving one.
    holder = attn_layer.install([unbound, bound])

    holder.publish(torch.tensor([4]))
    holder.publish(torch.tensor([5]))

    bound.impl.kv_slot_views.assert_called_once_with(bound.kv_cache)
    unbound.impl.kv_slot_views.assert_not_called()
    unbound.impl.kv_write_index.assert_not_called()
    assert holder._layers == [bound]
    assert bound.impl.kv_write_index.call_count == 2


def test_publish_null_points_every_token_at_the_null_block():
    layer = _bound_decoder()
    holder = attn_layer.install([layer])

    holder.publish_null(3)

    (slots, _), _ = layer.impl.kv_write_index.call_args
    assert torch.equal(slots, torch.zeros(3, dtype=torch.int64))
    assert holder.slots is not None


def test_publish_null_slots_reaches_every_live_holder():
    first, second = _bound_decoder(), _bound_decoder()
    holders = (attn_layer.install([first]), attn_layer.install([second]))

    attn_layer.publish_null_slots(2)

    for layer in (first, second):
        layer.impl.kv_write_index.assert_called()
        slots = layer.impl.kv_write_index.call_args.args[0]
        assert torch.equal(slots, torch.zeros(2, dtype=torch.int64))
    for holder in holders:
        assert holder.slots is not None


def _forward_layer() -> _StubAttentionLayer:
    layer = _bound_decoder()
    layer.num_heads, layer.num_kv_heads = 2, 1
    layer.head_size, layer.head_size_v = 4, 4
    layer.layer_name = "layers.0.self_attn.attn"
    return layer


def test_forward_traces_the_kv_write_and_wires_the_dep():
    layer = _forward_layer()
    holder = attn_layer.install([layer])
    holder.slots = torch.zeros(3, dtype=torch.int64)
    dep = object()
    layer.impl.do_kv_cache_update.return_value = dep
    seen = {}

    def fake_op(q, k, v, out, name, **kwargs):
        seen.update(q=q, k=k, v=v, out=out, name=name, **kwargs)

    with patch.object(torch.ops.vllm, "unified_attention_with_output", fake_op, create=True):
        out = MethodType(attn_layer._spyre_attention_forward, layer)(
            torch.ones(3, 8), torch.ones(3, 4), torch.ones(3, 4)
        )

    (write_layer, key, value, cache, slots), _ = layer.impl.do_kv_cache_update.call_args
    assert write_layer is layer
    assert cache is layer.kv_cache
    assert slots is holder.slots
    assert key.shape == (3, 1, 4) and value.shape == (3, 1, 4)
    assert seen["kv_cache_dummy_dep"] is dep
    assert out.shape == (3, 8)


def test_forward_without_published_slots_skips_the_kv_write():
    layer = _forward_layer()
    attn_layer.install([layer])  # nothing published: slots is None
    seen = {}

    def fake_op(q, k, v, out, name, **kwargs):
        seen.update(kwargs)

    with patch.object(torch.ops.vllm, "unified_attention_with_output", fake_op, create=True):
        MethodType(attn_layer._spyre_attention_forward, layer)(
            torch.ones(3, 8), torch.ones(3, 4), torch.ones(3, 4)
        )

    layer.impl.do_kv_cache_update.assert_not_called()
    assert seen["kv_cache_dummy_dep"] is None


def test_forward_without_key_value_skips_the_kv_write():
    layer = _forward_layer()
    holder = attn_layer.install([layer])
    holder.slots = torch.zeros(3, dtype=torch.int64)
    seen = {}

    def fake_op(q, k, v, out, name, **kwargs):
        seen.update(kwargs)

    with patch.object(torch.ops.vllm, "unified_attention_with_output", fake_op, create=True):
        MethodType(attn_layer._spyre_attention_forward, layer)(torch.ones(3, 8), None, None)

    layer.impl.do_kv_cache_update.assert_not_called()
    assert seen["kv_cache_dummy_dep"] is None

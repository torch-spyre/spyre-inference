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

"""Card-free tests for the KV slot publish path in ``attn_layer.py``.

The traced KV write scatters through an index tensor this path builds, with no
runtime check that the rows are sane, so the clamp and the null page are what
keep warmup and padded rows out of real pages. Everything runs on CPU with a
mocked impl; the kernels themselves are covered on-card elsewhere.
"""

import weakref
from types import MethodType
from unittest.mock import Mock, patch

import torch
from vllm.v1.attention.backend import AttentionType

from spyre_inference.v1.attention import attn_layer


class _StubAttentionLayer:
    """Enough of `Attention` for `attn_layer.install` and its bound cache."""

    def __init__(self, attn_type=AttentionType.DECODER, *, bound=True):
        self.attn_type = attn_type
        self.impl = Mock(spec=["do_kv_cache_update", "kv_slot_views", "kv_write_index"])
        self.kv_sharing_target_layer_name = None
        self.query_quant = None
        self.kv_cache = [torch.zeros(1, 1, 1, 4, dtype=torch.float16)] if bound else []
        self.impl.kv_slot_views.side_effect = lambda cache: ("views", tuple(cache))
        self.impl.kv_write_index.side_effect = lambda slots, device: (slots, device)


def _bound_layer():
    return _StubAttentionLayer(bound=True)


def test_publish_clamps_negative_slots_to_the_null_page():
    """Upstream marks "no slot" with a negative index; the write must land on page 0."""
    layer = _bound_layer()
    holder = attn_layer.install([layer])

    holder.publish(torch.tensor([-1, 7, -3], dtype=torch.int64))

    slots, _ = layer.impl.kv_write_index.call_args.args
    assert slots.tolist() == [0, 7, 0]
    assert holder.slots[0].tolist() == [0, 7, 0]


def test_publish_without_a_bound_cache_publishes_nothing():
    layer = _StubAttentionLayer(bound=False)
    holder = attn_layer.install([layer])

    holder.publish(torch.tensor([1, 2], dtype=torch.int64))

    layer.impl.kv_write_index.assert_not_called()
    assert holder.slots is None


def test_publish_uses_the_first_bound_layer_and_views_each_cache_once():
    """A layer whose cache never arrives is dropped from the group, not indexed."""
    unbound = _StubAttentionLayer(bound=False)
    bound = _bound_layer()
    holder = attn_layer.install([unbound, bound])

    holder.publish(torch.tensor([1], dtype=torch.int64))
    holder.publish_null(2)

    unbound.impl.kv_slot_views.assert_not_called()
    unbound.impl.kv_write_index.assert_not_called()
    assert bound.impl.kv_slot_views.call_count == 1
    assert bound.impl.kv_write_index.call_count == 2


def test_publish_null_writes_zero_slots():
    layer = _bound_layer()
    holder = attn_layer.install([layer])

    holder.publish_null(4)

    slots, _ = layer.impl.kv_write_index.call_args.args
    assert slots.tolist() == [0, 0, 0, 0]
    assert slots.dtype == torch.int64


def test_publish_null_slots_fans_out_to_every_holder(monkeypatch):
    """Warmup publishes for the whole process; every installed holder must see it."""
    first, second = _bound_layer(), _bound_layer()
    holders = [attn_layer.install([layer]) for layer in (first, second)]
    monkeypatch.setattr(attn_layer, "_holders", weakref.WeakSet(holders))

    attn_layer.publish_null_slots(3)

    for layer in (first, second):
        slots, _ = layer.impl.kv_write_index.call_args.args
        assert slots.tolist() == [0, 0, 0]


def _forward_layer():
    layer = _StubAttentionLayer()
    layer.num_heads, layer.num_kv_heads = 2, 1
    layer.head_size = layer.head_size_v = 4
    layer.layer_name = "layers.0.self_attn.attn"
    layer.impl.do_kv_cache_update.return_value = "dep"
    holder = attn_layer.install([layer])
    layer.spyre_slots = holder
    return layer, holder


def _call_forward(layer):
    q = torch.ones(3, 8, dtype=torch.float16)
    k = torch.ones(3, 4, dtype=torch.float16)
    v = torch.full((3, 4), 2.0, dtype=torch.float16)
    seen = []
    with patch.object(
        torch.ops.vllm,
        "unified_attention_with_output",
        lambda q, k, v, out, name, **kw: seen.append(kw),
        create=True,
    ):
        MethodType(attn_layer._spyre_attention_forward, layer)(q, k, v)
    return seen


def test_a_published_slot_mapping_threads_the_kv_write_as_a_dependency():
    """The opaque attention call must stay ordered after the traced KV scatter."""
    layer, holder = _forward_layer()
    holder.publish(torch.tensor([0, 1, -1], dtype=torch.int64))

    seen = _call_forward(layer)

    (slots, _) = layer.impl.kv_write_index.call_args.args
    assert slots.tolist() == [0, 1, 0]
    args = layer.impl.do_kv_cache_update.call_args.args
    assert args[0] is layer
    assert torch.equal(args[1], torch.ones(3, 1, 4, dtype=torch.float16))
    assert torch.equal(args[2], torch.full((3, 1, 4), 2.0, dtype=torch.float16))
    assert args[3] is layer.kv_cache
    assert args[4] is holder.slots
    assert seen[0]["kv_cache_dummy_dep"] == "dep"


def test_an_unpublished_slot_mapping_skips_the_kv_write():
    layer, _ = _forward_layer()

    seen = _call_forward(layer)

    layer.impl.do_kv_cache_update.assert_not_called()
    assert seen[0]["kv_cache_dummy_dep"] is None


def test_install_skips_quantized_layers_and_impls_without_the_write_hook():
    quantized = _StubAttentionLayer()
    quantized.query_quant = "fp8"
    hookless = _StubAttentionLayer()
    hookless.impl = Mock(spec=["kv_slot_views", "kv_write_index"])

    assert attn_layer.install([quantized, hookless])._layers == []
    for layer in (quantized, hookless):
        assert not hasattr(layer, "spyre_slots")
        assert not hasattr(layer, "forward")

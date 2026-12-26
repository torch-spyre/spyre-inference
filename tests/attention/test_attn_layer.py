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

"""The traced-KV-write forward ``attn_layer.install`` binds onto eligible layers.

Host-only: the slot holder, the eligibility gate and the forward's op/staging
choreography are all plain tensor and attribute logic. The op is stubbed; only the
kernels the impl runs behind it need the card.
"""

import types
import weakref

import pytest
import torch
from vllm.v1.attention.backend import AttentionType

from spyre_inference.v1.attention import attn_layer
from spyre_inference.v1.attention.attn_layer import SlotMapping

pytestmark = pytest.mark.attention

NUM_HEADS = 2
NUM_KV_HEADS = 1
HEAD_SIZE = 64
ROWS = 3


class FakeImpl:
    """Records the impl calls ``attn_layer`` makes, with no kernel behind them."""

    def __init__(self):
        self.slot_views_calls = []
        self.kv_write_index_calls = []
        self.kv_update_calls = []
        self.staging = None

    def kv_slot_views(self, kv_cache):
        self.slot_views_calls.append(kv_cache)
        return ("k_slot_views", "v_slot_views")

    def kv_write_index(self, slot_mapping, device):
        self.kv_write_index_calls.append((slot_mapping.clone(), device))
        return slot_mapping.unsqueeze(0).to(device)

    def do_kv_cache_update(self, layer, key, value, kv_cache, slots):
        self.kv_update_calls.append((key, value, kv_cache, slots))
        return "kv-write-dep"

    def staging_buffers(self, device):
        return self.staging


class FakeLayer(torch.nn.Module):
    """The duck type ``_can_split`` / ``install`` / the forward read."""

    def __init__(
        self,
        *,
        attn_type=AttentionType.DECODER,
        query_quant=None,
        kv_sharing_target_layer_name=None,
        with_cache=True,
        impl=None,
    ):
        super().__init__()
        self.attn_type = attn_type
        self.query_quant = query_quant
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.impl = impl if impl is not None else FakeImpl()
        self.kv_cache = [torch.zeros(1)] if with_cache else torch.tensor([])
        self.layer_name = "layers.0.self_attn"
        self.num_heads = NUM_HEADS
        self.num_kv_heads = NUM_KV_HEADS
        self.head_size = HEAD_SIZE
        self.head_size_v = HEAD_SIZE


def _qkv():
    query = torch.randn(ROWS, NUM_HEADS * HEAD_SIZE)
    key = torch.randn(ROWS, NUM_KV_HEADS * HEAD_SIZE)
    value = torch.randn(ROWS, NUM_KV_HEADS * HEAD_SIZE)
    return query, key, value


def _capture_op(monkeypatch):
    calls = []

    def fake_op(q, key, value, out, layer_name, kv_cache_dummy_dep=None):
        calls.append(
            {
                "q": q,
                "key": key,
                "value": value,
                "out": out,
                "layer_name": layer_name,
                "dep": kv_cache_dummy_dep,
            }
        )
        out.fill_(2.0)

    monkeypatch.setattr(torch.ops.vllm, "unified_attention_with_output", fake_op)
    return calls


@pytest.fixture(autouse=True)
def _fresh_holders(monkeypatch):
    """``_holders`` is module-global; keep one test's SlotMappings out of the next."""
    monkeypatch.setattr(attn_layer, "_holders", weakref.WeakSet())


def test_can_split_accepts_only_decoder_quant_free_paged_attention():
    assert attn_layer._can_split(FakeLayer())

    assert not attn_layer._can_split(FakeLayer(attn_type=AttentionType.ENCODER))

    no_update = FakeLayer()
    no_update.impl = torch.nn.Module()  # no do_kv_cache_update
    assert not attn_layer._can_split(no_update)

    assert not attn_layer._can_split(FakeLayer(query_quant=object()))


def test_install_binds_forward_and_slots_only_on_eligible_layers():
    good = FakeLayer()
    encoder = FakeLayer(attn_type=AttentionType.ENCODER)
    quantized = FakeLayer(query_quant=object())

    slot_mapping = attn_layer.install([good, encoder, quantized])

    assert isinstance(slot_mapping, SlotMapping)
    assert isinstance(good.forward, types.MethodType)
    assert good.forward.__func__ is attn_layer._spyre_attention_forward
    assert good.spyre_slots is slot_mapping
    assert "forward" not in encoder.__dict__
    assert not hasattr(encoder, "spyre_slots")
    assert "forward" not in quantized.__dict__
    assert not hasattr(quantized, "spyre_slots")


def test_publish_clamps_negative_slots_to_the_null_block():
    layer = FakeLayer()
    slot_mapping = attn_layer.install([layer])
    slots = torch.tensor([5, -1, 0])

    slot_mapping.publish(slots)

    recorded, device = layer.impl.kv_write_index_calls[0]
    assert recorded.tolist() == [5, 0, 0]
    assert slot_mapping.slots is not None
    assert torch.equal(slot_mapping.slots, slots.clamp(min=0).unsqueeze(0))


def test_publish_without_a_bound_cache_is_a_noop():
    layer = FakeLayer(with_cache=False)
    slot_mapping = attn_layer.install([layer])

    slot_mapping.publish(torch.tensor([3, 4]))
    slot_mapping.publish_null(2)

    assert layer.impl.kv_write_index_calls == []
    assert slot_mapping.slots is None


def test_publish_prepares_the_impl_kv_slot_views_once():
    layer = FakeLayer()
    slot_mapping = attn_layer.install([layer])

    slot_mapping.publish(torch.tensor([1]))
    slot_mapping.publish(torch.tensor([2]))

    assert layer.impl.slot_views_calls == [layer.kv_cache]


def test_publish_null_points_every_token_at_the_null_block():
    layer = FakeLayer()
    slot_mapping = attn_layer.install([layer])

    slot_mapping.publish_null(4)

    recorded, _ = layer.impl.kv_write_index_calls[0]
    assert recorded.dtype == torch.int64
    assert recorded.tolist() == [0, 0, 0, 0]


def test_publish_null_slots_reaches_every_installed_group():
    first, second = FakeLayer(), FakeLayer()
    attn_layer.install([first])
    attn_layer.install([second])

    attn_layer.publish_null_slots(2)

    for layer in (first, second):
        recorded, _ = layer.impl.kv_write_index_calls[0]
        assert recorded.tolist() == [0, 0]


def test_forward_writes_kv_before_the_attention_op(monkeypatch):
    layer = FakeLayer()
    slot_mapping = attn_layer.install([layer])
    slot_mapping.publish(torch.tensor([7, 8, 9]))
    calls = _capture_op(monkeypatch)
    query, key, value = _qkv()

    out = layer.forward(query, key, value)

    updated_key, updated_value = layer.impl.kv_update_calls[0][:2]
    assert torch.equal(updated_key, key.view(ROWS, NUM_KV_HEADS, HEAD_SIZE))
    assert torch.equal(updated_value, value.view(ROWS, NUM_KV_HEADS, HEAD_SIZE))
    assert torch.equal(layer.impl.kv_update_calls[0][3], slot_mapping.slots)
    assert calls[0]["dep"] == "kv-write-dep"
    assert calls[0]["q"].shape == (ROWS, NUM_HEADS, HEAD_SIZE)
    assert out.shape == (ROWS, NUM_HEADS * HEAD_SIZE)
    assert torch.equal(out, torch.full_like(out, 2.0))


def test_forward_skips_the_kv_write_for_a_kv_sharing_layer(monkeypatch):
    layer = FakeLayer(kv_sharing_target_layer_name="layers.0.self_attn")
    slot_mapping = attn_layer.install([layer])
    slot_mapping.publish(torch.tensor([7, 8, 9]))
    calls = _capture_op(monkeypatch)
    query, key, value = _qkv()

    layer.forward(query, key, value)

    assert layer.impl.kv_update_calls == []
    assert calls[0]["dep"] is None


def test_forward_skips_the_kv_write_until_slots_are_published(monkeypatch):
    layer = FakeLayer()
    attn_layer.install([layer])
    calls = _capture_op(monkeypatch)
    query, key, value = _qkv()

    layer.forward(query, key, value)

    assert layer.impl.kv_update_calls == []
    assert calls[0]["dep"] is None


def test_forward_stages_query_through_the_impl_buffers(monkeypatch):
    impl = FakeImpl()
    rows_padded = ROWS + 2
    q_buf = torch.zeros(rows_padded, NUM_HEADS, HEAD_SIZE)
    out_buf = torch.zeros(rows_padded, NUM_HEADS, HEAD_SIZE)
    impl.staging = (q_buf, out_buf)
    layer = FakeLayer(impl=impl)
    attn_layer.install([layer])
    calls = _capture_op(monkeypatch)
    query, key, value = _qkv()

    out = layer.forward(query, key, value)

    assert torch.equal(q_buf[:ROWS], query.view(ROWS, NUM_HEADS, HEAD_SIZE))
    assert torch.equal(q_buf[ROWS:], torch.zeros(2, NUM_HEADS, HEAD_SIZE))
    assert calls[0]["q"].data_ptr() == q_buf.data_ptr()
    # The op fills only the padded buffer; the returned output carries just the rows.
    assert torch.equal(out, torch.full((ROWS, NUM_HEADS * HEAD_SIZE), 2.0))


def test_forward_honours_output_dtype_and_shape(monkeypatch):
    layer = FakeLayer()
    attn_layer.install([layer])
    _capture_op(monkeypatch)
    query, key, value = _qkv()

    out = layer.forward(query, key, value, output_dtype=torch.float32)

    assert out.dtype == torch.float32
    assert out.shape == (ROWS, NUM_HEADS * HEAD_SIZE)

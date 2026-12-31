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

"""attn_layer: the traced KV write out front of upstream's opaque attention.

Host-side only: the stubs below stand in for the paged-attention impl, so these
tests pin the layer-facing contract (who may write KV, where the slots come
from, what the attention op sees) without compiling a kernel.
"""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn
from vllm.model_executor.layers.attention.attention import Attention
from vllm.v1.attention.backend import AttentionType

from spyre_inference.v1.attention import attn_layer

_NUM_HEADS, _NUM_KV_HEADS, _HEAD_SIZE = 2, 1, 64


class _Impl:
    """Paged-attention impl stand-in recording what the layer hands it."""

    def __init__(self) -> None:
        self.kv_write_calls: list[tuple[torch.Tensor, torch.device]] = []
        self.kv_slot_views_calls = 0
        self.do_kv_cache_calls: list[tuple] = []
        self.dep = object()

    def kv_slot_views(self, kv_cache):
        self.kv_slot_views_calls += 1
        shape = (16, _HEAD_SIZE)
        return torch.zeros(shape), torch.zeros(shape)

    def kv_write_index(self, slot_mapping: torch.Tensor, device: torch.device) -> torch.Tensor:
        self.kv_write_calls.append((slot_mapping.clone(), device))
        return slot_mapping.clone().to(device)

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        self.do_kv_cache_calls.append((layer, key, value, kv_cache, slot_mapping))
        return self.dep


class _StagingImpl(_Impl):
    def __init__(self, rows: int) -> None:
        super().__init__()
        self.q_buf = torch.zeros(rows, _NUM_HEADS, _HEAD_SIZE, dtype=torch.float16)
        self.out_buf = torch.zeros(rows, _NUM_HEADS, _HEAD_SIZE, dtype=torch.float16)

    def staging_buffers(self, device):
        return self.q_buf, self.out_buf


def _attention_layer(
    *,
    attn_type: str = AttentionType.DECODER,
    impl=None,
    kv_cache=None,
    query_quant=None,
    kv_sharing_target_layer_name: str | None = None,
    layer_name: str = "layers.0.self_attn",
) -> Attention:
    layer = Attention.__new__(Attention)
    nn.Module.__init__(layer)
    layer.attn_type = attn_type
    layer.impl = impl if impl is not None else _Impl()
    layer.query_quant = query_quant
    layer.kv_sharing_target_layer_name = kv_sharing_target_layer_name
    layer.kv_cache = kv_cache if kv_cache is not None else torch.tensor([])
    layer.layer_name = layer_name
    layer.num_heads = _NUM_HEADS
    layer.num_kv_heads = _NUM_KV_HEADS
    layer.head_size = _HEAD_SIZE
    layer.head_size_v = _HEAD_SIZE
    return layer


def _qkv(num_tokens: int = 3):
    query = torch.randn(num_tokens, _NUM_HEADS * _HEAD_SIZE, dtype=torch.float16)
    key = torch.randn(num_tokens, _NUM_KV_HEADS * _HEAD_SIZE, dtype=torch.float16)
    value = torch.randn(num_tokens, _NUM_KV_HEADS * _HEAD_SIZE, dtype=torch.float16)
    return query, key, value


def _bound(layer: Attention) -> Attention:
    layer.kv_cache = [torch.zeros(1), torch.zeros(1)]
    return layer


def test_can_split_accepts_a_decoder_paged_layer():
    assert attn_layer._can_split(_attention_layer())


def test_can_split_rejects_an_encoder_layer():
    assert not attn_layer._can_split(_attention_layer(attn_type=AttentionType.ENCODER))


def test_can_split_rejects_an_impl_without_a_kv_update():
    layer = _attention_layer(impl=types.SimpleNamespace())
    assert not attn_layer._can_split(layer)


def test_can_split_rejects_a_query_quantized_layer():
    layer = _attention_layer(query_quant=object())
    assert not attn_layer._can_split(layer)


def test_install_binds_only_the_eligible_layers():
    decoder = _attention_layer()
    encoder = _attention_layer(attn_type=AttentionType.ENCODER)

    mapping = attn_layer.install([decoder, encoder])

    assert decoder.spyre_slots is mapping
    assert decoder.forward.__func__ is attn_layer._spyre_attention_forward
    assert not hasattr(encoder, "spyre_slots")
    assert encoder.forward.__func__ is not attn_layer._spyre_attention_forward


def test_install_shares_one_slot_mapping_across_the_split():
    first, second = (
        _attention_layer(layer_name="layers.0.self_attn"),
        _attention_layer(layer_name="layers.1.self_attn"),
    )

    mapping = attn_layer.install([first, second])

    assert first.spyre_slots is mapping and second.spyre_slots is mapping


def test_publish_clamps_negative_slots_onto_the_null_block():
    layer = _bound(_attention_layer())
    mapping = attn_layer.install([layer])

    mapping.publish(torch.tensor([-1, 65, -1, 0], dtype=torch.int64))

    ((published, device),) = layer.impl.kv_write_calls
    assert published.tolist() == [0, 65, 0, 0]
    assert device == layer.kv_cache[0].device


def test_publish_before_the_cache_is_bound_is_a_noop():
    layer = _attention_layer()
    mapping = attn_layer.install([layer])

    mapping.publish(torch.tensor([7], dtype=torch.int64))

    assert layer.impl.kv_write_calls == []
    assert mapping.slots is None


def test_publish_builds_the_kv_slot_views_once():
    layer = _bound(_attention_layer())
    mapping = attn_layer.install([layer])

    mapping.publish(torch.tensor([0], dtype=torch.int64))
    mapping.publish(torch.tensor([64], dtype=torch.int64))
    mapping.publish_null(2)

    assert layer.impl.kv_slot_views_calls == 1


def test_publish_null_points_every_token_at_the_null_block():
    layer = _bound(_attention_layer())
    mapping = attn_layer.install([layer])

    mapping.publish_null(5)

    ((published, _),) = layer.impl.kv_write_calls
    assert published.tolist() == [0] * 5
    assert published.dtype == torch.int64


def test_publish_null_slots_reaches_every_installed_holder():
    layers = [_bound(_attention_layer(layer_name=f"layers.{i}.self_attn")) for i in range(2)]
    mappings = [attn_layer.install([layer]) for layer in layers]

    attn_layer.publish_null_slots(3)

    for mapping in mappings:
        assert mapping.slots is not None
        assert mapping.slots.tolist() == [0, 0, 0]


@pytest.fixture
def recorded_op(monkeypatch):
    recorded: dict = {}

    def op(q, k, v, out, layer_name, *, kv_cache_dummy_dep=None):
        recorded.update(q=q, k=k, v=v, out=out, layer_name=layer_name, dep=kv_cache_dummy_dep)
        out.fill_(1.5)

    monkeypatch.setattr(torch.ops.vllm, "unified_attention_with_output", op)
    return recorded


def test_forward_traces_the_kv_write_before_the_attention_op(recorded_op):
    layer = _bound(_attention_layer())
    mapping = attn_layer.install([layer])
    mapping.publish(torch.tensor([0, 64, 128], dtype=torch.int64))
    query, key, value = _qkv()

    output = layer.forward(query, key, value)

    ((updated_layer, k, v, kv_cache, slots),) = layer.impl.do_kv_cache_calls
    assert updated_layer is layer
    assert torch.equal(k, key.view(-1, _NUM_KV_HEADS, _HEAD_SIZE))
    assert kv_cache is layer.kv_cache
    assert torch.equal(slots, layer.impl.kv_write_calls[0][0])
    assert recorded_op["dep"] is layer.impl.dep
    assert output.shape == (3, _NUM_HEADS * _HEAD_SIZE)
    assert torch.all(output == 1.5)


def test_forward_leaves_a_kv_sharing_layer_side_alone(recorded_op):
    layer = _bound(_attention_layer(kv_sharing_target_layer_name="layers.9.self_attn"))
    mapping = attn_layer.install([layer])
    mapping.publish(torch.tensor([0, 64, 128], dtype=torch.int64))
    query, key, value = _qkv()

    layer.forward(query, key, value)

    assert layer.impl.do_kv_cache_calls == []
    assert recorded_op["dep"] is None


def test_forward_without_published_slots_traces_no_kv_write(recorded_op):
    layer = _bound(_attention_layer())
    attn_layer.install([layer])
    query, key, value = _qkv()

    layer.forward(query, key, value)

    assert layer.impl.do_kv_cache_calls == []
    assert recorded_op["dep"] is None


def test_forward_without_key_and_value_traces_no_kv_write(recorded_op):
    layer = _bound(_attention_layer())
    mapping = attn_layer.install([layer])
    mapping.publish(torch.tensor([0, 64, 128], dtype=torch.int64))
    query, _, _ = _qkv()

    layer.forward(query, None, None)

    assert layer.impl.do_kv_cache_calls == []
    assert recorded_op["dep"] is None
    assert recorded_op["k"] is None and recorded_op["v"] is None


def test_forward_stages_the_query_through_the_impl_buffers(recorded_op):
    layer = _bound(_attention_layer(impl=_StagingImpl(rows=3)))
    mapping = attn_layer.install([layer])
    mapping.publish(torch.tensor([0, 64, 128], dtype=torch.int64))
    query, key, value = _qkv()

    output = layer.forward(query, key, value)

    assert recorded_op["q"] is layer.impl.q_buf
    assert torch.equal(layer.impl.q_buf, query.view(-1, _NUM_HEADS, _HEAD_SIZE))
    assert recorded_op["out"] is layer.impl.out_buf
    assert torch.all(output == 1.5)


def test_forward_without_staging_hands_the_query_straight_to_the_op(recorded_op):
    layer = _bound(_attention_layer())
    attn_layer.install([layer])
    query, key, value = _qkv()

    layer.forward(query, key, value)

    assert torch.equal(recorded_op["q"], query.view(-1, _NUM_HEADS, _HEAD_SIZE))

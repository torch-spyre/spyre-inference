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

"""Device-free tests for ``attn_layer``: the traced KV write's staging and ordering.

The KV scatter runs inside the block graph, so the only ordering it can share with the
attention read is the data dependency this module threads through
``unified_attention_with_output``. These tests pin that wiring down with stub layers; the
device-side scatter itself is covered on the card by ``test_spyre_attn.py``.
"""

from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from vllm.v1.attention.backend import AttentionType

from spyre_inference.v1.attention import attn_layer


def _layer(
    impl_spec: list[str] | None = None,
    *,
    attn_type: str = AttentionType.DECODER,
    kv_cache: list[torch.Tensor] | None = None,
    kv_sharing_target_layer_name: str | None = None,
    query_quant: str | None = None,
) -> SimpleNamespace:
    layer = SimpleNamespace()
    layer.attn_type = attn_type
    layer.impl = Mock(spec=impl_spec or ["do_kv_cache_update", "kv_slot_views", "kv_write_index"])
    layer.kv_cache = [] if kv_cache is None else kv_cache
    layer.kv_sharing_target_layer_name = kv_sharing_target_layer_name
    layer.query_quant = query_quant
    layer.num_heads, layer.num_kv_heads = 2, 1
    layer.head_size = layer.head_size_v = 4
    layer.layer_name = "layers.0.self_attn.attn"
    return layer


def _forward(layer: SimpleNamespace):
    return MethodType(attn_layer._spyre_attention_forward, layer)


def _bound_layer(device: str = "cpu") -> SimpleNamespace:
    return _layer(kv_cache=[torch.zeros(1, device=device)])


def _capture_op(seen: list[dict]):
    def op(query, key, value, output, layer_name, **kwargs):
        seen.append(
            {
                "query": query,
                "key": key,
                "value": value,
                "output": output,
                "layer_name": layer_name,
                "kwargs": kwargs,
            }
        )

    return op


def test_publish_clamps_negative_slots_onto_the_null_slot():
    layer = _bound_layer()
    holder = attn_layer.install([layer])
    holder.publish(torch.tensor([-3, 5, -1, 7], dtype=torch.int64))

    published = layer.impl.kv_write_index.call_args.args[0]
    assert torch.equal(published, torch.tensor([0, 5, 0, 7]))
    layer.impl.kv_write_index.assert_called_once()


def test_publish_mirrors_the_slots_onto_device_and_stores_the_write_index():
    layer = _bound_layer()
    index = torch.tensor([[11], [22], [33]])
    layer.impl.kv_write_index.return_value = index
    holder = attn_layer.install([layer])

    holder.publish(torch.tensor([1, 2, 3], dtype=torch.int64))

    assert holder.slots is index
    device = layer.impl.kv_write_index.call_args.args[1]
    assert device == torch.device("cpu")


def test_publish_resolves_the_device_from_the_layers_that_have_a_cache():
    unbound, bound = _layer(), _bound_layer()
    holder = attn_layer.install([unbound, bound])
    holder.publish(torch.tensor([1], dtype=torch.int64))

    bound.impl.kv_slot_views.assert_called_once_with(bound.kv_cache)
    unbound.impl.kv_slot_views.assert_not_called()
    unbound.impl.kv_write_index.assert_not_called()


def test_resolve_device_runs_once_per_holder():
    layer = _bound_layer()
    holder = attn_layer.install([layer])
    holder.publish(torch.tensor([1], dtype=torch.int64))
    holder.publish(torch.tensor([2], dtype=torch.int64))

    layer.impl.kv_slot_views.assert_called_once_with(layer.kv_cache)
    assert layer.impl.kv_write_index.call_count == 2


def test_publish_with_no_bound_cache_writes_nothing():
    layer = _layer()
    holder = attn_layer.install([layer])
    holder.publish(torch.tensor([1], dtype=torch.int64))

    layer.impl.kv_write_index.assert_not_called()
    assert holder.slots is None


def test_publish_null_points_every_slot_at_the_null_block():
    layer = _bound_layer()
    layer.impl.kv_write_index.side_effect = lambda slots, device: slots.clone()
    holder = attn_layer.install([layer])
    holder.publish_null(5)

    published = layer.impl.kv_write_index.call_args.args[0]
    assert torch.equal(published, torch.zeros(5, dtype=torch.int64))
    assert torch.equal(holder.slots, torch.zeros(5, dtype=torch.int64))


def test_publish_null_slots_publishes_to_every_registered_holder(monkeypatch):
    holders = [Mock(spec=attn_layer.SlotMapping) for _ in range(2)]
    monkeypatch.setattr(attn_layer, "_holders", set(holders))

    attn_layer.publish_null_slots(4)

    for holder in holders:
        holder.publish_null.assert_called_once_with(4)


@pytest.mark.parametrize(
    "override",
    [
        {"query_quant": "fp8"},
        {"attn_type": AttentionType.ENCODER_ONLY},
    ],
    ids=["query_quant", "encoder_only"],
)
def test_install_leaves_ineligible_layers_untouched(override):
    layer = _layer(**override)
    attn_layer.install([layer])

    assert not hasattr(layer, "forward")
    assert not hasattr(layer, "spyre_slots")


def test_install_leaves_layers_without_the_paged_impl_untouched():
    layer = _layer(impl_spec=["kv_slot_views", "kv_write_index"])
    attn_layer.install([layer])

    assert not hasattr(layer, "forward")


def test_traced_forward_orders_the_kv_write_before_the_attention_op():
    layer = _layer(kv_cache=[torch.zeros(1)])
    layer.impl.do_kv_cache_update.return_value = "dep"
    holder = attn_layer.install([layer])
    holder.slots = torch.tensor([1, 2, 3])

    seen: list[dict] = []
    with patch.object(
        torch.ops.vllm, "unified_attention_with_output", _capture_op(seen), create=True
    ):
        _forward(layer)(torch.ones(3, 8), torch.ones(3, 4), torch.ones(3, 4))

    key, value = seen[0]["key"], seen[0]["value"]
    assert seen[0]["kwargs"]["kv_cache_dummy_dep"] == "dep"
    update = layer.impl.do_kv_cache_update.call_args.args
    assert update[0] is layer and update[1] is key and update[2] is value
    assert update[3] is layer.kv_cache and update[4] is holder.slots
    assert key.shape == (3, 1, 4) and value.shape == (3, 1, 4)


def test_traced_forward_without_slots_passes_no_dependency():
    layer = _layer(kv_cache=[torch.zeros(1)])
    attn_layer.install([layer])

    seen: list[dict] = []
    with patch.object(
        torch.ops.vllm, "unified_attention_with_output", _capture_op(seen), create=True
    ):
        _forward(layer)(torch.ones(3, 8), torch.ones(3, 4), torch.ones(3, 4))

    layer.impl.do_kv_cache_update.assert_not_called()
    assert seen[0]["kwargs"]["kv_cache_dummy_dep"] is None


def test_traced_forward_without_key_and_value_writes_nothing():
    layer = _layer(kv_cache=[torch.zeros(1)])
    holder = attn_layer.install([layer])
    holder.slots = torch.zeros(3, dtype=torch.int64)

    seen: list[dict] = []
    with patch.object(
        torch.ops.vllm, "unified_attention_with_output", _capture_op(seen), create=True
    ):
        _forward(layer)(torch.ones(3, 8), None, None)

    layer.impl.do_kv_cache_update.assert_not_called()
    assert seen[0]["kwargs"]["kv_cache_dummy_dep"] is None


def test_traced_forward_stages_the_query_and_copies_the_output_back():
    layer = _layer(kv_cache=[torch.zeros(1)])
    staged_query = torch.zeros(8, 2, 4)
    staged_output = torch.zeros(8, 2, 4)
    layer.impl.staging_buffers = MagicMock(return_value=(staged_query, staged_output))
    attn_layer.install([layer])

    seen: list[dict] = []

    def op(query, key, value, output, layer_name, **kwargs):
        assert query is staged_query and output is staged_output
        output.fill_(3.0)
        seen.append(output)

    with patch.object(torch.ops.vllm, "unified_attention_with_output", op, create=True):
        out = _forward(layer)(torch.ones(3, 8), torch.ones(3, 4), torch.ones(3, 4))

    assert torch.equal(staged_query[:3], torch.ones(3, 2, 4))
    assert torch.all(out == 3.0)
    assert out.shape == (3, 8)

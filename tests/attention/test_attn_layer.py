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

"""Host-side tests for the traced KV-write orchestration in ``attn_layer``.

Warmup traces the KV scatter into the block graph only against slots that
``SlotMapping`` publishes, and a dummy run ahead of real inference must point
the scatter at the null block instead of whichever step ran last. Neither path
was covered on its own.
"""

from types import MethodType
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.v1.attention.backend import AttentionType

from spyre_inference.v1.attention import attn_layer

pytestmark = pytest.mark.attention


class _StubAttentionLayer:
    """Enough of `Attention` for `attn_layer.install` to decide and patch."""

    def __init__(self, attn_type: str, bound: bool = True):
        self.attn_type = attn_type
        self.impl = Mock(spec=["do_kv_cache_update", "kv_slot_views", "kv_write_index"])
        self.kv_sharing_target_layer_name = None
        self.query_quant = None
        self.kv_cache = [torch.zeros(1, 1, 2, 4)] if bound else []
        self.num_heads, self.num_kv_heads, self.head_size, self.head_size_v = 2, 1, 4, 4
        self.layer_name = "layers.0.self_attn.attn"


def _forward(layer, query, key, value):
    return MethodType(attn_layer._spyre_attention_forward, layer)(query, key, value)


def _captured_op():
    seen = {}

    def fake(q, k, v, out, name, **kwargs):
        seen["kwargs"] = kwargs

    return seen, fake


def test_publish_mirrors_the_slots_and_clamps_the_null_block():
    layer = _StubAttentionLayer(AttentionType.DECODER)
    written = []
    layer.impl.kv_write_index = MagicMock(
        side_effect=lambda slots, device: written.append((slots, device)) or "mirror"
    )

    holder = attn_layer.install([layer])
    holder.publish(torch.tensor([5, -3, 7]))

    assert holder.slots == "mirror"
    slots, device = written[0]
    assert slots.tolist() == [5, 0, 7]
    assert device == torch.device("cpu")
    layer.impl.kv_slot_views.assert_called_once_with(layer.kv_cache)


def test_publish_binds_the_slot_views_once():
    layer = _StubAttentionLayer(AttentionType.DECODER)
    layer.impl.kv_write_index = MagicMock(return_value="mirror")

    holder = attn_layer.install([layer])
    holder.publish(torch.tensor([1]))
    holder.publish(torch.tensor([2]))

    assert layer.impl.kv_slot_views.call_count == 1


def test_publish_without_a_bound_cache_is_a_noop():
    layer = _StubAttentionLayer(AttentionType.DECODER, bound=False)

    holder = attn_layer.install([layer])
    holder.publish(torch.tensor([1, 2]))

    assert holder.slots is None
    layer.impl.kv_write_index.assert_not_called()
    layer.impl.kv_slot_views.assert_not_called()


def test_resolution_skips_the_unbound_layers_of_a_group():
    unbound = _StubAttentionLayer(AttentionType.DECODER, bound=False)
    bound = _StubAttentionLayer(AttentionType.DECODER)
    bound.impl.kv_write_index = MagicMock(return_value="mirror")

    holder = attn_layer.install([unbound, bound])
    holder.publish(torch.tensor([0]))

    assert holder.slots == "mirror"
    bound.impl.kv_slot_views.assert_called_once_with(bound.kv_cache)
    unbound.impl.kv_slot_views.assert_not_called()


def test_publish_null_targets_the_null_block():
    layer = _StubAttentionLayer(AttentionType.DECODER)
    written = []
    layer.impl.kv_write_index = MagicMock(
        side_effect=lambda slots, device: written.append(slots) or "mirror"
    )

    holder = attn_layer.install([layer])
    holder.publish_null(4)

    assert holder.slots == "mirror"
    assert written[0].tolist() == [0, 0, 0, 0]
    assert written[0].dtype == torch.int64


def test_publish_null_slots_covers_every_installed_holder():
    first = _StubAttentionLayer(AttentionType.DECODER)
    first.impl.kv_write_index = MagicMock(return_value="first")
    second = _StubAttentionLayer(AttentionType.DECODER)
    second.impl.kv_write_index = MagicMock(return_value="second")
    first_holder = attn_layer.install([first])
    second_holder = attn_layer.install([second])

    attn_layer.publish_null_slots(3)

    assert first_holder.slots == "first"
    assert second_holder.slots == "second"
    for impl in (first.impl, second.impl):
        slots = impl.kv_write_index.call_args.args[0]
        assert slots.tolist() == [0, 0, 0]
        assert slots.dtype == torch.int64


def test_publish_null_slots_skips_holders_without_a_bound_cache():
    layer = _StubAttentionLayer(AttentionType.DECODER, bound=False)
    holder = attn_layer.install([layer])

    attn_layer.publish_null_slots(3)

    assert holder.slots is None
    layer.impl.kv_write_index.assert_not_called()


def test_install_skips_layers_with_a_query_quant():
    layer = _StubAttentionLayer(AttentionType.DECODER)
    layer.query_quant = object()

    attn_layer.install([layer])

    assert not hasattr(layer, "spyre_slots")


def test_forward_passes_the_kv_update_result_as_dummy_dep():
    layer = _StubAttentionLayer(AttentionType.DECODER)
    layer.impl.do_kv_cache_update = MagicMock(return_value="dep")
    holder = attn_layer.install([layer])
    holder.slots = torch.tensor([0, 1], dtype=torch.int64)

    seen, fake = _captured_op()
    with patch.object(torch.ops.vllm, "unified_attention_with_output", fake, create=True):
        out = _forward(layer, torch.ones(2, 8), torch.ones(2, 4), torch.ones(2, 4))

    assert seen["kwargs"]["kv_cache_dummy_dep"] == "dep"
    args = layer.impl.do_kv_cache_update.call_args.args
    assert args[0] is layer
    assert args[1].shape == (2, 1, 4)
    assert args[3] is layer.kv_cache
    assert args[4] is holder.slots
    assert out.shape == (2, 8)


def test_forward_without_slots_never_touches_the_cache():
    layer = _StubAttentionLayer(AttentionType.DECODER)
    layer.impl.do_kv_cache_update = MagicMock(return_value="dep")
    holder = attn_layer.install([layer])
    assert holder.slots is None

    seen, fake = _captured_op()
    with patch.object(torch.ops.vllm, "unified_attention_with_output", fake, create=True):
        _forward(layer, torch.ones(2, 8), torch.ones(2, 4), torch.ones(2, 4))

    layer.impl.do_kv_cache_update.assert_not_called()
    assert seen["kwargs"]["kv_cache_dummy_dep"] is None


def test_publish_resolves_a_spyre_cache_device():
    if not spyre_available():
        pytest.skip("needs a Spyre device")
    layer = _StubAttentionLayer(AttentionType.DECODER)
    layer.kv_cache = [torch.zeros(1, 1, 64, 64, dtype=torch.float16, device="spyre")]
    written = []
    layer.impl.kv_write_index = MagicMock(
        side_effect=lambda slots, device: written.append(device) or "mirror"
    )

    holder = attn_layer.install([layer])
    holder.publish(torch.tensor([0]))

    assert [device.type for device in written] == ["spyre"]

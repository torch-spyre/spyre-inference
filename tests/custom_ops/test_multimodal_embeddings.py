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

"""Test the Spyre merge of multimodal embeddings into text embeddings.

`spyre_inference.custom_ops.multimodal_embeddings` monkeypatches vLLM's
`_merge_multimodal_embeddings` because the upstream boolean-mask
`aten::_index_put_impl_` has no Spyre kernel at all. The replacement
scatters on CPU and selects back with `torch.where`. These tests pin that
contract: placement matches the CPU reference exactly, text rows are left
untouched, non-Spyre inputs delegate to the upstream merge, the token-count
mismatch error mirrors upstream's message, and `register()` installs the
patch.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available


def _spyre_device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


def _prompt(mask_rows, num_tokens=12, hidden=64):
    inputs_cpu = torch.arange(num_tokens * hidden, dtype=torch.float32)
    inputs_cpu = (inputs_cpu % 97 - 48).reshape(num_tokens, hidden).to(torch.float16)
    is_multimodal = torch.zeros(num_tokens, dtype=torch.bool)
    is_multimodal[mask_rows] = True
    return inputs_cpu, is_multimodal


def test_cpu_inputs_embeds_delegate_to_the_upstream_merge(default_vllm_config, monkeypatch):
    """CPU tensors go through the unpatched upstream merge untouched."""
    from spyre_inference.custom_ops import multimodal_embeddings

    calls = []
    sentinel = object()

    def fake_orig(inputs_embeds, embeddings, is_multimodal):
        calls.append((inputs_embeds, embeddings, is_multimodal))
        return sentinel

    monkeypatch.setattr(multimodal_embeddings, "_orig_merge_multimodal_embeddings", fake_orig)

    inputs_embeds = torch.randn(4, 64, dtype=torch.float16)
    embeddings = [torch.randn(2, 64, dtype=torch.float16)]
    mask = torch.tensor([True, False, True, False])

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        inputs_embeds, embeddings, mask
    )
    assert out is sentinel
    assert calls == [(inputs_embeds, embeddings, mask)]


def test_empty_multimodal_embeddings_return_inputs_embeds(default_vllm_config):
    """No multimodal rows: the tensor comes back as-is, before any scatter."""
    from spyre_inference.custom_ops import multimodal_embeddings

    dev = _spyre_device()
    inputs_embeds = torch.zeros(4, 64, dtype=torch.float16, device=dev)
    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        inputs_embeds, [], torch.zeros(4, dtype=torch.bool, device=dev)
    )
    assert out is inputs_embeds


@pytest.mark.parametrize("mask_device", ["cpu", "spyre"])
def test_spyre_merge_places_mm_rows(default_vllm_config, mask_device):
    """Masked rows carry the flattened embeddings, text rows are untouched."""
    from spyre_inference.custom_ops import multimodal_embeddings

    dev = _spyre_device()
    inputs_cpu, is_multimodal_cpu = _prompt([1, 2, 3, 7, 8])
    images = [
        torch.randn(3, 64, dtype=torch.float16),
        torch.randn(2, 64, dtype=torch.float16),
    ]

    inputs_embeds = inputs_cpu.to(dev)
    mask = is_multimodal_cpu if mask_device == "cpu" else is_multimodal_cpu.to(dev)

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(inputs_embeds, images, mask)

    assert out.device.type == "spyre" and out.dtype == torch.float16

    flat = torch.cat([img for img in images])
    got = out.cpu()
    # Text rows are small integers, exact in the card's DLFloat16 storage.
    torch.testing.assert_close(got[~is_multimodal_cpu], inputs_cpu[~is_multimodal_cpu], atol=0, rtol=0)
    # MM rows round to DLFloat16 (8 fraction bits) on the way through the card.
    torch.testing.assert_close(got[is_multimodal_cpu], flat, atol=1e-2, rtol=1e-2)


def test_spyre_merge_flattens_nested_embeddings_depth_first(default_vllm_config):
    """Nested lists flatten depth-first, as upstream's `_flatten_embeddings` does."""
    from spyre_inference.custom_ops import multimodal_embeddings

    dev = _spyre_device()
    inputs_cpu, is_multimodal_cpu = _prompt([0, 1, 2, 3])
    a = torch.full((2, 64), 1.0, dtype=torch.float16)
    b = torch.full((1, 64), 2.0, dtype=torch.float16)
    c = torch.full((1, 64), 3.0, dtype=torch.float16)

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        inputs_cpu.to(dev), [[a, b], c], is_multimodal_cpu
    )

    got = out.cpu()[is_multimodal_cpu]
    want = torch.cat([a, b, c])
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_spyre_merge_casts_mm_embeddings_to_inputs_dtype(default_vllm_config):
    """fp32 embeddings are cast down to the activation dtype, as upstream does."""
    from spyre_inference.custom_ops import multimodal_embeddings

    dev = _spyre_device()
    inputs_cpu, is_multimodal_cpu = _prompt([2, 5])
    embeddings = [torch.randn(2, 64, dtype=torch.float32)]

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        inputs_cpu.to(dev), embeddings, is_multimodal_cpu
    )

    assert out.dtype == torch.float16
    torch.testing.assert_close(
        out.cpu()[is_multimodal_cpu], embeddings[0].to(torch.float16), atol=1e-2, rtol=1e-2
    )


def test_spyre_merge_count_mismatch_raises_like_upstream(default_vllm_config):
    """Fewer image rows than placeholders fails with upstream's message."""
    from spyre_inference.custom_ops import multimodal_embeddings

    dev = _spyre_device()
    inputs_cpu, is_multimodal_cpu = _prompt([1, 2, 3])

    with pytest.raises(ValueError, match="multimodal tokens to 3 placeholders"):
        multimodal_embeddings._spyre_merge_multimodal_embeddings(
            inputs_cpu.to(dev), [torch.ones(2, 64, dtype=torch.float16)], is_multimodal_cpu
        )


def test_register_installs_the_spyre_merge(default_vllm_config, monkeypatch):
    """`register()` points vLLM's merge at the Spyre replacement."""
    from vllm.model_executor.models import utils as vllm_utils

    from spyre_inference.custom_ops import multimodal_embeddings

    original = vllm_utils._merge_multimodal_embeddings
    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", original)

    multimodal_embeddings.register()

    assert vllm_utils._merge_multimodal_embeddings is (
        multimodal_embeddings._spyre_merge_multimodal_embeddings
    )

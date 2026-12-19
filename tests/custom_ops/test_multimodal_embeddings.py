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

"""Tests for `spyre_inference/custom_ops/multimodal_embeddings.py`.

The module exists to keep `aten::_index_put_impl_` out of the Spyre graph by
scattering on the host and combining with ``torch.where``. The CPU branch just
delegates to upstream, so the cases that matter run on the card; the rest pin
the delegation and the monkeypatch wiring.
"""

from __future__ import annotations

import pytest
import torch
import vllm.model_executor.models.utils as vllm_utils
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.custom_ops import multimodal_embeddings
from spyre_inference.custom_ops.multimodal_embeddings import (
    _spyre_merge_multimodal_embeddings,
)

HEAD = 64
NUM_TOKENS = 12
MM_ROWS = [1, 2, 3, 7, 8]


def _prompt(mask_rows: list[int] = MM_ROWS, num_tokens: int = NUM_TOKENS):
    is_multimodal = torch.zeros(num_tokens, dtype=torch.bool)
    is_multimodal[mask_rows] = True
    text = torch.randn(num_tokens, HEAD, dtype=torch.float16)
    return text, is_multimodal


def _reference(text_cpu, flat_cpu, mask_cpu):
    out = text_cpu.clone()
    out[mask_cpu] = flat_cpu
    return out


def test_cpu_inputs_delegate_to_upstream_merge():
    """A non-Spyre device takes upstream's in-place merge, not the CPU detour."""
    text, is_multimodal = _prompt()
    images = [torch.randn(3, HEAD, dtype=torch.float16), torch.randn(2, HEAD, dtype=torch.float16)]

    via_upstream = _reference(
        text, torch.cat(images), is_multimodal
    )
    got = _spyre_merge_multimodal_embeddings(text.clone(), images, is_multimodal)
    torch.testing.assert_close(got, via_upstream)


def test_empty_embeddings_returns_input_untouched():
    text, is_multimodal = _prompt()
    assert _spyre_merge_multimodal_embeddings(text, [], is_multimodal) is text


@pytest.mark.parametrize("mask_device", ["cpu", "spyre"])
def test_spyre_places_image_rows_where_upstream_would(mask_device):
    if not spyre_available():
        pytest.skip("Spyre device not available")

    torch.manual_seed(0)
    text, is_multimodal = _prompt()
    # Views into one batched encoder output: each item sits at its own storage
    # offset, the case the CPU flatten exists for (torch-spyre#4449).
    encoder_out = torch.randn(5, HEAD, dtype=torch.float16)
    images = [encoder_out[:3], encoder_out[3:]]

    device = torch.device("spyre")
    text_on_spyre = text.to(device)
    images_on_spyre = [img.to(device) for img in images]
    mask = is_multimodal if mask_device == "cpu" else is_multimodal.to(device)

    got = _spyre_merge_multimodal_embeddings(text_on_spyre, images_on_spyre, mask)

    assert got.device.type == "spyre" and got.dtype == torch.float16
    assert got.shape == text.shape
    want = _reference(text.float(), encoder_out.float(), is_multimodal)
    torch.testing.assert_close(got.cpu().float(), want, atol=1e-2, rtol=1e-2)
    kept = ~is_multimodal
    torch.testing.assert_close(got.cpu()[kept].float(), text[kept].float(), atol=1e-2, rtol=1e-2)


def test_spyre_accepts_a_single_batched_encoder_tensor():
    """A ``[num_images, patches, dim]`` tensor flattens over images in order."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    torch.manual_seed(0)
    text, is_multimodal = _prompt([0, 1, 2, 3], num_tokens=8)
    batched = torch.randn(2, 2, HEAD, dtype=torch.float16)

    device = torch.device("spyre")
    got = _spyre_merge_multimodal_embeddings(
        text.to(device), batched.to(device), is_multimodal.to(device)
    )

    want = _reference(text.float(), batched.flatten(0, -2).float(), is_multimodal)
    torch.testing.assert_close(got.cpu().float(), want, atol=1e-2, rtol=1e-2)


def test_spyre_count_mismatch_raises_upstream_style_error():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    text, is_multimodal = _prompt([0, 1, 2], num_tokens=8)
    device = torch.device("spyre")
    images = [torch.randn(2, HEAD, dtype=torch.float16).to(device)]

    with pytest.raises(ValueError, match="2 multimodal tokens to 3 placeholders"):
        _spyre_merge_multimodal_embeddings(
            text.to(device), images, is_multimodal.to(device)
        )


def test_register_patches_upstream_merge_and_restores():
    original = vllm_utils._merge_multimodal_embeddings
    try:
        multimodal_embeddings.register()
        assert vllm_utils._merge_multimodal_embeddings is _spyre_merge_multimodal_embeddings
    finally:
        vllm_utils._merge_multimodal_embeddings = original

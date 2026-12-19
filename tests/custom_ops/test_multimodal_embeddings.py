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

"""On-card tests for the Spyre `_merge_multimodal_embeddings` replacement.

The host path is upstream vLLM's (boolean-mask index_put, fine on CPU); the Spyre
path places the rows on CPU and recombines on device with `torch.where`, because
`aten::_index_put_impl_` has no Spyre kernel. These tests pin the device path to
upstream's values and pin both failure branches of the guarded scatter. The device
round trip re-rounds fp16 (about half of arbitrary elements come back 1 ulp off),
so the value assertions use a few-ulp tolerance rather than bitwise equality;
placement errors are orders of magnitude larger than that.
"""

from __future__ import annotations

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.custom_ops import multimodal_embeddings
from spyre_inference.custom_ops.multimodal_embeddings import (
    _spyre_merge_multimodal_embeddings,
)

HIDDEN = 8


def _prompt(rows: list[int], num_tokens: int = 12) -> torch.Tensor:
    is_multimodal = torch.zeros(num_tokens, dtype=torch.bool)
    is_multimodal[rows] = True
    return is_multimodal


def _text_embeds(num_tokens: int = 12) -> torch.Tensor:
    gen = torch.Generator().manual_seed(0)
    return torch.randn(num_tokens, HIDDEN, generator=gen, dtype=torch.float16)


def _offset_views() -> list[torch.Tensor]:
    """Per-item embeddings at unaligned storage offsets, as views of the batched
    encoder output arrive (each item starts at its own offset)."""
    gen = torch.Generator().manual_seed(1)
    flat = torch.randn(26, HIDDEN, generator=gen, dtype=torch.float16)
    return [flat[1:4], flat[17:19]]


def test_spyre_merge_matches_upstream_for_several_images():
    """Rows land where upstream's merge puts them, out-of-order placement included."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    device = torch.device("spyre")
    text = _text_embeds()
    images = _offset_views()
    mask = _prompt([1, 2, 3, 7, 8])

    got = _spyre_merge_multimodal_embeddings(
        text.to(device), [img.to(device) for img in images], mask.to(device)
    )

    want = multimodal_embeddings._orig_merge_multimodal_embeddings(
        text.clone(), [img.clone() for img in images], mask.clone()
    )
    assert got.device.type == "spyre"
    assert got.dtype == torch.float16
    torch.testing.assert_close(got.cpu(), want, atol=2e-3, rtol=2e-3)


def test_spyre_merge_empty_embeddings_returns_inputs_unchanged():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    device = torch.device("spyre")
    text = _text_embeds().to(device)
    out = _spyre_merge_multimodal_embeddings(text, [], _prompt([]).to(device))
    assert out is text


def test_spyre_merge_off_device_falls_back_to_upstream():
    """CPU inputs take upstream's merge verbatim, whatever register() did."""
    text = _text_embeds()
    images = _offset_views()
    mask = _prompt([1, 2, 3, 7, 8])
    got = _spyre_merge_multimodal_embeddings(text.clone(), [img.clone() for img in images], mask)
    want = multimodal_embeddings._orig_merge_multimodal_embeddings(
        text.clone(), [img.clone() for img in images], mask.clone()
    )
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_spyre_merge_count_mismatch_raises():
    """More placeholder rows than embedding rows must fail with upstream's message
    shape, not a bare RuntimeError from the scatter."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    device = torch.device("spyre")
    text = _text_embeds().to(device)
    images = [torch.ones(2, HIDDEN, dtype=torch.float16, device=device)]
    with pytest.raises(ValueError, match="2 multimodal tokens to 3 placeholders"):
        _spyre_merge_multimodal_embeddings(text, images, _prompt([1, 2, 3]).to(device))


def test_spyre_merge_shape_mismatch_raises():
    """Counts agree but the hidden width does not: the scatter fails for a reason
    other than the count, so the error is the generic one."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    device = torch.device("spyre")
    text = _text_embeds().to(device)
    images = [torch.ones(2, HIDDEN * 2, dtype=torch.float16, device=device)]
    with pytest.raises(ValueError, match="Error during index put operation"):
        _spyre_merge_multimodal_embeddings(text, images, _prompt([4, 5]).to(device))

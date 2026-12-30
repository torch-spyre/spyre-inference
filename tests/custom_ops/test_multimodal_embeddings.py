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

"""Tests for ``spyre_inference.custom_ops.multimodal_embeddings``.

The on-Spyre path of ``_spyre_merge_multimodal_embeddings`` has no unit coverage:
e2e multimodal runs exercise it only implicitly. It exists because upstream's
merge lowers to ``aten::_index_put_impl_``, which has no Spyre kernel at all.
"""

from __future__ import annotations

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.custom_ops import multimodal_embeddings as mm

HIDDEN = 64  # one fp16 stick
TOKEN_ROWS = 12
MASK_ROWS = [1, 2, 3, 7, 8]


def _mask(device: str | torch.device = "cpu") -> torch.Tensor:
    is_multimodal = torch.zeros(TOKEN_ROWS, dtype=torch.bool)
    is_multimodal[MASK_ROWS] = True
    return is_multimodal.to(device)


def _text_embeds(device: str | torch.device = "cpu") -> torch.Tensor:
    return torch.arange(TOKEN_ROWS * HIDDEN, dtype=torch.float32).reshape(
        TOKEN_ROWS, HIDDEN
    ).div(HIDDEN).to(torch.float16).to(device)


def _images() -> list[torch.Tensor]:
    return [
        torch.randn(3, HIDDEN, dtype=torch.float16),
        torch.randn(2, HIDDEN, dtype=torch.float16),
    ]


@pytest.mark.parametrize("mask_device", ["cpu", "spyre"])
def test_spyre_merge_matches_upstream_cpu_merge(mask_device):
    """Rows land exactly where upstream's CPU merge puts them, for a mask on
    either side of the bus."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    images = _images()
    text = _text_embeds("spyre")
    mask = _mask(mask_device if mask_device == "cpu" else "spyre")

    got = mm._spyre_merge_multimodal_embeddings(text, images, mask)

    want = mm._orig_merge_multimodal_embeddings(
        _text_embeds("cpu"), [img.clone() for img in images], _mask("cpu")
    )
    assert got.device.type == "spyre"
    torch.testing.assert_close(got.cpu(), want, atol=1e-2, rtol=1e-2)


def test_spyre_merge_with_views_at_storage_offsets():
    """Per-item embeddings are views into the batched encoder output, each at its
    own storage offset; the merge must not trip over that."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    big = torch.randn(TOKEN_ROWS, HIDDEN, dtype=torch.float16)
    images = [big[1:4], big[7:9]]  # same views, at MASK_ROWS
    text = _text_embeds("spyre")

    got = mm._spyre_merge_multimodal_embeddings(text, images, _mask("spyre"))

    want = mm._orig_merge_multimodal_embeddings(
        _text_embeds("cpu"), [img.clone() for img in images], _mask("cpu")
    )
    torch.testing.assert_close(got.cpu(), want, atol=1e-2, rtol=1e-2)


def test_spyre_merge_empty_embeddings_returns_input():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    text = _text_embeds("spyre")
    assert mm._spyre_merge_multimodal_embeddings(text, [], _mask("spyre")) is text


def test_spyre_merge_count_mismatch_raises_like_upstream():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    text = _text_embeds("spyre")
    images = [torch.randn(2, HIDDEN, dtype=torch.float16)]  # 2 rows, 5 placeholders
    with pytest.raises(ValueError, match="multimodal tokens to 5 placeholders"):
        mm._spyre_merge_multimodal_embeddings(text, images, _mask("spyre"))


def test_non_spyre_inputs_delegate_to_upstream(monkeypatch):
    """Off Spyre the patch is inert: upstream's own merge runs untouched."""
    calls = []
    sentinel = torch.zeros(1)

    def fake_upstream(inputs_embeds, multimodal_embeddings, is_multimodal):
        calls.append((inputs_embeds, multimodal_embeddings, is_multimodal))
        return sentinel

    monkeypatch.setattr(mm, "_orig_merge_multimodal_embeddings", fake_upstream)

    text = _text_embeds("cpu")
    images = _images()
    mask = _mask("cpu")
    out = mm._spyre_merge_multimodal_embeddings(text, images, mask)

    assert out is sentinel
    assert calls == [(text, images, mask)]


def test_register_installs_spyre_merge():
    """`register()` swaps vLLM's merge for the Spyre one; restore it afterwards."""
    from vllm.model_executor.models import utils as vllm_utils

    original = vllm_utils._merge_multimodal_embeddings
    try:
        mm.register()
        assert vllm_utils._merge_multimodal_embeddings is mm._spyre_merge_multimodal_embeddings
    finally:
        vllm_utils._merge_multimodal_embeddings = original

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

The module monkeypatches vLLM's `_merge_multimodal_embeddings` with a Spyre-safe
merge (CPU scatter + `torch.where`), because `aten::_index_put_impl_` has no Spyre
kernel. Every multimodal step on the card goes through it, and until now only the
CPU passthrough was exercised indirectly.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.custom_ops.utils import register as register_spyre_convert

# Production registers the op at plugin load; the merge routes transfers through it.
register_spyre_convert()

HIDDEN = 128
TOKEN_ROWS = 12
PLACEHOLDERS = [1, 2, 3, 7, 8]


def _text_and_mask():
    text = (torch.arange(TOKEN_ROWS * HIDDEN).reshape(TOKEN_ROWS, HIDDEN) % 17).to(torch.float16)
    mask = torch.zeros(TOKEN_ROWS, dtype=torch.bool)
    mask[PLACEHOLDERS] = True
    return text, mask


def _images():
    return [
        (torch.arange(3 * HIDDEN).reshape(3, HIDDEN) % 13 + 32).to(torch.float16),
        (torch.arange(2 * HIDDEN).reshape(2, HIDDEN) % 11 + 48).to(torch.float16),
    ]


@pytest.fixture()
def spyre_device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


def test_register_binds_the_upstream_name_to_the_spyre_merge():
    from vllm.model_executor.models import utils as vllm_utils

    from spyre_inference.custom_ops import multimodal_embeddings

    multimodal_embeddings.register()
    assert (
        vllm_utils._merge_multimodal_embeddings
        is multimodal_embeddings._spyre_merge_multimodal_embeddings
    )


def test_inputs_embeds_off_spyre_delegate_to_upstream(monkeypatch):
    from spyre_inference.custom_ops import multimodal_embeddings

    sentinel = object()
    seen = {}

    def fake_merge(inputs_embeds, multimodal_embeddings_, is_multimodal):
        seen["args"] = (inputs_embeds, multimodal_embeddings_, is_multimodal)
        return sentinel

    monkeypatch.setattr(
        multimodal_embeddings, "_orig_merge_multimodal_embeddings", fake_merge
    )
    text, mask = _text_and_mask()
    images = _images()
    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(text, images, mask)
    assert out is sentinel
    assert seen["args"] == (text, images, mask)


def test_empty_multimodal_embeddings_returns_inputs_unchanged(spyre_device):
    from spyre_inference.custom_ops.multimodal_embeddings import (
        _spyre_merge_multimodal_embeddings,
    )

    text, mask = _text_and_mask()
    text = text.to(spyre_device)
    mask = mask.to(spyre_device)
    assert _spyre_merge_multimodal_embeddings(text, [], mask) is text


@pytest.mark.parametrize("mm_on_spyre", [False, True], ids=["host", "device"])
@pytest.mark.parametrize("mask_on_spyre", [False, True], ids=["host", "device"])
def test_merge_matches_upstream_for_several_images(
    spyre_device, mm_on_spyre, mask_on_spyre
):
    """Two images' rows, out of order in the prompt, land where upstream's merge puts them,
    and the rest of the text embedding passes through. The mixin models leave the
    embeddings and mask on the host, the generic path moves both to the card; the merge
    must serve both."""
    from spyre_inference.custom_ops import multimodal_embeddings

    text_cpu, mask_cpu = _text_and_mask()
    images_cpu = _images()
    text = text_cpu.to(spyre_device)
    images = [img.to(spyre_device) for img in images_cpu] if mm_on_spyre else images_cpu
    mask = mask_cpu.to(spyre_device) if mask_on_spyre else mask_cpu

    got = multimodal_embeddings._spyre_merge_multimodal_embeddings(text, images, mask)

    want = multimodal_embeddings._orig_merge_multimodal_embeddings(
        text_cpu.clone(), [img.clone() for img in images_cpu], mask_cpu.clone()
    )
    assert got.device.type == "spyre"
    assert got.dtype == text.dtype
    torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)


def test_merge_works_when_the_rows_are_not_stick_aligned(spyre_device):
    """A 32-element row width is not a whole fp16 stick, so ``row_outermost_layout``
    declines to describe it and the result goes back with a plain transfer."""
    from spyre_inference.custom_ops import multimodal_embeddings

    width = 32
    text_cpu = (torch.arange(TOKEN_ROWS * width).reshape(TOKEN_ROWS, width) % 17).to(torch.float16)
    mask_cpu = torch.zeros(TOKEN_ROWS, dtype=torch.bool)
    mask_cpu[[0, 4, 9]] = True
    images_cpu = [(torch.arange(3 * width).reshape(3, width) % 13 + 32).to(torch.float16)]
    text = text_cpu.to(spyre_device)
    images = [img.to(spyre_device) for img in images_cpu]
    mask = mask_cpu.to(spyre_device)

    got = multimodal_embeddings._spyre_merge_multimodal_embeddings(text, images, mask)

    want = multimodal_embeddings._orig_merge_multimodal_embeddings(
        text_cpu.clone(), [img.clone() for img in images_cpu], mask_cpu.clone()
    )
    assert got.device.type == "spyre"
    torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)


def test_count_mismatch_raises_the_upstream_value_error(spyre_device):
    """Fewer image rows than placeholders fails the way upstream's RuntimeError handler
    does, with both counts in the message; upstream's handler cannot compute that
    diagnostic on Spyre (its `sum()` will not lower), so this pins our CPU path."""
    from spyre_inference.custom_ops.multimodal_embeddings import (
        _spyre_merge_multimodal_embeddings,
    )

    text, mask_cpu = _text_and_mask()
    text = text.to(spyre_device)
    mask = mask_cpu.to(spyre_device)
    images = [torch.zeros(2, HIDDEN, dtype=torch.float16, device=spyre_device)]
    with pytest.raises(ValueError, match="2 multimodal tokens to 5 placeholders"):
        _spyre_merge_multimodal_embeddings(text, images, mask)

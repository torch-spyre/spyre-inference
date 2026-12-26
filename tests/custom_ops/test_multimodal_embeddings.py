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

"""The Spyre replacement for vLLM's ``_merge_multimodal_embeddings``.

``aten::_index_put_impl_`` has no Spyre kernel at all, so the merge scatters on
CPU and combines via ``torch.where`` instead. The contract to pin down: rows at
``is_multimodal`` placeholders carry the multimodal embeddings, every other row
is the untouched text embedding, non-Spyre inputs fall back to upstream's
in-place merge, and a placeholder/embedding count mismatch raises the same
``ValueError`` upstream raises.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.model_executor.models import utils as vllm_utils

from spyre_inference.custom_ops import multimodal_embeddings
from spyre_inference.custom_ops.multimodal_embeddings import (
    _spyre_merge_multimodal_embeddings,
)

HIDDEN = 64


def _prompt(mask_rows, num_tokens=12):
    is_multimodal = torch.zeros(num_tokens, dtype=torch.bool)
    is_multimodal[mask_rows] = True
    text = torch.arange(100, 100 + num_tokens * HIDDEN).reshape(num_tokens, HIDDEN)
    return text.to(torch.float16), is_multimodal


def _images():
    return [torch.randn(3, HIDDEN, dtype=torch.float16), torch.randn(2, HIDDEN, dtype=torch.float16)]


def test_register_installs_the_spyre_merge(monkeypatch):
    """``register()`` swaps upstream's merge for the Spyre one; the package does it at import."""
    sentinel = object()
    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", sentinel)

    multimodal_embeddings.register()

    assert vllm_utils._merge_multimodal_embeddings is _spyre_merge_multimodal_embeddings


def test_cpu_inputs_route_to_upstream(monkeypatch):
    """Non-Spyre tensors keep upstream's in-place merge, byte for byte."""
    calls = []

    def fake_upstream(inputs_embeds, mm, mask):
        calls.append((inputs_embeds, mm, mask))
        return inputs_embeds + 1

    monkeypatch.setattr(multimodal_embeddings, "_orig_merge_multimodal_embeddings", fake_upstream)
    text, is_multimodal = _prompt([1, 7])
    mm = _images()[:1]

    out = _spyre_merge_multimodal_embeddings(text, mm, is_multimodal)

    assert calls == [(text, mm, is_multimodal)]
    torch.testing.assert_close(out, text + 1)


def test_empty_embeddings_return_inputs_unchanged():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    device = torch.device("spyre")
    text, is_multimodal = _prompt([0, 1])
    text = text.to(device)

    out = _spyre_merge_multimodal_embeddings(text, [], is_multimodal.to(device))

    assert out is text


def test_spyre_merge_matches_upstream_merge():
    """The Spyre merge must land the same rows upstream lands, in the same order."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    device = torch.device("spyre")
    torch.manual_seed(11)
    text, is_multimodal = _prompt([1, 2, 3, 7, 8])
    images = _images()
    upstream = multimodal_embeddings._orig_merge_multimodal_embeddings(
        text.clone(), [img.clone() for img in images], is_multimodal
    )

    merged = _spyre_merge_multimodal_embeddings(
        text.to(device), [img.to(device) for img in images], is_multimodal.to(device)
    )

    assert merged.device.type == "spyre"
    assert merged.dtype == text.dtype
    # A cpu->spyre->cpu fp16 round trip on the card is not bitwise (one-ulp, both
    # directions), so compare with a tolerance; a row misplacement would be O(1).
    torch.testing.assert_close(merged.cpu().float(), upstream.float(), atol=4e-3, rtol=1e-2)


def test_spyre_merge_keeps_text_rows_and_places_each_embedding():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    device = torch.device("spyre")
    torch.manual_seed(12)
    text, is_multimodal = _prompt([0, 5, 6])
    mm = torch.randn(3, HIDDEN, dtype=torch.float16)

    merged = _spyre_merge_multimodal_embeddings(
        text.to(device), mm.to(device), is_multimodal.to(device)
    ).cpu()

    torch.testing.assert_close(merged[[0, 5, 6]].float(), mm.float(), atol=4e-3, rtol=1e-2)
    keep = ~is_multimodal
    torch.testing.assert_close(merged[keep].float(), text[keep].float(), atol=4e-3, rtol=1e-2)


def test_spyre_merge_does_not_mutate_text_embeddings():
    """Unlike upstream's in-place merge, the Spyre path combines out of place."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    device = torch.device("spyre")
    torch.manual_seed(13)
    text, is_multimodal = _prompt([2, 3])
    before = text.clone()

    _spyre_merge_multimodal_embeddings(
        text.to(device), _images()[:1][0][:2].to(device), is_multimodal.to(device)
    )

    torch.testing.assert_close(text, before, atol=0, rtol=0)


def test_placeholder_count_mismatch_raises_value_error():
    """A placeholder/embedding count mismatch fails with upstream's diagnostic."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    device = torch.device("spyre")
    text, is_multimodal = _prompt([1, 2, 3])

    with pytest.raises(ValueError, match=r"multimodal tokens to 3 placeholders"):
        _spyre_merge_multimodal_embeddings(
            text.to(device), _images()[:1][0][:2].to(device), is_multimodal.to(device)
        )


def test_more_embeddings_than_placeholders_raises_value_error():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    device = torch.device("spyre")
    text, is_multimodal = _prompt([1])

    with pytest.raises(ValueError, match=r"multimodal tokens to 1 placeholders"):
        _spyre_merge_multimodal_embeddings(
            text.to(device), _images()[0].to(device), is_multimodal.to(device)
        )

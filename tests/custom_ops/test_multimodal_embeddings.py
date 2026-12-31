# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law and agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the Spyre ``_merge_multimodal_embeddings`` replacement.

vLLM's merge scatters through a boolean-mask ``index_put``, which has no Spyre
kernel; the replacement scatters on CPU and combines with ``torch.where``. The
on-card cases compare against upstream's merge run on CPU.
"""

from __future__ import annotations

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.model_executor.models import utils as vllm_utils

from spyre_inference.custom_ops import multimodal_embeddings
from spyre_inference.custom_ops.multimodal_embeddings import (
    _spyre_merge_multimodal_embeddings,
)
from spyre_inference.custom_ops.utils import register as register_spyre_convert

register_spyre_convert()

_HIDDEN = 64
_PLACEHOLDERS = [1, 2, 3, 7, 8]


def _case(mm_dtype=torch.float16):
    torch.manual_seed(0)
    num_tokens = 12
    text = torch.randn(num_tokens, _HIDDEN, dtype=torch.float16)
    is_multimodal = torch.zeros(num_tokens, dtype=torch.bool)
    is_multimodal[_PLACEHOLDERS] = True
    mm = [
        torch.randn(3, _HIDDEN, dtype=torch.float16),
        torch.randn(2, _HIDDEN, dtype=torch.float16),
    ]
    return text, [m.to(mm_dtype) for m in mm], is_multimodal


def _upstream_merge(text, mm, mask):
    # The unpatched upstream merge, captured at import time.
    return multimodal_embeddings._orig_merge_multimodal_embeddings(text.clone(), mm, mask.clone())


@pytest.mark.parametrize("mm_dtype", [torch.float16, torch.float32])
def test_spyre_merge_matches_upstream_on_card(mm_dtype):
    """Two images, out of order in the prompt, land where upstream's merge puts them."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    text, mm, mask = _case(mm_dtype)
    device = torch.device("spyre")
    got = _spyre_merge_multimodal_embeddings(
        text.to(device),
        [m.to(device) for m in mm],
        mask.to(device),
    )

    want = _upstream_merge(text, [m.clone() for m in mm], mask)
    # The card round-trips fp16 with sub-ulp drift; placement is what matters.
    torch.testing.assert_close(got.cpu(), want, atol=2e-3, rtol=2e-3)


def test_spyre_merge_empty_embeddings_returns_inputs():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    text, _, mask = _case()
    inputs = text.to(torch.device("spyre"))
    assert _spyre_merge_multimodal_embeddings(inputs, [], mask.to(inputs.device)) is inputs


def test_spyre_merge_count_mismatch_raises_on_card():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    text, _, mask = _case()
    device = torch.device("spyre")
    mm = [torch.randn(2, _HIDDEN, dtype=torch.float16, device=device),
          torch.randn(1, _HIDDEN, dtype=torch.float16, device=device)]
    wider = torch.zeros(12, dtype=torch.bool)
    wider[[0, 1, 2, 3]] = True

    with pytest.raises(ValueError, match=r"3 multimodal tokens to 4 placeholders"):
        _spyre_merge_multimodal_embeddings(text.to(device), mm, wider.to(device))


def test_non_spyre_device_delegates_to_upstream(monkeypatch):
    calls = []

    def fake_merge(inputs_embeds, multimodal_embeddings, is_multimodal):
        calls.append((inputs_embeds, multimodal_embeddings, is_multimodal))
        return "upstream-result"

    monkeypatch.setattr(
        multimodal_embeddings, "_orig_merge_multimodal_embeddings", fake_merge
    )
    text, mm, mask = _case()

    got = _spyre_merge_multimodal_embeddings(text, mm, mask)

    assert got == "upstream-result"
    assert calls == [(text, mm, mask)]


def test_register_patches_vllm_merge(monkeypatch):
    monkeypatch.setattr(
        vllm_utils, "_merge_multimodal_embeddings", "sentinel-original"
    )

    multimodal_embeddings.register()

    assert vllm_utils._merge_multimodal_embeddings is _spyre_merge_multimodal_embeddings


def test_registered_patch_merges_on_card(monkeypatch):
    """Through the patched symbol, a Spyre merge produces upstream's result."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    original = vllm_utils._merge_multimodal_embeddings
    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", original)
    multimodal_embeddings.register()

    text, mm, mask = _case()
    device = torch.device("spyre")
    got = vllm_utils._merge_multimodal_embeddings(
        text.to(device),
        [m.to(device) for m in mm],
        mask.to(device),
    )

    want = _upstream_merge(text, [m.clone() for m in mm], mask)
    # The card round-trips fp16 with sub-ulp drift; placement is what matters.
    torch.testing.assert_close(got.cpu(), want, atol=2e-3, rtol=2e-3)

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

"""Tests for the Spyre branch of custom_ops/multimodal_embeddings.py.

Upstream's bool-mask index_put has no Spyre kernel, so the module patches
``vllm._merge_multimodal_embeddings`` with a CPU scatter and a ``torch.where``
combine. The placement semantics of that path are what every multimodal
model (CLIP, gemma4, pixtral, granite4_vision) relies on, and nothing else
exercises them: the vision-graph tests run CPU fakes, the probes assert the
missing kernel, e2e only sees final logits.
"""

from __future__ import annotations

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.custom_ops.multimodal_embeddings import (
    _spyre_merge_multimodal_embeddings,
)

_HIDDEN = 64

# Spyre fp16 transfers are not bitwise (observed ~1 ulp per hop), so value
# comparisons use the same 1e-2 tolerance as test_convert_utils' roundtrip
# checks; placement semantics are still exact at that tolerance.
_TOL = {"atol": 1e-2, "rtol": 1e-2}


@pytest.fixture()
def spyre_device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


def _rows(*shapes, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(*shape, generator=g).to(torch.float16) for shape in shapes]


def _mask(rows, num_tokens):
    mask = torch.zeros(num_tokens, dtype=torch.bool)
    mask[list(rows)] = True
    return mask


def test_spyre_merge_places_mm_rows_and_keeps_text_rows(spyre_device):
    text, mm_a, mm_b = _rows((8, _HIDDEN), (3, _HIDDEN), (2, _HIDDEN), seed=1)
    mask = _mask([1, 2, 5, 6, 7], 8)
    out = _spyre_merge_multimodal_embeddings(
        text.to(spyre_device),
        [mm_a.to(spyre_device), mm_b.to(spyre_device)],
        mask.to(spyre_device),
    )
    assert out.device.type == "spyre"
    flat_mm = torch.cat([mm_a, mm_b])
    want = text.clone()
    want[mask] = flat_mm
    assert out.dtype == torch.float16
    torch.testing.assert_close(out.cpu(), want, **_TOL)


def test_spyre_merge_out_of_order_mask_rows(spyre_device):
    text, mm_a, mm_b = _rows((12, _HIDDEN), (2, _HIDDEN), (3, _HIDDEN), seed=2)
    # Placeholders not in prompt order: mm rows fill the mask in flat order.
    mask = _mask([7, 8, 2, 9, 0], 12)
    out = _spyre_merge_multimodal_embeddings(
        text.to(spyre_device),
        [mm_a.to(spyre_device), mm_b.to(spyre_device)],
        mask.to(spyre_device),
    )
    want = text.clone()
    want[mask] = torch.cat([mm_a, mm_b])
    assert out.dtype == torch.float16
    torch.testing.assert_close(out.cpu(), want, **_TOL)


def test_spyre_merge_accepts_nested_tuple_of_embeddings(spyre_device):
    text, mm_a, mm_b = _rows((6, _HIDDEN), (1, _HIDDEN), (2, _HIDDEN), seed=3)
    mask = _mask([0, 3, 4], 6)
    out = _spyre_merge_multimodal_embeddings(
        text.to(spyre_device),
        (mm_a.to(spyre_device), mm_b.to(spyre_device)),
        mask.to(spyre_device),
    )
    want = text.clone()
    want[mask] = torch.cat([mm_a, mm_b])
    assert out.dtype == torch.float16
    torch.testing.assert_close(out.cpu(), want, **_TOL)


def test_spyre_merge_empty_embeddings_returns_inputs_unchanged(spyre_device):
    text = _rows((4, _HIDDEN), seed=4)[0].to(spyre_device)
    mask = torch.ones(4, dtype=torch.bool, device=spyre_device)
    assert _spyre_merge_multimodal_embeddings(text, [], mask) is text


def test_spyre_merge_count_mismatch_raises_value_error(spyre_device):
    text, mm = _rows((8, _HIDDEN), (2, _HIDDEN), seed=5)
    mask = _mask([0, 1, 2], 8)
    with pytest.raises(ValueError, match="multimodal tokens"):
        _spyre_merge_multimodal_embeddings(
            text.to(spyre_device), [mm.to(spyre_device)], mask.to(spyre_device)
        )


def test_off_device_inputs_delegate_to_upstream_merge():
    # Upstream's merge updates inputs_embeds in place and returns the same
    # tensor; the Spyre path always builds a new one. Identity pins the
    # delegation.
    text, mm = _rows((4, 8), (2, 8), seed=6)
    mask = _mask([1, 3], 4)
    got = _spyre_merge_multimodal_embeddings(text, [mm], mask)
    assert got is text
    torch.testing.assert_close(text[mask], mm, atol=0, rtol=0)

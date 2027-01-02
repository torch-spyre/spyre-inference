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

"""Tests for the Spyre ``_merge_multimodal_embeddings`` workaround.

vLLM's ``_merge_multimodal_embeddings`` scatters MM embeddings with a boolean
``index_put``, which has no Spyre kernel. The Spyre replacement flattens the MM
embeddings on CPU, scatters there, and ``torch.where``s the result back onto the
device-resident text embeddings. These tests pin the placement math against the
upstream CPU reference, the dtype cast of the MM embeddings, the token-count
mismatch error, and the CPU fallback for non-Spyre inputs.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

TOKENS, HIDDEN = 8, 64
MASK_POS = (1, 3, 6)  # three placeholder rows


def _inputs():
    torch.manual_seed(0)
    text = torch.randn(TOKENS, HIDDEN, dtype=torch.float16)
    mask = torch.zeros(TOKENS, dtype=torch.bool)
    mask[list(MASK_POS)] = True
    torch.manual_seed(1)
    # Two "images" of 2 + 1 tokens; split exercises NestedTensors flattening.
    mm = [
        torch.randn(2, HIDDEN, dtype=torch.float32),
        torch.randn(1, HIDDEN, dtype=torch.float32),
    ]
    return text, mask, mm


def _reference(text, mask, mm):
    from vllm.model_executor.models.utils import _flatten_embeddings

    expected = text.clone()
    expected[mask] = _flatten_embeddings(mm).to(torch.float16)
    return expected


def test_non_spyre_inputs_delegate_to_upstream(monkeypatch):
    from spyre_inference.custom_ops import multimodal_embeddings as spyre_mm

    called = {}

    def sentinel(inputs_embeds, embeddings, is_multimodal):
        called["args"] = (inputs_embeds, embeddings, is_multimodal)
        return "upstream-result"

    monkeypatch.setattr(spyre_mm, "_orig_merge_multimodal_embeddings", sentinel)
    text, mask, mm = _inputs()
    out = spyre_mm._spyre_merge_multimodal_embeddings(text, mm, mask)
    assert out == "upstream-result"
    assert called["args"][0] is text
    assert called["args"][2] is mask


def test_empty_embeddings_return_inputs_unchanged():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops import multimodal_embeddings as spyre_mm
    from spyre_inference.custom_ops.utils import convert

    text, mask, _ = _inputs()
    text_spyre = convert(text, device="spyre")
    mask_spyre = convert(mask, device="spyre")
    assert spyre_mm._spyre_merge_multimodal_embeddings(text_spyre, [], mask_spyre) is text_spyre


def test_spyre_merge_matches_upstream_reference():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops import multimodal_embeddings as spyre_mm
    from spyre_inference.custom_ops.utils import convert

    text, mask, mm = _inputs()
    expected = _reference(text, mask, mm)

    actual = spyre_mm._spyre_merge_multimodal_embeddings(
        convert(text, device="spyre"),
        mm,
        convert(mask, device="spyre"),
    )

    assert actual.device.type == "spyre"
    assert actual.dtype == torch.float16
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-3, rtol=1e-3)


def test_spyre_merge_leaves_non_placeholder_rows_alone():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops import multimodal_embeddings as spyre_mm
    from spyre_inference.custom_ops.utils import convert

    text, mask, mm = _inputs()
    actual = spyre_mm._spyre_merge_multimodal_embeddings(
        convert(text, device="spyre"),
        mm,
        convert(mask, device="spyre"),
    ).cpu()

    keep = ~mask
    # The device roundtrip can land 1 fp16 ulp off; what matters is the rows are
    # the text embeddings, not the MM rows.
    torch.testing.assert_close(actual[keep], text[keep], atol=2e-3, rtol=1e-3)


def test_spyre_merge_token_count_mismatch_raises_value_error():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops import multimodal_embeddings as spyre_mm
    from spyre_inference.custom_ops.utils import convert

    text, mask, _ = _inputs()
    short = [torch.randn(2, HIDDEN, dtype=torch.float16)]  # 2 tokens, mask wants 3

    with pytest.raises(ValueError, match="Attempted to assign"):
        spyre_mm._spyre_merge_multimodal_embeddings(
            convert(text, device="spyre"),
            short,
            convert(mask, device="spyre"),
        )


def test_spyre_merge_accepts_device_resident_mm_embeddings():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops import multimodal_embeddings as spyre_mm
    from spyre_inference.custom_ops.utils import convert

    text, mask, mm = _inputs()
    mm_spyre = [convert(t, device="spyre") for t in mm]
    expected = _reference(text, mask, mm)

    actual = spyre_mm._spyre_merge_multimodal_embeddings(
        convert(text, device="spyre"),
        mm_spyre,
        convert(mask, device="spyre"),
    )

    torch.testing.assert_close(actual.cpu(), expected, atol=1e-3, rtol=1e-3)


def test_register_patches_vllm_merge(monkeypatch):
    from vllm.model_executor.models import utils as vllm_utils

    from spyre_inference.custom_ops import multimodal_embeddings as spyre_mm

    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", lambda *a: None)
    spyre_mm.register()
    assert vllm_utils._merge_multimodal_embeddings is spyre_mm._spyre_merge_multimodal_embeddings

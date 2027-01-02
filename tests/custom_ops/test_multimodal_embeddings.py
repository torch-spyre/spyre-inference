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

"""Tests for the Spyre ``_merge_multimodal_embeddings`` replacement.

The workaround (custom_ops/multimodal_embeddings.py) moves the boolean-mask
scatter to the host and combines the result with ``torch.where``, because
``aten::_index_put_impl_`` has no Spyre kernel. The multimodal e2e tests reach
it, but nothing pins the module's own branches: the CPU passthrough, the
restickify and dense-layout conversions, the dtype cast of the embeddings, the
empty-input shortcut and the two ``ValueError`` arms.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.model_executor.models import utils as vllm_utils

from spyre_inference.custom_ops import multimodal_embeddings as sp
from spyre_inference.custom_ops.utils import convert

HIDDEN = 64
NUM_TOKENS = 6
MASK_ROWS = [1, 3, 4]


def _inputs(hidden=HIDDEN, dtype=torch.float16, seed=0):
    torch.manual_seed(seed)
    return torch.randn(NUM_TOKENS, hidden, dtype=dtype)


def _mask(rows=MASK_ROWS):
    mask = torch.zeros(NUM_TOKENS, dtype=torch.bool)
    mask[rows] = True
    return mask


def _mm(shapes, hidden=HIDDEN, dtype=torch.float16, seed=1):
    torch.manual_seed(seed)
    return [torch.randn(rows, hidden, dtype=dtype) for rows in shapes]


def _expected(inputs, mm, mask):
    expected = inputs.clone()
    expected[mask] = torch.cat([m.flatten(0, -2) for m in mm]).to(inputs.dtype)
    return expected


def test_non_spyre_inputs_follow_the_upstream_merge():
    """CPU inputs take the upstream path: same object back, updated in place."""
    inputs = _inputs()
    mask = _mask()
    mm = _mm([2, 1])

    out = sp._spyre_merge_multimodal_embeddings(inputs, mm, mask)

    assert out is inputs
    torch.testing.assert_close(out, _expected(inputs, mm, mask))


@pytest.mark.parametrize(
    "empty", [pytest.param([], id="list"), pytest.param(torch.empty(0, HIDDEN), id="tensor")]
)
def test_empty_mm_embeddings_return_the_inputs(empty):
    inputs = _inputs()
    out = sp._spyre_merge_multimodal_embeddings(inputs, empty, _mask())
    assert out is inputs


@pytest.mark.parametrize(
    "hidden", [pytest.param(HIDDEN, id="full_stick"), pytest.param(32, id="dense_layout")]
)
def test_spyre_merge_places_mm_rows(hidden):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs(hidden=hidden)
    mask = _mask()
    mm = _mm([2, 1], hidden=hidden)
    inputs_spyre = convert(inputs, device="spyre")

    out = sp._spyre_merge_multimodal_embeddings(inputs_spyre, mm, mask)

    assert out.device.type == "spyre"
    assert out.dtype == torch.float16
    torch.testing.assert_close(out.cpu(), _expected(inputs, mm, mask))


def test_spyre_merge_casts_mm_embeddings_to_the_inputs_dtype():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs()
    mask = _mask()
    mm = _mm([2, 1], dtype=torch.float32)

    out = sp._spyre_merge_multimodal_embeddings(convert(inputs, device="spyre"), mm, mask)

    assert out.dtype == torch.float16
    torch.testing.assert_close(out.cpu(), _expected(inputs, mm, mask))


def test_spyre_merge_empty_embeddings_return_the_inputs():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs()
    inputs_spyre = convert(inputs, device="spyre")

    out = sp._spyre_merge_multimodal_embeddings(inputs_spyre, [], _mask())

    assert out is inputs_spyre


def test_spyre_merge_with_fewer_mm_tokens_than_placeholders_raises():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs()
    mm = _mm([5])

    with pytest.raises(ValueError, match="multimodal tokens to 3 placeholders"):
        sp._spyre_merge_multimodal_embeddings(convert(inputs, device="spyre"), mm, _mask([0, 2, 5]))


def test_spyre_merge_reports_the_token_count_expression():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs()
    # 1 + 2 = 3 embeddings, two placeholders.
    mm = _mm([1, 2])

    with pytest.raises(ValueError, match=r"1 \+ 2 = 3"):
        sp._spyre_merge_multimodal_embeddings(convert(inputs, device="spyre"), mm, _mask([0, 2]))


def test_spyre_merge_with_mismatched_hidden_raises_the_generic_error():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs()
    # Count matches the three placeholders, but the hidden width does not.
    mm = _mm([3], hidden=32)

    with pytest.raises(ValueError, match="Error during index put operation"):
        sp._spyre_merge_multimodal_embeddings(convert(inputs, device="spyre"), mm, _mask())


def test_register_replaces_the_vllm_merge(monkeypatch):
    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", "SENTINEL")

    sp.register()

    assert vllm_utils._merge_multimodal_embeddings is sp._spyre_merge_multimodal_embeddings

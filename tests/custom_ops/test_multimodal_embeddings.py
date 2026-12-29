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

"""Spyre replacement for vLLM's ``_merge_multimodal_embeddings``.

The upstream op lowers ``aten::_index_put_impl_``, which has no Spyre kernel, so
``custom_ops.multimodal_embeddings`` places the multimodal rows on CPU and combines
with ``torch.where``. These tests pin that behavior: the placement is exact, the
text rows are untouched, and a placeholder/embedding count mismatch raises the
same ValueError upstream raises.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.custom_ops import multimodal_embeddings
from spyre_inference.custom_ops.multimodal_embeddings import (
    _spyre_merge_multimodal_embeddings,
)

_HIDDEN = 64


def _inputs(num_tokens=6, hidden=_HIDDEN, dtype=torch.float16):
    torch.manual_seed(0)
    return torch.randn(num_tokens, hidden, dtype=dtype)


def _mask(num_tokens, positions):
    mask = torch.zeros(num_tokens, dtype=torch.bool)
    mask[list(positions)] = True
    return mask


def test_passthrough_on_host_matches_upstream():
    """A CPU merge calls upstream's op, which scatters in place and returns its input."""
    inputs = _inputs()
    before = inputs.clone()
    mm = [torch.randn(2, _HIDDEN, dtype=torch.float16)]
    mask = _mask(inputs.shape[0], [1, 4])

    out = _spyre_merge_multimodal_embeddings(inputs, mm, mask)

    assert out is inputs
    torch.testing.assert_close(inputs[mask], mm[0])
    assert torch.equal(inputs[~mask], before[~mask])


def test_empty_multimodal_embeddings_return_inputs():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs().to("spyre")

    out = _spyre_merge_multimodal_embeddings(inputs, [], _mask(inputs.shape[0], [0]).to("spyre"))

    assert out is inputs


def test_spyre_merge_places_rows_and_keeps_text_tokens():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs().to("spyre")
    before = inputs.cpu().clone()
    mask = _mask(inputs.shape[0], [0, 3, 5])
    mm = [torch.randn(1, _HIDDEN, dtype=torch.float16), torch.randn(2, _HIDDEN, dtype=torch.float16)]
    flat = torch.cat(mm)

    out = _spyre_merge_multimodal_embeddings(inputs, mm, mask.to("spyre"))

    assert out.device.type == "spyre"
    assert out.dtype == inputs.dtype
    assert out.shape == inputs.shape
    merged = out.cpu()
    torch.testing.assert_close(merged[mask], flat)
    assert torch.equal(merged[~mask], before[~mask])


def test_spyre_merge_accepts_a_single_batched_embedding_tensor():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs().to("spyre")
    before = inputs.cpu().clone()
    mask = _mask(inputs.shape[0], [2, 4])
    batched = torch.randn(1, 2, _HIDDEN, dtype=torch.float16)

    out = _spyre_merge_multimodal_embeddings(inputs, batched, mask.to("spyre"))

    merged = out.cpu()
    torch.testing.assert_close(merged[mask], batched.flatten(0, -2))
    assert torch.equal(merged[~mask], before[~mask])


def test_spyre_merge_handles_per_item_views_at_storage_offsets():
    """Per-item embeddings are views into the batched encoder output at nonzero offsets."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs().to("spyre")
    before = inputs.cpu().clone()
    mask = _mask(inputs.shape[0], [1, 2])
    batched = torch.randn(4, _HIDDEN, dtype=torch.float16)
    mm = [batched[1:2], batched[3:4]]

    out = _spyre_merge_multimodal_embeddings(inputs, mm, mask.to("spyre"))

    merged = out.cpu()
    torch.testing.assert_close(merged[mask], torch.cat([batched[1:2], batched[3:4]]))
    assert torch.equal(merged[~mask], before[~mask])


def test_spyre_merge_casts_embeddings_to_the_input_dtype():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs(dtype=torch.float16).to("spyre")
    mask = _mask(inputs.shape[0], [0, 1])
    mm = [torch.randn(2, _HIDDEN, dtype=torch.float32)]

    out = _spyre_merge_multimodal_embeddings(inputs, mm, mask.to("spyre"))

    assert out.dtype == torch.float16
    torch.testing.assert_close(out.cpu()[mask], mm[0].half())


def test_token_count_mismatch_raises_upstream_style_value_error():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs().to("spyre")
    mask = _mask(inputs.shape[0], [0, 1])
    mm = [torch.randn(3, _HIDDEN, dtype=torch.float16)]

    with pytest.raises(ValueError, match=r"multimodal tokens to 2 placeholders"):
        _spyre_merge_multimodal_embeddings(inputs, mm, mask.to("spyre"))


def test_index_put_failure_without_count_mismatch_raises_generic_value_error(monkeypatch):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    import vllm.model_executor.models.utils as vllm_utils

    inputs = _inputs().to("spyre")
    mask = _mask(inputs.shape[0], [0, 1])
    mm = [torch.randn(2, _HIDDEN, dtype=torch.float16)]
    # A 1-D "flat" tensor passes the count check (len == 2) but cannot broadcast
    # into the [2, hidden] scatter target, forcing the scatter itself to fail.
    monkeypatch.setattr(vllm_utils, "_flatten_embeddings", lambda _: torch.tensor([1.0, 2.0]))

    with pytest.raises(ValueError, match="Error during index put operation"):
        _spyre_merge_multimodal_embeddings(inputs, mm, mask.to("spyre"))


def test_register_replaces_vllm_merge(monkeypatch):
    import vllm.model_executor.models.utils as vllm_utils

    sentinel = object()
    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", sentinel)

    multimodal_embeddings.register()

    assert vllm_utils._merge_multimodal_embeddings is (
        multimodal_embeddings._spyre_merge_multimodal_embeddings
    )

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

"""Test the Spyre-safe ``_merge_multimodal_embeddings`` replacement.

The upstream merge scatters with a boolean-mask ``index_put_``, which has no
Spyre kernel, so ``custom_ops.multimodal_embeddings`` does the placement on
CPU and combines with a ``torch.where`` on device. These tests cover that
device path directly; the CPU path is just a delegation to upstream.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

HIDDEN = 64


def _prompt(mask_rows: list[int], num_tokens: int = 12):
    is_multimodal = torch.zeros(num_tokens, dtype=torch.bool)
    is_multimodal[mask_rows] = True
    inputs_embeds = torch.randn(num_tokens, HIDDEN, dtype=torch.float16)
    return inputs_embeds, is_multimodal


def _reference_merge(inputs_embeds, multimodal_embeddings, is_multimodal):
    from vllm.model_executor.models.utils import _flatten_embeddings

    expected = inputs_embeds.clone()
    flat = _flatten_embeddings([e.cpu() for e in multimodal_embeddings]).to(expected.dtype)
    expected[is_multimodal.cpu()] = flat
    return expected


def test_non_spyre_delegates_to_upstream(monkeypatch):
    """CPU inputs take upstream's in-place path untouched."""
    from spyre_inference.custom_ops import multimodal_embeddings

    calls = []

    def fake_upstream(inputs_embeds, multimodal_embeddings, is_multimodal):
        calls.append((inputs_embeds, multimodal_embeddings, is_multimodal))
        return "sentinel"

    monkeypatch.setattr(multimodal_embeddings, "_orig_merge_multimodal_embeddings", fake_upstream)

    inputs_embeds, is_multimodal = _prompt([1, 2])
    images = [torch.randn(2, HIDDEN, dtype=torch.float16)]
    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        inputs_embeds, images, is_multimodal
    )

    assert out == "sentinel"
    assert calls == [(inputs_embeds, images, is_multimodal)]


def test_empty_multimodal_embeddings_return_inputs_embeds(default_vllm_config):
    """No image tokens: the merge is a no-op that hands the tensor back."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    from spyre_inference.custom_ops import multimodal_embeddings

    inputs_embeds = torch.randn(12, HIDDEN, dtype=torch.float16, device="spyre")
    is_multimodal = torch.zeros(12, dtype=torch.bool, device="spyre")
    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        inputs_embeds, [], is_multimodal
    )

    assert out is inputs_embeds


def test_merge_places_embeddings_on_spyre(default_vllm_config):
    """Rows land where the mask says, out of order, and text rows pass through."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    from spyre_inference.custom_ops import multimodal_embeddings

    inputs_embeds, is_multimodal = _prompt([1, 2, 3, 7, 8])
    images = [
        torch.randn(3, HIDDEN, dtype=torch.float16),
        torch.randn(2, HIDDEN, dtype=torch.float16),
    ]
    expected = _reference_merge(inputs_embeds, images, is_multimodal)

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        inputs_embeds.to("spyre"),
        [image.to("spyre") for image in images],
        is_multimodal.to("spyre"),
    )

    assert out.device.type == "spyre" and out.dtype == torch.float16
    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)


def test_merge_accepts_mask_on_cpu(default_vllm_config):
    """A host-side mask merges the same; only the placement moves."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    from spyre_inference.custom_ops import multimodal_embeddings

    inputs_embeds, is_multimodal = _prompt([4, 5])
    images = [torch.randn(2, HIDDEN, dtype=torch.float16)]
    expected = _reference_merge(inputs_embeds, images, is_multimodal)

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        inputs_embeds.to("spyre"),
        [image.to("spyre") for image in images],
        is_multimodal,
    )

    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)


def test_merge_flattens_views_at_storage_offsets(default_vllm_config):
    """Encoder rows are views into one batched output at nonzero offsets; the
    flatten happens on CPU so it does not recompile per offset (torch-spyre#4449)."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    from spyre_inference.custom_ops import multimodal_embeddings

    inputs_embeds, is_multimodal = _prompt([0, 6, 7, 11])
    encoder_out = torch.randn(4, HIDDEN, dtype=torch.float16).to("spyre")
    views = [encoder_out[:1], encoder_out[1:]]
    expected = _reference_merge(
        inputs_embeds, [encoder_out.cpu()[:1], encoder_out.cpu()[1:]], is_multimodal
    )

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        inputs_embeds.to("spyre"), views, is_multimodal.to("spyre")
    )

    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)


def test_merge_accepts_nested_embedding_lists(default_vllm_config):
    """NestedTensors nests arbitrarily; the flatten walks the whole tree."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    from spyre_inference.custom_ops import multimodal_embeddings

    inputs_embeds, is_multimodal = _prompt([2, 3, 4, 9])
    parts = [
        torch.randn(2, HIDDEN, dtype=torch.float16),
        torch.randn(1, HIDDEN, dtype=torch.float16),
        torch.randn(1, HIDDEN, dtype=torch.float16),
    ]
    nested = [[parts[0].to("spyre"), [parts[1].to("spyre")]], parts[2].to("spyre")]
    expected = _reference_merge(inputs_embeds, [torch.cat(parts)], is_multimodal)

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        inputs_embeds.to("spyre"), nested, is_multimodal.to("spyre")
    )

    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)


def test_merge_count_mismatch_raises_with_expression(default_vllm_config):
    """Fewer embedding rows than placeholders fails with upstream's count message."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    from spyre_inference.custom_ops import multimodal_embeddings

    inputs_embeds, is_multimodal = _prompt([0, 4, 8])
    images = [torch.randn(2, HIDDEN, dtype=torch.float16).to("spyre")]

    with pytest.raises(ValueError, match="2 multimodal tokens to 3 placeholders"):
        multimodal_embeddings._spyre_merge_multimodal_embeddings(
            inputs_embeds.to("spyre"), images, is_multimodal.to("spyre")
        )


def test_register_patches_vllm_merge(monkeypatch):
    """register() swaps in the Spyre replacement; the monkeypatch is global,
    so the test restores whatever it found."""
    from vllm.model_executor.models import utils as vllm_utils

    from spyre_inference.custom_ops import multimodal_embeddings

    sentinel = object()
    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", sentinel)

    multimodal_embeddings.register()

    assert vllm_utils._merge_multimodal_embeddings is multimodal_embeddings._spyre_merge_multimodal_embeddings


def test_merge_falls_back_for_unaligned_rows(default_vllm_config):
    """A hidden width narrower than a stick has no row-outermost layout; the
    merge still lands the rows, via the plain conversion path."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    from spyre_inference.custom_ops import multimodal_embeddings
    from spyre_inference.custom_ops.utils import row_outermost_layout

    assert row_outermost_layout((12, 32), torch.float16) is None

    width = 32
    is_multimodal = torch.zeros(6, dtype=torch.bool)
    is_multimodal[[0, 3]] = True
    inputs_embeds = torch.randn(6, width, dtype=torch.float16)
    images = [torch.randn(2, width, dtype=torch.float16)]
    expected = _reference_merge(inputs_embeds, images, is_multimodal)

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        inputs_embeds.to("spyre"),
        [image.to("spyre") for image in images],
        is_multimodal.to("spyre"),
    )

    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))

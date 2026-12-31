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

"""The Spyre-safe ``_merge_multimodal_embeddings`` patch, held on the device.

Upstream's merge scatters multimodal rows with a boolean index_put, which has no Spyre
kernel, so the patch places the rows on CPU and combines them with ``torch.where``.
Every VLM step with image tokens goes through it; nothing covered it directly. These
tests hold the patched merge to the upstream CPU reference, and to its own count-mismatch
error path. Embeddings are small integers (exact in DLFloat16) so placement is compared
bitwise; only the placement is under test, not the rounding.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

# Three row bands of well-separated integers, so a swapped row cannot alias.
_TEXT_BASE, _IMAGE0_BASE, _IMAGE1_BASE = 11, 201, 401


def _rows(base: int, rows: int, embed_dim: int) -> torch.Tensor:
    return (torch.arange(rows * embed_dim).reshape(rows, embed_dim) % 173 + base).half()


def _prompt(mask_rows: list[int], embed_dim: int, num_tokens: int = 12):
    is_multimodal = torch.zeros(num_tokens, dtype=torch.bool)
    is_multimodal[mask_rows] = True
    return _rows(_TEXT_BASE, num_tokens, embed_dim), is_multimodal


def _images(embed_dim: int):
    return [_rows(_IMAGE0_BASE, 3, embed_dim), _rows(_IMAGE1_BASE, 2, embed_dim)]


def test_cpu_inputs_delegate_to_upstream():
    """Off-device inputs take the upstream merge unchanged."""
    import vllm.model_executor.models.utils as vllm_utils

    from spyre_inference.custom_ops.multimodal_embeddings import (
        _orig_merge_multimodal_embeddings,
        _spyre_merge_multimodal_embeddings,
    )

    text, is_multimodal = _prompt([1, 2, 3, 7, 8], 64)
    images = _images(64)

    got = _spyre_merge_multimodal_embeddings(text.clone(), images, is_multimodal)
    want = _orig_merge_multimodal_embeddings(text.clone(), images, is_multimodal)
    torch.testing.assert_close(got, want, atol=0, rtol=0)
    # The module attribute that upstream users see is the patched function, so the
    # delegation target is the original, not the patched one (no infinite recursion).
    assert vllm_utils._merge_multimodal_embeddings is _spyre_merge_multimodal_embeddings


def test_register_patches_the_vllm_symbol(monkeypatch):
    """register() swaps the symbol upstream models call."""
    import vllm.model_executor.models.utils as vllm_utils

    from spyre_inference.custom_ops import multimodal_embeddings

    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", lambda *a, **k: "sentinel")
    multimodal_embeddings.register()
    assert vllm_utils._merge_multimodal_embeddings is (
        multimodal_embeddings._spyre_merge_multimodal_embeddings
    )


def test_empty_mm_embeddings_returns_inputs_unchanged():
    from spyre_inference.custom_ops.multimodal_embeddings import (
        _spyre_merge_multimodal_embeddings,
    )

    text, is_multimodal = _prompt([0], 64)
    out = _spyre_merge_multimodal_embeddings(text, [], is_multimodal)
    assert out is text


@pytest.mark.parametrize("embed_dim", [64, 128])
def test_device_merge_matches_upstream_cpu_merge(embed_dim):
    """Two images out of order in the prompt land where upstream's merge puts them."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops.multimodal_embeddings import (
        _orig_merge_multimodal_embeddings,
        _spyre_merge_multimodal_embeddings,
    )

    text, is_multimodal = _prompt([1, 2, 3, 7, 8], embed_dim)
    images = _images(embed_dim)

    got = _spyre_merge_multimodal_embeddings(
        text.to("spyre"),
        [image.to("spyre") for image in images],
        is_multimodal.to("spyre"),
    )
    want = _orig_merge_multimodal_embeddings(text.clone(), images, is_multimodal.clone())

    assert got.device.type == "spyre"
    assert got.dtype == text.dtype
    torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)


def test_device_merge_accepts_offset_views_into_an_encoder_buffer():
    """Per-item embeddings are views at nonzero storage offsets (encoder output)."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops.multimodal_embeddings import (
        _orig_merge_multimodal_embeddings,
        _spyre_merge_multimodal_embeddings,
    )

    text, is_multimodal = _prompt([0, 4, 5, 9, 11], 64)
    flat0, flat1 = _rows(_IMAGE0_BASE, 3, 64), _rows(_IMAGE1_BASE, 2, 64)
    buffer = torch.cat([_rows(_TEXT_BASE, 2, 64), flat0, _rows(_TEXT_BASE, 2, 64), flat1])
    images = [buffer[2:5], buffer[7:9]]  # views, each at a nonzero offset
    assert images[0].storage_offset() > 0 and images[1].storage_offset() > 0

    got = _spyre_merge_multimodal_embeddings(
        text.to("spyre"),
        [image.to("spyre") for image in images],
        is_multimodal.to("spyre"),
    )
    want = _orig_merge_multimodal_embeddings(
        text.clone(), [image.clone() for image in images], is_multimodal.clone()
    )
    torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)


def test_device_merge_count_mismatch_raises_value_error():
    """Three placeholders against two image tokens fail like upstream's diagnostic."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops.multimodal_embeddings import (
        _spyre_merge_multimodal_embeddings,
    )

    text, is_multimodal = _prompt([1, 2, 3], 64)
    with pytest.raises(ValueError, match="2 multimodal tokens to 3 placeholders"):
        _spyre_merge_multimodal_embeddings(
            text.to("spyre"),
            [_rows(_IMAGE0_BASE, 2, 64).to("spyre")],
            is_multimodal.to("spyre"),
        )

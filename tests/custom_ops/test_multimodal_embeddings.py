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

"""Spyre's _merge_multimodal_embeddings: CPU scatter + device torch.where.

The upstream boolean-mask index_put has no Spyre kernel (aten::_index_put_impl_),
so the plugin scatters on the host and selects on device. These tests pin the
placement against a plain CPU reference, the count-mismatch error, and the
monkeypatch register() installs.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.model_executor.models import utils as vllm_utils

from spyre_inference.custom_ops import multimodal_embeddings


@pytest.fixture()
def spyre_device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


def _prompt(mask_rows: list[int], num_tokens: int = 12):
    is_multimodal = torch.zeros(num_tokens, dtype=torch.bool)
    is_multimodal[mask_rows] = True
    return torch.arange(100, 100 + num_tokens), is_multimodal


def _reference_merge(inputs_embeds: torch.Tensor, images: list[torch.Tensor], mask) -> torch.Tensor:
    flat = torch.cat([m.flatten(0, -2) for m in images]).to(inputs_embeds.dtype)
    out = inputs_embeds.clone()
    out[mask.to("cpu")] = flat.to(out.device)
    return out


def test_cpu_inputs_delegate_to_upstream_merge():
    """Off-device callers get upstream's in-place merge, matching its contract."""
    torch.manual_seed(0)
    text = torch.randn(6, 32, dtype=torch.float16)
    images = [torch.randn(2, 32, dtype=torch.float16)]
    _, mask = _prompt([1, 4], num_tokens=6)

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(text, images, mask)

    assert out is text
    torch.testing.assert_close(out, _reference_merge(text.clone(), images, mask), atol=0, rtol=0)


def test_empty_embeddings_return_inputs_unchanged_on_spyre(spyre_device):
    text = torch.randn(4, 64, dtype=torch.float16, device=spyre_device)
    _, mask = _prompt([0, 2], num_tokens=4)

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(text, [], mask.to(spyre_device))

    assert out is text


@pytest.mark.parametrize("hidden", [64, 32])
@pytest.mark.parametrize(
    "rows_per_image,mask_rows",
    [([3], [2, 3, 4]), ([3, 2], [1, 2, 3, 7, 8]), ([1, 1], [0, 11]), ([4], list(range(8, 12)))],
)
def test_spyre_merge_matches_cpu_reference(spyre_device, hidden, rows_per_image, mask_rows):
    """Image rows land on their placeholders in flatten order; text rows are untouched.

    hidden=64 fills a whole fp16 stick, exercising the row-outermost re-stick on the
    way back to the device; hidden=32 is not a whole number of sticks, so
    row_outermost_layout declines and the plain convert path carries the result.
    """
    torch.manual_seed(0)
    _, is_multimodal = _prompt(mask_rows)
    text_spyre = torch.randn(12, hidden, dtype=torch.float16, device=spyre_device)
    text_cpu = text_spyre.cpu()
    images = [torch.randn(n, hidden, dtype=torch.float16) for n in rows_per_image]

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        text_spyre,
        [img.to(spyre_device) for img in images],
        is_multimodal.to(spyre_device),
    )

    assert out.device.type == "spyre" and out.dtype == torch.float16
    assert out.shape == (12, hidden)
    assert out is not text_spyre

    expected = _reference_merge(text_cpu, images, is_multimodal)
    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)
    off_mask = ~is_multimodal
    torch.testing.assert_close(out.cpu()[off_mask], text_cpu[off_mask], atol=1e-2, rtol=1e-2)


def test_spyre_merge_accepts_mask_on_cpu(spyre_device):
    """A host-resident mask is fine; the merge moves it itself."""
    torch.manual_seed(0)
    _, is_multimodal = _prompt([1, 2, 3, 7, 8])
    text_cpu = torch.randn(12, 64, dtype=torch.float16)
    images = [torch.randn(3, 64, dtype=torch.float16), torch.randn(2, 64, dtype=torch.float16)]

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        text_cpu.to(spyre_device),
        [img.to(spyre_device) for img in images],
        is_multimodal,
    )

    expected = _reference_merge(text_cpu, images, is_multimodal)
    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)


def test_spyre_merge_casts_image_embeddings_to_text_dtype(spyre_device):
    """fp32 image embeddings are cast to the text dtype on the way in."""
    torch.manual_seed(0)
    _, is_multimodal = _prompt([4, 5])
    text_cpu = torch.randn(12, 64, dtype=torch.float16)
    image = torch.randn(2, 64, dtype=torch.float32)

    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        text_cpu.to(spyre_device), [image], is_multimodal.to(spyre_device)
    )

    expected = image.to(torch.float16)
    torch.testing.assert_close(out.cpu()[4:6], expected, atol=1e-2, rtol=1e-2)


def test_spyre_merge_too_few_image_tokens_raises_count_mismatch(spyre_device):
    _, is_multimodal = _prompt([1, 2, 3])
    text_cpu = torch.randn(12, 64, dtype=torch.float16)
    images = [torch.randn(2, 64, dtype=torch.float16)]

    with pytest.raises(ValueError, match="2 multimodal tokens to 3 placeholders"):
        multimodal_embeddings._spyre_merge_multimodal_embeddings(
            text_cpu.to(spyre_device),
            [img.to(spyre_device) for img in images],
            is_multimodal.to(spyre_device),
        )


def test_spyre_merge_too_many_image_tokens_raises_count_mismatch(spyre_device):
    _, is_multimodal = _prompt([1])
    text_cpu = torch.randn(12, 64, dtype=torch.float16)
    images = [torch.randn(4, 64, dtype=torch.float16)]

    with pytest.raises(ValueError, match="4 multimodal tokens to 1 placeholders"):
        multimodal_embeddings._spyre_merge_multimodal_embeddings(
            text_cpu.to(spyre_device),
            [img.to(spyre_device) for img in images],
            is_multimodal.to(spyre_device),
        )


def test_register_installs_spyre_merge(monkeypatch):
    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", "sentinel")

    multimodal_embeddings.register()

    assert (
        vllm_utils._merge_multimodal_embeddings
        is multimodal_embeddings._spyre_merge_multimodal_embeddings
    )

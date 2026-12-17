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

The Spyre replacement for vLLM's `_merge_multimodal_embeddings`: the upstream
boolean-mask index_put has no Spyre kernel, so placement runs on CPU and the
result is combined with the device-resident text embeddings via `torch.where`.
Nothing else imports this module, and the vision-mixin tests exercise the
host-side placement instead, so the device path (including the single-row
image step of torch-spyre#4883) is covered only here.
"""

from __future__ import annotations

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

import spyre_inference.custom_ops.multimodal_embeddings as me

HIDDEN = 64  # one stick of fp16
PROMPT = 12


def _prompt(mask_rows: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    is_multimodal = torch.zeros(PROMPT, dtype=torch.bool)
    is_multimodal[mask_rows] = True
    return torch.arange(PROMPT, dtype=torch.int64), is_multimodal


def _text(seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(PROMPT, HIDDEN, generator=gen, dtype=torch.float16)


def _expected(text: torch.Tensor, mask: torch.Tensor, embeddings: list[torch.Tensor]):
    flat = torch.cat([e.flatten(0, -2) for e in embeddings]).to(text.dtype)
    scattered = torch.zeros_like(text)
    scattered[mask] = flat
    where = torch.where(mask.unsqueeze(-1), scattered, text)
    return where


def test_cpu_inputs_delegate_to_upstream(monkeypatch):
    """A non-Spyre `inputs_embeds` keeps upstream's exact entry point."""
    calls = []
    sentinel = object()
    monkeypatch.setattr(
        me, "_orig_merge_multimodal_embeddings", lambda *a: calls.append(a) or sentinel
    )
    _, mask = _prompt([1])
    out = me._spyre_merge_multimodal_embeddings(_text(), [torch.randn(1, HIDDEN)], mask)
    assert out is sentinel
    assert len(calls) == 1


def test_register_patches_vllm_utils(monkeypatch):
    from vllm.model_executor.models import utils as vllm_utils

    sentinel = object()
    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", sentinel)
    me.register()
    assert vllm_utils._merge_multimodal_embeddings is me._spyre_merge_multimodal_embeddings


def test_empty_multimodal_embeddings_returns_inputs_unchanged():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    text = _text().to(torch.device("spyre"))
    _, mask = _prompt([0, 1])
    assert me._spyre_merge_multimodal_embeddings(text, [], mask.to(torch.device("spyre"))) is text


@pytest.mark.parametrize(
    "image_shapes,mask_rows",
    [
        ([3, 2], [1, 2, 3, 7, 8]),  # two images of different widths
        ([1], [4]),  # one-token image: the single-row staging of torch-spyre#4883
        ([5], [0, 1, 2, 3, 4]),
    ],
    ids=["two_images", "single_token_image", "leading_run"],
)
@pytest.mark.parametrize("nest", [False, True], ids=["flat", "nested"])
def test_merge_on_spyre_matches_cpu_scatter(image_shapes, mask_rows, nest, default_vllm_config):
    """Rows land where `is_multimodal` is true; text rows match the input.

    Host<->device fp16 copies on the card are not bit-exact (observed up to a
    1-ulp magnitude shift on odd mantissa bit patterns), so comparisons use
    fp16 tolerances rather than bitwise equality. A wrong placement would be
    off by O(value), far outside the tolerance.
    """
    if not spyre_available():
        pytest.skip("Spyre device not available")
    gen = torch.Generator().manual_seed(42)
    embeddings = [
        torch.randn(n, HIDDEN, generator=gen, dtype=torch.float16 if i else torch.float32)
        for i, n in enumerate(image_shapes)
    ]
    text_cpu = _text()
    _, mask_cpu = _prompt(mask_rows)

    device = torch.device("spyre")
    inputs = text_cpu.to(device)
    is_multimodal = mask_cpu.to(device)
    mm = [[e.to(device) for e in embeddings]] if nest else [e.to(device) for e in embeddings]

    out = me._spyre_merge_multimodal_embeddings(inputs, mm, is_multimodal)

    assert out.device.type == "spyre" and out.dtype == torch.float16
    assert out.shape == inputs.shape
    want = _expected(text_cpu, mask_cpu, embeddings)
    torch.testing.assert_close(out.cpu(), want, rtol=2e-3, atol=1e-5)
    torch.testing.assert_close(inputs.cpu(), text_cpu, rtol=2e-3, atol=1e-5)  # no in-place write


def test_count_mismatch_raises_value_error(default_vllm_config):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    device = torch.device("spyre")
    _, mask_cpu = _prompt([1, 2, 3, 4, 5, 6])
    mm = [torch.randn(5, HIDDEN, dtype=torch.float16, device=device)]
    with pytest.raises(ValueError, match=r"5 multimodal tokens to 6 placeholders"):
        me._spyre_merge_multimodal_embeddings(
            _text().to(device), mm, mask_cpu.to(device)
        )

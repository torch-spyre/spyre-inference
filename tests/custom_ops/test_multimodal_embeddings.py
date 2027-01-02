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

"""`custom_ops.multimodal_embeddings`: the Spyre-safe `_merge_multimodal_embeddings`.

vLLM's merge lowers to `aten::_index_put_impl_`, which has no Spyre kernel, so the
plugin scatters on CPU and combines with `torch.where` on device. These tests pin
the placement against the upstream merge (kept in `_orig_merge_multimodal_embeddings`)
and the `register()` wiring. The mask, embeddings and placement run on the card;
the scatter itself is host code by construction.
"""

from __future__ import annotations

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.model_executor.models import utils as vllm_utils

from spyre_inference.custom_ops import multimodal_embeddings
from spyre_inference.custom_ops.multimodal_embeddings import (
    _orig_merge_multimodal_embeddings,
    _spyre_merge_multimodal_embeddings,
)

H = 64  # fp16 stick is 64 elements; keeps `row_outermost_layout` on the layout path
NUM_TOKENS = 12
MM_ROWS = (1, 2, 3, 7, 8)


@pytest.fixture()
def spyre_device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


def _prompt() -> tuple[torch.Tensor, torch.Tensor]:
    text = torch.randn(NUM_TOKENS, H, dtype=torch.float16)
    is_multimodal = torch.zeros(NUM_TOKENS, dtype=torch.bool)
    is_multimodal[list(MM_ROWS)] = True
    return text, is_multimodal


def _items(batched: torch.Tensor) -> list[torch.Tensor]:
    # Views at nonzero storage offsets, as slices of a batched encoder output.
    return [batched[:3], batched[3:]]


def _device_roundtrip(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Round a host tensor through the card, like the repo's on-device tests do:
    CPU fp16 does not survive an upload bitwise, so references must make the trip too."""
    from spyre_inference.custom_ops.utils import convert

    return convert(convert(t, device=device), device="cpu")


def test_empty_embeddings_returns_inputs_unchanged():
    text, is_multimodal = _prompt()
    assert _spyre_merge_multimodal_embeddings(text, [], is_multimodal) is text


def test_non_spyre_input_delegates_to_upstream():
    text, is_multimodal = _prompt()
    batched = torch.randn(5, H, dtype=torch.float16)
    got = _spyre_merge_multimodal_embeddings(
        text.clone(), [t.clone() for t in _items(batched)], is_multimodal.clone()
    )
    want = _orig_merge_multimodal_embeddings(
        text.clone(), [t.clone() for t in _items(batched)], is_multimodal.clone()
    )
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_register_installs_spyre_merge(monkeypatch):
    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", lambda *a, **k: None)
    multimodal_embeddings.register()
    assert vllm_utils._merge_multimodal_embeddings is _spyre_merge_multimodal_embeddings
    multimodal_embeddings.register()
    assert vllm_utils._merge_multimodal_embeddings is _spyre_merge_multimodal_embeddings


@pytest.mark.parametrize("mask_on_spyre", [True, False], ids=["mask_spyre", "mask_cpu"])
def test_merge_places_mm_rows_and_keeps_text_rows(spyre_device, mask_on_spyre):
    text, is_multimodal = _prompt()
    batched = torch.randn(5, H, dtype=torch.float16)
    items = _items(batched)

    from spyre_inference.custom_ops.utils import convert

    embeds_sp = convert(text.clone(), device=spyre_device)
    items_sp = [convert(t.clone(), device=spyre_device) for t in items]
    mask_sp = convert(is_multimodal.clone(), device=spyre_device) if mask_on_spyre else is_multimodal

    out = _spyre_merge_multimodal_embeddings(embeds_sp, items_sp, mask_sp)

    assert out.device.type == "spyre"
    assert out.dtype == torch.float16
    assert out.shape == text.shape
    want = _orig_merge_multimodal_embeddings(
        text.clone(), [t.clone() for t in items], is_multimodal.clone()
    )
    torch.testing.assert_close(
        convert(out, device="cpu"), _device_roundtrip(want, spyre_device), atol=0, rtol=0
    )


def test_merge_casts_mm_embeddings_to_input_dtype(spyre_device):
    text, is_multimodal = _prompt()
    batched = torch.randn(5, H, dtype=torch.float32)
    items = _items(batched)

    from spyre_inference.custom_ops.utils import convert

    embeds_sp = convert(text.clone(), device=spyre_device)
    items_sp = [convert(t.clone(), device=spyre_device) for t in items]

    out = _spyre_merge_multimodal_embeddings(embeds_sp, items_sp, is_multimodal.clone())

    want = _orig_merge_multimodal_embeddings(
        text.clone(), [t.half() for t in items], is_multimodal.clone()
    )
    torch.testing.assert_close(
        convert(out, device="cpu"), _device_roundtrip(want, spyre_device), atol=0, rtol=0
    )


def test_count_mismatch_raises_value_error(spyre_device):
    text, is_multimodal = _prompt()  # 5 placeholders
    batched = torch.randn(2, H, dtype=torch.float16)

    from spyre_inference.custom_ops.utils import convert

    embeds_sp = convert(text.clone(), device=spyre_device)
    items_sp = [convert(batched.clone(), device=spyre_device)]  # only 2 mm tokens

    with pytest.raises(ValueError, match="2 multimodal tokens to 5 placeholders"):
        _spyre_merge_multimodal_embeddings(embeds_sp, items_sp, is_multimodal.clone())


def test_merge_through_registered_patch_lands_rows(spyre_device):
    """The session's `register_all()` routes `vllm_utils._merge_multimodal_embeddings`
    to the Spyre path; a spyre `inputs_embeds` must come back with image rows placed."""
    multimodal_embeddings.register()
    text, is_multimodal = _prompt()
    batched = torch.randn(5, H, dtype=torch.float16)

    from spyre_inference.custom_ops.utils import convert

    embeds_sp = convert(text.clone(), device=spyre_device)
    items_sp = [convert(t.clone(), device=spyre_device) for t in _items(batched)]
    mask_sp = convert(is_multimodal.clone(), device=spyre_device)

    out = vllm_utils._merge_multimodal_embeddings(embeds_sp, items_sp, mask_sp)

    assert out.device.type == "spyre"
    want = _orig_merge_multimodal_embeddings(
        text.clone(), [t.clone() for t in _items(batched)], is_multimodal.clone()
    )
    torch.testing.assert_close(
        convert(out, device="cpu"), _device_roundtrip(want, spyre_device), atol=0, rtol=0
    )

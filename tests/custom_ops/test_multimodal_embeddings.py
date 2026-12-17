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

"""Test the Spyre ``_merge_multimodal_embeddings`` patch.

``aten::_index_put_impl_`` has no Spyre kernel, so the patch places the scatter
on CPU and merges on device with ``torch.where``. Both input-placement styles
occur in production: the vision-tower mixins hand in host-side embeddings, the
generic path host-moves them in ``embed_input_ids`` first, so both are pinned.
"""

import pytest
import torch
import vllm.model_executor.models.utils as vllm_utils
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.custom_ops import multimodal_embeddings as mme

HIDDEN = 64
PLACEHOLDERS = [1, 3, 5]


def _rows(*values: int) -> torch.Tensor:
    """Exact-representable fp16 row values."""
    flat = torch.tensor(values, dtype=torch.float16)
    return flat.reshape(len(values) // HIDDEN, HIDDEN)


def _inputs() -> torch.Tensor:
    return _rows(*((i * 7 % 97) - 48 for i in range(6 * HIDDEN)))


def _mm_items():
    item0 = _rows(*((i * 5 % 89) - 44 for i in range(2 * HIDDEN))).float()
    item1 = _rows(*((i * 3 % 83) - 41 for i in range(HIDDEN)))
    return [item0, item1]


def _is_multimodal(device) -> torch.Tensor:
    flags = torch.zeros(6, dtype=torch.bool)
    for i in PLACEHOLDERS:
        flags[i] = True
    return flags.to(device)


def _expected(inputs_cpu: torch.Tensor, mm_items) -> torch.Tensor:
    expected = inputs_cpu.clone()
    flat = torch.cat([t.cpu().to(torch.float16) for t in mm_items])
    expected[PLACEHOLDERS] = flat
    return expected


def test_cpu_inputs_delegate_to_vllm(monkeypatch):
    """Non-Spyre inputs keep upstream's in-place path."""
    sentinel = object()
    calls = []

    def fake_orig(inputs_embeds, multimodal_embeddings, is_multimodal):
        calls.append((inputs_embeds, multimodal_embeddings, is_multimodal))
        return sentinel

    monkeypatch.setattr(mme, "_orig_merge_multimodal_embeddings", fake_orig)
    inputs = torch.randn(4, HIDDEN)
    mm = [torch.randn(2, HIDDEN)]
    mask = torch.rand(4) > 0.5

    out = mme._spyre_merge_multimodal_embeddings(inputs, mm, mask)

    assert out is sentinel
    assert calls == [(inputs, mm, mask)]


def test_empty_multimodal_embeddings_returns_inputs_unchanged():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs().to("spyre")

    out = mme._spyre_merge_multimodal_embeddings(inputs, [], _is_multimodal("spyre"))

    assert out is inputs


@pytest.mark.parametrize("mm_device", ["spyre", "cpu"])
def test_spyre_inputs_merge_placeholder_rows(mm_device):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs()
    mm_items = [t.to(mm_device) for t in _mm_items()]
    mask = _is_multimodal(mm_device)
    expected = _expected(inputs, _mm_items())

    out = mme._spyre_merge_multimodal_embeddings(inputs.to("spyre"), mm_items, mask)

    assert out.device.type == "spyre" and out.dtype == torch.float16
    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)


def test_spyre_inputs_accept_storage_offset_views():
    """Per-item embeddings are views into the batched encoder output, each at its
    own offset; the merge must read the view, not the base tensor."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs()
    base = _rows(*((i * 11 % 79) - 39 for i in range(8 * HIDDEN))).to("spyre")
    mm_items = [base[1:3], base[5:6]]
    expected = _expected(inputs, [base[1:3].cpu(), base[5:6].cpu()])

    out = mme._spyre_merge_multimodal_embeddings(
        inputs.to("spyre"), mm_items, _is_multimodal("spyre")
    )

    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)


def test_spyre_inputs_token_count_mismatch_raises():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs().to("spyre")
    mm_items = [t.to("spyre") for t in _mm_items()]
    mask = torch.ones(6, dtype=torch.bool, device="spyre")

    with pytest.raises(
        ValueError, match=r"Attempted to assign 2 \+ 1 = 3 multimodal tokens to 6 placeholders"
    ) as excinfo:
        mme._spyre_merge_multimodal_embeddings(inputs, mm_items, mask)

    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_spyre_inputs_merge_does_not_mutate_inputs_embeds():
    """Upstream updates in place; the Spyre path returns a new tensor (the scatter
    happens on CPU), so a caller must not rely on seeing the write through its buffer."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    inputs = _inputs().to("spyre")
    original = inputs.cpu()
    mm_items = [t.to("spyre") for t in _mm_items()]

    mme._spyre_merge_multimodal_embeddings(inputs, mm_items, _is_multimodal("spyre"))

    torch.testing.assert_close(inputs.cpu(), original, atol=1e-2, rtol=1e-2)


def test_register_patches_vllm_utils_and_is_idempotent(monkeypatch):
    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", None)

    mme.register()
    assert vllm_utils._merge_multimodal_embeddings is mme._spyre_merge_multimodal_embeddings

    mme.register()
    assert vllm_utils._merge_multimodal_embeddings is mme._spyre_merge_multimodal_embeddings


def test_register_all_wires_the_patch():
    """register_all is the only path the engine runs; dropping the mm patch there
    would put aten::_index_put_impl_ back on the serving path."""
    from spyre_inference.custom_ops import register_all

    register_all()
    assert vllm_utils._merge_multimodal_embeddings is mme._spyre_merge_multimodal_embeddings

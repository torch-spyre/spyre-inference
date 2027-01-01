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

"""Tests for the Spyre replacement of vLLM's ``_merge_multimodal_embeddings``.

The stock merge lowers to ``aten::_index_put_impl_``, which has no Spyre kernel, so
``spyre_inference.custom_ops.multimodal_embeddings`` scatters on the host and
combines with ``torch.where`` on the card. These tests pin the observable contract:
the placement of the image rows, the dtype detour through the host, the error a
count mismatch raises, and the monkeypatch itself.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

HIDDEN = 64


def _mask(num_tokens: int, rows: list[int]) -> torch.Tensor:
    mask = torch.zeros(num_tokens, dtype=torch.bool)
    mask[rows] = True
    return mask


def _reference(text_cpu, mm_embeddings, mask_cpu):
    out = text_cpu.clone()
    flat = torch.cat([e.reshape(-1, HIDDEN).cpu() for e in mm_embeddings]).to(out.dtype)
    out[mask_cpu] = flat
    return out


def test_register_replaces_the_upstream_merge():
    import vllm.model_executor.models.utils as vllm_utils

    from spyre_inference.custom_ops import multimodal_embeddings as mm

    original = vllm_utils._merge_multimodal_embeddings
    try:
        mm.register()
        assert vllm_utils._merge_multimodal_embeddings is mm._spyre_merge_multimodal_embeddings
    finally:
        vllm_utils._merge_multimodal_embeddings = original


def test_cpu_inputs_fall_through_to_the_upstream_merge():
    from spyre_inference.custom_ops import multimodal_embeddings as mm

    torch.manual_seed(0)
    text = torch.randn(6, HIDDEN).half()
    text0 = text.clone()
    mask = _mask(6, [1, 2, 4])
    images = [torch.randn(2, HIDDEN).half(), torch.randn(1, HIDDEN).half()]
    snapshot = [i.clone() for i in images]

    out = mm._spyre_merge_multimodal_embeddings(text, images, mask)

    assert out is text  # upstream merges in place
    torch.testing.assert_close(text, _reference(text0, snapshot, mask), atol=0, rtol=0)


def test_empty_embeddings_return_the_inputs_unchanged():
    from spyre_inference.custom_ops import multimodal_embeddings as mm

    text = torch.randn(4, HIDDEN).half()
    mask = _mask(4, [0, 1])
    assert mm._spyre_merge_multimodal_embeddings(text, [], mask) is text


def test_empty_embeddings_on_spyre_return_the_inputs_unchanged():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops import multimodal_embeddings as mm
    from spyre_inference.custom_ops.utils import convert

    text = convert(torch.randn(4, HIDDEN).half(), device="spyre")
    mask = _mask(4, [0])
    assert mm._spyre_merge_multimodal_embeddings(text, [], mask) is text


def test_merge_on_spyre_matches_the_host_scatter():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops import multimodal_embeddings as mm
    from spyre_inference.custom_ops.utils import convert

    torch.manual_seed(0)
    num_tokens = 10
    text_cpu = torch.randn(num_tokens, HIDDEN).half()
    text = convert(text_cpu, device="spyre")
    # Per-item encoder views at nonzero storage offsets, as the runner hands them over.
    encoder_out = convert(torch.randn(5, HIDDEN).half(), device="spyre")
    images = [encoder_out[:3], encoder_out[3:]]
    mask = _mask(num_tokens, [0, 1, 3, 4, 5])

    out = mm._spyre_merge_multimodal_embeddings(text, images, mask)

    assert out.device.type == "spyre"
    torch.testing.assert_close(
        convert(out, device="cpu"), _reference(text_cpu, images, mask), atol=1e-2, rtol=1e-2
    )


def test_merge_on_spyre_reads_the_mask_from_the_card():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops import multimodal_embeddings as mm
    from spyre_inference.custom_ops.utils import convert

    torch.manual_seed(0)
    num_tokens = 8
    text_cpu = torch.randn(num_tokens, HIDDEN).half()
    text = convert(text_cpu, device="spyre")
    images = [torch.randn(2, HIDDEN).half()]
    mask_cpu = _mask(num_tokens, [2, 5])
    mask = convert(mask_cpu, device="spyre")

    out = mm._spyre_merge_multimodal_embeddings(text, images, mask)

    torch.testing.assert_close(
        convert(out, device="cpu"), _reference(text_cpu, images, mask_cpu), atol=1e-2, rtol=1e-2
    )


def test_merge_on_spyre_casts_fp32_embeddings_to_the_input_dtype():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops import multimodal_embeddings as mm
    from spyre_inference.custom_ops.utils import convert

    torch.manual_seed(0)
    num_tokens = 6
    text_cpu = torch.randn(num_tokens, HIDDEN).half()
    text = convert(text_cpu, device="spyre")
    images = [torch.randn(3, HIDDEN, dtype=torch.float32)]
    mask = _mask(num_tokens, [0, 2, 4])

    out = mm._spyre_merge_multimodal_embeddings(text, images, mask)

    assert out.dtype == torch.float16
    torch.testing.assert_close(
        convert(out, device="cpu"),
        _reference(text_cpu, [i.half() for i in images], mask),
        atol=1e-2,
        rtol=1e-2,
    )


def test_merge_on_spyre_count_mismatch_raises():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops import multimodal_embeddings as mm
    from spyre_inference.custom_ops.utils import convert

    text = convert(torch.randn(6, HIDDEN).half(), device="spyre")
    images = [torch.randn(2, HIDDEN).half()]
    mask = _mask(6, [1, 2, 4])

    with pytest.raises(ValueError, match=r"2 multimodal tokens to 3 placeholders"):
        mm._spyre_merge_multimodal_embeddings(text, images, mask)

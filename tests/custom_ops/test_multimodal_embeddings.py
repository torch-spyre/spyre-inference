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

"""Tests for the Spyre monkeypatch of vLLM's ``_merge_multimodal_embeddings``.

vLLM's merge scatters with a boolean-mask ``index_put_``, which has no Spyre
kernel, so ``custom_ops/multimodal_embeddings.py`` places the rows on CPU and
combines with ``torch.where`` on device. Upstream's own tests exercise the
fallback path only for host tensors; the device path (the one the monkeypatch
exists for) had no coverage.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.model_executor.models import utils as vllm_utils

from spyre_inference.custom_ops import multimodal_embeddings as me
from spyre_inference.custom_ops import utils

HIDDEN = 64  # one fp16 stick
T = 12


def _prompt(gen, rows=(1, 2, 5, 8, 9)):
    text = torch.randn(T, HIDDEN, dtype=torch.float16, generator=gen)
    images = [
        torch.randn(3, HIDDEN, dtype=torch.float16, generator=gen),
        torch.randn(2, HIDDEN, dtype=torch.float16, generator=gen),
    ]
    is_multimodal = torch.zeros(T, dtype=torch.bool)
    is_multimodal[list(rows)] = True
    return text, images, is_multimodal


def test_spyre_path_matches_upstream_merge():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    utils.register()

    gen = torch.Generator().manual_seed(0)
    text, images, is_multimodal = _prompt(gen)

    out = me._spyre_merge_multimodal_embeddings(
        text.to("spyre"), images, is_multimodal.to("spyre")
    )

    ref = text.clone()
    vllm_utils._merge_multimodal_embeddings(ref, images, is_multimodal)
    assert out.device.type == "spyre" and out.dtype == torch.float16
    torch.testing.assert_close(out.cpu(), ref, atol=1e-2, rtol=1e-2)


def test_spyre_path_places_rows_like_upstream():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    utils.register()

    gen = torch.Generator().manual_seed(0)
    text, images, is_multimodal = _prompt(gen)

    out = me._spyre_merge_multimodal_embeddings(
        text.to("spyre"), images, is_multimodal
    ).cpu()

    flat = vllm_utils._flatten_embeddings(images)
    torch.testing.assert_close(out[is_multimodal], flat, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        out[~is_multimodal], text[~is_multimodal], atol=1e-2, rtol=1e-2
    )


def test_spyre_path_empty_embeddings_returns_inputs_unchanged():
    if not spyre_available():
        pytest.skip("Spyre device not available")

    text = torch.randn(T, HIDDEN, dtype=torch.float16)
    on_spyre = text.to("spyre")
    is_multimodal = torch.zeros(T, dtype=torch.bool)
    is_multimodal[0] = True

    assert me._spyre_merge_multimodal_embeddings(on_spyre, (), is_multimodal) is on_spyre


def test_spyre_path_count_mismatch_raises_value_error():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    utils.register()

    gen = torch.Generator().manual_seed(0)
    text, _, is_multimodal = _prompt(gen, rows=(0, 1, 2))
    images = [torch.randn(2, HIDDEN, dtype=torch.float16, generator=gen)]

    with pytest.raises(ValueError, match="2 = 2 multimodal tokens to 3 placeholders"):
        me._spyre_merge_multimodal_embeddings(
            text.to("spyre"), images, is_multimodal.to("spyre")
        )


def test_cpu_inputs_fall_back_to_upstream():
    gen = torch.Generator().manual_seed(0)
    text, images, is_multimodal = _prompt(gen)

    ref = text.clone()
    vllm_utils._merge_multimodal_embeddings(ref, images, is_multimodal)

    base = text.clone()
    got = me._spyre_merge_multimodal_embeddings(base, images, is_multimodal)
    assert got is base
    torch.testing.assert_close(got, ref, atol=0, rtol=0)


def test_register_monkeypatches_vllm_merge():
    original = vllm_utils._merge_multimodal_embeddings
    try:
        me.register()
        assert vllm_utils._merge_multimodal_embeddings is me._spyre_merge_multimodal_embeddings
    finally:
        vllm_utils._merge_multimodal_embeddings = original

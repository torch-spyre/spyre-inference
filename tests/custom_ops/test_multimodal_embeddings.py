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

"""Direct tests for the Spyre replacement of vLLM's ``_merge_multimodal_embeddings``.

``register()`` monkeypatches ``vllm.model_executor.models.utils._merge_multimodal_embeddings``
with ``_spyre_merge_multimodal_embeddings``, so every multimodal prefill on Spyre (Gemma 4,
Pixtral, CLIP) merges its image embeddings through this function. Nothing imported it: the
vision-graph tests exercise ``vision_merge`` instead, and the fallback probes only check that
the op is reachable. A regression here either breaks multimodal prefill or, worse, silently
places the wrong rows into the text embedding tensor.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.model_executor.models import utils as vllm_utils

from spyre_inference.custom_ops import multimodal_embeddings
from spyre_inference.custom_ops.multimodal_embeddings import (
    _spyre_merge_multimodal_embeddings,
    register,
)

D = 16
# Spyre stores fp16 as DLFloat16 (9 fraction bits), so any tensor that transits the
# device lands one ulp below the IEEE fp16 values a CPU reference holds.
_RTOL_2BYTE = 2**-8


@pytest.fixture()
def spyre_device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


def _prompt(num_tokens=12, rows=(1, 2, 3, 7, 8)):
    is_multimodal = torch.zeros(num_tokens, dtype=torch.bool)
    is_multimodal[list(rows)] = True
    text = torch.randn(num_tokens, D, dtype=torch.float16)
    return text, is_multimodal


def _image_views():
    # Per-item embeddings are views into the batched encoder output, each at its own
    # storage offset; flattening happens on the host for that reason.
    encoder_out = torch.randn(5, D, dtype=torch.float16)
    views = [encoder_out[:2], encoder_out[2:]]
    assert views[1].storage_offset() > 0
    return views


@pytest.mark.parametrize("mask_on_spyre", [True, False])
def test_spyre_merge_places_the_rows_upstream_would(spyre_device, mask_on_spyre):
    text, is_multimodal = _prompt()
    views = _image_views()
    inputs_embeds = text.to(spyre_device)
    mask = is_multimodal.to(spyre_device) if mask_on_spyre else is_multimodal

    got = _spyre_merge_multimodal_embeddings(inputs_embeds, views, mask)

    assert got.device.type == "spyre"
    want = multimodal_embeddings._orig_merge_multimodal_embeddings(
        text.clone(), [v.clone() for v in views], is_multimodal.clone()
    )
    torch.testing.assert_close(got.cpu(), want, atol=_RTOL_2BYTE, rtol=_RTOL_2BYTE)


def test_spyre_merge_empty_embeddings_returns_the_inputs(spyre_device):
    text, is_multimodal = _prompt()
    inputs_embeds = text.to(spyre_device)

    got = _spyre_merge_multimodal_embeddings(inputs_embeds, [], is_multimodal.to(spyre_device))

    assert got is inputs_embeds


def test_off_device_merge_delegates_to_upstream(monkeypatch):
    text, is_multimodal = _prompt()
    calls = []
    sentinel = torch.full((12, D), -1.0, dtype=torch.float16)

    def stub(inputs_embeds, multimodal_embeddings, is_multimodal):
        calls.append((inputs_embeds, multimodal_embeddings, is_multimodal))
        return sentinel

    monkeypatch.setattr(multimodal_embeddings, "_orig_merge_multimodal_embeddings", stub)

    got = _spyre_merge_multimodal_embeddings(text, [torch.ones(1, D)], is_multimodal)

    assert got is sentinel
    assert len(calls) == 1
    assert calls[0][0] is text


def test_count_mismatch_reports_the_placeholder_count(spyre_device):
    text, is_multimodal = _prompt()
    views = _image_views()[:1]  # 2 embedding tokens against 5 placeholders

    with pytest.raises(ValueError, match="multimodal tokens to 5 placeholders"):
        _spyre_merge_multimodal_embeddings(
            text.to(spyre_device), views, is_multimodal.to(spyre_device)
        )


def test_index_put_failure_without_a_count_mismatch_raises_a_plain_value_error(spyre_device):
    text, is_multimodal = _prompt(rows=(1, 2))
    # 2 embedding tokens for 2 placeholders, but the feature width is wrong, so the
    # scatter fails without the count arithmetic noticing.
    bad = [torch.ones(2, D + 8, dtype=torch.float16)]

    with pytest.raises(ValueError, match="Error during index put operation"):
        _spyre_merge_multimodal_embeddings(
            text.to(spyre_device), bad, is_multimodal.to(spyre_device)
        )


def test_register_installs_the_spyre_merge(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", sentinel)

    register()

    assert vllm_utils._merge_multimodal_embeddings is _spyre_merge_multimodal_embeddings

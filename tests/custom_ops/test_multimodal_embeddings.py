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

"""The Spyre path of the patched ``vllm._merge_multimodal_embeddings``.

``spyre_inference.custom_ops.multimodal_embeddings`` replaces vLLM's merge for Spyre
inputs_embeds: ``aten::_index_put_impl_`` has no Spyre kernel, so the placement happens
on the host and the result rejoins the card with a ``torch.where``. The host fall-back
and an empty list of embeddings are the only branches reachable without a card; the
on-card rows below hold the patch to the upstream merge's result.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.custom_ops import multimodal_embeddings

HIDDEN = 64  # one stick of fp16 per row
T = 12
MASK_ROWS = [1, 2, 3, 7, 8]


def _case(hidden: int = HIDDEN):
    g = torch.Generator().manual_seed(0)
    inputs_embeds = torch.randn(T, hidden, generator=g, dtype=torch.float16)
    images = [
        torch.randn(3, hidden, generator=g, dtype=torch.float16),
        torch.randn(2, hidden, generator=g, dtype=torch.float16),
    ]
    is_multimodal = torch.zeros(T, dtype=torch.bool)
    is_multimodal[MASK_ROWS] = True
    return inputs_embeds, images, is_multimodal


# Spyre keeps fp16 as DLFloat16 (9 fraction bits), so anything round-tripped through the
# card lands an ulp or two off the host fp16 oracle; vLLM's own fp16 bound for two ulps.
_RTOL_2BYTE = 2**-8


def _upstream(inputs_embeds, mm_embeddings, is_multimodal):
    return multimodal_embeddings._orig_merge_multimodal_embeddings(
        inputs_embeds.clone(), mm_embeddings, is_multimodal.clone()
    )


def test_register_installs_the_spyre_merge(monkeypatch):
    from vllm.model_executor.models import utils as vllm_utils

    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", lambda *a, **k: None)
    multimodal_embeddings.register()
    assert (
        vllm_utils._merge_multimodal_embeddings
        is multimodal_embeddings._spyre_merge_multimodal_embeddings
    )


def test_host_inputs_fall_through_to_upstream():
    inputs_embeds, images, is_multimodal = _case()
    got = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        inputs_embeds.clone(), images, is_multimodal
    )
    want = _upstream(inputs_embeds, images, is_multimodal)
    torch.testing.assert_close(got, want, atol=0, rtol=0)  # host path copies exactly


@pytest.mark.parametrize("mm_on_card", [False, True], ids=["mm_host", "mm_card"])
@pytest.mark.parametrize("mask_on_card", [False, True], ids=["mask_host", "mask_card"])
def test_spyre_merge_matches_upstream(mm_on_card, mask_on_card):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    from spyre_inference.custom_ops.utils import convert

    inputs_embeds, images, is_multimodal = _case()
    if mm_on_card:
        images = [convert(t, "spyre") for t in images]
    if mask_on_card:
        is_multimodal = convert(is_multimodal, "spyre")

    got = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        convert(inputs_embeds, "spyre"), images, is_multimodal
    )
    want = _upstream(inputs_embeds, [t.cpu() for t in images], is_multimodal.cpu())

    assert got.device.type == "spyre"
    assert got.shape == want.shape
    assert got.dtype == want.dtype
    torch.testing.assert_close(got.cpu().float(), want.float(), rtol=_RTOL_2BYTE, atol=2e-3)


def test_spyre_merge_with_no_embeddings_returns_the_inputs():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    from spyre_inference.custom_ops.utils import convert

    inputs_embeds, _, is_multimodal = _case()
    on_card = convert(inputs_embeds, "spyre")
    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        on_card, [], convert(is_multimodal, "spyre")
    )
    assert out is on_card


def test_spyre_merge_count_mismatch_fails_like_upstream():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    from spyre_inference.custom_ops.utils import convert

    inputs_embeds, _, _ = _case()
    is_multimodal = torch.zeros(T, dtype=torch.bool)
    is_multimodal[MASK_ROWS] = True
    images = [torch.randn(2, HIDDEN, dtype=torch.float16)]  # 2 rows for 5 placeholders

    with pytest.raises(ValueError, match="multimodal tokens to 5 placeholders"):
        multimodal_embeddings._spyre_merge_multimodal_embeddings(
            convert(inputs_embeds, "spyre"), images, is_multimodal
        )


def test_spyre_merge_leaves_the_text_rows_unchanged():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    from spyre_inference.custom_ops.utils import convert

    inputs_embeds, images, is_multimodal = _case()
    got = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        convert(inputs_embeds, "spyre"), images, is_multimodal
    ).cpu()
    keep = ~is_multimodal
    torch.testing.assert_close(got[keep].float(), inputs_embeds[keep].float(), rtol=_RTOL_2BYTE, atol=2e-3)
    placed = torch.cat(images)
    torch.testing.assert_close(got[is_multimodal].float(), placed.float(), rtol=_RTOL_2BYTE, atol=2e-3)

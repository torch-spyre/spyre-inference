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

"""Tests for the Spyre workaround for vLLM's ``_merge_multimodal_embeddings``.

Upstream merges by boolean-mask ``index_put_``, which has no Spyre kernel
(hard ``NotImplementedError``). The Spyre version scatters on the host and
combines with ``torch.where`` on device; these tests pin that contract and
its two error branches, none of which had direct coverage.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

_HIDDEN = 64  # one fp16 stick; not a partial stick


def test_cpu_inputs_delegate_to_upstream(monkeypatch):
    """A host-resident ``inputs_embeds`` keeps upstream's in-place merge."""
    from spyre_inference.custom_ops import multimodal_embeddings

    sentinel = object()
    calls = []

    def fake_orig(inputs_embeds, mm, is_multimodal):
        calls.append((inputs_embeds, mm, is_multimodal))
        return sentinel

    monkeypatch.setattr(multimodal_embeddings, "_orig_merge_multimodal_embeddings", fake_orig)
    inputs = torch.randn(4, _HIDDEN, dtype=torch.float16)
    mm = [torch.randn(1, _HIDDEN, dtype=torch.float16)]
    mask = torch.tensor([False, True, False, False])

    assert multimodal_embeddings._spyre_merge_multimodal_embeddings(inputs, mm, mask) is sentinel
    assert calls == [(inputs, mm, mask)]


def test_empty_embeddings_return_inputs_unchanged():
    from spyre_inference.custom_ops.multimodal_embeddings import (
        _spyre_merge_multimodal_embeddings,
    )

    inputs = torch.randn(4, _HIDDEN, dtype=torch.float16)
    mask = torch.tensor([False, True, False, False])

    assert _spyre_merge_multimodal_embeddings(inputs, [], mask) is inputs


def test_register_patches_vllm_utils(monkeypatch):
    from vllm.model_executor.models import utils as vllm_utils

    from spyre_inference.custom_ops import multimodal_embeddings

    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", vllm_utils._merge_multimodal_embeddings)
    multimodal_embeddings.register()
    assert vllm_utils._merge_multimodal_embeddings is (
        multimodal_embeddings._spyre_merge_multimodal_embeddings
    )


def _merged(inputs, mm, mask):
    from spyre_inference.custom_ops.multimodal_embeddings import (
        _spyre_merge_multimodal_embeddings,
    )

    return _spyre_merge_multimodal_embeddings(inputs, mm, mask)


def _check_rows(out_cpu, inputs_cpu, mm_flat_cpu, mask_cpu):
    assert torch.equal(out_cpu[~mask_cpu], inputs_cpu[~mask_cpu])
    assert torch.equal(out_cpu[mask_cpu], mm_flat_cpu)


@pytest.mark.parametrize("num_items", [1, 2])
def test_spyre_merge_places_embeddings_at_placeholders(default_vllm_config, num_items):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    torch.manual_seed(0)
    hidden = _HIDDEN
    inputs = torch.randn(6, hidden, dtype=torch.float16, device="spyre")
    mask = torch.tensor([False, True, False, False, True, False], device="spyre")
    # One placeholder per mm item, matching the mask's two set positions.
    mm_cpu = [torch.randn(1, hidden, dtype=torch.float16) for _ in range(num_items)]
    if num_items == 1:
        mm_cpu = [torch.randn(2, hidden, dtype=torch.float16)]
    mm = [t.to("spyre") for t in mm_cpu]

    out = _merged(inputs, mm, mask)

    assert out.device.type == "spyre"
    assert out.shape == inputs.shape and out.dtype == inputs.dtype
    flat_cpu = torch.cat([t.flatten(0, -2).cpu() for t in mm])
    _check_rows(out.cpu(), inputs.cpu(), flat_cpu, mask.cpu())


def test_spyre_merge_count_mismatch_raises_value_error(default_vllm_config):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    torch.manual_seed(0)
    hidden = _HIDDEN
    inputs = torch.randn(6, hidden, dtype=torch.float16, device="spyre")
    mask = torch.tensor([False, True, False, False, True, False], device="spyre")
    mm = [torch.randn(3, hidden, dtype=torch.float16, device="spyre")]

    with pytest.raises(ValueError, match="multimodal tokens"):
        _merged(inputs, mm, mask)


def test_spyre_merge_width_mismatch_raises_value_error(default_vllm_config):
    """Token counts agree, so the scatter itself fails: the index-put fallback
    branch, not the count-mismatch one."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    torch.manual_seed(0)
    hidden = _HIDDEN
    inputs = torch.randn(6, hidden, dtype=torch.float16, device="spyre")
    mask = torch.tensor([False, True, False, False, True, False], device="spyre")
    mm = [torch.randn(2, hidden // 2, dtype=torch.float16, device="spyre")]

    with pytest.raises(ValueError, match="Error during index put operation"):
        _merged(inputs, mm, mask)

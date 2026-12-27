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

"""The Spyre replacement for vLLM's ``_merge_multimodal_embeddings``.

vLLM's merge lowers to ``aten::_index_put_impl_``, which has no Spyre kernel,
so the plugin registers a replacement that flattens and scatters on CPU, then
selects with ``torch.where`` on device. These tests pin that contract without
a model.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

HIDDEN = 64
NUM_TOKENS = 10
MM_POSITIONS = [0, 2, 5, 7, 9]


@pytest.fixture()
def spyre_device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


def _inputs_cpu():
    values = torch.arange(NUM_TOKENS * HIDDEN, dtype=torch.int32) % 97
    return values.to(torch.float16).reshape(NUM_TOKENS, HIDDEN)


def _embeds_cpu():
    first = (500 + torch.arange(3 * HIDDEN, dtype=torch.int32)).to(torch.float16)
    second = (700 + torch.arange(2 * HIDDEN, dtype=torch.int32)).to(torch.float16)
    return first.reshape(3, HIDDEN), second.reshape(2, HIDDEN)


def _mask_cpu():
    mask = torch.zeros(NUM_TOKENS, dtype=torch.bool)
    mask[MM_POSITIONS] = True
    return mask


def _expected_merge():
    inputs = _inputs_cpu()
    first, second = _embeds_cpu()
    flat = torch.cat([first, second])
    merged = inputs.clone()
    for i, position in enumerate(MM_POSITIONS):
        merged[position] = flat[i]
    return merged


def test_cpu_inputs_delegate_to_the_upstream_merge(monkeypatch):
    from spyre_inference.custom_ops import multimodal_embeddings as mm

    sentinel = object()
    calls = []

    def fake_upstream(inputs_embeds, multimodal_embeddings, is_multimodal):
        calls.append((inputs_embeds, multimodal_embeddings, is_multimodal))
        return sentinel

    monkeypatch.setattr(mm, "_orig_merge_multimodal_embeddings", fake_upstream)

    inputs = torch.zeros(4, HIDDEN)
    embeds = [torch.zeros(2, HIDDEN)]
    mask = torch.tensor([True, False, True, False])
    assert mm._spyre_merge_multimodal_embeddings(inputs, embeds, mask) is sentinel
    assert calls == [(inputs, embeds, mask)]


def test_empty_embeddings_return_inputs_unchanged(spyre_device):
    from spyre_inference.custom_ops import multimodal_embeddings as mm

    inputs = _inputs_cpu().to(spyre_device)
    mask = _mask_cpu().to(spyre_device)
    assert mm._spyre_merge_multimodal_embeddings(inputs, [], mask) is inputs


def test_spyre_merge_scatters_multimodal_rows(spyre_device):
    from spyre_inference.custom_ops import multimodal_embeddings as mm

    first, second = _embeds_cpu()
    inputs = _inputs_cpu().to(spyre_device)
    mask = _mask_cpu().to(spyre_device)
    embeds = [first.to(spyre_device), second.to(spyre_device)]

    out = mm._spyre_merge_multimodal_embeddings(inputs, embeds, mask)
    assert out.device.type == "spyre"
    assert torch.equal(out.cpu(), _expected_merge())
    # The merge must not write into the text embedding tensor in place.
    assert torch.equal(inputs.cpu(), _inputs_cpu())


def test_spyre_merge_flattens_nested_embeddings(spyre_device):
    from spyre_inference.custom_ops import multimodal_embeddings as mm

    first, second = _embeds_cpu()
    inputs = _inputs_cpu().to(spyre_device)
    mask = _mask_cpu().to(spyre_device)
    # A 3-D batched encoder output nested in tuples and lists, as vLLM builds them.
    nested = [(first.reshape(1, 3, HIDDEN).to(spyre_device), [second.to(spyre_device)])]

    out = mm._spyre_merge_multimodal_embeddings(inputs, nested, mask)
    assert torch.equal(out.cpu(), _expected_merge())


def test_spyre_merge_count_mismatch_raises(spyre_device):
    from spyre_inference.custom_ops import multimodal_embeddings as mm

    first, second = _embeds_cpu()
    # Two rows per side, but the mask marks three placeholders.
    embeds = [first[:1].to(spyre_device), second[:1].to(spyre_device)]
    mask = torch.zeros(NUM_TOKENS, dtype=torch.bool)
    mask[MM_POSITIONS[:3]] = True
    mask = mask.to(spyre_device)
    inputs = _inputs_cpu().to(spyre_device)

    with pytest.raises(
        ValueError, match=r"Attempted to assign 1 \+ 1 = 2 multimodal tokens to 3 placeholders"
    ):
        mm._spyre_merge_multimodal_embeddings(inputs, embeds, mask)


def test_register_installs_the_spyre_merge(monkeypatch):
    from vllm.model_executor.models import utils as vllm_utils

    from spyre_inference.custom_ops import multimodal_embeddings as mm

    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", object())
    mm.register()
    assert vllm_utils._merge_multimodal_embeddings is mm._spyre_merge_multimodal_embeddings

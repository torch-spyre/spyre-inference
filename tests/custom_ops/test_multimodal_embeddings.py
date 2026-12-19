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

"""Direct tests for `spyre_inference/custom_ops/multimodal_embeddings.py`.

The merge runs inside every multimodal model on Spyre, but only behind the
vision towers' integration tests; these cover the workaround's own surface:
the CPU passthrough, the empty-tree shortcut, placement against a host
reference, the token-count-mismatch error and the `register()` patch.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.model_executor.models import utils as vllm_utils

from spyre_inference.custom_ops.multimodal_embeddings import (
    _spyre_merge_multimodal_embeddings,
    register,
)

_HIDDEN = 64
_ROWS = 11
_MASK_ROWS = [0, 3, 4, 8]


@pytest.fixture()
def spyre_device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


def _text_embeds(dtype=torch.float32):
    g = torch.Generator().manual_seed(0)
    return torch.randn(_ROWS, _HIDDEN, dtype=dtype, generator=g)


def _mask(device=None):
    mask = torch.zeros(_ROWS, dtype=torch.bool)
    mask[_MASK_ROWS] = True
    return mask.to(device) if device is not None else mask


def _mm_items(dtype=torch.float16, device="cpu"):
    g = torch.Generator().manual_seed(1)
    return [
        torch.randn(3, _HIDDEN, dtype=dtype, generator=g).to(device),
        torch.randn(1, _HIDDEN, dtype=dtype, generator=g).to(device),
    ]


def _host_reference(text, mm_items, mask):
    flat = torch.cat([m.flatten(0, -2).cpu().to(text.dtype) for m in mm_items])
    expected = text.cpu().clone()
    expected[mask.cpu()] = flat
    return expected


def test_cpu_inputs_delegate_to_upstream():
    text = _text_embeds()
    mm = _mm_items(dtype=torch.float32)
    out = _spyre_merge_multimodal_embeddings(text, mm, _mask())

    assert out is text  # upstream merges in place and returns inputs_embeds
    torch.testing.assert_close(text, _host_reference(_text_embeds(), mm, _mask()))


def test_non_spyre_inputs_keep_upstream_error_contract():
    """A token-count mismatch on the passthrough path raises upstream's ValueError."""
    text = _text_embeds()
    mm = [torch.randn(2, _HIDDEN)]  # 2 rows for 4 placeholders

    with pytest.raises(ValueError, match="multimodal tokens to"):
        _spyre_merge_multimodal_embeddings(text, mm, _mask())


@pytest.mark.parametrize(
    ("mm_device", "mm_dtype"),
    [("spyre", torch.float16), ("cpu", torch.float32)],
    ids=["mm-on-card", "mm-on-host-fp32"],
)
def test_merge_places_rows_on_spyre(spyre_device, mm_device, mm_dtype):
    text = _text_embeds().to(device=spyre_device, dtype=torch.float16)
    mm = _mm_items(dtype=mm_dtype, device=mm_device)

    out = _spyre_merge_multimodal_embeddings(text, mm, _mask(spyre_device))

    assert out.device.type == "spyre"
    assert out.shape == text.shape
    assert out.dtype == torch.float16
    torch.testing.assert_close(
        out.cpu(), _host_reference(_text_embeds().to(torch.float16), mm, _mask()),
        atol=1e-3, rtol=1e-3,
    )


def test_token_count_mismatch_raises_value_error(spyre_device):
    text = _text_embeds().to(device=spyre_device, dtype=torch.float16)
    mm = [torch.randn(3, _HIDDEN, dtype=torch.float16, device=spyre_device)]  # 3 rows, 4 placeholders

    with pytest.raises(ValueError, match="multimodal tokens to"):
        _spyre_merge_multimodal_embeddings(text, mm, _mask(spyre_device))


def test_empty_multimodal_embeddings_returns_inputs(spyre_device):
    text = _text_embeds().to(device=spyre_device, dtype=torch.float16)
    out = _spyre_merge_multimodal_embeddings(text, [], _mask(spyre_device))

    assert out is text


def test_register_installs_the_spyre_merge(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", sentinel)

    register()

    assert vllm_utils._merge_multimodal_embeddings is _spyre_merge_multimodal_embeddings

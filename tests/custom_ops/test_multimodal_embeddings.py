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

"""Spyre-safe ``_merge_multimodal_embeddings``: the CPU fallback, the on-card
scatter/where path, and the error an embedding-count mismatch raises.

Upstream's merge lowers to ``aten::_index_put_impl_``, which has no Spyre kernel,
so the Spyre path scatters on the host and combines with ``torch.where``. Every
VLM embedding call on the card goes through it; the e2e suites exercise it only
as a side effect of full model runs.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

ROWS = 12
PLACEHOLDERS = [1, 2, 3, 7, 8]
# The card stores fp16 as DLFloat16 (9 fraction bits), one fewer than fp16, so an
# exact H2D round trip is not bit-identical; compare within a couple of ulps.
_RTOL_2BYTE = 2**-8


def _prompt():
    is_multimodal = torch.zeros(ROWS, dtype=torch.bool)
    is_multimodal[PLACEHOLDERS] = True
    return is_multimodal


def _inputs(width, *, seed=0):
    gen = torch.Generator().manual_seed(seed)
    text = torch.randn(ROWS, width, generator=gen, dtype=torch.float16)
    mm = [
        torch.randn(3, width, generator=gen, dtype=torch.float16),
        torch.randn(2, width, generator=gen, dtype=torch.float16),
    ]
    return text, mm


def _upstream_reference(text, mm, is_multimodal):
    from spyre_inference.custom_ops import multimodal_embeddings

    return multimodal_embeddings._orig_merge_multimodal_embeddings(
        text.clone(), [item.clone() for item in mm], is_multimodal.clone()
    )


def _skip_without_card():
    if not spyre_available():
        pytest.skip("Spyre device not available")


def test_cpu_inputs_fall_back_to_upstream(default_vllm_config):
    """A CPU ``inputs_embeds`` keeps upstream's in-place merge, unpatched behavior."""
    from spyre_inference.custom_ops import multimodal_embeddings

    text, mm = _inputs(64)
    mask = _prompt()
    want = _upstream_reference(text, mm, mask)
    got = multimodal_embeddings._spyre_merge_multimodal_embeddings(text.clone(), mm, mask)
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_empty_mm_embeddings_return_inputs_embeds(default_vllm_config):
    """An empty embedding list is the text path; the same tensor comes back."""
    _skip_without_card()
    from spyre_inference.custom_ops import multimodal_embeddings

    text = torch.randn(ROWS, 64, dtype=torch.float16).to("spyre")
    out = multimodal_embeddings._spyre_merge_multimodal_embeddings(text, [], _prompt().to("spyre"))
    assert out is text


@pytest.mark.parametrize("width", [64, 32], ids=["aligned", "unaligned"])
@pytest.mark.parametrize(
    ("mm_device", "mask_device"),
    [("spyre", "spyre"), ("spyre", "cpu"), ("cpu", "spyre")],
    ids=["card-mm-card-mask", "card-mm-host-mask", "host-mm-card-mask"],
)
def test_spyre_merge_matches_upstream(
    default_vllm_config, monkeypatch, width, mm_device, mask_device
):
    """The on-card merge places exactly the placeholder rows, matching upstream's CPU merge.

    Width 64 is a whole number of sticks, so the result returns through the
    row-outermost layout; width 32 is not, so it returns through the convert op.
    The upstream symbol is poisoned to prove the device path never calls it.
    """
    _skip_without_card()
    from spyre_inference.custom_ops import multimodal_embeddings

    real_upstream = multimodal_embeddings._orig_merge_multimodal_embeddings
    monkeypatch.setattr(
        multimodal_embeddings,
        "_orig_merge_multimodal_embeddings",
        lambda *a, **k: pytest.fail("device path routed through upstream's merge"),
    )

    text, mm = _inputs(width)
    mask = _prompt()
    want = real_upstream(text.clone(), [item.clone() for item in mm], mask.clone())

    got = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        text.to("spyre"),
        [item.to(mm_device) for item in mm],
        mask.to(mask_device),
    )

    assert got.device.type == "spyre"
    torch.testing.assert_close(got.cpu(), want, atol=_RTOL_2BYTE, rtol=_RTOL_2BYTE)


def test_spyre_merge_accepts_nested_mm_embeddings(default_vllm_config):
    """Nested per-item lists flatten the same as flat lists."""
    _skip_without_card()
    from spyre_inference.custom_ops import multimodal_embeddings

    text, mm = _inputs(64)
    mask = _prompt()
    want = _upstream_reference(text, mm, mask)

    got = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        text.to("spyre"),
        [[item.to("spyre")] for item in mm],
        mask.to("spyre"),
    )

    torch.testing.assert_close(got.cpu(), want, atol=_RTOL_2BYTE, rtol=_RTOL_2BYTE)


def test_spyre_merge_single_token_step(default_vllm_config):
    """A one-token image step (a chunk ending on a placeholder) merges correctly."""
    _skip_without_card()
    from spyre_inference.custom_ops import multimodal_embeddings

    gen = torch.Generator().manual_seed(0)
    text = torch.randn(1, 64, generator=gen, dtype=torch.float16)
    mm = [torch.randn(1, 64, generator=gen, dtype=torch.float16)]
    mask = torch.tensor([True])
    want = _upstream_reference(text, mm, mask)

    got = multimodal_embeddings._spyre_merge_multimodal_embeddings(
        text.to("spyre"), [item.to("spyre") for item in mm], mask.to("spyre")
    )

    torch.testing.assert_close(got.cpu(), want, atol=_RTOL_2BYTE, rtol=_RTOL_2BYTE)


def test_spyre_merge_count_mismatch_raises(default_vllm_config):
    """Fewer mm tokens than placeholders raises, with the expected-count expression."""
    _skip_without_card()
    from spyre_inference.custom_ops import multimodal_embeddings

    text, mm = _inputs(64)
    mask = torch.zeros(ROWS, dtype=torch.bool)
    mask[[1, 2, 3]] = True

    with pytest.raises(ValueError, match="= 2 multimodal tokens to 3 placeholders"):
        multimodal_embeddings._spyre_merge_multimodal_embeddings(
            text.to("spyre"), [mm[0][:2].to("spyre")], mask.to("spyre")
        )


def test_register_replaces_vllm_merge_symbol(monkeypatch):
    """``register`` points vLLM at the Spyre merge, wherever the symbol pointed before."""
    from vllm.model_executor.models import utils as vllm_utils

    from spyre_inference.custom_ops import multimodal_embeddings

    def sentinel(*a, **k):
        return None

    monkeypatch.setattr(vllm_utils, "_merge_multimodal_embeddings", sentinel)

    multimodal_embeddings.register()

    assert (
        vllm_utils._merge_multimodal_embeddings
        is multimodal_embeddings._spyre_merge_multimodal_embeddings
    )

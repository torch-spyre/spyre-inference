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

The replacement (a monkeypatch applied by ``custom_ops.register_all``) scatters the
multimodal rows on CPU and combines via ``torch.where``, because the boolean-mask
``index_put_`` it replaces has no Spyre kernel. Every image/video step on Spyre goes
through it; these tests pin its placement, its passthrough cases and its error path.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

HIDDEN = 128  # two fp16 sticks, so row_outermost_layout is representable


@pytest.fixture()
def spyre_device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


def _prompt(num_tokens: int, rows: list[int]) -> torch.Tensor:
    mask = torch.zeros(num_tokens, dtype=torch.bool)
    mask[rows] = True
    return mask


def _batched_encoder_output(num_items: int, tokens_per_item: int):
    """One batched [total_tokens, HIDDEN] encoder output; items are views at
    nonzero storage offsets, the shape the Spyre path moves to CPU before cat."""
    enc = torch.randn(num_items * tokens_per_item, HIDDEN, dtype=torch.float16)
    return enc, [enc[i * tokens_per_item : (i + 1) * tokens_per_item] for i in range(num_items)]


def _expected_merge(inputs_embeds, mm_embeddings, is_multimodal):
    expected = inputs_embeds.clone()
    flat = torch.cat([t.flatten(0, -2) for t in mm_embeddings])
    expected[is_multimodal] = flat
    return expected


def test_cpu_inputs_delegate_to_upstream_semantics():
    """CPU inputs take upstream's merge unchanged (the patch only intercepts Spyre)."""
    from spyre_inference.custom_ops.multimodal_embeddings import (
        _spyre_merge_multimodal_embeddings,
    )

    torch.manual_seed(0)
    enc, mm = _batched_encoder_output(2, 3)
    inputs = torch.randn(10, HIDDEN, dtype=torch.float16)
    mask = _prompt(10, [1, 2, 5, 6, 7, 8])

    out = _spyre_merge_multimodal_embeddings(inputs.clone(), mm, mask.clone())

    torch.testing.assert_close(out, _expected_merge(inputs, mm, mask), atol=0, rtol=0)


def test_spyre_merge_places_rows_at_the_placeholders(spyre_device):
    """Image rows land on the masked positions, text rows pass through untouched."""
    from spyre_inference.custom_ops.multimodal_embeddings import (
        _spyre_merge_multimodal_embeddings,
    )

    torch.manual_seed(0)
    enc, mm = _batched_encoder_output(2, 3)
    inputs = torch.randn(10, HIDDEN, dtype=torch.float16)
    mask = _prompt(10, [0, 1, 4, 5, 6, 9])

    out = _spyre_merge_multimodal_embeddings(inputs.to(spyre_device), mm, mask.to(spyre_device))

    assert out.device.type == "spyre"
    assert out.dtype == torch.float16
    # cpu->spyre fp16 transfers are not bit-exact, so compare with the repo's tolerance.
    torch.testing.assert_close(out.cpu(), _expected_merge(inputs, mm, mask), atol=1e-2, rtol=1e-2)
    # Text rows are bit-identical copies of the source embeddings.
    text_rows = ~mask
    torch.testing.assert_close(out.cpu()[text_rows], inputs[text_rows], atol=1e-2, rtol=1e-2)


def test_spyre_merge_accepts_a_single_tensor_of_embeddings(spyre_device):
    """NestedTensors may be one [tokens, hidden] tensor, not only a list of views."""
    from spyre_inference.custom_ops.multimodal_embeddings import (
        _spyre_merge_multimodal_embeddings,
    )

    torch.manual_seed(0)
    enc = torch.randn(4, HIDDEN, dtype=torch.float16)
    inputs = torch.randn(8, HIDDEN, dtype=torch.float16)
    mask = _prompt(8, [0, 3, 6, 7])

    out = _spyre_merge_multimodal_embeddings(inputs.to(spyre_device), enc, mask.to(spyre_device))

    torch.testing.assert_close(
        out.cpu(), _expected_merge(inputs, [enc], mask), atol=1e-2, rtol=1e-2
    )


def test_spyre_merge_with_no_embeddings_returns_inputs_unchanged(spyre_device):
    """An empty embedding list short-circuits before any transfer."""
    from spyre_inference.custom_ops.multimodal_embeddings import (
        _spyre_merge_multimodal_embeddings,
    )

    inputs = torch.randn(4, HIDDEN, dtype=torch.float16, device=spyre_device)
    mask = _prompt(4, [0]).to(spyre_device)

    out = _spyre_merge_multimodal_embeddings(inputs, [], mask)

    assert out is inputs


def test_spyre_merge_token_count_mismatch_raises_with_counts(spyre_device):
    """Fewer embedding rows than placeholders surfaces the upstream-style ValueError."""
    from spyre_inference.custom_ops.multimodal_embeddings import (
        _spyre_merge_multimodal_embeddings,
    )

    torch.manual_seed(0)
    _, mm = _batched_encoder_output(1, 2)  # two rows for three placeholders
    inputs = torch.randn(8, HIDDEN, dtype=torch.float16)
    mask = _prompt(8, [1, 3, 5])

    with pytest.raises(ValueError, match="multimodal tokens to 3 placeholders"):
        _spyre_merge_multimodal_embeddings(inputs.to(spyre_device), mm, mask.to(spyre_device))


def test_register_patches_vllm_merge():
    """``register()`` points vLLM's merge at the Spyre replacement, restoring cleanly."""
    from vllm.model_executor.models import utils as vllm_utils

    from spyre_inference.custom_ops import multimodal_embeddings

    saved = vllm_utils._merge_multimodal_embeddings
    try:
        multimodal_embeddings.register()
        assert (
            vllm_utils._merge_multimodal_embeddings
            is multimodal_embeddings._spyre_merge_multimodal_embeddings
        )
    finally:
        vllm_utils._merge_multimodal_embeddings = saved

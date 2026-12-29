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

"""Final online-softmax normalization, with and without attention sinks.

Both attention kernels (paged prefill, batched decode) end in ``normalize``; a wrong
denominator corrupts every token silently. The exponent-safety argument in its
docstring (the sink is folded into the max first, so no exponent exceeds 0 in fp16)
holds only because of that fold, so it is pinned here on the device in fp16.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.v1.attention.ops.sinks import normalize

pytestmark = pytest.mark.attention


def _carry(scores, values):
    """tile_max/tile_sum/tile_output, as the kernels hand them to normalize."""
    tile_max = scores.amax(dim=-1, keepdim=True)
    p = torch.exp(scores - tile_max)
    tile_output = torch.matmul(p.unsqueeze(-2), values).squeeze(-2)
    return tile_max, p.sum(dim=-1, keepdim=True), tile_output


def _reference(scores, values, sinks):
    """fp32 softmax with an optional sink logit, the semantics normalize must reproduce."""
    scores = scores.float()
    values = values.float()
    m = scores.amax(dim=-1, keepdim=True)
    if sinks is not None:
        m = torch.maximum(m, sinks.float())
    p = torch.exp(scores - m)
    out = torch.matmul(p.unsqueeze(-2).float(), values).squeeze(-2)
    den = p.sum(dim=-1, keepdim=True)
    if sinks is not None:
        den = den + torch.exp(sinks.float() - m)
    return out / den


def _random_case(seed, shape, head_size):
    torch.manual_seed(seed)
    scores = torch.randn(*shape, dtype=torch.float16) * 2.0
    values = torch.randn(*shape, head_size, dtype=torch.float16)
    return scores, values


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_normalize_without_sinks_is_plain_division(dtype):
    torch.manual_seed(0)
    tile_max = torch.zeros(2, 2, 3, 1, dtype=dtype)
    tile_sum = torch.rand(2, 2, 3, 1, dtype=dtype) + 0.5
    tile_output = torch.randn(2, 2, 3, 8, dtype=dtype)
    actual = normalize(tile_max, tile_sum, tile_output, None)
    torch.testing.assert_close(actual, tile_output / tile_sum)


def test_sink_below_running_max_leaves_the_softmax_almost_untouched():
    tile_max = torch.zeros(2, 2, 3, 1)
    tile_sum = torch.rand(2, 2, 3, 1) + 0.5
    tile_output = torch.randn(2, 2, 3, 8)
    sinks = torch.full((2, 2, 1, 1), -20.0)
    expected = tile_output / (tile_sum + torch.exp(sinks - tile_max))
    torch.testing.assert_close(normalize(tile_max, tile_sum, tile_output, sinks), expected)


def test_sink_equal_to_running_max_adds_exactly_one():
    tile_max = torch.zeros(2, 2, 3, 1)
    tile_sum = torch.rand(2, 2, 3, 1) + 0.5
    tile_output = torch.randn(2, 2, 3, 8)
    sinks = torch.zeros(2, 2, 1, 1)
    expected = tile_output / (tile_sum + 1.0)
    torch.testing.assert_close(normalize(tile_max, tile_sum, tile_output, sinks), expected)


def test_sink_above_running_max_rescales_into_the_sink_frame():
    tile_max = torch.zeros(2, 2, 3, 1)
    tile_sum = torch.rand(2, 2, 3, 1) + 0.5
    tile_output = torch.randn(2, 2, 3, 8)
    sinks = torch.full((2, 2, 1, 1), 5.0)
    rescale = torch.exp(tile_max - sinks)
    expected = tile_output * rescale / (tile_sum * rescale + 1.0)
    torch.testing.assert_close(normalize(tile_max, tile_sum, tile_output, sinks), expected)


def test_fully_masked_row_with_a_sink_yields_a_finite_zero():
    """Zero valid keys is a point mass on the sink, which contributes no value."""
    tile_max = torch.full((2, 3, 1), float("-inf"))
    tile_sum = torch.zeros(2, 3, 1)
    tile_output = torch.zeros(2, 3, 8)
    sinks = torch.zeros(2, 3, 1)
    out = normalize(tile_max, tile_sum, tile_output, sinks)
    assert torch.isfinite(out).all()
    assert (out == 0).all()


@pytest.mark.parametrize("sink_logit", [None, -8.0, 0.0, 8.0])
def test_normalize_matches_fp32_reference_on_spyre(sink_logit):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    # Prefill call shape: sinks.unsqueeze(-1), [num_kv_heads, num_queries_per_kv, 1, 1],
    # against tile_max [num_kv_heads, num_queries_per_kv, padded_query_len, 1].
    scores, values = _random_case(0, (2, 2, 3, 24), 8)
    sink_t = (
        None
        if sink_logit is None
        else torch.full((2, 2, 1, 1), sink_logit, dtype=torch.float16)
    )
    device = torch.device("spyre")
    carry = _carry(scores.to(device), values.to(device))
    out = normalize(*carry, None if sink_t is None else sink_t.to(device))
    expected = _reference(scores, values, sink_t)
    torch.testing.assert_close(out.cpu().float(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("sink_logit", [-8.0, 8.0])
def test_normalize_broadcasts_sinks_over_the_batch_on_spyre(sink_logit):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    # Decode call shape: tile_max [1, num_seqs, num_kv_heads, num_queries_per_kv, 1]
    # against sinks [num_kv_heads, num_queries_per_kv, 1], right-aligned.
    scores, values = _random_case(1, (1, 2, 2, 2, 16), 8)
    sink_t = torch.full((2, 2, 1), sink_logit, dtype=torch.float16)
    device = torch.device("spyre")
    carry = _carry(scores.to(device), values.to(device))
    out = normalize(*carry, sink_t.to(device))
    expected = _reference(scores, values, sink_t.float())
    torch.testing.assert_close(out.cpu().float(), expected, atol=2e-2, rtol=2e-2)


def test_sink_far_above_the_scores_does_not_overflow_fp16_on_spyre():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    scores = torch.full((1, 1, 1, 16), -20.0, dtype=torch.float16)
    values = torch.randn(1, 1, 1, 16, 8, dtype=torch.float16)
    sinks = torch.full((1, 1, 1), 20.0, dtype=torch.float16)
    device = torch.device("spyre")
    carry = _carry(scores.to(device), values.to(device))
    out = normalize(*carry, sinks.to(device))
    assert torch.isfinite(out).all()
    # exp(-40) underflows to 0, so the output is exactly the zero a point-mass sink gives.
    assert out.abs().max().item() < 1e-3


def test_sink_far_below_the_scores_vanishes_on_spyre():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    scores = torch.full((1, 1, 1, 16), 20.0, dtype=torch.float16)
    values = torch.randn(1, 1, 1, 16, 8, dtype=torch.float16)
    sinks = torch.full((1, 1, 1), -20.0, dtype=torch.float16)
    device = torch.device("spyre")
    carry = _carry(scores.to(device), values.to(device))
    with_sink = normalize(*carry, sinks.to(device))
    without_sink = normalize(*carry, None)
    torch.testing.assert_close(with_sink.cpu(), without_sink.cpu(), atol=1e-3, rtol=1e-3)

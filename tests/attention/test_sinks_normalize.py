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

"""The sinks tail of the online softmax (``sinks.normalize``), both call-site shapes.

``page_attn_prefill`` and ``batched_decode`` end their page walk here, sinks or not.
The sink path lifts the running max to the sink before the exponential is formed
(gpt-oss seeds the max with the sink), so no exponent exceeds 0 in fp16; these tests
pin that lift, the broadcast against the query-row axis, and the fully masked row,
which only has a finite answer when a sink is present.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.v1.attention.ops.sinks import normalize


def _state(scores, values):
    """The online-softmax state a page walk would leave behind, from raw scores."""
    maxes = scores.amax(dim=-1, keepdim=True)
    probs = torch.exp(scores - maxes)
    return (
        maxes,
        probs.sum(dim=-1, keepdim=True),
        torch.matmul(probs.unsqueeze(-2), values).squeeze(-2),
    )


def _softmax_with_sink_reference(scores, values, sink):
    """softmax over [scores..., sink] with the sink contributing no value (gpt-oss)."""
    cat = torch.cat([scores, sink], dim=-1)
    probs = torch.softmax(cat, dim=-1)[..., :-1]
    return torch.matmul(probs.unsqueeze(-2), values).squeeze(-2)


# (kv, q, row_len, head): page_attn_prefill has the query-row axis, batched_decode does not.
_SHAPES = [(2, 4, 37, 64), (2, 4, 1, 64)]


def _case(kv, q, rows, head, dtype, seed=0):
    torch.manual_seed(seed)
    scores = torch.randn(kv, q, rows, 9, dtype=torch.float32).to(dtype)
    values = torch.randn(kv, q, rows, 9, head, dtype=torch.float32).to(dtype)
    sinks = (torch.randn(kv, q, 1, dtype=torch.float32) * 4).to(dtype)
    return scores, values, sinks


@pytest.mark.parametrize("kv,q,rows,head", _SHAPES)
def test_without_sinks_is_plain_division(kv, q, rows, head):
    tile_max, tile_sum, tile_output = _state(*_case(kv, q, rows, head, torch.float32)[:2])
    assert torch.equal(normalize(tile_max, tile_sum, tile_output), tile_output / tile_sum)


@pytest.mark.parametrize("kv,q,rows,head", _SHAPES)
def test_matches_softmax_with_sink_column(kv, q, rows, head):
    """The sink joins the denominator once; probabilities redistribute, values don't move."""
    scores, values, sinks = _case(kv, q, rows, head, torch.float32)
    tile_max, tile_sum, tile_output = _state(scores, values)
    sink = sinks.unsqueeze(-1)  # the prefill call site; broadcasts over the row axis
    got = normalize(tile_max, tile_sum, tile_output, sink)
    expected = _softmax_with_sink_reference(scores, values, sink.expand_as(tile_max))
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_batched_decode_shape_broadcasts_sinks_over_the_batch():
    """batched_decode merges to [B, kv, q, 1]; sinks [kv, q, 1] broadcast over B."""
    kv, q, head, batch, slots = 2, 4, 64, 3, 5
    torch.manual_seed(0)
    scores = torch.randn(batch, kv, q, slots, dtype=torch.float32)
    values = torch.randn(batch, kv, q, slots, head, dtype=torch.float32)
    sinks = torch.randn(kv, q, 1, dtype=torch.float32) * 4
    tile_max, tile_sum, tile_output = _state(scores, values)
    got = normalize(tile_max, tile_sum, tile_output, sinks)
    expected = _softmax_with_sink_reference(
        scores, values, sinks.unsqueeze(0).expand(batch, -1, -1, -1)
    )
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_sink_above_every_score_keeps_fp16_finite():
    """exp(sink - max) overflows fp16 (max 65504) when the sink outruns the scores;
    the lift is what keeps the denominator representable."""
    kv, q, rows, head = 2, 4, 17, 64
    scores, values, sinks = _case(kv, q, rows, head, torch.float16)
    tile_max, tile_sum, tile_output = _state(scores, values)
    sinks = tile_max + 13.0  # per row; exp(13) is past fp16's max
    got = normalize(tile_max, tile_sum, tile_output, sinks)
    assert torch.isfinite(got).all()
    expected = _softmax_with_sink_reference(scores.float(), values.float(), sinks.float())
    torch.testing.assert_close(got.float(), expected, atol=2e-2, rtol=1e-2)


def test_sink_absorbs_all_the_mass():
    kv, q, rows, head = 1, 2, 9, 64
    scores, values, _ = _case(kv, q, rows, head, torch.float32)
    tile_max, tile_sum, tile_output = _state(scores, values)
    sinks = torch.full((kv, q, rows, 1), 30.0)
    got = normalize(tile_max, tile_sum, tile_output, sinks)
    torch.testing.assert_close(got, torch.zeros_like(got), atol=1e-4, rtol=0)


def test_negligible_sink_is_plain_softmax():
    kv, q, rows, head = 1, 2, 9, 64
    scores, values, _ = _case(kv, q, rows, head, torch.float32)
    tile_max, tile_sum, tile_output = _state(scores, values)
    sinks = torch.full((kv, q, rows, 1), -30.0)
    got = normalize(tile_max, tile_sum, tile_output, sinks)
    torch.testing.assert_close(got, tile_output / tile_sum, atol=1e-5, rtol=1e-5)


def test_fully_masked_row_with_sink_is_zero_not_nan():
    """A padded query row never leaves the -inf init state; without a sink 0/0 is NaN,
    with one the sink alone carries the denominator and the row is a clean zero."""
    kv, q, rows, head = 1, 2, 4, 64
    tile_max = torch.full((kv, q, rows, 1), float("-inf"))
    tile_sum = torch.zeros(kv, q, rows, 1)
    tile_output = torch.zeros(kv, q, rows, head)
    sinks = torch.zeros(kv, q, 1, 1)
    got = normalize(tile_max, tile_sum, tile_output, sinks)
    assert torch.isfinite(got).all()
    assert torch.equal(got, torch.zeros_like(got))


def test_on_card_matches_fp32_host_reference():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    kv, q, rows, head = 2, 4, 37, 64
    scores, values, sinks = _case(kv, q, rows, head, torch.float32, seed=1)
    tile_max, tile_sum, tile_output = _state(scores, values)
    input_sinks = sinks.unsqueeze(-1)
    args = (t.to("spyre", dtype=torch.float16) for t in (tile_max, tile_sum, tile_output))
    tile_max, tile_sum, tile_output = args
    got = normalize(tile_max, tile_sum, tile_output, input_sinks.to("spyre", dtype=torch.float16))
    expected = _softmax_with_sink_reference(scores, values, input_sinks.expand(kv, q, rows, 1))
    torch.testing.assert_close(got.cpu().float(), expected, atol=2e-2, rtol=1e-2)

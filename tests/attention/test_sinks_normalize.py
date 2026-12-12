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

"""Card-free tests for the final online-softmax normalization with attention sinks.

CPU-only by construction: torch.manual_seed would also seed the Spyre device, and on a
host whose card does not answer, that call (or any device op) fails the test and, worse,
the senlib abort takes the whole pytest process down.
"""

import pytest
import torch

from spyre_inference.v1.attention.ops.sinks import normalize


def _carry(scores: torch.Tensor, values: torch.Tensor):
    """Online-softmax carry (max, denominator, weighted values) for score rows."""
    m = scores.amax(dim=-1, keepdim=True)
    p = torch.exp(scores - m)
    return m, p.sum(dim=-1, keepdim=True), p @ values


def _reference(scores: torch.Tensor, values: torch.Tensor, sinks: torch.Tensor):
    """Softmax over the score rows and the sink logit, sink contributing no value."""
    m = torch.maximum(scores.amax(dim=-1, keepdim=True), sinks)
    w = torch.exp(scores - m)
    denom = w.sum(dim=-1, keepdim=True) + torch.exp(sinks - m)
    return w @ values / denom


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_no_sinks_is_plain_division(dtype):
    tile_max = torch.randn(2, 3, 5, 1, dtype=dtype)
    tile_sum = torch.rand(2, 3, 5, 1, dtype=dtype) + 0.5
    tile_output = torch.randn(2, 3, 5, 7, dtype=dtype)
    out = normalize(tile_max, tile_sum, tile_output, None)
    torch.testing.assert_close(out, tile_output / tile_sum)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sinks_match_reference_softmax(dtype):
    # A CPU generator: torch.manual_seed also seeds the Spyre device.
    gen = torch.Generator().manual_seed(0)
    scores = torch.randn(4, 6, 9, generator=gen) * 4
    values = torch.randn(4, 9, 3, generator=gen)
    sinks = torch.randn(4, 1, generator=gen) * 4  # [heads, 1] broadcasts over rows
    carry = _carry(scores.to(dtype), values.to(dtype))
    out = normalize(*carry, sinks.unsqueeze(-1).to(dtype)).float()
    ref = _reference(scores, values, sinks.unsqueeze(-1))
    tol = dict(rtol=1e-3, atol=1e-3) if dtype == torch.float16 else dict(rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(out, ref, **tol)


def test_sink_larger_than_scores_contributes_one_count():
    # Sink dominates the row: output is values weighted by exp(s - sink), all far below 1.
    scores = torch.full((1, 4), -30.0)
    values = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2)
    sinks = torch.tensor([[[10.0]]])
    m, sum_, out_ = _carry(scores, values)
    out = normalize(m, sum_, out_, sinks)
    w = torch.exp(scores - 10.0)
    ref = w @ values / (w.sum(dim=-1, keepdim=True) + 1.0)
    torch.testing.assert_close(out, ref)


def test_minus_inf_tile_max_gives_zeros_not_nan():
    # A fully masked row carries -inf; the lifted max keeps every exponent at or below 0.
    tile_max = torch.full((2, 1, 1), float("-inf"))
    tile_sum = torch.zeros(2, 1, 1)
    tile_output = torch.zeros(2, 1, 5)
    sinks = torch.full((2, 1, 1), 3.0)
    out = normalize(tile_max, tile_sum, tile_output, sinks)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.zeros_like(out))


def test_minus_inf_sink_matches_no_sinks_exactly():
    # exp(-inf - new_max) is exactly 0, so a -inf sink adds nothing to the denominator.
    gen = torch.Generator().manual_seed(1)
    scores = torch.randn(3, 7, generator=gen)
    values = torch.randn(3, 7, 4, generator=gen)
    m, sum_, out_ = _carry(scores, values)
    with_sink = normalize(m, sum_, out_, torch.full((3, 1, 1), float("-inf")))
    without_sink = normalize(m, sum_, out_, None)
    torch.testing.assert_close(with_sink, without_sink, rtol=0, atol=0)


def test_per_head_sinks_apply_independently():
    # Each head has its own sink; the broadcast must not leak across heads.
    gen = torch.Generator().manual_seed(2)
    scores = torch.randn(2, 5, 6, generator=gen)
    values = torch.randn(2, 6, 3, generator=gen)
    sinks = torch.tensor([[[0.0]], [[20.0]]])  # [kv, 1, 1]: second head's sink takes over
    m, sum_, out_ = _carry(scores, values)
    out = normalize(m, sum_, out_, sinks)
    for h in range(2):
        ref = _reference(scores[h : h + 1], values[h : h + 1], sinks[h : h + 1])
        torch.testing.assert_close(out[h : h + 1], ref, rtol=1e-6, atol=1e-6)

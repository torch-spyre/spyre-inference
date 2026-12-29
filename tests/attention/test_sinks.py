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

"""Unit tests for ``ops.sinks.normalize``: the online-softmax final step with sinks.

The decoder kernels (``page_attn_prefill_kernel`` and the batched-decode merge) call this
once after their tile walk, and every kernel-level test observes it only through compiled
kernels.
The corner math (sink lifted into the max, fully masked rows, exponent range) is pinned
here directly. The card test is gated on ``spyre_available()``; the rest run anywhere.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.v1.attention.ops.sinks import normalize

HEAD_DIM = 8


def _rand(*shape):
    # A local generator: torch.manual_seed seeds every device, which starts the Spyre
    # runtime even in tests that only need CPU tensors.
    return torch.randn(*shape, generator=torch.Generator().manual_seed(0))


def _softmax_with_sink_reference(scores, values, sinks):
    """Independent reference: the sink is one extra logit contributing no value."""
    sink_col = sinks.broadcast_to(scores.shape[:-1] + (1,))
    probs = torch.softmax(torch.cat([scores, sink_col], dim=-1).float(), dim=-1)[..., :-1]
    return torch.einsum("...t,...td->...d", probs, values.float())


def _online_state(scores, values):
    """The (running max, sum, weighted values) the kernels carry for ``scores @ values``."""
    tile_max = scores.amax(dim=-1, keepdim=True)
    weights = torch.exp(scores - tile_max)
    return (
        tile_max,
        weights.sum(dim=-1, keepdim=True),
        torch.einsum("...t,...td->...d", weights, values),
    )


@pytest.mark.parametrize(
    "scores_shape,sinks_shape",
    [
        ((5, 11), (5, 1)),             # one score row per sink (decode merge output)
        ((2, 3, 7, 13), (2, 3, 1, 1)), # prefill: kv/group/query-rows tiles
        ((2, 3, 11), (2, 3, 1)),       # batched decode merged slots
        ((4, 9), (1, 1)),              # sink broadcasts over rows
    ],
)
def test_matches_softmax_with_sink(scores_shape, sinks_shape):
    scores = _rand(*scores_shape)
    values = _rand(*scores_shape[:-1], scores_shape[-1], HEAD_DIM)
    sinks = _rand(*sinks_shape)
    tile_max, tile_sum, tile_output = _online_state(scores, values)
    got = normalize(tile_max, tile_sum, tile_output, sinks)
    expected = _softmax_with_sink_reference(scores, values, sinks)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


def test_without_sinks_returns_plain_ratio():
    tile_max = _rand(3, 4, 1)
    tile_sum = torch.rand(3, 4, 1, generator=torch.Generator().manual_seed(0)) + 0.5
    tile_output = _rand(3, 4, HEAD_DIM)
    torch.testing.assert_close(
        normalize(tile_max, tile_sum, tile_output),
        tile_output / tile_sum,
        rtol=0,
        atol=0,
    )


def test_fully_masked_row_with_sink_is_zero_not_nan():
    # A fully -inf scores row leaves tile_max=-inf, tile_sum=0, tile_output=0. The sink is
    # the only logit left, so the row must come out all zero rather than 0/0.
    tile_max = torch.full((2, 3, 1), float("-inf"))
    tile_sum = torch.zeros(2, 3, 1)
    tile_output = torch.zeros(2, 3, HEAD_DIM)
    sinks = _rand(2, 3, 1)
    got = normalize(tile_max, tile_sum, tile_output, sinks)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, torch.zeros_like(got), rtol=0, atol=0)


def test_dominant_sink_swallows_the_softmax_mass():
    scores = _rand(2, 9)
    values = _rand(2, 9, HEAD_DIM)
    tile_max, tile_sum, tile_output = _online_state(scores, values)
    sinks = torch.full((2, 1), 30.0)
    got = normalize(tile_max, tile_sum, tile_output, sinks)
    torch.testing.assert_close(got, torch.zeros_like(got), rtol=0, atol=1e-9)


def test_negligible_sink_barely_moves_the_denominator():
    scores = _rand(2, 9) * 5.0  # spread wide enough that exp(sink - tile_max) vanishes
    values = _rand(2, 9, HEAD_DIM)
    tile_max, tile_sum, tile_output = _online_state(scores, values)
    sinks = torch.full((2, 1), -30.0)
    got = normalize(tile_max, tile_sum, tile_output, sinks)
    torch.testing.assert_close(got, tile_output / tile_sum, rtol=1e-5, atol=1e-6)


def test_exponents_never_exceed_zero():
    # exp() overflows fp32 far below 100 and fp16 far below 12; the sink is lifted into the
    # running max first, so no exponent exceeds 0 whatever the absolute magnitudes.
    tile_max = torch.full((2, 1), 100.0)
    tile_sum = torch.full((2, 1), 3.0)
    tile_output = torch.full((2, HEAD_DIM), 7.0)
    cases = {100.0: 7.0 / 4.0, -100.0: 7.0 / 3.0, 0.0: 7.0 / 3.0}
    for sink, want in cases.items():
        out = normalize(tile_max, tile_sum, tile_output, torch.full((2, 1), sink))
        torch.testing.assert_close(out, torch.full_like(out, want), rtol=1e-6, atol=1e-7)
    got16 = normalize(
        tile_max.half(), tile_sum.half(), tile_output.half(), torch.full((2, 1), 100.0, dtype=torch.float16)
    )
    torch.testing.assert_close(got16, torch.full_like(got16, 1.75), rtol=1e-2, atol=1e-2)


def test_sink_exactly_at_the_running_max():
    scores = _rand(2, 13)
    values = _rand(2, 13, HEAD_DIM)
    tile_max, tile_sum, tile_output = _online_state(scores, values)
    sinks = tile_max.clone()  # ties with the largest score; neither side may be special-cased
    got = normalize(tile_max, tile_sum, tile_output, sinks)
    expected = _softmax_with_sink_reference(scores, values, sinks)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not spyre_available(), reason="Spyre device not available")
@pytest.mark.parametrize("use_sinks", [False, True])
def test_normalize_on_spyre_matches_fp32_reference(use_sinks):
    scores = _rand(2, 3, 7, 13)
    values = _rand(2, 3, 7, 13, HEAD_DIM)
    sinks = (
        torch.linspace(-2.5, 8.5, 3)[None, :, None, None].expand(2, 3, 7, 1).contiguous()
        if use_sinks
        else None
    )
    tile_max, tile_sum, tile_output = _online_state(scores, values)
    expected = normalize(tile_max, tile_sum, tile_output, sinks)
    got = normalize(
        tile_max.half().to("spyre"),
        tile_sum.half().to("spyre"),
        tile_output.half().to("spyre"),
        sinks.half().to("spyre") if sinks is not None else None,
    )
    assert got.device.type == "spyre"
    torch.testing.assert_close(got.float().cpu(), expected, rtol=1e-2, atol=1e-2)

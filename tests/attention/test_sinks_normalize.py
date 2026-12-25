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

"""Card-free tests for the attention-sink normalization used by both attention walks."""

import pytest
import torch

from spyre_inference.v1.attention.ops.sinks import normalize


def _reference(scores, values, sinks):
    """Softmax over the scores plus the sink, from scratch, in float64."""
    scores = scores.double()
    values = values.double()
    m = scores.amax(-1, keepdim=True)
    if sinks is not None:
        m = torch.maximum(m, sinks.double())
    p = (scores - m).exp()
    denom = p.sum(-1, keepdim=True)
    if sinks is not None:
        denom = denom + (sinks.double() - m).exp()
    return (p.unsqueeze(-1) * values).sum(-2) / denom


def _tiles(scores, values):
    """The running max, denominator and weighted values an online-softmax walk holds."""
    tile_max = scores.amax(-1, keepdim=True)
    p = (scores - tile_max).exp()
    tile_sum = p.sum(-1, keepdim=True)
    tile_output = (p.unsqueeze(-1) * values).sum(-2)
    return tile_max, tile_sum, tile_output


def _case(shape, sink_shape, gen, dtype=torch.float32):
    scores = torch.randn(*shape, dtype=dtype, generator=gen)
    values = torch.randn(*shape, 8, dtype=dtype, generator=gen)
    if sink_shape is None:
        sinks = None
    else:
        sinks = torch.randn(*sink_shape, dtype=dtype, generator=gen)
    return scores, values, sinks


@pytest.mark.parametrize("sinks", [False, True], ids=["no_sinks", "sinks"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matches_from_scratch_reference(sinks, dtype):
    gen = torch.Generator().manual_seed(0)
    scores, values, sink_logits = _case((2, 4, 8), (2, 4, 1) if sinks else None, gen, dtype)
    tile_max, tile_sum, tile_output = _tiles(scores, values)
    result = normalize(tile_max, tile_sum, tile_output, sink_logits)
    expected = _reference(scores, values, sink_logits)
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6, check_dtype=False)


def test_sink_below_the_running_max_is_nearly_free():
    gen = torch.Generator().manual_seed(1)
    scores, values, _ = _case((3, 16), None, gen)
    sinks = torch.full((3, 1), -20.0)
    tile_max, tile_sum, tile_output = _tiles(scores, values)
    with_sinks = normalize(tile_max, tile_sum, tile_output, sinks)
    without_sinks = normalize(tile_max, tile_sum, tile_output, None)
    torch.testing.assert_close(with_sinks, without_sinks, rtol=1e-5, atol=1e-6)


def test_sink_above_the_running_max_takes_the_mass():
    gen = torch.Generator().manual_seed(2)
    scores = torch.randn(3, 16, generator=gen) - 10.0
    values = torch.randn(3, 16, 8, generator=gen)
    sinks = torch.full((3, 1), 10.0)
    tile_max, tile_sum, tile_output = _tiles(scores, values)
    result = normalize(tile_max, tile_sum, tile_output, sinks)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16])
def test_a_dominant_sink_does_not_overflow_fp16(dtype):
    """The max is lifted to the sink before exponentiating, so no exponent exceeds 0."""
    gen = torch.Generator().manual_seed(3)
    scores = (torch.randn(2, 8, generator=gen) - 50.0).to(dtype)
    values = torch.randn(2, 8, 4, generator=gen).to(dtype)
    sinks = torch.zeros(2, 1, dtype=dtype)
    tile_max, tile_sum, tile_output = _tiles(scores.float(), values.float())
    tile_max, tile_sum, tile_output = (t.to(dtype) for t in (tile_max, tile_sum, tile_output))
    result = normalize(tile_max, tile_sum, tile_output, sinks)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=1e-3)


def test_sinks_broadcast_over_the_query_axis():
    gen = torch.Generator().manual_seed(4)
    scores = torch.randn(2, 4, 6, 16, generator=gen)
    values = torch.randn(2, 4, 6, 16, 8, generator=gen)
    sinks = torch.randn(4, 1, 1, generator=gen) * 4.0
    tile_max, tile_sum, tile_output = _tiles(scores, values)
    result = normalize(tile_max, tile_sum, tile_output, sinks)
    expected = _reference(scores, values, sinks)
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6, check_dtype=False)


def test_inputs_are_not_mutated():
    gen = torch.Generator().manual_seed(5)
    scores, values, sinks = _case((2, 8), (2, 1), gen)
    tile_max, tile_sum, tile_output = _tiles(scores, values)
    clones = tuple(t.clone() for t in (tile_max, tile_sum, tile_output, sinks))
    normalize(tile_max, tile_sum, tile_output, sinks)
    for original, clone in zip((tile_max, tile_sum, tile_output, sinks), clones):
        assert torch.equal(original, clone)


def test_a_sink_tied_with_the_running_max():
    gen = torch.Generator().manual_seed(6)
    scores, values, _ = _case((2, 8), None, gen)
    tile_max, tile_sum, tile_output = _tiles(scores, values)
    sinks = tile_max.clone()
    result = normalize(tile_max, tile_sum, tile_output, sinks)
    expected = _reference(scores, values, sinks)
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6, check_dtype=False)

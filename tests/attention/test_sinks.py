# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law and agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the sink-aware online-softmax finalization.

The device-side kernels chain page tiles through ``normalize``; the card tests
check the whole path inside a 0.05 tolerance. These pin the math exactly, on
the host, including the claim the docstring makes: no exponent exceeds 0, so
no input can overflow.
"""

import pytest
import torch

from spyre_inference.v1.attention.ops.sinks import normalize

pytestmark = pytest.mark.attention

_HEAD = 8
_KV_LEN = 32


def _two_pass(
    scores: torch.Tensor, values: torch.Tensor, sinks: torch.Tensor | None
) -> torch.Tensor:
    """Softmax with an optional per-head sink, straight from the definition.

    Independent of the carried state: the sink is one more logit contributing no
    value. Computed in float64 so the comparison is against the exact definition.
    """
    s = scores.to(torch.float64)
    new_max = s.amax(dim=-1, keepdim=True)
    if sinks is not None:
        new_max = torch.maximum(new_max, sinks.to(torch.float64))
    exps = torch.exp(s - new_max)
    denom = exps.sum(dim=-1, keepdim=True)
    if sinks is not None:
        denom = denom + torch.exp(sinks.to(torch.float64) - new_max)
    numerator = torch.einsum("...l,...lh->...h", exps, values.to(torch.float64))
    return numerator / denom


def _carried_state(scores: torch.Tensor, values: torch.Tensor, dtype: torch.dtype):
    """The (tile_max, tile_sum, tile_output) an online softmax ends up carrying."""
    m = scores.amax(dim=-1, keepdim=True)
    exps = torch.exp(scores - m)
    tile_sum = exps.sum(dim=-1, keepdim=True)
    tile_output = torch.einsum("...l,...lh->...h", exps, values)
    return m.to(dtype), tile_sum.to(dtype), tile_output.to(dtype)


def _varied(rows: int, cols: int, dtype: torch.dtype, scale: float = 1.0) -> torch.Tensor:
    """Deterministic varied values; the AIU hooks torch.manual_seed, so no RNG here."""
    base = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    return (((base % 23) - 11) / 4.0 * scale).to(dtype)


def _per_head_sinks(nkh: int, qpk: int, dtype: torch.dtype, offset: float):
    # Distinct per head and per group, so a transposed or unbroadcasted sink shows up.
    sinks = (torch.arange(nkh * qpk, dtype=torch.float32).reshape(nkh, qpk) % 3 - 1) * 2 + offset
    return sinks.to(dtype)


def test_no_sinks_is_the_plain_ratio():
    tile_max = _varied(3, 5, torch.float32).unsqueeze(-1)
    tile_sum = _varied(3, 5, torch.float32, scale=0.25).abs().unsqueeze(-1) + 0.5
    tile_output = _varied(3 * 5, _HEAD, torch.float32, scale=2.0).reshape(3, 5, _HEAD)

    out = normalize(tile_max, tile_sum, tile_output, None)

    assert torch.equal(out, tile_output / tile_sum)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("sink_offset", [-30.0, 0.0, 30.0], ids=["below", "mid", "above"])
def test_sink_matches_a_two_pass_reference_prefill_layout(dtype, sink_offset):
    """Prefill: sinks ``[nkh, qpk, 1, 1]`` broadcast over the padded query-row axis."""
    nkh, qpk, rows = 2, 2, 4
    scores = _varied(nkh * qpk * rows, _KV_LEN, dtype).reshape(nkh, qpk, rows, _KV_LEN)
    values = _varied(nkh * qpk * rows * _KV_LEN, _HEAD, dtype, scale=0.5).reshape(
        nkh, qpk, rows, _KV_LEN, _HEAD
    )
    sinks = _per_head_sinks(nkh, qpk, dtype, sink_offset)

    tile_max, tile_sum, tile_output = _carried_state(scores, values, dtype)
    out = normalize(tile_max, tile_sum, tile_output, sinks.unsqueeze(-1).unsqueeze(-1))

    expected = _two_pass(scores, values, sinks.unsqueeze(-1).unsqueeze(-1))
    torch.testing.assert_close(
        out.to(torch.float64),
        expected,
        rtol=1e-2 if dtype == torch.float16 else 1e-5,
        atol=1e-2 if dtype == torch.float16 else 1e-5,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sink_matches_a_two_pass_reference_decode_layout(dtype):
    """Decode: sinks ``[nkh, qpk, 1]`` broadcast over the leading seq axis."""
    num_seqs, nkh, qpk = 3, 2, 2
    scores = _varied(num_seqs * nkh * qpk, _KV_LEN, dtype).reshape(1, num_seqs, nkh, qpk, _KV_LEN)
    values = _varied(num_seqs * nkh * qpk * _KV_LEN, _HEAD, dtype, scale=0.5).reshape(
        1, num_seqs, nkh, qpk, _KV_LEN, _HEAD
    )
    sinks = _per_head_sinks(nkh, qpk, dtype, 3.0)

    tile_max, tile_sum, tile_output = _carried_state(scores, values, dtype)
    out = normalize(tile_max, tile_sum, tile_output, sinks.unsqueeze(-1))

    expected = _two_pass(scores, values, sinks.unsqueeze(-1))
    torch.testing.assert_close(
        out.to(torch.float64),
        expected,
        rtol=1e-2 if dtype == torch.float16 else 1e-5,
        atol=1e-2 if dtype == torch.float16 else 1e-5,
    )


def test_sink_swallowing_all_mass_returns_zero():
    """A sink far above every logit takes the softmax mass and contributes no value."""
    dtype = torch.float16
    scores = _varied(8, _KV_LEN, dtype).reshape(2, 2, 2, _KV_LEN)
    values = _varied(8 * _KV_LEN, _HEAD, dtype, scale=0.5).reshape(2, 2, 2, _KV_LEN, _HEAD)
    sinks = torch.full((2, 2, 1, 1), 1000.0, dtype=dtype)

    tile_max, tile_sum, tile_output = _carried_state(scores, values, dtype)
    out = normalize(tile_max, tile_sum, tile_output, sinks)

    assert torch.equal(out, torch.zeros_like(out))


def test_negligible_sink_is_the_plain_ratio():
    """A sink far below every logit takes no mass and changes nothing."""
    dtype = torch.float16
    scores = _varied(8, _KV_LEN, dtype).reshape(2, 2, 2, _KV_LEN) + 1.0
    values = _varied(8 * _KV_LEN, _HEAD, dtype, scale=0.5).reshape(2, 2, 2, _KV_LEN, _HEAD)
    sinks = torch.full((2, 2, 1, 1), -1000.0, dtype=dtype)

    tile_max, tile_sum, tile_output = _carried_state(scores, values, dtype)
    out = normalize(tile_max, tile_sum, tile_output, sinks)

    assert torch.equal(out, tile_output / tile_sum)


def test_fully_masked_row_stays_zero_not_nan():
    """A row whose pages were all masked has tile_max=-inf and tile_sum=0. The sink
    keeps the denominator at exp(0)=1, so padded rows come out as 0, not NaN."""
    dtype = torch.float16
    tile_max = torch.full((1, 2, 4, 1), float("-inf"), dtype=dtype)
    tile_sum = torch.zeros(1, 2, 4, 1, dtype=dtype)
    tile_output = torch.zeros(1, 2, 4, _HEAD, dtype=dtype)
    sinks = torch.zeros(1, 2, 1, 1, dtype=dtype)

    out = normalize(tile_max, tile_sum, tile_output, sinks)

    assert torch.equal(out, torch.zeros_like(out))
    assert torch.isfinite(out).all()


def test_exponents_cannot_overflow_in_fp16():
    """tile_max around the fp16 exp() overflow point (~11) and beyond: every exponent
    normalize forms is <= 0, so fp16 output stays finite either way."""
    dtype = torch.float16
    for tile_max_value in (11.0, 100.0, 1000.0):
        for sink_value in (0.0, 1000.0, 2000.0):
            tile_max = torch.full((1, 1, 2, 1), tile_max_value, dtype=dtype)
            tile_sum = torch.ones(1, 1, 2, 1, dtype=dtype)
            tile_output = torch.ones(1, 1, 2, _HEAD, dtype=dtype)
            sinks = torch.full((1, 1, 1, 1), sink_value, dtype=dtype)

            out = normalize(tile_max, tile_sum, tile_output, sinks)

            assert torch.isfinite(out).all(), (tile_max_value, sink_value)

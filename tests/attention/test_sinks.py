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

"""Card-free unit tests for the final online-softmax normalization.

`normalize` is the one place attention sinks (gpt-oss) enter: the page walk is
shared with the no-sink kernels, so a regression here only shows up as wrong
outputs for sink models. The on-card suites cover the kernels that feed it; the
math is pinned directly, including the fp16 invariant that no exponent exceeds
0 on the sink path.
"""

import pytest
import torch

from spyre_inference.v1.attention.ops.sinks import normalize

KV, Q, HEAD = 2, 3, 8
TOL = {torch.float32: (1e-6, 1e-6), torch.float16: (1e-2, 1e-2)}


def _randn(*shape: int, generator: torch.Generator, dtype: torch.dtype = torch.float32):
    return torch.randn(*shape, generator=generator, dtype=torch.float32).to(dtype) * 2.0


def _carry(scores: torch.Tensor, values: torch.Tensor, splits) -> tuple:
    """Replay the callers' chunk accumulation: scores [kv, q, L], values [kv, L, head]."""
    dtype = scores.dtype
    m = torch.full(scores.shape[:2] + (1,), float("-inf"), dtype=dtype)
    s = torch.zeros_like(m)
    o = torch.zeros(scores.shape[:2] + (values.shape[-1],), dtype=dtype)
    for begin, end in splits:
        sc = scores[..., begin:end]
        new_max = torch.maximum(m, sc.amax(dim=-1, keepdim=True))
        rescale = torch.exp(m - new_max)
        probs = torch.exp(sc - new_max)
        s = s * rescale + probs.sum(dim=-1, keepdim=True)
        o = o * rescale + torch.einsum("kql,klh->kqh", probs, values[..., begin:end, :])
        m = new_max
    return m, s, o


def _sink_reference(scores: torch.Tensor, values: torch.Tensor, sinks: torch.Tensor):
    """Full softmax with each row's sink appended once to the denominator."""
    row = torch.cat([scores, sinks], dim=-1)
    probs = torch.softmax(row, dim=-1)[..., :-1]
    return torch.einsum("kql,klh->kqh", probs, values)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize(
    "splits", [[(0, 5), (5, 11)], [(0, 1), (1, 3), (3, 7), (7, 11)]], ids=["two_chunks", "four_chunks"]
)
def test_a_sink_joins_the_denominator_exactly_once(dtype, splits):
    """The sink is one extra logit per row, not one per chunk: both chunkings agree."""
    gen = torch.Generator().manual_seed(0)
    scores = _randn(KV, Q, 11, generator=gen, dtype=dtype)
    values = _randn(KV, 11, HEAD, generator=gen, dtype=dtype)
    sinks = torch.tensor([[6.0], [-6.0], [2.0], [0.5], [-1.0], [3.0]]).reshape(KV, Q, 1).to(dtype)
    m, s, o = _carry(scores, values, splits)
    got = normalize(m, s, o, sinks)
    rtol, atol = TOL[dtype]
    torch.testing.assert_close(got, _sink_reference(scores, values, sinks), rtol=rtol, atol=atol)


def test_no_sinks_is_the_plain_ratio():
    gen = torch.Generator().manual_seed(0)
    m = _randn(KV, Q, 1, generator=gen)
    s = _randn(KV, Q, 1, generator=gen).abs() + 1.0
    o = _randn(KV, Q, HEAD, generator=gen)
    assert torch.equal(normalize(m, s, o), o / s)


def test_sink_far_above_scores_zeroes_the_output_in_fp16():
    """The max is lifted to the sink before any exponent is taken: with the sink past
    fp16's exp() range above every score, rescale and scores underflow to exact
    zeros instead of the denominator overflowing to inf."""
    scores = torch.full((KV, Q, 6), -30.0, dtype=torch.float16)
    values = _randn(KV, 6, HEAD, generator=torch.Generator().manual_seed(0), dtype=torch.float16)
    m, s, o = _carry(scores, values, [(0, 6)])
    sinks = torch.full((KV, Q, 1), 8.0, dtype=torch.float16)
    got = normalize(m, s, o, sinks)
    assert got.dtype == torch.float16
    assert torch.isfinite(got).all()
    assert torch.equal(got, torch.zeros_like(got))


def test_sink_far_below_scores_recovers_the_no_sink_result():
    gen = torch.Generator().manual_seed(0)
    scores = _randn(KV, Q, 9, generator=gen)
    values = _randn(KV, 9, HEAD, generator=gen)
    m, s, o = _carry(scores, values, [(0, 9)])
    sinks = torch.full((KV, Q, 1), -40.0)
    torch.testing.assert_close(
        normalize(m, s, o, sinks), normalize(m, s, o), rtol=1e-6, atol=1e-12
    )


def test_sinks_broadcast_over_the_decode_batch_axis():
    """Decode shape: one sink logit per kv/q head, shared by every sequence; each
    sequence normalizes against the same sink independently."""
    batch = 3
    gen = torch.Generator().manual_seed(0)
    values = _randn(KV, 7, HEAD, generator=gen)
    sinks = _randn(KV, Q, 1, generator=gen) + 1.0
    m_rows, s_rows, o_rows, scores_rows = [], [], [], []
    for _ in range(batch):
        scores = _randn(KV, Q, 7, generator=gen)
        m, s, o = _carry(scores, values, [(0, 4), (4, 7)])
        m_rows.append(m)
        s_rows.append(s)
        o_rows.append(o)
        scores_rows.append(scores)
    m = torch.stack(m_rows)  # [batch, kv, q, 1]
    s = torch.stack(s_rows)
    o = torch.stack(o_rows)
    got = normalize(m, s, o, sinks)
    for i in range(batch):
        torch.testing.assert_close(
            got[i], _sink_reference(scores_rows[i], values, sinks), rtol=1e-6, atol=1e-6
        )


def test_sinks_broadcast_over_the_prefill_query_row_axis():
    """Prefill shape: the caller unsqueezes the sink to [kv, q, 1, 1] so one logit lifts
    the maximum of every padded query row, each of which walks the same KV."""
    rows, tokens = 4, 9
    gen = torch.Generator().manual_seed(0)
    values = _randn(KV, tokens, HEAD, generator=gen)
    sinks = _randn(KV, Q, 1, generator=gen) + 1.0
    m_rows, s_rows, o_rows, ref_rows = [], [], [], []
    for _ in range(rows):
        scores = _randn(KV, Q, tokens, generator=gen)
        m, s, o = _carry(scores, values, [(0, 4), (4, tokens)])
        m_rows.append(m)
        s_rows.append(s)
        o_rows.append(o)
        ref_rows.append(_sink_reference(scores, values, sinks))
    m = torch.stack(m_rows, dim=2)  # [kv, q, rows, 1]
    s = torch.stack(s_rows, dim=2)
    o = torch.stack(o_rows, dim=2)  # [kv, q, rows, head]
    got = normalize(m, s, o, sinks.unsqueeze(-1))
    torch.testing.assert_close(got, torch.stack(ref_rows, dim=2), rtol=1e-6, atol=1e-6)


def test_a_fully_masked_row_with_a_sink_emits_zeros():
    """The FET init (-inf max, 0 sum, 0 output) reaching the normalizer with a sink
    must yield finite zeros; the sink, not the row, owns the denominator."""
    m = torch.full((KV, Q, 1), float("-inf"))
    s = torch.zeros(KV, Q, 1)
    o = torch.zeros(KV, Q, HEAD)
    sinks = torch.linspace(-2.0, 8.0, KV * Q).reshape(KV, Q, 1)
    got = normalize(m, s, o, sinks)
    assert torch.isfinite(got).all()
    assert torch.equal(got, torch.zeros_like(got))

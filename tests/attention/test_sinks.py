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

"""Unit tests for the online softmax's final normalization, with attention sinks.

The kernels hand in scores already rescaled by a running row max; ``normalize`` is
where an attention sink (gpt-oss) joins the softmax. The max is lifted to the sink
before any exponent is taken, so no exponent exceeds 0 in fp16 -- the tests below pin
that contract against a float64 reference computed from the raw scores.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.v1.attention.ops.sinks import normalize


def _online_state(scores, values):
    """The (tile_max, tile_sum, tile_output) the page walk hands to ``normalize``."""
    tile_max = scores.amax(-1, keepdim=True)
    p = torch.exp(scores - tile_max)
    return tile_max, p.sum(-1, keepdim=True), torch.einsum("...b,...bh->...h", p, values)


def _reference(scores, values, sinks):
    """Softmax over the scores with one extra sink logit that carries no value.

    ``sinks`` broadcasts against the row axis the same way it does in the kernels.
    """
    scores = scores.double()
    values = values.double()
    sinks = sinks.double()
    new_max = torch.maximum(scores.amax(-1, keepdim=True), sinks)
    p = torch.exp(scores - new_max)
    denom = p.sum(-1, keepdim=True) + torch.exp(sinks - new_max)
    return torch.einsum("...b,...bh->...h", p, values) / denom


def _inputs(head_rows, block, head_size, dtype, num_sinks=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    scores = torch.randn(head_rows, block, generator=g).to(dtype)
    values = torch.randn(head_rows, block, head_size, generator=g).to(dtype)
    sinks = torch.linspace(-2.5, 8.5, num_sinks or head_rows).to(dtype)
    return scores, values, sinks


def test_sinks_none_is_plain_normalization():
    tile_max = torch.tensor([[0.0], [1.5]])
    tile_sum = torch.tensor([[3.0], [7.0]])
    tile_output = torch.randn(2, 4)

    out = normalize(tile_max, tile_sum, tile_output, None)

    assert torch.equal(out, tile_output / tile_sum)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_output_matches_softmax_with_sink(dtype):
    head_rows, block, head_size = 6, 32, 8
    scores, values, sinks = _inputs(head_rows, block, head_size, dtype)
    tile_max, tile_sum, tile_output = _online_state(scores, values)

    out = normalize(tile_max, tile_sum, tile_output, sinks.unsqueeze(-1))

    ref = _reference(scores, values, sinks.unsqueeze(-1))
    tol = dict(rtol=2e-2, atol=2e-2) if dtype == torch.float16 else dict(rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out.double(), ref, **tol)


def test_sink_far_above_the_row_max_keeps_fp16_finite():
    # fp16's exp overflows at ~11.1; a sink this far above the row max would finish the
    # normalization with inf in the denominator if the max were not lifted to the sink.
    scores = torch.zeros(1, 16, dtype=torch.float16)
    values = torch.ones(1, 16, 4, dtype=torch.float16)
    sinks = torch.tensor([12.0], dtype=torch.float16)
    tile_max, tile_sum, tile_output = _online_state(scores, values)

    out = normalize(tile_max, tile_sum, tile_output, sinks.unsqueeze(-1))

    assert torch.isfinite(out).all()
    ref = _reference(scores, values, sinks.unsqueeze(-1).float())
    torch.testing.assert_close(out.double(), ref, rtol=2e-2, atol=2e-5)


def test_sink_far_above_the_row_max_in_fp32():
    # Same lift, at a spread fp32 can represent: the sink takes essentially all the mass.
    scores = torch.randn(2, 16, dtype=torch.float32)
    values = torch.randn(2, 16, 4, dtype=torch.float32)
    sinks = scores.amax(-1) + 20.0
    tile_max, tile_sum, tile_output = _online_state(scores, values)

    out = normalize(tile_max, tile_sum, tile_output, sinks.unsqueeze(-1))

    ref = _reference(scores, values, sinks.unsqueeze(-1))
    torch.testing.assert_close(out.double(), ref, rtol=1e-4, atol=1e-12)
    assert (out.abs() < 1e-6).all()


def test_sink_far_below_the_row_max_barely_changes_the_weights():
    scores = torch.randn(2, 16, dtype=torch.float32) * 4.0
    values = torch.randn(2, 16, 4, dtype=torch.float32)
    sinks = scores.amax(-1) - 20.0
    tile_max, tile_sum, tile_output = _online_state(scores, values)

    with_sink = normalize(tile_max, tile_sum, tile_output, sinks.unsqueeze(-1))
    without_sink = normalize(tile_max, tile_sum, tile_output, None)

    ref = _reference(scores, values, sinks.unsqueeze(-1))
    torch.testing.assert_close(with_sink.double(), ref, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(with_sink, without_sink, rtol=1e-4, atol=1e-5)


def test_a_fully_masked_row_normalizes_to_zero_not_nan():
    # The walk never produces -inf rows in practice (masked slots hold a finite sentinel),
    # but with a sink the sink absorbs the whole row's mass, which is the upstream contract.
    tile_max = torch.full((1, 1), float("-inf"))
    tile_sum = torch.zeros(1, 1)
    tile_output = torch.zeros(1, 4)
    sinks = torch.tensor([[[3.0]]])

    out = normalize(tile_max, tile_sum, tile_output, sinks)

    assert torch.isfinite(out).all()
    assert torch.equal(out, torch.zeros_like(out))


def test_prefill_kernel_broadcast_shape():
    # The shape the paged prefill walk hands in: [kv, q_per_kv, query_rows, *] with the
    # per-head sink unsqueezed to broadcast over the query rows.
    kv, q_per_kv, query_rows, block, head_size = 2, 2, 3, 16, 8
    scores, values, sinks = _inputs(
        kv * q_per_kv * query_rows, block, head_size, torch.float32, num_sinks=kv * q_per_kv
    )
    scores = scores.reshape(kv, q_per_kv, query_rows, block)
    values = values.reshape(kv, q_per_kv, query_rows, block, head_size)
    sinks = sinks.reshape(kv, q_per_kv, 1).unsqueeze(-1)  # [kv, q_per_kv, 1, 1]
    tile_max, tile_sum, tile_output = _online_state(scores, values)

    out = normalize(tile_max, tile_sum, tile_output, sinks)

    assert out.shape == (kv, q_per_kv, query_rows, head_size)
    ref = _reference(scores, values, sinks)
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-6)


def test_batched_decode_kernel_broadcast_shape():
    # The shape the batched decode hands in: [num_seqs, kv, q_per_kv, *], sinks per head.
    num_seqs, kv, q_per_kv, block, head_size = 3, 2, 2, 16, 8
    scores, values, sinks = _inputs(
        num_seqs * kv * q_per_kv, block, head_size, torch.float32, num_sinks=kv * q_per_kv
    )
    scores = scores.reshape(num_seqs, kv, q_per_kv, block)
    values = values.reshape(num_seqs, kv, q_per_kv, block, head_size)
    sinks = sinks.reshape(kv, q_per_kv, 1)
    tile_max, tile_sum, tile_output = _online_state(scores, values)

    out = normalize(tile_max, tile_sum, tile_output, sinks)

    assert out.shape == (num_seqs, kv, q_per_kv, head_size)
    ref = _reference(scores, values, sinks.unsqueeze(0))
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not spyre_available(), reason="Spyre hardware is required")
@pytest.mark.parametrize("shape", ["prefill", "batched_decode"])
def test_normalize_on_the_card(shape):
    kv, q_per_kv, query_rows, block, head_size = 2, 2, 4, 16, 64
    num_seqs = 2
    rows = kv * q_per_kv * (query_rows if shape == "prefill" else num_seqs)
    scores, values, sinks = _inputs(rows, block, head_size, torch.float16, num_sinks=kv * q_per_kv)
    if shape == "prefill":
        scores = scores.reshape(kv, q_per_kv, query_rows, block)
        values = values.reshape(kv, q_per_kv, query_rows, block, head_size)
        sinks = sinks.reshape(kv, q_per_kv, 1).unsqueeze(-1)
    else:
        scores = scores.reshape(num_seqs, kv, q_per_kv, block)
        values = values.reshape(num_seqs, kv, q_per_kv, block, head_size)
        sinks = sinks.reshape(kv, q_per_kv, 1)
    tile_max, tile_sum, tile_output = _online_state(scores, values)

    out = normalize(
        tile_max.to("spyre"),
        tile_sum.to("spyre"),
        tile_output.to("spyre"),
        sinks.to("spyre"),
    ).cpu()

    ref = _reference(scores, values, sinks.unsqueeze(0) if shape == "batched_decode" else sinks)
    torch.testing.assert_close(out.double(), ref, rtol=2e-2, atol=2e-2)

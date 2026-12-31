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

"""sinks.normalize: the shared final division of the online softmax, with gpt-oss sinks.

Both attention walks (``page_attn_prefill`` for the page walk, ``batched_decode`` for the
decode merge) carry their state relative to the running max and call ``normalize`` once at
the end. A sink takes softmax mass and contributes no value, so it enters only there: its
logit joins the max lift and the denominator, exactly once. Getting the denominator wrong
scales every attention output for the head by a constant, silently.

The state, not the logits, is what this function receives, so the oracle here rebuilds an
independent softmax over the concatenated logits (scores plus one sink logit per head) and
takes the mass off the sink row, as upstream seeds it.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.v1.attention.ops.sinks import normalize


def _online_state(scores, values):
    """The (max, sum, weighted values) a walk carries out of its page loop."""
    tile_max = scores.amax(dim=-1, keepdim=True)
    p = torch.exp(scores - tile_max)
    tile_sum = p.sum(dim=-1, keepdim=True)
    tile_output = torch.einsum("...s,...sd->...d", p, values)
    return tile_max, tile_sum, tile_output


def _concatenated_softmax(scores, values, sinks):
    """Softmax over the scores and one sink logit per head, dropping the sink's row."""
    sink_column = sinks + torch.zeros(scores.shape[:-1] + (1,), dtype=torch.float64)
    logits = torch.cat([scores.to(torch.float64), sink_column], dim=-1)
    p = torch.softmax(logits, dim=-1)[..., :-1]
    return torch.einsum("...s,...sd->...d", p, values.to(torch.float64))


def _check_against_reference(scores, values, sinks, dtype):
    torch.manual_seed(0)
    tile_max, tile_sum, tile_output = _online_state(scores, values)
    out = normalize(tile_max, tile_sum, tile_output, sinks)
    expected = _concatenated_softmax(scores, values, sinks)
    if dtype == torch.float16:
        torch.testing.assert_close(out, expected.to(out.dtype), rtol=2e-2, atol=2e-2)
    else:
        torch.testing.assert_close(out, expected.to(out.dtype), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_normalize_matches_concatenated_softmax_in_the_prefill_shape(dtype):
    """The prefill call: state (kv, q, rows, 1), sinks (kv, q, 1, 1) over the query rows."""
    num_kv_heads, queries_per_kv, rows, seq, head = 2, 3, 4, 7, 8
    scores = torch.randn(num_kv_heads, queries_per_kv, rows, seq, dtype=dtype) * 4
    values = torch.randn(num_kv_heads, queries_per_kv, rows, seq, head, dtype=dtype)
    sinks = torch.linspace(-2.5, 8.5, num_kv_heads * queries_per_kv, dtype=dtype).reshape(
        num_kv_heads, queries_per_kv, 1, 1
    )
    _check_against_reference(scores, values, sinks, dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_normalize_matches_concatenated_softmax_in_the_decode_merge_shape(dtype):
    """The decode merge calls: state (seqs, kv, q, 1), sinks (kv, q, 1) over the batch."""
    num_seqs, num_kv_heads, queries_per_kv, seq, head = 2, 2, 3, 7, 8
    scores = torch.randn(num_seqs, num_kv_heads, queries_per_kv, seq, dtype=dtype) * 4
    values = torch.randn(num_seqs, num_kv_heads, queries_per_kv, seq, head, dtype=dtype)
    sinks = torch.linspace(-2.5, 8.5, num_kv_heads * queries_per_kv, dtype=dtype).reshape(
        num_kv_heads, queries_per_kv, 1
    )
    _check_against_reference(scores, values, sinks, dtype)


def test_normalize_moves_only_the_heads_whose_sink_changed():
    """Each head's sink enters its own denominator and no other head's."""
    num_kv_heads, queries_per_kv, rows, seq, head = 2, 2, 3, 5, 4
    scores = torch.randn(num_kv_heads, queries_per_kv, rows, seq, dtype=torch.float32) * 4
    values = torch.randn(num_kv_heads, queries_per_kv, rows, seq, head, dtype=torch.float32)
    sinks = torch.zeros(num_kv_heads, queries_per_kv, 1, 1)
    tile_max, tile_sum, tile_output = _online_state(scores, values)
    baseline = normalize(tile_max, tile_sum, tile_output, sinks)

    moved = sinks.clone()
    moved[0, 0] = 6.0
    other = normalize(tile_max, tile_sum, tile_output, moved)

    assert not torch.allclose(baseline[0, 0], other[0, 0])
    torch.testing.assert_close(baseline[0, 1:], other[0, 1:])
    torch.testing.assert_close(baseline[1], other[1])


def test_normalize_all_masked_state_with_a_sink_is_zero_not_nan():
    """No page contributed: the sink still seeds the max, so the denominator is exp(0)."""
    tile_max = torch.full((2, 3, 4, 1), float("-inf"), dtype=torch.float16)
    tile_sum = torch.zeros(2, 3, 4, 1, dtype=torch.float16)
    tile_output = torch.zeros(2, 3, 4, 8, dtype=torch.float16)
    sinks = torch.full((2, 3, 1, 1), 2.0, dtype=torch.float16)

    out = normalize(tile_max, tile_sum, tile_output, sinks)

    assert torch.isfinite(out).all()
    assert torch.equal(out, torch.zeros_like(out))


def test_normalize_sink_larger_than_every_score_zeroes_the_output_in_fp16():
    """Past the fp16 exp range the sink keeps all the mass and the output underflows to 0."""
    scores = torch.zeros(2, 2, 3, 7, dtype=torch.float16)
    values = torch.randn(2, 2, 3, 7, 8, dtype=torch.float16)
    tile_max, tile_sum, tile_output = _online_state(scores, values)
    sinks = torch.full((2, 2, 1, 1), 30.0, dtype=torch.float16)

    out = normalize(tile_max, tile_sum, tile_output, sinks)

    assert torch.isfinite(out).all()
    assert torch.equal(out, torch.zeros_like(out))


def test_normalize_sink_far_below_the_scores_is_a_no_op_in_fp16():
    """exp(sink - max) underflows to 0, so a very negative sink leaves the quotient intact."""
    scores = torch.randn(2, 2, 3, 7, dtype=torch.float16) * 4
    values = torch.randn(2, 2, 3, 7, 8, dtype=torch.float16)
    tile_max, tile_sum, tile_output = _online_state(scores, values)
    sinks = torch.full((2, 2, 1, 1), -300.0, dtype=torch.float16)

    out = normalize(tile_max, tile_sum, tile_output, sinks)

    torch.testing.assert_close(out, tile_output / tile_sum)


def test_normalize_lifts_the_max_so_a_large_sink_never_overflows():
    """An unlifted implementation computes exp(sink) and gets inf in fp16 here."""
    scores = torch.randn(1, 1, 2, 6, dtype=torch.float16) * 0.1 + 300.0
    values = torch.randn(1, 1, 2, 6, 4, dtype=torch.float16)
    tile_max, tile_sum, tile_output = _online_state(scores, values)
    sinks = torch.full((1, 1, 1, 1), -300.0, dtype=torch.float16)

    out = normalize(tile_max, tile_sum, tile_output, sinks)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, tile_output / tile_sum)


def test_normalize_without_sinks_is_the_plain_quotient():
    torch.manual_seed(0)
    tile_max = torch.randn(2, 2, 3, 1) * 10
    tile_sum = torch.rand(2, 2, 3, 1) + 0.5
    tile_output = torch.randn(2, 2, 3, 4)

    out = normalize(tile_max, tile_sum, tile_output, None)

    assert torch.equal(out, tile_output / tile_sum)


def test_normalize_compiled_on_spyre_matches_the_cpu_reference():
    """The shape both walks trace: fp16 state, sinks (kv, q, 1, 1), one kernel per shape."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    num_kv_heads, queries_per_kv, rows, seq, head = 2, 3, 4, 7, 64
    torch.manual_seed(0)
    scores = torch.randn(num_kv_heads, queries_per_kv, rows, seq, dtype=torch.float16) * 4
    values = torch.randn(num_kv_heads, queries_per_kv, rows, seq, head, dtype=torch.float16)
    sinks = torch.linspace(-2.5, 8.5, num_kv_heads * queries_per_kv, dtype=torch.float16).reshape(
        num_kv_heads, queries_per_kv, 1, 1
    )
    device = torch.device("spyre")
    tile_max, tile_sum, tile_output = (t.to(device) for t in _online_state(scores, values))
    sinks = sinks.to(device)

    out = torch.compile(normalize, dynamic=False)(tile_max, tile_sum, tile_output, sinks)

    expected = _concatenated_softmax(scores, values, sinks.cpu())
    torch.testing.assert_close(out.cpu(), expected.to(out.dtype), rtol=2e-2, atol=2e-2)

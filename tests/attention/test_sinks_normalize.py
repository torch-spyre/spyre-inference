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

"""Direct tests for the online-softmax final normalization shared by the paged-KV
attention kernels.

``normalize`` applies each head's sink logit (gpt-oss) after the page walk: the sink
takes softmax mass and contributes no value. Every kernel call site feeds it the
running (tile_max, tile_sum, tile_output) state with per-head sinks broadcast over
the query rows, so these tests build the same state from explicit scores and check
the result against a full softmax-with-one-extra-logit reference.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.v1.attention.ops.sinks import normalize

pytestmark = pytest.mark.attention

DTYPE = torch.float16


def _tile_state(scores, values):
    """The (tile_max, tile_sum, tile_output) an online softmax keeps relative to its max."""
    m = scores.amax(-1, keepdim=True)
    p = torch.exp(scores - m)
    return m, p.sum(-1, keepdim=True), torch.matmul(p.unsqueeze(-2), values).squeeze(-2)


def _softmax_with_sink_reference(scores, values, sinks):
    """Softmax over the scores plus one extra, value-less logit (the sink)."""
    new_max = torch.maximum(scores.amax(-1, keepdim=True), sinks)
    exp_scores = torch.exp(scores - new_max)
    denom = exp_scores.sum(-1, keepdim=True) + torch.exp(sinks - new_max)
    return torch.matmul(exp_scores.unsqueeze(-2), values).squeeze(-2) / denom


def _case(num_kv_heads=2, queries_per_kv=2, query_len=3, pages=8, block_size=16, head_size=32):
    torch.manual_seed(0)
    tokens = pages * block_size
    scores = torch.randn(num_kv_heads, queries_per_kv, query_len, tokens, dtype=torch.float32)
    values = torch.randn(
        num_kv_heads, queries_per_kv, query_len, tokens, head_size, dtype=torch.float32
    )
    # One sink logit per attention head, shaped as the impl hands it to the kernels.
    sinks = torch.linspace(-2.5, 8.5, num_kv_heads * queries_per_kv, dtype=torch.float32)
    sinks = sinks.reshape(num_kv_heads, queries_per_kv, 1, 1)
    return scores, values, sinks


def test_normalize_without_sinks_is_output_over_sum():
    scores, values, _ = _case()
    m, s, o = _tile_state(scores, values)
    torch.testing.assert_close(normalize(m, s, o, None), o / s, atol=1e-6, rtol=1e-6)


def test_normalize_with_sinks_matches_full_softmax_reference():
    scores, values, sinks = _case()
    m, s, o = _tile_state(scores, values)
    actual = normalize(m, s, o, sinks)
    expected = _softmax_with_sink_reference(scores, values, sinks)
    assert actual.shape == o.shape
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_normalize_with_sinks_matches_reference_on_spyre():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    scores, values, sinks = _case()
    m, s, o = (t.to(DTYPE) for t in _tile_state(scores, values))
    device = torch.device("spyre")
    actual = (
        normalize(m.to(device), s.to(device), o.to(device), sinks.to(DTYPE).to(device))
        .to("cpu")
        .double()
    )
    expected = _softmax_with_sink_reference(scores.double(), values.double(), sinks.double())
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.02)


def test_sinks_alone_take_all_the_softmax_mass():
    # Scores far below the sink: the sink absorbs the whole denominator.
    scores, values, _ = _case()
    scores = scores - 30.0
    sinks = torch.zeros(2, 2, 1, 1, dtype=torch.float32)
    m, s, o = _tile_state(scores, values)
    actual = normalize(m, s, o, sinks)
    torch.testing.assert_close(actual, torch.zeros_like(actual), atol=1e-6, rtol=0.0)


def test_negligible_sinks_leave_normalization_unchanged():
    # A sink far below the running max adds no mass: same result as no sinks at all.
    scores, values, _ = _case()
    sinks = torch.full((2, 2, 1, 1), -30.0, dtype=torch.float32)
    m, s, o = _tile_state(scores, values)
    with_sink = normalize(m, s, o, sinks)
    without = normalize(m, s, o, None)
    torch.testing.assert_close(with_sink, without, atol=1e-6, rtol=1e-6)


def test_large_sinks_do_not_overflow_fp16():
    # exp(sink) overruns fp16 for a sink past ~11; the max lifting must keep every
    # exponent at or below zero.
    if not spyre_available():
        pytest.skip("Spyre device not available")
    scores, values, _ = _case()
    sinks = torch.full((2, 2, 1, 1), 20.0, dtype=torch.float32)
    m, s, o = (t.to(DTYPE) for t in _tile_state(scores, values))
    device = torch.device("spyre")
    actual = (
        normalize(m.to(device), s.to(device), o.to(device), sinks.to(DTYPE).to(device))
        .to("cpu")
        .double()
    )
    assert torch.isfinite(actual).all()
    expected = _softmax_with_sink_reference(scores.double(), values.double(), sinks.double())
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.02)

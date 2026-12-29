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

"""The warmup cross-check (B2): ``device_reductions.crosscheck`` against host
references, including the corruption cases it must catch and the legitimate
drift cases it must pass.

CPU-only: the card runs the same functions (torch-spyre ``#5901`` gives its
``argmax`` PyTorch's tie and NaN rules, and ``tests/custom_ops/
test_parallel_lm_head.py`` runs them on the card)."""

import pytest
import torch

from spyre_inference.v1.sample import device_reductions


def _reference(logits: torch.Tensor, num_real: int, k: int):
    real = torch.arange(logits.shape[-1]) < num_real
    masked = logits.masked_fill(~real, float("-inf"))
    values, _ = torch.topk(masked, k, dim=-1)
    lse = torch.logsumexp(masked.to(torch.float32), dim=-1)
    return values, lse


@pytest.mark.parametrize(
    "rows,width,num_real,k",
    [
        (4, 512, 512, 64),
        (4, 512, 300, 64),  # padded shard: pad columns are -inf
        (1, 1024, 1024, 64),
        (8, 640, 640, 64),
        (3, 64, 64, 64),  # width == k
        (2, 64, 40, 64),  # pads and width == k together (width < k cannot occur:
        # vLLM pads every vocab to a multiple of 64, k's bound)
    ],
)
def test_crosscheck_passes_correct_reductions(rows, width, num_real, k):
    torch.manual_seed(0)
    logits = torch.randn(rows, width, dtype=torch.float32).to(torch.float16)
    values, lse = _reference(logits, num_real, k)
    ok, detail = device_reductions.crosscheck(logits, values, lse, num_real, k)
    assert ok, detail


def test_crosscheck_passes_drifting_lse():
    """fp16 reduction drift (~2e-2) is far inside the tolerance."""
    torch.manual_seed(1)
    logits = torch.randn(8, 1024).to(torch.float16)
    values, lse = _reference(logits, 1024, 64)
    drifted = lse + 0.02
    ok, _ = device_reductions.crosscheck(logits, values, drifted, 1024)
    assert ok


def test_crosscheck_fails_corrupt_lse():
    torch.manual_seed(2)
    logits = torch.randn(4, 1024).to(torch.float16)
    values, lse = _reference(logits, 1024, 64)
    ok, detail = device_reductions.crosscheck(logits, values, lse + 1.0, 1024)
    assert not ok
    assert "LSE" in detail


def test_crosscheck_fails_nan_lse():
    torch.manual_seed(3)
    logits = torch.randn(4, 1024).to(torch.float16)
    values, lse = _reference(logits, 1024, 64)
    lse = lse.clone()
    lse[1] = float("nan")
    ok, _ = device_reductions.crosscheck(logits, values, lse, 1024)
    assert not ok


def test_crosscheck_fails_duplicated_value():
    """A duplicated top-k entry (the #7012 shape) changes the value multiset."""
    torch.manual_seed(4)
    logits = torch.randn(4, 1024).to(torch.float16)
    values, lse = _reference(logits, 1024, 64)
    values = values.clone()
    values[2, 5] = values[2, 4]  # duplicate one entry
    ok, detail = device_reductions.crosscheck(logits, values, lse, 1024)
    assert not ok
    assert "values DIFFER" in detail


def test_crosscheck_fails_missing_top_value():
    torch.manual_seed(5)
    logits = torch.randn(4, 1024).to(torch.float16)
    values, lse = _reference(logits, 1024, 64)
    values = values.clone()
    values[0, 0] = values[0, 63] - 1.0  # drop the max below the cutoff
    ok, _ = device_reductions.crosscheck(logits, values, lse, 1024)
    assert not ok


def test_crosscheck_passes_reordered_ties():
    """Tie-reordered ids are not compared; equal-value multisets pass."""
    logits = torch.zeros(2, 128).to(torch.float16)  # all values tie at 0
    values = torch.zeros(2, 64).to(torch.float16)  # any 64 of them
    lse = torch.logsumexp(logits.to(torch.float32), dim=-1)
    ok, _ = device_reductions.crosscheck(logits, values, lse, 128)
    assert ok


def test_crosscheck_passes_all_pad_row():
    """A row whose real columns are all -inf agrees at -inf on both sides."""
    logits = torch.full((2, 128), float("-inf")).to(torch.float16)
    values = torch.full((2, 64), float("-inf")).to(torch.float16)
    lse = torch.full((2,), float("-inf"))
    ok, _ = device_reductions.crosscheck(logits, values, lse, 128)
    assert ok


def test_crosscheck_passes_empty_batch():
    logits = torch.zeros(0, 128)
    values = torch.zeros(0, 64)
    lse = torch.zeros(0)
    ok, detail = device_reductions.crosscheck(logits, values, lse, 128)
    assert ok
    assert detail == "no rows"


def test_crosscheck_fails_values_shifted_out():
    """Garbage values (the synthetic-probe failure shape) fail on values."""
    torch.manual_seed(6)
    logits = torch.randn(4, 1024).to(torch.float16)
    values, lse = _reference(logits, 1024, 64)
    garbage = torch.randn(4, 64).to(torch.float16) * 10
    ok, _ = device_reductions.crosscheck(logits, garbage, lse, 1024)
    assert not ok


# ------------------------------------------------------ the capped mode (F1)


def _capped_reference(raw: torch.Tensor, num_real: int, k: int, cap: float):
    real = torch.arange(raw.shape[-1]) < num_real
    capped = torch.tanh(raw / cap) * cap
    masked = capped.masked_fill(~real, float("-inf"))
    values, _ = torch.topk(masked, k, dim=-1)
    lse = torch.logsumexp(masked.to(torch.float32), dim=-1)
    return values, lse


def test_crosscheck_capped_mode_passes_tanh_drift():
    """The card's tanh drifts from the host's by ~2e-2: within value_atol."""
    torch.manual_seed(7)
    raw = (torch.randn(4, 1024) * 20).to(torch.float16)  # saturating range
    values, lse = _capped_reference(raw, 1024, 64, 30.0)
    drifted = values + 0.02
    ok, _ = device_reductions.crosscheck(raw, drifted, lse, 1024, soft_cap=30.0)
    assert ok


def test_crosscheck_capped_mode_fails_an_uncapped_card():
    """A card that forgot the cap reduces the raw logits: its values sit far
    above the capped reference -- the gross-corruption catch."""
    torch.manual_seed(8)
    raw = (torch.randn(4, 1024) * 50).to(torch.float16)  # heavy saturation
    real = torch.arange(1024) < 1024
    masked_raw = raw.masked_fill(~real, float("-inf"))
    raw_values, _ = torch.topk(masked_raw, 64, dim=-1)
    raw_lse = torch.logsumexp(masked_raw.to(torch.float32), dim=-1)
    ok, _ = device_reductions.crosscheck(raw, raw_values, raw_lse, 1024, soft_cap=30.0)
    assert not ok


def test_crosscheck_capped_mode_matches_a_correct_card():
    torch.manual_seed(9)
    raw = (torch.randn(4, 1024) * 25).to(torch.float16)
    values, lse = _capped_reference(raw, 1024, 64, 30.0)
    ok, detail = device_reductions.crosscheck(raw, values, lse, 1024, soft_cap=30.0)
    assert ok, detail


def test_crosscheck_capped_mode_fails_a_broken_lse():
    torch.manual_seed(10)
    raw = (torch.randn(4, 1024) * 25).to(torch.float16)
    values, lse = _capped_reference(raw, 1024, 64, 30.0)
    ok, _ = device_reductions.crosscheck(raw, values, lse + 1.0, 1024, soft_cap=30.0)
    assert not ok

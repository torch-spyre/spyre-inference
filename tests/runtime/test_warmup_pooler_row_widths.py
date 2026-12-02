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

"""The pooler row sweep covers the width the poolers round up to, not just the limit."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.v1.pool import warmup
from spyre_inference.v1.pool.spyre_pooler import SpyreAllPool, SpyreTokenPooler
from spyre_inference.v1.pool.warmup import warm_pooler_row_widths, warm_token_pool_widths

ROWS = 64
HIDDEN = 8


def _swept_widths(monkeypatch, max_num_seqs: int) -> list[int]:
    widths: list[int] = []
    monkeypatch.setattr(
        warmup,
        "select_rows",
        lambda hidden_states, row_indices: widths.append(int(row_indices.numel())),
    )
    # No classifier/embed head, so the real-width sweep (which needs one to warm)
    # stays a no-op and only the plain gather below runs.
    warm_pooler_row_widths(
        torch.nn.Module(), torch.zeros(ROWS, HIDDEN, dtype=torch.float16), [], max_num_seqs
    )
    return widths


@pytest.mark.parametrize(
    ("max_num_seqs", "expected"),
    [
        pytest.param(6, [1, 2, 4, 8], id="six_rounds_up_to_eight"),
        pytest.param(24, [1, 2, 4, 8, 16, 32], id="twenty_four_rounds_up_to_thirty_two"),
        pytest.param(4, [1, 2, 4], id="a_power_of_two_is_unchanged"),
        pytest.param(1, [1], id="one_sequence"),
    ],
)
def test_sweep_reaches_the_rounded_up_width(monkeypatch, max_num_seqs, expected):
    assert _swept_widths(monkeypatch, max_num_seqs) == expected


def test_sweep_never_exceeds_the_available_rows(monkeypatch):
    """A body smaller than the rounded-up width has nothing to gather from."""
    assert max(_swept_widths(monkeypatch, ROWS * 4)) <= ROWS


def _token_pooler(ladder: list[int], head=None) -> SpyreTokenPooler:
    return SpyreTokenPooler(
        pooling=SpyreAllPool(enable_chunked_prefill=False, len_ladder=ladder), head=head
    )


def _gathered_indices(monkeypatch) -> list[list[int]]:
    gathered: list[list[int]] = []
    monkeypatch.setattr(
        warmup,
        "select_rows",
        lambda hidden_states, row_indices: gathered.append(row_indices.tolist()),
    )
    return gathered


def test_token_sweep_covers_each_ladder_length_once_in_order(monkeypatch):
    """``SpyreAllPool``'s ladder is walked deduped and sorted; a length the body
    cannot supply has no rows to gather and is skipped."""
    gathered = _gathered_indices(monkeypatch)
    warm_token_pool_widths(
        _token_pooler([4, 1, 4, 2, ROWS * 2]),
        torch.zeros(ROWS, HIDDEN, dtype=torch.float16),
    )
    assert gathered == [[0], [0, 1], [0, 1, 2, 3]]


def test_token_sweep_warms_the_heads_ops_at_every_length(monkeypatch):
    """The head's classifier, projector and activation each see every chunk: they
    specialize on the bucketed shape just like the gather does."""
    calls: list[tuple[str, tuple[int, ...]]] = []
    monkeypatch.setattr(
        warmup,
        "select_rows",
        lambda hidden_states, row_indices: hidden_states[: row_indices.numel()],
    )
    head = SimpleNamespace(
        classifier=lambda x: calls.append(("classifier", tuple(x.shape))) or x,
        projector=lambda x: calls.append(("projector", tuple(x.shape))) or x,
        activation=lambda x: calls.append(("activation", tuple(x.shape))),
    )
    warm_token_pool_widths(
        _token_pooler([2, 8], head),
        torch.zeros(ROWS, HIDDEN, dtype=torch.float16),
    )
    assert calls == [
        ("classifier", (2, HIDDEN)),
        ("projector", (2, HIDDEN)),
        ("activation", (2, HIDDEN)),
        ("classifier", (8, HIDDEN)),
        ("projector", (8, HIDDEN)),
        ("activation", (8, HIDDEN)),
    ]


def test_token_sweep_gathers_real_rows_on_spyre():
    """The sweep runs the real ``select_rows`` gather on the card, not just the
    host-side bookkeeping: an unwarmed width is a mid-request Inductor compile."""
    if not spyre_available():
        pytest.skip("needs Spyre")

    seen: list[tuple[tuple[int, ...], str]] = []

    class _Recorder(nn.Module):
        def forward(self, x):
            seen.append((tuple(x.shape), x.device.type))
            return x

    warm_token_pool_widths(
        _token_pooler([1, 2, 4], head=SimpleNamespace(classifier=_Recorder())),
        torch.zeros(ROWS, HIDDEN, dtype=torch.float16, device="spyre"),
    )
    assert seen == [
        ((1, HIDDEN), "spyre"),
        ((2, HIDDEN), "spyre"),
        ((4, HIDDEN), "spyre"),
    ]

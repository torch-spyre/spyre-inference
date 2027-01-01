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

"""The pooler warmups cover what serving can present.

The row sweep covers the width the poolers round up to, and the token sweep
covers each bucketed length the ``SpyreAllPool`` ladder declares, so the first
request at a declared width pays no Inductor compile mid-request.
"""

from __future__ import annotations

import pytest
import torch
from vllm.model_executor.layers.pooler.tokwise.heads import (
    TokenClassifierPoolerHead,
    TokenEmbeddingPoolerHead,
)
from vllm.model_executor.layers.pooler.tokwise.poolers import TokenPooler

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


def _spyre_token_pooler(ladder: list[int], head: torch.nn.Module | None) -> SpyreTokenPooler:
    pooling = SpyreAllPool(enable_chunked_prefill=False, len_ladder=ladder)
    return SpyreTokenPooler(pooling=pooling, head=head)


class _RowTap(torch.nn.Module):
    """Records every input it sees; identity, so logits flow unchanged."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[torch.Tensor] = []

    def forward(self, x):
        self.seen.append(x)
        return x


def test_token_sweep_reaches_every_declared_length_within_the_rows():
    """Sorted, deduplicated, and capped at the row count it gathers from."""
    tap = _RowTap()
    head = TokenClassifierPoolerHead(classifier=tap)
    hidden = torch.arange(ROWS * HIDDEN, dtype=torch.float16).reshape(ROWS, HIDDEN)
    pooler = _spyre_token_pooler([ROWS, 16, ROWS // 2, 16, ROWS + 64], head)

    warm_token_pool_widths(pooler, hidden)

    assert [t.shape[0] for t in tap.seen] == [16, ROWS // 2, ROWS]
    torch.testing.assert_close(tap.seen[0], hidden[:16])
    torch.testing.assert_close(tap.seen[1], hidden[: ROWS // 2])
    torch.testing.assert_close(tap.seen[2], hidden[:ROWS])


def test_token_sweep_runs_an_embed_head_without_a_classifier():
    tap = _RowTap()
    head = TokenEmbeddingPoolerHead(projector=tap)
    hidden = torch.zeros(ROWS, HIDDEN, dtype=torch.float16)
    pooler = _spyre_token_pooler([8, 32], head)

    warm_token_pool_widths(pooler, hidden)

    assert [t.shape[0] for t in tap.seen] == [8, 32]


def test_token_sweep_feeds_each_head_op_the_previous_output():
    """classifier -> projector -> activation, each seeing the last op's output."""
    calls: list[tuple[str, torch.Tensor]] = []

    class _Op(torch.nn.Module):
        def __init__(self, tag, fn):
            super().__init__()
            self.tag = tag
            self.fn = fn

        def forward(self, x):
            calls.append((self.tag, x))
            return self.fn(x)

    head = torch.nn.Module()
    head.classifier = _Op("classifier", lambda x: x + 1)
    head.projector = _Op("projector", lambda x: x * 2)
    head.activation = _Op("activation", lambda x: x - 3)

    hidden = torch.arange(ROWS * HIDDEN, dtype=torch.float16).reshape(ROWS, HIDDEN)
    pooler = _spyre_token_pooler([16, ROWS], head)
    warm_token_pool_widths(pooler, hidden)

    assert [tag for tag, _ in calls] == ["classifier", "projector", "activation"] * 2
    for start in (0, 3):
        chunk = hidden[: calls[start][1].shape[0]]
        torch.testing.assert_close(calls[start][1], chunk)
        torch.testing.assert_close(calls[start + 1][1], chunk + 1)
        torch.testing.assert_close(calls[start + 2][1], (chunk + 1) * 2)


def test_token_sweep_compiles_the_gather_even_without_a_head(monkeypatch):
    """No head: the bucketed gather itself still needs its width compiled."""
    gathered: list[int] = []
    monkeypatch.setattr(
        warmup,
        "select_rows",
        lambda hidden_states, row_indices: (
            gathered.append(int(row_indices.numel())) or hidden_states[: row_indices.numel()]
        ),
    )
    pooler = _spyre_token_pooler([8, 32], head=None)

    warm_token_pool_widths(pooler, torch.zeros(ROWS, HIDDEN, dtype=torch.float16))

    assert gathered == [8, 32]


def test_token_sweep_without_a_ladder_gathers_nothing(monkeypatch):
    gathered: list[int] = []
    monkeypatch.setattr(warmup, "select_rows", lambda *a, **k: gathered.append(a))
    tap = _RowTap()
    pooler = _spyre_token_pooler([], TokenClassifierPoolerHead(classifier=tap))

    warm_token_pool_widths(pooler, torch.zeros(ROWS, HIDDEN, dtype=torch.float16))

    assert gathered == [] and tap.seen == []


def test_token_sweep_ignores_a_non_bucketed_pool(monkeypatch):
    """A pooling that is not ``SpyreAllPool`` has nothing bucketed to warm."""

    class _NotSpyrePool(torch.nn.Module):
        pass

    gathered: list[int] = []
    monkeypatch.setattr(warmup, "select_rows", lambda *a, **k: gathered.append(a))
    tap = _RowTap()
    pooler = TokenPooler(pooling=_NotSpyrePool(), head=TokenClassifierPoolerHead(classifier=tap))

    warm_token_pool_widths(pooler, torch.zeros(ROWS, HIDDEN, dtype=torch.float16))

    assert gathered == [] and tap.seen == []

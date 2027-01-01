# Copyright 2027 The Spyre-Inference Authors.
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

"""``pool_rows_for``: the rectangular-path pooling entry point on the runner.

The MRV2 pooling runner calls it once per pooled step, before dispatching to
the pooler. A grid-direct CLS/MEAN batch must keep the buffer as-is (CLS names
the grid rows in ``first_token_indices_gpu``; MEAN gets a cursor carrying
``spyre_grid_extent``); everything else takes the packed-order unpad gather.
No Spyre hardware needed: the grid path is host bookkeeping and the fallback
gather works on CPU tensors.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from vllm.model_executor.layers.pooler.seqwise.methods import LastPool
from vllm.model_executor.layers.pooler.seqwise.poolers import SequencePooler
from vllm.model_executor.layers.pooler.special import DispatchPooler
from vllm.v1.pool.metadata import PoolingMetadata, PoolingParams, PoolingStates

from spyre_inference.v1.pool.encoder_grid import pool_rows_for
from spyre_inference.v1.pool.spyre_pooler import (
    SpyreCLSPool,
    SpyreDispatchPooler,
    SpyreMeanPool,
    SpyrePoolingCursor,
)

_EXTENT = 8
_WIDTH = 2
_LENS = [3, 2]
_GRID: tuple[int, int, list[int]] = (_EXTENT, _WIDTH, _LENS)


def _hidden(rows: int = _WIDTH * _EXTENT) -> torch.Tensor:
    return torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2)


def _pooling_metadata(lengths: list[int], tasks: list[str]) -> PoolingMetadata:
    assert len(lengths) == len(tasks)
    prompt = torch.tensor(lengths, dtype=torch.int64)
    metadata = PoolingMetadata(
        prompt_lens=prompt,
        prompt_token_ids=None,
        prompt_token_ids_cpu=None,
        pooling_params=[PoolingParams(task=task) for task in tasks],
        pooling_states=[PoolingStates() for _ in lengths],
    )
    metadata.build_pooling_cursor(
        np.array(lengths, dtype=np.int32),
        seq_lens_cpu=prompt.clone(),
        device=torch.device("cpu"),
    )
    return metadata


def _sequence_pooler(pooling) -> SequencePooler:
    return SequencePooler(pooling=pooling, head=nn.Identity())


def _packed_rows(hidden: torch.Tensor) -> torch.Tensor:
    rows = [0, 1, 2, 8, 9] + [0] * (hidden.shape[0] - sum(_LENS))
    return hidden[torch.tensor(rows, dtype=torch.int64)]


def test_no_grid_returns_the_buffer_untouched():
    hidden = _hidden()
    metadata = _pooling_metadata(_LENS, ["embed", "embed"])
    pooler = _sequence_pooler(LastPool())

    out = pool_rows_for(hidden, pooler, metadata, None)

    assert out is hidden


def test_grid_cls_names_the_grid_rows_and_keeps_the_buffer():
    hidden = _hidden()
    metadata = _pooling_metadata(_LENS, ["embed", "embed"])
    pooler = _sequence_pooler(SpyreCLSPool())

    out = pool_rows_for(hidden, pooler, metadata, _GRID)

    assert out is hidden
    cursor = metadata.get_pooling_cursor()
    # Sequence i's CLS token lives at grid row i * extent.
    assert cursor.first_token_indices_gpu.tolist() == [0, _EXTENT]


def test_grid_mean_installs_a_grid_extent_cursor():
    hidden = _hidden()
    metadata = _pooling_metadata(_LENS, ["embed", "embed"])
    pooler = _sequence_pooler(SpyreMeanPool())
    before = metadata.get_pooling_cursor()

    out = pool_rows_for(hidden, pooler, metadata, _GRID)

    assert out is hidden
    cursor = metadata.get_pooling_cursor()
    assert cursor is not before
    assert isinstance(cursor, SpyrePoolingCursor)
    assert cursor.spyre_grid_extent == _EXTENT
    torch.testing.assert_close(cursor.prompt_lens_cpu, before.prompt_lens_cpu)
    torch.testing.assert_close(cursor.num_scheduled_tokens_cpu, before.num_scheduled_tokens_cpu)
    torch.testing.assert_close(cursor.first_token_indices_gpu, before.first_token_indices_gpu)


def test_grid_last_pool_falls_back_to_the_packed_gather():
    hidden = _hidden()
    metadata = _pooling_metadata(_LENS, ["embed", "embed"])
    pooler = _sequence_pooler(LastPool())

    out = pool_rows_for(hidden, pooler, metadata, _GRID)

    assert out is not hidden
    torch.testing.assert_close(out, _packed_rows(hidden))


def test_mixed_tasks_take_the_packed_gather_even_for_cls():
    hidden = _hidden()
    metadata = _pooling_metadata([1, 1], ["embed", "classify"])
    grid = (4, 2, [1, 1])
    pooler = _sequence_pooler(SpyreCLSPool())

    out = pool_rows_for(hidden, pooler, metadata, grid)

    assert out is not hidden
    rows = [0, 4] + [0] * (8 - 2)
    torch.testing.assert_close(out, hidden[torch.tensor(rows)])


def test_dispatch_pooler_resolves_the_task_sub_pooler():
    hidden = _hidden()
    metadata = _pooling_metadata(_LENS, ["embed", "embed"])
    pooler = DispatchPooler({"embed": _sequence_pooler(SpyreCLSPool())})
    pooler.__class__ = SpyreDispatchPooler

    out = pool_rows_for(hidden, pooler, metadata, _GRID)

    assert out is hidden
    assert metadata.get_pooling_cursor().first_token_indices_gpu.tolist() == [0, _EXTENT]


def test_dispatch_pooler_without_the_task_falls_back_to_the_packed_gather():
    hidden = _hidden()
    metadata = _pooling_metadata(_LENS, ["embed", "embed"])
    pooler = DispatchPooler({"classify": _sequence_pooler(SpyreCLSPool())})
    pooler.__class__ = SpyreDispatchPooler

    out = pool_rows_for(hidden, pooler, metadata, _GRID)

    assert out is not hidden
    torch.testing.assert_close(out, _packed_rows(hidden))


def test_counts_not_matching_the_grid_fall_back_to_the_packed_gather():
    hidden = _hidden()
    # Three scheduled sequences, two lanes in the grid: the grid-direct path
    # cannot address them, so the fallback gather applies.
    metadata = _pooling_metadata([3, 2, 1], ["embed", "embed", "embed"])
    pooler = _sequence_pooler(SpyreCLSPool())

    out = pool_rows_for(hidden, pooler, metadata, _GRID)

    assert out is not hidden

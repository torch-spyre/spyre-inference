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

"""Pooling over the encoder body's layout, shared by both model runners.

``layout`` is the step's ``EncoderRows``: every request on a 64-row tile boundary of the
body. None when there is no plan (a profile run), whose body is already packed.
"""

import torch
import torch.nn as nn
from vllm.model_executor.layers.pooler.seqwise.poolers import SequencePooler
from vllm.v1.pool.metadata import PoolingMetadata

from spyre_inference.v1.pool.spyre_pooler import (
    SpyreCLSPool,
    SpyreDispatchPooler,
    SpyreMeanPool,
    select_rows,
)
from spyre_inference.v1.worker.spyre_shape_bucketer import EncoderRows


def unpad_encoder_rows(hidden_states: torch.Tensor, layout: EncoderRows | None) -> torch.Tensor:
    """Re-compact a laid-out body to the packed order the poolers address.

    Except for homogeneous Spyre CLS batches, poolers need packed-order rows, including
    token-level poolers. Reporting padded lengths instead makes
    ``PoolingCursor.is_partial_prefill()`` true and ``SpyreCLSPool`` raise.

    The gather keeps its input's row count: sizing it to the real token count adds
    a ``torch.compile`` specialisation per distinct total, recompiling nearly every
    step once prompt lengths vary. Every pooler either gathers by row index or crops on
    the host, so the trailing pad needs no gather at all.
    """
    if layout is None:
        return hidden_states
    # Host Python, not tensor ops: every extra CPU aten op on the per-step path
    # lengthens the shared eager-op guard chain and costs more than the loop (#981).
    if layout.is_packed():
        return hidden_states
    rows_list = layout.dense_rows()
    rows_list = rows_list + [0] * (layout.rows - len(rows_list))
    return select_rows(hidden_states, torch.tensor(rows_list, dtype=torch.int64, device="cpu"))


def _single_task_pooling(pooler: nn.Module, pooling_metadata: PoolingMetadata, kind: type) -> bool:
    tasks = list(pooling_metadata.tasks)
    if len(set(tasks)) != 1:
        return False
    sub = pooler
    if isinstance(pooler, SpyreDispatchPooler):
        sub = pooler.poolers_by_task.get(tasks[0])
        if sub is None:
            return False
    pooling = sub.pooling if isinstance(sub, SequencePooler) else sub
    cursor = pooling_metadata.get_pooling_cursor()
    return isinstance(pooling, kind) and cursor is not None


def direct_cls_pooling(
    pooler: nn.Module, pooling_metadata: PoolingMetadata, layout: EncoderRows | None
) -> bool:
    """Whether this step pools CLS straight from each request's start row.

    Other poolers, including MEAN, LAST and token-level ones, need packed rows. Mixed-task
    batches also take the unpad gather so one layout serves every task.
    """
    if layout is None:
        return False
    tasks = list(pooling_metadata.tasks)
    if len(set(tasks)) != 1:
        return False
    sub = pooler
    if isinstance(pooler, SpyreDispatchPooler):
        sub = pooler.poolers_by_task.get(tasks[0])
        if sub is None:
            return False
    pooling = sub.pooling if isinstance(sub, SequencePooler) else sub
    if not isinstance(pooling, SpyreCLSPool):
        return False
    cursor = pooling_metadata.get_pooling_cursor()
    counts = cursor.num_scheduled_tokens_cpu if cursor is not None else None
    return counts is not None and int(counts.numel()) == len(layout.query_lens)


def pool_rows_for(
    hidden_states: torch.Tensor,
    pooler: nn.Module,
    pooling_metadata: PoolingMetadata,
    layout: EncoderRows | None,
) -> torch.Tensor:
    """Point the CLS cursor at the requests' start rows, hand MEAN the layout, or unpad it."""
    if layout is not None and _single_task_pooling(pooler, pooling_metadata, SpyreMeanPool):
        # MEAN reduces each tile on device (SpyreMeanPool), so the body stays laid out.
        pooling_metadata.get_pooling_cursor().spyre_tile_layout = layout
        return hidden_states
    if layout is not None and direct_cls_pooling(pooler, pooling_metadata, layout):
        # ``first_token_indices_gpu`` stays a host tensor, like the rest of the cursor.
        pooling_metadata.get_pooling_cursor().first_token_indices_gpu = torch.tensor(
            layout.starts, dtype=torch.int64
        )
        return hidden_states
    # Not a crop: the row count stays the buffer's.
    return unpad_encoder_rows(hidden_states, layout)

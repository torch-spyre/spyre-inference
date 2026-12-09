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

"""Host-side encoder step helpers: laying a step out in its body, and dispatch stats."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

from spyre_inference.custom_ops.utils import convert
from spyre_inference.v1.pool.spyre_pooler import select_rows
from spyre_inference.v1.worker.spyre_shape_bucketer import EncoderRows, expand_packed_to_rows

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)


def encoder_pad_token_id(model_config: ModelConfig) -> int:
    """Pad id for batch-pad filler tokens; their outputs are masked and dropped."""
    pad = getattr(getattr(model_config, "hf_config", None), "pad_token_id", None)
    return int(pad) if isinstance(pad, int) else 0


def expand_body_to_rows(
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    positions: torch.Tensor,
    layout: EncoderRows,
    *,
    pad_token_id: int,
    position_offset: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """``(input_ids, inputs_embeds, positions)`` laid out as ``layout``, every request on a
    tile boundary.

    The `input_ids` path packs only integer tensors (tens of KB), avoiding a per-layer
    activation gather. Multimodal pooling with only `inputs_embeds` instead gathers the
    embeddings into the layout on the device, with an index built on the host, so they
    never round-trip through the host. Each result is on its input's device.
    """
    num_tokens = layout.num_tokens

    if input_ids is not None:
        ids, pos = expand_packed_to_rows(
            input_ids[:num_tokens].cpu(),
            positions[:num_tokens].cpu(),
            layout,
            pad_token_id=pad_token_id,
            position_offset=position_offset,
        )
        return convert(ids, input_ids.device), inputs_embeds, convert(pos, positions.device)

    # A multimodal pooling model (e.g. CLIP) preprocesses straight to embeddings; expand
    # those instead of ids. Positions still need the same padding, so reuse that helper
    # with dummy ids (discarded).
    assert inputs_embeds is not None, "upstream must supply ids or embeds"
    _, pos = expand_packed_to_rows(
        torch.zeros(num_tokens, dtype=torch.int64),
        positions[:num_tokens].cpu(),
        layout,
        position_offset=position_offset,
    )
    # Gathered from the whole body buffer, not a `[:num_tokens]` slice: the gather
    # specialises on its source's row count, which then stays fixed.
    grid_embeds = select_rows(inputs_embeds, torch.tensor(layout.source_rows(), dtype=torch.int64))
    assert grid_embeds.shape[0] == layout.rows, (grid_embeds.shape[0], layout.rows)
    return None, grid_embeds, convert(pos, positions.device)


# Steps between encoder occupancy log lines.
_ENCODER_DISPATCH_LOG_EVERY = 200


@dataclass
class EncoderDispatchStats:
    """Body occupancy of the encoder steps, logged periodically.

    The counters live in the worker process, so a log line is the only way they reach
    whoever is running a benchmark. Each step pads to one body, and each request to whole
    tiles, so a narrow or short step pays for rows it does not use.
    """

    steps: int = 0
    real_tokens: int = 0
    tile_rows: int = 0
    body_rows: int = 0
    seqs: int = 0

    def record(self, layout: EncoderRows) -> None:
        self.steps += 1
        self.real_tokens += layout.num_tokens
        self.tile_rows += sum(end - start for start, end in zip(layout.starts, layout.span_ends()))
        self.body_rows += layout.rows
        self.seqs += len(layout.query_lens)
        if self.steps % _ENCODER_DISPATCH_LOG_EVERY:
            return
        logger.info(
            "Encoder steps: %d; mean %.2f seqs/step; body occupancy %.1f%% (%d real tokens, "
            "%d in whole tiles, %d body rows).",
            self.steps,
            self.seqs / self.steps,
            100.0 * self.real_tokens / max(1, self.body_rows),
            self.real_tokens,
            self.tile_rows,
            self.body_rows,
        )

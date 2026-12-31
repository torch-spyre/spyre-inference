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

"""MRV2: encoder-only model state (vllm/v1/worker/gpu/model_states/encoder_only.py:
EncoderOnlyModelState).

Dispatches through an EncoderPlan (rectangular grid vs. ragged rows)
instead of upstream's non-causal metadata path directly. Plan selection and
grid expansion are shared functions (spyre_encoder_attn.py, encoder_grid.py).

MRV2 calls prepare_attn before prepare_inputs, so the plan is built first.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from itertools import accumulate
from types import SimpleNamespace
from typing import Any, cast

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

from spyre_inference import envs
from spyre_inference.models.roberta import offset_host_positions, roberta_position_delta
from spyre_inference.v1.attention.backends import spyre_encoder_attn
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (
    EncoderRectPlan,
    build_encoder_plan,
    plan_encoder_step,
    publish_encoder_grid,
)
from spyre_inference.v1.worker.encoder_grid import (
    EncoderDispatchStats,
    encoder_pad_token_id,
    expand_body_to_grid,
)
from spyre_inference.v1.worker.spyre.model_states.base import SpyreModelStateMixin
from spyre_inference.v1.worker.spyre.model_states.encoder_plan import (
    EncoderPart,
    EncoderPlan,
    EncoderStepParts,
)
from spyre_inference.v1.worker.spyre.model_wrapper import ENCODER_PARTS
from spyre_inference.v1.worker.spyre_shape_bucketer import (
    encoder_shape_tables,
    encoder_step_fits,
    encoder_step_parts,
    expand_packed_token_types,
    group_width_caps,
)

logger = init_logger(__name__)


class SpyreEncoderOnlyModelState(SpyreModelStateMixin, EncoderOnlyModelState):
    """MRV2: EncoderOnlyModelState, dispatching through an EncoderPlan."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
        spyre_device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device, spyre_device)
        tables = encoder_shape_tables(vllm_config)
        self._tables = tables
        self._rectangles = list(tables.rectangles)
        self._packed = list(tables.packed)
        # Per body, ascending. A step padded to 2048 must not use the 8192 caps.
        self._width_caps_by_rows = {
            body: group_width_caps(groups) for body, groups in tables.tier_groups
        }
        self._bodies = tuple(body for body, _groups in tables.tier_groups)
        # Grouping only pays off through the compiled kernels.
        self._batched = vllm_config.compilation_config.mode is CompilationMode.STOCK_TORCH_COMPILE
        # The platform sets float16 for every engine run; the field is typed wider.
        self._mask_dtype = cast(torch.dtype, self.dtype)
        self._position_offset = roberta_position_delta(
            getattr(self.model_config, "hf_config", None)
        )
        self._pad_token_id = encoder_pad_token_id(self.model_config)

        # Warmup only, set through forced_plan(); a forced rectangle wins over ragged.
        self._forced_rect: tuple[int, int] | None = None
        self._force_ragged = False
        self._forced_packed = False

        self.encoder_plan: EncoderPlan | None = None
        # A split step's embeddings buffer, and each part's grid embeddings and positions,
        # gathered before any part overwrites the buffer.
        self._part_embeds: tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]] | None
        self._part_embeds = None
        # profile_run skips prepare_attn, so its batch must not inherit the last grid.
        self._planned_batch: InputBatch | None = None
        self.dispatch_stats = EncoderDispatchStats()

    @contextmanager
    def forced_plan(
        self, rect: tuple[int, int] | None = None, ragged: bool = False, packed: bool = False
    ) -> Generator[None]:
        """Warmup only: plan every step inside as ``rect``, a declared ``(extent, width)``
        rectangle (under its bin-packed mask when ``packed``), or as ragged, whatever the
        dummy batch's own shape."""
        if rect is not None and rect not in self._rectangles:
            raise ValueError(f"{rect} is not a declared (extent, width): {self._rectangles}")
        if packed and rect not in self._packed:
            raise ValueError(f"{rect} is not a packing rectangle: {self._packed}")
        previous = self._forced_rect, self._force_ragged, self._forced_packed
        self._forced_rect, self._force_ragged, self._forced_packed = rect, ragged, packed
        try:
            yield
        finally:
            self._forced_rect, self._force_ragged, self._forced_packed = previous

    def _width_caps_for(self, rows: int) -> dict[int, int]:
        """Caps of the body this step belongs to.

        A rectangle's row count is its body, so that key is exact. A ragged step's
        row count is the packed token count, which is not itself a body: 192 tokens
        against a 512-row body still use that body's caps, or same-extent requests
        stop grouping.
        """
        if rows in self._width_caps_by_rows:
            return self._width_caps_by_rows[rows]
        for body in self._bodies:
            if body >= rows:
                return self._width_caps_by_rows[body]
        if self._bodies:
            return self._width_caps_by_rows[self._bodies[-1]]
        return {}

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        # Not in the forward: the plan's D2H/H2D would become graph nodes there.
        attn_metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        rows = input_batch.num_tokens_after_padding
        # The expansion is an identity only over a body exactly the forced size.
        # That size is the rectangle's own grid, not the largest tier.
        if self._forced_rect is not None:
            extent, width = self._forced_rect
            body = extent * width
            if rows != body:
                raise RuntimeError(f"forced {self._forced_rect} needs {body} rows, got {rows}")

        # A rectangle is its body. A 2048 or 4096 step on an 8K model still has one;
        # offering the whole ladder would lay a short grid over a longer buffer.
        def of_body(declared: list[tuple[int, int]]) -> list[tuple[int, int]]:
            return [] if self._force_ragged else [r for r in declared if r[0] * r[1] == rows]

        parts = None
        if self._forced_rect is None and not self._force_ragged:
            parts = self._split(attn_metadata, rows)
        if parts is not None:
            for part in parts.plans:
                self.dispatch_stats.record(part, part.extent * part.width)
            self._set_plan(EncoderPlan(attn_plan=parts), input_batch)
            return attn_metadata

        attn_plan = plan_encoder_step(
            attn_metadata.values(),
            rectangles=of_body(self._rectangles),
            width_cap_for=self._width_caps_for(rows),
            device=self.spyre_device,
            dtype=self._mask_dtype,
            batched=self._batched,
            packed_rectangles=of_body(self._packed),
            forced_rect=self._forced_rect,
            forced_packed=self._forced_packed,
        )
        plan = None
        if attn_plan is not None:
            plan = EncoderPlan(attn_plan=attn_plan)
            self.dispatch_stats.record(attn_plan, rows)
        self._set_plan(plan, input_batch)
        return attn_metadata

    def _split(self, attn_metadata: dict[str, Any], rows: int) -> EncoderStepParts | None:
        """Parts of a step that fits no rectangle of its body, each on one, by admission's
        rule, so the step still runs only warmed graphs."""
        if not (envs.SPYRE_ENCODER_BINPACK and spyre_encoder_attn.encoder_inline_active()):
            return None
        if rows not in self._tables.budgets:
            return None
        metadatas = list(
            {id(md): md for md in attn_metadata.values() if hasattr(md, "encoder_plan")}.values()
        )
        if not metadatas or len({md.apply_causal_mask for md in metadatas}) > 1:
            return None
        md = metadatas[0]
        starts = md.query_start_loc.cpu().tolist()[: md.num_seqs + 1]
        lens = [b - a for a, b in zip(starts, starts[1:])]
        if (
            not lens
            or min(lens) < 1
            or sum(lens) > md.num_actual_tokens
            or md.seq_lens.cpu().tolist()[: len(lens)] != lens
            or encoder_step_fits(lens, replace(self._tables, budgets=(rows,)))
        ):
            return None

        plans = []
        spans = encoder_step_parts(lens, self._tables)
        for start, stop in spans:
            part = lens[start:stop]
            body = next(b for b in self._tables.budgets if b >= sum(part))
            plan = build_encoder_plan(
                SimpleNamespace(  # ty: ignore[invalid-argument-type]
                    query_start_loc=torch.tensor([0, *accumulate(part)]),
                    seq_lens=torch.tensor(part),
                    num_actual_tokens=sum(part),
                    num_seqs=len(part),
                    apply_causal_mask=md.apply_causal_mask,
                ),
                rectangles=[r for r in self._rectangles if r[0] * r[1] == body],
                width_cap_for={},
                device=self.spyre_device,
                dtype=self._mask_dtype,
                batched=self._batched,
                packed_rectangles=[r for r in self._packed if r[0] * r[1] == body],
                binpack=True,
            )
            assert isinstance(plan, EncoderRectPlan), (part, body)
            plans.append(plan)
        parts = EncoderStepParts(plans=plans, spans=spans)
        # The opaque path must not mistake the step for one it can run.
        for metadata in metadatas:
            metadata.encoder_plan = parts
        logger.warning_once(
            "Encoder step of %d requests fits no rectangle; running it as %d forwards.",
            len(lens),
            len(plans),
        )
        return parts

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        embeds = super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)
        self._part_embeds = None
        if self._planned_batch is not input_batch or self.encoder_plan is None:
            return embeds
        attn_plan = self.encoder_plan.attn_plan
        if isinstance(attn_plan, EncoderStepParts):
            # Every part's rows are gathered first: each part then overwrites the buffer.
            gathered = []
            for plan, first_row in zip(attn_plan.plans, self._first_rows(attn_plan)):
                _, grid_embeds, pos = expand_body_to_grid(
                    None,
                    embeds,
                    input_batch.positions,
                    (plan.extent, plan.width, plan.query_lens, plan.starts),
                    pad_token_id=self._pad_token_id,
                    position_offset=self._position_offset,
                    first_row=first_row,
                )
                assert grid_embeds is not None
                gathered.append((grid_embeds, pos))
            self._part_embeds = (embeds, gathered)
            return embeds
        grid = self.encoder_plan.grid
        if grid is None:
            return embeds
        _, grid_embeds, _ = expand_body_to_grid(
            None,
            embeds,
            input_batch.positions,
            grid,
            pad_token_id=self._pad_token_id,
            position_offset=self._position_offset,
        )
        assert grid_embeds is not None
        # The gather returns an inference tensor; the blocks were traced on the buffer.
        embeds.copy_(grid_embeds)
        return embeds

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        """Lay the packed body out as the rectangle's grid; offset RoBERTa positions."""
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if self._planned_batch is not input_batch:
            self._set_plan(None, None)
        positions = model_inputs.get("positions")
        if positions is None:
            positions = input_batch.positions

        grid = self.encoder_plan.grid if self.encoder_plan is not None else None
        # A model that masks multimodal rows after embedding (CLIP, models/clip.py)
        # needs its mask in the same row layout as the embeddings.
        align_token_mask = getattr(self.model, "spyre_align_token_mask", None)
        if self.encoder_plan is not None and isinstance(
            self.encoder_plan.attn_plan, EncoderStepParts
        ):
            # Not a tensor: the wrapper pops it before the forward.
            cast(dict[str, Any], model_inputs)[ENCODER_PARTS] = self._parts(
                self.encoder_plan.attn_plan, input_batch, model_inputs, positions, align_token_mask
            )
            return model_inputs
        if align_token_mask is not None:
            align_token_mask(input_batch.num_tokens if grid is None else sum(grid[2]), grid)
        if grid is None:
            if self._position_offset:
                model_inputs["positions"] = offset_host_positions(positions, self._position_offset)
            return model_inputs

        ids, _, pos = expand_body_to_grid(
            input_batch.input_ids,
            None,
            positions,
            grid,
            pad_token_id=self._pad_token_id,
            position_offset=self._position_offset,
        )
        model_inputs["input_ids"] = ids
        model_inputs["positions"] = pos
        token_types = model_inputs.get("token_type_ids")
        if token_types is not None:
            extent, width, query_lens, row_starts = grid
            model_inputs["token_type_ids"] = expand_packed_token_types(
                token_types[: sum(query_lens)].cpu(), query_lens, width, extent, row_starts
            ).to(token_types.device)
        return model_inputs

    @staticmethod
    def _first_rows(parts: EncoderStepParts) -> list[int]:
        """Each part's first row in the step's body, which holds the requests in order."""
        return [0, *accumulate(sum(plan.query_lens) for plan in parts.plans)][:-1]

    def _parts(
        self,
        parts: EncoderStepParts,
        input_batch: InputBatch,
        model_inputs: dict[str, Any],
        positions: torch.Tensor,
        align_token_mask: Callable[..., None] | None,
    ) -> list[EncoderPart]:
        """Each part's inputs on its own grid, read from its rows of the step's body. Ids go
        in whatever the model reads, as on a rectangle step."""
        token_types = model_inputs.get("token_type_ids")
        out = []
        for i, (plan, first_row) in enumerate(zip(parts.plans, self._first_rows(parts))):
            grid = (plan.extent, plan.width, plan.query_lens, plan.starts)
            num_tokens = sum(plan.query_lens)
            inputs: dict[str, Any] = {}
            grid_embeds = None
            if self._part_embeds is not None:
                buffer, gathered = self._part_embeds
                grid_embeds = gathered[i][0]
                # A prefix of the step's buffer, like the body of a step this size.
                inputs["inputs_embeds"] = buffer[: plan.extent * plan.width]
            ids, _, pos = expand_body_to_grid(
                input_batch.input_ids,
                None,
                positions,
                grid,
                pad_token_id=self._pad_token_id,
                position_offset=self._position_offset,
                first_row=first_row,
            )
            inputs["input_ids"], inputs["positions"] = ids, pos
            if token_types is not None:
                inputs["token_type_ids"] = expand_packed_token_types(
                    token_types[first_row : first_row + num_tokens].cpu(),
                    plan.query_lens,
                    plan.width,
                    plan.extent,
                    plan.starts,
                ).to(token_types.device)

            before = partial(
                _before_part,
                plan,
                num_tokens,
                first_row,
                grid_embeds,
                inputs.get("inputs_embeds"),
                align_token_mask,
            )
            out.append(EncoderPart(plan=plan, inputs=inputs, before=before))
        return out

    def _set_plan(self, plan: EncoderPlan | None, input_batch: InputBatch | None) -> None:
        self.encoder_plan = plan
        self._planned_batch = input_batch
        publish_encoder_grid(plan.attn_plan if plan is not None else None)


def _before_part(
    plan: EncoderRectPlan,
    num_tokens: int,
    first_row: int,
    grid_embeds: torch.Tensor | None,
    target: torch.Tensor | None,
    align_token_mask: Callable[..., None] | None,
) -> None:
    """Lay out what the part's forward reads off shared state: its mask, its embeddings in the
    step's buffer, and a multimodal model's token mask."""
    publish_encoder_grid(plan)
    if grid_embeds is not None:
        cast(torch.Tensor, target).copy_(grid_embeds)
    if align_token_mask is not None:
        align_token_mask(
            num_tokens, (plan.extent, plan.width, plan.query_lens, plan.starts), first_row
        )

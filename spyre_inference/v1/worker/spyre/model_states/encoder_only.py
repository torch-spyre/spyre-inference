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

Plans every step's encoder attention (``plan_encoder_step``) and lays the packed batch out
in the step's body with each request on a 64-row tile boundary (``EncoderRows``), the layout
the attention kernels and the poolers read.

MRV2 calls prepare_attn before prepare_inputs, so the plan is built first.
"""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, cast

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

from spyre_inference.models.roberta import offset_host_positions, roberta_position_delta
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (
    encoder_body_shapes,
    forced_encoder_lens,
    inline_body,
    plan_encoder_step,
)
from spyre_inference.v1.worker.encoder_grid import (
    EncoderDispatchStats,
    encoder_pad_token_id,
    expand_body_to_rows,
)
from spyre_inference.v1.worker.spyre.model_states.base import SpyreModelStateMixin
from spyre_inference.v1.worker.spyre.model_states.encoder_plan import EncoderPlan
from spyre_inference.v1.worker.spyre_shape_bucketer import (
    encoder_bodies,
    expand_token_types_to_rows,
)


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
        self._max_model_len = int(self.model_config.max_model_len)
        self._shapes = {
            rows: encoder_body_shapes(self._max_model_len, rows)
            for rows in encoder_bodies(vllm_config)
        }
        # The platform sets float16 for every engine run; the field is typed wider.
        self._mask_dtype = cast(torch.dtype, self.dtype)
        self._position_offset = roberta_position_delta(
            getattr(self.model_config, "hf_config", None)
        )
        self._pad_token_id = encoder_pad_token_id(self.model_config)
        # Warmup only, set through forced_plan(): None, "work" or "one_tile".
        self._forced: str | None = None

        self.encoder_plan: EncoderPlan | None = None
        # profile_run skips prepare_attn, so its batch must not inherit the last layout.
        self._planned_batch: InputBatch | None = None
        self.dispatch_stats = EncoderDispatchStats()

    @contextmanager
    def forced_plan(self, *, one_tile: bool = False) -> Generator[None]:
        """Warmup only: plan every step inside at the most work its body's kernels run
        (``forced_encoder_lens``), whatever the dummy batch's own shape. ``one_tile``: a request
        per tile instead, the inline body's second block graph."""
        previous, self._forced = self._forced, "one_tile" if one_tile else "work"
        try:
            yield
        finally:
            self._forced = previous

    def has_one_tile_graph(self, rows: int) -> bool:
        """Whether a ``rows`` body compiles a block graph of its own for steps of one-tile
        requests (``inline_body``), which warmup reaches with ``forced_plan(one_tile=True)``."""
        shapes = self._shapes.get(rows)
        return shapes is not None and inline_body(shapes)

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
        shapes = self._shapes.get(rows)
        if shapes is None:
            raise RuntimeError(
                f"a {rows}-row encoder step is not a declared body {sorted(self._shapes)}"
            )
        try:
            attn_plan = plan_encoder_step(
                attn_metadata.values(),
                shapes=shapes,
                device=self.spyre_device,
                dtype=self._mask_dtype,
                forced_lens=forced_encoder_lens(
                    self._max_model_len, rows, one_tile=self._forced == "one_tile"
                )
                if self._forced
                else None,
            )
        except ValueError as exc:
            # TorchSpyreScheduler admits only what fits on tile boundaries.
            raise RuntimeError(
                f"encoder step does not fit its body on tile boundaries: {exc}"
            ) from exc
        plan = None
        if attn_plan is not None:
            plan = EncoderPlan(attn_plan=attn_plan)
            self.dispatch_stats.record(attn_plan.layout)
        self._set_plan(plan, input_batch)
        return attn_metadata

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        embeds = super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)
        if self._planned_batch is not input_batch or self.encoder_plan is None:
            return embeds
        _, laid_out, _ = expand_body_to_rows(
            None,
            embeds,
            input_batch.positions,
            self.encoder_plan.layout,
            pad_token_id=self._pad_token_id,
            position_offset=self._position_offset,
        )
        assert laid_out is not None
        # The gather returns an inference tensor; the blocks were traced on the buffer.
        embeds.copy_(laid_out)
        return embeds

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        """Lay the packed batch out on tile boundaries; offset RoBERTa positions."""
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if self._planned_batch is not input_batch:
            self._set_plan(None, None)
        positions = model_inputs.get("positions")
        if positions is None:
            positions = input_batch.positions

        layout = self.encoder_plan.layout if self.encoder_plan is not None else None
        # A model that masks multimodal rows after embedding (CLIP, models/clip.py)
        # needs its mask in the same row layout as the embeddings.
        align_token_mask = getattr(self.model, "spyre_align_token_mask", None)
        if align_token_mask is not None:
            align_token_mask(
                input_batch.num_tokens if layout is None else layout.num_tokens, layout
            )
        if layout is None:
            if self._position_offset:
                model_inputs["positions"] = offset_host_positions(positions, self._position_offset)
            return model_inputs

        ids, _, pos = expand_body_to_rows(
            input_batch.input_ids,
            None,
            positions,
            layout,
            pad_token_id=self._pad_token_id,
            position_offset=self._position_offset,
        )
        model_inputs["input_ids"] = ids
        model_inputs["positions"] = pos
        token_types = model_inputs.get("token_type_ids")
        if token_types is not None:
            model_inputs["token_type_ids"] = expand_token_types_to_rows(
                token_types[: layout.num_tokens].cpu(), layout
            ).to(token_types.device)
        return model_inputs

    def _set_plan(self, plan: EncoderPlan | None, input_batch: InputBatch | None) -> None:
        self.encoder_plan = plan
        self._planned_batch = input_batch

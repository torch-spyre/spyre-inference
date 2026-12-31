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

"""Upstream's vision encoder budget manager, with compiled graphs in place of CUDA graphs."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.logger import init_logger
from vllm.multimodal.utils import group_and_batch_mm_kwargs
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

from spyre_inference import envs
from spyre_inference.custom_ops.utils import convert

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.models.interfaces import SupportsEncoderCudaGraph

    from spyre_inference.models._vision_encoder import (
        SpyreVisionEncoderMixin,
        VisionEncodeState,
    )
    from spyre_inference.v1.core.vision_slices import VisionSlices

logger = init_logger(__name__)


class SpyreEncoderGraphManager(EncoderCudaGraphManager):
    """Compiles the encoder at each token budget during warmup, then serves through it.

    Inherited from upstream: budget selection and user overrides, replay padding, and the
    per-item output split. Overridden: capture compiles the model's graphs at that budget's
    static shape, replay copies the inputs into host staging buffers, uploads them once and
    runs those graphs, and the manager counts as captured while those buffers are staged.
    Each budget is one tower compile at warmup and any other shape compiles mid-request, so
    it keeps vLLM 0.33's power-of-two budget grid, and splits a batch that 0.34 would run
    eagerly (too many items, or past the largest budget) into parts that fit. It also keeps
    0.33's split where two budgets sum to less than the merged one: a replay's cost grows
    faster than its budget, so 0.34's single replay can cost several times more.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        dtype: torch.dtype,
        model: SpyreVisionEncoderMixin,
    ) -> None:
        cap = model.vision_max_items_per_call
        by_tokens = model.vision_items_limited_by_tokens
        if by_tokens and cap is None:
            raise ValueError(
                f"{type(model).__name__} sets vision_items_limited_by_tokens, which needs "
                "vision_max_items_per_call (e.g. SEGMENT_ITEMS for segment_buffer())."
            )
        # Upstream bounds items per call by the smallest budget for its per-item capture split,
        # which Spyre never does: an opted-in model hides the user's limit and applies it below.
        comp_config = vllm_config.compilation_config
        user_max_items = comp_config.encoder_cudagraph_max_vision_items_per_batch
        if by_tokens:
            comp_config.encoder_cudagraph_max_vision_items_per_batch = 0
        try:
            super().__init__(vllm_config, device, dtype, cast("SupportsEncoderCudaGraph", model))
        finally:
            comp_config.encoder_cudagraph_max_vision_items_per_batch = user_max_items
        # One graph set per budget: upstream's extra capture axes are not supported.
        if self._capture_axes:
            raise NotImplementedError("encoder capture_axes are not supported on Spyre.")
        # Tensor parallelism only: the encoder runs on the decoder's ranks.
        if self.use_dp:
            raise NotImplementedError(
                "mm_encoder_tp_mode='data' is not supported on Spyre; the vision "
                "encoder runs tensor-parallel with the decoder."
            )
        # Round every budget up so its patch count is a whole vision_patch_multiple.
        step = model.vision_patch_multiple // model.patches_per_token

        def aligned(budgets: list[int]) -> list[int]:
            return sorted({-(-b // step) * step if b > 0 else b for b in budgets})

        self.token_budgets = aligned(self.token_budgets)
        self.path_token_budgets = {p: aligned(b) for p, b in self.path_token_budgets.items()}
        logger.info("Vision encoder budgets: %s", self.path_token_budgets)
        # Fail at startup rather than compile mid-request when user budgets miss an item.
        largest_item = model.get_encoder_cudagraph_budget_range(vllm_config)[1]
        if self.token_budgets[-1] < largest_item:
            raise ValueError(
                f"largest encoder budget {self.token_budgets[-1]} is below the largest "
                f"item ({largest_item} tokens), which would then compile "
                "mid-request. Raise compilation_config.encoder_cudagraph_token_budgets."
            )
        if by_tokens:
            assert cap is not None
            self.max_batch_size = min(cap, user_max_items) if user_max_items > 0 else cap
            if (
                self.max_frames_per_batch
                and comp_config.encoder_cudagraph_max_frames_per_batch is None
            ):
                self.max_frames_per_batch = self.max_batch_size * self.config.max_frames_per_video
        # Otherwise respect a layout limit on items per encoder call when packing. Upstream
        # derived the frame limit from the wider item count, so it shrinks with it.
        elif cap is not None and cap < self.max_batch_size:
            self.max_batch_size = cap
            self.max_frames_per_batch = min(
                self.max_frames_per_batch, cap * self.config.max_frames_per_video
            )
        self._pack_tokens = model.vision_pack_tokens
        self._pack_budgets: dict[str, list[int]] = {}
        if self._pack_tokens is not None:
            for path, budgets in self.path_token_budgets.items():
                fit = self._path_fitting_budget(path, self._pack_tokens)
                self._pack_budgets[path] = (
                    budgets if fit is None else [b for b in budgets if b <= fit]
                )
        self._staging: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
        # Typed as the mixin: upstream types ``self.model`` as its protocol, which lacks
        # ``vision_start`` and the other resumable pieces.
        self._vision = model
        # Encoder passes spread over steps (vision_slices), by mm_hash.
        self._slice_passes: dict[str, tuple[VisionEncodeState, dict[str, Any]]] = {}

    @staticmethod
    def _generate_budgets(min_budget: int, max_budget: int, cap: int | None = None) -> list[int]:
        """vLLM 0.33's power-of-two budgets from min_budget, plus max_budget. ``cap``
        (encoder_cudagraph_max_token_budget) is ignored: past it a batch would compile."""
        budgets: list[int] = []
        b = min_budget
        while b <= max_budget:
            budgets.append(b)
            b *= 2
        if not budgets or budgets[-1] < max_budget:
            budgets.append(max_budget)
        return budgets

    @classmethod
    def _item_multiple_budgets(cls, item_tokens: int, max_budget: int) -> list[int]:
        return cls._generate_budgets(item_tokens, max_budget)

    def _execute_local(self, mm_kwargs: dict[str, Any]) -> list[torch.Tensor]:
        """Each item above ``vision_pack_tokens`` runs alone."""
        pack = self._pack_tokens
        if pack is None:
            return self._execute_split(mm_kwargs)
        tokens = self._get_per_item_out_tokens(mm_kwargs)
        small = [i for i, t in enumerate(tokens) if t <= pack]
        budgets = self.path_token_budgets
        outputs: dict[int, torch.Tensor] = {}
        try:
            # Upstream reads path_token_budgets per call: the packed group sees only the
            # capped budgets, and a lone large item every budget.
            self.path_token_budgets = self._pack_budgets
            if len(small) == len(tokens):
                return self._execute_split(mm_kwargs)
            if small:
                group = self._select_items(mm_kwargs, small)[0]
                outputs.update(zip(small, self._execute_split(group), strict=True))
            self.path_token_budgets = budgets
            for i, t in enumerate(tokens):
                if t > pack:
                    (outputs[i],) = self._execute_split(self._select_items(mm_kwargs, [i])[0])
        finally:
            self.path_token_budgets = budgets
        return [outputs[i] for i in range(len(tokens))]

    def _execute_split(self, mm_kwargs: dict[str, Any]) -> list[torch.Tensor]:
        """Upstream's ``_execute_local`` per part, split as vLLM 0.33 packed: smallest first,
        a new part where the batch would pass ``max_batch_size`` or a path's largest budget
        (upstream runs that eagerly), or where splitting off an item pads less."""
        specs = self._get_item_specs(mm_kwargs)
        limits = {path: max(budgets) for path, budgets in self.path_token_budgets.items()}
        parts: list[list[int]] = [[]]
        used = dict.fromkeys(limits, 0)
        for i in sorted(range(len(specs)), key=lambda i: specs[i].output_tokens):
            need = {path: specs[i].get_path_output_tokens(path) for path in limits}
            full = len(parts[-1]) == self.max_batch_size
            if parts[-1] and (
                full
                or any(used[p] + need[p] > limits[p] for p in limits)
                or any(self._splits_cheaper(p, used[p], need[p]) for p in limits if need[p])
            ):
                parts.append([])
                used = dict.fromkeys(limits, 0)
            parts[-1].append(i)
            for path in limits:
                used[path] += need[path]
        if len(parts) == 1:
            return super()._execute_local(mm_kwargs)
        outputs: dict[int, torch.Tensor] = {}
        for part in parts:
            group = self._select_items(mm_kwargs, part)[0]
            outputs.update(zip(part, super()._execute_local(group), strict=True))
        return [outputs[i] for i in range(len(specs))]

    def _splits_cheaper(self, path: str, used: int, need: int) -> bool:
        """vLLM 0.33's ``should_defer_item``: split off an item that alone needs at least the
        batch's budget when the two budgets sum to less than the merged one."""
        cur, alone, merged = (self._path_fitting_budget(path, t) for t in (used, need, used + need))
        assert cur is not None and alone is not None and merged is not None
        return cur + alone < merged and alone >= cur

    def _capture_budget_graph(
        self, token_budget: int, path: str = "default", axis_keys: tuple = ()
    ) -> None:
        """Compile the encoder at this budget, keeping its host buffers for replay."""
        values = self.model.prepare_encoder_cudagraph_capture_inputs(
            token_budget,
            self.max_batch_size,
            self.max_frames_per_batch,
            torch.device("cpu"),
            self.dtype,
            path,
        ).values
        t0 = time.time()
        with torch.inference_mode():
            if envs.SPYRE_VISION_WARMUP_TWO_BLOCKS and self._two_block_warmup_safe(path):
                self._vision.vision_capture(self._upload(values))
            else:
                self.model.encoder_cudagraph_forward(self._upload(values), path=path)
        logger.info("Vision encoder budget %d compiled in %.1fs.", token_budget, time.time() - t0)
        self._staging.setdefault(path, {})[token_budget] = values

    def _two_block_warmup_safe(self, path: str) -> bool:
        """``vision_capture`` mirrors the mixin's single-path forward; a model that declares
        paths or overrides any piece of the forward captures through its full forward."""
        from spyre_inference.models._vision_encoder import SpyreVisionEncoderMixin

        model, cls = self._vision, type(self._vision)
        # Freezing folds each block's weights into its own graph, so layers stop sharing one;
        # a model with taps could alias tap inputs differently from the full pass.
        if torch._inductor.config.freezing or getattr(model, "vision_taps", ()):
            return False
        return path == "default" and all(
            name not in vars(model) and getattr(cls, name) is getattr(SpyreVisionEncoderMixin, name)
            for name in (
                "encoder_cudagraph_forward",
                "vision_start",
                "vision_advance",
                "vision_finish",
                "vision_capture",
            )
        )

    def _run_budget_graph(
        self,
        mm_kwargs: dict[str, Any],
        token_budget: int,
        path: str = "default",
        axis_keys: tuple = (),
    ) -> torch.Tensor | None:
        """Run one packed batch through the budget's compiled graphs; ``None`` if uncompiled."""
        staging = self._staging.get(path, {}).get(token_budget)
        num_items = len(self._get_item_specs(mm_kwargs))
        if staging is None:
            self.graph_misses += num_items
            return None
        replay = self.model.prepare_encoder_cudagraph_replay_buffers(
            mm_kwargs, self.max_batch_size, self.max_frames_per_batch, path
        )
        for key, buf in staging.items():
            # The mixin validates replay buffers: every key is present and none is None.
            self.config.padding_logics[key](buf, cast(torch.Tensor, replay.values[key]))
        with torch.inference_mode():
            output = self.model.encoder_cudagraph_forward(self._upload(staging), path=path)
        self.graph_hits += num_items
        return output

    def is_captured(self) -> bool:
        # Captured once a budget is staged; upstream's check reads the CUDA graph pool,
        # which Spyre leaves None.
        return bool(self._staging)

    def clear(self) -> None:
        # The compiled graphs live on the model; only the staging buffers and any
        # unfinished passes' activations are dropped.
        super().clear()
        self._staging.clear()
        self._slice_passes.clear()

    def start_item(self, mm_kwargs: dict[str, Any]) -> VisionEncodeState:
        """Run ``vision_embed`` for one item at its smallest budget, for ``finish_item`` later.

        The budget's staging buffers are uploaded here, so another batch may reuse them
        before this item finishes. The returned state must therefore never read the staging
        again: ``vision_advance`` and ``vision_finish`` work from its on-card activations.
        """
        (tokens,) = self._get_per_item_out_tokens(mm_kwargs)
        budget = self._path_fitting_budget("default", tokens)
        staging = self._staging.get("default", {}).get(budget) if budget is not None else None
        if staging is None:
            raise RuntimeError(f"No compiled vision encoder budget holds a {tokens}-token item.")
        replay = self.model.prepare_encoder_cudagraph_replay_buffers(
            mm_kwargs, self.max_batch_size, self.max_frames_per_batch
        )
        for key, buf in staging.items():
            self.config.padding_logics[key](buf, cast(torch.Tensor, replay.values[key]))
        with torch.inference_mode():
            return self._vision.vision_start(self._upload(staging))

    def finish_item(self, state: VisionEncodeState, mm_kwargs: dict[str, Any]) -> torch.Tensor:
        """The item ``start_item`` began, run to the end and cut to its own tokens."""
        with torch.inference_mode():
            output = self._vision.vision_finish(state)
        dest: dict[int, torch.Tensor] = {}
        self.model.postprocess_encoder_output(
            {"default": output},
            [0],
            self._get_per_item_out_tokens(mm_kwargs),
            dest,
            clone=True,
            batch_mm_kwargs=mm_kwargs,
        )
        self.graph_hits += 1
        return dest[0]

    def run_slices(self, slices: VisionSlices, device: torch.device) -> dict[str, torch.Tensor]:
        """Carry out one step's slices; return the outputs of the passes that finished.

        ``device`` is where the runner batches multimodal kwargs, as for upstream's encoder.
        """
        for mm_hash in slices.cancel:
            self._slice_passes.pop(mm_hash, None)
        for item in slices.start:
            _, _, mm_kwargs = next(
                group_and_batch_mm_kwargs(
                    [(item.modality, item.data)], device=device, pin_memory=PIN_MEMORY
                )
            )
            self._slice_passes[item.mm_hash] = (self.start_item(mm_kwargs), mm_kwargs)
        finished: dict[str, torch.Tensor] = {}
        for mm_hash, num_blocks in slices.run.items():
            state, mm_kwargs = self._slice_passes[mm_hash]
            if num_blocks is not None:
                with torch.inference_mode():
                    self._vision.vision_advance(state, num_blocks)
                continue
            del self._slice_passes[mm_hash]
            finished[mm_hash] = self.finish_item(state, mm_kwargs)
        return finished

    def _upload(self, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Copy host buffers to the encoder's device."""
        return {key: convert(value, device=self.device) for key, value in values.items()}

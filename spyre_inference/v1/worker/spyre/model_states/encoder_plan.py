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

"""MRV2: the per-step encoder plan, moved off the runner onto the model state.

MRV2 expects per-step state on the model state, not the runner. Built by
encoder_only.py, which publishes it as ``SpyreEncoderOnlyModelState.encoder_plan``
for pooling to read. Warmup forces a
plan through ``SpyreEncoderOnlyModelState.forced_plan()``, not here.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from spyre_inference.v1.attention.backends.spyre_encoder_attn import (
    EncoderGroupPlan,
    EncoderRectPlan,
)
from spyre_inference.v1.worker.spyre_shape_bucketer import encoder_dense_row_indices


@dataclass(frozen=True, eq=False)
class EncoderStepParts:
    """A step that fits no rectangle: one forward per run of requests that does, real rows
    joined in request order into the step's flat body."""

    plans: list[EncoderRectPlan]
    spans: list[tuple[int, int]]
    """``[start, stop)`` request indices of each part."""


@dataclass(frozen=True, eq=False)
class EncoderPart:
    """One forward of a split step, as the model wrapper runs it."""

    plan: EncoderRectPlan
    inputs: dict[str, Any]
    """The model inputs that differ from the step's, laid out on this part's grid."""
    before: Callable[[], None]
    """Publishes this part's mask (and anything else laid out per grid) before the forward."""

    def run(self, forward: Callable[[dict[str, Any]], torch.Tensor]) -> torch.Tensor:
        """The part's real rows, on the host, in request order."""
        self.before()
        hidden = forward(self.inputs)
        plan = self.plan
        return hidden[encoder_dense_row_indices(plan.query_lens, plan.extent, plan.starts)]


# eq=False: the generated __eq__/__hash__ would compare the plan's tensors and lists.
@dataclass(frozen=True, eq=False)
class EncoderPlan:
    """The current step's encoder dispatch: a dense rectangle, several, or ragged rows."""

    attn_plan: EncoderRectPlan | EncoderStepParts | list[EncoderGroupPlan]

    @property
    def is_rectangular(self) -> bool:
        return isinstance(self.attn_plan, EncoderRectPlan)

    @property
    def grid(self) -> tuple[int, int, list[int], list[int]] | None:
        """``(extent, width, query_lens, row_starts)`` on the rectangular path; None on the
        ragged one.

        Request ``i`` occupies grid rows ``row_starts[i] .. + query_lens[i]``: ``i * extent``
        with one request per lane, anywhere in a lane when bin-packed. That is the layout
        ``unpad_encoder_grid`` unpads; the ragged body is already packed, and so is a split
        step's once its parts are joined.
        """
        plan = self.attn_plan
        if not isinstance(plan, EncoderRectPlan):
            return None
        return plan.extent, plan.width, plan.query_lens, plan.starts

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
for pooling to read. Warmup forces a plan through
``SpyreEncoderOnlyModelState.forced_plan()``, not here.
"""

from dataclasses import dataclass

from spyre_inference.v1.attention.backends.spyre_encoder_attn import EncoderAttnPlan
from spyre_inference.v1.worker.spyre_shape_bucketer import EncoderRows


# eq=False: the generated __eq__/__hash__ would compare the plan's tensors.
@dataclass(frozen=True, eq=False)
class EncoderPlan:
    """The current step's encoder attention plan."""

    attn_plan: EncoderAttnPlan

    @property
    def layout(self) -> EncoderRows:
        """Where each request sits in the body: on the next 64-row tile boundary."""
        return self.attn_plan.layout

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

"""EncoderPlan's read interface: what pooling and warmup see."""

from types import SimpleNamespace

import torch

from spyre_inference.v1.attention.backends.spyre_encoder_attn import (
    encoder_body_shapes,
    plan_encoder_step,
)
from spyre_inference.v1.worker.spyre.model_states.encoder_plan import EncoderPlan
from spyre_inference.v1.worker.spyre_shape_bucketer import EncoderRows


def test_the_layout_is_the_attention_plans():
    md = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3, 4, 74], dtype=torch.int32),
        num_actual_tokens=74,
        num_seqs=3,
        apply_causal_mask=False,
        num_heads=4,
        num_kv_heads=4,
        encoder_plan=None,
    )
    attn_plan = plan_encoder_step(
        [md], shapes=encoder_body_shapes(512, 512), device=torch.device("cpu"), dtype=torch.float16
    )
    assert attn_plan is not None
    plan = EncoderPlan(attn_plan=attn_plan)
    assert plan.layout is attn_plan.layout
    assert plan.layout == EncoderRows((0, 64, 128), (3, 1, 70), 512)
    assert plan.layout.dense_rows()[:5] == [0, 1, 2, 64, 128]

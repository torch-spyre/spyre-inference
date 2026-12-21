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

"""Probes for upstream vLLM changes that retire a spyre-inference workaround.

Each test checks the pinned vLLM for one upstream fix. Blocked probes are
xfail(strict=True): when a vLLM bump brings the fix in, they flip to passing, the
strict-xfail fails the probe job, and that is the signal to delete the workaround.
"""

import pytest

pytestmark = pytest.mark.probe


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "Upstream Gemma4ForConditionalGeneration keeps its PLE cache as a plain attribute "
        "that stays on the device it was built on, so spyre_inference.models.gemma4_mm "
        "re-registers it as a buffer. vllm-project/vllm#62659 reallocates it on the inputs' "
        "device. When this XPASS-es, merge torch-spyre/spyre-inference#1669."
    ),
)
def test_gemma4_ple_cache_follows_inputs_device():
    from types import SimpleNamespace

    import torch
    from torch import nn
    from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration

    model = object.__new__(Gemma4ForConditionalGeneration)
    nn.Module.__init__(model)
    model.per_layer_embeddings = torch.zeros(8, 2, 4, device="meta")
    model._full_attn_layer_idxs = ()
    seen = []

    def backbone(*args, per_layer_inputs, **kwargs):
        seen.append(per_layer_inputs)

    model.language_model = SimpleNamespace(model=backbone)
    model(None, None, inputs_embeds=torch.zeros(3, 1))

    assert seen[0].device.type == "cpu"


_PIXTRAL_WORKAROUND = "spyre_inference.models.pixtral.SpyrePixtralForConditionalGeneration"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "Upstream Pixtral's hf_to_vllm_mapper misses the HF keys Ministral-3 ships without a "
        "`model.` root and has no entry for the projector norm and patch merger "
        "(torch-spyre/spyre-inference#1886). When this XPASS-es, delete the hf_to_vllm_mapper "
        f"override on {_PIXTRAL_WORKAROUND}."
    ),
)
def test_pixtral_mapper_names_the_ministral3_hf_vision_keys():
    from vllm.model_executor.models.pixtral import PixtralForConditionalGeneration

    from spyre_inference.models.pixtral import SpyrePixtralForConditionalGeneration

    keys = [
        "vision_tower.ln_pre.weight",
        "multi_modal_projector.linear_1.weight",
        "multi_modal_projector.norm.weight",
        "multi_modal_projector.patch_merger.merging_layer.weight",
    ]
    assert PixtralForConditionalGeneration.hf_to_vllm_mapper.apply_list(
        keys
    ) == SpyrePixtralForConditionalGeneration.hf_to_vllm_mapper.apply_list(keys)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "Upstream Pixtral loads the HF vision q_proj/k_proj rows as stored, in rotate-half "
        "order, into a tower that rotates interleaved pairs (torch-spyre/spyre-inference#1886). "
        "vllm#71488 fixes it. When this XPASS-es, follow the TODO on "
        f"{_PIXTRAL_WORKAROUND}.load_weights: delete unpermute_hf_vision_rope with the split, "
        "or HF checkpoints are un-permuted twice."
    ),
)
def test_pixtral_unpermutes_the_hf_vision_qk(tp_group):
    import torch
    from torch import nn
    from vllm.model_executor.models import pixtral

    heads, head_dim = 2, 64
    args = pixtral.VisionEncoderArgs(
        hidden_size=heads * head_dim,
        num_channels=3,
        image_size=28,
        patch_size=14,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=heads,
        rope_theta=10000.0,
        image_token_id=10,
    )
    model = object.__new__(pixtral.PixtralForConditionalGeneration)
    nn.Module.__init__(model)
    model.vision_encoder = pixtral.VisionTransformer(args)
    model.patch_merger = model.pre_mm_projector_norm = model.vision_language_adapter = None
    model.language_model = nn.Module()
    model.language_model.load_weights = lambda weights: set(dict(weights))

    interleaved = torch.randn(args.hidden_size, args.hidden_size)
    # transformers' convert_pixtral_weights_to_hf permute_for_rope
    hf = interleaved.view(heads, head_dim // 2, 2, -1).transpose(1, 2).reshape(interleaved.shape)
    model.load_weights([("vision_tower.transformer.layers.0.attention.q_proj.weight", hf)])

    q = model.vision_encoder.transformer.layers[0].attention.qkv_proj.weight[: args.hidden_size]
    assert torch.equal(q, interleaved)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "Upstream Pixtral's load_weights returns None, so no loader can check for missing "
        "weights; vllm#71488 fixes it. When this XPASS-es, follow the TODO on "
        f"{_PIXTRAL_WORKAROUND}.load_weights: return super's set and drop the split and the "
        "NaN fill."
    ),
)
def test_pixtral_load_weights_returns_the_loaded_names():
    from torch import nn
    from vllm.model_executor.models.pixtral import PixtralForConditionalGeneration

    model = object.__new__(PixtralForConditionalGeneration)
    nn.Module.__init__(model)
    model.vision_encoder = model.patch_merger = None
    model.pre_mm_projector_norm = model.vision_language_adapter = None
    model.language_model = nn.Module()
    model.language_model.load_weights = lambda weights: set(dict(weights))

    assert model.load_weights([]) is not None

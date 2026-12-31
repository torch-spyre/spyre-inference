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

"""Granite MoE SWA through a real engine, from a two-layer config with dummy weights.

No granitemoe_swa checkpoint is cached, but the class needs none: ``load_format="dummy"``
builds ``SpyreGraniteMoeSharedForCausalLM`` from the config, walks the real
``GraniteMoeMoE`` blocks, runs ``configure_spyre_moe_layer`` against the ``FusedMoEConfig``
vLLM builds for Granite and relays the experts out in ``process_weights_after_loading``.
The compiled blocks then hold the shared MLP, the attention sinks, one sliding-window and
one full-attention layer and the traced MoE together.
"""

import pytest

# Stick-aligned everywhere: head_dim 128, hidden 512, expert and shared widths 256.
_CONFIG = {
    "architectures": ["GraniteMoeSWAForCausalLM"],
    "vocab_size": 1024,
    "hidden_size": 512,
    "intermediate_size": 256,
    "shared_intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_local_experts": 8,
    "num_experts_per_tok": 2,
    "hidden_act": "silu",
    "max_position_embeddings": 512,
    "layer_types": ["sliding_attention", "full_attention"],
    "sliding_window": 128,
    "tie_word_embeddings": False,
}
# Longer than the window, so the sliding layer drops pages the full layer keeps.
_PROMPT = list(range(1, 201))
_MAX_TOKENS = 8


def _probe(model):
    layers = list(model.model.layers)
    return {
        "class": type(model).__name__,
        "prepared": sum(
            hasattr(layer.block_sparse_moe.experts.routed_experts, "spyre_moe_gate")
            for layer in layers
        ),
        "shared_mlp": all(layer.shared_mlp is not None for layer in layers),
        "sinks": all(layer.self_attn.sinks is not None for layer in layers),
    }


@pytest.mark.uses_subprocess
def test_granitemoe_swa_serves_from_a_dummy_checkpoint(monkeypatch, tmp_path) -> None:
    from transformers import AutoConfig
    from vllm import LLM, SamplingParams

    AutoConfig.for_model("granitemoe_swa", **_CONFIG).save_pretrained(tmp_path)
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "36000")
    # apply_model ships the probe to the engine process with cloudpickle.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    engine = LLM(
        model=str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        max_model_len=256,
        max_num_seqs=2,
    )
    output = engine.generate(
        {"prompt_token_ids": _PROMPT},
        SamplingParams(temperature=0.0, max_tokens=_MAX_TOKENS, ignore_eos=True),
        use_tqdm=False,
    )

    assert engine.apply_model(_probe) == [
        {
            "class": "SpyreGraniteMoeSharedForCausalLM",
            "prepared": _CONFIG["num_hidden_layers"],
            "shared_mlp": True,
            "sinks": True,
        }
    ]
    assert len(output[0].outputs[0].token_ids) == _MAX_TOKENS

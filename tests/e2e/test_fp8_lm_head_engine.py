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

"""The FP8 LM head through a real engine: load, warmup, logits row padding, compile guard.

Every cached FP8 checkpoint lists ``lm_head`` in its ``ignore``, so this builds one that
ships its head in FP8: the cached micro Granite FP8 checkpoint with its FP16 head
quantized per vocab row and a config group targeting ``lm_head``, as llm-compressor
writes it. The engine loads it through the real compressed-tensors path.
"""

import json
import shutil
from pathlib import Path

import pytest
import torch

MODEL = "ibm-ai-platform/micro-g3.3-8b-instruct-1b-FP8"
# The CI cache only holds sha-pinned snapshots (.github/cache_config/hf_models_and_datasets.yaml).
MODEL_REVISION = "0dff8bacb968836dbbc7c2895c6d9ead0a05dc9e"


def _fp8_head_checkpoint(dst: Path) -> Path:
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    try:
        src = Path(snapshot_download(MODEL, revision=MODEL_REVISION, local_files_only=True))
    except Exception:
        pytest.skip(f"{MODEL} not in the local HF cache")

    for f in src.iterdir():
        if f.name not in ("config.json", "model.safetensors"):
            shutil.copy(f, dst / f.name)

    tensors = load_file(src / "model.safetensors")
    head = tensors["lm_head.weight"].float()
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scale = (head.abs().amax(dim=1, keepdim=True) / fp8_max).clamp(min=1e-12)
    tensors["lm_head.weight"] = (head / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    tensors["lm_head.weight_scale"] = scale
    save_file(tensors, dst / "model.safetensors")

    config = json.loads((src / "config.json").read_text())
    quant = config["quantization_config"]
    head_group = {**quant["config_groups"]["group_0"], "targets": ["lm_head"]}
    quant["config_groups"]["group_1"] = head_group
    quant["ignore"] = []
    (dst / "config.json").write_text(json.dumps(config))
    return dst


@pytest.mark.fp8
@pytest.mark.uses_subprocess
def test_fp8_lm_head_serves(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from vllm import LLM, SamplingParams
    from vllm.config import CompilationConfig

    model = _fp8_head_checkpoint(tmp_path)
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "36000")
    # apply_model ships the probe below to the engine process with cloudpickle.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    def head_method(model):
        return type(model.lm_head.quant_method).__name__

    def kv_cache_fp8(model):
        impls = (getattr(m, "impl", None) for m in model.modules())
        return {impl.kv_cache_fp8 for impl in impls if hasattr(impl, "kv_cache_fp8")}

    prompt = "1, 2, 3, 4, 5, 6,"
    engine = LLM(
        model=str(model),
        enforce_eager=False,
        max_model_len=128,
        max_num_seqs=2,
        max_num_batched_tokens=8,
        compilation_config=CompilationConfig(compile_sizes=[1, 8]),
    )
    output = engine.generate(prompt, SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)

    assert engine.apply_model(head_method) == ["SpyreFp8LMHeadMethod"], (
        "the checkpoint's FP8 head was not loaded as FP8"
    )
    # No --kv-cache-dtype: an FP8 model gets an FP8 KV cache by default.
    assert engine.apply_model(kv_cache_fp8) == [{True}]
    # The FP16-head reference: FP8 logits keep the same greedy tokens on this prompt.
    expected = " 7, 8, 9, 10, 11"
    assert output[0].outputs[0].text == expected

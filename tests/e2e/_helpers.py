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

"""Shared helpers for distributed e2e tests."""

from __future__ import annotations

import gc
import os


# The CI cache only holds sha-pinned snapshots (see
# .github/cache_config/hf_models_and_datasets.yaml), and a default-revision lookup cannot
# resolve against those offline. Keep in sync with that file.
REVISION_BY_MODEL = {
    "ibm-ai-platform/micro-g3.3-8b-instruct-1b": "6e9c6465a9d7e5e9fa35004a29f0c90befa7d23f",
    "ibm-ai-platform/micro-g3.3-8b-instruct-1b-FP8": "0dff8bacb968836dbbc7c2895c6d9ead0a05dc9e",
    "mistralai/Ministral-3-14B-Instruct-2512": "d5c22c88d8d86ab6a1eb7a0a804720a111810dee",
    "mistralai/Ministral-3-14B-Instruct-2512-BF16": "e4cc03482199411cf0051723b3303e2c6a93c8b6",
    "ibm-granite/granite-embedding-125m-english": "4ab61ffd423be45cd932b21a7c696063d82bf45f",
    "google/gemma-3-1b-it": "dcc83ea841ab6100d6b47a070329e1ba4cf78752",
    "google/gemma-4-31B": "5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89",
    "google/gemma-4-E2B": "d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f",
    "qwrt/Swedish0.1M": "c1170477ad2b10d8b9b21bcf80b1d1d7f96703c1",
    "joerunde/gemma-4-moe-nano": "0838545005645c02abbc8b7184add582760d8501",
    "meta-llama/Llama-3.2-1B-Instruct": "9213176726f574b556790deb65791e0c5aa438b6",
}


def revision_for(model: str) -> str:
    return REVISION_BY_MODEL[model]


def generate(
    model: str,
    tp: int,
    enforce_eager: bool,
    compilation_config: dict | None = None,
    hf_overrides=None,
) -> list[list[int]]:
    """Run vllm.LLM.generate and return per-prompt token-id lists.

    Shuts down the engine and waits for Spyre device release before returning.
    The post-shutdown assertion sits outside the ``finally`` block so a
    generate failure does not mask the device-release failure's own traceback.
    """
    from spyre_testing_plugin.vfio_reaper import wait_until_card_free
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        revision=revision_for(model),
        tokenizer_revision=revision_for(model),
        tensor_parallel_size=tp,
        dtype="float16",
        enforce_eager=enforce_eager,
        max_model_len=128,
        max_num_seqs=2,
        **({"compilation_config": compilation_config} if compilation_config is not None else {}),
        **({"hf_overrides": hf_overrides} if hf_overrides is not None else {}),
    )
    try:
        outs = llm.generate(
            ["Hello, world!", "The capital of France is"],
            SamplingParams(max_tokens=8, temperature=0.0),
        )
        result = [list(o.outputs[0].token_ids) for o in outs]
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=60)
        del llm
        gc.collect()
        freed = wait_until_card_free(exclude_pids={os.getpid()}, timeout=60)
    # Outside the finally, where a generate failure would mask this check's own.
    assert freed, "Spyre devices were not released after LLM shutdown"
    return result

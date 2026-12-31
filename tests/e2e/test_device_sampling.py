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

"""Device sampling through a real engine on a card.

The unit tests (tests/runtime/test_device_random.py) stub the stateless RNG, so only this
test runs the draw on the card: the keys, the logits processor's head call, the padded row
buckets, the warm-up gate and the id copy-back. The engine is built with the default
``SPYRE_DEVICE_SAMPLING=1``.
"""

from __future__ import annotations

import gc
import os

import pytest
from spyre_testing_plugin.hf_revisions import hf_revision

# enforce_eager=False builds a subprocess EngineCore, so uses_subprocess runs this before any
# in-process test initializes the Spyre device.
pytestmark = pytest.mark.uses_subprocess

MODEL = "ibm-ai-platform/micro-g3.3-8b-instruct-1b"
PROMPTS = [f"Count: {i}, {i + 1}, {i + 2}," for i in range(8)]


def test_the_draw_runs_on_the_card(capfd: pytest.CaptureFixture[str]) -> None:
    from spyre_testing_plugin.vfio_reaper import wait_until_card_free
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=MODEL,
        revision=hf_revision(MODEL),
        tokenizer_revision=hf_revision(MODEL),
        dtype="float16",
        enforce_eager=False,
        max_model_len=128,
        max_num_seqs=8,
    )
    vocab = llm.llm_engine.model_config.get_vocab_size()
    try:
        # Unseeded requests at T=1 draw on the card, and never pick an lm_head pad column.
        random = llm.generate(
            PROMPTS, SamplingParams(temperature=1.0, max_tokens=24), use_tqdm=False
        )
        assert all(0 <= t < vocab for o in random for t in o.outputs[0].token_ids)

        # A greedy request next to sampled ones takes the argmax inside the same draw, so it
        # gives the same tokens however the others come out.
        mixed = [
            SamplingParams(temperature=0.0 if i % 2 == 0 else 1.0, max_tokens=16)
            for i in range(len(PROMPTS))
        ]
        first = llm.generate(PROMPTS, mixed, use_tqdm=False)
        second = llm.generate(PROMPTS, mixed, use_tqdm=False)
        for i in range(0, len(PROMPTS), 2):
            assert list(first[i].outputs[0].token_ids) == list(second[i].outputs[0].token_ids)

        # An explicitly seeded request is sampled on the host: reproducible, whatever else
        # is in the batch.
        seeded = SamplingParams(temperature=0.8, seed=1234, max_tokens=16)
        alone = llm.generate(PROMPTS[:1], seeded, use_tqdm=False)
        again = llm.generate(PROMPTS[:1], seeded, use_tqdm=False)
        assert list(alone[0].outputs[0].token_ids) == list(again[0].outputs[0].token_ids)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=60)
        del llm
        gc.collect()
        freed = wait_until_card_free(exclude_pids={os.getpid()}, timeout=60)

    assert freed, "Spyre devices were not released after LLM shutdown"
    out = capfd.readouterr()
    log = out.out + out.err
    assert "Device random sampling is drawing on the card" in log
    assert "Device random sampling disabled" not in log

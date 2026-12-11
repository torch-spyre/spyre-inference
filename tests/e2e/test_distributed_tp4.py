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

"""TP=4 distributed tests"""

from __future__ import annotations

import gc
import os

import pytest
from spyre_testing_plugin.greedy_checks import Trace, assert_greedy_runs_agree, logprob_trace
from spyre_testing_plugin.pytest_plugin import spyre_device_count
from spyre_testing_plugin.vfio_reaper import wait_until_card_free

NUM_LOGPROBS = 5
# Max logprob gap (nats) of a picked token while the two runs share a prefix.
LOGPROB_TOLERANCE = 0.1


def _generate(model: str, tp: int) -> Trace:
    """Greedy logprob trace at ``tp`` ranks; waits for Spyre device release before returning.

    The post-shutdown assertion sits outside the ``finally`` block so a generate failure
    does not mask the device-release failure's own traceback.
    """
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        tensor_parallel_size=tp,
        dtype="float16",
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=2,
    )
    try:
        outs = llm.generate(
            ["1, 2, 3, 4, 5, 6,", "Count to ten: one, two, three"],
            SamplingParams(max_tokens=8, temperature=0.0, logprobs=NUM_LOGPROBS, ignore_eos=True),
        )
        trace = logprob_trace(outs)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=60)
        del llm
        gc.collect()
        freed = wait_until_card_free(exclude_pids={os.getpid()}, timeout=60)
    # Outside the finally, where a generate failure would mask this check's own.
    assert freed, "Spyre devices were not released after LLM shutdown"
    return trace


@pytest.mark.uses_subprocess
@pytest.mark.distributed_tp4
@pytest.mark.skipif(
    spyre_device_count() < 4,
    reason="needs >=4 Spyre cards; skipping TP=4 distributed test",
)
def test_tp4_llm_generate_matches_tp1() -> None:
    """TP=1 vs TP=4 greedy-decode logprob match on ibm-ai-platform/micro-g3.3-8b-instruct-1b.

    The picked tokens' logprobs must agree up to the first divergence, and that
    divergence must be a near tie: fp16 reduction order differs across four
    shards, so a token-exact prefix match (this test's former assertion) flips
    on 1-ulp ties -- the flakiness #1655 moved the TP=2 sibling off of.
    """
    model = "ibm-ai-platform/micro-g3.3-8b-instruct-1b"
    assert_greedy_runs_agree(
        _generate(model, tp=1),
        _generate(model, tp=4),
        LOGPROB_TOLERANCE,
        names=("tp1", "tp4"),
    )

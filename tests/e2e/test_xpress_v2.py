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

"""XPress on the V2 runner: greedy output matches the target alone, with no compile after
warmup and no CPU fallback."""

import json
import os
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.model_quality, pytest.mark.uses_subprocess]

# Greedy picks near an fp16 tie can flip between the speculative and target-alone runs,
# so compare by logprob up to the first flip, as the prefix-caching e2e does.
_NUM_LOGPROBS = 5
_LOGPROB_TOLERANCE = 0.1

QWEN3_PROMPTS = [
    "Continue counting by ones, separated by commas:\n1, 2, 3, 4, 5,",
    "What are the main businesses of IBM? Answer in one sentence.",
    "Read the following context. "
    + "IBM develops computers, software, and consulting services. " * 16
    + "\nName the company described above:",
    "2, 4, 6, 8,",
]

CASES = {
    # Different lengths, so the active draft batch shrinks through 4, 2 and 1 as they finish.
    "qwen3": dict(
        target="Qwen/Qwen3-8B",
        target_revision="b968826d9c46dd6066d109eabc6255188de91218",
        draft="UIUC-SSAIL/Qwen3-8B-XPress-b16",
        draft_revision="f098ab5bbe4fce37c4a1093266bcd8ad15df5cb5",
        engine=dict(
            max_model_len=512,
            max_num_seqs=4,
            max_num_batched_tokens=128,
            compilation_config={"compile_sizes": [1, 16, 32, 64, 128]},
        ),
        env={"SPYRE_ATTN_QUERY_BUCKETS": "1,16,64,128", "SPYRE_MAX_NUM_PARTIAL_PREFILLS": "4"},
        batches={"batch": (QWEN3_PROMPTS, [48, 40, 24, 32])},
    ),
    # A draft of four 2048-token sliding-window layers and one full-attention layer; the
    # last prompt passes the window.
    "gemma4": dict(
        target="google/gemma-4-26B-A4B-it",
        target_revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        draft="UIUC-SSAIL/gemma4-26b-a4b-XPress-b16",
        draft_revision="e69e3580df7a7cd76b77e82ef739803fd88ee445",
        engine=dict(
            max_model_len=2304,
            max_num_seqs=1,
            max_num_batched_tokens=64,
            compilation_config={"compile_sizes": [1, 16, 64]},
            gemma4_text_backbone=True,
        ),
        env={"SPYRE_ATTN_QUERY_BUCKETS": "1,16,64"},
        batches={
            name: ([prompt], [32])
            for name, prompt in (
                ("short", "Continue counting by ones, separated by commas:\n1, 2, 3, 4, 5,"),
                ("past_draft_window", ", ".join(str(i) for i in range(1, 451)) + ","),
            )
        },
    ),
}


def _engine_outputs(case_name: str, speculative: bool) -> dict:
    from vllm import LLM, SamplingParams

    from spyre_inference.models.gemma4 import GEMMA4_TEXT_BACKBONE_OVERRIDE

    case = CASES[case_name]
    engine = dict(case["engine"])
    if engine.pop("gemma4_text_backbone", False):
        engine["hf_overrides"] = GEMMA4_TEXT_BACKBONE_OVERRIDE
    spec = dict(
        method="dflash",
        model=case["draft"],
        revision=case["draft_revision"],
        num_speculative_tokens=15,
        xpress_topc=128,
    )
    llm = LLM(
        model=case["target"],
        revision=case["target_revision"],
        tokenizer_revision=case["target_revision"],
        dtype="float16",
        enable_prefix_caching=False,
        disable_log_stats=False,
        speculative_config=spec if speculative else None,
        **engine,
    )
    outputs = {}
    for name, (prompts, limits) in case["batches"].items():
        params = [
            SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True, logprobs=_NUM_LOGPROBS)
            for n in limits
        ]
        outputs[name] = llm.generate(prompts, params)
    metrics = {m.name: getattr(m, "value", None) for m in llm.get_metrics()}
    outputs["drafted"] = metrics.get("vllm:spec_decode_num_draft_tokens")
    outputs["accepted"] = metrics.get("vllm:spec_decode_num_accepted_tokens")
    # Used for the gemma4 window assertion; taken from the speculative run's prompts.
    outputs["prompt_len"] = {
        name: [len(r.prompt_token_ids) for r in outputs[name]] for name in case["batches"]
    }
    # Frees the card for the next engine in this process.
    llm.llm_engine.engine_core.shutdown()
    return outputs


def _both_engines(case_name: str) -> dict:
    """Runs in the child: the Triton gate binds the runner at vLLM import.

    The comparison happens here, not in the parent: a logprob trace's dict keys
    are ints and do not survive the JSON round trip."""
    import warnings

    import torch  # noqa: F401  (autoloads torch_spyre)
    from spyre_testing_plugin.greedy_checks import assert_greedy_runs_agree, logprob_trace
    from torch_spyre.ops.fallbacks import FallbackWarning

    warnings.simplefilter("error", FallbackWarning)
    reference = _engine_outputs(case_name, speculative=False)
    spec = _engine_outputs(case_name, speculative=True)
    summary = {
        "drafted": spec["drafted"],
        "accepted": spec["accepted"],
        "past_draft_window_prompt_len": spec["prompt_len"].get("past_draft_window"),
    }
    for name in CASES[case_name]["batches"]:
        assert_greedy_runs_agree(
            logprob_trace(reference[name]),
            logprob_trace(spec[name]),
            _LOGPROB_TOLERANCE,
            names=("target alone", "speculative"),
        )
    return summary


def _generate(case_name: str) -> dict:
    env = {
        **os.environ,
        "SPYRE_ATTN_KV_LAYOUT": "head_major",
        "SPYRE_COMPILE_GUARD": "error",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "36000",
        **CASES[case_name]["env"],
    }
    result = subprocess.run(
        [sys.executable, __file__, case_name],
        env=env,
        capture_output=True,
        text=True,
        timeout=7200,
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
    assert result.returncode == 0 and lines, result.stdout[-4000:] + result.stderr[-6000:]
    return json.loads(lines[-1].removeprefix("RESULT "))


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("case_name", list(CASES))
def test_xpress_on_v2_matches_the_target_alone(case_name):
    from spyre_testing_plugin.pytest_plugin import spyre_hardware_present

    if not spyre_hardware_present():
        pytest.skip("Requires a Spyre accelerator")
    # The child raised the assertion on the near-tie check itself; reaching here means it
    # passed and only the metric checks are left.
    result = _generate(case_name)
    assert result["drafted"] and result["accepted"] > 0, result
    if case_name == "gemma4":
        assert result["past_draft_window_prompt_len"][0] > 2048, result
        # These counting prompts accept over 80% on V1; allow numerical headroom.
        assert result["accepted"] >= 0.5 * result["drafted"], result


if __name__ == "__main__":
    print("RESULT " + json.dumps(_both_engines(sys.argv[1])))

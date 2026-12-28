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

"""Suffix decoding on the V2 runner: greedy output matches the target alone up to fp16 near
ties, drafts come from both a request's own history and the corpus of finished requests, and
nothing compiles after warmup or falls back to the CPU."""

import json
import os
import subprocess
import sys

import pytest
from spyre_testing_plugin.hf_revisions import hf_revision

pytestmark = [pytest.mark.model_quality, pytest.mark.uses_subprocess]

MODEL = "ibm-ai-platform/micro-g3.3-8b-instruct-1b"
MAX_MODEL_LEN = 512
MAX_NUM_SEQS = 4
NUM_SPECULATIVE_TOKENS = 3
LOGPROB_TOLERANCE = 0.1

OPEN_ENDED = [
    ("Write a short story about a robot who learns to paint.", 64),
    ("Explain how a refrigerator works.", 40),
]
PHASES = {
    # The corpus is empty: these drafts come from each request's own history only.
    "first_pass": OPEN_ENDED,
    # Different lengths, so verification runs at batch 4, then 3, 2 and 1. The second prompt
    # is longer than one 128-token local-scan block.
    "own_history": [
        ("Continue counting by ones, separated by commas:\n1, 2, 3, 4, 5,", 48),
        (
            "Read the following context. "
            + "IBM develops computers, software, and consulting services. " * 16
            + "\nName the company described above:",
            24,
        ),
        ("List the planets of the solar system.", 56),
        ("Describe the water cycle.", 32),
    ],
    # The first pass again. Greedy outputs and the requests' own histories are the same, so
    # any extra accepted draft comes from the corpus of finished requests.
    "corpus": OPEN_ENDED,
}


def _engine_outputs(speculative: bool) -> dict:
    from spyre_testing_plugin.greedy_checks import logprob_trace
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=MODEL,
        revision=hf_revision(MODEL),
        tokenizer_revision=hf_revision(MODEL),
        dtype="float16",
        enable_prefix_caching=False,
        disable_log_stats=False,
        speculative_config=(
            {"method": "suffix", "num_speculative_tokens": NUM_SPECULATIVE_TOKENS}
            if speculative
            else None
        ),
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=MAX_NUM_SEQS,
    )

    def counters() -> dict:
        metrics = {m.name: getattr(m, "value", None) for m in llm.get_metrics()}
        return {
            "drafted": metrics.get("vllm:spec_decode_num_draft_tokens") or 0,
            "accepted": metrics.get("vllm:spec_decode_num_accepted_tokens") or 0,
        }

    outputs = {}
    for phase, requests in PHASES.items():
        before = counters()
        prompts = [prompt for prompt, _ in requests]
        params = [
            SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True, logprobs=5)
            for _, n in requests
        ]
        results = llm.generate(prompts, params)
        after = counters()
        tokens, logprobs = logprob_trace(results)
        outputs[phase] = {
            "tokens": tokens,
            "logprobs": logprobs,
            "prompt_len": [len(r.prompt_token_ids or []) for r in results],
            **{name: after[name] - before[name] for name in after},
        }
    # Frees the card for the next engine in this process.
    llm.llm_engine.engine_core.shutdown()
    return outputs


def _both_engines() -> dict:
    """Runs in the child: the Triton gate binds the runner at vLLM import."""
    import warnings

    import torch  # noqa: F401  (autoloads torch_spyre)
    from torch_spyre.ops.fallbacks import FallbackWarning

    warnings.simplefilter("error", FallbackWarning)
    return {
        "reference": _engine_outputs(speculative=False),
        "suffix": _engine_outputs(speculative=True),
    }


def _generate() -> dict:
    env = {
        **os.environ,
        "SPYRE_COMPILE_GUARD": "error",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "36000",
    }
    result = subprocess.run(
        [sys.executable, __file__],
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
    assert result.returncode == 0 and lines, result.stdout[-4000:] + result.stderr[-6000:]
    # JSON keys are strings; the logprob rows are keyed by token id.
    out = json.loads(lines[-1].removeprefix("RESULT "))
    for run in out.values():
        for phase in run.values():
            phase["logprobs"] = [
                [{int(tid): lp for tid, lp in step.items()} for step in rows]
                for rows in phase["logprobs"]
            ]
    return out


def _agreeing_prefix(ref: list[int], run: list[int]) -> int:
    return next((i for i, (a, b) in enumerate(zip(ref, run)) if a != b), min(len(ref), len(run)))


@pytest.mark.timeout(3600)
def test_suffix_on_v2_matches_the_target_alone():
    from spyre_testing_plugin.greedy_checks import assert_greedy_runs_agree
    from spyre_testing_plugin.pytest_plugin import spyre_hardware_present

    if not spyre_hardware_present():
        pytest.skip("Requires a Spyre accelerator")
    result = _generate()
    reference, suffix = result["reference"], result["suffix"]
    for phase in PHASES:
        ref, run = reference[phase], suffix[phase]
        assert_greedy_runs_agree(
            (ref["tokens"], ref["logprobs"]),
            (run["tokens"], run["logprobs"]),
            LOGPROB_TOLERANCE,
            names=("target", "suffix"),
        )
        # A near-tie split ends the comparison: require that most tokens were compared.
        compared = sum(map(_agreeing_prefix, ref["tokens"], run["tokens"]))
        total = sum(len(tokens) for tokens in ref["tokens"])
        assert compared >= total // 2, (phase, compared, total)
    first, own, corpus = suffix["first_pass"], suffix["own_history"], suffix["corpus"]
    counts = {
        phase: {key: suffix[phase][key] for key in ("drafted", "accepted")} for phase in PHASES
    }
    assert own["prompt_len"][1] > 128, own["prompt_len"]
    assert own["drafted"] > 0 and own["accepted"] > 0, counts
    assert corpus["tokens"] == first["tokens"], "the repeated prompts generated differently"

    # Without the corpus the repeat drafts exactly as the first pass did; with it, nearly
    # every draft of the replayed responses is accepted.
    def rate(phase: dict) -> float:
        return phase["accepted"] / max(phase["drafted"], 1)

    assert corpus["accepted"] > first["accepted"], counts
    assert rate(corpus) >= rate(first) + 0.25, counts


if __name__ == "__main__":
    print("RESULT " + json.dumps(_both_engines()))

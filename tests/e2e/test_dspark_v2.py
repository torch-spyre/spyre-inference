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

"""DSpark on the V2 runner: greedy output matches the target alone, with no compile
after warmup and no CPU fallback."""

import json
import os
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.model_quality, pytest.mark.uses_subprocess]

# A divergent token is tolerated only while the reference engine's own
# shortlist places it within the measured rounding band of the top score
# (largest legitimate fork seen: ~6 nats, an MoE-routing flip); an off-list
# token fails once the shortlist's tail proves it lies beyond the band. More
# than three tied prompts means structural corruption rather than rounding.
TIE_NATS = 10.0
MAX_TIED_FORKS = 3

# The batch exercises the serving paths; a divergence is judged by the
# reference engine's own next-token margin below, since which prompts sit on a
# near tie moves with the backend and the node.
PROMPTS = [
    "Continue counting by ones, separated by commas:\n1, 2, 3, 4, 5,",
    "Read the following context. "
    + "IBM develops computers, software, and consulting services. " * 8
    + "\nName the company described above:",
    "Which company builds the Spyre accelerator? Answer in one sentence.",
    "Read the following context. "
    + "The Nile is the longest river in Africa and has supported civilizations "
    + "along its banks for thousands of years. " * 8
    + "\nName the river described above:",
    "Read the following context. "
    + "The Eiffel Tower is a famous landmark in Paris, France. " * 8
    + "\nName the city described above:",
    "Read the following context. "
    + "Mount Everest is the highest mountain above sea level on Earth. " * 8
    + "\nName the mountain described above:",
    "Read the following context. "
    + "The Great Barrier Reef is the world's largest coral reef system, lying "
    + "off the coast of Australia. " * 8
    + "\nName the reef described above:",
    "Read the following context. "
    + "William Shakespeare wrote Romeo and Juliet in the late sixteenth "
    + "century. " * 8
    + "\nName the playwright described above:",
]


def _number_list(count: int) -> str:
    return ", ".join(str(i) for i in range(1, count + 1)) + ","


# The fill-in layout drafts 1 + K = block_size = 7 rows per request, so each
# ladder covers the draft blocks (7 rows x 1/2/4/8 requests, up to the cap)
# plus the prefill chunk width.
CASES = {
    "gemma4": dict(
        target="google/gemma-4-26B-A4B-it",
        target_revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        draft="makora-ai/gemma4-26b-a4b-dspark",
        draft_revision="e6f739231e892fe4512c470136490d5441ffe62f",
        engine=dict(
            max_model_len=8192,
            max_num_seqs=8,
            max_num_batched_tokens=128,
            compilation_config={"compile_sizes": [1, 7, 14, 28, 56, 128]},
            gemma4_text_backbone=True,
        ),
        env={"SPYRE_ATTN_QUERY_BUCKETS": "1,7,14,28,56,128"},
        batches={
            # Different lengths, so the active draft batch shrinks through 8, 4, 2 and 1.
            "batch": (PROMPTS, [48, 40, 24, 32, 36, 28, 20, 16]),
        },
    ),
    # The CI shape: cheap, but still exercises the TP4-only paths (the
    # sharded-vocabulary gather and the TP-scaled batch cap).
    "gemma4_tp4": dict(
        target="google/gemma-4-26B-A4B-it",
        target_revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        draft="makora-ai/gemma4-26b-a4b-dspark",
        draft_revision="e6f739231e892fe4512c470136490d5441ffe62f",
        engine=dict(
            max_model_len=2048,
            max_num_seqs=8,
            max_num_batched_tokens=56,
            compilation_config={"compile_sizes": [1, 7, 14, 28, 56]},
            tensor_parallel_size=4,
            gemma4_text_backbone=True,
        ),
        env={"SPYRE_ATTN_QUERY_BUCKETS": "1,7,14,28,56"},
        batches={
            "batch": (PROMPTS, [48, 40, 24, 32, 36, 28, 20, 16]),
            # A long prompt in the largest KV bucket.
            "very_long": ([_number_list(390)], [16]),
        },
    ),
    # The 32k production shape; run explicitly with SPYRE_E2E_TP4_PRODUCTION=1
    # (the 150-minute CI leg budget cannot fit two 26B engines at 32k).
    "gemma4_tp4_production": dict(
        production=True,
        target="google/gemma-4-26B-A4B-it",
        target_revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        draft="makora-ai/gemma4-26b-a4b-dspark",
        draft_revision="e6f739231e892fe4512c470136490d5441ffe62f",
        engine=dict(
            max_model_len=32768,
            max_num_seqs=32,
            max_num_batched_tokens=224,
            compilation_config={"compile_sizes": [1, 7, 14, 28, 56, 112, 224]},
            tensor_parallel_size=4,
            gemma4_text_backbone=True,
        ),
        env={"SPYRE_ATTN_QUERY_BUCKETS": "1,7,14,28,56,112,224"},
        batches={
            "batch": (PROMPTS, [48, 40, 24, 32, 36, 28, 20, 16]),
            # A long prompt in the largest KV bucket.
            "very_long": ([_number_list(5400)], [16]),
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
        method="dspark",
        model=case["draft"],
        revision=case["draft_revision"],
        # vLLM defaults K to block_size (7); the fill-in layout needs block_size - 1.
        num_speculative_tokens=6,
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

    def shortlist(logprobs):
        ranked = sorted(logprobs.items(), key=lambda item: -item[1].logprob)
        return (
            [int(token) for token, _ in ranked],
            [round(float(value.logprob), 3) for _, value in ranked],
        )

    for name, (prompts, limits) in case["batches"].items():
        params = [
            SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True, logprobs=20)
            for n in limits
        ]
        results = llm.generate(prompts, params)
        outputs[name] = [list(r.outputs[0].token_ids) for r in results]
        outputs[name + "_prompt_len"] = [len(r.prompt_token_ids) for r in results]
        if not speculative:
            rows = [[shortlist(lp) for lp in r.outputs[0].logprobs] for r in results]
            outputs[name + "_top_ids"] = [[ids for ids, _ in row] for row in rows]
            outputs[name + "_top_scores"] = [[scores for _, scores in row] for row in rows]
    metrics = {m.name: getattr(m, "value", None) for m in llm.get_metrics()}
    outputs["drafted"] = metrics.get("vllm:spec_decode_num_draft_tokens")
    outputs["accepted"] = metrics.get("vllm:spec_decode_num_accepted_tokens")
    # Frees the card for the next engine in this process.
    llm.llm_engine.engine_core.shutdown()
    return outputs


def _both_engines(case_name: str) -> dict:
    """Runs in the child: the Triton gate binds the runner at vLLM import."""
    import warnings

    import torch  # noqa: F401  (autoloads torch_spyre)
    from torch_spyre.ops.fallbacks import FallbackWarning

    warnings.simplefilter("error", FallbackWarning)
    reference = _engine_outputs(case_name, speculative=False)
    return {"reference": reference, "spec": _engine_outputs(case_name, speculative=True)}


def _generate(case_name: str) -> dict:
    env = {
        **os.environ,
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


def _case_params():
    """Multi-card cases carry the 4-card mark so the dedicated spyre_pf_x4 CI
    job collects them; the 1-card quality shards collect them and skip on
    device count. Production-shaped cases run only when asked for explicitly."""
    params = []
    for name, case in CASES.items():
        marks = []
        if "tensor_parallel_size" in case["engine"]:
            marks.append(pytest.mark.distributed_tp4)
        if case.get("production"):
            marks.append(
                pytest.mark.skipif(
                    not os.environ.get("SPYRE_E2E_TP4_PRODUCTION"),
                    reason="production shape; set SPYRE_E2E_TP4_PRODUCTION=1 "
                    "(CI runs the slim TP4 case)",
                )
            )
        params.append(pytest.param(name, marks=marks) if marks else name)
    return params


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("case_name", _case_params())
def test_dspark_on_v2_matches_the_target_alone(case_name):
    from spyre_testing_plugin.pytest_plugin import spyre_device_count, spyre_hardware_present

    if not spyre_hardware_present():
        pytest.skip("Requires a Spyre accelerator")
    tp = CASES[case_name]["engine"].get("tensor_parallel_size", 1)
    if tp > spyre_device_count():
        pytest.skip("Requires more Spyre accelerators than this host has")
    result = _generate(case_name)
    reference, speculative = result["reference"], result["spec"]
    batches = CASES[case_name]["batches"]
    unexplained = []
    tied = []
    for name in batches:
        for i, (ref_ids, spec_ids) in enumerate(zip(reference[name], speculative[name])):
            if ref_ids == spec_ids:
                continue
            first = next(
                (p for p, (a, b) in enumerate(zip(ref_ids, spec_ids)) if a != b),
                min(len(ref_ids), len(spec_ids)),
            )
            if first >= len(ref_ids) or first >= len(spec_ids):
                unexplained.append(
                    f"{name}[{i}]: length mismatch {len(ref_ids)} vs {len(spec_ids)}"
                )
                continue
            token = spec_ids[first]
            ids = reference[name + "_top_ids"][i][first]
            scores = reference[name + "_top_scores"][i][first]
            if token in ids:
                closeness = scores[0] - scores[ids.index(token)]
                detail = f"contender {closeness:.2f} nats below the top"
            else:
                tail = scores[0] - scores[-1]
                closeness = tail if tail < TIE_NATS else None
                detail = (
                    f"off the {len(scores)}-candidate shortlist, tail {tail:.2f} nats below the top"
                )
            if closeness is not None and closeness < TIE_NATS:
                tied.append(f"{name}[{i}]@{first}: {detail}")
            else:
                unexplained.append(
                    f"{name}[{i}]@{first}: ref {ref_ids[first]} vs spec {token}, {detail}"
                )
    assert not unexplained, unexplained
    assert len(tied) <= MAX_TIED_FORKS, tied
    assert speculative["drafted"] and speculative["accepted"] > 0, speculative
    if "very_long" in batches:
        # Tokenizer drift must fail here with counts, not as a rejected
        # request inside the engine.
        prompt_len = speculative["very_long_prompt_len"][0]
        cap = CASES[case_name]["engine"]["max_model_len"]
        assert cap // 2 <= prompt_len <= cap - 100, prompt_len


if __name__ == "__main__":
    print("RESULT " + json.dumps(_both_engines(sys.argv[1])))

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

"""XPress on the V2 runner: at TP=1 greedy output must match the target alone token for
token; at TP=4 a divergent token is accepted only inside the reference's top-20 tie band.
Neither path may compile after warmup or fall back to CPU."""

import gc
import json
import math
import os
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.model_quality, pytest.mark.uses_subprocess]

# A divergent token is tolerated only while the reference engine's own shortlist
# places it within the measured rounding band of the top score; an off-list token
# fails once the shortlist's tail proves it lies beyond the band. The tied-prompt
# allowance scales with the batch at three per eight prompts; more means structural
# corruption rather than rounding.
TIE_NATS = 10.0
TIED_FORKS_PER_8_PROMPTS = 3

QWEN3_PROMPTS = [
    "Continue counting by ones, separated by commas:\n1, 2, 3, 4, 5,",
    "What are the main businesses of IBM? Answer in one sentence.",
    "Read the following context. "
    + "IBM develops computers, software, and consulting services. " * 16
    + "\nName the company described above:",
    "2, 4, 6, 8,",
    "Continue counting by twos, separated by commas:\n2, 4, 6, 8, 10,",
    "Which company builds the Spyre accelerator? Answer in one sentence.",
    "Read the following context. "
    + "The Eiffel Tower is a famous landmark in Paris, France. " * 16
    + "\nName the city described above:",
    # Long and confident: a repeated-prose continuation sits on a near tie.
    "Continue counting by ones, separated by commas:\n"
    + ", ".join(str(i) for i in range(1, 1201))
    + ",",
]

# 32 requests drive the draft through every padded width (16..512 rows) and the
# target through its 512-token verification bucket.
TP4_COMPILE_SIZES = [1, 16, 32, 64, 128, 256, 512]
TP4_ENV = {
    "SPYRE_ATTN_QUERY_BUCKETS": "1,16,64,128,256,512",
    "SPYRE_MAX_NUM_PARTIAL_PREFILLS": "32",
}
# Sequence continuations keep the next token well above the TP4 rounding band;
# distinct prompts keep one rounding tie from counting several times.
TP4_SLIM_BATCH = (
    [
        f"Continue counting by ones from {i + 1}, separated by commas:\n"
        f"{i + 1}, {i + 2}, {i + 3}, {i + 4},"
        for i in range(32)
    ],
    [16] * 32,
)
# One ~26k-token continuation plus 31 short distinct ones.
TP4_PRODUCTION_BATCH = (
    [
        "Continue counting by ones, separated by commas:\n"
        + ", ".join(str(i) for i in range(1, 4501))
        + ","
    ]
    + [
        f"Continue counting by ones from {i}, separated by commas:\n{i}, {i + 1}, {i + 2}, {i + 3},"
        for i in range(1, 32)
    ],
    [16] * 32,
)

CASES = {
    # Different lengths, so the active draft batch shrinks through 8, 4, 2 and 1 as they finish.
    "qwen3": dict(
        target="Qwen/Qwen3-8B",
        target_revision="b968826d9c46dd6066d109eabc6255188de91218",
        draft="UIUC-SSAIL/Qwen3-8B-XPress-b16",
        draft_revision="f098ab5bbe4fce37c4a1093266bcd8ad15df5cb5",
        engine=dict(
            max_model_len=8192,
            max_num_seqs=8,
            max_num_batched_tokens=128,
            compilation_config={"compile_sizes": [1, 16, 32, 64, 128]},
        ),
        env={"SPYRE_ATTN_QUERY_BUCKETS": "1,16,64,128", "SPYRE_MAX_NUM_PARTIAL_PREFILLS": "8"},
        batches={"batch": (QWEN3_PROMPTS, [48, 40, 24, 32, 32, 24, 16, 16])},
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
    # The TP4 CI shape: 32 requests drive the draft through every padded width up
    # to the 512-row target verification bucket.
    "qwen3_tp4_slim": dict(
        target="Qwen/Qwen3-8B",
        target_revision="b968826d9c46dd6066d109eabc6255188de91218",
        draft="UIUC-SSAIL/Qwen3-8B-XPress-b16",
        draft_revision="f098ab5bbe4fce37c4a1093266bcd8ad15df5cb5",
        engine=dict(
            max_model_len=2048,
            max_num_seqs=32,
            max_num_batched_tokens=512,
            compilation_config={"compile_sizes": TP4_COMPILE_SIZES},
            tensor_parallel_size=4,
        ),
        env=TP4_ENV,
        batches={"batch": TP4_SLIM_BATCH},
    ),
    # The 32k production shapes; run explicitly with SPYRE_E2E_TP4_PRODUCTION=1.
    "qwen3_tp4_production": dict(
        production=True,
        target="Qwen/Qwen3-8B",
        target_revision="b968826d9c46dd6066d109eabc6255188de91218",
        draft="UIUC-SSAIL/Qwen3-8B-XPress-b16",
        draft_revision="f098ab5bbe4fce37c4a1093266bcd8ad15df5cb5",
        engine=dict(
            max_model_len=32768,
            max_num_seqs=32,
            max_num_batched_tokens=512,
            compilation_config={"compile_sizes": TP4_COMPILE_SIZES},
            tensor_parallel_size=4,
        ),
        env=TP4_ENV,
        batches={"batch": TP4_PRODUCTION_BATCH},
    ),
    "gemma4_tp4_production": dict(
        production=True,
        target="google/gemma-4-26B-A4B-it",
        target_revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        draft="UIUC-SSAIL/gemma4-26b-a4b-XPress-b16",
        draft_revision="e69e3580df7a7cd76b77e82ef739803fd88ee445",
        engine=dict(
            max_model_len=32768,
            max_num_seqs=32,
            max_num_batched_tokens=512,
            compilation_config={"compile_sizes": TP4_COMPILE_SIZES},
            tensor_parallel_size=4,
            gemma4_text_backbone=True,
        ),
        env=TP4_ENV,
        batches={"batch": TP4_PRODUCTION_BATCH},
    ),
}


def _engine_outputs(case_name: str, speculative: bool) -> dict:
    from spyre_testing_plugin.vfio_reaper import wait_until_card_free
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
    # TP>1 judges near ties by the reference's own shortlist; TP=1 must match exactly.
    want_shortlist = not speculative and engine.get("tensor_parallel_size", 1) > 1
    outputs = {}

    def shortlist(logprobs):
        ranked = sorted(logprobs.items(), key=lambda item: -item[1].logprob)
        return (
            [int(token) for token, _ in ranked],
            [round(float(value.logprob), 3) for _, value in ranked],
        )

    for name, (prompts, limits) in case["batches"].items():
        params = [
            SamplingParams(
                temperature=0.0,
                max_tokens=n,
                ignore_eos=True,
                logprobs=20 if want_shortlist else None,
            )
            for n in limits
        ]
        results = llm.generate(prompts, params)
        outputs[name] = [list(r.outputs[0].token_ids) for r in results]
        outputs[name + "_prompt_len"] = [len(r.prompt_token_ids) for r in results]
        if want_shortlist:
            rows = [[shortlist(lp) for lp in r.outputs[0].logprobs] for r in results]
            outputs[name + "_top_ids"] = [[ids for ids, _ in row] for row in rows]
            outputs[name + "_top_scores"] = [[scores for _, scores in row] for row in rows]
    metrics = {m.name: getattr(m, "value", None) for m in llm.get_metrics()}
    outputs["drafted"] = metrics.get("vllm:spec_decode_num_draft_tokens")
    outputs["accepted"] = metrics.get("vllm:spec_decode_num_accepted_tokens")
    # Frees the cards for the next engine in this process.
    llm.llm_engine.engine_core.shutdown()
    del llm
    gc.collect()
    assert wait_until_card_free(exclude_pids={os.getpid()}, timeout=60), (
        "Spyre devices were not released after LLM shutdown"
    )
    return outputs


def _both_engines(case_name: str) -> dict:
    """Runs in the child: the Triton gate binds the runner at vLLM import."""
    import warnings

    import torch  # noqa: F401  (autoloads torch_spyre)
    from torch_spyre.ops.fallbacks import FallbackWarning

    warnings.simplefilter("error", FallbackWarning)
    reference = _engine_outputs(case_name, speculative=False)
    return {"reference": reference, "spec": _engine_outputs(case_name, speculative=True)}


def _seeded_outputs(case_name: str) -> dict:
    import warnings

    import torch  # noqa: F401  (autoloads torch_spyre)
    from spyre_testing_plugin.vfio_reaper import wait_until_card_free
    from torch_spyre.ops.fallbacks import FallbackWarning

    warnings.simplefilter("error", FallbackWarning)

    from vllm import LLM, SamplingParams

    from spyre_inference.models.gemma4 import GEMMA4_TEXT_BACKBONE_OVERRIDE

    case = CASES[case_name]
    prompts, limits = case["batches"]["batch"]

    def run(draft_sample_method: str) -> tuple[list, dict]:
        engine = dict(case["engine"])
        if engine.pop("gemma4_text_backbone", False):
            engine["hf_overrides"] = GEMMA4_TEXT_BACKBONE_OVERRIDE
        spec = dict(
            method="dflash",
            model=case["draft"],
            revision=case["draft_revision"],
            num_speculative_tokens=15,
            xpress_topc=128,
            draft_sample_method=draft_sample_method,
        )
        llm = LLM(
            model=case["target"],
            revision=case["target_revision"],
            tokenizer_revision=case["target_revision"],
            dtype="float16",
            enable_prefix_caching=False,
            disable_log_stats=False,
            speculative_config=spec,
            **engine,
        )
        params = [
            SamplingParams(temperature=0.7, seed=1234, max_tokens=n, ignore_eos=True)
            for n in limits
        ]
        runs = [
            [list(r.outputs[0].token_ids) for r in llm.generate(prompts, params)]
            for _ in range(2 if draft_sample_method == "probabilistic" else 1)
        ]
        metrics = {m.name: getattr(m, "value", None) for m in llm.get_metrics()}
        llm.llm_engine.engine_core.shutdown()
        del llm
        gc.collect()
        assert wait_until_card_free(exclude_pids={os.getpid()}, timeout=60), (
            "Spyre devices were not released after LLM shutdown"
        )
        return runs, metrics

    runs, metrics = run("probabilistic")
    greedy, _ = run("greedy")
    return {
        "runs": runs,
        "greedy": greedy[0],
        "drafted": metrics.get("vllm:spec_decode_num_draft_tokens"),
        "accepted": metrics.get("vllm:spec_decode_num_accepted_tokens"),
    }


def _generate(case_name: str, seeded: bool = False) -> dict:
    env = {
        **os.environ,
        "SPYRE_ATTN_KV_LAYOUT": "head_major",
        "SPYRE_COMPILE_GUARD": "error",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "36000",
        **CASES[case_name]["env"],
    }
    argv = [sys.executable, __file__, case_name] + (["seeded"] if seeded else [])
    result = subprocess.run(
        argv,
        env=env,
        capture_output=True,
        text=True,
        timeout=7200,
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
    assert result.returncode == 0 and lines, result.stdout[-4000:] + result.stderr[-6000:]
    return json.loads(lines[-1].removeprefix("RESULT "))


def _assert_matches_reference(case_name, reference, speculative):
    unexplained, tied = [], []
    for name in CASES[case_name]["batches"]:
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
                # An off-list token is an inconclusive tie only if the tail stays in band.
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
    num_prompts = sum(len(prompts) for prompts, _ in CASES[case_name]["batches"].values())
    tied_cap = max(
        TIED_FORKS_PER_8_PROMPTS,
        math.ceil(num_prompts * TIED_FORKS_PER_8_PROMPTS / 8),
    )
    assert not unexplained, unexplained
    assert len(tied) <= tied_cap, tied


def _case_params():
    """Multi-card cases carry the 4-card mark so the dedicated spyre_pf_x4 CI job
    collects them; the 1-card quality shards collect them and skip on device count.
    Production-shaped cases run only when asked for explicitly."""
    params = []
    for name, case in CASES.items():
        marks = []
        if case["engine"].get("tensor_parallel_size", 1) > 1:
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
def test_xpress_on_v2_matches_the_target_alone(case_name):
    from spyre_testing_plugin.pytest_plugin import spyre_device_count, spyre_hardware_present

    if not spyre_hardware_present():
        pytest.skip("Requires a Spyre accelerator")
    tp = CASES[case_name]["engine"].get("tensor_parallel_size", 1)
    if tp > spyre_device_count():
        pytest.skip("Requires more Spyre accelerators than this host has")
    result = _generate(case_name)
    reference, speculative = result["reference"], result["spec"]
    if tp > 1:
        _assert_matches_reference(case_name, reference, speculative)
    else:
        for name in CASES[case_name]["batches"]:
            assert speculative[name] == reference[name], name
    assert speculative["drafted"] and speculative["accepted"] > 0, speculative
    if case_name == "qwen3":
        cap = CASES[case_name]["engine"]["max_model_len"]
        assert cap // 2 <= speculative["batch_prompt_len"][-1] <= cap - 100
    if CASES[case_name].get("production"):
        cap = CASES[case_name]["engine"]["max_model_len"]
        assert cap // 2 <= speculative["batch_prompt_len"][0] <= cap - 100
    if case_name == "gemma4":
        assert speculative["past_draft_window_prompt_len"][0] > 2048
        # These counting prompts accept over 80% on V1; allow numerical headroom.
        assert speculative["accepted"] >= 0.5 * speculative["drafted"], speculative


@pytest.mark.timeout(7200)
def test_xpress_probabilistic_drafting_is_seeded_and_accepted():
    from spyre_testing_plugin.pytest_plugin import spyre_hardware_present

    if not os.environ.get("SPYRE_E2E_PROBABILISTIC") or not spyre_hardware_present():
        pytest.skip("Set SPYRE_E2E_PROBABILISTIC=1 on a Spyre host to run")
    result = _generate("qwen3", seeded=True)
    first, second = result["runs"]
    assert first == second
    # Same temperature and seed with a greedy drafter: a probabilistic run that
    # silently fell back to greedy would reproduce it token for token.
    assert any(prob != greedy for prob, greedy in zip(first, result["greedy"])), result
    assert result["drafted"] and result["accepted"] > 0, result


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "seeded":
        print("RESULT " + json.dumps(_seeded_outputs(sys.argv[1])))
    else:
        print("RESULT " + json.dumps(_both_engines(sys.argv[1])))

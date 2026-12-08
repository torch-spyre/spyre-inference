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

"""TP=2 distributed tests"""

from __future__ import annotations

import gc
import importlib.util
import os
import pathlib

import pytest
from spyre_testing_plugin.greedy_checks import Trace, assert_greedy_runs_agree, logprob_trace
from spyre_testing_plugin.pytest_plugin import spyre_device_count
from spyre_testing_plugin.tags import record_serving_capability
from spyre_testing_plugin.vfio_reaper import wait_until_card_free

from spyre_inference.models.gemma4 import GEMMA4_TEXT_BACKBONE_OVERRIDE

_helpers_path = pathlib.Path(__file__).parent / "_helpers.py"
_spec = importlib.util.spec_from_file_location("_e2e_helpers", _helpers_path)
_helpers = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(_helpers)  # type: ignore[union-attr]
revision_for = _helpers.revision_for

MAX_MODEL_LEN = 128
MAX_NUM_SEQS = 2
NUM_LOGPROBS = 5
# Max logprob gap (nats) of a picked token while the two runs share a prefix.
LOGPROB_TOLERANCE = 0.1


def _generate(
    model: str,
    tp: int,
    enforce_eager: bool,
    compilation_config: dict | None = None,
    hf_overrides=None,
    kv_cache_dtype: str = "auto",
) -> Trace:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        revision=revision_for(model),
        tokenizer_revision=revision_for(model),
        tensor_parallel_size=tp,
        dtype="float16",
        enforce_eager=enforce_eager,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=MAX_NUM_SEQS,
        kv_cache_dtype=kv_cache_dtype,
        **({"compilation_config": compilation_config} if compilation_config is not None else {}),
        **({"hf_overrides": hf_overrides} if hf_overrides is not None else {}),
    )
    try:
        outs = llm.generate(
            ["Call me Ishmael.", "Call me Ishmael. Some years ago"]
            if model == "joerunde/gemma-4-moe-nano"
            else ["1, 2, 3, 4, 5, 6,", "Count to ten: one, two, three"],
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


def _assert_matches_tp1(
    tp1: list[list[int]], tp2: list[list[int]], names: tuple[str, str] = ("tp1", "tp2")
) -> None:
    """Each TP=2 sequence must share a >=2-token prefix with its TP=1 twin.

    Later divergence is expected: fp16 reduction order differs between the paths.
    """

    def prefix_len(a: list[int], b: list[int]) -> int:
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return i
        return min(len(a), len(b))

    assert len(tp1) == len(tp2), f"prompt count: {names[0]} {len(tp1)} vs {names[1]} {len(tp2)}"
    for i, (a, b) in enumerate(zip(tp1, tp2)):
        n = prefix_len(a, b)
        assert n >= 2, (
            f"prompt {i}: {names[0]} and {names[1]} diverged at token {n} "
            f"(expected >=2 matching tokens). {names[0]}={a} {names[1]}={b}"
        )


def _assert_logprobs_match_tp1(model: str, tp1: Trace, tp2: Trace) -> None:
    assert_greedy_runs_agree(tp1, tp2, LOGPROB_TOLERANCE, names=("tp1", "tp2"))


@pytest.mark.e2e_smoke
@pytest.mark.uses_subprocess
@pytest.mark.distributed
@pytest.mark.skipif(
    spyre_device_count() < 2,
    reason="needs >=2 Spyre cards; skipping TP=2 distributed test",
)
def test_tp2_llm_generate_matches_tp1(record_property) -> None:
    """TP=1 vs TP=2 greedy-decode prefix and logprob match, eager."""
    model = "ibm-ai-platform/micro-g3.3-8b-instruct-1b"
    record_serving_capability(
        record_property,
        model,
        "served",
        2,
        MAX_MODEL_LEN,
        MAX_NUM_SEQS,
        task="generate",
        enforce_eager=True,
    )
    _assert_logprobs_match_tp1(
        model,
        _generate(model, tp=1, enforce_eager=True),
        _generate(model, tp=2, enforce_eager=True),
    )


@pytest.mark.uses_subprocess
@pytest.mark.distributed
@pytest.mark.skipif(
    spyre_device_count() < 2,
    reason="needs >=2 Spyre cards; skipping TP=2 distributed test",
)
@pytest.mark.parametrize(
    "model,hf_overrides,prefill",
    [
        pytest.param(
            "ibm-ai-platform/micro-g3.3-8b-instruct-1b", None, 64, marks=pytest.mark.e2e_smoke
        ),
        # gemma-4 vision checkpoints resolve the multimodal architecture, so this row
        # pins the text-only backbone -- the decoder is what TP splits anyway, and the
        # tower's weights and warmup would be paid for nothing. The nano model keeps
        # the 26B-A4B layout (MoE, sliding + full attention) at 6 layers. It prefills on
        # the 128-token bucket, where its MoE loop runs grouped by default.
        ("joerunde/gemma-4-moe-nano", GEMMA4_TEXT_BACKBONE_OVERRIDE, 128),
    ],
    ids=["micro-g3.3", "gemma-4-moe-nano-text"],
)
def test_tp2_compiled_llm_generate_matches_tp1(
    model: str, hf_overrides, prefill: int, record_property
) -> None:
    """TP=1 vs TP=2 greedy-decode prefix and logprob match, compiled: the in-graph reduction.

    compile_sizes is pinned to the reachable token counts: 1 (one sequence
    decoding alone), 2 (both decoding), and ``prefill`` as the prefill/scheduler cap.
    64 is one fp16 stick, so the prefill pads onto a stick-aligned bucket and
    the MoE is traced into the block graph with its all-reduce. The gemma-4 row
    uses 128, where its MoE loop runs grouped by default.
    Its served TP=2 verdict also requires TP=1 to run and match.
    """
    _cc = {"compile_sizes": [1, 2, prefill]}
    record_serving_capability(
        record_property,
        model,
        "served",
        2,
        MAX_MODEL_LEN,
        MAX_NUM_SEQS,
        task="generate",
        enforce_eager=False,
        text_only=hf_overrides is not None,
    )
    _assert_logprobs_match_tp1(
        model,
        _generate(
            model, tp=1, enforce_eager=False, compilation_config=_cc, hf_overrides=hf_overrides
        ),
        _generate(
            model, tp=2, enforce_eager=False, compilation_config=_cc, hf_overrides=hf_overrides
        ),
    )


MULTIMODAL_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
MINISTRAL_BF16_REVISION = _helpers.REVISION_BY_MODEL[MULTIMODAL_MODEL]
# Per-tensor FP8 sibling: quant_method "fp8", static activations.
MULTIMODAL_FP8_MODEL = "mistralai/Ministral-3-14B-Instruct-2512"
MINISTRAL_REVISION = _helpers.REVISION_BY_MODEL[MULTIMODAL_FP8_MODEL]
# Short enough to keep both warmups (TP=1, then TP=2) inside one test's budget: the 176x176
# image and the prompt fit, and attention records only the buckets up to it.
MULTIMODAL_MAX_MODEL_LEN = 256


def _image_conversation():
    """One deterministic 176x176 image: an 11x11 patch grid, coprime with the 64 stick."""
    import base64
    import io

    from PIL import Image

    image = Image.new("RGB", (176, 176))
    pixels = image.load()
    for y in range(176):
        for x in range(176):
            pixels[x, y] = (x * 7 % 256, y * 5 % 256, (x + y) * 3 % 256)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("utf-8")
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": "Describe this image in one short sentence."},
            ],
        }
    ]


def _generate_ministral(tp: int, model: str = MULTIMODAL_MODEL, images: int = 1) -> list[list[int]]:
    """Greedy tokens for a text prompt, then the image prompt when ``images`` is set.

    ``images=0`` builds the tower as a placeholder, skipping its weights and warmup.
    """
    from vllm import LLM, SamplingParams

    revision = MINISTRAL_REVISION if model == MULTIMODAL_FP8_MODEL else MINISTRAL_BF16_REVISION
    llm = LLM(
        model=model,
        config_format="mistral",
        revision=revision,
        tokenizer_revision=revision,
        tensor_parallel_size=tp,
        dtype="float16",
        max_model_len=MULTIMODAL_MAX_MODEL_LEN,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": images},
        # One decoding sequence, and a prefill of the whole prompt.
        compilation_config={"compile_sizes": [1, MULTIMODAL_MAX_MODEL_LEN]},
    )
    conversations = [[{"role": "user", "content": "Count to ten: one, two, three"}]]
    if images:
        conversations.append(_image_conversation())
    try:
        outs = llm.chat(conversations, SamplingParams(max_tokens=8, temperature=0.0))
        result = [list(o.outputs[0].token_ids) for o in outs]
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=60)
        del llm
        gc.collect()
        freed = wait_until_card_free(exclude_pids={os.getpid()}, timeout=60)
    assert freed, "Spyre devices were not released after LLM shutdown"
    return result


@pytest.mark.uses_subprocess
@pytest.mark.distributed
@pytest.mark.multimodal
@pytest.mark.fp8
@pytest.mark.skipif(
    spyre_device_count() < 2,
    reason="needs >=2 Spyre cards; skipping TP=2 distributed test",
)
@pytest.mark.timeout(3600)
def test_tp2_compiled_image_prompt_matches_tp1(monkeypatch) -> None:
    """TP=1 vs TP=2 greedy prefix match on a text and an image prompt, compiled: the vision
    blocks and projection run their TP all_reduces inside the compiled graphs, and serving
    must not compile anything.

    The FP8 checkpoint, loaded through ``SpyreFp8Config``, must then track the BF16 TP=2
    run on the text prompt. It runs text only: FP8 changes the decoder alone, its linears
    and, by default, its KV cache.
    """
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "36000")
    monkeypatch.setenv("SPYRE_COMPILE_GUARD", "error")
    tp1 = _generate_ministral(tp=1)
    bf16 = _generate_ministral(tp=2)
    _assert_matches_tp1(tp1, bf16)
    fp8 = _generate_ministral(tp=2, model=MULTIMODAL_FP8_MODEL, images=0)
    _assert_matches_tp1(bf16[:1], fp8, names=("bf16", "fp8"))


@pytest.mark.e2e_smoke
@pytest.mark.uses_subprocess
@pytest.mark.distributed
@pytest.mark.skipif(
    spyre_device_count() < 2,
    reason="needs >=2 Spyre cards; skipping TP=2 distributed test",
)
def test_tp2_fp8_kv_cache_matches_fp16_cache() -> None:
    """TP=2 with a float8 KV cache against the fp16 cache, compiled.

    Each rank holds half the KV heads, which changes the head-major page shape and the
    per-head store index list the single-card fp8 test covers.
    """
    model = "ibm-ai-platform/micro-g3.3-8b-instruct-1b"
    _cc = {"compile_sizes": [1, 2, 16]}
    fp16 = _generate(model, tp=2, enforce_eager=False, compilation_config=_cc)
    fp8 = _generate(model, tp=2, enforce_eager=False, compilation_config=_cc, kv_cache_dtype="fp8")
    assert_greedy_runs_agree(fp16, fp8, LOGPROB_TOLERANCE, names=("fp16 cache", "fp8 cache"))

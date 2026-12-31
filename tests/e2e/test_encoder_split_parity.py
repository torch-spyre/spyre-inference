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

"""A bin-packed step that fits no rectangle runs as several forwards, on the card. Admission
would not form one, so its cap is lifted, with the engine in this process for the patch."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
import vllm.envs as vllm_envs
from spyre_testing_plugin.pytest_plugin import spyre_device_count

from spyre_inference.v1.core.scheduler import TorchSpyreScheduler
from spyre_inference.v1.worker.spyre.model_states import encoder_only
from spyre_inference.v1.worker.spyre_shape_bucketer import (
    _encoder_shape_tables,
    encoder_step_fits,
    encoder_step_parts,
)

GRANITE = "ibm-granite/granite-embedding-30m-english"
GRANITE_REVISION = "9b5b096411652ec1189c68fcfb90d0a82c5b45af"
CLIP = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
MAX_NUM_SEQS = 32
COSINE_MIN = 0.99

TEXT = (
    "Encoder models on the card run a step as one grid of lanes. Each request takes a lane "
    "of its own unless it is short enough to share one, and a step whose requests no grid "
    "holds runs as several forwards, each on a rectangle the engine compiled at startup. "
)


def _cosine(a, b) -> float:
    return F.cosine_similarity(
        torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32), dim=0
    ).item()


def _prompts(tokenizer, count: int, low: int, high: int) -> list[str]:
    """`count` distinct prompts of `low` to `high` tokens, special tokens included."""
    ids = tokenizer(TEXT * 40, add_special_tokens=False)["input_ids"]
    prompts = []
    for i in range(count):
        n = high - 2
        while True:
            prompt = f"{i}. " + tokenizer.decode(ids[i * 5 : i * 5 + n])
            length = len(tokenizer(prompt)["input_ids"])
            if length <= high:
                break
            n -= length - high
        assert low <= length <= high, (i, length)
        prompts.append(prompt)
    return prompts


@pytest.fixture
def split_steps(monkeypatch):
    """Every split the worker makes, with admission no longer avoiding them."""
    monkeypatch.setenv("SPYRE_ENCODER_BINPACK", "1")
    monkeypatch.setenv("SPYRE_ENCODER_OWN_ATTN", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setattr(vllm_envs, "VLLM_ENABLE_V1_MULTIPROCESSING", False, raising=False)
    monkeypatch.setattr(TorchSpyreScheduler, "_packed_admission_cap", lambda self: None)
    splits = []

    def spy(lens, tables):
        spans = encoder_step_parts(lens, tables)
        splits.append((list(lens), spans))
        return spans

    monkeypatch.setattr(encoder_only, "encoder_step_parts", spy)
    return splits


def _unique_graphs() -> int:
    from torch._dynamo.utils import counters

    return counters["stats"]["unique_graphs"]


def test_granite_step_of_five_long_requests_runs_as_two_forwards(split_steps) -> None:
    if spyre_device_count() == 0:
        pytest.skip("Spyre device not available")
    from sentence_transformers import SentenceTransformer
    from vllm import LLM

    st = SentenceTransformer(GRANITE, revision=GRANITE_REVISION, device="cpu")
    # Past half a 512-row lane, so no two share one; five of them still fit 2048 tokens.
    prompts = _prompts(st.tokenizer, 5, 257, 409)
    lens = [len(st.tokenizer(p)["input_ids"]) for p in prompts]
    tables = _encoder_shape_tables(512, 2048, MAX_NUM_SEQS, None, binpack=True)
    assert not encoder_step_fits(lens, tables)
    assert encoder_step_parts(lens, tables) == [(0, 4), (4, 5)]
    refs = st.encode(prompts, normalize_embeddings=True)

    llm = LLM(
        model=GRANITE,
        revision=GRANITE_REVISION,
        tokenizer_revision=GRANITE_REVISION,
        runner="pooling",
        max_model_len=512,
        max_num_seqs=MAX_NUM_SEQS,
        enforce_eager=False,
    )
    graphs = _unique_graphs()
    outputs = llm.embed(prompts)

    assert [s for s in split_steps if len(s[0]) == 5] == [(lens, [(0, 4), (4, 5)])], split_steps
    assert _unique_graphs() == graphs
    for i, out in enumerate(outputs):
        emb = out.outputs.embedding
        assert all(math.isfinite(x) for x in emb), f"request {i}: non-finite embedding"
        sim = _cosine(emb, refs[i])
        assert sim >= COSINE_MIN, f"request {i} ({lens[i]} tokens): cosine {sim:.4f} vs HF"


@pytest.mark.multimodal
def test_clip_step_of_seventeen_texts_runs_as_two_forwards(split_steps) -> None:
    """CLIP reads its rows from the step's embeddings, so each forward gathers its own."""
    if spyre_device_count() == 0:
        pytest.skip("Spyre device not available")
    from transformers import CLIPModel, CLIPTokenizer
    from vllm import LLM

    tokenizer = CLIPTokenizer.from_pretrained(CLIP, revision=CLIP_REVISION)
    # Past half a 128-row lane, so 17 texts need 17 of the rectangle's 16 lanes.
    prompts = _prompts(tokenizer, 17, 65, 77)
    lens = [len(tokenizer(p)["input_ids"]) for p in prompts]
    tables = _encoder_shape_tables(77, 2048, MAX_NUM_SEQS, None, binpack=True)
    assert not encoder_step_fits(lens, tables)
    assert encoder_step_parts(lens, tables) == [(0, 16), (16, 17)]

    model = CLIPModel.from_pretrained(CLIP, revision=CLIP_REVISION, dtype=torch.float32).eval()
    with torch.inference_mode():
        refs = [
            F.normalize(
                model.get_text_features(**tokenizer(p, return_tensors="pt")).pooler_output, dim=-1
            )[0]
            for p in prompts
        ]

    llm = LLM(
        model=CLIP,
        revision=CLIP_REVISION,
        tokenizer_revision=CLIP_REVISION,
        runner="pooling",
        max_model_len=77,
        max_num_seqs=MAX_NUM_SEQS,
        enforce_eager=False,
        limit_mm_per_prompt={"image": 1},
    )
    graphs = _unique_graphs()
    outputs = llm.embed(prompts)

    assert [s for s in split_steps if len(s[0]) == 17] == [(lens, [(0, 16), (16, 17)])], split_steps
    assert _unique_graphs() == graphs
    for i, out in enumerate(outputs):
        emb = out.outputs.embedding
        assert all(math.isfinite(x) for x in emb), f"text {i}: non-finite embedding"
        sim = _cosine(emb, refs[i])
        assert sim >= COSINE_MIN, f"text {i} ({lens[i]} tokens): cosine {sim:.4f} vs HF"

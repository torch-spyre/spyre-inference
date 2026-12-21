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

"""Bin-packed encoder steps on the card vs Hugging Face on CPU: more requests than lanes, so
each request's embedding must not depend on the others sharing its lane."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from spyre_testing_plugin.pytest_plugin import spyre_device_count

from spyre_inference.v1.worker.spyre_shape_bucketer import _encoder_shape_tables, encoder_pack

# CLS (granite) and MEAN (MiniLM, e5, generic pooling on packed steps). granite and MiniLM have
# 32-wide heads padded to 64; e5-large's 16 heads run as two 8-head groups under the block mask.
MODELS = {
    "ibm-granite/granite-embedding-30m-english": "9b5b096411652ec1189c68fcfb90d0a82c5b45af",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "intfloat/multilingual-e5-large": "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
}
MAX_NUM_SEQS = 32

PROMPTS = [
    "Hello world.",
    "The quick brown fox jumps over the lazy dog.",
    "Spyre runs encoder models on a grid of lanes.",
    " ".join(["a request long enough to share its lane with only a few short ones"] * 12),
    "What is the capital of France?",
    " ".join(["bin packing places requests longest first"] * 6),
    "Short.",
    " ".join(["the mask keeps requests in one lane from seeing each other"] * 3),
]
# Each prompt twice, so a step holds more requests than a 512-row or 256-row rectangle has lanes.
REQUESTS = PROMPTS + PROMPTS[::-1]

COSINE_MIN = 0.99
# The same prompt in two places of one packed step: only its position in the grid differs.
DUPLICATE_COSINE_MIN = 0.999


def _cosine(a, b) -> float:
    return F.cosine_similarity(
        torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32), dim=0
    ).item()


@pytest.mark.uses_subprocess
@pytest.mark.parametrize("model", list(MODELS))
def test_bin_packed_embeddings_match_hf(model, monkeypatch, capfd) -> None:
    if spyre_device_count() == 0:
        pytest.skip("Spyre device not available")
    from sentence_transformers import SentenceTransformer
    from vllm import LLM

    revision = MODELS[model]
    st = SentenceTransformer(model, revision=revision, device="cpu")
    refs = st.encode(PROMPTS, normalize_embeddings=True)
    lens = [len(st.tokenizer(p)["input_ids"]) for p in REQUESTS]
    max_model_len = st.max_seq_length if "MiniLM" in model else 512
    # The step this test sends can only run packed: more requests than lanes, yet it packs.
    tables = _encoder_shape_tables(max_model_len, 2048, MAX_NUM_SEQS, None, binpack=True)
    assert tables.packed, tables
    lanes = tables.packed[0][1]
    assert len(REQUESTS) > lanes and sum(lens) <= 2048 and max(lens) <= max_model_len
    assert encoder_pack(lens, tables.packed) is not None

    monkeypatch.setenv("SPYRE_ENCODER_BINPACK", "1")
    monkeypatch.setenv("SPYRE_ENCODER_OWN_ATTN", "1")
    llm = LLM(
        model=model,
        revision=revision,
        tokenizer_revision=revision,
        runner="pooling",
        max_model_len=max_model_len,
        max_num_seqs=MAX_NUM_SEQS,
        enforce_eager=False,
    )
    outputs = llm.embed(REQUESTS)
    assert len(outputs) == len(REQUESTS)
    embeddings = [out.outputs.embedding for out in outputs]

    worst = 1.0
    for i, emb in enumerate(embeddings):
        assert all(math.isfinite(x) for x in emb), f"request {i}: non-finite embedding"
        sim = _cosine(emb, refs[PROMPTS.index(REQUESTS[i])])
        worst = min(worst, sim)
        assert sim >= COSINE_MIN, f"request {i} ({lens[i]} tokens): cosine {sim:.4f} vs HF"
    n = len(PROMPTS)
    for i in range(n):
        sim = _cosine(embeddings[i], embeddings[len(REQUESTS) - 1 - i])
        assert sim >= DUPLICATE_COSINE_MIN, f"prompt {i}: its two copies differ, cosine {sim:.5f}"
    captured = capfd.readouterr()
    with capfd.disabled():
        print(f"{model}: worst cosine vs HF {worst:.5f}")
    assert "did not bin-pack" not in captured.out + captured.err

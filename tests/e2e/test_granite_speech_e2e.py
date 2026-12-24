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

"""Granite Speech 5.0 on the card against transformers on CPU in fp32: the transcripts must
agree up to a word error rate that leaves room for fp16."""

import sys

import numpy as np
import pytest
from spyre_testing_plugin.pytest_plugin import spyre_device_count

MODEL = "ibm-granite/granite-speech-5.0-2b"
REVISION = "cf467f6cc2698739019113bc71739c4663b81d80"
SAMPLE = "multilingual_sample.wav"
SAMPLE_RATE = 16000
# Fits the sample's 252 audio tokens and the reply; a larger one only adds unused budgets.
MAX_MODEL_LEN = 512
MAX_TOKENS = 64
MAX_WER = 0.1
INSTRUCTION = "can you transcribe the speech into a written format?"
# transformers' own processor, torchaudio features, fp32 CPU, greedy; cut by MAX_TOKENS.
UPSTREAM_TRANSCRIPT = (
    "for timothy was a spoiled cat and he allowed no one to interfere everybody waited upon "
    "him moving their chairs even for he was monarch of the hearth dinarzade la nuit suivante "
    "appela sa soeur quand il en fut temps si vous ne dormez pas ma soeur lui dit-elle je vous p"
)


def _audio() -> np.ndarray:
    from huggingface_hub import hf_hub_download
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    # The sample is IEEE float, which the stdlib's wave module cannot read.
    rate, data = wavfile.read(hf_hub_download(MODEL, SAMPLE, revision=REVISION))
    if np.issubdtype(data.dtype, np.integer):
        data = data / -np.iinfo(data.dtype).min
    audio = data.reshape(len(data), -1).mean(axis=1).astype(np.float32)
    if rate != SAMPLE_RATE:
        audio = resample_poly(audio, SAMPLE_RATE, rate).astype(np.float32)
    return audio


def _prompt(tokenizer) -> str:
    chat = [{"role": "user", "content": f"<|audio|>{INSTRUCTION}"}]
    return tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


def _wer(reference: str, hypothesis: str) -> float:
    ref, hyp = reference.lower().split(), hypothesis.lower().split()
    dist = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        prev, dist[0] = dist[0], i
        for j, h in enumerate(hyp, start=1):
            prev, dist[j] = dist[j], min(dist[j] + 1, dist[j - 1] + 1, prev + (r != h))
    return dist[-1] / max(len(ref), 1)


@pytest.fixture(scope="module")
def reference() -> tuple[np.ndarray, str, str]:
    import torch
    from transformers import AutoTokenizer, GraniteSpeechForConditionalGeneration
    from transformers.models.granite_speech.processing_granite_speech import (
        GraniteSpeechProcessor,
    )

    from spyre_inference.models.granite_speech import SpyreGraniteSpeechFeatureExtractor

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    processor = GraniteSpeechProcessor(
        SpyreGraniteSpeechFeatureExtractor.from_pretrained(MODEL, revision=REVISION), tokenizer
    )
    audio, prompt = _audio(), _prompt(tokenizer)
    model = GraniteSpeechForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32
    ).eval()
    inputs = processor(prompt, torch.from_numpy(audio), return_tensors="pt")
    inputs.pop("audio_embed_sizes", None)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_TOKENS, do_sample=False)
    text = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    del model
    return audio, prompt, text


@pytest.mark.granite_speech_e2e
@pytest.mark.multimodal
def test_reference_matches_upstream(reference):
    """The torchaudio-free features transcribe exactly as upstream's do."""
    assert reference[2].strip() == UPSTREAM_TRANSCRIPT


@pytest.mark.granite_speech_e2e
@pytest.mark.multimodal
@pytest.mark.uses_subprocess
@pytest.mark.parametrize(
    "enforce_eager,tp",
    [
        pytest.param(True, 1, id="eager"),
        pytest.param(False, 1, id="compiled"),
        pytest.param(True, 2, id="eager-tp2", marks=pytest.mark.distributed),
    ],
)
def test_transcript_matches_transformers(monkeypatch, reference, enforce_eager, tp):
    # Not `spyre_available()`: it opens the card here, which the engine's worker then cannot.
    if spyre_device_count() < tp:
        pytest.skip(f"needs {tp} Spyre card(s)")
    from vllm import LLM, SamplingParams

    # Building the encoder and decoder graphs exceeds the default timeout.
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "36000")
    audio, prompt, want = reference
    llm = LLM(
        model=MODEL,
        revision=REVISION,
        tokenizer_revision=REVISION,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=1,
        tensor_parallel_size=tp,
        enforce_eager=enforce_eager,
        limit_mm_per_prompt={"audio": 1},
    )
    (output,) = llm.generate(
        {"prompt": prompt, "multi_modal_data": {"audio": (audio, SAMPLE_RATE)}},
        SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0),
    )
    got = output.outputs[0].text
    assert got.strip(), "empty transcript"
    assert _wer(want, got) <= MAX_WER, f"transformers: {want!r}\nSpyre:        {got!r}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

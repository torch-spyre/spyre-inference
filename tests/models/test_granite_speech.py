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

"""Granite Speech's Spyre modules against upstream's single-item result, on the host, at a toy
size: items pad to 24 frames with a 2-frame halo, as the real model pads to 600 with 7."""

import copy
import io
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

granite_speech = pytest.importorskip("vllm.model_executor.models.granite_speech")

pytestmark = pytest.mark.granite_speech

CONTEXT, WINDOW, DOWNSAMPLE, KERNEL = 8, 6, 2, 5
HIDDEN, HEADS, DIM_HEAD, INPUT_DIM, VOCAB, LM_HIDDEN = 32, 2, 16, 10, 7, 24


def _encoder_config() -> SimpleNamespace:
    return SimpleNamespace(
        context_size=CONTEXT,
        conv_expansion_factor=2,
        conv_kernel_size=KERNEL,
        dim_head=DIM_HEAD,
        feedforward_mult=2,
        hidden_dim=HIDDEN,
        input_dim=INPUT_DIM,
        max_pos_emb=16,
        num_heads=HEADS,
        num_layers=2,
        output_dim=VOCAB,
    )


def _config() -> SimpleNamespace:
    from transformers import Blip2QFormerConfig

    return SimpleNamespace(
        encoder_config=_encoder_config(),
        projector_config=Blip2QFormerConfig(
            hidden_size=HIDDEN,
            num_attention_heads=HEADS,
            intermediate_size=2 * HIDDEN,
            num_hidden_layers=2,
            encoder_hidden_size=HIDDEN,
            attention_probs_dropout_prob=0.0,
            hidden_dropout_prob=0.0,
        ),
        downsample_rate=DOWNSAMPLE,
        window_size=WINDOW,
        text_config=SimpleNamespace(hidden_size=LM_HIDDEN),
    )


class _PlainFeedForward(nn.Module):
    """Upstream's feed-forward with plain linears: its parallel ones need a TP group."""

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        inner = config.hidden_dim * config.feedforward_mult
        self.pre_norm = nn.LayerNorm(config.hidden_dim)
        self.up_proj = nn.Linear(config.hidden_dim, inner)
        self.down_proj = nn.Linear(inner, config.hidden_dim)

    def forward(self, x):
        return self.down_proj(F.silu(self.up_proj(self.pre_norm(x))))


def _randomize(module: nn.Module, seed: int) -> nn.Module:
    gen = torch.Generator().manual_seed(seed)
    for name, p in module.named_parameters():
        noise = torch.randn(p.shape, generator=gen) * 0.2
        p.data.copy_(1 + noise if "norm" in name.lower() and name.endswith("weight") else noise)
    for m in module.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.running_mean.copy_(torch.randn(m.num_features, generator=gen) * 0.1)
            m.running_var.copy_(torch.rand(m.num_features, generator=gen) + 0.5)
    return module.eval()


def _attention_dists() -> torch.Tensor:
    seq = torch.arange(CONTEXT)
    return torch.clamp(seq.view(-1, 1) - seq.view(1, -1), -CONTEXT, CONTEXT) + 16


def _upstream(monkeypatch):
    monkeypatch.setattr(granite_speech, "GraniteSpeechConformerFeedForward", _PlainFeedForward)
    cfg = _config()
    enc = nn.Module()
    enc.input_linear = nn.Linear(INPUT_DIM, HIDDEN)
    enc.layers = nn.ModuleList(
        granite_speech.GraniteSpeechConformerBlock(cfg.encoder_config) for _ in range(2)
    )
    enc.out = nn.Linear(HIDDEN, VOCAB)
    enc.out_mid = nn.Linear(VOCAB, HIDDEN)
    enc.num_layers = 2
    enc.attention_dists = _attention_dists()
    proj = granite_speech.GraniteSpeechEncoderProjector(cfg, cache_config=None)
    return cfg, _randomize(enc, 0), _randomize(proj, 1)


def _reference(enc: nn.Module, proj: nn.Module, features: torch.Tensor) -> torch.Tensor:
    """Upstream's encoder (``GraniteSpeechCTCEncoder.forward``) and projector on one item."""
    with torch.no_grad():
        x = enc.input_linear(features[None])
        for idx, layer in enumerate(enc.layers, start=1):
            x = layer(x, attention_dists=enc.attention_dists)
            if idx == enc.num_layers // 2:
                x = x + enc.out_mid(enc.out(x).softmax(dim=-1))
        return proj(x)[0]


def _spyre_model(cfg, enc, proj):
    from spyre_inference.models.granite_speech import (
        SpyreGraniteSpeechForConditionalGeneration as Spyre,
    )

    model = Spyre.__new__(Spyre)
    nn.Module.__init__(model)
    model.config = cfg
    model.encoder = copy.deepcopy(enc)
    model.projector = copy.deepcopy(proj)
    model._init_spyre_audio()
    model.process_weights_after_loading()
    return model.eval()


def _items(lengths: list[int]) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(3)
    return [torch.randn(n, INPUT_DIM, generator=gen) for n in lengths]


def _embed_sizes(lengths: list[int]) -> torch.Tensor:
    return torch.tensor([math.ceil(n / WINDOW) * (WINDOW // DOWNSAMPLE) for n in lengths])


def test_attention_matches_upstream_on_padded_blocks():
    """A partial last block and an all-padding block."""
    from spyre_inference.models._vision_encoder import MASK_MIN
    from spyre_inference.models.granite_speech import SpyreConformerAttention

    frames, padded = 13, 3 * CONTEXT
    upstream = _randomize(granite_speech.GraniteSpeechConformerAttention(_encoder_config()), 4)
    spyre = copy.deepcopy(upstream)
    spyre.__class__ = SpyreConformerAttention
    spyre.finish_loading(_attention_dists())
    x = torch.randn(frames, HIDDEN)
    mask = torch.full((padded,), MASK_MIN)
    mask[:frames] = 0.0
    with torch.no_grad():
        want = upstream(x[None], attention_dists=_attention_dists())[0]
        got = spyre(F.pad(x, (0, 0, 0, padded - frames)), mask.view(-1, 1, 1, CONTEXT))
    torch.testing.assert_close(got[:frames], want, rtol=1e-5, atol=1e-5)


def test_conv_module_matches_upstream_and_ignores_padding():
    """The padding frames hold garbage, which the halo must not read."""
    from spyre_inference.models.granite_speech import SpyreConformerConvModule

    frames, padded = 11, 16
    upstream = _randomize(granite_speech.GraniteSpeechConformerConvModule(_encoder_config()), 5)
    spyre = copy.deepcopy(upstream)
    spyre.__class__ = SpyreConformerConvModule
    spyre.finish_loading()
    x = torch.randn(frames, HIDDEN)
    garbage = torch.cat([x, 100 * torch.randn(padded - frames, HIDDEN)])
    valid = (torch.arange(padded) < frames).unsqueeze(-1)
    with torch.no_grad():
        want = upstream(x[None])[0]
        got = spyre(garbage, valid)
    torch.testing.assert_close(got[:frames], want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("spyre_layout", [False, True], ids=["plain", "spyre_transposed"])
def test_ctc_padding_leaves_the_branch_unchanged(spyre_layout):
    from spyre_inference.models.granite_speech import pad_ctc
    from spyre_inference.multimodal.utils import STICK

    out, out_mid = _randomize(nn.Linear(HIDDEN, VOCAB), 6), _randomize(nn.Linear(VOCAB, HIDDEN), 7)
    given = copy.deepcopy(out), copy.deepcopy(out_mid)
    if spyre_layout:
        # As the Spyre linear method stores them: [in, out + padding].
        for layer, padding in zip(given, (3, 0), strict=True):
            w = F.pad(layer.weight.detach(), (0, 0, 0, padding))
            layer.weight = nn.Parameter(w.t().contiguous(), requires_grad=False)
            layer.spyre_row_padding = padding
    padded_out, padded_mid = pad_ctc(*given)
    assert padded_out.out_features == padded_mid.in_features == STICK
    x = torch.randn(5, HIDDEN)
    with torch.no_grad():
        torch.testing.assert_close(
            padded_mid(padded_out(x).softmax(dim=-1)), out_mid(out(x).softmax(dim=-1))
        )


def test_packed_items_match_upstream_one_at_a_time(monkeypatch):
    """Three items and a budget's padding tail through layout, blocks, projector and unpadding."""
    from spyre_inference.models._vision_encoder import MASK_MIN

    cfg, enc, proj = _upstream(monkeypatch)
    model = _spyre_model(cfg, enc, proj)
    lengths = [13, 22, 24]  # 22 + the 2-frame halo fills 24 exactly; 24 needs a second unit
    items = _items(lengths)
    mm_kwargs = {"input_features": items, "audio_embed_sizes": _embed_sizes(lengths)}

    tokens = model.vision_item_tokens(mm_kwargs)
    assert tokens == [12, 12, 24]
    values = {k: v.float() for k, v in model.vision_inputs(mm_kwargs).items()}
    tail = model.vision_patch_multiple
    values = {
        "input_features": F.pad(values["input_features"], (0, 0, 0, tail)),
        "frame_mask": F.pad(values["frame_mask"], (0, 0, 0, tail), value=MASK_MIN),
        "key_mask": F.pad(values["key_mask"], (0, 0, 0, tail), value=MASK_MIN),
    }
    with torch.no_grad():
        x, block_kwargs = model.vision_embed(values)
        for block in model.vision_blocks():
            x = model.vision_call_block(block, x, block_kwargs)
        out = model.vision_project(x, [])
    dest: list[torch.Tensor | None] = [None] * len(items)
    model.postprocess_encoder_output(
        {"default": out}, [0, 1, 2], tokens, dest, batch_mm_kwargs=mm_kwargs
    )

    # The host buffers are fp16, so the reference reads the same rounded features.
    for item, got in zip(items, dest, strict=True):
        want = _reference(enc, proj, item.half().float())
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_embed_multimodal_in_fp16_follows_upstream(monkeypatch):
    """The mixin's eager entry point, in the dtype the card runs."""
    cfg, enc, proj = _upstream(monkeypatch)
    model = _spyre_model(cfg, enc, proj).half()
    lengths = [13, 30]
    items = _items(lengths)
    with torch.no_grad():
        got = model.embed_multimodal(input_features=items, audio_embed_sizes=_embed_sizes(lengths))
    for item, rows in zip(items, got, strict=True):
        want = _reference(enc, proj, item)
        assert rows.shape == want.shape
        assert F.cosine_similarity(rows.float(), want, dim=-1).min() > 0.999


def test_select_items_keeps_features_and_sizes_together(monkeypatch):
    cfg, enc, proj = _upstream(monkeypatch)
    model = _spyre_model(cfg, enc, proj)
    lengths = [13, 22, 24]
    items = _items(lengths)
    picked = model.select_encoder_cudagraph_items(
        {"input_features": items, "audio_embed_sizes": _embed_sizes(lengths)}, [2, 0]
    )
    assert [f.shape[0] for f in picked["input_features"]] == [24, 13]
    assert picked["audio_embed_sizes"].tolist() == [12, 9]


def test_budget_range_covers_the_largest_item_once_padded(monkeypatch):
    cfg, enc, proj = _upstream(monkeypatch)
    model = _spyre_model(cfg, enc, proj)
    model.max_tokens_per_item = 50
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=40))
    # 40 tokens are 80 frames; with the halo they pad to 96, 48 tokens.
    assert model.get_encoder_cudagraph_budget_range(vllm_config) == (12, 48)


def test_load_weights_drops_the_bpe_ctc_head(monkeypatch):
    """``out_llm.safetensors`` holds bare ``weight`` and ``bias``, which no module owns."""
    from spyre_inference.models.granite_speech import (
        SpyreGraniteSpeechForConditionalGeneration as Spyre,
    )

    monkeypatch.setattr(
        granite_speech.GraniteSpeechForConditionalGeneration,
        "load_weights",
        lambda self, weights: {name for name, _ in weights},
    )
    t = torch.zeros(1)
    loaded = Spyre.__new__(Spyre).load_weights(
        [("weight", t), ("bias", t), ("encoder.input_linear.weight", t)]
    )
    assert loaded == {"encoder.input_linear.weight"}


def _feature_extractor():
    from spyre_inference.models.granite_speech import SpyreGraniteSpeechFeatureExtractor

    return SpyreGraniteSpeechFeatureExtractor()


@pytest.mark.parametrize("samples", [1600, 16000 * 3 + 77, 16000 * 12 + 160])
def test_features_give_the_frames_the_placeholders_count(samples, tmp_path):
    """The unpadding relies on ``audio_embed_sizes`` matching the encoder's frames, and streaming
    transcription on ``get_num_audio_tokens`` counting the same, without torchaudio."""
    from spyre_inference.models.granite_speech import (
        SpyreGraniteSpeechForConditionalGeneration as Spyre,
    )

    fe = _feature_extractor()
    audio = np.random.default_rng(0).uniform(-0.5, 0.5, samples).astype(np.float32)
    out = fe(audio)
    frames = out["input_features"].shape[1]
    assert out["input_features"].shape[2] == 160
    assert out["audio_embed_sizes"] == [math.ceil(frames / 15) * 3]
    fe.save_pretrained(tmp_path)
    model_config = SimpleNamespace(model=tmp_path, revision=None)
    stt_config = SimpleNamespace(sample_rate=16000)
    tokens = Spyre.get_num_audio_tokens(samples / 16000, stt_config, model_config)  # ty: ignore[invalid-argument-type]
    assert tokens == out["audio_embed_sizes"][0]


def test_http_audio_decodes():
    """``input_audio`` and ``audio_url`` need a decoder in the runtime dependencies."""
    from scipy.io import wavfile
    from vllm.multimodal.media.audio import AudioMediaIO

    want = 0.5 * np.sin(np.linspace(0, 100, 16000)).astype(np.float32)
    wav = io.BytesIO()
    wavfile.write(wav, 16000, want)  # IEEE float, like the checkpoint's own sample
    audio, rate = AudioMediaIO().load_bytes(wav.getvalue())
    assert rate == 16000
    np.testing.assert_allclose(audio, want, atol=1e-6)


def test_transcription_resamples_without_pyav():
    """``/v1/audio/*`` resamples a 44.1 kHz upload with the model's method, not PyAV."""
    from scipy.io import wavfile
    from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing

    from spyre_inference.models.granite_speech import (
        SpyreGraniteSpeechForConditionalGeneration as Spyre,
    )

    wav = io.BytesIO()
    wavfile.write(wav, 44100, 0.5 * np.sin(np.linspace(0, 300, 44100)).astype(np.float32))
    serving = SimpleNamespace(
        asr_config=Spyre.get_speech_to_text_config(None, "transcribe"),  # ty: ignore[invalid-argument-type]
        max_audio_decode_duration_s=None,
        max_audio_decode_bytes=None,
    )
    chunks, duration = SpeechToTextBaseServing._decode_and_chunk_speech(serving, wav.getvalue())  # ty: ignore[invalid-argument-type]
    assert duration == pytest.approx(1.0)
    assert sum(len(c) for c in chunks) == 16000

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

"""Granite Speech with its Conformer encoder and Q-Former projector on Spyre, through
``SpyreVisionEncoderMixin`` with ``audio`` as the modality; a patch is one encoder frame.

Each item is padded on the host to a multiple of ``lcm(context_size, window_size)`` frames, so
packed items keep upstream's attention blocks and projector windows, and the conv halo reads zeros.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.audio_utils import mel_filter_bank
from transformers.feature_extraction_sequence_utils import SequenceFeatureExtractor
from transformers.feature_extraction_utils import BatchFeature
from transformers.models.granite_speech.feature_extraction_granite_speech import (
    GraniteSpeechFeatureExtractor,
)
from transformers.models.granite_speech.processing_granite_speech import GraniteSpeechProcessor
from vllm.config import SpeechToTextConfig
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.models import granite_speech
from vllm.model_executor.models.utils import StageMissingLayer
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import MultiModalDataParser

from spyre_inference.custom_ops.layer_norm import SpyreLayerNorm
from spyre_inference.custom_ops.utils import convert
from spyre_inference.models._vision_encoder import (
    MASK_MIN,
    SpyreVisionEncoderMixin,
    VisionBuffer,
    unbind_items,
)
from spyre_inference.models.blip2 import use_spyre_qformer_attention
from spyre_inference.multimodal.utils import STICK, align_up, linear_weight

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig


class MelSpectrogram(nn.Module):
    """torchaudio's ``MelSpectrogram`` at its defaults, from ``torch.stft``."""

    window: torch.Tensor
    fb: torch.Tensor

    def __init__(
        self, sample_rate: int, n_fft: int, win_length: int, hop_length: int, n_mels: int
    ) -> None:
        super().__init__()
        self.n_fft, self.win_length, self.hop_length = n_fft, win_length, hop_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        fb = mel_filter_bank(n_fft // 2 + 1, n_mels, 0.0, sample_rate / 2, sample_rate)
        self.register_buffer("fb", torch.from_numpy(fb).float(), persistent=False)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = spec.abs().pow(2)
        return torch.matmul(power.transpose(-1, -2), self.fb).transpose(-1, -2)


class SpyreGraniteSpeechFeatureExtractor(GraniteSpeechFeatureExtractor):
    """transformers' feature extractor without torchaudio, kept out of spyre-inference."""

    def __init__(
        self,
        sampling_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        projector_window_size: int = 15,
        projector_downsample_rate: int = 5,
        padding_value: float = 0.0,
        **kwargs: Any,
    ) -> None:
        feature_size = kwargs.pop("feature_size", None)
        if feature_size is None:
            feature_size = n_mels
        SequenceFeatureExtractor.__init__(
            self,
            feature_size=feature_size,
            sampling_rate=sampling_rate,
            padding_value=padding_value,
            **kwargs,
        )
        self.sampling_rate = sampling_rate
        self.melspec_kwargs = {
            "sample_rate": sampling_rate,
            "n_fft": n_fft,
            "win_length": win_length,
            "hop_length": hop_length,
            "n_mels": n_mels,
        }
        self.mel_filters = MelSpectrogram(**self.melspec_kwargs)
        self.projector_window_size = projector_window_size
        self.projector_downsample_rate = projector_downsample_rate

    def __call__(self, audios: Any, device: str | None = "cpu") -> BatchFeature:
        batched_audio, audio_lengths = self._get_audios_and_audio_lengths(audios)
        input_features = self._extract_mel_spectrograms(batched_audio, device=device)
        audio_embed_sizes = self._get_num_audio_features(audio_lengths)
        mask = torch.arange(max(audio_embed_sizes)).view(1, -1) < torch.tensor(
            audio_embed_sizes
        ).view(-1, 1)
        return BatchFeature(
            data={
                "input_features": input_features,
                "audio_embed_sizes": audio_embed_sizes,
                "input_features_mask": mask,
            }
        )

    def _extract_mel_spectrograms(self, audio: torch.Tensor, device: str | None = "cpu"):
        melspec = self.mel_filters
        if device is not None:
            melspec = melspec.to(device)
            audio = audio.to(device)
        bsz = audio.shape[0]
        with torch.no_grad():
            mel = melspec(audio.float())
            logmel = mel.transpose(-1, -2).clip_(min=1e-10).log10_()
            mx = logmel.amax(dim=(-2, -1), keepdim=True)
            logmel = torch.maximum(logmel, mx - 8.0).div_(4).add_(1)
            if logmel.shape[1] % 2 == 1:
                logmel = logmel[:, :-1]
            # Two mel frames per encoder frame.
            return logmel.reshape(bsz, -1, 2 * logmel.shape[-1])


def _feature_extractor(model_config: ModelConfig) -> SpyreGraniteSpeechFeatureExtractor:
    return _cached_feature_extractor(str(model_config.model), model_config.revision or "main")


@functools.lru_cache
def _cached_feature_extractor(model: str, revision: str) -> SpyreGraniteSpeechFeatureExtractor:
    return SpyreGraniteSpeechFeatureExtractor.from_pretrained(model, revision=revision)


class SpyreGraniteSpeechProcessingInfo(granite_speech.GraniteSpeechProcessingInfo):
    """Upstream's, with the torchaudio-free feature extractor and scipy resampling."""

    def get_hf_processor(self, **kwargs: object) -> GraniteSpeechProcessor:
        # kwargs would only override construction (mel settings, fixed by the checkpoint);
        # call_hf_processor still hands mm_processor_kwargs to the processor's __call__.
        processor = self.__dict__.get("_spyre_processor")
        if processor is None:
            model_config = self.ctx.model_config
            feature_extractor = _feature_extractor(model_config)
            tokenizer = self.get_tokenizer()
            processor = GraniteSpeechProcessor(
                feature_extractor,
                tokenizer,
                chat_template=getattr(tokenizer, "chat_template", None),
            )
            self.__dict__["_spyre_processor"] = processor
        return processor

    def get_data_parser(self) -> MultiModalDataParser:
        feature_extractor = self.get_hf_processor().audio_processor
        return MultiModalDataParser(
            target_sr=feature_extractor.melspec_kwargs["sample_rate"],
            expected_hidden_size=self._get_expected_hidden_size(),
            audio_resample_method="scipy",
        )


class SpyreConformerAttention(granite_speech.GraniteSpeechConformerAttention):
    """Block attention over ``[frames, D]``; ``key_mask`` is ``MASK_MIN`` at padding keys."""

    rel_pos_t: torch.Tensor

    def finish_loading(self, attention_dists: torch.Tensor) -> None:
        table = self.rel_pos_emb.weight.detach()[attention_dists]
        self.register_buffer("rel_pos_t", table.transpose(1, 2).contiguous(), persistent=False)
        del self.rel_pos_emb

    def forward(self, hidden_states: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:  # ty: ignore[invalid-method-override]
        x = self.pre_norm(hidden_states)
        frames, ctx, heads, dim = x.shape[0], self.context_size, self.num_heads, self.dim_head
        blocks = frames // ctx

        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(blocks, ctx, heads, dim).transpose(1, 2).contiguous()

        q = split_heads(self.to_q(x))
        k, v = (split_heads(t) for t in self.to_kv(x).chunk(2, dim=-1))
        # pos[n, h, i, j] = q[n, h, i] . table[i, j]: one matmul per query position i.
        q_by_pos = q.permute(2, 0, 1, 3).reshape(ctx, blocks * heads, dim)
        pos = torch.bmm(q_by_pos, self.rel_pos_t).view(ctx, blocks, heads, ctx)
        scores = (torch.matmul(q, k.transpose(-1, -2)) + pos.permute(1, 2, 0, 3)) * self.scale
        out = torch.matmul((scores + key_mask).softmax(dim=-1), v)
        return self.to_out(out.transpose(1, 2).reshape(frames, heads * dim))


def _linear_from_conv1x1(conv: nn.Conv1d) -> nn.Linear:
    linear = nn.Linear(conv.in_channels, conv.out_channels, bias=conv.bias is not None)
    linear.weight = nn.Parameter(conv.weight.detach().squeeze(-1).contiguous(), requires_grad=False)
    if conv.bias is not None:
        linear.bias = nn.Parameter(conv.bias.detach().clone(), requires_grad=False)
    return linear


class SpyreConformerConvModule(granite_speech.GraniteSpeechConformerConvModule):
    """The depthwise conv is shifted multiply-adds: torch-spyre's depthwise conv takes no padding,
    and with explicit padding failed dbo-opt at 2048 channels, kernel 15 and a fused bias."""

    up: nn.Linear
    down: nn.Linear
    dw_taps: nn.Parameter
    dw_bias: nn.Parameter

    def finish_loading(self) -> None:
        dw, bn = self.depth_conv.conv, self.batch_norm
        if dw.kernel_size[0] % 2 == 0:
            raise NotImplementedError("Granite Speech on Spyre needs an odd conv kernel")
        dtype = dw.weight.dtype
        mean, var = cast(torch.Tensor, bn.running_mean), cast(torch.Tensor, bn.running_var)
        scale = bn.weight.detach().float() * torch.rsqrt(var.float() + bn.eps)
        weight = dw.weight.detach().float() * scale[:, None, None]
        bias = bn.bias.detach().float() - mean.float() * scale
        self.dw_taps = nn.Parameter(weight[:, 0].t().contiguous().to(dtype), requires_grad=False)
        self.dw_bias = nn.Parameter(bias.to(dtype), requires_grad=False)
        self.up = _linear_from_conv1x1(self.up_conv)
        self.down = _linear_from_conv1x1(self.down_conv)
        del self.up_conv, self.down_conv, self.depth_conv, self.batch_norm, self.glu, self.silu

    def forward(self, hidden_states: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:  # ty: ignore[invalid-method-override]
        a, b = self.up(self.norm(hidden_states)).chunk(2, dim=-1)
        h = torch.where(valid, a * torch.sigmoid(b), 0.0)
        frames, taps = h.shape[0], self.dw_taps
        h = F.pad(h, (0, 0, taps.shape[0] // 2, taps.shape[0] // 2))
        out = h[:frames] * taps[0] + self.dw_bias
        for k in range(1, taps.shape[0]):
            out = out + h[k : k + frames] * taps[k]
        return self.down(F.silu(out))


class SpyreConformerBlock(granite_speech.GraniteSpeechConformerBlock):
    """Leaves padding frames at zero; the middle block also runs the CTC branch."""

    _spyre_ctc: tuple[nn.Module, nn.Module] | None = None

    def forward(  # ty: ignore[invalid-method-override]
        self, hidden_states: torch.Tensor, valid: torch.Tensor, key_mask: torch.Tensor
    ) -> torch.Tensor:
        x = 0.5 * self.ff1(hidden_states) + hidden_states
        x = self.attn(x, key_mask) + x
        x = self.conv(x, valid) + x
        x = 0.5 * self.ff2(x) + x
        x = self.post_norm(x)
        if self._spyre_ctc is not None:
            out, out_mid = self._spyre_ctc
            x = x + out_mid(out(x).softmax(dim=-1))
        return torch.where(valid, x, 0.0)


def pad_ctc(out: nn.Module, out_mid: nn.Module) -> tuple[nn.Linear, nn.Linear]:
    """Pad the CTC vocabulary to a stick multiple; the padded logits get ``MASK_MIN``."""
    w, mid_w = linear_weight(out), linear_weight(out_mid)
    b, mid_b = (cast(torch.Tensor, t).detach() for t in (out.bias, out_mid.bias))
    vocab, hidden = w.shape
    pad = align_up(vocab, STICK) - vocab
    new_out = nn.Linear(hidden, vocab + pad)
    new_out.weight = nn.Parameter(F.pad(w, (0, 0, 0, pad)), requires_grad=False)
    new_out.bias = nn.Parameter(F.pad(b, (0, pad), value=MASK_MIN), requires_grad=False)
    new_mid = nn.Linear(vocab + pad, mid_w.shape[0])
    new_mid.weight = nn.Parameter(F.pad(mid_w, (0, pad)), requires_grad=False)
    new_mid.bias = nn.Parameter(mid_b.clone(), requires_grad=False)
    return new_out, new_mid


def replicate_ctc(encoder: nn.Module) -> None:
    """Upstream shards ``out`` without gathering it, so at TP > 1 its softmax normalizes each
    rank's slice of the vocabulary alone."""
    for name in ("out", "out_mid"):
        layer = cast(ColumnParallelLinear | RowParallelLinear, getattr(encoder, name))
        replicated = ReplicatedLinear(
            layer.input_size,
            layer.output_size,
            bias=layer.bias is not None,
            quant_config=layer.quant_config,
            prefix=layer.prefix,
        )
        setattr(encoder, name, replicated)


def use_spyre_layer_norms(root: nn.Module) -> None:
    for module in list(root.modules()):
        for name, child in list(module.named_children()):
            if type(child) is nn.LayerNorm:
                norm = SpyreLayerNorm(
                    child.normalized_shape,
                    eps=child.eps,
                    elementwise_affine=child.elementwise_affine,
                    bias=child.bias is not None,
                )
                norm.weight, norm.bias = child.weight, child.bias
                setattr(module, name, norm)


def use_spyre_encoder(encoder: nn.Module) -> None:
    """The Spyre classes add no parameters until ``finish_loading``, so the checkpoint maps."""
    for block in cast(list[granite_speech.GraniteSpeechConformerBlock], encoder.layers):
        block.__class__ = SpyreConformerBlock
        block.attn.__class__ = SpyreConformerAttention
        block.conv.__class__ = SpyreConformerConvModule
    use_spyre_layer_norms(encoder)


@MULTIMODAL_REGISTRY.register_processor(
    granite_speech.GraniteSpeechMultiModalProcessor,
    info=SpyreGraniteSpeechProcessingInfo,
    dummy_inputs=granite_speech.GraniteSpeechDummyInputsBuilder,
)
class SpyreGraniteSpeechForConditionalGeneration(
    SpyreVisionEncoderMixin, granite_speech.GraniteSpeechForConditionalGeneration
):
    vision_modalities = ("audio",)
    vision_pixels_key = "input_features"
    _mask_pick: torch.Tensor

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if vllm_config.parallel_config.tensor_parallel_size > 1 and not isinstance(
            self.encoder, StageMissingLayer
        ):
            replicate_ctc(self.encoder)
        self._init_spyre_audio()

    def _init_spyre_audio(self) -> None:
        """Separate from ``__init__`` so tests can run it without a full ``VllmConfig``."""
        cfg = self.config
        enc = cfg.encoder_config
        if cfg.window_size % cfg.downsample_rate:
            raise NotImplementedError(
                f"Granite Speech on Spyre needs window_size ({cfg.window_size}) to be a "
                f"multiple of downsample_rate ({cfg.downsample_rate})"
            )
        self._context = enc.context_size
        self._window = cfg.window_size
        self._input_dim = enc.input_dim
        self._feature_width = align_up(enc.input_dim, STICK)
        self._halo = enc.conv_kernel_size // 2
        self.patches_per_token = cfg.downsample_rate
        self.out_hidden_size = cfg.text_config.hidden_size
        self.vision_buffers = {
            "input_features": VisionBuffer(self._feature_width),
            "frame_mask": VisionBuffer(STICK, pad=MASK_MIN),
            "key_mask": VisionBuffer(self._context, pad=MASK_MIN),
        }
        pick = torch.zeros(STICK, 1)
        pick[0] = 1.0
        self.register_buffer("_mask_pick", pick, persistent=False)
        if not isinstance(self.encoder, StageMissingLayer):
            use_spyre_encoder(self.encoder)
        if not isinstance(self.projector, StageMissingLayer):
            use_spyre_qformer_attention(self.projector)
            use_spyre_layer_norms(self.projector)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Skips ``out_llm.safetensors``' bare keys, a CTC head text generation never reads."""
        return super().load_weights((name, w) for name, w in weights if "." in name)

    def process_weights_after_loading(self) -> None:
        if isinstance(self.encoder, StageMissingLayer):
            return
        encoder = self.encoder
        linear = encoder.input_linear
        width = self._feature_width
        linear.weight = nn.Parameter(
            F.pad(linear.weight.detach(), (0, width - linear.in_features)), requires_grad=False
        )
        linear.in_features = width
        blocks = cast(list[SpyreConformerBlock], encoder.layers)
        for block in blocks:
            cast(SpyreConformerAttention, block.attn).finish_loading(encoder.attention_dists)
            cast(SpyreConformerConvModule, block.conv).finish_loading()
        encoder.out, encoder.out_mid = pad_ctc(encoder.out, encoder.out_mid)
        blocks[encoder.num_layers // 2 - 1]._spyre_ctc = (encoder.out, encoder.out_mid)

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: ModelConfig, task_type: str
    ) -> SpeechToTextConfig:
        """Without a method the decoder resamples with PyAV, which we don't ship."""
        return SpeechToTextConfig(audio_resample_method="scipy")

    @classmethod
    def get_num_audio_tokens(
        cls,
        audio_duration_s: float,
        stt_config: SpeechToTextConfig,
        model_config: ModelConfig,
    ) -> int | None:
        """Upstream's builds transformers' processor, which needs torchaudio."""
        samples = audio_duration_s * stt_config.sample_rate
        return _feature_extractor(model_config)._get_num_audio_features([samples])[0]  # ty: ignore[invalid-argument-type]

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        return "audio"

    def get_max_frames_per_video(self) -> int:
        return 1

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        items = unbind_items(mm_kwargs["input_features"])
        sizes = self._embed_sizes(mm_kwargs)
        return {
            **mm_kwargs,
            "input_features": [items[i] for i in indices],
            "audio_embed_sizes": torch.tensor([sizes[i] for i in indices]),
        }

    def get_encoder_cudagraph_budget_range(self, vllm_config: VllmConfig) -> tuple[int, int]:
        """The largest item counts its padding frames, which the processor does not."""
        tokens = min(self.max_tokens_per_item, vllm_config.model_config.max_model_len)
        largest = self._padded_frames(tokens * self.patches_per_token) // self.patches_per_token
        return self.vision_patch_multiple // self.patches_per_token, largest

    # Each item pads at its own end.
    @property
    def vision_pad_groups(self) -> int:
        return 1

    @property
    def vision_patch_multiple(self) -> int:
        return math.lcm(self._context, self._window)

    def vision_item_tokens(self, mm_kwargs: dict[str, Any]) -> list[int]:
        return [
            self._padded_frames(f.shape[0]) // self.patches_per_token
            for f in self._features(mm_kwargs)
        ]

    def vision_inputs(self, mm_kwargs: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Masks are 0 at an item's frames and ``MASK_MIN`` at its padding."""
        width, ctx = self._feature_width, self._context
        features, frame_masks, key_masks = [], [], []
        for f in self._features(mm_kwargs):
            frames = f.shape[0]
            padded = self._padded_frames(frames)
            item = torch.zeros(padded, width, dtype=torch.float16)
            item[:frames, : self._input_dim] = f
            mask = torch.full((padded,), MASK_MIN, dtype=torch.float16)
            mask[:frames] = 0.0
            features.append(item)
            frame_masks.append(mask[:, None].expand(padded, STICK))
            key_masks.append(mask.view(-1, 1, ctx).expand(-1, ctx, ctx).reshape(padded, ctx))
        return {
            "input_features": torch.cat(features),
            "frame_mask": torch.cat(frame_masks),
            "key_mask": torch.cat(key_masks),
        }

    def vision_embed(self, values: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, Any]]:
        # The card cannot restickify a key from merged [P, ...] storage (200 * block + i), so the
        # host lays the key mask out per block; slicing frame_mask splits the stick, hence matmul.
        frame_mask = values["frame_mask"]
        ctx = self._context
        x = self.encoder.input_linear(values["input_features"])
        return x, {
            "valid": torch.matmul(frame_mask, self._mask_pick.to(frame_mask.dtype)) == 0,
            "key_mask": values["key_mask"].view(-1, 1, ctx, ctx),
        }

    def vision_blocks(self) -> nn.ModuleList:
        return self.encoder.layers

    def vision_project(self, x: torch.Tensor, taps: list[torch.Tensor]) -> torch.Tensor:
        """The query is expanded per window: the Spyre Q-Former attention does not broadcast it."""
        projector = self.projector
        windows = x.view(-1, self._window, x.shape[-1])
        query = projector.query.expand(windows.shape[0], -1, -1).contiguous()
        out = projector.qformer(query_embeds=query, encoder_hidden_states=windows)
        return projector.linear(out.reshape(-1, out.shape[-1]))

    def postprocess_encoder_output(
        self,
        outputs: dict[str, torch.Tensor],
        indices: list[int],
        per_item_out_tokens: list[int],
        dest: dict[int, torch.Tensor] | list[torch.Tensor | None],
        clone: bool = False,
        batch_mm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Each item's first ``audio_embed_sizes`` tokens, the ones the prompt holds."""
        assert batch_mm_kwargs is not None
        sizes = self._embed_sizes(batch_mm_kwargs)
        start = 0
        for position, idx in enumerate(indices):
            rows = outputs["default"][start : start + sizes[position]]
            dest[idx] = rows.clone() if clone else rows
            start += per_item_out_tokens[idx]

    def _padded_frames(self, frames: int) -> int:
        return align_up(frames + self._halo, self.vision_patch_multiple)

    def _features(self, mm_kwargs: dict[str, Any]) -> list[torch.Tensor]:
        value = mm_kwargs.get("input_features")
        if value is None:
            return []
        return [convert(f, device="cpu").reshape(-1, self._input_dim) for f in unbind_items(value)]

    @staticmethod
    def _embed_sizes(mm_kwargs: dict[str, Any]) -> list[int]:
        sizes: torch.Tensor | Sequence[Any] = mm_kwargs["audio_embed_sizes"]
        if isinstance(sizes, torch.Tensor):
            return [int(s) for s in sizes.flatten().tolist()]
        return [int(s) for s in sizes]

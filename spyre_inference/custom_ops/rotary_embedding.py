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

"""Spyre OOT replacement for RotaryEmbedding.

Applies neox RoPE on Spyre via a 2x2 rotation-matrix formulation (ported from
foundation-model-stack). The rotation cache is device-resident; ``forward_oot`` gathers
this pass's per-token slice with ``index_select`` and applies it with ``_rotate_neox_2x2``,
both directly in the enclosing compile graph (the transformer block, by default).

The cache must be materialized on-device *before* compile: building it inside the traced
forward (host chunk/stack/view then device transfer) segfaults libsenlib during warmup.
``_apply`` primes it when the module moves to Spyre, ahead of ``torch.compile``.

The cache is flattened to 2D and placed rows-outermost (see ``place_row_gathered``).

A head whose half is not stick-aligned (head_size=64) uses ``_rotate_neox_split_free``
instead: the 2x2 form views each head as two halves, which cannot restickify when a
half is narrower than a stick.

Neox partial rotary (``rotary_dim < head_size``: GLM-4.x, MiniMax-M3, Qwen3-Next) takes
the split-free form too, over whole heads: the rotation acts on the first
``rotary_dim`` dims and the cache is cos 1, sin 0 past them, so no slice of a head is
needed.

M-RoPE (``MRotaryEmbedding``) gathers the same cache once per position axis and keeps,
per frequency, the axis its sections assign, so it reuses either form unchanged.

Only neox-style rotary is supported; interleaved (GPT-J style) configs raise
``NotImplementedError``.
"""

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.rotary_embedding.base import (
    RotaryEmbedding,
    RotaryEmbeddingBase,
)
from vllm.model_executor.layers.rotary_embedding.gemma4_rope import (
    Gemma4RotaryEmbedding,
)
from vllm.model_executor.layers.rotary_embedding.llama3_rope import (
    Llama3RotaryEmbedding,
)
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import (
    YaRNScalingRotaryEmbedding,
)

from .utils import place_row_gathered

# One Spyre stick of fp16 elements.
_STICK = 64

logger = init_logger(__name__)


def _rotate_neox_2x2(
    x: torch.Tensor,
    rot: torch.Tensor,
    head_size: int,
) -> torch.Tensor:
    """Apply full neox RoPE via per-token 2x2 rotation matrices.

    ``x`` is [T, H*head_size] or [T, H, head_size]; ``rot`` is [T, 2, 2, head_size // 2].
    The inner dim head_size // 2 is stick-aligned (a head whose half isn't takes
    ``_rotate_neox_split_free``), so the split-half pairing is a pure view.
    Returns the rotated tensor with ``x``'s shape.
    """
    num_tokens = x.shape[0]
    inner = head_size // 2
    x_pairs = x.view(num_tokens, -1, 2, inner)
    out = (rot.unsqueeze(1) * x_pairs.unsqueeze(-3)).sum(dim=-2)
    return out.flatten(-2).view(x.shape)


def _rotate_half_matrix(
    head_size: int, dtype: torch.dtype, rotary_dim: int | None = None
) -> torch.Tensor:
    """``x @ R == cat(-x[half:], x[:half])``, neox ``rotate_half`` as a signed permutation.

    With ``rotary_dim < head_size`` it rotates the first ``rotary_dim`` dims and maps the
    rest to zero.
    """
    half = (head_size if rotary_dim is None else rotary_dim) // 2
    idx = torch.arange(half)
    r = torch.zeros(head_size, head_size, dtype=dtype)
    r[idx + half, idx] = -1.0
    r[idx, idx + half] = 1.0
    return r


def _rotate_neox_split_free(
    x: torch.Tensor,
    cos_sin: torch.Tensor,
    rotate_half: torch.Tensor,
    head_size: int,
) -> torch.Tensor:
    """Neox RoPE as ``x * cos + rotate_half(x) * sin``, viewing only whole heads.

    ``x`` is [T, H*head_size] or [T, H, head_size]; ``cos_sin`` is [T, 2, head_size],
    cos 1 and sin 0 past a partial rotary's ``rotary_dim``.
    """
    num_tokens = x.shape[0]
    heads = x.view(num_tokens, -1, head_size)
    cos, sin = cos_sin[:, 0].unsqueeze(1), cos_sin[:, 1].unsqueeze(1)
    rotated = (heads.reshape(-1, head_size) @ rotate_half).view(heads.shape)
    return (heads * cos + rotated * sin).view(x.shape)


class _SpyreRotaryMixin:
    """Spyre RoPE wiring shared by the OOT rotary classes.

    Runs the 2x2 (or, for a sub-stick half or a partial rotary, split-free) rotation on
    Spyre for supported configs; unsupported configs raise ``NotImplementedError`` at
    construction. The rotation cache is derived lazily on CPU from the base
    ``cos_sin_cache`` (inheriting all rope-scaling variants), and ``_apply`` places a copy
    on the device when the module moves there.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Only neox rotary has a Spyre kernel; gptj/interleaved rotary is rejected here
        # rather than run on CPU.
        if not self.is_neox_style:
            raise NotImplementedError(
                "SpyreRoPE supports only neox-style rotary; got is_neox_style="
                f"{self.is_neox_style}, rotary_dim={self.rotary_dim}, "
                f"head_size={self.head_size}."
            )
        self._partial = self.rotary_dim != self.head_size
        # A model may request its cache at a wider dtype than it runs in.
        # For example gpt-oss models ask for fp32.
        vllm_config = get_current_vllm_config_or_none()
        model_config = vllm_config.model_config if vllm_config is not None else None
        if model_config is not None and self.cos_sin_cache.dtype != model_config.dtype:
            self.cos_sin_cache = self.cos_sin_cache.to(model_config.dtype)
        self._padded_inner = self.rotary_dim // 2
        self._rotation_cache: torch.Tensor | None = None
        self._device_rotation_cache: torch.Tensor | None = None
        # Set only for the split-free path: a partial rotary, or a sub-stick half head.
        self._rotate_half = (
            _rotate_half_matrix(self.head_size, self.cos_sin_cache.dtype, self.rotary_dim)
            if self._partial or self._padded_inner % _STICK != 0
            else None
        )

    def _apply(self, fn, recurse=True):
        # Skip super()._apply: cos_sin_cache is intentionally CPU-pinned and this module
        # holds no other movable tensor, so there is nothing to relocate. We instead prime
        # the device rotation cache here (before torch.compile traces forward_oot).
        self._device_rotation_cache = place_row_gathered(
            self._get_device_rotation_cache(), fn, "RoPE rotation cache"
        )
        if self._rotate_half is not None:
            self._rotate_half = fn(self._rotate_half)
        return self

    def _get_rotation_cache(self) -> torch.Tensor:
        """Lazily build the CPU 2x2 rotation cache [max_pos, 2, 2, _padded_inner] from
        cos_sin_cache ([[cos, -sin], [sin, cos]]), zero-padding the inner dim up to
        _padded_inner when a padded head injected a narrower original-frequency cache."""
        if self._rotation_cache is None:
            # Derive inner from the cache actually present, not rotary_dim: when a
            # head is padded (e.g. head_size=96 -> 128), fix_padded_rope injects the
            # original narrower cos_sin_cache so the real frequencies survive; the
            # trailing dims are then zero-padded to _padded_inner. For a full rotary that
            # is harmless: the head padding puts zeros in x exactly there. A partial
            # rotary pairs dims at its padded rotary_dim, not the original one, so the
            # rotation would be wrong; platform.py already refuses to pad such a model's
            # head_dim (reduced_rotary_dim_reason).
            inner = self.cos_sin_cache.shape[-1] // 2
            if self._partial and inner != self._padded_inner:
                raise NotImplementedError(
                    "SpyreRoPE does not support a partial rotary with a padded head_dim: "
                    f"the injected cache holds {2 * inner} rotary dims, the padded rope "
                    f"rotates {self.rotary_dim}."
                )
            cos, sin = self.cos_sin_cache.chunk(2, dim=-1)
            cache = torch.stack([cos, -sin, sin, cos], dim=1).view(
                self.cos_sin_cache.shape[0], 2, 2, inner
            )
            if self._padded_inner != inner:
                cache = torch.nn.functional.pad(cache, (0, self._padded_inner - inner))
            self._rotation_cache = cache
        return self._rotation_cache

    def _get_device_rotation_cache(self) -> torch.Tensor:
        """Device-resident rotation cache, flattened to 2D ``[max_pos, 4 * padded]`` so
        it can be stickified with the position axis outermost, and gathered on-device via
        ``index_select`` (single-row gather has a kernel since torch-spyre#3418). The
        split-free path stores ``[cos | cos | sin | sin]`` instead, ``[head_size]`` wide
        each half: a partial rotary appends cos 1 and sin 0 past ``rotary_dim``."""
        if self._device_rotation_cache is None:
            rot = self._get_rotation_cache()
            if self._rotate_half is not None:
                cos, sin = rot[:, 0, 0], rot[:, 1, 0]
                rest = self.head_size - self.rotary_dim
                ones, zeros = torch.ones_like(cos[:, :1]), torch.zeros_like(sin[:, :1])
                self._device_rotation_cache = torch.cat(
                    [cos, cos, ones.expand(-1, rest), sin, sin, zeros.expand(-1, rest)], dim=-1
                )
            else:
                self._device_rotation_cache = rot.flatten(1)
        return self._device_rotation_cache

    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Cache was primed in _apply before compile, so only the index_select is traced.
        rows = self._get_device_rotation_cache().index_select(0, positions.flatten())
        return self._rotate(rows, query, key)

    def _rotate(
        self, rows: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Rotate by ``rows``, one row of the device cache per token."""
        rotate_half = self._rotate_half
        if rotate_half is not None:
            cos_sin = rows.view(-1, 2, self.head_size)
            out_query = _rotate_neox_split_free(query, cos_sin, rotate_half, self.head_size)
            out_key = (
                _rotate_neox_split_free(key, cos_sin, rotate_half, self.head_size)
                if key is not None
                else None
            )
            return out_query, out_key
        rot = rows.view(-1, 2, 2, self._padded_inner)
        out_query = _rotate_neox_2x2(query, rot, self.head_size)
        out_key = _rotate_neox_2x2(key, rot, self.head_size) if key is not None else None
        return out_query, out_key


def mrope_frequency_axes(
    num_freqs: int, mrope_section: list[int], interleaved: bool
) -> torch.Tensor:
    """The position axis (0 T, 1 H, 2 W) each rotary frequency takes, as upstream's
    ``MRotaryEmbedding.forward_native`` picks it.

    Chunked sections give the first ``mrope_section[0]`` frequencies to T, the next
    ``mrope_section[1]`` to H and the rest to W; interleaved ones cycle T H W while H and
    W last, then T.
    """
    freq = torch.arange(num_freqs)
    if interleaved:
        axes = torch.zeros_like(freq)
        axes[(freq % 3 == 1) & (freq < 3 * mrope_section[1])] = 1
        axes[(freq % 3 == 2) & (freq < 3 * mrope_section[2])] = 2
        return axes
    return (freq >= mrope_section[0]).long() + (freq >= mrope_section[0] + mrope_section[1]).long()


@RotaryEmbeddingBase.register_oot(name="RotaryEmbedding")
class SpyreRotaryEmbedding(_SpyreRotaryMixin, RotaryEmbedding):
    """OOT RotaryEmbedding that applies the rotation on Spyre."""

    pass


@RotaryEmbeddingBase.register_oot(name="Llama3RotaryEmbedding")
class SpyreLlama3RotaryEmbedding(_SpyreRotaryMixin, Llama3RotaryEmbedding):
    """OOT Llama3RotaryEmbedding that applies the rotation on Spyre."""

    pass


@RotaryEmbeddingBase.register_oot(name="YaRNScalingRotaryEmbedding")
class SpyreYaRNScalingRotaryEmbedding(_SpyreRotaryMixin, YaRNScalingRotaryEmbedding):
    """OOT YaRNScalingRotaryEmbedding that applies the rotation on Spyre."""

    pass


@RotaryEmbeddingBase.register_oot(name="MRotaryEmbedding")
class SpyreMRotaryEmbedding(_SpyreRotaryMixin, MRotaryEmbedding):
    """OOT MRotaryEmbedding (M-RoPE: Qwen2-VL to Qwen4) that applies the rotation on Spyre.

    ``[3, T]`` positions gather a row of the same device cache per axis; constant 0/1
    column masks then keep, per frequency, the axis upstream takes it from, and the
    rotation is the plain one. A partial rotary's identity columns are equal on every
    axis. 1-D (text-only) positions take the plain path.
    """

    _axis_masks: torch.Tensor | None = None

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        # Without sections upstream takes only 1-D positions, which need no masks.
        if self.mrope_section:
            self._axis_masks = fn(self._get_axis_masks())
        return self

    def _get_axis_masks(self) -> torch.Tensor:
        """``[3, cache width]``: 1 where a column of the device cache takes that axis."""
        if self._axis_masks is None:
            assert self.mrope_section, "M-RoPE positions need mrope_section."
            axes = mrope_frequency_axes(
                self._padded_inner, self.mrope_section, self.mrope_interleaved
            )
            if self._rotate_half is not None:
                # [cos | cos | identity] per half; the identity columns take any axis.
                rest = torch.zeros(self.head_size - 2 * len(axes), dtype=axes.dtype)
                half = torch.cat([axes, axes, rest])
                columns = torch.cat([half, half])
            else:
                # The 2x2 cache is [[cos, -sin], [sin, cos]] flattened: four frequency runs.
                columns = axes.repeat(4)
            dtype = self._get_device_rotation_cache().dtype
            self._axis_masks = torch.stack([columns == axis for axis in range(3)]).to(dtype)
        return self._axis_masks

    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert offsets is None, "Spyre M-RoPE does not take position offsets."
        if positions.ndim == 1:
            return super().forward_oot(positions, query, key)
        cache = self._get_device_rotation_cache()
        masks = self._get_axis_masks()
        # One gather per position row: at decode token counts a row fills only part of a
        # stick, and a gather by the flattened [3 * T] positions does not lower. A row reads
        # correctly once T fills whole sticks only with the rows outermost, which is how
        # model_wrapper.mrope_positions_to_spyre uploads them.
        mixed = sum(cache.index_select(0, positions[axis]) * masks[axis] for axis in range(3))
        return self._rotate(mixed, query, key)


@RotaryEmbeddingBase.register_oot(name="Gemma4RotaryEmbedding")
class SpyreGemma4RotaryEmbedding(_SpyreRotaryMixin, Gemma4RotaryEmbedding):
    """OOT Gemma4RotaryEmbedding (proportional RoPE) that applies the rotation on Spyre.

    ``partial_rotary_factor < 1`` but ``rotary_dim == head_size`` with the non-rotated
    frequencies identity-padded, so the neox full-rotary path applies unchanged.
    """

    pass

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

"""Fold a float8 KV cache's per-layer scales into the attention projections.

The kernels take the scales as Python floats (a [1] tensor fails torch-spyre's pointwise
layout pass), so each distinct pair compiles its own graphs; folded layers share one pair.
"""

import math
from collections import Counter
from collections.abc import Callable, Iterator
from functools import partial
from typing import Any, cast

import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear

from spyre_inference.custom_ops.linear import SpyreTransposedWeightMethod
from spyre_inference.custom_ops.utils import convert
from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionImpl

logger = init_logger(__name__)

_FP16 = torch.finfo(torch.float16)


def qkv_fold_factors(
    q_size: int, k_size: int, v_size: int, k_scale: float, v_scale: float, *, stores_kv: bool
) -> torch.Tensor:
    """Per-channel factors for a fused [q | k | v] shard; a KV-sharing layer scales only Q."""
    k_factor, v_factor = (1.0 / k_scale, 1.0 / v_scale) if stores_kv else (1.0, 1.0)
    return torch.cat(
        [
            torch.full((q_size,), k_scale),
            torch.full((k_size,), k_factor),
            torch.full((v_size,), v_factor),
        ]
    )


class _Skip(Exception):
    pass


def _out_features(layer: nn.Module) -> int | None:
    weight = getattr(layer, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.dtype == torch.float8_e4m3fn:
        return weight.shape[-1]
    method = getattr(layer, "quant_method", None)
    if isinstance(method, SpyreTransposedWeightMethod):
        return getattr(layer, method.WEIGHT_T_ATTR).shape[-1]
    return None


def _scaled(t: torch.Tensor, factors: torch.Tensor | float) -> torch.Tensor:
    # Always a copy: ``t`` may be a broadcast view, which cannot be written.
    host = t.detach().to("cpu", torch.float32, copy=True)
    if isinstance(factors, torch.Tensor):
        host[..., : factors.numel()] *= factors
        return host
    return host * factors


def _check(label: str, values: torch.Tensor, *, is_scale: bool) -> None:
    peak = values.abs().max().item()
    if not math.isfinite(peak) or peak > _FP16.max:
        raise _Skip(f"{label} would overflow fp16")
    # A quantization scale below fp16's normal range keeps only a few bits.
    if is_scale and ((values != 0) & (values.abs() < _FP16.tiny)).any():
        raise _Skip(f"{label} would fall below fp16's normal range")


def _write_in_place(t: torch.Tensor, host: torch.Tensor) -> None:
    # In place, so a tensor already streamed to Spyre keeps its device layout.
    t.data.copy_(host.to(t.dtype))


def _write_param(owner: nn.Module, name: str, host: torch.Tensor) -> None:
    old = getattr(owner, name)
    new = convert(host.to(old.dtype), device=old.device)
    setattr(owner, name, Parameter(new, requires_grad=False))


def _linear_updates(
    layer: nn.Module,
    factors: torch.Tensor | float,
    label: str,
    input_factor: float | None = None,
) -> list[Callable[[], None]]:
    updates = []
    weight = getattr(layer, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.dtype == torch.float8_e4m3fn:
        n_out = weight.shape[-1]
        weight_scale = cast(torch.Tensor, layer.weight_scale)
        scale = weight_scale.detach().cpu().float().reshape(1, -1).expand(1, n_out)
        scale = _scaled(scale, factors)
        _check(f"{label}.weight_scale", scale, is_scale=True)
        updates.append(partial(_write_param, layer, "weight_scale", scale))
        input_scale = getattr(layer, "input_scale", None)
        # A static input_scale follows its folded input, so the quantized activation is unchanged.
        if input_factor is not None and input_scale is not None:
            static = _scaled(input_scale, input_factor)
            _check(f"{label}.input_scale", static, is_scale=True)
            updates.append(partial(_write_param, layer, "input_scale", static))
    else:
        method = cast(SpyreTransposedWeightMethod, layer.quant_method)
        weight_t = getattr(layer, method.WEIGHT_T_ATTR)
        scaled = _scaled(weight_t, factors)
        _check(f"{label}.weight", scaled, is_scale=False)
        updates.append(partial(_write_in_place, weight_t, scaled))
    bias = getattr(layer, "bias", None)
    if isinstance(factors, torch.Tensor) and isinstance(bias, torch.Tensor):
        scaled = _scaled(bias, factors)
        _check(f"{label}.bias", scaled, is_scale=False)
        updates.append(partial(_write_in_place, bias, scaled))
    return updates


def _norm_update(norm: nn.Module, factor: float, label: str) -> Callable[[], None]:
    weight = cast(torch.Tensor, norm.weight)
    scaled = _scaled(weight, factor)
    _check(f"{label}.weight", scaled, is_scale=False)
    return partial(_write_in_place, weight, scaled)


def _qk_norms(attn_module: nn.Module, stores_kv: bool) -> tuple[nn.Module | None, nn.Module | None]:
    norms = {name: child for name, child in attn_module.named_children() if "norm" in name.lower()}
    q_norm, k_norm = norms.pop("q_norm", None), norms.pop("k_norm", None)
    if norms:
        raise _Skip(f"{next(iter(norms))} cannot carry the factor")
    for norm in (q_norm, k_norm):
        # GemmaRMSNorm scales by (1 + w) and is not an RMSNorm; an L2 norm has no weight.
        if norm is not None and (
            not isinstance(norm, RMSNorm) or not getattr(norm, "has_weight", False)
        ):
            raise _Skip(f"{type(norm).__name__} cannot carry the factor")
    if stores_kv and (q_norm is None) != (k_norm is None):
        raise _Skip("only one of q_norm and k_norm")
    return q_norm, k_norm


def _attention_modules(model: nn.Module) -> Iterator[tuple[str, nn.Module, Attention]]:
    for name, module in model.named_modules():
        attn = getattr(module, "attn", None)
        if isinstance(attn, Attention) and isinstance(attn.impl, SpyreAttentionImpl):
            yield name, module, attn


def _qkv_sizes(qkv: QKVParallelLinear) -> tuple[int, int, int]:
    return (
        qkv.num_heads * qkv.head_size,
        qkv.num_kv_heads * qkv.head_size,
        qkv.num_kv_heads * qkv.v_head_size,
    )


def _layer_updates(
    module: nn.Module, k_scale: float, v_scale: float, stores_kv: bool
) -> list[Callable[[], None]]:
    qkv, o_proj = getattr(module, "qkv_proj", None), getattr(module, "o_proj", None)
    if not isinstance(qkv, QKVParallelLinear) or o_proj is None:
        raise _Skip("no fused qkv_proj and o_proj")
    n_out = _out_features(qkv)
    if n_out is None or _out_features(o_proj) is None:
        raise _Skip("an unsupported linear method")
    # Row padding past the shard is not part of [q | k | v].
    sizes = _qkv_sizes(qkv)
    if n_out - getattr(qkv, "spyre_row_padding", 0) != sum(sizes):
        raise _Skip("a qkv_proj wider than q + k + v")
    q_norm, k_norm = _qk_norms(module, stores_kv)
    updates = []
    if q_norm is None:
        factors = qkv_fold_factors(*sizes, k_scale, v_scale, stores_kv=stores_kv)
        updates += _linear_updates(qkv, factors, "qkv_proj")
    else:
        # The norms undo any row scaling of Q and K, so they carry it; V has no norm.
        updates.append(_norm_update(q_norm, k_scale, "q_norm"))
        if stores_kv:
            assert k_norm is not None
            updates.append(_norm_update(k_norm, 1.0 / k_scale, "k_norm"))
            factors = qkv_fold_factors(*sizes, 1.0, v_scale, stores_kv=True)
            updates += _linear_updates(qkv, factors, "qkv_proj")
    # P·V now yields attn_out / v_scale; o_proj multiplies it back.
    updates += _linear_updates(o_proj, v_scale, "o_proj", input_factor=1.0 / v_scale)
    return updates


def reference_scales(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """For k and v, the power of two nearest the geometric mean of the layers' scales."""

    # Not 1.0: folding a whole calibrated scale pushes FP8 weight scales below fp16 normal.

    def nearest_pow2(scales: list[float]) -> float:
        return 2.0 ** round(sum(math.log2(s) for s in scales) / len(scales))

    return nearest_pow2([k for k, _ in pairs]), nearest_pow2([v for _, v in pairs])


def fold_kv_scales(
    model: nn.Module, static_forward_context: dict[str, Any]
) -> dict[str, tuple[float, float]]:
    """Fold each float8-cache layer it can to a shared (k, v); call once per weight load."""
    layers = []
    for name, module, attn in _attention_modules(model):
        if not attn.impl.kv_cache_fp8:
            continue
        target_name = getattr(attn, "kv_sharing_target_layer_name", None)
        source = static_forward_context[target_name] if target_name else attn
        k_scale = float(getattr(source, "_k_scale_float", 1.0))
        v_scale = float(getattr(source, "_v_scale_float", 1.0))
        layers.append((name, module, attn, target_name is None, k_scale, v_scale))
    if not layers:
        return {}
    if not all(k > 0 and v > 0 for *_, k, v in layers):
        logger.warning("fp8 KV cache has a non-positive scale; its scales are not folded.")
        return {}
    reference = reference_scales([(k, v) for *_, k, v in layers])
    folded = {}
    skipped: Counter[str] = Counter()
    example: dict[str, str] = {}
    for name, module, attn, stores_kv, k_scale, v_scale in layers:
        k_ratio, v_ratio = k_scale / reference[0], v_scale / reference[1]
        if (k_ratio, v_ratio) != (1.0, 1.0):
            try:
                updates = _layer_updates(module, k_ratio, v_ratio, stores_kv)
            except _Skip as reason:
                skipped[str(reason)] += 1
                example.setdefault(str(reason), name)
                continue
            for update in updates:
                update()
        folded[attn.layer_name] = reference
    for reason, count in skipped.items():
        logger.warning(
            "fp8 KV cache scales of %d attention layers (e.g. %s) not folded: %s. They "
            "keep their scales as graph constants.",
            count,
            example[reason],
            reason,
        )
    return folded

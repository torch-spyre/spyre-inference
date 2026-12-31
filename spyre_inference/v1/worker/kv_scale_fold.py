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


_LEDGER = "_spyre_kv_fold"


def _fingerprint(stored: torch.Tensor) -> torch.Tensor:
    # Column sums keep a large weight's record small; a reload rewrites every scaled column.
    return stored.reshape(-1, stored.shape[-1]).sum(0) if stored.dim() > 1 else stored.clone()


def _applied(owner: nn.Module, name: str, host: torch.Tensor) -> torch.Tensor | float:
    """The factor ``host`` holds: the last fold's, or 1.0 once a reload has rewritten it."""
    record = getattr(owner, _LEDGER, {}).get(name)
    if record is None or not torch.equal(_fingerprint(host), record[1]):
        return 1.0
    return record[0]


def refresh_fold_fingerprints(model: nn.Module) -> None:
    """Re-record folded tensors' fingerprints once they are on Spyre, which keeps fp16 as
    DLFloat16, so the move after the fold can shift a value by one ULP."""
    for module in model.modules():
        ledger = module.__dict__.get(_LEDGER, {})
        for name, (factors, _) in ledger.items():
            host = getattr(module, name).detach().to("cpu", torch.float32)
            ledger[name] = (factors, _fingerprint(host))


def _check(label: str, values: torch.Tensor, *, is_scale: bool) -> None:
    peak = values.abs().max().item()
    if not math.isfinite(peak) or peak > _FP16.max:
        raise _Skip(f"{label} would overflow fp16")
    # A quantization scale below fp16's normal range keeps only a few bits.
    if is_scale and ((values != 0) & (values.abs() < _FP16.tiny)).any():
        raise _Skip(f"{label} would fall below fp16's normal range")


def _tensor_update(
    owner: nn.Module,
    name: str,
    factors: torch.Tensor | float,
    label: str,
    *,
    is_scale: bool,
    replace: bool = False,
    width: int | None = None,
) -> Callable[[], None] | None:
    """Scale ``owner.name`` so it holds ``factors`` in all, whatever an earlier fold left.

    ``replace`` swaps in a new Parameter, so a [1] scale can grow to ``width`` channels;
    otherwise the write is in place, so a tensor already on Spyre keeps its device layout.
    """
    t = getattr(owner, name)
    # Always a copy: ``t`` may be a broadcast view, which cannot be written.
    host = t.detach().to("cpu", torch.float32, copy=True)
    ratio = factors / _applied(owner, name, host)
    if isinstance(ratio, torch.Tensor):
        if bool((ratio == 1).all()):
            return None
        if width is not None and host.numel() == 1:
            host = host.reshape(1, 1).expand(1, width).clone()
        host[..., : ratio.numel()] *= ratio
    else:
        if ratio == 1.0:
            return None
        host *= ratio
    _check(f"{label}.{name}", host, is_scale=is_scale)
    stored = host.to(t.dtype)

    def update() -> None:
        if replace:
            setattr(owner, name, Parameter(convert(stored, device=t.device), requires_grad=False))
        else:
            t.data.copy_(stored)
        # Spyre keeps fp16 as DLFloat16, so the fingerprint must come from the read-back tensor.
        written = getattr(owner, name).detach().to("cpu", torch.float32)
        owner.__dict__.setdefault(_LEDGER, {})[name] = (factors, _fingerprint(written))

    return update


def _linear_updates(
    layer: nn.Module,
    factors: torch.Tensor | float,
    label: str,
    input_factor: float | None = None,
) -> list[Callable[[], None]]:
    updates = []
    weight = getattr(layer, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.dtype == torch.float8_e4m3fn:
        updates.append(
            _tensor_update(
                layer,
                "weight_scale",
                factors,
                label,
                is_scale=True,
                replace=True,
                width=weight.shape[-1],
            )
        )
        # A static input_scale follows its folded input, so the quantized activation is unchanged.
        if input_factor is not None and getattr(layer, "input_scale", None) is not None:
            updates.append(
                _tensor_update(
                    layer, "input_scale", input_factor, label, is_scale=True, replace=True
                )
            )
    else:
        method = cast(SpyreTransposedWeightMethod, layer.quant_method)
        updates.append(_tensor_update(layer, method.WEIGHT_T_ATTR, factors, label, is_scale=False))
    if isinstance(factors, torch.Tensor) and isinstance(getattr(layer, "bias", None), torch.Tensor):
        updates.append(_tensor_update(layer, "bias", factors, label, is_scale=False))
    return [u for u in updates if u is not None]


def _norm_update(norm: nn.Module, factor: float, label: str) -> list[Callable[[], None]]:
    update = _tensor_update(norm, "weight", factor, label, is_scale=False)
    return [] if update is None else [update]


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
        updates += _norm_update(q_norm, k_scale, "q_norm")
        if stores_kv:
            assert k_norm is not None
            updates += _norm_update(k_norm, 1.0 / k_scale, "k_norm")
            factors = qkv_fold_factors(*sizes, 1.0, v_scale, stores_kv=True)
            updates += _linear_updates(qkv, factors, "qkv_proj")
    # P·V now yields attn_out / v_scale; o_proj multiplies it back.
    updates += _linear_updates(o_proj, v_scale, "o_proj", input_factor=1.0 / v_scale)
    return updates


def _unfold_updates(module: nn.Module, stores_kv: bool) -> list[Callable[[], None]]:
    """Undo an earlier fold in tensors a reload left alone, so the layer runs at its own scales."""
    try:
        return _layer_updates(module, 1.0, 1.0, stores_kv)
    except _Skip:
        return []


def reference_scales(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """For k and v, the power of two nearest the geometric mean of the layers' scales."""

    # Not 1.0: folding a whole calibrated scale pushes FP8 weight scales below fp16 normal.

    def nearest_pow2(scales: list[float]) -> float:
        return 2.0 ** round(sum(math.log2(s) for s in scales) / len(scales))

    return nearest_pow2([k for k, _ in pairs]), nearest_pow2([v for _, v in pairs])


def fold_kv_scales(
    model: nn.Module, static_forward_context: dict[str, Any]
) -> dict[str, tuple[float, float]]:
    """Fold each float8-cache layer it can to a shared (k, v); run after every weight load.

    Each folded tensor records the factor it holds, so running again (after a full or
    partial reload) scales a tensor only by what changed and never folds it twice.
    """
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
    # Fixed at the first load: a reload then refolds only the layers whose tensors or
    # scales it changed, and folded layers keep their constants.
    reference = model.__dict__.setdefault(
        "_spyre_kv_fold_reference", reference_scales([(k, v) for *_, k, v in layers])
    )
    folded = {}
    skipped: Counter[str] = Counter()
    example: dict[str, str] = {}
    for name, module, attn, stores_kv, k_scale, v_scale in layers:
        k_ratio, v_ratio = k_scale / reference[0], v_scale / reference[1]
        try:
            updates = _layer_updates(module, k_ratio, v_ratio, stores_kv)
            folds = True
        except _Skip as reason:
            # At the reference there is nothing to fold, so the layer runs there anyway.
            folds = (k_ratio, v_ratio) == (1.0, 1.0)
            if not folds:
                skipped[str(reason)] += 1
                example.setdefault(str(reason), name)
            updates = _unfold_updates(module, stores_kv)
        for update in updates:
            update()
        if folds:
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

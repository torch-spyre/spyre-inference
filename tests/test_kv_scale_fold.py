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

"""Folding the fp8 KV cache scales into the projections leaves attention unchanged."""

import pytest
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear

from spyre_inference.custom_ops.linear import SpyreUnquantizedLinearMethod
from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionImpl
from spyre_inference.v1.worker.kv_scale_fold import (
    _layer_updates,
    _linear_updates,
    _qk_norms,
    _Skip,
    fold_kv_scales,
    qkv_fold_factors,
    reference_scales,
)
from spyre_inference.v1.worker.model_load import resolve_kv_scales

HEADS, KV_HEADS, D, T, HIDDEN = 4, 2, 64, 16, 128
QKV_WIDTH = (HEADS + 2 * KV_HEADS) * D


def _fp8(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()


def _rms(t: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    return t if weight is None else t * t.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt() * weight


def _attention(x, w_qkv, w_o, k_scale, v_scale, q_norm=None, k_norm=None):
    """Causal GQA over a float8 cache holding K / k_scale and V / v_scale."""
    q, k, v = (x @ w_qkv).split([HEADS * D, KV_HEADS * D, KV_HEADS * D], dim=-1)
    q = _rms(q.view(T, HEADS, D), q_norm).transpose(0, 1)
    k = _rms(k.view(T, KV_HEADS, D), k_norm).reshape(T, KV_HEADS * D)
    k = (_fp8(k / k_scale) * k_scale).view(T, KV_HEADS, D).transpose(0, 1)
    v = (_fp8(v / v_scale) * v_scale).view(T, KV_HEADS, D).transpose(0, 1)
    k = k.repeat_interleave(HEADS // KV_HEADS, 0)
    v = v.repeat_interleave(HEADS // KV_HEADS, 0)
    scores = q @ k.transpose(-1, -2) * D**-0.5
    scores = scores.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    out = (scores.softmax(-1) @ v).transpose(0, 1).reshape(T, HEADS * D)
    return out @ w_o


def _apply(updates) -> None:
    for update in updates:
        update()


@pytest.mark.parametrize(
    "k_scale, v_scale, k_ref, v_ref",
    [
        (0.05, 0.02, 1.0, 1.0),
        (0.05, 0.02, 0.0625, 0.015625),
        (3.0, 0.5, 2.0, 0.5),
        (0.2, 7.0, 0.25, 8.0),
    ],
)
def test_folded_attention_matches_the_scaled_cache(k_scale, v_scale, k_ref, v_ref) -> None:
    """A layer folded by its ratio to the shared reference, run at the reference."""
    torch.manual_seed(0)
    x = torch.randn(T, HIDDEN)
    w_qkv = torch.randn(HIDDEN, QKV_WIDTH) * 0.1
    w_o = torch.randn(HEADS * D, HIDDEN) * 0.1
    # Activations near the calibrated range, so the cache uses its e4m3 steps.
    w_qkv[:, HEADS * D : (HEADS + KV_HEADS) * D] *= k_scale * 30
    w_qkv[:, (HEADS + KV_HEADS) * D :] *= v_scale * 30

    want = _attention(x, w_qkv, w_o, k_scale, v_scale)
    k_ratio, v_ratio = k_scale / k_ref, v_scale / v_ref
    factors = qkv_fold_factors(
        HEADS * D, KV_HEADS * D, KV_HEADS * D, k_ratio, v_ratio, stores_kv=True
    )
    got = _attention(x, w_qkv * factors, w_o * v_ratio, k_ref, v_ref)

    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2 * want.abs().max().item())


def test_the_reference_is_the_nearest_power_of_two_to_the_geometric_mean() -> None:
    # k: log2 mean of 0.05 and 0.1 is -3.82 -> 2**-4; v: of 0.02 and 0.04, -5.14 -> 2**-5.
    assert reference_scales([(0.05, 0.02), (0.1, 0.04)]) == (2.0**-4, 2.0**-5)


def test_a_calibrated_scale_folds_without_leaving_fp16s_normal_range() -> None:
    """Folding the ratio to the reference, not the whole scale, keeps weight scales normal."""
    k_ref, _ = reference_scales([(0.05, 0.02), (0.08, 0.03)])
    layer = _fp8_linear(8, 6, 1e-3, None)
    _apply(_linear_updates(layer, torch.tensor([0.05 / k_ref] * 6), "qkv_proj"))
    assert layer.weight_scale.min().item() >= torch.finfo(torch.float16).tiny


def _rms_norm(weight: torch.Tensor) -> RMSNorm:
    norm = RMSNorm.__new__(RMSNorm)
    nn.Module.__init__(norm)
    norm.weight = Parameter(weight.half(), False)
    norm.has_weight = True
    return norm


@pytest.mark.parametrize(
    "k_scale, v_scale, k_ref, v_ref", [(3.0, 0.5, 2.0, 0.5), (0.2, 7.0, 0.25, 8.0)]
)
def test_folded_attention_with_qk_norms_matches_the_scaled_cache(
    k_scale, v_scale, k_ref, v_ref
) -> None:
    """Per-head RMSNorms on Q and K carry the k factor, folded through _layer_updates."""
    torch.manual_seed(0)
    x = torch.randn(T, HIDDEN)
    block = _block(_attn("l0", k_scale, v_scale))
    block.qkv_proj.weight.data.mul_(0.1)
    block.qkv_proj.weight.data[:, (HEADS + KV_HEADS) * D :] *= v_scale * 30
    block.o_proj.weight.data.mul_(0.1)
    # Normalized K is unit RMS, so a k_norm weight near k_scale * 30 fills the cache's range.
    block.q_norm = _rms_norm(1 + 0.1 * torch.randn(D))
    block.k_norm = _rms_norm((1 + 0.1 * torch.randn(D)) * k_scale * 30)

    def run(ks, vs):
        return _attention(
            x,
            block.qkv_proj.weight.float(),
            block.o_proj.weight.float(),
            ks,
            vs,
            block.q_norm.weight.float(),
            block.k_norm.weight.float(),
        )

    want = run(k_scale, v_scale)
    _apply(_layer_updates(block, k_scale / k_ref, v_scale / v_ref, stores_kv=True))
    got = run(k_ref, v_ref)

    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2 * want.abs().max().item())


def test_a_kv_sharing_layer_folds_only_its_query() -> None:
    factors = qkv_fold_factors(4, 2, 2, 0.5, 0.25, stores_kv=False)
    assert factors.tolist() == [0.5] * 4 + [1.0] * 4


class _Fp16Linear(nn.Module):
    def __init__(self, n_in: int, n_out: int, bias: bool) -> None:
        super().__init__()
        self.quant_method = SpyreUnquantizedLinearMethod()
        self.weight = Parameter(torch.randn(n_in, n_out, dtype=torch.float16), False)
        self.bias = Parameter(torch.randn(n_out, dtype=torch.float16), False) if bias else None


def _fp8_linear(n_in: int, n_out: int, weight_scale: float, input_scale: float | None):
    layer = nn.Module()
    layer.weight = Parameter(torch.zeros(n_in, n_out).to(torch.float8_e4m3fn), False)
    layer.weight_scale = Parameter(torch.tensor([weight_scale], dtype=torch.float16), False)
    if input_scale is not None:
        layer.input_scale = Parameter(torch.tensor([input_scale], dtype=torch.float16), False)
    return layer


def test_an_fp16_linear_scales_its_output_columns_and_bias() -> None:
    layer = _Fp16Linear(8, 6, bias=True)
    weight, bias = layer.weight.clone(), layer.bias.clone()
    factors = torch.tensor([2.0, 2.0, 0.5, 0.5, 4.0, 4.0])
    _apply(_linear_updates(layer, factors, "qkv_proj"))
    torch.testing.assert_close(layer.weight, (weight.float() * factors).half())
    torch.testing.assert_close(layer.bias, (bias.float() * factors).half())


def test_an_fp8_linear_scales_its_weight_scale_per_channel() -> None:
    layer = _fp8_linear(8, 6, 0.01, None)
    weight = layer.weight.clone()
    _apply(_linear_updates(layer, torch.tensor([2.0] * 3 + [0.5] * 3), "qkv_proj"))
    assert layer.weight_scale.shape == (1, 6)
    want = torch.tensor([[0.02] * 3 + [0.005] * 3])
    torch.testing.assert_close(layer.weight_scale.float(), want, rtol=1e-3, atol=0)
    assert torch.equal(layer.weight.view(torch.uint8), weight.view(torch.uint8))


def test_a_static_input_scale_follows_the_folded_input() -> None:
    """A static o_proj input_scale and weight_scale keep the quantized output unchanged."""
    v_scale = 0.25
    layer = _fp8_linear(8, 6, 0.01, 0.5)
    product = layer.input_scale.float() * layer.weight_scale.float()
    _apply(_linear_updates(layer, v_scale, "o_proj", input_factor=1.0 / v_scale))
    torch.testing.assert_close(layer.input_scale.float(), torch.tensor([2.0]))
    torch.testing.assert_close(
        layer.input_scale.float() * layer.weight_scale.float(), product, rtol=1e-3, atol=0
    )


def test_a_scale_folded_below_fp16s_normal_range_skips_the_layer() -> None:
    layer = _fp8_linear(8, 6, 1e-3, None)
    with pytest.raises(_Skip, match="normal range"):
        _linear_updates(layer, 0.01, "o_proj")
    assert layer.weight_scale.shape == (1,)


def test_a_weight_folded_past_fp16_max_skips_the_layer() -> None:
    layer = _Fp16Linear(8, 6, bias=False)
    with pytest.raises(_Skip, match="overflow"):
        _linear_updates(layer, 1e6, "qkv_proj")


def test_a_uniform_factor_leaves_the_bias_alone() -> None:
    layer = _Fp16Linear(8, 6, bias=True)
    bias = layer.bias.clone()
    _apply(_linear_updates(layer, 3.0, "o_proj"))
    assert torch.equal(layer.bias, bias)


@pytest.mark.parametrize(
    "children",
    [
        {"q_norm": nn.LayerNorm(D), "k_norm": nn.LayerNorm(D)},
        {"v_norm": nn.LayerNorm(D)},
        {"qk_norm": nn.LayerNorm(D)},
    ],
)
def test_a_norm_that_cannot_carry_the_factor_blocks_the_fold(children) -> None:
    module = nn.Module()
    for name, child in children.items():
        module.add_module(name, child)
    with pytest.raises(_Skip):
        _qk_norms(module, stores_kv=True)


def test_a_module_without_norms_folds_into_its_projections() -> None:
    module = nn.Module()
    module.add_module("qkv_proj", nn.Linear(2, 2))
    assert _qk_norms(module, stores_kv=True) == (None, None)


# End to end through resolve_kv_scales, on modules built without a vLLM config.


def _attn(name: str, k_scale: float, v_scale: float, target: str | None = None) -> Attention:
    attn = Attention.__new__(Attention)
    nn.Module.__init__(attn)
    impl = SpyreAttentionImpl.__new__(SpyreAttentionImpl)
    impl.kv_cache_fp8 = True
    impl._kv_scales = None
    attn.impl = impl
    attn.layer_name = name
    attn.kv_sharing_target_layer_name = target
    attn._k_scale_float, attn._v_scale_float = k_scale, v_scale
    return attn


def _qkv() -> QKVParallelLinear:
    qkv = QKVParallelLinear.__new__(QKVParallelLinear)
    nn.Module.__init__(qkv)
    qkv.num_heads, qkv.num_kv_heads, qkv.head_size, qkv.v_head_size = HEADS, KV_HEADS, D, D
    qkv.quant_method = SpyreUnquantizedLinearMethod()
    qkv.weight = Parameter(torch.randn(HIDDEN, QKV_WIDTH, dtype=torch.float16), False)
    qkv.bias = None
    return qkv


def _block(attn: Attention, *, fused: bool = True) -> nn.Module:
    block = nn.Module()
    if fused:
        block.qkv_proj = _qkv()
    block.o_proj = _Fp16Linear(HEADS * D, HIDDEN, bias=False)
    block.attn = attn
    return block


def test_resolve_runs_every_folded_layer_at_the_shared_reference() -> None:
    a, b = _attn("l0", 0.05, 0.02), _attn("l1", 0.1, 0.04)
    model = nn.ModuleList([_block(a), _block(b)])
    o_weight = model[0].o_proj.weight.clone()

    resolve_kv_scales(model, {"l0": a, "l1": b})

    assert a.impl._kv_scales == b.impl._kv_scales == (2.0**-4, 2.0**-5)
    torch.testing.assert_close(model[0].o_proj.weight, (o_weight.float() * (0.02 / 2.0**-5)).half())


def test_an_unfolded_sharing_layer_reads_its_targets_raw_scales() -> None:
    target = _attn("l0", 0.05, 0.02)
    sharer = _attn("l1", 1.0, 1.0, target="l0")
    model = nn.ModuleList([_block(target), _block(sharer, fused=False)])

    resolve_kv_scales(model, {"l0": target, "l1": sharer})

    assert target.impl._kv_scales == reference_scales([(0.05, 0.02)] * 2)
    # Its target's pages still hold K / 0.05 and V / 0.02.
    assert sharer.impl._kv_scales == (0.05, 0.02)


def test_a_folded_sharing_layer_scales_only_its_query_and_o_proj() -> None:
    target = _attn("l0", 0.05, 0.02)
    sharer = _attn("l1", 1.0, 1.0, target="l0")
    model = nn.ModuleList([_block(target), _block(sharer)])
    qkv = model[1].qkv_proj.weight.clone().float()

    folded = fold_kv_scales(model, {"l0": target, "l1": sharer})

    k_ref, v_ref = reference_scales([(0.05, 0.02)] * 2)
    assert folded == {"l0": (k_ref, v_ref), "l1": (k_ref, v_ref)}
    got = model[1].qkv_proj.weight.float()
    want = (qkv[:, : HEADS * D] * (0.05 / k_ref)).half().float()
    torch.testing.assert_close(got[:, : HEADS * D], want)
    assert torch.equal(got[:, HEADS * D :], qkv[:, HEADS * D :])


def test_resolving_twice_folds_once() -> None:
    a, b = _attn("l0", 0.05, 0.02), _attn("l1", 0.1, 0.04)
    model = nn.ModuleList([_block(a), _block(b)])
    context = {"l0": a, "l1": b}
    resolve_kv_scales(model, context)
    once = [t.clone() for t in model.parameters()]

    assert not resolve_kv_scales(model, context)

    for got, want in zip(model.parameters(), once):
        assert torch.equal(got, want)


def test_a_partial_reload_refolds_only_the_tensors_it_rewrote() -> None:
    """A reload rewrites l0's qkv_proj in place and l1's scales; the rest keep their fold."""
    a, b = _attn("l0", 0.05, 0.02), _attn("l1", 0.1, 0.04)
    model = nn.ModuleList([_block(a), _block(b)])
    context = {"l0": a, "l1": b}
    raw = [blk.qkv_proj.weight.clone() for blk in model]
    raw_o = [blk.o_proj.weight.clone() for blk in model]
    resolve_kv_scales(model, context)
    k_ref, v_ref = a.impl._kv_scales

    model[0].qkv_proj.weight.data.copy_(raw[0])
    b._k_scale_float, b._v_scale_float = 0.12, 0.03
    assert not resolve_kv_scales(model, context)

    def folded(w, ks, vs):
        sizes = (HEADS * D, KV_HEADS * D, KV_HEADS * D)
        factors = qkv_fold_factors(*sizes, ks / k_ref, vs / v_ref, stores_kv=True)
        return w.float() * factors

    # A refolded layer rounds twice; below fp16's normal range one step is a large ratio.
    tiny = torch.finfo(torch.float16).tiny
    for blk, w, w_o, (ks, vs) in zip(model, raw, raw_o, [(0.05, 0.02), (0.12, 0.03)]):
        torch.testing.assert_close(
            blk.qkv_proj.weight.float(), folded(w, ks, vs), rtol=2e-3, atol=tiny
        )
        torch.testing.assert_close(
            blk.o_proj.weight.float(), w_o.float() * (vs / v_ref), rtol=2e-3, atol=tiny
        )

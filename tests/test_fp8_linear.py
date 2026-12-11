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

"""Tests for Spyre FP8 linear kernel — spyre.scaled_mm path.

Spyre ``qfp8ch``/``qfp8wt`` and SuperDSC ``scaled_mm`` are not IEEE
``float8_e4m3fn`` / CPU ``_scaled_mm``. These tests check shapes, layouts, and
the DMA'd weight. Numerical checks compare DMA'd ``qfp8wt`` to the
in-graph ``qfp8wt`` path  not a CPU golden.
"""

import warnings
from typing import cast

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.custom_ops import fp8_linear_kernel
from spyre_inference.custom_ops.fp8_linear_kernel import (
    FP8_E4M3FN_MAX,
    SpyreFp8BlockLinearKernel,
    SpyreFp8LinearKernel,
    _fp8_gemm_epilogue,
    register_spyre_fp8_linear_kernel,
)

FP8_E4M3FN_MIN = -FP8_E4M3FN_MAX


def _quantize_weight_fp8(weight_fp16: torch.Tensor):
    """Quantize float16 weight to float8_e4m3fn with a per-tensor scale."""
    amax = weight_fp16.abs().amax()
    scale = (amax / FP8_E4M3FN_MAX).to(torch.float16)
    weight_fp8 = (weight_fp16 / scale).clamp(FP8_E4M3FN_MIN, FP8_E4M3FN_MAX).to(torch.float8_e4m3fn)
    return weight_fp8, scale


def _quantize_weight_fp8_per_channel(weight_kn: torch.Tensor):
    """Quantize ``[K, N]`` weight with one scale per output column (Granite)."""
    amax = weight_kn.abs().amax(dim=0).clamp(min=1e-12)
    scale = (amax / FP8_E4M3FN_MAX).to(torch.float16)
    weight_fp8 = (weight_kn / scale).clamp(FP8_E4M3FN_MIN, FP8_E4M3FN_MAX).to(torch.float8_e4m3fn)
    return weight_fp8, scale


def _make_kernel(*, granite_channel: bool = False):
    from vllm.model_executor.kernels.linear import init_fp8_linear_kernel

    if granite_channel:
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8DynamicTokenSym,
            kFp8StaticChannelSym,
        )

        return init_fp8_linear_kernel(
            activation_quant_key=kFp8DynamicTokenSym,
            weight_quant_key=kFp8StaticChannelSym,
            weight_shape=(64, 128),
            input_dtype=torch.float16,
            out_dtype=torch.float16,
            module_name="TestSpyreFp8Granite",
        )

    from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

    method = Fp8LinearMethod(Fp8Config(is_checkpoint_fp8_serialized=True))
    return init_fp8_linear_kernel(
        activation_quant_key=method.activation_quant_key,
        weight_quant_key=method.weight_quant_key,
        weight_shape=(64, 128),
        input_dtype=torch.float16,
        out_dtype=torch.float16,
        module_name="TestSpyreFp8",
    )


def _quantize_weight_fp8_block(weight_nk: torch.Tensor, block: int = 128):
    """Quantize an ``[N, K]`` weight per ``block x block`` tile; scales are ``[N/b, K/b]``."""
    n, k = weight_nk.shape
    tiles = weight_nk.float().reshape(n // block, block, k // block, block)
    scale = (tiles.abs().amax(dim=(1, 3)).clamp(min=1e-12) / FP8_E4M3FN_MAX).float()
    scaled = tiles / scale[:, None, :, None]
    weight_fp8 = scaled.clamp(FP8_E4M3FN_MIN, FP8_E4M3FN_MAX).to(torch.float8_e4m3fn)
    return weight_fp8.reshape(n, k), scale


def _dequant_block(weight_fp8: torch.Tensor, scale: torch.Tensor, block: int = 128):
    expanded = scale.repeat_interleave(block, 0).repeat_interleave(block, 1)
    return weight_fp8.float() * expanded


def _block_config(weight_quant_key, weight_shape=(256, 128)):
    from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
        FP8ScaledMMLinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Dynamic128Sym

    return FP8ScaledMMLinearLayerConfig(
        weight_quant_key=weight_quant_key,
        activation_quant_key=kFp8Dynamic128Sym,
        weight_shape=weight_shape,
        input_dtype=torch.float16,
        out_dtype=torch.float16,
    )


def _make_block_kernel(weight_shape=(256, 128)):
    from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Dynamic128Sym,
        kFp8Static128BlockSym,
    )

    return init_fp8_linear_kernel(
        activation_quant_key=kFp8Dynamic128Sym,
        weight_quant_key=kFp8Static128BlockSym,
        weight_shape=weight_shape,
        input_dtype=torch.float16,
        out_dtype=torch.float16,
        module_name="TestSpyreFp8Block",
    )


@torch.compile(backend="inductor", dynamic=False)
def _in_graph_qfp8wt_mm(
    x: torch.Tensor,
    weight_fp16: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    scale_a = torch.ops.spyre.quantscalepertokenfp8(x, FP8_E4M3FN_MAX)
    x_fp8 = torch.ops.spyre.quantize_fp8_with_scale(x, scale_a)
    w_fp8 = torch.ops.spyre.quantize_weight_fp8_with_scale(weight_fp16, weight_scale)
    y = torch.ops.spyre.scaled_mm(x_fp8, w_fp8, out_dtype=torch.float16)
    return _fp8_gemm_epilogue(y, scale_a, weight_scale, None)


@torch.compile(backend="inductor", dynamic=False)
def _in_graph_qfp8wt_mm_static(
    x: torch.Tensor,
    scale_a: torch.Tensor,
    weight_fp16: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    x_fp8 = torch.ops.spyre.quantize_fp8_with_scale(x, scale_a)
    w_fp8 = torch.ops.spyre.quantize_weight_fp8_with_scale(weight_fp16, weight_scale)
    y = torch.ops.spyre.scaled_mm(x_fp8, w_fp8, out_dtype=torch.float16)
    return _fp8_gemm_epilogue(y, scale_a, weight_scale, None)


QKV_WIDTHS = (256, 128, 128)


def _load_fp8_qkv(
    weight: torch.Tensor,
    scales: list[float],
    input_scales: list[float] | None,
    *,
    fused: bool = False,
) -> torch.nn.Module:
    """A ``SpyreFp8Config`` QKV loaded through ``weight_loader`` as a per-tensor checkpoint
    is: shard by shard, or ``fused`` on disk under the first scale. ``input_scales=None``
    means dynamic activations."""
    from vllm.model_executor.layers.linear import QKVParallelLinear

    from spyre_inference.quantization.fp8 import SpyreFp8Config

    layer = QKVParallelLinear(
        hidden_size=128,
        head_size=64,
        total_num_heads=4,
        total_num_kv_heads=2,
        bias=False,
        params_dtype=torch.float16,
        quant_config=SpyreFp8Config(
            activation_scheme="dynamic" if input_scales is None else "static"
        ),
        prefix="test.qkv_proj",
    )
    shards = [(None, weight)] if fused else zip(("q", "k", "v"), weight.split(QKV_WIDTHS))
    for i, (shard_id, shard) in enumerate(shards):
        values = [("weight", shard), ("weight_scale", torch.tensor(scales[i]))]
        if input_scales is not None:
            values.append(("input_scale", torch.tensor(input_scales[i])))
        for name, value in values:
            param = getattr(layer, name)
            param.weight_loader(param, value, shard_id)
    layer.quant_method.process_weights_after_loading(layer)
    return layer


@pytest.mark.fp8
class TestSpyreFp8LinearKernel:
    def test_register(self):
        register_spyre_fp8_linear_kernel()
        assert SpyreFp8LinearKernel is not None

    def test_kernel_selected_for_oot(self):
        """init_fp8_linear_kernel finds the Spyre OOT scaled_mm kernel."""
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel()
        except ImportError:
            pytest.skip("vLLM FP8 APIs unavailable")
        assert isinstance(kernel, SpyreFp8LinearKernel), (
            f"Expected SpyreFp8LinearKernel, got {type(kernel).__name__}"
        )

    def test_process_weights_dmas_checkpoint_fp8(self):
        """Checkpoint FP8 is DMA'd to QFP8WT; model.to('spyre') then skips it."""
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel()
        except ImportError:
            pytest.skip("vLLM FP8 APIs unavailable")

        torch.manual_seed(42)
        weight_kn = torch.randn(64, 128, dtype=torch.float16) * 0.05
        weight_fp8, weight_scale = _quantize_weight_fp8(weight_kn)

        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(weight_fp8, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(weight_scale.reshape(1), requires_grad=False)
        kernel.process_weights_after_loading(layer)

        assert layer.weight.dtype == torch.float8_e4m3fn
        assert layer.weight.device.type == "spyre"
        assert layer.weight.shape == (64, 128)
        self._assert_qfp8wt(layer.weight)
        assert layer.weight_scale.dtype == torch.float16
        assert layer.weight_scale.device.type == "cpu"
        assert layer.weight_scale.numel() == 1
        assert getattr(layer, "weight_t", None) is None

    def test_can_implement_per_channel(self):
        """Granite compressed-tensors channel weights are accepted."""
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel(granite_channel=True)
        except ImportError:
            pytest.skip("vLLM FP8 channel QuantKey unavailable")
        assert isinstance(kernel, SpyreFp8LinearKernel)
        assert kernel._per_token_act

    def test_process_weights_keeps_per_channel_scale(self):
        """Per-channel scales stay as N values (not folded to a scalar)."""
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel(granite_channel=True)
        except ImportError:
            pytest.skip("vLLM FP8 channel QuantKey unavailable")

        torch.manual_seed(42)
        in_features, out_features = 64, 128
        weight_kn = torch.randn(in_features, out_features, dtype=torch.float16) * 0.05
        weight_fp8, weight_scale = _quantize_weight_fp8_per_channel(weight_kn)

        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(weight_fp8, requires_grad=False)
        # compressed-tensors channel layout before our reshape: [N, 1]
        layer.weight_scale = torch.nn.Parameter(
            weight_scale.reshape(out_features, 1), requires_grad=False
        )
        kernel.process_weights_after_loading(layer)

        assert layer.weight.dtype == torch.float8_e4m3fn
        assert layer.weight.device.type == "spyre"
        assert layer.weight.shape == (in_features, out_features)
        self._assert_qfp8wt(layer.weight)
        assert layer.weight_scale.shape == (1, out_features)
        assert layer.weight_scale.numel() == out_features
        torch.testing.assert_close(
            layer.weight_scale.reshape(-1).cpu(),
            weight_scale.cpu(),
            atol=0.0,
            rtol=0.0,
        )
        assert getattr(layer, "weight_t", None) is None

    def _prepare_spyre_apply_layer(self, kernel, weight_kn, *, per_channel: bool):
        """A checkpoint-style layer: ``weight_kn`` quantized to float8 on the host, then
        DMA'd to QFP8WT by ``process_weights_after_loading``, as serving loads it."""
        if per_channel:
            weight_fp8, weight_scale = _quantize_weight_fp8_per_channel(weight_kn)
            weight_scale = weight_scale.reshape(-1, 1)
        else:
            weight_fp8, weight_scale = _quantize_weight_fp8(weight_kn)
            weight_scale = weight_scale.reshape(1)

        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(weight_fp8, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)
        kernel.process_weights_after_loading(layer)
        return layer

    def _run_spyre_apply(self, kernel, layer, x, *, in_block: bool = True):
        """Call apply_weights inside a compile, as the block graph does, or bare."""
        from torch_spyre.ops.fallbacks import FallbackWarning

        # Stands in for model.to("spyre"), which moves the scales; the QFP8WT weight
        # is already there.
        for name in ("weight_scale", "input_scale"):
            scale = getattr(layer, name, None)
            if scale is not None:
                moved = torch.nn.Parameter(scale.data.to(x.device), requires_grad=False)
                setattr(layer, name, moved)

        def apply(inp):
            return kernel.apply_weights(layer, inp)

        if in_block:
            apply = torch.compile(apply, backend="inductor", fullgraph=True, dynamic=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FallbackWarning)
            actual = apply(x)
        assert actual.device.type == "spyre", actual.device
        return actual

    def _assert_qfp8wt(self, weight):
        layout = weight.device_tensor_layout()
        if layout is None:
            pytest.fail("cached weight has no device_tensor_layout")
        from torch_spyre._C import ElementArrangement

        assert layout.element_arrangement == ElementArrangement.QFP8WT, layout.element_arrangement

    @pytest.mark.parametrize("num_tokens", [1, 4, 128])
    def test_scaled_mm_apply(self, num_tokens):
        """apply_weights runs spyre.scaled_mm on Spyre."""
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel()
        except ImportError:
            pytest.skip("vLLM FP8 APIs unavailable")

        torch.manual_seed(42)
        in_features, out_features = 128, 128
        weight_kn = torch.randn(in_features, out_features, dtype=torch.float16) * 0.05
        layer = self._prepare_spyre_apply_layer(kernel, weight_kn, per_channel=False)

        x = torch.randn(num_tokens, in_features, dtype=torch.float16, device="spyre")
        actual = self._run_spyre_apply(kernel, layer, x)
        assert actual.dtype == torch.float16
        assert actual.shape == (num_tokens, out_features)

    @pytest.mark.parametrize(
        "batch, seq_len",
        [
            (1, 5),  # M=5
            (5, 1),  # M=5: same total, different reshape
            (13, 10),  # M=130
            (10, 13),  # M=130: same total, different reshape
        ],
    )
    def test_scaled_mm_3d_matches_2d(self, batch, seq_len):
        """3-D input ``(B, S, K)`` must produce the same values as 2-D ``(B*S, K)``."""
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel()
        except ImportError:
            pytest.skip("vLLM FP8 APIs unavailable")

        torch.manual_seed(42)
        in_features, out_features = 128, 128
        weight_kn = torch.randn(in_features, out_features, dtype=torch.float16) * 0.05
        layer = self._prepare_spyre_apply_layer(kernel, weight_kn, per_channel=False)

        x2d = torch.randn(batch * seq_len, in_features, dtype=torch.float16, device="spyre")
        x3d = x2d.reshape(batch, seq_len, in_features)

        out2d = self._run_spyre_apply(kernel, layer, x2d)
        out3d = self._run_spyre_apply(kernel, layer, x3d)

        assert out2d.shape == (batch * seq_len, out_features)
        assert out3d.shape == (batch, seq_len, out_features)
        torch.testing.assert_close(out3d.reshape_as(out2d), out2d, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("num_tokens", [1, 4, 5, 128, 130])
    def test_scaled_mm_apply_per_channel(self, num_tokens):
        """apply_weights with Granite per-channel weight scales + per-token acts."""
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel(granite_channel=True)
        except ImportError:
            pytest.skip("vLLM FP8 channel QuantKey unavailable")

        torch.manual_seed(42)
        in_features, out_features = 128, 128
        weight_kn = torch.randn(in_features, out_features, dtype=torch.float16) * 0.05
        layer = self._prepare_spyre_apply_layer(kernel, weight_kn, per_channel=True)

        x = torch.randn(num_tokens, in_features, dtype=torch.float16, device="spyre")
        actual = self._run_spyre_apply(kernel, layer, x)
        assert actual.dtype == torch.float16
        assert actual.shape == (num_tokens, out_features)

    def test_qkv_constructs_with_fp8_config(self, tp_group):
        """Real QKVParallelLinear + Fp8Config constructs (kernel selection works)."""
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()

        try:
            from vllm.model_executor.layers.linear import QKVParallelLinear
            from vllm.model_executor.layers.quantization.fp8 import Fp8Config
        except ImportError:
            pytest.skip("vLLM Fp8Config not available")

        layer = QKVParallelLinear(
            hidden_size=128,
            head_size=64,
            total_num_heads=2,
            total_num_kv_heads=2,
            bias=False,
            params_dtype=torch.float16,
            quant_config=Fp8Config(is_checkpoint_fp8_serialized=True),
            prefix="test.qkv_proj",
        )
        assert isinstance(layer.quant_method.fp8_linear, SpyreFp8LinearKernel)

    @pytest.mark.parametrize("per_channel", [False, True])
    def test_qfp8wt_loaded_once_and_reused(self, per_channel):
        """Applies read the weight process_weights DMA'd, with no requantize."""
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel(granite_channel=per_channel)
        except ImportError:
            pytest.skip("vLLM FP8 APIs unavailable")

        torch.manual_seed(42)
        in_features, out_features = 128, 128
        weight_kn = torch.randn(in_features, out_features, dtype=torch.float16) * 0.05
        layer = self._prepare_spyre_apply_layer(kernel, weight_kn, per_channel=per_channel)
        weight = layer.weight
        assert weight.dtype == torch.float8_e4m3fn
        assert weight.device.type == "spyre"
        assert weight.shape == (in_features, out_features)
        self._assert_qfp8wt(weight)

        x = torch.randn(4, in_features, dtype=torch.float16, device="spyre")
        actual = self._run_spyre_apply(kernel, layer, x)
        again = self._run_spyre_apply(kernel, layer, x)
        assert layer.weight is weight
        assert again.dtype == torch.float16
        assert again.shape == actual.shape

    def test_checkpoint_fp8_reuses_dmad_qfp8wt(self):
        """apply uses the QFP8WT tensor process_weights DMA'd, with no requant."""
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel()
        except ImportError:
            pytest.skip("vLLM FP8 APIs unavailable")

        torch.manual_seed(7)
        in_features, out_features = 128, 128
        weight_kn = torch.randn(in_features, out_features, dtype=torch.float16) * 0.05
        weight_fp8, weight_scale = _quantize_weight_fp8(weight_kn)
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(weight_fp8, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(weight_scale.reshape(1), requires_grad=False)
        kernel.process_weights_after_loading(layer)
        loaded = layer.weight
        assert loaded.dtype == torch.float8_e4m3fn
        assert loaded.device.type == "spyre"
        self._assert_qfp8wt(loaded)

        x = torch.randn(4, in_features, dtype=torch.float16, device="spyre")
        actual = self._run_spyre_apply(kernel, layer, x)
        assert actual.shape == (4, out_features)
        assert layer.weight is loaded

    def test_transposed_checkpoint_matches_contiguous_dma(self):
        """``weight.t()`` must DMA like a contiguous ``[K, N]``.

        vLLM's FP8 post-load returns that non-contiguous view. The QFP8WT copy
        assumes row-major host strides, so leaving the view uncompacted
        scrambles every linear.
        """
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel()
        except ImportError:
            pytest.skip("vLLM FP8 APIs unavailable")

        torch.manual_seed(7)
        in_features, out_features = 128, 256
        weight_kn = torch.randn(in_features, out_features, dtype=torch.float16) * 0.05
        weight_fp8, weight_scale = _quantize_weight_fp8(weight_kn)
        stored_nk = weight_fp8.t().contiguous()
        transposed = stored_nk.t()
        assert not transposed.is_contiguous()
        assert tuple(transposed.shape) == (in_features, out_features)

        def _layer(weight: torch.Tensor) -> torch.nn.Module:
            layer = torch.nn.Module()
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(weight_scale.reshape(1), requires_grad=False)
            kernel.process_weights_after_loading(layer)
            return layer

        x = torch.randn(4, in_features, dtype=torch.float16, device="spyre")
        out_contig = self._run_spyre_apply(kernel, _layer(weight_fp8), x)
        out_view = self._run_spyre_apply(kernel, _layer(transposed), x)
        torch.testing.assert_close(out_view, out_contig, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("num_tokens", [1, 4, 128])
    def test_installed_qfp8wt_matches_in_graph_qfp8wt(self, num_tokens):
        """Load-time QFP8WT matches compiling qfp8wt in the GEMM graph.

        Same check as spyre-inference#934 ``test_prequant_result_matches_fallback``
        without an env-gated kernel path. The two quantize independently, so
        fp8 rounding can differ by a few ULPs; one ULP dequanted to fp16 is
        ~scale * 2/448 ≈ 2e-4, and 0.1 covers accumulation over K=128.
        """
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel()
        except ImportError:
            pytest.skip("vLLM FP8 APIs unavailable")

        torch.manual_seed(13)
        in_features, out_features = 128, 128
        weight_kn = torch.randn(in_features, out_features, dtype=torch.float16) * 0.05
        weight_fp16 = weight_kn.contiguous().to("spyre")
        layer = self._prepare_spyre_apply_layer(kernel, weight_kn, per_channel=False)
        x = torch.randn(num_tokens, in_features, dtype=torch.float16, device="spyre")
        self._assert_installed_matches_in_graph(
            kernel, layer, x, weight_fp16, num_tokens=num_tokens
        )

    @pytest.mark.parametrize("num_tokens", [1, 4, 128])
    def test_installed_qfp8wt_per_channel_matches_in_graph(self, num_tokens):
        """Per-channel load-time qfp8wt matches in-graph qfp8wt (PR #934)."""
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel(granite_channel=True)
        except ImportError:
            pytest.skip("vLLM FP8 channel QuantKey unavailable")

        torch.manual_seed(21)
        in_features, out_features = 128, 128
        weight_kn = torch.randn(in_features, out_features, dtype=torch.float16) * 0.05
        weight_fp16 = weight_kn.contiguous().to("spyre")
        layer = self._prepare_spyre_apply_layer(kernel, weight_kn, per_channel=True)
        x = torch.randn(num_tokens, in_features, dtype=torch.float16, device="spyre")
        self._assert_installed_matches_in_graph(
            kernel, layer, x, weight_fp16, num_tokens=num_tokens
        )

    # Granite fused QKV (N=6144), o_proj (N=4096) and gate_up (N=25600) at K=4096, with
    # row counts off the 1/4/128 lattice: the shapes inductor now tiles on its own.
    @pytest.mark.parametrize(
        "num_tokens, out_features", [(7, 6144), (1, 4096), (130, 25600)], ids=str
    )
    def test_wide_granite_shapes_match_cpu_dequant(self, num_tokens, out_features):
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel(granite_channel=True)
        except ImportError:
            pytest.skip("vLLM FP8 channel QuantKey unavailable")

        torch.manual_seed(5)
        in_features = 4096
        weight_kn = torch.randn(in_features, out_features, dtype=torch.float16) * 0.05
        weight_fp8, weight_scale = _quantize_weight_fp8_per_channel(weight_kn)
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(weight_fp8, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(
            weight_scale.reshape(out_features, 1), requires_grad=False
        )
        kernel.process_weights_after_loading(layer)

        x = torch.randn(num_tokens, in_features, dtype=torch.float16)
        actual = self._run_spyre_apply(kernel, layer, x.to("spyre")).cpu().float()
        expected = x.float() @ (weight_fp8.float() * weight_scale.float())
        # Activation quantization alone is ~2-3% relative; a wrong tile is far worse.
        rel = ((actual - expected).norm() / expected.norm()).item()
        assert rel < 0.05, f"relative error {rel:.4f}"

    @pytest.mark.parametrize("act_static", [False, True], ids=["dynamic", "static"])
    @pytest.mark.parametrize("shared", [True, False], ids=["equal", "differ"])
    def test_qkv_shard_scales_match_cpu_dequant(self, shared, act_static, tp_group):
        """Shard scales, collapsed to ``[1]`` or expanded per channel, run on the card."""
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        torch.manual_seed(7)
        if shared:
            weight_fp8, scale = _quantize_weight_fp8(
                torch.randn(sum(QKV_WIDTHS), 128, dtype=torch.float16) * 0.05
            )
            shards, scales = list(weight_fp8.split(QKV_WIDTHS)), [scale.item()] * 3
        else:
            shards, scales = [], []
            for width, magnitude in zip(QKV_WIDTHS, (0.05, 0.1, 0.2)):
                shard, scale = _quantize_weight_fp8(
                    torch.randn(width, 128, dtype=torch.float16) * magnitude
                )
                shards.append(shard)
                scales.append(scale.item())
        x = torch.randn(5, 128, dtype=torch.float16)
        input_scales = [(x.abs().max() / FP8_E4M3FN_MAX).item()] * 3 if act_static else None
        layer = _load_fp8_qkv(torch.cat(shards), scales, input_scales)
        weight_scale = cast(torch.Tensor, layer.weight_scale)
        assert weight_scale.numel() == (1 if shared else sum(QKV_WIDTHS))

        kernel = layer.quant_method.fp8_linear
        actual = self._run_spyre_apply(kernel, layer, x.to("spyre")).cpu().float()
        dequant = torch.cat([s.float() * scale for s, scale in zip(shards, scales)])
        expected = x.float() @ dequant.t()
        # Activation quantization alone is ~2-3% relative.
        rel = ((actual - expected).norm() / expected.norm()).item()
        assert rel < 0.05, f"relative error {rel:.4f}"

    def test_eager_apply_compiles_its_own_graph(self):
        """Under enforce_eager apply_weights compiles as its own graph, matching the
        in-block result: ``spyre.scaled_mm`` has no eager kernel."""
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        from vllm.config import CompilationMode, ModelConfig, VllmConfig, set_current_vllm_config
        from vllm.config.compilation import CompilationConfig

        register_spyre_fp8_linear_kernel()
        config = VllmConfig(
            compilation_config=CompilationConfig(mode=CompilationMode.NONE),
            model_config=ModelConfig(dtype=torch.float16, enforce_eager=True),
        )
        with set_current_vllm_config(config):
            try:
                kernel = _make_kernel(granite_channel=True)
            except ImportError:
                pytest.skip("vLLM FP8 channel QuantKey unavailable")
        assert not kernel.spyre_compile_enabled

        torch.manual_seed(11)
        in_features, out_features = 128, 256
        weight_kn = torch.randn(in_features, out_features, dtype=torch.float16) * 0.05
        layer = self._prepare_spyre_apply_layer(kernel, weight_kn, per_channel=True)
        x = torch.randn(5, in_features, dtype=torch.float16, device="spyre")

        eager = self._run_spyre_apply(kernel, layer, x, in_block=False)
        assert kernel.spyre_compiled_kernels
        in_block = self._run_spyre_apply(kernel, layer, x)
        torch.testing.assert_close(eager, in_block, atol=0.0, rtol=0.0)

    def test_static_input_scale_is_used(self):
        """A checkpoint's static ``input_scale`` replaces the in-graph amax scale."""
        if not spyre_available():
            pytest.skip("Spyre device not available")
        if SpyreFp8LinearKernel is None:
            pytest.skip("vLLM FP8 kernel base unavailable")

        register_spyre_fp8_linear_kernel()
        try:
            kernel = _make_kernel()
        except ImportError:
            pytest.skip("vLLM FP8 APIs unavailable")

        torch.manual_seed(3)
        in_features, out_features = 128, 128
        weight_kn = torch.randn(in_features, out_features, dtype=torch.float16) * 0.05
        weight_fp16 = weight_kn.contiguous().to("spyre")
        layer = self._prepare_spyre_apply_layer(kernel, weight_kn, per_channel=False)
        # Deliberately unlike amax(x) / 448, so ignoring it shows in the output.
        layer.input_scale = torch.nn.Parameter(
            torch.tensor([0.05], dtype=torch.float16, device="spyre"), requires_grad=False
        )
        x = torch.randn(4, in_features, dtype=torch.float16, device="spyre")

        from torch_spyre.ops.fallbacks import FallbackWarning

        actual = self._run_spyre_apply(kernel, layer, x).cpu()
        with warnings.catch_warnings():
            warnings.simplefilter("error", FallbackWarning)
            expected = _in_graph_qfp8wt_mm_static(
                x, layer.input_scale, weight_fp16, layer.weight_scale
            ).cpu()
        max_diff = (actual.float() - expected.float()).abs().max().item()
        assert max_diff < 0.1, f"static input_scale max_diff={max_diff:.6f}"

    def _assert_installed_matches_in_graph(
        self, kernel, layer, x, weight_fp16, *, num_tokens: int
    ) -> None:
        from torch_spyre.ops.fallbacks import FallbackWarning

        from spyre_inference.custom_ops.fp8_linear_kernel import _per_tensor_activation_scale

        out_installed = self._run_spyre_apply(kernel, layer, x).cpu()
        scale = layer.weight_scale
        with warnings.catch_warnings():
            warnings.simplefilter("error", FallbackWarning)
            if kernel._per_token_act:
                out_graph = _in_graph_qfp8wt_mm(x, weight_fp16, scale).cpu()
            else:
                out_graph = _in_graph_qfp8wt_mm_static(
                    x, _per_tensor_activation_scale(x), weight_fp16, scale
                ).cpu()
        assert out_installed.shape == out_graph.shape
        max_diff = (out_installed.float() - out_graph.float()).abs().max().item()
        assert max_diff < 0.1, (
            f"load-time qfp8wt vs in-graph qfp8wt max_diff={max_diff:.6f} (num_tokens={num_tokens})"
        )


def test_require_qfp8wt_fails_without_layout():
    """Missing device_tensor_layout must error, not skip the QFP8WT check."""
    from spyre_inference.custom_ops.fp8_linear_kernel import _require_qfp8wt

    with pytest.raises(RuntimeError, match="device_tensor_layout"):
        _require_qfp8wt(torch.zeros(2, 2, dtype=torch.float16))


def test_process_weights_folds_static_input_scale(monkeypatch):
    """Per-shard static ``input_scale`` becomes one fp16 ``[1]`` scale: their max."""
    if SpyreFp8LinearKernel is None:
        pytest.skip("vLLM FP8 kernel base unavailable")

    register_spyre_fp8_linear_kernel()
    try:
        kernel = _make_kernel()
    except ImportError:
        pytest.skip("vLLM FP8 APIs unavailable")

    # The DMA needs a card; the scale handling under test does not.
    monkeypatch.setattr(fp8_linear_kernel, "_dma_checkpoint_qfp8wt", lambda w: w)
    layer = torch.nn.Module()
    weight = torch.randn(64, 128, dtype=torch.float16).to(torch.float8_e4m3fn)
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(torch.ones(1, dtype=torch.float16), requires_grad=False)
    layer.input_scale = torch.nn.Parameter(torch.tensor([0.5, 2.0, 1.0]), requires_grad=False)
    kernel.process_weights_after_loading(layer)
    assert layer.input_scale.dtype == torch.float16
    assert layer.input_scale.tolist() == [2.0]


def test_process_weights_rejects_fp16():
    """Every vLLM FP8 method quantizes before this kernel; an fp16 weight is a bug."""
    if SpyreFp8LinearKernel is None:
        pytest.skip("vLLM FP8 kernel base unavailable")

    register_spyre_fp8_linear_kernel()
    try:
        kernel = _make_kernel()
    except ImportError:
        pytest.skip("vLLM FP8 APIs unavailable")

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.randn(64, 128, dtype=torch.float16), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(torch.ones(1, dtype=torch.float16), requires_grad=False)
    with pytest.raises(TypeError, match="float8_e4m3fn"):
        kernel.process_weights_after_loading(layer)


@pytest.mark.parametrize(
    "scales, expected_shape",
    [([0.25, 0.25, 0.25], (1,)), ([0.25, 0.5, 1.0], (6, 1))],
    ids=["equal", "differ"],
)
def test_shard_scales_to_kernel_scale(scales, expected_shape):
    """Equal shard scales collapse to one; differing ones go per row."""
    from spyre_inference.quantization.fp8 import shard_scales_to_kernel_scale

    scale = shard_scales_to_kernel_scale(torch.tensor(scales), [2, 2, 2])
    assert tuple(scale.shape) == expected_shape
    if expected_shape == (1,):
        assert scale.item() == scales[0]
    else:
        assert scale.flatten().tolist() == [0.25, 0.25, 0.5, 0.5, 1.0, 1.0]


def test_shard_scales_missing_scale_raises():
    """A shard the checkpoint gave no scale must not borrow another shard's."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import FP8_SCALE_SENTINEL

    from spyre_inference.quantization.fp8 import shard_scales_to_kernel_scale

    sentinel = FP8_SCALE_SENTINEL
    with pytest.raises(ValueError, match=r"shard\(s\) \[1, 2\]"):
        shard_scales_to_kernel_scale(torch.tensor([0.5, sentinel, sentinel]), [2, 2, 2])


def test_fp8_quantization_resolves_to_spyre_config():
    from vllm.model_executor.layers.quantization import get_quantization_config

    from spyre_inference.custom_ops import register_all
    from spyre_inference.quantization.fp8 import SpyreFp8Config

    register_all()
    assert get_quantization_config("fp8") is SpyreFp8Config


def test_modules_to_not_convert_skip_the_vision_tower():
    """Ministral 3's HF config leaves the tower and projector BF16 by module name (#1697)."""
    from unittest.mock import Mock

    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.models.mistral3 import Mistral3ForConditionalGeneration

    from spyre_inference.quantization.fp8 import SpyreFp8Config, SpyreFp8LinearMethod

    config = SpyreFp8Config(
        activation_scheme="static",
        ignored_layers=["model.vision_tower", "model.multi_modal_projector", "lm_head"],
    )
    config.apply_vllm_mapper(Mistral3ForConditionalGeneration.hf_to_vllm_mapper)
    assert {"vision_tower", "multi_modal_projector", "language_model.lm_head"} <= set(
        config.ignored_layers
    )

    def method(prefix: str):
        return config.get_quant_method(Mock(spec=LinearBase), prefix)

    assert isinstance(
        method("vision_tower.transformer.layers.0.attention.qkv_proj"), UnquantizedLinearMethod
    )
    assert isinstance(method("multi_modal_projector.linear_1"), UnquantizedLinearMethod)
    assert isinstance(
        method("language_model.model.layers.0.self_attn.qkv_proj"), SpyreFp8LinearMethod
    )


@pytest.mark.fp8
@pytest.mark.parametrize(
    "scales, fused",
    [([0.25, 0.25, 0.25], False), ([0.25, 0.5, 1.0], False), ([0.5], True)],
    ids=["equal", "differ", "fused-on-disk"],
)
def test_per_tensor_qkv_loads_without_requant(scales, fused, tp_group, monkeypatch):
    """A per-tensor static QKV keeps its FP8 bytes and never calls the missing ``_C`` op."""
    if SpyreFp8LinearKernel is None:
        pytest.skip("vLLM FP8 kernel base unavailable")
    import vllm._custom_ops as ops

    from spyre_inference.quantization.fp8 import SpyreFp8LinearMethod

    def _no_requant(*args, **kwargs):
        raise AssertionError("scaled_fp8_quant needs _C, which the empty vLLM build lacks")

    monkeypatch.setattr(ops, "scaled_fp8_quant", _no_requant)
    # The DMA needs a card; like it, hand the kernel a plain tensor.
    monkeypatch.setattr(fp8_linear_kernel, "_dma_checkpoint_qfp8wt", lambda w: w.data)
    register_spyre_fp8_linear_kernel()

    weight = torch.randn(sum(QKV_WIDTHS), 128, dtype=torch.float16).to(torch.float8_e4m3fn)
    layer = _load_fp8_qkv(weight, scales, [2.0, 0.5, 1.0], fused=fused)
    assert isinstance(layer.quant_method, SpyreFp8LinearMethod)

    loaded = cast(torch.Tensor, layer.weight).contiguous().view(torch.uint8)
    assert torch.equal(loaded, weight.t().contiguous().view(torch.uint8))
    weight_scale = cast(torch.Tensor, layer.weight_scale)
    assert weight_scale.dtype == torch.float16
    if len(set(scales)) == 1:
        assert weight_scale.tolist() == [scales[0]]
    else:
        widths = torch.tensor(QKV_WIDTHS)
        expected = torch.tensor(scales, dtype=torch.float16).repeat_interleave(widths)
        assert torch.equal(weight_scale.flatten(), expected)
    assert cast(torch.Tensor, layer.input_scale).tolist() == [2.0]


@pytest.mark.fp8
class TestSpyreFp8BlockWise:
    def test_kernel_selected_for_block_wise(self):
        """vLLM finds the Spyre OOT kernel for block-wise FP8 instead of raising."""
        register_spyre_fp8_linear_kernel()
        assert isinstance(_make_block_kernel(), SpyreFp8BlockLinearKernel)

    def test_can_implement(self):
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8Static128BlockSym,
            kFp8StaticChannelSym,
            kFp8StaticTensorSym,
        )

        ok, _ = SpyreFp8BlockLinearKernel.can_implement(_block_config(kFp8Static128BlockSym))
        assert ok
        for key in (kFp8StaticTensorSym, kFp8StaticChannelSym):
            ok, reason = SpyreFp8BlockLinearKernel.can_implement(_block_config(key))
            assert not ok and reason
        # N and K are each checked: a non-multiple of 128 in either is rejected.
        for shape in ((192, 128), (256, 192)):
            ok, reason = SpyreFp8BlockLinearKernel.can_implement(
                _block_config(kFp8Static128BlockSym, weight_shape=shape)
            )
            assert not ok and reason, shape

    def _prepare_layer(self, kernel, n, k, *, vary_blocks=False, scale_name="weight_scale_inv"):
        torch.manual_seed(42)
        weight = torch.randn(n, k) * 0.05
        if vary_blocks:
            # One magnitude per 128x128 block, so a swapped or misaligned block scale
            # changes the result by orders of magnitude.
            factors = 10.0 ** torch.randint(-2, 1, (n // 128, k // 128)).float()
            weight *= factors.repeat_interleave(128, 0).repeat_interleave(128, 1)
        w_fp8, scale = _quantize_weight_fp8_block(weight)
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(w_fp8, requires_grad=False)
        # Fp8LinearMethod names the block scale weight_scale_inv; compressed-tensors
        # (CompressedTensorsW8A8Fp8) names it weight_scale.
        setattr(layer, scale_name, torch.nn.Parameter(scale, requires_grad=False))
        kernel.process_weights_after_loading(layer)
        return layer, w_fp8, scale

    def test_process_weights_builds_one_weight(self):
        if not spyre_available():
            pytest.skip("Spyre device not available")
        register_spyre_fp8_linear_kernel()
        n, k = 256, 384
        layer, _, _ = self._prepare_layer(_make_block_kernel((n, k)), n, k)

        assert layer.weight.dtype == torch.float8_e4m3fn
        assert layer.weight.device.type == "spyre"
        assert layer.weight.shape == (k, n)
        fp8_linear_kernel._require_qfp8wt(layer.weight)
        assert layer.weight_scale_inv.shape == (k // 128, n)
        assert layer.weight_scale_inv.dtype == torch.float16

    def test_reprocessing_a_spyre_weight_is_rejected(self):
        """A second pass would .cpu() a QFP8WT weight and misread it as host [N, K]."""
        if not spyre_available():
            pytest.skip("Spyre device not available")
        register_spyre_fp8_linear_kernel()
        n, k = 256, 128
        kernel = _make_block_kernel((n, k))
        layer, _, _ = self._prepare_layer(kernel, n, k)
        assert layer.weight.device.type == "spyre"
        with pytest.raises(NotImplementedError, match="already on Spyre"):
            kernel.process_weights_after_loading(layer)

    def _check_apply(
        self, num_tokens, n, k, *, vary_blocks=False, scale_name="weight_scale_inv", with_bias=False
    ):
        if not spyre_available():
            pytest.skip("Spyre device not available")
        from torch_spyre.ops.fallbacks import FallbackWarning

        register_spyre_fp8_linear_kernel()
        kernel = _make_block_kernel((n, k))
        layer, w_fp8, scale = self._prepare_layer(
            kernel, n, k, vary_blocks=vary_blocks, scale_name=scale_name
        )

        # Stands in for model.to("spyre"), which moves the scales.
        for name, param in list(layer.named_parameters()):
            if "scale" in name:
                setattr(
                    layer, name, torch.nn.Parameter(param.data.to("spyre"), requires_grad=False)
                )

        x = torch.randn(num_tokens, k, dtype=torch.float16)
        bias = torch.randn(n, dtype=torch.float16) if with_bias else None
        bias_dev = bias.to("spyre") if bias is not None else None
        apply = torch.compile(
            lambda inp: kernel.apply_weights(layer, inp, bias_dev),
            backend="inductor",
            fullgraph=True,
            dynamic=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", FallbackWarning)
            actual = apply(x.to("spyre")).cpu().float()
        expected = x.float() @ _dequant_block(w_fp8, scale).t()
        if bias is not None:
            expected = expected + bias.float()
        assert actual.shape == (num_tokens, n)
        assert torch.isfinite(actual).all(), "non-finite output (fp16 overflow?)"
        rel = ((actual - expected).norm() / expected.norm()).item()
        assert rel < 0.05, f"relative error {rel:.4f}"

    @pytest.mark.parametrize("num_tokens", [1, 5, 128])
    @pytest.mark.parametrize("n, k", [(256, 128), (256, 384)], ids=str)
    def test_block_apply_matches_cpu_dequant(self, num_tokens, n, k):
        self._check_apply(num_tokens, n, k)

    # Llama-3.1-8B layer shapes (N, K): fused QKV, down_proj. Block magnitudes differ by up
    # to 100x, so each block must use its own scale to pass.
    @pytest.mark.parametrize(
        "num_tokens, n, k", [(1, 512, 512), (7, 6144, 4096), (1, 4096, 14336)], ids=str
    )
    def test_block_apply_varied_block_scales(self, num_tokens, n, k):
        self._check_apply(num_tokens, n, k, vary_blocks=True)

    def test_block_apply_compressed_tensors_scale_name_with_bias(self):
        """CompressedTensorsW8A8Fp8 registers the block scale as weight_scale, and a
        layer can carry a bias; neither is reached by the cases above."""
        self._check_apply(5, 256, 384, scale_name="weight_scale", with_bias=True)

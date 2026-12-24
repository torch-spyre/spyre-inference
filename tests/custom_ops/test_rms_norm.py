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

"""Spyre RMSNorm and GemmaRMSNorm: OOT dispatch, and on-device agreement with the fp32 reference.

Norms a model file builds inside ``rms_norms_in_activation_dtype()`` compute in the
activation dtype instead of upstream's fp32 round trip, and compile where no block graph
encloses them. GemmaRMSNorm then folds its ``1 + w`` into an fp16 weight when the loader
finishes, instead of building it in fp32 on every call. Every other norm keeps upstream's op.

The oracle is the fp32-accumulating upstream definition, held to vLLM's own fp16 bound.
"""

import sys

import pytest
import torch

# vLLM's own float16 bound for these ops (ir/ops/layernorm.py `override_tolerance`).
_ATOL, _RTOL = 1e-2, 2e-3
# The activation-dtype norm rounds to DLFloat16 (9 fraction bits) after x * rsqrt and again
# after the weight, where upstream rounds once from fp32: two ulps, relative.
_RTOL_2BYTE = 2**-8


def reference_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    gemma: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """CPU mirror of ``RMSNorm.forward_native``, or ``GemmaRMSNorm``'s when ``gemma``.

    Gemma's weight enters as ``1 + w``. Both promote the weight to fp32 before the
    multiply, and the reduction and the residual add accumulate in fp32; only the result
    is cast back.
    """
    orig_dtype = x.dtype
    weight = weight.float() + 1.0 if gemma else weight.float()
    x = x.float()
    residual_out = None
    if residual is not None:
        x = x + residual.float()
        residual_out = x.to(orig_dtype)
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    normed = (x * weight).to(orig_dtype)
    return normed if residual is None else (normed, residual_out)


def _install_worker_torch_wrap() -> None:
    """Mirror ``WorkerBase.__init__``, which installs the config's torch-wrap state.

    Without it the vllm_ir torch custom op wraps the norm and the Spyre backend cannot
    lower the wrapped reduction ("Multi-arg pointwise with mixed EA"), a failure no
    engine run can hit.
    """
    import vllm.ir
    from vllm.config import get_current_vllm_config

    vllm.ir.set_default_torch_wrap(
        get_current_vllm_config().compilation_config.ir_enable_torch_wrap
    )


@pytest.fixture
def activation_norms(default_vllm_config):
    """Norms built in the test run in the activation dtype, as a model file opts them in."""
    from spyre_inference.custom_ops.rms_norm import rms_norms_in_activation_dtype

    with rms_norms_in_activation_dtype():
        yield


@pytest.mark.rmsnorm
def test_the_opt_in_covers_only_the_norms_built_inside(default_vllm_config):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm

    from spyre_inference.custom_ops.rms_norm import rms_norms_in_activation_dtype

    assert not RMSNorm(64).spyre_activation_dtype
    with rms_norms_in_activation_dtype():
        inside = [RMSNorm(64), GemmaRMSNorm(64)]
        with rms_norms_in_activation_dtype():
            pass
        inside.append(RMSNorm(64))
    assert all(norm.spyre_activation_dtype for norm in inside)
    assert not RMSNorm(64).spyre_activation_dtype
    assert not GemmaRMSNorm(64).spyre_activation_dtype


@pytest.mark.rmsnorm
def test_gemma4_builds_its_norms_in_the_activation_dtype(default_vllm_config, monkeypatch):
    """``SpyreGemma4ForCausalLM`` opts in around upstream's constructor, and only there."""
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM

    from spyre_inference.models.gemma4 import SpyreGemma4ForCausalLM

    built = []

    class _Built(Exception):
        pass

    def upstream_init(self, *, vllm_config, prefix=""):
        built.append(RMSNorm(64))
        raise _Built

    monkeypatch.setattr(Gemma4ForCausalLM, "__init__", upstream_init)
    with pytest.raises(_Built):
        SpyreGemma4ForCausalLM(vllm_config=get_current_vllm_config())

    assert built[0].spyre_activation_dtype
    assert not RMSNorm(64).spyre_activation_dtype


@pytest.mark.rmsnorm
@pytest.mark.parametrize("batch_size", [1, 8])
# Hidden sizes must be a multiple of 64 (Spyre 128-byte stick / 2 bytes fp16).
@pytest.mark.parametrize("hidden_size", [64, 128, 256, 512])
@pytest.mark.parametrize("use_residual", [False, True])
@pytest.mark.unit_smoke(rows=["True-64-1"])
def test_spyre_gemma_rmsnorm_matches_reference(
    activation_norms, batch_size, hidden_size, use_residual
):
    """SpyreGemmaRMSNorm.forward_oot on device matches the upstream fp32 reference."""
    from spyre_inference.custom_ops.gemma_rms_norm import SpyreGemmaRMSNorm

    _install_worker_torch_wrap()

    eps = 1e-6
    dtype = torch.float16
    torch.manual_seed(42)

    x = torch.randn(batch_size, hidden_size, dtype=dtype)
    residual = torch.randn(batch_size, hidden_size, dtype=dtype) if use_residual else None
    layer = SpyreGemmaRMSNorm(hidden_size, eps=eps).to(dtype)
    # The default weight is all zeros (Gemma's 1 + w == 1), which hides a dropped or
    # wrongly shaped multiply.
    layer.weight.data = torch.randn(hidden_size, dtype=dtype)
    layer.process_weights_after_loading()

    expected = reference_rms_norm(x, layer.weight.data, eps, residual, gemma=True)

    layer.to("spyre")
    actual = layer.forward_oot(x.to("spyre"), residual.to("spyre") if use_residual else None)

    if use_residual:
        expected_norm, expected_residual = expected
        actual_norm, actual_residual = actual
        torch.testing.assert_close(
            actual_norm.cpu().float(), expected_norm.float(), atol=_ATOL, rtol=_RTOL_2BYTE
        )
        torch.testing.assert_close(
            actual_residual.cpu().float(), expected_residual.float(), atol=_ATOL, rtol=_RTOL
        )
    else:
        torch.testing.assert_close(
            actual.cpu().float(), expected.float(), atol=_ATOL, rtol=_RTOL_2BYTE
        )


@pytest.mark.rmsnorm
@pytest.mark.parametrize("hidden_size", [256, 512])
def test_spyre_gemma_rmsnorm_squares_past_the_fp16_range(activation_norms, hidden_size):
    """``x * x`` beyond 65504 stays finite on the device, whose DLFloat16 reaches ~8.6e9.

    On the host the fp16 sum of squares saturates to inf and collapses ``rsqrt`` to 0, so
    the device must track the fp32 oracle and visibly disagree with the fp16 one.
    """
    from spyre_inference.custom_ops.gemma_rms_norm import SpyreGemmaRMSNorm

    _install_worker_torch_wrap()

    eps = 1e-6
    torch.manual_seed(0)
    x = (torch.randn(4, hidden_size) * 64.0).half()
    layer = SpyreGemmaRMSNorm(hidden_size, eps=eps).to(torch.float16)
    layer.weight.data = torch.zeros(hidden_size, dtype=torch.float16)
    layer.process_weights_after_loading()
    weight = layer.weight.data.clone()

    fp16_variance = x.pow(2).mean(dim=-1, keepdim=True)
    assert fp16_variance.isinf().any(), "input no longer overflows fp16; pick a larger scale"
    fp16_oracle = x * torch.rsqrt(fp16_variance + eps) * (weight + 1.0)
    fp32_oracle = reference_rms_norm(x, weight, eps, gemma=True)

    layer.to("spyre")
    actual = layer.forward_oot(x.to("spyre")).cpu().float()

    torch.testing.assert_close(actual, fp32_oracle.float(), atol=_ATOL, rtol=_RTOL_2BYTE)
    assert (actual - fp16_oracle.float()).abs().max() > 1.0


def _gemma_norm_with_weight(hidden_size, weight):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    layer = GemmaRMSNorm(hidden_size, eps=1e-6).to(torch.float16)
    layer.weight.data = weight
    return layer


@pytest.mark.rmsnorm
def test_the_loader_folds_the_gemma_weight_and_refolds_it_on_reload(activation_norms):
    """vLLM runs each module's ``process_weights_after_loading`` after every load."""
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    torch.manual_seed(0)
    weight = torch.randn(256, dtype=torch.float16)
    model = torch.nn.Sequential(_gemma_norm_with_weight(256, weight))

    finalize_model_weights(model)
    folded = model[0].spyre_weight
    assert folded.dtype == torch.float16
    assert torch.equal(folded, (weight.float() + 1.0).half())

    model[0].weight.data = weight * 2
    finalize_model_weights(model)
    assert torch.equal(model[0].spyre_weight, (weight.float() * 2 + 1.0).half())


@pytest.mark.rmsnorm
def test_the_tp_aware_gemma_norm_folds_its_weight(activation_norms):
    """The norm fuser's TPAwareGemmaRMSNorm inherits the fold from SpyreGemmaRMSNorm."""
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
    from vllm.model_executor.models.transformers.fusers.rms_norm import TPAwareGemmaRMSNorm

    from spyre_inference.custom_ops.gemma_rms_norm import SpyreTPAwareGemmaRMSNorm

    torch.manual_seed(0)
    layer = TPAwareGemmaRMSNorm(256, eps=1e-6).to(torch.float16)
    assert isinstance(layer, SpyreTPAwareGemmaRMSNorm)
    weight = torch.randn(256, dtype=torch.float16)
    layer.weight.data = weight

    finalize_model_weights(torch.nn.Sequential(layer))
    assert torch.equal(layer.spyre_weight, (weight.float() + 1.0).half())


@pytest.mark.rmsnorm
def test_an_opted_in_gemma_norm_without_the_fold_raises(activation_norms):
    """A norm the loader never folded refuses to run instead of dropping its weight.

    ``forward_oot`` before ``process_weights_after_loading``, or a parent whose
    ``quant_method`` hides the norm from ``finalize_model_weights`` (it skips such
    modules' children), would otherwise normalize with no weight multiply at all.
    """
    torch.manual_seed(0)
    layer = _gemma_norm_with_weight(256, torch.randn(256, dtype=torch.float16))
    assert layer.spyre_activation_dtype
    assert layer.spyre_weight is None

    with pytest.raises(RuntimeError, match="process_weights_after_loading"):
        layer.forward_oot(torch.randn(4, 256, dtype=torch.float16))


@pytest.mark.rmsnorm
def test_a_gemma_norm_under_a_quantized_parent_raises(activation_norms):
    """A quantized parent starves the fold hook for good, and the norm says so.

    ``finalize_model_weights`` skips the children of any module whose
    ``quant_method`` is a ``QuantizeMethodBase`` (their quant method processes
    them instead), so no reload ever folds the norm's ``1 + w`` and
    ``forward_oot`` raises rather than normalize without its weight.
    """
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    class _StubQuantMethod(QuantizeMethodBase):
        def create_weights(self, layer, *args, **kwargs):
            raise NotImplementedError

        def apply(self, layer, *args, **kwargs):
            raise NotImplementedError

    class _Quantized(torch.nn.Module):
        def __init__(self, norm):
            super().__init__()
            self.norm = norm
            self.quant_method = _StubQuantMethod()

    torch.manual_seed(0)
    layer = _gemma_norm_with_weight(256, torch.randn(256, dtype=torch.float16))
    finalize_model_weights(torch.nn.Sequential(_Quantized(layer)))
    assert layer.spyre_weight is None, "the walker folded a quantized parent's child"

    with pytest.raises(RuntimeError, match="process_weights_after_loading"):
        layer.forward_oot(torch.randn(4, 256, dtype=torch.float16))


@pytest.mark.rmsnorm
@pytest.mark.parametrize("use_residual", [False, True])
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.float32],
)
def test_gemma_rmsnorm_eager_support(default_vllm_config, dtype, use_residual):
    """Eager (uncompiled) ``forward_native`` lowers in both dtypes (torch-spyre#5495).

    Calls the undecorated upstream method so ``maybe_compile`` cannot compile it,
    which is the path ``--enforce-eager`` takes outside a block graph.
    """
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    _install_worker_torch_wrap()

    eps = 1e-6
    hidden_size = 256
    torch.manual_seed(0)

    x = torch.randn(4, hidden_size, dtype=dtype)
    residual = torch.randn(4, hidden_size, dtype=dtype) if use_residual else None
    layer = GemmaRMSNorm(hidden_size, eps=eps).to(dtype)
    layer.weight.data = torch.randn(hidden_size, dtype=dtype)

    expected = reference_rms_norm(x, layer.weight.data, eps, residual, gemma=True)

    layer.to("spyre")
    actual = GemmaRMSNorm.forward_native(
        layer, x.to("spyre"), residual.to("spyre") if use_residual else None
    )

    normed = actual[0] if use_residual else actual
    expected_norm = expected[0] if use_residual else expected
    torch.testing.assert_close(normed.cpu().float(), expected_norm.float(), atol=_ATOL, rtol=_RTOL)


@pytest.mark.rmsnorm
def test_gemma_rmsnorm_oot_dispatch(default_vllm_config):
    """Verify GemmaRMSNorm OOT registration: class swap."""
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    from spyre_inference.custom_ops.gemma_rms_norm import SpyreGemmaRMSNorm

    layer = GemmaRMSNorm(128, eps=1e-6)

    # OOT class swap: GemmaRMSNorm.__new__ should produce SpyreGemmaRMSNorm
    assert isinstance(layer, SpyreGemmaRMSNorm)

    # dispatch_forward should have selected forward_oot
    assert layer._forward_method == layer.forward_oot


@pytest.mark.rmsnorm
def test_plain_rmsnorm_oot_dispatch(default_vllm_config):
    """Plain RMSNorm swaps to SpyreRMSNorm and dispatches to its forward_oot."""
    from vllm.model_executor.layers.layernorm import RMSNorm

    from spyre_inference.custom_ops.rms_norm import SpyreRMSNorm

    layer = RMSNorm(128, eps=1e-6)

    assert isinstance(layer, SpyreRMSNorm)
    assert layer._forward_method == layer.forward_oot


@pytest.mark.rmsnorm
@pytest.mark.parametrize("hidden_size", [256, 4096])
@pytest.mark.parametrize("use_residual", [False, True])
@pytest.mark.unit_smoke(rows=["False-256"])
def test_spyre_rmsnorm_compiled_outermost_matches_reference(
    activation_norms, hidden_size, use_residual
):
    """Outside any graph, as the final norm runs, the op compiles once and is correct."""
    from spyre_inference.custom_ops.rms_norm import SpyreRMSNorm

    _install_worker_torch_wrap()

    eps = 1e-6
    torch.manual_seed(0)
    x = torch.randn(4, hidden_size, dtype=torch.float16)
    residual = torch.randn(4, hidden_size, dtype=torch.float16) if use_residual else None
    layer = SpyreRMSNorm(hidden_size, eps=eps).to(torch.float16)
    layer.weight.data = torch.randn(hidden_size, dtype=torch.float16)
    expected = reference_rms_norm(x, layer.weight.data, eps, residual)

    layer.to("spyre")
    actual = layer.forward_oot(x.to("spyre"), residual.to("spyre") if use_residual else None)

    assert layer.spyre_compiled_kernels, "the outermost call did not compile"
    pairs = zip(actual, expected) if use_residual else [(actual, expected)]
    for got, want in pairs:
        torch.testing.assert_close(got.cpu().float(), want.float(), atol=_ATOL, rtol=_RTOL_2BYTE)


def _folded_gemma_norm(hidden_size):
    layer = _gemma_norm_with_weight(hidden_size, torch.randn(hidden_size, dtype=torch.float16))
    layer.process_weights_after_loading()
    return layer


@pytest.mark.rmsnorm
@pytest.mark.parametrize("norm", ["rms", "rms_weightless", "gemma"])
def test_spyre_rmsnorm_compiles_without_an_fp32_round_trip(activation_norms, norm):
    """On Spyre the norms lower in the activation dtype; vLLM's native op converts twice."""
    from torch._inductor.utils import run_and_get_code

    from spyre_inference.custom_ops.rms_norm import SpyreRMSNorm

    if norm == "gemma":
        layer = _folded_gemma_norm(256)
    else:
        layer = SpyreRMSNorm(256, eps=1e-6, has_weight=norm == "rms").to(torch.float16)
    layer.to("spyre")
    x = torch.randn(4, 256, dtype=torch.float16).to("spyre")
    _, code = run_and_get_code(torch.compile(layer.forward_oot, dynamic=False), x)

    assert "convert_element_type" not in "\n".join(code)


@pytest.mark.rmsnorm
@pytest.mark.parametrize("shape", [(4, 1152), (4, 4, 256), (512, 1152)])
@pytest.mark.parametrize("use_residual", [False, True])
def test_spyre_gemma_rmsnorm_matches_reference_at_gemma3_shapes(
    activation_norms, shape, use_residual
):
    """Gemma-3-1b's hidden-state norms and its per-head q/k norms."""
    _install_worker_torch_wrap()

    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=torch.float16)
    residual = torch.randn(*shape, dtype=torch.float16) if use_residual else None
    layer = _folded_gemma_norm(shape[-1])
    expected = reference_rms_norm(x, layer.weight.data, 1e-6, residual, gemma=True)

    layer.to("spyre")
    actual = layer.forward_oot(x.to("spyre"), residual.to("spyre") if use_residual else None)

    pairs = zip(actual, expected) if use_residual else [(actual, expected)]
    for got, want in pairs:
        torch.testing.assert_close(got.cpu().float(), want.float(), atol=_ATOL, rtol=_RTOL_2BYTE)


@pytest.mark.rmsnorm
@pytest.mark.parametrize("shape", [(4, 2816), (4, 16, 256), (4, 8, 512)])
@pytest.mark.parametrize("has_weight", [True, False])
def test_spyre_rmsnorm_matches_reference_at_gemma4_shapes(activation_norms, shape, has_weight):
    """Gemma-4's hidden-state norms and its per-head q/k/v norms, the weightless ones too."""
    from spyre_inference.custom_ops.rms_norm import SpyreRMSNorm

    _install_worker_torch_wrap()

    eps = 1e-6
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=torch.float16)
    layer = SpyreRMSNorm(shape[-1], eps=eps, has_weight=has_weight).to(torch.float16)
    if has_weight:
        layer.weight.data = torch.randn(shape[-1], dtype=torch.float16)
    expected = reference_rms_norm(x, layer.weight.data, eps)

    layer.to("spyre")
    actual = layer.forward_oot(x.to("spyre"))

    torch.testing.assert_close(actual.cpu().float(), expected.float(), atol=_ATOL, rtol=_RTOL_2BYTE)


@pytest.mark.rmsnorm
@pytest.mark.unit_smoke
def test_spyre_rmsnorm_squares_past_the_fp16_range(activation_norms):
    """``x * x`` beyond 65504 stays finite on the device, whose DLFloat16 reaches ~8.6e9."""
    from spyre_inference.custom_ops.rms_norm import SpyreRMSNorm

    _install_worker_torch_wrap()

    eps = 1e-6
    torch.manual_seed(0)
    x = (torch.randn(4, 512) * 300.0).half()
    assert (x * x).isinf().any(), "no square overflows fp16; pick a larger scale"
    layer = SpyreRMSNorm(512, eps=eps).to(torch.float16)
    layer.weight.data = torch.randn(512, dtype=torch.float16)
    expected = reference_rms_norm(x, layer.weight.data, eps)

    layer.to("spyre")
    actual = layer.forward_oot(x.to("spyre")).cpu().float()

    torch.testing.assert_close(actual, expected.float(), atol=_ATOL, rtol=_RTOL_2BYTE)


@pytest.mark.rmsnorm
def test_spyre_rmsnorm_with_a_variance_size_runs_upstream(activation_norms):
    """A variance taken over a prefix of the channels keeps vLLM's native op."""
    from spyre_inference.custom_ops.rms_norm import SpyreRMSNorm

    _install_worker_torch_wrap()

    eps = 1e-6
    torch.manual_seed(0)
    x = torch.randn(4, 256, dtype=torch.float16)
    layer = SpyreRMSNorm(256, eps=eps, var_hidden_size=128).to(torch.float16)
    layer.weight.data = torch.randn(256, dtype=torch.float16)
    xf = x.float()
    variance = xf[..., :128].pow(2).mean(dim=-1, keepdim=True)
    expected = (xf * torch.rsqrt(variance + eps)).half().float() * layer.weight.data.float()

    layer.to("spyre")
    actual = layer.forward_oot(x.to("spyre")).cpu().float()

    torch.testing.assert_close(actual, expected, atol=_ATOL, rtol=_RTOL)


@pytest.mark.rmsnorm
@pytest.mark.parametrize("norm", ["rms", "gemma"])
def test_a_norm_no_model_opts_in_keeps_the_fp32_round_trip(default_vllm_config, norm):
    """By default upstream's fp32 op runs, and Gemma's weight is not folded."""
    from torch._inductor.utils import run_and_get_code

    from spyre_inference.custom_ops.rms_norm import SpyreRMSNorm

    _install_worker_torch_wrap()

    torch.manual_seed(0)
    if norm == "gemma":
        layer = _folded_gemma_norm(256)
        assert layer.spyre_weight is None
    else:
        layer = SpyreRMSNorm(256, eps=1e-6).to(torch.float16)
        layer.weight.data = torch.randn(256, dtype=torch.float16)
    x = torch.randn(4, 256, dtype=torch.float16)
    expected = reference_rms_norm(x, layer.weight.data, 1e-6, gemma=norm == "gemma")

    layer.to("spyre")
    actual, code = run_and_get_code(torch.compile(layer.forward_oot, dynamic=False), x.to("spyre"))

    assert "convert_element_type" in "\n".join(code)
    torch.testing.assert_close(actual.cpu().float(), expected.float(), atol=_ATOL, rtol=_RTOL)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

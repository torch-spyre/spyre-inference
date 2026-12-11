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

"""GemmaRMSNorm in the activation dtype, its ``1 + w`` folded once at load, for the models
that opt in (``rms_norms_in_activation_dtype``); otherwise upstream's fp32 op.

Gemma models (1/2/3) use GemmaRMSNorm for every normalization (input/post-attn/
pre-post-feedforward layernorms and gemma-3's per-head q_norm/k_norm). A norm that
opted in but never went through the loader raises instead of normalizing without
its weight.

References:
    - Upstream GemmaRMSNorm: vllm/model_executor/layers/layernorm.py
"""

import torch
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.models.transformers.fusers.rms_norm import TPAwareGemmaRMSNorm

from .lazy_compile import CompileOutermost, maybe_compile
from .rms_norm import activation_dtype_rms_norm, norms_in_activation_dtype
from .utils import convert


@GemmaRMSNorm.register_oot(name="GemmaRMSNorm")
class SpyreGemmaRMSNorm(CompileOutermost, GemmaRMSNorm):
    """Out-of-tree (OOT) GemmaRMSNorm implementation for IBM's Spyre."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.spyre_activation_dtype = norms_in_activation_dtype()
        self.register_buffer("spyre_weight", None, persistent=False)

    def process_weights_after_loading(self) -> None:
        if not self.spyre_activation_dtype:
            return
        # Upstream builds 1 + w in fp32 on every call; one rounding of it to the weight's
        # dtype here is the precision every other weight is stored at.
        weight = convert(self.weight.detach(), device="cpu").float() + 1.0
        self.spyre_weight = convert(weight.to(self.weight.dtype), device=self.weight.device)

    @maybe_compile(force=True)
    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not self.spyre_activation_dtype:
            return super().forward_native(x, residual)
        if self.spyre_weight is None:
            # Without the fold the norm would silently skip its weight multiply.
            # vLLM runs the hook after every load and reload, so this is forward
            # running before the loader, or a parent whose quant_method hides the
            # norm from finalize_model_weights (it skips such modules' children).
            raise RuntimeError(
                f"{type(self).__name__} runs in the activation dtype, but "
                "process_weights_after_loading never folded its 1 + w."
            )
        return activation_dtype_rms_norm(x, residual, self.spyre_weight, self.variance_epsilon)


# The norm fuser instantiates TPAwareGemmaRMSNorm and OOT dispatch keys on the concrete
# class name, so the fused norm needs its own entry.
@GemmaRMSNorm.register_oot(name="TPAwareGemmaRMSNorm")
class SpyreTPAwareGemmaRMSNorm(TPAwareGemmaRMSNorm, SpyreGemmaRMSNorm):
    """Spyre GemmaRMSNorm that reconstructs a TP-sharded input before normalizing."""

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

"""RMSNorm in the activation dtype; compiled as its own graph outside a block graph."""

import torch
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.transformers.fusers.rms_norm import TPAwareRMSNorm

from .lazy_compile import CompileOutermost, maybe_compile


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    # Six ops where vLLM's native op takes eight: the device computes in DLFloat16, whose
    # exponent range (max ~8.6e9) keeps x * x finite, so the fp32 round trip is not needed.
    x = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return x if weight is None else x * weight


@RMSNorm.register_oot(name="RMSNorm")
class SpyreRMSNorm(CompileOutermost, RMSNorm):
    @maybe_compile
    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        pass_weight = self.pass_weight if residual is None else self.pass_weight_add
        weight = self.weight.data if pass_weight else None
        if self.variance_size_override is not None or (
            weight is not None and weight.dtype != x.dtype
        ):
            return super().forward_native(x, residual)
        if residual is None:
            return _rms_norm(x, weight, self.variance_epsilon)
        x = x + residual
        return _rms_norm(x, weight, self.variance_epsilon), x


# The norm fuser instantiates TPAwareRMSNorm and OOT dispatch keys on the concrete class
# name, so the fused norm needs its own entry.
@RMSNorm.register_oot(name="TPAwareRMSNorm")
class SpyreTPAwareRMSNorm(TPAwareRMSNorm, SpyreRMSNorm):
    pass

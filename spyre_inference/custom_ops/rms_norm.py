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

"""RMSNorm in the activation dtype for the models that opt in, else upstream's fp32 op.

Compiled as its own graph outside a block graph.
"""

import contextlib
import contextvars
from collections.abc import Iterator

import torch
import torch.nn.functional as F
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.transformers.fusers.rms_norm import TPAwareRMSNorm

from .lazy_compile import CompileOutermost, maybe_compile

logger = init_logger(__name__)

_ACTIVATION_DTYPE = contextvars.ContextVar("spyre_rms_norm_activation_dtype", default=False)


@contextlib.contextmanager
def rms_norms_in_activation_dtype() -> Iterator[None]:
    """RMSNorms created inside this block skip upstream's conversion to fp32.

    This is opt-in: the device sums in 16 bits, which makes some models less accurate
    (Gemma-3-1b). Use it in a model file only after comparing that model against fp32.
    """
    logger.info_once("Building the decoder's RMSNorms in the activation dtype.")
    token = _ACTIVATION_DTYPE.set(True)
    try:
        yield
    finally:
        _ACTIVATION_DTYPE.reset(token)


def norms_in_activation_dtype() -> bool:
    """Whether a norm built now runs in the activation dtype."""
    return _ACTIVATION_DTYPE.get()


def activation_dtype_rms_norm(
    x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor | None, eps: float
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm, after the fused residual add, without vLLM's fp32 round trip.

    torch-spyre decomposes ``F.rms_norm`` in the activation dtype, six ops (five without a
    weight): DLFloat16's range (max ~8.6e9) keeps ``x * x`` finite without fp32.
    """
    if residual is not None:
        x = x + residual
        residual = x
    out = F.rms_norm(x, x.shape[-1:], weight, eps)
    return out if residual is None else (out, residual)


@RMSNorm.register_oot(name="RMSNorm")
class SpyreRMSNorm(CompileOutermost, RMSNorm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.spyre_activation_dtype = norms_in_activation_dtype()

    @maybe_compile
    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not self.spyre_activation_dtype or self.variance_size_override is not None:
            return super().forward_native(x, residual)
        pass_weight = self.pass_weight if residual is None else self.pass_weight_add
        weight = self.weight.data if pass_weight else None
        return activation_dtype_rms_norm(x, residual, weight, self.variance_epsilon)


# The norm fuser instantiates TPAwareRMSNorm and OOT dispatch keys on the concrete class
# name, so the fused norm needs its own entry.
@RMSNorm.register_oot(name="TPAwareRMSNorm")
class SpyreTPAwareRMSNorm(TPAwareRMSNorm, SpyreRMSNorm):
    pass

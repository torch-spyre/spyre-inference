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

"""Spyre OOT linear layers and the shared transposed-weight fast path.

`SpyreTransposedWeightMethod` is the common base for the Spyre linear and
lm-head quant methods: it stores each 2-D weight physically transposed as `Wᵀ`
(shape `[in, out]`, contiguous) in `process_weights_after_loading` and runs the
Spyre-fast `x @ Wᵀ` in `apply`. Subclasses parameterize the destination
attribute and an optional output-row padding (needed by the lm-head).
"""

from typing import cast

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from vllm.logger import init_logger
from vllm.model_executor.layers import linear as vllm_linear
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)

from spyre_inference import envs

logger = init_logger(__name__)

# torch-spyre#4032: on some weight shapes a short row block runs well below the rate a
# full 8 PT rows sustain. It costs a few percent elsewhere, so re-measure before widening.
_PAD_ROWS = 8
_MAX_PAD_WEIGHT = 200_000_000
_TRANSPOSE_BLOCK_ROWS = 128


def _transpose_contiguous(w: torch.Tensor) -> torch.Tensor:
    """`w.t().contiguous()`, bit-identical. PyTorch copies a 2-D transpose on one thread;
    with SPYRE_BLOCKED_TRANSPOSE a 2-D CPU `w` is copied 128 source rows at a time, which
    runs on torch's CPU threads and keeps each block's reads and writes in cache."""
    if not (
        envs.SPYRE_BLOCKED_TRANSPOSE
        and w.dim() == 2
        and w.device.type == "cpu"
        and not w.t().is_contiguous()
    ):
        return w.t().contiguous()
    out = torch.empty((w.shape[1], w.shape[0]), dtype=w.dtype, device=w.device)
    for i in range(0, w.shape[0], _TRANSPOSE_BLOCK_ROWS):
        out[:, i : i + _TRANSPOSE_BLOCK_ROWS].copy_(w[i : i + _TRANSPOSE_BLOCK_ROWS].t())
    return out


def spyre_linear_t(
    x: torch.Tensor,
    weight_t: torch.Tensor,
    bias: torch.Tensor | None,
    pad_rows: bool = False,
):
    """Linear forward with a pre-transposed weight: `x @ Wᵀ (+ bias)`.

    `weight_t` is the physically-transposed weight of shape `[in, out]`, so the
    matmul is a plain `x @ A` (the Spyre-fast layout), not `F.linear`'s `x @ Aᵀ`.

    ``pad_rows`` pads a short 2-D row block up to ``_PAD_ROWS`` and slices it
    back (torch-spyre#4032). Callers that must not pad leave it off.
    """
    rows = x.shape[0] if pad_rows and x.dim() == 2 else 0
    if 0 < rows < _PAD_ROWS:
        x = F.pad(x, (0, 0, 0, _PAD_ROWS - rows))
    out = torch.matmul(x, weight_t)
    if bias is not None:
        out = out + bias
    if 0 < rows < _PAD_ROWS:
        out = out[:rows]
    return out


class SpyreTransposedWeightMethod:
    """Shared Spyre weight handler: store `Wᵀ` (optionally row-padded) and matmul it.

    A mixin combined *before* a concrete vLLM `Unquantized*Method` (which supplies
    `create_weights` and the `QuantizeMethodBase` lineage), so `super()` calls in
    the methods below reach that concrete method via the MRO. Subclasses set:

    - `WEIGHT_T_ATTR`: layer attribute that holds the transposed weight.
      `"weight"` replaces it in place; a distinct name (e.g. `"padded_weight_t"`)
      preserves the original `weight` — required for a tied lm-head whose
      `weight` IS `embed_tokens.weight` and must keep its gather layout.
    - `ROW_ALIGN`: pad the output (row) dim up to a multiple of this before
      transposing (torch-spyre matmul work-division limit); `None` = no padding.
    """

    WEIGHT_T_ATTR: str = "weight"
    ROW_ALIGN: int | None = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        self.build_weight_t(layer, cast(torch.Tensor, layer.weight).data)

    def build_weight_t(self, layer: torch.nn.Module, w: torch.Tensor) -> None:
        """Pad and transpose `w` into `WEIGHT_T_ATTR`. `w` need not be `layer.weight`:
        a tied lm-head builds from a host copy, after the device move."""
        # A dropped pooling head (StageMissingLayer) leaves `weight` on meta;
        # transposing it would only produce an equally meta WEIGHT_T_ATTR.
        if w.is_meta:
            return
        # SpyreModelLoader loads such a weight as the transpose of an [in, out] tensor, so
        # the transpose is free.
        if w.device.type == "spyre" and self.ROW_ALIGN is None:
            layer.spyre_row_padding = 0
            setattr(layer, self.WEIGHT_T_ATTR, Parameter(w.t().contiguous(), requires_grad=False))
            return

        padding = (-w.shape[0]) % self.ROW_ALIGN if self.ROW_ALIGN else 0
        layer.spyre_row_padding = padding
        if padding:
            padded = F.pad(w, (0, 0, 0, padding))
            logger.warning_once(
                "%s: weights padded from %d to %d (torch-spyre limitation) "
                "expect numerical differences to upstream vLLM.",
                layer.__class__.__name__,
                w.shape[0],
                padded.shape[0],
            )
            w = padded

        # Store transposed (`[in, out]`, contiguous) so the forward GEMM is the
        # Spyre-fast `x @ A`. The transpose is a copy unless `w.t()` is already
        # contiguous (a single row, or a transposed view). Loaded weights never are,
        # so a distinct WEIGHT_T_ATTR leaves the source `weight` untouched.
        setattr(layer, self.WEIGHT_T_ATTR, Parameter(_transpose_contiguous(w), requires_grad=False))

    def _pad_short_rows(self, layer: torch.nn.Module) -> bool:
        return False

    def project_padded(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``apply`` before it drops the ``ROW_ALIGN`` pad columns."""
        return spyre_linear_t(
            x,
            getattr(layer, self.WEIGHT_T_ATTR),
            bias,
            pad_rows=self._pad_short_rows(layer),
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.project_padded(layer, x, bias)
        padding = cast(int, layer.spyre_row_padding)
        if padding:
            # Drop the trailing pad columns; the slice lowers on-device eagerly
            # (torch-spyre #3578 honors the storage offset). Index from the end
            # so a batched `[..., T, out]` input slices output features rather
            # than the sequence dim.
            out = out[..., :-padding]
        return out


class SpyreUnquantizedLinearMethod(SpyreTransposedWeightMethod, UnquantizedLinearMethod):
    """Unquantized linear method: store `Wᵀ` in place and matmul it (torch-spyre #3512).

    Uses the shared base defaults (`WEIGHT_T_ATTR="weight"`, no padding), so the
    forward GEMM is the Spyre-fast `x @ Wᵀ` instead of `F.linear`'s `x @ Aᵀ`.
    """


class SpyrePaddedRowsLinearMethod(SpyreUnquantizedLinearMethod):
    """Pads a partial row block to `_PAD_ROWS`; set on every merged-column layer."""

    def _pads(self, layer: torch.nn.Module) -> bool:
        return cast(torch.Tensor, getattr(layer, self.WEIGHT_T_ATTR)).numel() <= _MAX_PAD_WEIGHT

    def _pad_short_rows(self, layer: torch.nn.Module) -> bool:
        return self._pads(layer)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        if self._pads(layer):
            logger.warning_once(
                "%s: short row blocks padded to %d rows (torch-spyre#4032) "
                "expect numerical differences to upstream vLLM.",
                layer.__class__.__name__,
                _PAD_ROWS,
            )


_upstream_apply_flattened = vllm_linear.apply_flattened


def _apply_flattened(fn, x):
    # Upstream views back with -1, which torch-spyre's _unflatten_mm_to_bmm cannot compile.
    if not isinstance(x, torch.Tensor) or x.ndim <= 2 or not x.is_contiguous():
        return _upstream_apply_flattened(fn, x)
    out = fn(x.view(-1, x.shape[-1]))
    return out.view(*x.shape[:-1], out.shape[-1])


vllm_linear.apply_flattened = _apply_flattened  # ty: ignore[invalid-assignment]


class _SpyreTransposedLinearMixin:
    """Swaps in `LINEAR_METHOD` for unquantized linear layers.

    Mixed in before a concrete vLLM linear class so `super().__init__` builds the
    layer normally; we then replace the unquantized method with the transposed
    one. Quantized layers keep their own method: FP8 uses
    ``SpyreFp8LinearKernel`` (``spyre.scaled_mm``). The transpose fast path only
    applies to unquantized weights.
    """

    LINEAR_METHOD: type[SpyreUnquantizedLinearMethod] = SpyreUnquantizedLinearMethod

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(self.quant_method, UnquantizedLinearMethod):
            self.quant_method = self.LINEAR_METHOD()


@ColumnParallelLinear.register_oot(name="ColumnParallelLinear")
class SpyreColumnParallelLinear(_SpyreTransposedLinearMixin, ColumnParallelLinear):
    """OOT ColumnParallelLinear storing `Wᵀ` for the Spyre-fast GEMM."""


@MergedColumnParallelLinear.register_oot(name="MergedColumnParallelLinear")
class SpyreMergedColumnParallelLinear(_SpyreTransposedLinearMixin, MergedColumnParallelLinear):
    """OOT MergedColumnParallelLinear (e.g. gate_up_proj) storing `Wᵀ`."""

    LINEAR_METHOD = SpyrePaddedRowsLinearMethod


@RowParallelLinear.register_oot(name="RowParallelLinear")
class SpyreRowParallelLinear(_SpyreTransposedLinearMixin, RowParallelLinear):
    """OOT RowParallelLinear (e.g. o_proj, down_proj) storing `Wᵀ`."""


@ReplicatedLinear.register_oot(name="ReplicatedLinear")
class SpyreReplicatedLinear(_SpyreTransposedLinearMixin, ReplicatedLinear):
    """OOT ReplicatedLinear storing `Wᵀ` for the Spyre-fast GEMM."""


@QKVParallelLinear.register_oot(name="QKVParallelLinear")
class SpyreQKVParallelLinear(_SpyreTransposedLinearMixin, QKVParallelLinear):
    """OOT QKVParallelLinear for IBM's Spyre device.

    The fused QKV output is returned whole; the model splits it on-device with
    the unmodified `qkv.split(...)` idiom. BertSelfAttention is the exception:
    `models.bert.split_bert_qkv` splits its weight on the host instead.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert not self.gather_output, (
            f"{self.__class__.__name__} requires gather_output=False; "
            "all_gather is not yet supported on Spyre"
        )

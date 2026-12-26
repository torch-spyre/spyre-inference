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

"""On-card verify reductions for speculative decoding.

Per verify step, each Spyre card reduces its vocab shard of the target model's logits
to the top-``TOPK`` (value, global-id) pairs per row and the per-row log-sum-exp: about
130 KB across TP4 instead of the 67 MB full logits, the input side of a fast rejection
test. Wiring this into the serving path is a later unit; this module is self-contained.

Everything on the card is formulated on ``torch.topk`` with both outputs, which the
device probes matched to CPU exactly at the production shard widths; the direct
``max``/``argmax`` lowering is broken there (see ``_shard_reductions``). With tensor
parallel each rank packs its reductions (``pack_reductions``), the messages gather on
the host, and ``combine_reductions`` merges them: the global top-k by an explicit
(value desc, global id asc) order -- not ``torch.topk``, whose tie order is
unspecified -- and the LSE as the logsumexp of the per-shard partials. The tie order
is exact for cross-shard ties and for within-shard ties that do not straddle the
shard's own k boundary, where ``torch.topk`` drops an arbitrary subset of the tied
candidates before the merge ever sees them.
"""

from collections.abc import Callable

import torch
from vllm.logger import init_logger
from vllm.platforms import current_platform

from spyre_inference import envs

logger = init_logger(__name__)

# 64 because torch-spyre's topk crashes at k=128 on the pinned dev963 (fix #7346 is
# past our pin) and is silently wrong above 128 on every build (torch-spyre#7315).
# After the torch-spyre pin bumps past #7346: raise to 128 and re-run
# probes/probe_l6g.py on the pod. Never exceed 128.
TOPK = 64


def enabled() -> bool:
    """Kill switch: on unless ``SPYRE_DEVICE_REDUCTIONS=0``."""
    return envs.SPYRE_DEVICE_REDUCTIONS


def _shard_reductions(
    logits: torch.Tensor, real_columns: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each row's top-k (value, local id) pairs over this shard's real columns, and the
    row's log-sum-exp over them: ``([rows, k], [rows, k], [rows])``. The pad columns
    (logit 0.0) are masked to -inf rather than sliced off, as in ``_shard_argmax``:
    the real-vocab boundary need not sit on the tensor's 64-column alignment.

    NaN needs no on-card flag: NaN sorts first in topk, so a NaN row surfaces as NaN
    in ``values[:, 0]`` and the host detects it."""
    real = torch.where(real_columns, logits, float("-inf"))
    values, ids = torch.topk(real, k, dim=-1)
    # The direct max/argmax lowering hits a SymInt divmod bug at production shapes,
    # probes v7/v8; topk passes everywhere.
    m = values[:, :1]
    lse = (real - m).exp().sum(dim=-1).log() + m.squeeze(-1)
    return values, ids, lse


# One compiled graph per k, built on first use. The compilation mode cannot be sampled
# here: a module-level function has no construction point inside the vLLM config
# context, which is gone by warmup. So spyre tensors compile even under
# --enforce-eager, like the attention kernels' module-level graphs, and CPU tensors --
# any host fallback, and the CPU tests -- run the raw kernel.
_kernels: dict[int, Callable] = {}


def shard_reductions(
    logits: torch.Tensor, real_columns: torch.Tensor, k: int = TOPK
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_shard_reductions`` as its own compiled graph, the way ``maybe_compile`` serves
    ``_shard_argmax``: an enclosing graph inlines the raw kernel, the card goes through
    ``torch.compile``. Warmup calls this at every warmed logits width, so no serving
    step compiles mid-flight.

    An all-pad mask (``num_real <= 0``, as ``_tp_greedy_ids`` guards) returns -inf
    values, zero ids and a -inf LSE without compiling: the raw kernel's max-shifted
    LSE would be NaN for a row with no real columns."""
    rows = logits.shape[0]
    if not bool(real_columns.any()):
        return (
            logits.new_full((rows, k), float("-inf")),
            torch.zeros(rows, k, dtype=torch.int64),
            logits.new_full((rows,), float("-inf")),
        )
    if torch.compiler.is_compiling() or logits.device.type != "spyre":
        return _shard_reductions(logits, real_columns, k)
    kernel = _kernels.get(k)
    if kernel is None:
        from spyre_inference.v1.worker import compile_guard

        compile_guard.watch(_shard_reductions, "device_reductions._shard_reductions")
        # dynamic=False is mandatory: the Spyre backend rejects SymInt shapes.
        kernel = torch.compile(
            _shard_reductions,
            backend=current_platform.simple_compile_backend,
            fullgraph=True,
            dynamic=False,
        )
        _kernels[k] = kernel
    return kernel(logits, real_columns, k)


def pack_reductions(
    local: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    start: int,
    rows: int,
    k: int = TOPK,
) -> torch.Tensor:
    """This rank's ``[rows + 1, 2k + 1]`` float64 message: each row's k values, its k
    ids offset by the shard's global ``start``, and its LSE, then a status row, 1 when
    ``local`` ran. Never raises, so every rank reaches the gather even when its device
    op fails. float64 holds fp16 values, int64 ids and the LSE exactly."""
    packed = torch.zeros(rows + 1, 2 * k + 1, dtype=torch.float64)
    try:
        values, ids, lse = local()
        packed[:rows, :k] = values.to(torch.float64)
        packed[:rows, k : 2 * k] = ids.to(torch.float64) + start
        packed[:rows, 2 * k] = lse.to(torch.float64)
        packed[rows, 0] = 1.0
    except Exception:
        logger.warning("The device reductions failed on this tensor-parallel rank.", exc_info=True)
    return packed


def combine_reductions(
    gathered: list[torch.Tensor], rows: int, k: int = TOPK
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``([rows, k]`` values, ``[rows, k]`` global ids, ``[rows]`` LSE) from every
    rank's ``pack_reductions`` message, as a full-vocab reduction would give. The
    global top-k per row is picked by (value desc, global id asc) -- an explicit
    deterministic ordering, not ``torch.topk``, because tie order must be exact; it
    holds for cross-shard ties and for within-shard ties that do not straddle the
    shard's own k boundary, an inherent ``torch.topk`` limit -- and the LSE is the
    logsumexp of the per-shard partials: LSE(a union b) = log(exp(lse_a) + exp(lse_b)).
    Shards cover increasing global-id ranges.

    A row with a non-finite result -- a NaN candidate on any shard (NaN sorts first in
    topk, so it is that shard's first value), or an LSE the fp16 exp-sum overflowed to
    +inf -- is NaN in the values and the LSE (ids 0): the caller falls back to the
    host path, failing closed. An all-pad shard's -inf candidates and LSE partial are
    legitimate: -inf never wins the merge and exp(-inf) drops the partial."""
    stacked = torch.stack(gathered)
    if not bool((stacked[:, rows, 0] == 1.0).all()):
        raise RuntimeError("The device reductions failed on a tensor-parallel rank.")
    values = stacked[:, :rows, :k]
    ids = stacked[:, :rows, k : 2 * k].to(torch.int64)
    lse = torch.logsumexp(stacked[:, :rows, 2 * k], dim=0)
    first = values[:, :, 0]
    bad = (first.isnan() | (first == float("inf"))).any(dim=0) | ~torch.isfinite(lse)
    # The candidates per row in rank order, then (value desc, id asc): ordered by id,
    # a stable descending value sort keeps the lowest id among equal values.
    flat_values = values.permute(1, 0, 2).reshape(rows, -1)
    flat_ids = ids.permute(1, 0, 2).reshape(rows, -1)
    by_id = flat_ids.argsort(dim=-1, stable=True)
    ordered_values = flat_values.gather(1, by_id)
    ordered_ids = flat_ids.gather(1, by_id)
    top = ordered_values.argsort(dim=-1, descending=True, stable=True)[:, :k]
    return (
        ordered_values.gather(1, top).masked_fill(bad.unsqueeze(-1), float("nan")),
        ordered_ids.gather(1, top).masked_fill(bad.unsqueeze(-1), 0),
        lse.masked_fill(bad, float("nan")),
    )

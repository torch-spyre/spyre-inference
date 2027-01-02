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
test. The serving path wires this into its verify steps; the module stays self-contained.

Everything on the card is formulated on ``torch.topk`` with both outputs; the direct
``max``/``argmax`` lowering hits a SymInt divmod bug at production shapes (see
``_shard_reductions``). The serving composition is proven in real serving and guarded
at every startup by the host-reference cross-check (``crosscheck``); the early
synthetic probes of the bare op at fp16 did not transfer to it. With tensor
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
from spyre_inference.v1.sample import device_common

logger = init_logger(__name__)

# 64 because torch-spyre's topk crashes at k=128 at the largest production shapes on
# the pinned build (observed in the production verification; fix #7346 is past our
# pin). After the torch-spyre pin bumps past #7346: raise to 128 and re-verify in
# real serving. Never exceed 128.
TOPK = 64


def enabled() -> bool:
    """Kill switch: on unless ``SPYRE_DEVICE_REDUCTIONS=0``."""
    return envs.SPYRE_DEVICE_REDUCTIONS


def temperature_scale(temperature: torch.Tensor) -> torch.Tensor:
    """The divisor for each row: temperature 0 is greedy (unscaled; only its top id is
    read), any positive temperature scales the logits before the reduction."""
    return torch.where(temperature > 0, temperature, torch.ones_like(temperature))


def _shard_reductions(
    logits: torch.Tensor,
    real_columns: torch.Tensor,
    k: int,
    temperature: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each row's top-k (value, local id) pairs over this shard's real columns, and the
    row's log-sum-exp over them: ``([rows, k], [rows, k], [rows])``. The pad columns
    (logit 0.0) are masked to -inf rather than sliced off, as in ``_shard_argmax``:
    the real-vocab boundary need not sit on the tensor's 64-column alignment.

    With ``temperature`` (one value per row), each row is divided by its temperature
    in float32 before top-k and LSE, so the reduce is over ``softmax(logits / T)`` as
    upstream's rejection sampler sees it; a temperature-0 row stays unscaled.

    NaN needs no on-card flag: NaN sorts first in topk, so a NaN row surfaces as NaN
    in ``values[:, 0]`` and the host detects it."""
    real = torch.where(real_columns, logits, float("-inf"))
    if temperature is not None:
        scale = temperature_scale(temperature.to(torch.float32)).unsqueeze(-1)
        real = real.to(torch.float32) / scale
    values, ids = torch.topk(real, k, dim=-1)
    # The direct max/argmax lowering hits a SymInt divmod bug at production shapes,
    # probes v7/v8. topk's serving composition is guarded by the warmup cross-check
    # (``crosscheck``); synthetic fp16 probes of the bare op did not transfer to it.
    m = values[:, :1]
    lse = (real - m).exp().sum(dim=-1).log() + m.squeeze(-1)
    return values, ids, lse


# One compiled graph per (k, has temperature), built on first use. The compilation mode
# cannot be sampled here: a module-level function has no construction point inside the
# vLLM config context, which is gone by warmup. So spyre tensors compile even under
# --enforce-eager, like the attention kernels' module-level graphs, and CPU tensors --
# any host fallback, and the CPU tests -- run the raw kernel.
_kernels: dict[tuple[int, bool], Callable] = {}


def shard_reductions(
    logits: torch.Tensor,
    real_columns: torch.Tensor,
    k: int = TOPK,
    temperature: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_shard_reductions`` as its own compiled graph, the way ``maybe_compile`` serves
    ``_shard_argmax``: an enclosing graph inlines the raw kernel, the card goes through
    ``torch.compile``. Warmup calls this at every warmed logits width, so no serving
    step compiles mid-flight.

    ``temperature`` is a per-row tensor on ``logits``' device, or None for no scaling.
    Both TP1 and TP>1 call this same kernel; the TP path packs and combines its
    already-scaled values and LSE unchanged.

    An all-pad mask (``num_real <= 0``, as ``_tp_greedy_ids`` guards) returns -inf
    values, zero ids and a -inf LSE without compiling: the raw kernel's max-shifted
    LSE would be NaN for a row with no real columns."""
    rows = logits.shape[0]
    if not bool(real_columns.any()):
        dtype = torch.float32 if temperature is not None else logits.dtype
        return (
            logits.new_full((rows, k), float("-inf"), dtype=dtype),
            torch.zeros(rows, k, dtype=torch.int64),
            logits.new_full((rows,), float("-inf"), dtype=dtype),
        )
    if torch.compiler.is_compiling() or logits.device.type != "spyre":
        return _shard_reductions(logits, real_columns, k, temperature)
    key = (k, temperature is not None)
    kernel = _kernels.get(key)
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
        _kernels[key] = kernel
    return kernel(logits, real_columns, k, temperature)


# The LSE cross-check tolerance: fp16 reduction drift measures at ~2e-2 (the
# production verification's full-width synthetic diff), corruption at whole
# units. 0.1 sits between with margin on both sides.
_CROSSCHECK_LSE_ATOL = 0.1


def crosscheck(
    logits: torch.Tensor,
    values: torch.Tensor,
    lse: torch.Tensor,
    num_real: int,
    k: int = TOPK,
    *,
    soft_cap: float | None = None,
    value_atol: float | None = None,
    temperature: torch.Tensor | None = None,
) -> tuple[bool, str]:
    """Whether the card's shard reductions match a host reference computed from
    the same logits: the warmup's fail-closed guard.

    ``logits`` are the raw head output the card reduced (device-to-host copied
    by the caller -- before any cap the card applied), ``values``/``lse`` its
    ``shard_reductions`` output, and ``num_real`` the count of real (unpadded)
    leading columns this rank reduces. With ``soft_cap`` set, the host reference
    applies ``forward``'s cap to the raw logits first, so the check covers the
    card's cap itself, not just the reduction of whatever the card produced.
    With ``temperature`` (per-row host values, temperature 0 = greedy unscaled),
    the reference divides each row by its temperature in float32 first.

    The values compare as sorted per-row multisets -- any correct top-k
    selection from the same tensor yields the same values, so a duplicated or
    missing entry fails, while tie-reordered ids (deliberately not compared)
    pass. Uncapped and unscaled, the comparison is exact. Capped, the card's tanh
    legitimately drifts from the host's (up to ~6e-2 on fp16 mid-range logits);
    temperature-scaled rows carry the card's fp32 rounding (~4e-3 measured). So the
    values compare within ``value_atol`` (default 0.1 capped, 0.01 temperature-scaled,
    both divided by the smallest positive temperature, 0 unscaled) -- a wrong
    selection's values still sit far below the true top-k, so gross corruption fails
    while near-tie drift passes. The LSE compares within a tolerance that separates
    fp16 reduction drift from corruption, also widened by the smallest positive
    temperature. Returns ``(ok, detail)`` with the offending diffs named in the
    detail for the log.
    """
    rows = logits.shape[0]
    if rows == 0:
        return True, "no rows"
    if value_atol is None:
        if soft_cap is not None:
            value_atol = 0.1
        elif temperature is not None:
            value_atol = 0.01
        else:
            value_atol = 0.0
    x = logits
    if soft_cap is not None:
        x = torch.tanh(x / soft_cap) * soft_cap
    lse_atol = _CROSSCHECK_LSE_ATOL
    if temperature is not None:
        scale = temperature_scale(temperature.to(torch.float32)).reshape(-1, 1)
        x = x.to(torch.float32) / scale
        positive = temperature.to(torch.float32)
        positive = positive[positive > 0]
        if positive.numel():
            min_temp = float(positive.min())
            value_atol = value_atol / min_temp if value_atol > 0 else 0.0
            lse_atol = _CROSSCHECK_LSE_ATOL / min(1.0, min_temp)
    real = torch.arange(x.shape[-1]) < num_real
    masked = x.masked_fill(~real, float("-inf"))
    hv, _ = torch.topk(masked, k, dim=-1)
    value_diff = max(
        float((torch.sort(values[r]).values.float() - torch.sort(hv[r]).values.float()).abs().max())
        for r in range(rows)
    )
    if value_atol > 0.0:
        ok_values = all(
            torch.allclose(torch.sort(values[r]).values, torch.sort(hv[r]).values, atol=value_atol)
            for r in range(rows)
        )
    else:
        ok_values = all(
            torch.equal(torch.sort(values[r]).values, torch.sort(hv[r]).values) for r in range(rows)
        )
    hlse = torch.logsumexp(masked.to(torch.float32), dim=-1)
    got = lse.to(torch.float32)
    both_inf = (hlse == float("-inf")) & (got == float("-inf"))
    diff = torch.where(both_inf, torch.zeros_like(hlse), (got - hlse).abs())
    max_diff = float(diff.max())
    ok_lse = bool(diff.max() <= lse_atol)
    detail = (
        f"values {'match' if ok_values else 'DIFFER'} (atol {value_atol}, "
        f"max diff {value_diff:.4g}), max LSE diff {max_diff:.4g} "
        f"(atol {lse_atol})"
    )
    return ok_values and ok_lse, detail


def pack_reductions(
    local: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    start: int,
    rows: int,
    k: int = TOPK,
) -> torch.Tensor:
    """This rank's ``[rows + 1, 2k + 1]`` float64 message: each row's k values, its k
    ids offset by the shard's global ``start``, and its LSE, then a status row, 1 when
    ``local`` ran. Once the message is allocated it never raises, so every rank reaches
    the gather even when its device op fails; float64 holds fp16 values, int64 ids and
    the LSE exactly."""

    def fill(packed: torch.Tensor) -> None:
        values, ids, lse = local()
        packed[:rows, :k] = values.to(torch.float64)
        packed[:rows, k : 2 * k] = ids.to(torch.float64) + start
        packed[:rows, 2 * k] = lse.to(torch.float64)

    return device_common.pack_status(
        fill,
        rows,
        2 * k + 1,
        "The device reductions failed on this tensor-parallel rank.",
        log=logger,
    )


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
    device_common.check_status(
        stacked, rows, "The device reductions failed on a tensor-parallel rank."
    )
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

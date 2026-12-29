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

import functools
import math

import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from spyre_inference import envs
from spyre_inference.v1.sample import device_greedy

from .lazy_compile import CompileOutermost, maybe_compile
from .parallel_lm_head import SpyreUnquantizedLMHeadMethod
from .utils import convert
from .vocab_parallel_embedding import promote_tied_lm_head


def fp32_soft_cap(logits: torch.Tensor, soft_cap: float) -> torch.Tensor:
    """``soft_cap * tanh(logits / soft_cap)`` in fp32, the order ``forward`` applies it in under
    SPYRE_SOFTCAP_DEVICE_GREEDY. A new fp32 tensor: the fp16 input is left as it was."""
    return logits.float().div_(soft_cap).tanh_().mul_(soft_cap)


@functools.cache
def soft_cap_order_window(soft_cap: float) -> tuple[float, float]:
    """``(lo, hi)``: the fp32 soft-cap is strictly increasing over every finite fp16 value in
    ``[lo, hi]``, the widest such window around 0, found by trying every fp16 value. A row
    whose largest logit is in ``(lo, hi]`` keeps its argmax under the cap: every other
    logit is smaller and maps lower, and one at ``lo`` or below maps no higher than ``lo``,
    which is below the largest. fp16 has 63,488 finite values, so this is exhaustive."""
    bits = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16)
    x = bits.view(torch.float16)
    x = torch.unique(x[torch.isfinite(x)].float())  # sorted; -0 and +0 are one value
    y = fp32_soft_cap(x.half(), soft_cap)
    zero = int(torch.searchsorted(x, torch.tensor(0.0)))
    flat = (y[1:] <= y[:-1]).nonzero().flatten()  # i: x[i] and x[i + 1] map to the same value
    above, below = flat[flat >= zero], flat[flat < zero]
    hi = x[int(above[0])] if len(above) else x[-1]
    lo = x[int(below[-1]) + 1] if len(below) else x[0]
    return float(lo), float(hi)


@LogitsProcessor.register_oot(name="LogitsProcessor")
class SpyreLogitsProcessor(CompileOutermost, LogitsProcessor):
    def forward(self, lm_head, hidden_states, embedding_bias=None, skip_gather=False):
        """Upstream's, except that under SPYRE_SOFTCAP_DEVICE_GREEDY a soft-cap is applied in
        fp32 instead of the logits' fp16, where tanh ties distinct logits."""
        if self.soft_cap is None or self.logits_as_input or not envs.SPYRE_SOFTCAP_DEVICE_GREEDY:
            return super().forward(lm_head, hidden_states, embedding_bias, skip_gather)
        logits = self._get_logits(hidden_states, lm_head, embedding_bias, skip_gather)
        if logits is None:
            return None
        logits = fp32_soft_cap(logits, self.soft_cap)
        if self.scale != 1.0:
            logits *= self.scale
        return logits

    def greedy_supported(self) -> bool:
        """Whether the argmax of the head's raw logits is the argmax of ``forward``'s.

        ``forward`` may only rescale them in a way that keeps every order and every tie.
        An fp16 soft-cap does not: tanh saturates in fp16 and ties distinct logits, which
        the host then breaks at the lowest index. Under SPYRE_SOFTCAP_DEVICE_GREEDY the cap
        is fp32 and keeps every order inside ``soft_cap_order_window``, which
        ``greedy_token_ids`` checks per step. Nor does a scale other than 1 or a power of
        two below it: the fp16 multiply rounds, and can tie distinct logits too. A power of
        two below 1 is exact down to fp16's normal range, and cannot overflow.
        """
        return (
            not self.logits_as_input
            and (self.soft_cap is None or envs.SPYRE_SOFTCAP_DEVICE_GREEDY)
            and 0 < self.scale <= 1
            and math.frexp(self.scale)[0] == 0.5
        )

    def greedy_token_ids(
        self, lm_head, hidden_states, embedding_bias=None, suppressed: tuple[int, ...] = ()
    ) -> torch.Tensor:
        """``[B]`` token ids on the host: the argmax of ``forward``'s logits, taken on the
        card, so only the ids are copied back. Only for a processor where
        ``greedy_supported`` holds. ``suppressed`` ids never win (a wrapper that fills them
        with -inf after this processor, as gemma-4's multimodal class does)."""
        promote_tied_lm_head(lm_head)
        if lm_head.tp_size > 1:
            return self._tp_greedy_ids(lm_head, hidden_states, embedding_bias, suppressed)
        logits = self._aligned_head_logits(lm_head, hidden_states, embedding_bias)
        real_columns = self._real_columns(logits, self.org_vocab_size, 0, suppressed)
        if self.soft_cap is None:
            return convert(self._argmax(logits, real_columns), device="cpu")
        values, ids = self._shard_argmax(logits, real_columns)
        if self._keeps_order(convert(values, device="cpu").reshape(-1, 1)):
            return convert(ids, device="cpu")
        # A top logit outside the window: the host takes the argmax of the capped logits.
        return self._host_argmax(convert(logits, device="cpu"), real_columns.cpu())

    def _keeps_order(self, row_values: torch.Tensor) -> bool:
        """True when the soft-cap keeps each row's argmax: ``row_values`` is ``[B, shards]``
        of shard maxima (NaN for a row with a NaN, which the argmax takes either way)."""
        if self.soft_cap is None:
            return True
        lo, hi = soft_cap_order_window(float(self.soft_cap))
        values = row_values.double()
        top = torch.nan_to_num(values, nan=float("-inf")).amax(dim=-1)
        return bool(((top > lo) & (top <= hi) | values.isnan().any(dim=-1)).all())

    def _host_argmax(self, logits: torch.Tensor, real_columns: torch.Tensor) -> torch.Tensor:
        """The argmax of ``forward``'s logits for these head outputs, on the host."""
        assert self.soft_cap is not None
        capped = fp32_soft_cap(logits, float(self.soft_cap))
        if self.scale != 1.0:
            capped *= self.scale
        return torch.argmax(torch.where(real_columns, capped, float("-inf")), dim=-1)

    @maybe_compile
    def _argmax(self, logits: torch.Tensor, real_columns: torch.Tensor) -> torch.Tensor:
        """Each row's argmax over the real vocab columns. The pad columns are logit 0 and
        could win; they are masked to -inf rather than sliced off, as in ``_shard_argmax``:
        the padded width is 64-aligned, the real vocab (49155 for Granite) need not be."""
        return torch.argmax(torch.where(real_columns, logits, float("-inf")), dim=-1)

    def _tp_greedy_ids(
        self, lm_head, hidden_states, embedding_bias, suppressed: tuple[int, ...] = ()
    ) -> torch.Tensor:
        """Each rank takes the argmax over its own vocab shard on the card; only ``[B]``
        values and ids cross ranks, gathered on the host, instead of the full logits."""
        shard = lm_head.shard_indices
        start = shard.org_vocab_start_index
        # The same real-column bound as the single-card path and upstream's gathered logits.
        num_real = min(shard.org_vocab_end_index, self.org_vocab_size) - start
        rows = hidden_states.shape[0]

        def local() -> tuple[torch.Tensor, torch.Tensor]:
            if num_real <= 0:
                # All padding: ids past every real one, so -inf ties never pick them.
                return torch.full((rows,), float("-inf")), torch.zeros(rows, dtype=torch.int64)
            logits = self._aligned_head_logits(lm_head, hidden_states, embedding_bias)
            real_columns = self._real_columns(logits, num_real, start, suppressed)
            values, ids = self._shard_argmax(logits, real_columns)
            return convert(values, device="cpu"), convert(ids, device="cpu")

        packed = device_greedy.pack_shard(local, start, rows)
        tp = get_tp_group()
        gathered = [torch.empty_like(packed) for _ in range(tp.world_size)]
        dist.all_gather(gathered, packed, group=tp.cpu_group)  # ty: ignore[possibly-missing-attribute]
        ids = device_greedy.combine_shards(gathered, rows)
        maxima = torch.stack([g[:rows, 0] for g in gathered], dim=1)
        if self.soft_cap is None or self._keeps_order(maxima):
            return ids
        # Every rank sees the same gathered maxima, so every rank takes this path together.
        logits = self.forward(lm_head, hidden_states, embedding_bias)
        real = torch.arange(logits.shape[-1]) < self.org_vocab_size
        if suppressed:
            real[list(suppressed)] = False
        return torch.argmax(torch.where(real.reshape(1, -1), logits, float("-inf")), dim=-1)

    def _aligned_head_logits(self, lm_head, hidden_states, embedding_bias) -> torch.Tensor:
        # TODO(torch-spyre#2214): drop once a stick dim can pad by whole sticks; the
        # 64-aligned width (Granite: 769 sticks) splits over the cores only along the rows.
        method = lm_head.quant_method
        # A head with no pad columns shares the host path's graph.
        if (
            isinstance(method, SpyreUnquantizedLMHeadMethod)
            and getattr(lm_head, "spyre_row_padding", 0)
            and (self.head_dtype is None or self.head_dtype == hidden_states.dtype)
        ):
            return method.apply_aligned(lm_head, hidden_states, bias=embedding_bias)
        return LogitsProcessor._apply_head(self, lm_head, hidden_states, embedding_bias)

    def _real_columns(
        self, logits: torch.Tensor, num_real: int, start: int = 0, suppressed: tuple[int, ...] = ()
    ) -> torch.Tensor:
        """``[1, width]`` bool, True on this shard's real vocab columns, on the logits'
        device, minus ``suppressed`` global ids (this shard starts at global id ``start``).
        Built once per shape: a host upload, not an op in the argmax graph."""
        key = (logits.shape[-1], num_real, start, suppressed, logits.device)
        cache = self.__dict__.setdefault("_greedy_real_columns", {})
        if key not in cache:
            real = torch.arange(logits.shape[-1]) < num_real
            local = [i - start for i in suppressed if 0 <= i - start < num_real]
            if local:
                real[local] = False
            cache[key] = real.reshape(1, -1).to(logits.device)
        return cache[key]

    @maybe_compile
    def _shard_argmax(
        self, logits: torch.Tensor, real_columns: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each row's argmax over this shard's real columns, and its value: NaN when the
        row has one, as ``combine_shards`` needs. The index is #5901's argmax; NaN is
        flagged here rather than left to the card's ``amax``, which does not promise it.

        The pad columns are masked to -inf rather than sliced off: the card's reductions
        over a slice that ends off its 64-column alignment are not exact (``amax`` returns
        a finite floor, not -inf, for a row whose real logits are all -inf)."""
        real = torch.where(real_columns, logits, float("-inf"))
        ids = torch.argmax(real, dim=-1)
        number = real.abs() <= float("inf")  # False only for NaN
        has_nan = torch.amax((~number).to(real.dtype), dim=-1) > 0
        top = torch.amax(torch.where(number, real, float("-inf")), dim=-1)
        return torch.where(has_nan, float("nan"), top), ids

    def _apply_head(self, lm_head, hidden_states, embedding_bias=None):
        """Project through the lm_head, then D2H the logits on the single-card path.

        The head's ``SpyreUnquantizedLMHeadMethod.apply`` returns logits on Spyre so the
        TP all_gather in ``_gather_logits`` (which also D2Hs) can run on-device.
        Upstream only calls ``_gather_logits`` when ``tp_size > 1``, so with a
        single card the logits would otherwise stay on Spyre and the sampler's
        ``logits.to(torch.float32)`` crashes torch-spyre's ``copy_from_d2d``.
        Move them to CPU here so downstream sampling always gets CPU logits.
        """
        # A model may hand us its embedding table as the head; give it a padded `Wᵀ`
        # on the first call, where the head's identity is finally unambiguous.
        promote_tied_lm_head(lm_head)

        logits = super()._apply_head(lm_head, hidden_states, embedding_bias)
        if lm_head.tp_size <= 1:
            logits = convert(logits, device="cpu")
        return logits

    @maybe_compile
    def _all_gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return tensor_model_parallel_all_gather(logits)

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        # `Platform.use_all_gather()` is constant-True on Spyre, so the gather is always the
        # all-gather form; compiled it lowers to `spyre::all_gather_async`, then D2H for sampling.
        if envs.SPYRE_LOGITS_CPU_GATHER:
            return self._cpu_all_gather_logits(logits)
        return convert(self._all_gather_logits(logits), device="cpu")

    @staticmethod
    def _cpu_all_gather_logits(logits: torch.Tensor) -> torch.Tensor:
        # The device-to-host copy converts every fp16 element on the host, so copying one
        # vocab shard per rank is cheaper than a full-vocab copy on every rank.
        tp = get_tp_group()
        shard = convert(logits, device="cpu").contiguous()
        shards = [torch.empty_like(shard) for _ in range(tp.world_size)]
        dist.all_gather(shards, shard, group=tp.cpu_group)  # ty: ignore[possibly-missing-attribute]
        return torch.cat(shards, dim=-1)

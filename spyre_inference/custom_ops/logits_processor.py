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

import math

import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from spyre_inference import envs
from spyre_inference.v1.sample import device_greedy, device_random, device_reductions

from .lazy_compile import CompileOutermost, maybe_compile
from .utils import convert
from .vocab_parallel_embedding import promote_tied_lm_head


@LogitsProcessor.register_oot(name="LogitsProcessor")
class SpyreLogitsProcessor(CompileOutermost, LogitsProcessor):
    def forward(self, lm_head, hidden_states, embedding_bias=None, skip_gather=False):
        """An all-random batch leaves its logits on the card.

        The runner draws there and copies back ids. Every other batch takes the
        host path, which copies the full rows in ``_apply_head``. Soft-cap and
        scale run here, before the draw, as they do after ``_get_logits`` upstream.
        Under TP each rank keeps its own vocab shard on the card; the draw gathers
        the per-rank winners on the host.
        """
        if device_random.sampling_active() and not skip_gather and not self.logits_as_input:
            promote_tied_lm_head(lm_head)
            logits = LogitsProcessor._apply_head(self, lm_head, hidden_states, embedding_bias)
            logits = self._cap_on_device(logits)
            if self.scale != 1.0:
                logits = logits * self.scale
            return logits
        return super().forward(lm_head, hidden_states, embedding_bias, skip_gather)

    def unsupported_reason(self, reductions: bool) -> str | None:
        """Why the device sampling paths cannot decide on this processor's logits,
        or None when they can: the named form of the two gates below, so a refused
        arming says why in the warmup log instead of staying silent.

        A soft-cap is not a refusal: every device path applies ``forward``'s cap on
        the card (``_cap_on_device``), so the capped logits -- not the raw ones --
        are what the argmax and the reductions see. The warmup cross-check guards
        that card cap against the host's."""
        if self.logits_as_input:
            return "the logits are an input"
        if not 0 < self.scale <= 1 or math.frexp(self.scale)[0] != 0.5:
            return f"the logit scale is {self.scale}"
        if reductions and self.scale != 1.0:
            return f"the logit scale is {self.scale}"
        return None

    def greedy_supported(self) -> bool:
        """Whether the argmax of the device paths' logits is the argmax of ``forward``'s.

        ``forward`` may only rescale them in a way that keeps every order and every tie.
        A soft-cap rescales them, so the device paths apply it on the card first
        (``_cap_on_device``) and the warmup cross-check guards the card's cap against
        the host's. A scale other than 1 or a power of two below it cannot be applied
        that way: the fp16 multiply rounds, and can tie distinct logits too. A power of
        two below 1 is exact down to fp16's normal range, and cannot overflow.
        """
        return self.unsupported_reason(False) is None

    def reductions_supported(self) -> bool:
        """Whether the verify reductions see exactly the logits ``forward`` returns.

        ``greedy_supported``'s power-of-two scale keeps every argmax, but it moves
        every logprob -- the rejection test compares them -- so the reduced path
        needs the logits it reduces to be the final ones: scale 1. The soft-cap is
        applied on the card (``_cap_on_device``), so a capped model's reductions
        see its own capped logits, as ``forward`` returns."""
        return self.unsupported_reason(True) is None

    def _device_logits(self, lm_head, hidden_states, embedding_bias=None):
        """The capped logits on the card for a device sampling path bypassing forward."""
        promote_tied_lm_head(lm_head)
        logits = LogitsProcessor._apply_head(self, lm_head, hidden_states, embedding_bias)
        return self._cap_on_device(logits)

    def _cap_on_device(self, logits: torch.Tensor) -> torch.Tensor:
        """``forward``'s soft-cap, applied where a device path bypasses ``forward``.

        The three-op form matches ``forward`` exactly (divide, tanh, multiply); the
        cap must run BEFORE the reductions' pad masking (``tanh(-inf / cap) * cap``
        is a finite -cap, which would un-mask pad lanes) and never inside
        ``_apply_head`` itself (``forward`` calls that too, and would cap twice).
        """
        if self.soft_cap is None:
            return logits
        return torch.tanh(logits / self.soft_cap) * self.soft_cap

    def verify_reductions(self, lm_head, hidden_states, embedding_bias=None, temperature=None):
        """``(values, ids, lse, logits)``: unit 1's on-card verify reductions per row
        of the head's logits, and those device logits (this rank's shard at TP > 1)
        for the full-row fallback's row transfer. The logits never reach the host
        here. ``temperature``, when given, is a per-row tensor on the logits' device:
        each row reduces ``logits / T`` (temperature 0 stays unscaled). Only for a
        processor where ``reductions_supported`` holds."""
        rows = hidden_states.shape[0]
        if lm_head.tp_size <= 1:
            logits = self._device_logits(lm_head, hidden_states, embedding_bias)
            values, ids, lse = device_reductions.shard_reductions(
                logits,
                self._real_columns(logits, self.org_vocab_size),
                temperature=temperature,
            )
            # Same-dtype D2H, then the cast on the host: a cast riding a device
            # copy is silently wrong (probes/probe_row_d2h.py P7/P8). The card's
            # topk returns its indices as floats, so the host restores the
            # integer ids, as combine_reductions does for the TP path.
            return (
                convert(values, device="cpu").to(torch.float32),
                convert(ids, device="cpu").to(torch.int64),
                convert(lse, device="cpu").to(torch.float32),
                logits,
            )
        shard = lm_head.shard_indices
        start = shard.org_vocab_start_index
        num_real = min(shard.org_vocab_end_index, self.org_vocab_size) - start
        stashed: list[torch.Tensor] = []

        def local():
            # The head and a tied table's promotion run inside the pack: a rank-local
            # failure lands in the status row instead of skipping the gather the other
            # ranks joined, and combine_reductions fails every rank alike.
            logits = self._device_logits(lm_head, hidden_states, embedding_bias)
            values, ids, lse = device_reductions.shard_reductions(
                logits, self._real_columns(logits, num_real), temperature=temperature
            )
            # The pack converts to float64 on the host; the D2H stays same-dtype.
            stashed.append(logits)
            return (
                convert(values, device="cpu"),
                convert(ids, device="cpu"),
                convert(lse, device="cpu"),
            )

        packed = device_reductions.pack_reductions(local, start, rows)
        tp = get_tp_group()
        gathered = [torch.empty_like(packed) for _ in range(tp.world_size)]
        dist.all_gather(gathered, packed, group=tp.cpu_group)  # ty: ignore[possibly-missing-attribute]
        values, ids, lse = device_reductions.combine_reductions(gathered, rows)
        return values.to(torch.float32), ids, lse.to(torch.float32), stashed[0]

    def greedy_token_ids(self, lm_head, hidden_states, embedding_bias=None) -> torch.Tensor:
        """``[B]`` token ids on the host: the argmax of ``forward``'s logits, taken on the
        card, so only the ids are copied back. Only for a processor where
        ``greedy_supported`` holds."""
        promote_tied_lm_head(lm_head)
        if lm_head.tp_size > 1:
            return self._tp_greedy_ids(lm_head, hidden_states, embedding_bias)
        logits = LogitsProcessor._apply_head(self, lm_head, hidden_states, embedding_bias)
        logits = self._cap_on_device(logits)
        real_columns = self._real_columns(logits, self.org_vocab_size)
        return convert(self._argmax(logits, real_columns), device="cpu")

    @maybe_compile
    def _argmax(self, logits: torch.Tensor, real_columns: torch.Tensor) -> torch.Tensor:
        """Each row's argmax over the real vocab columns. The pad columns are logit 0 and
        could win; they are masked to -inf rather than sliced off, as in ``_shard_argmax``:
        the padded width is 64-aligned, the real vocab (49155 for Granite) need not be."""
        return torch.argmax(torch.where(real_columns, logits, float("-inf")), dim=-1)

    def _tp_greedy_ids(self, lm_head, hidden_states, embedding_bias) -> torch.Tensor:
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
            logits = LogitsProcessor._apply_head(self, lm_head, hidden_states, embedding_bias)
            logits = self._cap_on_device(logits)
            values, ids = self._shard_argmax(logits, self._real_columns(logits, num_real))
            return convert(values, device="cpu"), convert(ids, device="cpu")

        packed = device_greedy.pack_shard(local, start, rows)
        tp = get_tp_group()
        gathered = [torch.empty_like(packed) for _ in range(tp.world_size)]
        dist.all_gather(gathered, packed, group=tp.cpu_group)  # ty: ignore[possibly-missing-attribute]
        return device_greedy.combine_shards(gathered, rows)

    def _real_columns(self, logits: torch.Tensor, num_real: int) -> torch.Tensor:
        """``[1, width]`` bool, True on this shard's real vocab columns, on the logits'
        device. Built once per shape: a host upload, not an op in the argmax graph."""
        key = (logits.shape[-1], num_real, logits.device)
        cache = self.__dict__.setdefault("_greedy_real_columns", {})
        if key not in cache:
            real = torch.arange(logits.shape[-1]) < num_real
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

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
from spyre_inference.v1.sample import device_greedy, device_random

from .lazy_compile import CompileOutermost, maybe_compile
from .parallel_lm_head import SpyreUnquantizedLMHeadMethod
from .utils import convert
from .vocab_parallel_embedding import promote_tied_lm_head


@LogitsProcessor.register_oot(name="LogitsProcessor")
class SpyreLogitsProcessor(CompileOutermost, LogitsProcessor):
    def forward(self, lm_head, hidden_states, embedding_bias=None, skip_gather=False):
        """An all-random batch leaves its logits on the card.

        The runner draws there and copies back ids. Every other batch takes the
        host path, which copies the full rows in ``_apply_head``. Soft-cap and
        scale run here, before the draw, as they do after ``_get_logits`` upstream.
        """
        if (
            device_random.sampling_active()
            and not skip_gather
            and not self.logits_as_input
            and lm_head.tp_size <= 1
        ):
            promote_tied_lm_head(lm_head)
            # The 2,048-aligned head output, as device greedy takes it: it splits over all the
            # cores where the 64-aligned width does not. The pad columns are masked in the draw.
            logits = self._aligned_head_logits(lm_head, hidden_states, embedding_bias)
            return self._cap_and_scale(logits)
        return super().forward(lm_head, hidden_states, embedding_bias, skip_gather)

    def _cap_and_scale(self, logits: torch.Tensor) -> torch.Tensor:
        """Soft-cap and scale, as upstream's ``_get_logits`` applies them after the head."""
        if self.soft_cap is not None:
            logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            logits = logits * self.scale
        return logits

    def random_token_ids(
        self, lm_head, hidden_states, temperature, seeds, positions
    ) -> torch.Tensor:
        """``[B]`` host token ids for a temperature draw at tensor parallel. Each rank draws
        over its own vocab shard with noise from its own key, and only each row's max score
        and global id cross ranks, gathered on the host. Gumbel-max over the shards is the
        draw over the full vocab, as independent noise per column makes it exact."""
        promote_tied_lm_head(lm_head)
        shard = lm_head.shard_indices
        start = shard.org_vocab_start_index
        num_real = min(shard.org_vocab_end_index, self.org_vocab_size) - start
        rows = hidden_states.shape[0]
        tp = get_tp_group()

        def local() -> tuple[torch.Tensor, torch.Tensor]:
            if num_real <= 0:
                # All padding: ids past every real one, so -inf ties never pick them.
                return torch.full((rows,), float("-inf")), torch.zeros(rows, dtype=torch.int64)
            # Built here, not before: a rank whose keys fail still has to reach the gather.
            keys = device_random.row_keys(seeds, positions, tp.world_size, tp.rank_in_group)
            logits = self._cap_and_scale(self._aligned_head_logits(lm_head, hidden_states, None))
            values, ids = device_random.shard_sample(
                logits,
                self._pad_columns(logits, num_real),
                temperature,
                keys,
                compile_kernel=self.spyre_compile_enabled,
            )
            return convert(values, device="cpu"), convert(ids, device="cpu")

        packed = device_greedy.pack_shard(local, start, rows)
        gathered = [torch.empty_like(packed) for _ in range(tp.world_size)]
        dist.all_gather(gathered, packed, group=tp.cpu_group)  # ty: ignore[possibly-missing-attribute]
        return device_greedy.combine_shards(gathered, rows)

    def _pad_columns(self, logits: torch.Tensor, num_real: int) -> torch.Tensor:
        """``[width]`` bool, True on the columns past this shard's real vocab, on the logits'
        device. Built once per shape: a host upload, not an op in the draw's graph."""
        key = (logits.shape[-1], num_real, logits.device)
        cache = self.__dict__.setdefault("_random_pad_columns", {})
        if key not in cache:
            cache[key] = device_random.padding_mask(logits.shape[-1], num_real, logits.device)
        return cache[key]

    def greedy_supported(self) -> bool:
        """Whether the argmax of the head's raw logits is the argmax of ``forward``'s.

        ``forward`` may only rescale them in a way that keeps every order and every tie.
        A soft-cap does not: tanh saturates in fp16 and ties distinct logits, which the
        host then breaks at the lowest index. Nor does a scale other than 1 or a power of
        two below it: the fp16 multiply rounds, and can tie distinct logits too. A power of
        two below 1 is exact down to fp16's normal range, and cannot overflow.
        """
        return (
            not self.logits_as_input
            and self.soft_cap is None
            and 0 < self.scale <= 1
            and math.frexp(self.scale)[0] == 0.5
        )

    def greedy_token_ids(self, lm_head, hidden_states, embedding_bias=None) -> torch.Tensor:
        """``[B]`` token ids on the host: the argmax of ``forward``'s logits, taken on the
        card, so only the ids are copied back. Only for a processor where
        ``greedy_supported`` holds."""
        promote_tied_lm_head(lm_head)
        if lm_head.tp_size > 1:
            return self._tp_greedy_ids(lm_head, hidden_states, embedding_bias)
        logits = self._aligned_head_logits(lm_head, hidden_states, embedding_bias)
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
            logits = self._aligned_head_logits(lm_head, hidden_states, embedding_bias)
            values, ids = self._shard_argmax(logits, self._real_columns(logits, num_real))
            return convert(values, device="cpu"), convert(ids, device="cpu")

        packed = device_greedy.pack_shard(local, start, rows)
        tp = get_tp_group()
        gathered = [torch.empty_like(packed) for _ in range(tp.world_size)]
        dist.all_gather(gathered, packed, group=tp.cpu_group)  # ty: ignore[possibly-missing-attribute]
        return device_greedy.combine_shards(gathered, rows)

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
        Move them to CPU here. The device-random ``forward`` bypasses this and
        leaves the rows on the card.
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

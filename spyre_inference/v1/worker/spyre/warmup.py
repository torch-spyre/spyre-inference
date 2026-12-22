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

"""MRV2: V2 warmup driver (vllm/v1/worker/gpu_worker.py:Worker.compile_or_warm_up_model).

Decoder dummies skip attention and publish null KV slots; pooling dummies keep
attention on; a separate pass then records attention over attn_groups and runs the
sampler dummy. plan() is kept apart from run() so the dummy-call list can be asserted
without executing a model.

MRV2 only allows skip_attn together with is_profile, and is_profile skips
cudagraph_manager.dispatch() and builds the dummy batch unpadded, so plan() picks
already-bucketed token counts itself.
"""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from vllm.config import CompilationMode, VllmConfig
from vllm.distributed.ec_transfer import get_ec_transfer, has_ec_transfer
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces_base import VllmModelForPooling
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.v1.worker.gpu.attn_utils import FastPrefillBatchMetadata
from vllm.v1.worker.gpu.input_batch import InputBatch

from spyre_inference import envs
from spyre_inference.models._vision_encoder import SpyreVisionEncoderMixin
from spyre_inference.v1.attention import attn_layer
from spyre_inference.v1.attention.backends.spyre_attn import (
    SpyreAttentionMetadataBuilder,
    allocate_staging_buffers,
)
from spyre_inference.v1.attention.backends.spyre_encoder_attn import encoder_inline_active
from spyre_inference.v1.attention.warmup import record_attention_graphs
from spyre_inference.v1.core.vision_slices import SpyreVisionSliceConnector
from spyre_inference.v1.pool import select_rows
from spyre_inference.v1.pool.warmup import warm_pooler_row_widths
from spyre_inference.v1.sample import device_greedy
from spyre_inference.v1.worker.compile_granularity import compile_granularity
from spyre_inference.v1.worker.parallel_precompile import precompile_in_workers
from spyre_inference.v1.worker.spyre.model_wrapper import (
    _SpyreModelWrapper,
    unwrap_model,
    warm_greedy_ids,
    warm_sample_row_gathers,
)
from spyre_inference.v1.worker.spyre.spec_decode import SpyreDFlashSpeculator
from spyre_inference.v1.worker.spyre_encoder_graph import SpyreEncoderGraphManager
from spyre_inference.v1.worker.spyre_shape_bucketer import (
    SpyreShapeBucketer,
    encoder_shape_tables,
    logits_row_buckets,
)

if TYPE_CHECKING:
    from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2

logger = init_logger(__name__)


@dataclass(frozen=True)
class DummyCall:
    """One _dummy_run() invocation in the warmup plan. Upstream's _dummy_run splits the
    tokens over min(num_tokens, max_num_reqs) requests itself."""

    num_tokens: int
    skip_attn: bool


def plan(runner: "SpyreModelRunnerV2") -> list[DummyCall]:
    """Build the ordered list of dummy calls warmup makes, without running any."""
    max_reqs = runner.max_num_reqs
    is_pooling = runner.is_pooling_model
    bucketer = SpyreShapeBucketer.for_config(runner.vllm_config)
    if bucketer is None or (is_pooling and runner.model_config.enforce_eager):
        sizes = [min(max(16, max_reqs), runner.max_num_tokens)]
    else:
        # Largest first: Inductor's caches benefit from seeing the most complex shape first.
        sizes = sorted(bucketer.bucket_sizes, reverse=True)
    return [DummyCall(n, skip_attn=not is_pooling) for n in sizes]


def _dummy_run(runner: "SpyreModelRunnerV2", num_tokens: int, skip_attn: bool):
    """MRV2's _dummy_run, D2H'ing for upstream's host gather but returning a pooling
    model's raw device output: a CPU round trip changes the Spyre layout."""
    if skip_attn:
        # MRV2 builds no slot mappings with skip_attn, but the block graph's KV write
        # needs a target, or warmup traces a graph serving never runs.
        attn_layer.publish_null_slots(num_tokens)
    wrapper = cast(_SpyreModelWrapper, runner.model)
    model = wrapper._model
    outputs = []

    def capture(*args, **kwargs):
        outputs.append(model(*args, **kwargs))
        return outputs[-1]

    if wrapper._keep_outputs_on_device:
        object.__setattr__(wrapper, "_model", capture)
    try:
        with wrapper.outputs_on_host():
            hidden_states, sample_hidden_states = runner._dummy_run(
                num_tokens, skip_attn=skip_attn, is_profile=True
            )
    finally:
        object.__setattr__(wrapper, "_model", model)
    if outputs and hidden_states is not None and hidden_states.numel() > 0:
        hidden_states = outputs[0]
    return hidden_states, sample_hidden_states


def _warm_pooling(runner: "SpyreModelRunnerV2", hidden_states: torch.Tensor) -> None:
    assert runner.pooling_runner is not None
    runner.pooling_runner.dummy_pooler_run(hidden_states)
    if not runner.pooling_on_spyre:
        return
    rectangles = list(encoder_shape_tables(runner.vllm_config).rectangles)
    pooler = cast(VllmModelForPooling, runner.get_model()).pooler
    warm_pooler_row_widths(
        pooler,
        hidden_states,
        rectangles,
        runner.max_num_reqs,
    )
    if rectangles:
        # pool_rows_for's re-compaction gather keeps the buffer's row count.
        packed = select_rows(hidden_states, torch.zeros(hidden_states.shape[0], dtype=torch.int64))
        # LAST and token poolers read the re-compacted output, whose layout can differ.
        warm_pooler_row_widths(pooler, packed, rectangles, runner.max_num_reqs)


@contextmanager
def _max_model_len_at_least(runner: "SpyreModelRunnerV2", num_tokens: int):
    previous = runner.max_model_len
    runner.max_model_len = max(previous, num_tokens)
    try:
        yield
    finally:
        runner.max_model_len = previous


def _warm_encoder_inline_paths(runner: "SpyreModelRunnerV2", bodies: set[int]) -> None:
    """One block graph per rectangle of a warmed body, plus the opaque-attention one.

    With attention traced into the block graph, it specialises on the rectangle, so a
    body-shape dummy only covers whichever rectangle its own batch landed on.
    """
    forced_plan = getattr(runner.model_state, "forced_plan", None)
    if forced_plan is None or not encoder_inline_active():
        return
    tables = encoder_shape_tables(runner.vllm_config)
    for extent, width in sorted(tables.rectangles, reverse=True):
        body = extent * width
        if body in bodies:
            # A serving step pads up to the body, past num_reqs * max_model_len, which
            # _dummy_run clamps to (CLIP text: 77 tokens, a 128x1 rectangle).
            with forced_plan(rect=(extent, width)), _max_model_len_at_least(runner, body):
                _dummy_run(runner, body, skip_attn=False)
    for body, groups in tables.tier_groups:
        if groups and body in bodies:
            with forced_plan(ragged=True):
                _dummy_run(runner, body, skip_attn=False)


def _warm_encoder_embed_gather(runner: "SpyreModelRunnerV2", bodies: set[int]) -> None:
    """prepare_inputs_embeds' grid gather, which no dummy run reaches."""
    if not runner.supports_mm_inputs:
        return
    rects = {
        extent * width for extent, width in encoder_shape_tables(runner.vllm_config).rectangles
    }
    buffer = runner.model_state.encoder_runner.inputs_embeds
    for rows in sorted(rects & bodies):
        buffer[:rows].copy_(select_rows(buffer[:rows], torch.zeros(rows, dtype=torch.int64)))


def _warm_multimodal(runner: "SpyreModelRunnerV2", sizes: list[int]) -> None:
    """The input embedding at every body size.

    A dummy run hands the model the staging buffer instead of producing it through
    embed_input_ids. No tower runs here: an eager one compiles per op on first use, a
    SpyreVisionEncoderMixin one per budget in _record_vision_graphs.
    """
    if not runner.supports_mm_inputs:
        return
    wrapper = cast(_SpyreModelWrapper, runner.model)
    mm_config = runner.model_config.multimodal_config
    if not runner.model_config.is_encoder_decoder and not (
        mm_config is not None and mm_config.mm_encoder_only
    ):
        for n in sizes:
            # int32 to match upstream's input_ids buffer; 0 is an id every vocab holds.
            wrapper.embed_input_ids(torch.zeros(n, dtype=torch.int32))


def _record_vision_graphs(runner: "SpyreModelRunnerV2", sizes: list[int]) -> None:
    """A SpyreVisionEncoderMixin tower compiles per token budget, then serves through the
    encoder runner's graph manager.

    Not keyed on cudagraph_mm_encoder, which also gates GPU-only memory profiling.
    """
    model = runner.get_model()
    if not runner.supports_mm_inputs or not isinstance(model, SpyreVisionEncoderMixin):
        return
    budget = MultiModalBudget(runner.vllm_config, runner.mm_registry, enable_cache=False)
    # The processor's largest item, as upstream computes it for the scheduler's budget.
    model.max_tokens_per_item = max(budget.mm_max_toks_per_item[m] for m in model.vision_modalities)
    model.max_items_per_step = max(
        budget.mm_max_items_per_batch[m] for m in model.vision_modalities
    )
    # The platform sets float16 for every engine run; the field is typed wider.
    dtype = cast(torch.dtype, runner.model_config.dtype)
    model.compile_vision_graphs()
    encoder_runner = runner.model_state.encoder_runner
    encoder_runner.cudagraph_manager = SpyreEncoderGraphManager(
        runner.vllm_config, runner.spyre_device, dtype, model
    )
    encoder_runner.cudagraph_manager.capture(graph_pool=None)
    if has_ec_transfer() and isinstance(connector := get_ec_transfer(), SpyreVisionSliceConnector):
        connector.bind_encoder(encoder_runner.cudagraph_manager, runner.device)
    wrapper = cast(_SpyreModelWrapper, runner.model)
    image_rows = [torch.zeros(1, model.out_hidden_size, dtype=dtype)]
    # An image step stages at least two rows (see _SpyreModelWrapper.embed_input_ids).
    for n in sizes:
        if n < 2:
            continue
        is_multimodal = torch.zeros(n, dtype=torch.bool)
        is_multimodal[0] = True
        wrapper.embed_input_ids(
            torch.zeros(n, dtype=torch.int32), image_rows, is_multimodal=is_multimodal
        )


def _record_attention(runner: "SpyreModelRunnerV2") -> None:
    if runner.compilation_config.mode is CompilationMode.NONE:
        logger.info("Attention graph recording disabled (CompilationMode.NONE)")
        return
    builders: dict[str, SpyreAttentionMetadataBuilder] = {}
    # The target's groups also list the draft layers; the draft's builders serve them.
    draft_groups = getattr(runner.speculator, "attn_groups", [])
    for groups in runner.attn_groups + draft_groups:
        for group in groups:
            builder = group.metadata_builders[0] if group.metadata_builders else None
            if isinstance(builder, SpyreAttentionMetadataBuilder):
                builders.update(dict.fromkeys(group.layer_names, builder))
    causal_by_layer = dict.fromkeys(builders, True)
    # Suffix decoding has no draft model.
    draft = getattr(runner.speculator, "model", None)
    if draft is not None:
        causal_by_layer.update(
            zip(draft.get_draft_kv_cache_layer_names(), draft.get_draft_attn_causal(), strict=True)
        )
    record_attention_graphs(
        runner.compilation_config.static_forward_context,
        runner.spyre_kv_caches,
        builders,
        causal_by_layer=causal_by_layer,
    )


def _warm_logits_widths(
    runner: "SpyreModelRunnerV2", widest: torch.Tensor, greedy: bool = False
) -> bool:
    """The wrapper pads compute_logits onto these widths, so the lm_head and the sampler
    compile one graph per width here instead of on first use.

    With ``greedy``, the device argmax compiles per width too. Only the main process passes
    it: at TP > 1 the device path runs a host all_gather, which the precompile pool replaces
    with stand-ins. Returns whether device greedy is still usable."""
    wrapper = cast(_SpyreModelWrapper, runner.model)
    for rows in sorted(wrapper._logits_row_buckets, reverse=True):
        if rows <= widest.shape[0]:
            runner._dummy_sampler_run(widest[:rows])
            if greedy:
                greedy = warm_greedy_ids(wrapper, widest[:rows])
        else:
            # Wider than any sampled batch: the prompt-logprobs chunk, which only goes
            # through compute_logits, never the sampler.
            wrapper.compute_logits(widest.new_zeros(rows, widest.shape[1]))
    return greedy


@contextmanager
def _fast_prefill_armed_dummies(runner: "SpyreModelRunnerV2") -> Iterator[None]:
    """Arm the dummy batches as ``FastPrefillHelper.prepare`` arms real ones: upstream's
    ``make_dummy`` leaves them unarmed, so no dummy reaches the reduced cross-decoder."""
    original = vars(InputBatch)["make_dummy"]

    def make_dummy_armed(cls, num_reqs, num_tokens, input_buffers, **kwargs):
        batch = original.__func__(cls, num_reqs, num_tokens, input_buffers, **kwargs)
        indices = batch.logits_indices.cpu()
        padded = runner.cudagraph_manager.bucket(num_reqs)
        buf = indices[-1].expand(max(padded, num_reqs)).clone()
        buf[:num_reqs] = indices
        batch.fast_prefill = FastPrefillBatchMetadata(
            logits_indices_padded=buf,
            num_logits_indices=num_reqs,
            max_logits_per_req=1,
        )
        return batch

    InputBatch.make_dummy = classmethod(make_dummy_armed)  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        InputBatch.make_dummy = original


def _fast_prefill_grid(
    body_buckets: list[int], bucket: Callable[[int], int], max_num_reqs: int
) -> list[tuple[int, int]]:
    """(T, requests) for one armed step per reachable (T, P)."""
    # An armed step has a prefill, so at most T - 1 logits rows; P is their bucket and can
    # reach T (20 decodes and a 5-token prefill: T = 25 -> 32, P = 21 -> 32).
    grid = []
    for t in body_buckets:
        reqs_per_rows = {bucket(n): n for n in range(1, min(max_num_reqs, t - 1) + 1)}
        grid += [(t, n) for n in reqs_per_rows.values()]
    return grid


def _warm_fast_prefill(runner: "SpyreModelRunnerV2", body_buckets: list[int]) -> None:
    # A dummy batch has min(tokens, max_num_reqs) requests, so the cap sets P.
    prev_max_reqs = runner.max_num_reqs
    grid = _fast_prefill_grid(body_buckets, runner.cudagraph_manager.bucket, prev_max_reqs)
    try:
        with _fast_prefill_armed_dummies(runner):
            for tokens, num_reqs in grid:
                runner.max_num_reqs = num_reqs
                _dummy_run(runner, tokens, skip_attn=False)
    finally:
        runner.max_num_reqs = prev_max_reqs


def _precompile_in_workers(runner: "SpyreModelRunnerV2", calls: list[DummyCall], row_widths):
    """The dummy runs once more, first, with their graphs compiled in forked workers."""
    wrapper = cast(_SpyreModelWrapper, runner.model)

    def trace(pool) -> bool:
        widest = None
        for call in calls:
            hidden_states, sample_hidden_states = _dummy_run(
                runner, call.num_tokens, call.skip_attn
            )
            warm_sample_row_gathers(wrapper, hidden_states, row_widths)
            if pool.submitted == 0:
                return True  # a restart: the first bucket found every graph cached
            if widest is None:
                widest = sample_hidden_states
        if widest is not None:
            _warm_logits_widths(runner, widest)
        return False

    def warm_regions() -> None:
        # The regions behind the opaque MoE op compile when a block runs, which a stand-in
        # block never does.
        from spyre_inference.moe import warm_opaque_regions

        warm_opaque_regions(
            unwrap_model(runner.model), [c.num_tokens for c in calls], runner.spyre_device
        )

    return precompile_in_workers(trace, warm_regions)


@contextmanager
def _set_spyre_compilation_settings(config: VllmConfig):
    """Spyre's Inductor settings for the duration of warmup."""
    import torch._inductor.config as torch_inductor_config

    inductor_config = config.compilation_config.inductor_compile_config
    freezing_value = torch_inductor_config.freezing
    try:
        if inductor_config.get("max_autotune", False):
            # Freezing folds per-block weights into each block's graph, defeating
            # artifact sharing. Warn rather than override an explicit max_autotune.
            if compile_granularity() == "block" and not config.model_config.enforce_eager:
                logger.warning(
                    "max_autotune enables Inductor freezing, which folds per-block "
                    "weights into each block's graph and defeats per-block artifact "
                    "sharing. Compile time will grow with layer count."
                )
            torch_inductor_config.freezing = True
        yield
    finally:
        torch_inductor_config.freezing = freezing_value


def run(runner: "SpyreModelRunnerV2") -> None:
    """Execute plan(runner), then record attention and the sampler dummy."""
    allocate_staging_buffers(runner.compilation_config.static_forward_context, runner.spyre_device)
    runner.device_greedy_ready = False
    greedy = (
        envs.SPYRE_DEVICE_GREEDY
        and runner.pooling_runner is None
        and device_greedy.model_supported(unwrap_model(runner.model))
    )
    calls = plan(runner)
    logger.info("MRV2 warmup: %d dummy runs %s", len(calls), [c.num_tokens for c in calls])
    t0 = time.time()
    # Under inference_mode like MRV2's execute_model: grad mode is a guard on every
    # compiled graph, so warming outside it misses each one at serving time.
    bucketer = SpyreShapeBucketer.for_config(runner.vllm_config)
    row_widths = (
        []
        if bucketer is None
        else logits_row_buckets(
            bucketer.bucket_sizes, runner.max_num_reqs, runner.num_speculative_steps
        )
    )
    check = None
    with _set_spyre_compilation_settings(runner.vllm_config), torch.inference_mode():
        if (
            envs.SPYRE_PARALLEL_WARMUP_PRECOMPILE > 0
            and runner.pooling_runner is None
            and not runner.model_config.enforce_eager  # nothing for the workers to compile
        ):
            check = _precompile_in_workers(runner, calls, row_widths)
        widest = None
        for call in calls:
            hidden_states, sample_hidden_states = _dummy_run(
                runner, call.num_tokens, call.skip_attn
            )
            if runner.pooling_runner is not None:
                _warm_pooling(runner, hidden_states)
                continue
            greedy = warm_sample_row_gathers(
                cast(_SpyreModelWrapper, runner.model), hidden_states, row_widths, greedy
            )
            if widest is None:
                widest = sample_hidden_states
        if check is not None:
            # Before the paths the pool pass does not trace, so its counts are the pool's.
            # The logits widths come after it: at TP > 1 their copies of the gathered logits
            # follow a collective the pool replaces with stand-ins, so the pool never reaches
            # them.
            check.finish()
        if widest is not None:
            greedy = _warm_logits_widths(runner, widest, greedy)
        if row_widths and runner.fast_prefill is not None:
            # row_widths is empty without a bucketer.
            _warm_fast_prefill(runner, cast(SpyreShapeBucketer, bucketer).bucket_sizes)
        if isinstance(runner.speculator, SpyreDFlashSpeculator):
            runner.speculator.warm_draft_batches()
        if runner.pooling_runner is not None and not runner.model_config.enforce_eager:
            _warm_encoder_inline_paths(runner, {c.num_tokens for c in calls})
            _warm_encoder_embed_gather(runner, {c.num_tokens for c in calls})
        if not runner.model_config.enforce_eager:
            _warm_multimodal(runner, [c.num_tokens for c in calls])
        # The bench tooling (vllm-bench-serve's collect.py) parses this line.
        logger.info("Warmup complete in %.3fs for %d buckets.", time.time() - t0, len(calls))
        if runner.spyre_kv_caches:
            _record_attention(runner)
        if not runner.model_config.enforce_eager:
            _record_vision_graphs(runner, [c.num_tokens for c in calls])
    runner.device_greedy_ready = bool(greedy) and widest is not None
    logger.info("MRV2 warmup done in %.3fs.", time.time() - t0)

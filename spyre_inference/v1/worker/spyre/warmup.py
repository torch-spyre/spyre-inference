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
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
from vllm.config import CompilationMode, VllmConfig
from vllm.distributed import get_tp_group
from vllm.distributed.ec_transfer import get_ec_transfer, has_ec_transfer
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.interfaces_base import VllmModelForPooling
from vllm.multimodal.encoder_budget import MultiModalBudget

from spyre_inference import envs
from spyre_inference.custom_ops.utils import convert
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
from spyre_inference.v1.sample import (
    device_common,
    device_greedy,
    device_random,
    device_reductions,
    device_verify,
)
from spyre_inference.v1.worker.compile_granularity import compile_granularity
from spyre_inference.v1.worker.parallel_precompile import precompile_in_workers
from spyre_inference.v1.worker.spyre.model_wrapper import (
    _SpyreModelWrapper,
    unwrap_model,
    warm_greedy_ids,
    warm_sample_row_gathers,
)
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


def _warm_shard_reductions(wrapper: _SpyreModelWrapper, hidden_states: torch.Tensor) -> bool:
    """Run ``verify_reductions`` once for these rows, compiling it, then cross-check
    the card's shard reductions against a host reference computed from the same
    rows: the fast path is armed only when they agree. False, logged, when either
    fails: the device reductions are an optimization, so the host path serves
    instead of the engine failing to start. At TP > 1 the verdict is agreed over
    the TP group (MIN all-reduce), so a rank-local mismatch or exception disarms
    every rank together and all of them enter or skip the later widths' collectives
    alike; inside ``verify_reductions``, ``combine_reductions`` fails every rank
    alike, as ``warm_greedy_ids``.

    The reference recomputes the whole pipeline -- the soft-cap included, when
    the processor has one -- from the raw head projection, so a broken card cap
    is caught, not just a broken reduction of whatever the card produced."""
    ok = False
    try:
        # The padded, relaid-out rows compute_logits serves the head; a plain view of
        # the body output would compile a second head graph.
        padded = wrapper._padded_logits_rows(hidden_states)
        processor = wrapper.logits_processor
        # A mixed temperature vector warms and cross-checks both the scaled sampled
        # rows and the unscaled greedy rows the verify path serves together.
        rows = padded.shape[0]
        pattern = torch.tensor([0.6, 0.0, 0.8, 1.0], dtype=torch.float32)
        temperatures = pattern.repeat((rows + pattern.numel() - 1) // pattern.numel())[:rows]
        temperature_dev = convert(temperatures, device=padded.device)
        _, _, _, logits = processor.verify_reductions(
            wrapper.lm_head, padded, temperature=temperature_dev
        )
        # The raw projection this rank reduced (the cap, when the processor has
        # one, was applied to it on the card after this point).
        raw = LogitsProcessor._apply_head(processor, wrapper.lm_head, padded, None)
        # The cross-check: per rank -- the card's reduction re-runs on the
        # logits it capped (this rank's shard at TP > 1, the full width at
        # TP1), against the host's cap-then-reduce of the raw projection.
        _, num_real = device_common.shard_span(wrapper.lm_head, processor.org_vocab_size)
        # The device-resident mask the serving path uses (a host-built mask
        # against device logits fails inside the compiled kernel).
        real_columns = processor._real_columns(logits, num_real)
        values, _, lse = device_reductions.shard_reductions(
            logits, real_columns, temperature=temperature_dev
        )
        ok, detail = device_reductions.crosscheck(
            convert(raw, device="cpu"),
            convert(values, device="cpu"),
            convert(lse, device="cpu"),
            num_real,
            soft_cap=processor.soft_cap,
            temperature=temperatures,
        )
        if not ok:
            logger.error(
                "Device verify reductions disagree with the host reference "
                "(%s); the host path serves.",
                detail,
            )
    except Exception:
        logger.warning(
            "Device verify reductions failed during warmup; the host path serves.",
            exc_info=True,
        )
        ok = False
    if wrapper.lm_head.tp_size > 1:
        agreed = device_common.tp_all_ok(
            ok,
            wrapper.lm_head.tp_size,
            dist_module=dist,
            get_tp_group_fn=get_tp_group,
        )
        if ok and not agreed:
            logger.warning(
                "Device verify reductions failed on another tensor-parallel rank; "
                "the host path serves on every rank."
            )
        ok = agreed
    return ok


def _warm_device_random(runner: "SpyreModelRunnerV2", widest: torch.Tensor) -> bool:
    """Compile the device random draw at each warmed row width. False keeps the host
    sampler: no width to warm, a width did not take the device path, or its draw
    failed."""
    wrapper = cast(_SpyreModelWrapper, runner.model)
    warmed = False
    try:
        for rows in sorted(wrapper._logits_row_buckets, reverse=True):
            if rows <= widest.shape[0]:
                if not device_random.warm(runner, widest[:rows]):
                    return False
                warmed = True
    except Exception:
        logger.warning("Device random sampling disabled: warmup failed.", exc_info=True)
        return False
    if not warmed:
        logger.warning("Device random sampling has no row width to warm; the host sampler serves.")
    return warmed


def _warm_device_residual(runner: "SpyreModelRunnerV2", widest: torch.Tensor) -> bool:
    """Compile the card residual draw at each selected-row bucket. False keeps the
    host resample fallback."""
    tp_size = int(runner.vllm_config.parallel_config.tensor_parallel_size)
    try:
        ok = device_verify.warm_residual(runner, widest)
    except Exception:
        logger.warning("Device residual sampling disabled: warmup failed.", exc_info=True)
        ok = False
    try:
        ok = device_random._tp_all_ok(ok, tp_size)
    except Exception:
        logger.warning(
            "Device residual sampling disabled: the tensor-parallel agreement failed.",
            exc_info=True,
        )
        return False
    return ok


def _warm_logits_widths(
    runner: "SpyreModelRunnerV2",
    widest: torch.Tensor,
    greedy: bool = False,
    reductions: bool = False,
) -> tuple[bool, bool]:
    """The wrapper pads compute_logits onto these widths, so the lm_head and the sampler
    compile one graph per width here instead of on first use.

    With ``greedy``, the device argmax compiles per width too. Only the main process passes
    it: at TP > 1 the device path runs a host all_gather, which the precompile pool replaces
    with stand-ins. With ``reductions``, the verify step's ``verify_reductions`` compiles per
    width too: every row bucket a sampled batch reaches, including the verify widths above
    the dummy run's request rows (``num_reqs * (num_speculative_steps + 1)``, the cap
    ``logits_row_buckets`` applies), so the serving path never compiles mid-step. Returns
    whether device greedy and the verify reductions are still usable."""
    wrapper = cast(_SpyreModelWrapper, runner.model)
    # The verify reductions arm only if at least one width actually ran through
    # them: with no buckets to warm (an empty compile_sizes opt-out, or
    # --enforce-eager) they stay off instead of arming untested, uncompiled.
    reductions_ok = False
    for rows in sorted(wrapper._logits_row_buckets, reverse=True):
        if rows <= widest.shape[0]:
            runner._dummy_sampler_run(widest[:rows])
            if greedy:
                greedy = warm_greedy_ids(wrapper, widest[:rows])
            if reductions:
                reductions = _warm_shard_reductions(wrapper, widest[:rows])
                reductions_ok = reductions_ok or reductions
        else:
            # Wider than the dummy run's request rows. A verify step samples up to
            # max_num_reqs * (num_speculative_steps + 1) rows, so a bucket within that
            # cap is a verify width; wider is the prompt-logprobs chunk, which only
            # goes through compute_logits, never the sampler.
            hidden = widest.new_zeros(rows, widest.shape[1])
            wrapper.compute_logits(hidden)
            if reductions and rows <= runner.max_num_reqs * (runner.num_speculative_steps + 1):
                reductions = _warm_shard_reductions(wrapper, hidden)
                reductions_ok = reductions_ok or reductions
    return greedy, bool(reductions and reductions_ok)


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


def _arming_refusal(
    env_enabled: bool,
    env_name: str,
    runner: "SpyreModelRunnerV2",
    model: Any,
    unsupported_reason: Callable[[Any], str | None],
    *,
    speculator_mode: str = "any",
) -> str | None:
    if not env_enabled:
        return f"{env_name}=0"
    if runner.pooling_runner is not None:
        return "a pooling model"
    if speculator_mode == "none" and runner.speculator is None:
        return "no speculator"
    if speculator_mode == "forbid" and runner.speculator is not None:
        return "a speculator"
    return unsupported_reason(model)


def run(runner: "SpyreModelRunnerV2") -> None:
    """Execute plan(runner), then record attention and the sampler dummy."""
    allocate_staging_buffers(runner.compilation_config.static_forward_context, runner.spyre_device)
    runner.device_greedy_ready = False
    runner.device_reductions_ready = False
    runner.device_random_ready = False
    runner.device_residual_ready = False
    # The refusals are named, not just boolean: an arming that refuses is silent
    # otherwise, and this is the only place the serving log says why a device
    # sampling path stayed off.
    model = unwrap_model(runner.model)
    greedy_refusal = _arming_refusal(
        envs.SPYRE_DEVICE_GREEDY,
        "SPYRE_DEVICE_GREEDY",
        runner,
        model,
        device_greedy.unsupported_reason,
    )
    reductions_refusal = _arming_refusal(
        device_reductions.enabled(),
        "SPYRE_DEVICE_REDUCTIONS",
        runner,
        model,
        device_verify.unsupported_reason,
        speculator_mode="none",
    )
    random_refusal = _arming_refusal(
        envs.SPYRE_DEVICE_RANDOM,
        "SPYRE_DEVICE_RANDOM",
        runner,
        model,
        device_greedy.unsupported_reason,
        speculator_mode="forbid",
    )
    greedy = greedy_refusal is None
    reductions = reductions_refusal is None
    random_ok = random_refusal is None
    residual_ok = False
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
            greedy, reductions = _warm_logits_widths(runner, widest, greedy, reductions)
            # Only the main process checks the device draw: the pool pass above compiles
            # the graphs in forked workers that do not run it.
            random_ok = random_ok and _warm_device_random(runner, widest)
            if (
                reductions
                and getattr(getattr(runner, "spyre_device", None), "type", None) == "spyre"
                and getattr(runner.speculator, "draft_logits", None) is None
            ):
                residual_ok = _warm_device_residual(runner, widest)
        warm_draft_batches = getattr(runner.speculator, "warm_draft_batches", None)
        if callable(warm_draft_batches):
            warm_draft_batches()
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
    runner.device_reductions_ready = bool(reductions) and widest is not None
    runner.device_random_ready = bool(random_ok) and widest is not None
    runner.device_residual_ready = bool(residual_ok) and widest is not None

    def _state(ready: bool, refusal: str | None) -> str:
        if ready:
            return "armed"
        # A None refusal means the arming passed but no width warmed successfully,
        # which warns above (warm_greedy_ids / _warm_shard_reductions / _warm_device_random).
        return f"off -- {refusal or 'no width warmed successfully'}"

    logger.info(
        "Device sampling paths: greedy %s, verify reductions %s, random %s.",
        _state(runner.device_greedy_ready, greedy_refusal),
        _state(runner.device_reductions_ready, reductions_refusal),
        _state(runner.device_random_ready, random_refusal),
    )
    logger.info(
        "Device verify residual sampling %s.",
        "armed" if runner.device_residual_ready else "off",
    )
    logger.info("MRV2 warmup done in %.3fs.", time.time() - t0)

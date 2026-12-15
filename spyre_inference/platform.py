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
import importlib.metadata
import multiprocessing
import os
import sys
from string import Template
from typing import TYPE_CHECKING, ClassVar

import torch

# When running this plugin on a Mac, we assume it's for local development
# purposes. However, due to a compatibility issue with vLLM, which overrides
# the Triton module with a placeholder, vLLM may fail to load on macOS. To
# mitigate this issue, we can safely remove the Triton module (if imported)
# and rely on PyTorch to handle the absence of Triton, ensuring fine execution
# in eager mode.
if sys.platform.startswith("darwin"):
    if sys.modules.get("triton"):
        del sys.modules["triton"]

from vllm.logger import init_logger
from vllm.platforms import PlatformEnum
from vllm.platforms.cpu import CpuPlatform
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

from spyre_inference import envs

if TYPE_CHECKING:
    # NB: We can't eagerly import many things from vllm since vllm.config
    # will import this file. These would lead to circular imports
    from vllm.config import VllmConfig
    from vllm.inputs import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
    from vllm.v1.attention.backend import AttentionBackend
else:
    VllmConfig = None

logger = init_logger(__name__)

# Dtypes torch-spyre can run. float16 is the validated one; bfloat16 passes this check, but
# apply_config_platform_defaults overwrites every model's dtype with float16, an explicit
# --dtype bfloat16 included, so only a config edited after construction reaches it. Both are
# 2 bytes wide, so every stick-alignment constant in this plugin holds for either.
_SUPPORTED_DTYPES = frozenset({torch.float16, torch.bfloat16})


def _disable_torch_accelerator() -> None:
    # Spyre has no torch.accelerator device, so empty_cache()/synchronize()/
    # empty_host_cache() raise "Cannot access accelerator device when none is
    # available." Our OOT platform (not CPU) makes vLLM's
    # cleanup_dist_env_and_memory() skip its is_cpu() guard and call these at
    # EngineCore shutdown. Patch at import to cover every process; matches
    # vLLM's CPU worker (issue #327).
    def _noop(*args, **kwargs) -> None:
        return None

    torch.accelerator.empty_cache = _noop  # ty: ignore[invalid-assignment]
    torch.accelerator.synchronize = _noop  # ty: ignore[invalid-assignment]
    if hasattr(torch.accelerator, "empty_host_cache"):
        torch.accelerator.empty_host_cache = _noop  # ty: ignore[invalid-assignment]

    # get_memory_info() has a real caller rather than a shutdown one: vLLM sizes its
    # vision-encoder chunking budget with it. Host RAM is the right answer, since the
    # transients that budget guards run on the host. The worker names the Spyre device to
    # size the KV cache, where host RAM would be silently wrong.
    native_memory_info = torch.accelerator.get_memory_info

    def _memory_info(device_index: torch.device | str | int | None = None, /) -> tuple[int, int]:
        try:
            return native_memory_info(device_index)
        except NotImplementedError as e:
            if isinstance(device_index, (torch.device, str)) and (
                torch.device(device_index).type == "spyre"
            ):
                raise NotImplementedError(
                    f"torch-spyre reports no free memory for {device_index}, which the KV "
                    "cache is sized from. It needs a torch-spyre with getMemoryInfo "
                    "(torch-spyre#5145)."
                ) from e
            import psutil

            vm = psutil.virtual_memory()
            return (vm.available, vm.total)

    torch.accelerator.get_memory_info = _memory_info  # ty: ignore[invalid-assignment]


_disable_torch_accelerator()


def _raise_dynamo_recompile_limits() -> None:
    # torch-spyre runs every aten op on the spyre device as its own
    # torch.compile(op, dynamic=False), and all of them funnel through a single
    # shared dynamo frame. dynamo specializes per input signature, so the
    # accumulated recompile counter on that one frame climbs with every distinct
    # batch shape (the prefill token dimension is not bucketed) across every
    # op in the forward. A realistic serve workload overruns dynamo's default
    # accumulated_recompile_limit (256), and the limit handler then re-enters the
    # compile path recursively -> RecursionError, killing the engine.
    #
    # The (op × shape) set is finite and every recompile is correct, so raise
    # both limits far out of reach. Set at import to cover every process (engine
    # + TP workers); torch._dynamo.config is process-local (torch-spyre #444).
    import torch._dynamo

    torch._dynamo.config.cache_size_limit = 100000
    torch._dynamo.config.accumulated_recompile_limit = 100000  # ty: ignore[invalid-assignment]


_raise_dynamo_recompile_limits()


def _maybe_uniproc(parallel_config, requested_backend) -> None:
    """Keep the single worker inside EngineCore (the uni executor) at world_size 1.

    CpuPlatform rewrites the "uni" backend to "mp" so OMP can be set up in a fresh
    worker process. Spyre already pins the threading env vars in configure_threading()
    before that rewrite, so at world_size 1 the extra Worker process only costs startup
    time. ``requested_backend`` is the value before CpuPlatform ran. vLLM picks "uni" at
    world_size 1 when no backend is given, so an explicit
    ``--distributed-executor-backend mp`` (or any other backend) is left alone.
    """
    if parallel_config.world_size != 1 or requested_backend not in (None, "uni"):
        return
    if parallel_config.distributed_executor_backend != "mp":
        return
    logger.info(
        "Using the uni executor at world_size 1; pass --distributed-executor-backend mp "
        "to run the worker in its own process."
    )
    parallel_config.distributed_executor_backend = "uni"


# Expert-count attributes used across HF model families (Mixtral, Qwen MoE, Gemma 4,
# DeepSeek, etc.).
_MOE_EXPERT_ATTRS = ("num_experts", "num_local_experts", "n_routed_experts")


def _hf_config_has_moe(text_config) -> bool:
    """Return True when the HF text config describes a MoE model.

    A missing attribute or a value of 0 / 1 is treated as a dense model.
    """
    if text_config is None:
        return False
    for attr in _MOE_EXPERT_ATTRS:
        val = getattr(text_config, attr, None)
        if val is not None and int(val) > 1:
            return True
    return False


def _padding_active(vllm_config) -> bool:
    """True when head_dim / intermediate_size padding was applied to the text config.

    Padded models stay on the stock loader: the pad passes wrap
    ``get_all_weights`` and need full, unsharded, host-resident tensors,
    which the direct-to-device path does not provide:
      - TP=1: it yields Spyre-resident tensors, so the pad runs as eager Spyre copies
        that the backend cannot lower ("no offset-free alternative stick dim for
        mutation target").
      - TP>1: shard-on-read slices the tensor before the pad wrapper sees it, so the
        wrapper's width checks no longer match and the TP narrowing then fails.
    """
    model_config = getattr(vllm_config, "model_config", None)
    text_cfg = getattr(model_config, "hf_text_config", None)
    return (
        getattr(text_cfg, "_spyre_orig_head_dim", None) is not None
        or getattr(text_cfg, "_spyre_orig_intermediate_size", None) is not None
    )


def _spyre_loader_supported(vllm_config) -> bool:
    """Return True when SpyreModelLoader is safe to use for this config.

    Allow-list: only runner_type="generate", unquantized, dense, non-MoE,
    non-multimodal, non-transformers-backend models are supported. Any config
    outside that set stays on the stock loader until explicitly validated.
    Excluded:
      - multimodal, including language_model_only runs, until the path is validated:
        Pixtral-architecture checkpoints lose their vision projector (#1886).
        ``model_loader._get_host_loaded_param_names`` keeps the tower and projector
        handling for when this is re-enabled.
      - runner_type != "generate": pooling and any future runner types are
        excluded; their host-residency needs are not yet covered (torch-spyre#2971).
      - quantized: FP8 and other quant schemes have their own weight layout logic.
      - transformers backend: uses a different model class hierarchy.
      - padded head_dim / intermediate_size: the pad passes need the
        full tensor on the host, but the direct path yields Spyre-resident (TP1)
        or pre-sharded (TP>1) tensors. Those configs stay on the stock loader.
      - MoE: dma_moe_expert_weight_to_spyre requires a CPU source tensor.
      - speculative decoding: the draft model is loaded with the target's load_config,
        and drafters such as XPress run host-side ops in load_weights that expect
        host tensors.

    Supported, and worth knowing about when touching the loader:
      - TP > 1: linear weights are sharded on read (see
        ``model_loader._iter_tp_sharded_weights``).
    """
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return False
    if getattr(model_config, "multimodal_config", None) is not None:
        return False
    if getattr(model_config, "quantization", None) is not None:
        return False
    if getattr(model_config, "runner_type", None) != "generate":
        return False
    if getattr(vllm_config, "speculative_config", None) is not None:
        return False
    if (
        hasattr(model_config, "using_transformers_backend")
        and model_config.using_transformers_backend()
    ):
        return False
    return not (
        _hf_config_has_moe(getattr(model_config, "hf_text_config", None))
        or _padding_active(vllm_config)
    )


def _has_fp8_weights(model_config) -> bool:
    """True for a checkpoint whose linear layers are FP8: the ``fp8`` method, or a
    compressed-tensors config group with 8-bit float weights that targets more than the
    LM head."""
    if model_config.quantization == "fp8":
        return True
    if model_config.quantization != "compressed-tensors":
        return False
    quant_cfg = getattr(model_config.hf_config, "quantization_config", None) or getattr(
        model_config.hf_text_config, "quantization_config", None
    )
    if not isinstance(quant_cfg, dict):
        return False
    for group in (quant_cfg.get("config_groups") or {}).values():
        weights = group.get("weights") or {}
        if (
            weights.get("type") == "float"
            and weights.get("num_bits") == 8
            and any(t != "lm_head" for t in group.get("targets") or [])
        ):
            return True
    return False


class TorchSpyrePlatform(CpuPlatform):
    _enum = PlatformEnum.OOT

    # "spyre" device_name no longer worked due to https://github.com/vllm-project/vllm/pull/16464
    device_name: str = "cpu"
    device_type: str = "cpu"

    dispatch_key: str = "PrivateUse1"

    # Multi-backend init string consumed by both vllm's
    # `init_distributed_environment` and `torch.distributed.new_group`.
    # `gloo` handles CPU tensors (used by vllm's parallel-state cpu_group
    # and any host-side coordination); `spyreccl` handles Spyre tensors
    # for the device_group. See `torch_spyre._autoload` (registers
    # DISTRIBUTED_BACKEND_NAME via `dist.Backend.register_backend`).
    dist_backend: str = "cpu:gloo,spyre:spyreccl"

    # Cap applied to `max_model_len` only when the user didn't pass one —
    # `check_max_model_len` runs only in vLLM's model-derived branch.
    _DEFAULT_DERIVED_MAX_MODEL_LEN = 2048

    # Cap on an unset max_num_seqs, applied after upstream's default and its throughput-mode
    # doubling. Past 32, a wide KV row's decode leaves the shared-slot kernels for far slower
    # per-bucket ones.
    _MAX_DEFAULT_MAX_NUM_SEQS = 32

    # Floor of a pooling model's default max_num_seqs, so a long model keeps batching short
    # documents.
    _MIN_POOLING_MAX_NUM_SEQS = 4

    # A `--max-num-batched-tokens` the user passes (recorded by `pre_register_and_update`) wins.
    _DEFAULT_PREFILL_BUCKET = 512
    _user_max_num_batched_tokens: int | None = None

    # Paged attention needs a KV block that is a multiple of 64 (128-byte stick /
    # 2 bytes for fp16).
    _BLOCK_SIZE_MULTIPLE = 64
    _DEFAULT_BLOCK_SIZE = 128

    # Register the PyTorch Native Attention implementation as the CUSTOM backend.
    _backend_path = "spyre_inference.v1.attention.backends.spyre_attn.SpyreAttentionBackend"
    register_backend(AttentionBackendEnum.CUSTOM, _backend_path)

    # Largest item a request may carry per vision modality, in tokens.
    _vision_token_limits: ClassVar[dict[str, int]] = {}
    # Modalities whose encoder passes are spread over steps (SPYRE_VISION_BLOCKS_PER_STEP).
    _sliced_modalities: ClassVar[tuple[str, ...]] = ()
    _sliced_pixels_key: ClassVar[str] = "pixel_values"

    @classmethod
    def check_max_model_len(cls, max_model_len: int) -> int:
        # vLLM only calls this on the user-didn't-specify branch of
        # `_get_and_verify_max_len`, so user-supplied values are untouched.
        return min(max_model_len, cls._DEFAULT_DERIVED_MAX_MODEL_LEN)

    @classmethod
    def pre_register_and_update(cls, parser=None) -> None:
        # Runs at the top of `EngineArgs.create_engine_config`, before
        # `_set_default_max_num_seqs_and_batched_tokens_args`. This is the
        # earliest safe seam to monkey-patch `EngineArgs`: doing it from
        # `register()` cyclically re-imports arg_utils during platform
        # discovery, and the swallowed ImportError silently downgrades us
        # to CpuPlatform.
        from vllm.engine.arg_utils import EngineArgs

        original = EngineArgs._set_default_max_num_seqs_and_batched_tokens_args
        if getattr(original, "_spyre_patched", False):
            return

        @functools.wraps(original)
        def _spyre_patched(self, usage_context, model_config, parallel_config):
            user_supplied = self.max_num_seqs is not None
            cls._user_max_num_batched_tokens = self.max_num_batched_tokens
            original(self, usage_context, model_config, parallel_config)
            if user_supplied or self.max_num_seqs is None:
                return
            cap = cls._MAX_DEFAULT_MAX_NUM_SEQS
            if getattr(model_config, "runner_type", None) == "pooling":
                from spyre_inference.v1.worker.spyre_shape_bucketer import (
                    pooling_default_max_num_seqs,
                )

                # Only widen: a long model keeps batching short documents.
                cap = min(
                    cap,
                    max(
                        cls._MIN_POOLING_MAX_NUM_SEQS,
                        pooling_default_max_num_seqs(model_config.max_model_len),
                    ),
                )
            self.max_num_seqs = min(self.max_num_seqs, cap)

        _spyre_patched._spyre_patched = True
        EngineArgs._set_default_max_num_seqs_and_batched_tokens_args = _spyre_patched  # ty: ignore[invalid-assignment]

        # Delegate per-model EngineArgs overrides (e.g. text-only backbone
        # selection) to spyre_inference.models before ModelConfig is built.
        create_model_config = EngineArgs.create_model_config

        @functools.wraps(create_model_config)
        def _spyre_create_model_config(self):
            from spyre_inference.models import apply_prelaunch_overrides
            from spyre_inference.v1.spec_decode.config import normalize_speculative_config

            apply_prelaunch_overrides(self)
            normalize_speculative_config(self)
            return create_model_config(self)

        EngineArgs.create_model_config = _spyre_create_model_config  # ty: ignore[invalid-assignment]

    @classmethod
    def import_kernels(cls) -> None:
        # CpuPlatform.import_kernels() attempts to load vllm._C / _C_AVX*
        # which don't exist with VLLM_TARGET_DEVICE=empty. Override to no-op.
        pass

    @classmethod
    def register_triton_kernel_overrides(cls) -> None:
        # CpuPlatform's overrides target V1 modules and call the absent vllm._C; MRV2's
        # kernels are bound to host ops by kernels.bind() in the worker.
        pass

    @classmethod
    def uses_standalone_cpu_model_runner(cls) -> bool:
        # CpuPlatform picks upstream's Triton-free runner on non-x86 hosts without
        # Triton; Spyre runs its own MRV2 subclass on host kernels everywhere.
        return False

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return "torch-spyre"

    @classmethod
    def device_count(cls) -> int:
        # CpuPlatform returns 1 (CPU = single device); for TP>1 we need the
        # actual Spyre card count so upstream gates like
        # `@multi_gpu_test(num_gpus=2)` don't skip on multi-card hosts.
        # torch.spyre is only available once torch_spyre is loaded; in
        # subprocesses where the extension hasn't been initialised (e.g. the
        # EngineCore during cloudpickle re-imports) fall back to the
        # AIU_WORLD_SIZE env var set by the Spyre runtime.
        try:
            return torch.spyre.device_count()
        except AttributeError:
            return int(os.environ.get("AIU_WORLD_SIZE", "0"))

    @classmethod
    def log_server_boot(cls, vllm_config: VllmConfig) -> None:
        # Only log in main process (not in TP workers)
        if multiprocessing.current_process().name != "MainProcess":
            return

        # yapf: disable
        logo_template = Template(
            template="\n    ${red}▄█▀▀█▄${r}  ${orange}█▀▀▀█▄${r}  ${yellow}█   █${r}  ${green}█▀▀▀█▄${r}  ${blue}█▀▀▀▀${r}    ${w}█  █▄   █  █▀▀▀▀ █▀▀▀▀  █▀▀▀█▄ █▀▀▀▀  █▄   █  ▄█▀▀█▄ █▀▀▀▀${r}\n" # noqa: E501
            "    ${red}▀▀▄▄▄${r}   ${orange}█▄▄▄█▀${r}  ${yellow}▀▄ ▄▀${r}  ${green}█▄▄▄█▀${r}  ${blue}█▄▄▄${r}     ${w}█  █ █  █  █▄▄▄  █▄▄▄   █▄▄▄█▀ █▄▄▄   █ █  █  █      █▄▄▄${r}\n" # noqa: E501
            "         ${red}█${r}  ${orange}█${r}        ${yellow}▀█▀${r}   ${green}█ ▀█▄${r}   ${blue}█${r}        ${w}█  █  █ █  █     █      █ ▀█▄  █      █  █ █  █      █${r}\n" # noqa: E501
            "    ${red}▀▄▄▄█▀${r}  ${orange}█${r}         ${yellow}█${r}    ${green}█   ▀█${r}  ${blue}█▄▄▄▄${r}    ${w}█  █   ▀█  █     █▄▄▄▄  █   ▀█ █▄▄▄▄  █   ▀█  ▀█▄▄█▀ █▄▄▄▄${r}\n" # noqa: E501
            "\n    version ${w}%s${r}    model ${w}%s${r}\n"
        )
        # yapf: enable
        colors = {
            "w": "\033[97;1m",  # white
            "o": "\033[93m",  # orange
            "b": "\033[94m",  # blue
            "r": "\033[0m",  # reset
            "red": "\033[91m",  # red (rainbow start)
            "orange": "\033[38;5;208m",  # orange
            "yellow": "\033[93m",  # yellow
            "green": "\033[92m",  # green
            "blue": "\033[94m",  # blue (rainbow end)
        }

        message = logo_template.substitute(colors)

        version = importlib.metadata.version("spyre_inference")

        model_name = vllm_config.model_config.model if vllm_config.model_config else "N/A"

        print(message % (version, model_name), flush=True)

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config: VllmConfig) -> None:
        """Set Spyre-specific config defaults before vLLM's defaulting logic."""
        from vllm.config import CompilationMode

        # A bare VllmConfig() (no model) reaches this hook too; every default below
        # is model-specific.
        if vllm_config.model_config is None:
            return

        # Eager pads to the declared length just like the compiled path, so the cap has
        # to land before the split below -- and before anything derives from
        # max_model_len.
        if vllm_config.model_config.runner_type == "pooling":
            from spyre_inference.models.roberta import cap_max_model_len_for_position_offset

            cap_max_model_len_for_position_offset(vllm_config.model_config)

        # Key off enforce_eager, not compilation_config.mode: vLLM rewrites the
        # mode between repeated invocations of this hook (e.g. in the EngineCore
        # subprocess), while enforce_eager persists, so it's the only stable signal.
        if vllm_config.model_config.enforce_eager:
            vllm_config.compilation_config.mode = CompilationMode.NONE
        else:
            if vllm_config.compilation_config.mode in (
                CompilationMode.DYNAMO_TRACE_ONCE,
                CompilationMode.VLLM_COMPILE,
            ):
                logger.warning_once(
                    "Spyre-inference currently only supports ``STOCK_TORCH_COMPILE``"
                    + f", but {vllm_config.compilation_config.mode} selected!"
                )

            vllm_config.compilation_config.mode = CompilationMode.STOCK_TORCH_COMPILE

            # Keep vLLM's CustomOp dispatch for the OOT path.
            # vLLM defaults custom_ops to "none" whenever backend=="inductor" and
            # mode!=NONE.
            if all(s not in vllm_config.compilation_config.custom_ops for s in ("all", "none")):
                vllm_config.compilation_config.custom_ops.append("all")

            # Body: 1D compile_sizes (packed token counts). Honor a user-set list
            # (#638), including an empty one to opt out of bucketing; otherwise
            # generate defaults. None only reaches us because this hook runs before
            # post_init_cudagraph_sizes(), which rewrites None to [].
            if vllm_config.model_config.runner_type == "pooling":
                cls._apply_pooling_shape_defaults(vllm_config)
                compile_sizes = vllm_config.compilation_config.compile_sizes
            elif vllm_config.compilation_config.compile_sizes is not None:
                compile_sizes = vllm_config.compilation_config.compile_sizes
            else:
                # Decode packs one token per running sequence; prefill lands on
                # the largest bucket. Denser sizes only cost warmup time. The budget
                # is the user's only if it still equals what they passed: a config
                # built without EngineArgs carries vLLM's own default.
                budget = vllm_config.scheduler_config.max_num_batched_tokens
                prefill = cls._DEFAULT_PREFILL_BUCKET
                user_budget = cls._user_max_num_batched_tokens
                max_capture_size = (
                    budget
                    if user_budget is not None and budget == user_budget
                    else min(budget, prefill)
                )
                if max_capture_size > 2 * prefill:
                    logger.warning(
                        "max_num_batched_tokens=%d: prefill variants this wide can exceed "
                        "torch-spyre's backend compile time limit at a long context "
                        "(torch-spyre#5250).",
                        max_capture_size,
                    )
                num_seqs = min(vllm_config.scheduler_config.max_num_seqs, max_capture_size)
                sizes = {max_capture_size, num_seqs}
                # Short prefills keep a default-size bucket instead of padding up.
                if max_capture_size > prefill:
                    sizes.add(prefill)
                size = 1
                while size < num_seqs:
                    sizes.add(size)
                    size *= 2
                compile_sizes = sorted(sizes)
                vllm_config.compilation_config.compile_sizes = compile_sizes

            if compile_sizes:
                max_capture_size = max(int(s) for s in compile_sizes)
                # Scheduler must not send more tokens than the largest body bucket.
                vllm_config.scheduler_config.max_num_batched_tokens = max_capture_size
                logger.warning(
                    "Capping max_num_batched_tokens to %d ",
                    max_capture_size,
                )

        # In check_and_update_config we assert the dtype is one Spyre supports.
        # Set here so no usage (test fixtures included) has to pass a dtype. Unconditional: it
        # replaces whatever the user asked for, bfloat16 included.
        vllm_config.model_config.dtype = torch.float16

        # The direct-to-device loader is the default; --load-format safetensors opts out.
        load_config = getattr(vllm_config, "load_config", None)
        if load_config is not None and load_config.load_format == "auto":
            # Padding is normally applied in check_and_update_config, after this hook, so the
            # gate would not see it. The passes are idempotent: run them first so padded
            # models stay on the stock loader.
            from spyre_inference.models.gemma4 import repair_head_dim_access

            repair_head_dim_access(vllm_config.model_config.hf_config)
            cls._maybe_pad_head_dim(vllm_config)
            cls._maybe_pad_intermediate_size(vllm_config)
            if _spyre_loader_supported(vllm_config):
                load_config.load_format = "spyre"

    @classmethod
    def _apply_pooling_shape_defaults(cls, vllm_config: VllmConfig) -> None:
        """Normalise the pooling limits onto the declared encoder shapes.

        ``max_num_seqs`` is lowered to the widest short rectangle. ``compile_sizes`` is
        one entry when the model fits in the 2048-row body, and one entry per body when
        ``max_model_len`` is longer — a step pads to the smallest of those.

        The scheduler token cap stays the largest body, so one max-length sequence can
        be scheduled. The ragged path still covers a batch no rectangle holds.
        """
        from spyre_inference.v1.worker.spyre_shape_bucketer import (
            ENCODER_SEQ_ALIGNMENT,
            POOLING_FAST_BODY_ROWS,
            encoder_budget_rows,
            encoder_group_shapes,
            encoder_rectangles,
            encoder_shape_tables,
        )

        scheduler_config = vllm_config.scheduler_config
        max_model_len = vllm_config.model_config.max_model_len
        prev_budget = scheduler_config.max_num_batched_tokens
        prev_num_seqs = scheduler_config.max_num_seqs

        # vLLM's verify_max_model_len runs before this hook, so the floor
        # `encoder_budget_rows` applies is not checked for us. The 2048 cap is the
        # fast body; `encoder_budget_rows` then floors back up to max_model_len when
        # the model is longer, which is the scheduler cap.
        scheduler_config.max_num_batched_tokens = min(prev_budget, POOLING_FAST_BODY_ROWS)
        full_budget = encoder_budget_rows(
            max_model_len, scheduler_config.max_num_batched_tokens, prev_num_seqs
        )

        # The shortest length carries the widest rectangle, so no batch ever needs more
        # width than the ladder offers.
        widest = max(1, full_budget // ENCODER_SEQ_ALIGNMENT)
        if prev_num_seqs > widest:
            logger.warning(
                "Lowering pooling max_num_seqs %d -> %d: the token budget holds at most "
                "that many sequences even at the shortest declared length. Raise "
                "--max-num-batched-tokens to widen it.",
                prev_num_seqs,
                widest,
            )
            scheduler_config.max_num_seqs = widest

        # Restore the scheduler cap before the tables are memoised. The worker reads
        # the same limits, and a table built against the temporary 2048 cap would be a
        # different cache entry from the one serving uses. That restored cap is the
        # largest body, so the tables do not change it again.
        scheduler_config.max_num_batched_tokens = full_budget
        tables = encoder_shape_tables(vllm_config)
        # A user-set list still wins, including an empty one to opt out (#911).
        if vllm_config.compilation_config.compile_sizes is None:
            vllm_config.compilation_config.compile_sizes = list(tables.budgets)

        logger.info(
            "Pooling encoder shapes for max_model_len=%d, max_num_seqs=%d, "
            "max_num_batched_tokens=%d: bodies %s; rectangles (L, B) %s; "
            "ragged groups (width, extent) %s.",
            max_model_len,
            scheduler_config.max_num_seqs,
            tables.budget,
            list(tables.budgets),
            encoder_rectangles(vllm_config),
            encoder_group_shapes(vllm_config) or "none reachable",
        )

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        # The base `CpuPlatform` returns `CpuCommunicator`, which delegates
        # to gloo collectives. With `dist_backend = "cpu:gloo,spyre:spyreccl"`
        # the device_group is bound to spyreccl, so we need a Spyre-aware
        # communicator that knows which collectives the comms library
        # actually implements (and falls back manually for the rest).
        # See `spyre_inference/distributed/spyre_communicator.py`.
        return "spyre_inference.distributed.spyre_communicator.SpyreCommunicator"

    @classmethod
    def get_attn_backend_cls(cls, selected_backend, *args, **kwargs) -> str:
        # Encoder (pooling) layers have no KV cache and run bidirectional SDPA;
        # decoders use the paged backend. vLLM passes attn_type via the selector
        # config, so the choice lives here rather than as a branch in the impl.
        from spyre_inference.v1.attention.backends.spyre_attn import ENCODER_ATTN_TYPES

        attn_selector_config = kwargs.get("attn_selector_config") or (args[0] if args else None)
        attn_type = getattr(attn_selector_config, "attn_type", None)
        if attn_type in ENCODER_ATTN_TYPES:
            # Specific Spyre attention for encoder models.
            backend_path = (
                "spyre_inference.v1.attention.backends.spyre_encoder_attn."
                "SpyreEncoderAttentionBackend"
            )
        else:
            backend_path = cls._backend_path

        # Register the selected Spyre attention implementation as CUSTOM.
        register_backend(AttentionBackendEnum.CUSTOM, backend_path)
        return AttentionBackendEnum.CUSTOM.get_path()

    @classmethod
    def use_custom_op_collectives(cls) -> bool:
        # `False` reaches `device_communicator.<op>` directly, which dynamo inlines
        # so the reduction compiles into the graph. The `torch.ops.vllm.*` wrappers
        # are opaque to inductor, and their no-mutation declaration is wrong for the
        # in-place `dist.all_reduce` they wrap, which corrupted compiled TP output.
        return False

    @classmethod
    def supports_fp8(cls) -> bool:
        # Linear layers use SpyreFp8LinearKernel (spyre.scaled_mm).
        return True

    @classmethod
    def _resolve_kv_cache_dtype(cls, vllm_config: VllmConfig) -> None:
        """Give an FP8 model an FP8 KV cache unless ``--kv-cache-dtype`` says otherwise.

        ``auto`` becomes ``fp8`` for a decoder with FP8 weights whose head size fills
        float8 sticks (128 elements). Spyre's caches are fp8 or float16, so an explicit
        ``float16`` is kept and ``bfloat16`` (the flag a bfloat16 checkpoint passes, which
        upstream accepts before the model dtype is forced to float16) becomes ``float16``.
        vLLM runs this hook more than once per engine, so every result is a fixed point.
        """
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        if cache_config.cache_dtype == "bfloat16":
            cache_config.cache_dtype = "float16"
        if (
            cache_config.cache_dtype != "auto"
            or not _has_fp8_weights(model_config)
            or model_config.runner_type == "pooling"
            or model_config.get_head_size() % 128
        ):
            return
        cache_config.cache_dtype = "fp8"
        logger.info(
            "FP8 model: using an FP8 KV cache. Pass --kv-cache-dtype float16 to keep a "
            "float16 cache."
        )

    @classmethod
    def _maybe_pad_head_dim(cls, vllm_config: VllmConfig) -> None:
        """Override hf_config.head_dim to a stick-aligned size when the native
        head_dim isn't one, stashing the original as ``_spyre_orig_head_dim``.

        Applies to the Transformers backend too: padding only the RoPE rotation leaves
        the KV cache allocated at the native ``get_head_size()``, which the device copy
        requires to be stick-aligned.

        RoPE and pooling models pad to the next 64-multiple: a sub-stick head (e.g.
        head_size=32 sharing a stick between two heads) cannot lower, while
        SpyreRotaryEmbedding handles a sub-stick half (head_size=64). The Transformers
        backend's RoPE views a head as two halves, so there RoPE models pad to the next
        128-multiple. Non-RoPE generative decoders (OPT/GPT-2) are skipped; pooling
        models also go through the construction patch in
        ``spyre_inference.custom_ops.bert_head_pad`` (the generic property-shim doesn't
        work on BertSelfAttention's own assert).

        No-op for models whose head_dim is already a multiple of the applicable size.
        """
        from spyre_inference.custom_ops.head_pad import reduced_rotary_dim_reason

        model_config = vllm_config.model_config
        hf_config = model_config.hf_config
        # The config the runner's padding passes read, so both agree on the text part.
        target_cfg = model_config.hf_text_config
        num_heads = getattr(target_cfg, "num_attention_heads", None)
        hidden_size = getattr(target_cfg, "hidden_size", None)
        if num_heads is None or hidden_size is None:
            return

        # transformers 5.x unifies all RoPE config under `rope_parameters`
        cfgs = tuple(
            c
            for c in (
                hf_config,
                getattr(hf_config, "text_config", None),
                model_config.hf_text_config,
            )
            if c is not None
        )
        has_rope = any(getattr(c, "rope_parameters", None) for c in cfgs)
        if has_rope:
            multiple = 128 if model_config.using_transformers_backend() else 64
        elif cls._is_pooling_model(vllm_config):
            multiple = 64
        else:
            return

        orig = getattr(target_cfg, "head_dim", None) or hidden_size // num_heads
        if orig % multiple == 0:
            return

        padded = ((orig + multiple - 1) // multiple) * multiple
        for cfg in cfgs:
            reason = reduced_rotary_dim_reason(cfg)
            if reason is not None:
                raise NotImplementedError(
                    f"Spyre must pad attention head_dim {orig} -> {padded} for stick "
                    f"alignment, but this model reduces the rotary dimension below "
                    f"head_dim ({reason})."
                )
        for cfg in {id(c): c for c in cfgs}.values():
            cfg._spyre_orig_head_dim = orig
            cfg.head_dim = padded
        # ModelConfig snapshots head_size into model_arch_config in __post_init__,
        # before this hook runs; keep it in sync or get_head_size() (and the KV
        # page-size accounting built on it) reports the pre-pad width.
        model_config.model_arch_config.head_size = padded
        logger.info(
            "Padding attention head_dim %d -> %d for Spyre stick alignment "
            "(original preserved as _spyre_orig_head_dim).",
            orig,
            padded,
        )

    @classmethod
    def _maybe_pad_intermediate_size(cls, vllm_config: VllmConfig) -> None:
        """Round intermediate_size up so each TP rank's shard is a 64-multiple,
        stashing the original as ``_spyre_orig_intermediate_size``.

        A gated MLP whose per-rank ``intermediate_size`` is not a multiple of the fp16
        stick fuses gate+up and slices the up half at an unaligned offset, which Spyre
        inductor cannot lower. Supported model MLPs read ``config.intermediate_size``
        directly, so overriding the config value before the model is built widens the
        modules with no per-class shim.

        Supported dense gated MLPs only: routed experts are widened in
        ``spyre_inference.moe`` instead, and a MoE that sizes its experts from
        ``intermediate_size`` is skipped, since the loader cannot reach the stacked tensors
        to pad them. Zero-padding is inert for a gated MLP (see ``custom_ops.mlp_pad``).
        """
        from spyre_inference.custom_ops.mlp_pad import BLOCK_SIZE, supports_intermediate_padding

        # The text config is where a multimodal checkpoint keeps the decoder's MLP width.
        text_config = vllm_config.model_config.hf_text_config
        orig = getattr(text_config, "intermediate_size", None)
        if orig is not None and not isinstance(orig, int):
            raise NotImplementedError(
                "Spyre MLP intermediate-size padding does not support per-layer "
                f"intermediate_size values (got {type(orig).__name__})."
            )
        # TP shards the intermediate dim, so it is the per-rank shard that has to land
        # on a stick boundary.
        align = BLOCK_SIZE * vllm_config.parallel_config.tensor_parallel_size
        if not orig or orig % align == 0:
            return
        if not supports_intermediate_padding(text_config):
            return
        is_moe = any(getattr(text_config, a, None) for a in _MOE_EXPERT_ATTRS)
        expert_size = getattr(text_config, "moe_intermediate_size", None) or getattr(
            text_config, "expert_intermediate_size", None
        )
        # Experts sized from ``intermediate_size``, or from its double-wide ``2x``
        # form (e.g. gemma4), would load truncated: the loader cannot reach the
        # stacked tensors to widen them.
        if is_moe and expert_size in (None, orig, 2 * orig):
            return

        padded = ((orig + align - 1) // align) * align
        text_config._spyre_orig_intermediate_size = orig
        text_config.intermediate_size = padded
        logger.info(
            "Padding MLP intermediate_size %d -> %d for Spyre stick alignment "
            "(original preserved as _spyre_orig_intermediate_size).",
            orig,
            padded,
        )

    @classmethod
    def _align_block_size(cls, vllm_config: VllmConfig) -> None:
        cache_config = vllm_config.cache_config

        if not cache_config.user_specified_block_size:
            if cache_config.block_size != cls._DEFAULT_BLOCK_SIZE:
                logger.info(
                    "Setting kv cache block size to %d for the Spyre paged attention backend.",
                    cls._DEFAULT_BLOCK_SIZE,
                )
                cache_config.block_size = cls._DEFAULT_BLOCK_SIZE
            return

        multiple = cls._BLOCK_SIZE_MULTIPLE
        aligned = ((cache_config.block_size + multiple - 1) // multiple) * multiple
        if aligned != cache_config.block_size:
            logger.warning(
                "Block size must be a multiple of %d for the Spyre paged attention "
                "backend. Overriding block_size from %d to %d.",
                multiple,
                cache_config.block_size,
                aligned,
            )
            cache_config.block_size = aligned

        # Only power-of-two block sizes are tested on the Spyre paged attention backend.
        if aligned & (aligned - 1):
            raise ValueError(
                f"Block size must be a power of two for the Spyre paged attention "
                f"backend, got {aligned}."
            )

    @classmethod
    def _reject_unsupported_v2_features(cls, vllm_config: VllmConfig) -> None:
        """MRV2 features the Spyre V2 runner does not implement, refused at startup rather
        than at their first, silently wrong, use."""
        parallel_config = vllm_config.parallel_config
        unsupported = {
            "speculative decoding other than DFlash/XPress": (
                vllm_config.speculative_config is not None
                and vllm_config.speculative_config.method != "dflash"
            ),
            # compute_logits_local bypasses the wrapper's H2D copy of the sampled rows.
            "batch-sharded sampling": bool(parallel_config.enable_batch_sharded_sampling),
            # A CUDA-graph encoder manager; Spyre compiles towers per budget at warmup.
            "cudagraph_mm_encoder": vllm_config.compilation_config.cudagraph_mm_encoder,
            "prefill context parallelism": parallel_config.prefill_context_parallel_size > 1,
            # Accepted upstream but never tested on Spyre.
            "HiSparse": getattr(vllm_config.attention_config, "hisparse_config", None) is not None,
            "watermarking": getattr(vllm_config, "watermark_config", None) is not None,
            "AuxOutput (e.g. returning routed experts)": bool(
                getattr(getattr(vllm_config, "aux_output_config", None), "enabled", False)
            ),
        }
        for feature, requested in unsupported.items():
            if requested:
                raise ValueError(f"The Spyre V2 model runner does not support {feature}.")

    @classmethod
    def _warn_if_not_in_registry(cls, vllm_config: VllmConfig) -> None:
        """Warn when the requested model/tp/max_model_len/platform is not in the registry.

        The registry is not exhaustive — unknown models may still work — so this
        is a warning, not an error.
        """
        from spyre_inference.config import current_platform, lookup_config

        model_id = vllm_config.model_config.model
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        max_model_len = vllm_config.model_config.max_model_len
        machine = current_platform()

        cfg = lookup_config(model_id, tp_size=tp_size, max_model_len=max_model_len, machine=machine)
        if cfg is None:
            logger.warning(
                "Model %r with tp_size=%d max_model_len=%d platform=%s is not in the "
                "Spyre model registry. The run may still succeed, but this "
                "configuration has not been validated.",
                model_id,
                tp_size,
                max_model_len,
                machine,
            )

    @classmethod
    def _set_vision_token_limit(cls, vllm_config: VllmConfig) -> None:
        from spyre_inference.models import spyre_model_cls
        from spyre_inference.models._vision_encoder import SpyreVisionEncoderMixin

        cls._vision_token_limits = {}
        model_config = vllm_config.model_config
        if model_config.enforce_eager or not model_config.is_multimodal_model:
            return
        model_cls = spyre_model_cls(model_config.architecture)
        if model_cls is None or not issubclass(model_cls, SpyreVisionEncoderMixin):
            return
        modalities = model_cls.vision_modalities
        user_budgets = vllm_config.compilation_config.encoder_cudagraph_token_budgets
        if user_budgets:
            limit = max(user_budgets)
        else:
            from vllm.multimodal import MULTIMODAL_REGISTRY

            max_tokens = MULTIMODAL_REGISTRY.get_processing_info(
                model_config
            ).get_mm_max_tokens_per_item(model_config.max_model_len, dict.fromkeys(modalities, 1))
            if max_tokens is None:
                return
            limit = max(max_tokens[m] for m in modalities)
        from vllm.v1.core.encoder_cache_manager import compute_mm_encoder_budget

        logger.info("Requests may carry images of up to %d tokens.", limit)
        cls._vision_token_limits = dict.fromkeys(modalities, limit)
        scheduler_config = vllm_config.scheduler_config
        # Upstream's own error here names neither the list nor the 512 default cap.
        if (
            user_budgets
            and scheduler_config.disable_chunked_mm_input
            and limit > scheduler_config.max_num_batched_tokens
        ):
            raise ValueError(
                f"encoder_cudagraph_token_budgets allows {limit}-token images, but with "
                "--disable-chunked-mm-input an image must fit in max_num_batched_tokens "
                f"({scheduler_config.max_num_batched_tokens}). Drop "
                "--disable-chunked-mm-input, raise --max-num-batched-tokens, or keep the "
                "list's largest entry within it."
            )
        # Upstream sizes the encoder cache and compute budget for the engine's own largest
        # item and rejects or never schedules a larger one.
        (
            scheduler_config.max_num_encoder_input_tokens,
            scheduler_config.encoder_cache_size,
        ) = compute_mm_encoder_budget(scheduler_config, cls._vision_token_limits)

    @classmethod
    def validate_request(
        cls, processed_inputs: "EngineInput", params: "SamplingParams | PoolingParams"
    ) -> None:
        if processed_inputs["type"] != "multimodal":
            return
        from vllm.exceptions import VLLMValidationError

        # As an encoder cache consumer, vLLM accepts embeddings for every modality, or none.
        for modality, items in (
            processed_inputs["mm_kwargs"].items() if cls._sliced_modalities else ()
        ):
            sliced = modality in cls._sliced_modalities
            for item in items:
                # ``None`` is a processor-cache hit, checked when it was first sent.
                if item is None:
                    continue
                if sliced:
                    pixels = item.get(cls._sliced_pixels_key)
                    rejected = pixels is None or pixels.data is None
                else:
                    rejected = f"{modality}_embeds" in item
                if rejected:
                    raise VLLMValidationError(
                        f"With SPYRE_VISION_BLOCKS_PER_STEP set, an {modality} must come as "
                        "raw input, not as pre-computed embeddings.",
                        parameter=modality,
                    )

        for modality, limit in cls._vision_token_limits.items():
            for placeholder in processed_inputs["mm_placeholders"].get(modality, ()):
                tokens = placeholder.get_num_embeds()
                if tokens > limit:
                    raise VLLMValidationError(
                        f"An {modality} item of {tokens} tokens is larger than the {limit} this "
                        "server compiled its vision encoder for. Lower max_soft_tokens in the "
                        "request's mm_processor_kwargs, or restart the server with a larger "
                        "--mm-processor-kwargs or "
                        "compilation_config.encoder_cudagraph_token_budgets.",
                        parameter="mm_processor_kwargs",
                        value=tokens,
                    )

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        cls.log_server_boot(vllm_config)

        # A bare VllmConfig() (no model) reaches this hook too; guard each
        # model_config access like upstream CpuPlatform.
        if vllm_config.model_config is not None:
            cls._warn_if_not_in_registry(vllm_config)

            # From here, not from `hf_overrides`, so a user-supplied override does not skip
            # it; no-op for every other model. Runs again for the nested text config a
            # multimodal model builds its decoder from.
            from spyre_inference.models.gemma4 import repair_head_dim_access

            repair_head_dim_access(vllm_config.model_config.hf_config)

            if vllm_config.model_config.dtype not in _SUPPORTED_DTYPES:
                supported = sorted(str(d) for d in _SUPPORTED_DTYPES)
                raise ValueError(
                    f"The model dtype needs to be one of {supported} for spyre, but "
                    f"was specified to be {vllm_config.model_config.dtype}"
                )

            # Neither attention layout implements ALiBi; reject before the worker builds the
            # model. The attention impl constructor keeps a backstop, since this is a heuristic.
            if vllm_config.model_config.uses_alibi:
                raise ValueError(
                    f"Spyre does not support ALiBi attention, which "
                    f"{vllm_config.model_config.model} uses."
                )

            # SpyreFp8LinearKernel is float16 end to end, its scales included.
            quantization = getattr(vllm_config.model_config, "quantization", None)
            if quantization is not None and vllm_config.model_config.dtype == torch.bfloat16:
                raise ValueError(
                    f"Spyre does not support quantization ({quantization}) with "
                    f"{torch.bfloat16}: the FP8 linear kernel produces float16 only, and "
                    "the run was asked for in bfloat16. Run the unquantized checkpoint."
                )

            # Pad attention head_dim up to a stick-aligned size on the native path.
            cls._maybe_pad_head_dim(vllm_config)

            # Pad gated MLP intermediate_size up to a stick-aligned size on the native path.
            cls._maybe_pad_intermediate_size(vllm_config)

            # After the head_dim pad, which the float8 head-size check reads.
            cls._resolve_kv_cache_dtype(vllm_config)

        parallel_config = vllm_config.parallel_config

        # Spyre does not currently support data parallelism. The worker's
        # WORLD_SIZE / RANK derivation in SpyreWorkerV2.init_device assumes a
        # single DP replica, and the spyre-comms global rank space has not
        # been validated for DP×TP configurations.
        if parallel_config.data_parallel_size > 1:
            raise ValueError(
                f"Spyre does not support data_parallel_size > 1 "
                f"(got {parallel_config.data_parallel_size})."
            )

        # The collectives torch-spyre lowers to reduce over the whole comms world
        # and ignore the group name they are handed, so the TP group must *be* the
        # world: with DP already rejected, pipeline parallelism has to go too.
        if parallel_config.pipeline_parallel_size > 1:
            raise ValueError(
                f"Spyre does not support pipeline_parallel_size > 1 "
                f"(got {parallel_config.pipeline_parallel_size})."
            )

        # YOCO fast prefill swaps in its own attention backend and metadata, which the
        # Spyre backend does not provide.
        if vllm_config.cache_config.kv_sharing_fast_prefill:
            raise ValueError("Spyre does not support kv_sharing_fast_prefill.")

        # Reject --load-format spyre (explicit, or the default) for configs the loader
        # doesn't support, instead of failing later inside the loader. The head_dim /
        # intermediate_size padding above has already run, so it is visible here.
        load_config = getattr(vllm_config, "load_config", None)
        if (
            load_config is not None
            and load_config.load_format == "spyre"
            and not _spyre_loader_supported(vllm_config)
        ):
            raise ValueError(
                "--load-format spyre is not supported for this configuration. "
                "Supported: unquantized, dense, non-MoE, non-multimodal, generate-only, "
                "non-transformers-backend models without head_dim / "
                "intermediate_size padding or speculative decoding. "
                "Use --load-format auto or --load-format safetensors instead."
            )

        # torch-spyre's all_reduce is float16-only on both paths: eager SpyreCCLBackend
        # rejects bfloat16 outright, and the compiled `spyre.allreduce_plan` lowering has
        # no bfloat16 `add`. Reject here rather than crash minutes into warmup.
        if (
            parallel_config.tensor_parallel_size > 1
            and vllm_config.model_config is not None
            and vllm_config.model_config.dtype == torch.bfloat16
        ):
            raise ValueError(
                f"Spyre does not support tensor_parallel_size > 1 with "
                f"{torch.bfloat16} (got tensor_parallel_size="
                f"{parallel_config.tensor_parallel_size}): torch-spyre's all_reduce is "
                f"float16-only. Run it at tensor_parallel_size=1 or in float16."
            )

        # Clamp CPU threading env vars before workers fork so they inherit the
        # corrected values. DP is rejected above, so world_size is the worker count.
        from spyre_inference.threading_config import configure_threading

        configure_threading(parallel_config.world_size)

        # ---- worker ----
        from spyre_inference.v1.worker.spyre import triton_gate

        # Read fresh, not from envs' cache, so a value set after `import vllm` is caught.
        runner = os.environ.get("SPYRE_MODEL_RUNNER", "")
        if runner not in ("", "v2"):
            raise ValueError(
                f"SPYRE_MODEL_RUNNER={runner!r}: the V1 model runner was removed (#1245) and "
                "Model Runner V2 is the only one; unset SPYRE_MODEL_RUNNER."
            )
        mrv2_kernels = envs.environment_variables["SPYRE_MRV2_KERNELS"]()
        if mrv2_kernels not in ("host", "triton"):
            raise ValueError(f"SPYRE_MRV2_KERNELS={mrv2_kernels!r} is not host or triton.")
        triton_gate.check(mrv2_kernels)
        if mrv2_kernels == "host":
            from spyre_inference.v1.worker.spyre import kernels

            kernels.check_launch_sites()

        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.rejection_sample_method == "fly":
            # Upstream's CPU guard keys on the runner device, which is spyre here.
            raise ValueError(
                "Spyre does not support rejection_sample_method='fly': its acceptance "
                "kernels are Triton-only and have no host implementation."
            )
        cls._reject_unsupported_v2_features(vllm_config)

        worker_class = "spyre_inference.v1.worker.spyre.worker.SpyreWorkerV2"
        if parallel_config.worker_cls == "auto":
            logger.info("Loading worker from: %s", worker_class)
            parallel_config.worker_cls = worker_class

        # ---- scheduler ----
        scheduler_config = vllm_config.scheduler_config
        # Caps how many sequences prefill in one batch (SPYRE_MAX_NUM_PARTIAL_PREFILLS).
        scheduler_class = "spyre_inference.v1.core.scheduler.TorchSpyreScheduler"
        logger.info("Loading scheduler from: %s", scheduler_class)
        scheduler_config.scheduler_cls = scheduler_class

        # The hybrid KV cache manager is off unless asked for (None is vLLM's unset
        # default, resolved after this hook). Mamba hybrids need it: without it,
        # upstream's KV grouping cannot unify their state specs with attention.
        is_mamba_hybrid = (
            vllm_config.model_config is not None and vllm_config.model_config.is_hybrid
        )
        if is_mamba_hybrid:
            if scheduler_config.disable_hybrid_kv_cache_manager:
                raise ValueError(
                    "Mamba hybrid models need the hybrid KV cache manager on Spyre; "
                    "remove --disable-hybrid-kv-cache-manager."
                )
            scheduler_config.disable_hybrid_kv_cache_manager = False
        elif scheduler_config.disable_hybrid_kv_cache_manager is None:
            scheduler_config.disable_hybrid_kv_cache_manager = True

        # CpuPlatform would turn any value, 0 included, into --kv-cache-memory-bytes,
        # overriding the flag; a size would also skip the measurement and hand out a
        # fixed budget whatever the card has free.
        cpu_kvcache_space = os.environ.pop("VLLM_CPU_KVCACHE_SPACE", "")
        if cpu_kvcache_space not in ("", "0"):
            if vllm_config.cache_config.kv_cache_memory_bytes is not None:
                raise ValueError(
                    f"VLLM_CPU_KVCACHE_SPACE={cpu_kvcache_space} and --kv-cache-memory-bytes "
                    "both set the KV cache size. Unset VLLM_CPU_KVCACHE_SPACE: Spyre ignores it."
                )
            logger.warning(
                "Ignoring VLLM_CPU_KVCACHE_SPACE: Spyre sizes the KV cache from free "
                "device memory. Pass --kv-cache-memory-bytes for a fixed budget."
            )

        # CpuPlatform turns "uni" into "mp"; remember what was asked for (see _maybe_uniproc).
        requested_backend = parallel_config.distributed_executor_backend

        with triton_gate.cpu_platform_check():
            super().check_and_update_config(vllm_config)
        _maybe_uniproc(parallel_config, requested_backend)

        # Must run after super(), which sets a block_size default of its own.
        cls._align_block_size(vllm_config)

        # The KV cache is sized from measured device memory via determine_available_memory.
        # --kv-cache-memory-bytes skips the measurement; --num-gpu-blocks-override replaces
        # the block count it yields, later, in get_kv_cache_configs.
        cache_config = vllm_config.cache_config
        # Prefix caching on a zero-group config makes vLLM pick HybridKVCacheCoordinator,
        # which asserts it has ≥2 attention groups.
        if cls._is_pooling_model(vllm_config) and cache_config.enable_prefix_caching:
            logger.info("Disabling prefix caching: pooling/encoder-only model has no KV cache.")
            cache_config.enable_prefix_caching = False
        # After super(): CpuPlatform resets an SSM state dtype its CPU kernels lack to fp32.
        if is_mamba_hybrid:
            cls._apply_mamba_defaults(vllm_config)

        if vllm_config.model_config is not None:
            cls._set_vision_token_limit(vllm_config)
            cls._install_vision_slicing(vllm_config)

    @staticmethod
    def _apply_mamba_defaults(vllm_config: VllmConfig) -> None:
        """Mamba state settings the Spyre state-space layers support.

        Upstream's model hooks run before any platform hook and pick the ``align`` cache
        mode under prefix caching and, for NemotronH and the Qwen GDN models, an fp32
        SSM state.
        """
        from vllm.model_executor.models.config import MambaModelConfig

        cache_config = vllm_config.cache_config
        if cache_config.enable_prefix_caching:
            # Prefix caching needs the `align` mode's per-block state checkpoints,
            # which the Spyre layers do not write.
            # TODO: Enable prefix caching
            logger.info(
                "Disabling prefix caching: Mamba state caching is not yet supported on Spyre."
            )
            cache_config.enable_prefix_caching = False

            # Let upstream derive the `none` mode's one Mamba block per request again.
            cache_config.mamba_block_size = None
            MambaModelConfig.verify_and_update_config(vllm_config)
        # fp32 tensors next to the fp16 state update do not lower on Spyre (mixed
        # element arrangements); an fp16 state stays accurate over long decodes.
        for field in ("mamba_cache_dtype", "mamba_ssm_cache_dtype"):
            if getattr(cache_config, field) not in ("auto", "float16"):
                logger.info(
                    "Overriding %s=%s to float16 for Spyre.", field, getattr(cache_config, field)
                )
            setattr(cache_config, field, "float16")

    @classmethod
    def _align_hybrid_block_size(
        cls, vllm_config: VllmConfig, backend_cls: "type[AttentionBackend]"
    ) -> None:
        """Upstream's attention/Mamba page alignment, rounded up to a power-of-two block.

        The Spyre attention buckets need one. As in XPUPlatform's rounding, the padded
        Mamba page scales with the block, so it still equals an attention page. The
        caller's ``_check_aligned_block_size`` validates the rounded size.
        """
        super()._align_hybrid_block_size(vllm_config, backend_cls)
        cache_config = vllm_config.cache_config
        block_size = cache_config.block_size
        aligned = 1 << (block_size - 1).bit_length()
        if aligned != block_size:
            if cache_config.mamba_page_size_padded is not None:
                cache_config.mamba_page_size_padded = (
                    cache_config.mamba_page_size_padded // block_size * aligned
                )
            logger.info(
                "Rounding the hybrid KV block size %d up to %d tokens for the Spyre "
                "attention buckets.",
                block_size,
                aligned,
            )
            cache_config.block_size = aligned
        # The engine takes the smallest group block size as the global one, which the
        # attention builder checks against. Raising only a smaller Mamba block keeps one
        # Mamba block per request, which is all the `none` cache mode's block table holds.
        if cache_config.mamba_block_size is not None and cache_config.mamba_block_size < aligned:
            cache_config.mamba_block_size = aligned

    @classmethod
    def _install_vision_slicing(cls, vllm_config: VllmConfig) -> None:
        """Install the connector that spreads encoder passes (SPYRE_VISION_BLOCKS_PER_STEP)."""
        from dataclasses import asdict

        from vllm.config import ECTransferConfig

        from spyre_inference.v1.core.vision_slices import SpyreVisionSliceConnector, vision_slicing

        slicing = vision_slicing(vllm_config)
        cls._sliced_modalities = slicing.modalities if slicing is not None else ()
        if slicing is None:
            return
        cls._sliced_pixels_key = slicing.pixels_key
        # As a consumer, vLLM also lets requests carry pre-computed embeddings or none at
        # all; validate_request turns those away.
        vllm_config.ec_transfer_config = ECTransferConfig(
            ec_connector=SpyreVisionSliceConnector.__name__,
            ec_connector_module_path=SpyreVisionSliceConnector.__module__,
            ec_role="ec_consumer",
            ec_connector_extra_config={**asdict(slicing), "modalities": list(slicing.modalities)},
        )

    @staticmethod
    def _is_pooling_model(vllm_config: VllmConfig) -> bool:
        """Encoder / embedding / scoring models (no paged KV cache)."""
        model_config = vllm_config.model_config
        return getattr(model_config, "runner_type", None) == "pooling"

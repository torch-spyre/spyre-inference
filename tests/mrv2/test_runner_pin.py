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

"""The platform picks the V2 worker, and rejects what V2 lacks, a mismatched Triton gate,
and the removed SPYRE_MODEL_RUNNER=v1."""

import copy
from types import SimpleNamespace

import pytest
import vllm.logger
from vllm.config import VllmConfig

import spyre_inference
from spyre_inference import envs
from spyre_inference.platform import TorchSpyrePlatform
from spyre_inference.v1.worker.spyre import triton_gate


@pytest.fixture(scope="session")
def _base_config() -> VllmConfig:
    return VllmConfig()


@pytest.fixture
def vllm_config(monkeypatch: pytest.MonkeyPatch, _base_config: VllmConfig) -> VllmConfig:
    """Built under this process's real gate."""
    config = copy.deepcopy(_base_config)
    config.parallel_config.worker_cls = "auto"
    # __post_init__ resolved it; the platform hook sees the user's value or None.
    config.scheduler_config.disable_hybrid_kv_cache_manager = None
    return config


def _set_runner(monkeypatch: pytest.MonkeyPatch, runner: str | None) -> None:
    if runner is None:
        monkeypatch.delenv("SPYRE_MODEL_RUNNER", raising=False)
    else:
        monkeypatch.setenv("SPYRE_MODEL_RUNNER", runner)
    envs.clear_env_cache()
    monkeypatch.setattr(triton_gate, "check", lambda mrv2_kernels: None)


@pytest.mark.parametrize("runner", [None, "v2"])
def test_the_v2_worker_is_picked(
    monkeypatch: pytest.MonkeyPatch, vllm_config: VllmConfig, runner: str | None
) -> None:
    _set_runner(monkeypatch, runner)

    TorchSpyrePlatform.check_and_update_config(vllm_config)

    assert (
        vllm_config.parallel_config.worker_cls
        == "spyre_inference.v1.worker.spyre.worker.SpyreWorkerV2"
    )


def test_upstreams_standalone_cpu_runner_is_never_picked() -> None:
    """CpuPlatform picks it on Power and Z without Triton, and it rejects spec decode."""
    assert TorchSpyrePlatform.uses_standalone_cpu_model_runner() is False


@pytest.mark.parametrize("runner", ["v1", "v3"])
def test_any_other_runner_is_rejected(
    monkeypatch: pytest.MonkeyPatch, vllm_config: VllmConfig, runner: str
) -> None:
    _set_runner(monkeypatch, runner)

    with pytest.raises(ValueError, match=f"SPYRE_MODEL_RUNNER='{runner}': the V1 model runner"):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


@pytest.mark.parametrize(("requested", "disabled"), [(None, True), (True, True), (False, False)])
def test_hybrid_kv_cache_manager_is_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    vllm_config: VllmConfig,
    requested: bool | None,
    disabled: bool,
) -> None:
    _set_runner(monkeypatch, "v2")
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = requested

    TorchSpyrePlatform.check_and_update_config(vllm_config)

    assert vllm_config.scheduler_config.disable_hybrid_kv_cache_manager is disabled


@pytest.mark.usefixtures("vllm_config")
@pytest.mark.parametrize(("requested", "disabled"), [(None, True), (False, False)])
def test_hybrid_kv_cache_manager_setting_survives_config_init(
    monkeypatch: pytest.MonkeyPatch, requested: bool | None, disabled: bool
) -> None:
    """Through VllmConfig.__post_init__: the default-off rule relies on vLLM resolving its
    unset default after the platform hook."""
    from vllm.config import SchedulerConfig
    from vllm.platforms import current_platform

    assert isinstance(current_platform, TorchSpyrePlatform)
    _set_runner(monkeypatch, "v2")

    config = VllmConfig(
        scheduler_config=SchedulerConfig.default_factory(disable_hybrid_kv_cache_manager=requested)
    )

    assert config.scheduler_config.disable_hybrid_kv_cache_manager is disabled


@pytest.mark.parametrize(
    ("feature", "configure"),
    [
        pytest.param(
            "speculative decoding other than DFlash/XPress, N-gram and suffix",
            lambda c: setattr(c, "speculative_config", SimpleNamespace(method="eagle3")),
            id="spec-decode-unsupported",
        ),
        pytest.param(
            "adaptive draft verification",
            lambda c: setattr(
                c,
                "speculative_config",
                SimpleNamespace(method="dflash", enable_adaptive_verification=True),
            ),
            id="adaptive-verification",
        ),
        pytest.param(
            "batch-sharded sampling",
            lambda c: setattr(c.parallel_config, "enable_batch_sharded_sampling", True),
            id="batch-sharded-sampling",
        ),
        pytest.param(
            "cudagraph_mm_encoder",
            lambda c: setattr(c.compilation_config, "cudagraph_mm_encoder", True),
            id="cudagraph-mm-encoder",
        ),
        pytest.param(
            "prefill context parallelism",
            lambda c: setattr(c.parallel_config, "prefill_context_parallel_size", 2),
            id="pcp",
        ),
        pytest.param(
            "HiSparse",
            lambda c: setattr(c.attention_config, "hisparse_config", object()),
            id="hisparse",
        ),
        pytest.param(
            "watermarking",
            lambda c: setattr(c, "watermark_config", object()),
            id="watermark",
        ),
        pytest.param(
            "AuxOutput",
            lambda c: setattr(c.aux_output_config, "enable_return_routed_experts", True),
            id="aux-output",
        ),
    ],
)
def test_unsupported_v2_features_fail_at_startup(
    monkeypatch: pytest.MonkeyPatch, vllm_config: VllmConfig, feature: str, configure
) -> None:
    _set_runner(monkeypatch, "v2")
    configure(vllm_config)

    with pytest.raises(ValueError, match=f"V2 model runner does not support {feature}"):
        TorchSpyrePlatform._reject_unsupported_v2_features(vllm_config)


def test_a_plain_v2_config_passes_the_feature_check(
    monkeypatch: pytest.MonkeyPatch, vllm_config: VllmConfig
) -> None:
    _set_runner(monkeypatch, "v2")
    TorchSpyrePlatform._reject_unsupported_v2_features(vllm_config)


def test_suffix_decoding_passes_the_v2_feature_check(
    monkeypatch: pytest.MonkeyPatch, vllm_config: VllmConfig
) -> None:
    _set_runner(monkeypatch, "v2")
    vllm_config.speculative_config = SimpleNamespace(  # ty: ignore[invalid-assignment]
        method="suffix"
    )
    TorchSpyrePlatform._reject_unsupported_v2_features(vllm_config)


def test_ngram_decoding_passes_the_v2_feature_check(
    monkeypatch: pytest.MonkeyPatch, vllm_config: VllmConfig
) -> None:
    _set_runner(monkeypatch, "v2")
    vllm_config.speculative_config = SimpleNamespace(  # ty: ignore[invalid-assignment]
        method="ngram"
    )
    TorchSpyrePlatform._reject_unsupported_v2_features(vllm_config)


def test_v2_check_and_update_config_runs_the_feature_check(
    monkeypatch: pytest.MonkeyPatch, vllm_config: VllmConfig
) -> None:
    _set_runner(monkeypatch, "v2")
    vllm_config.compilation_config.cudagraph_mm_encoder = True

    with pytest.raises(ValueError, match="does not support cudagraph_mm_encoder"):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


@pytest.mark.parametrize(
    ("kernels", "has_triton"),
    [
        pytest.param("triton", False, id="triton_got_placeholders"),
        pytest.param("host", True, id="host_got_triton"),
    ],
)
def test_gate_must_match_the_kernel_source(
    monkeypatch: pytest.MonkeyPatch,
    vllm_config: VllmConfig,
    kernels: str,
    has_triton: bool,
) -> None:
    """E.g. SPYRE_MRV2_KERNELS set after `import vllm`, or a gate error at plugin load."""
    monkeypatch.delenv("SPYRE_MODEL_RUNNER", raising=False)
    monkeypatch.setenv("SPYRE_MRV2_KERNELS", kernels)
    envs.clear_env_cache()
    monkeypatch.setattr("vllm.triton_utils.HAS_TRITON", has_triton)
    monkeypatch.setattr(triton_gate, "has_triton_cpu", lambda: True)

    with pytest.raises(
        ValueError, match=f"SPYRE_MRV2_KERNELS={kernels} needs HAS_TRITON={not has_triton}"
    ):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


def test_v2_on_triton_needs_triton_cpu(
    monkeypatch: pytest.MonkeyPatch, vllm_config: VllmConfig
) -> None:
    monkeypatch.delenv("SPYRE_MODEL_RUNNER", raising=False)
    monkeypatch.setenv("SPYRE_MRV2_KERNELS", "triton")
    envs.clear_env_cache()
    monkeypatch.setattr(triton_gate, "has_triton_cpu", lambda: False)

    with pytest.raises(ValueError, match="needs triton-cpu"):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


def test_kernels_changed_after_import_are_rejected(
    monkeypatch: pytest.MonkeyPatch, vllm_config: VllmConfig
) -> None:
    """The env cache still holds the value register() saw; the check must not trust it."""
    monkeypatch.delenv("SPYRE_MODEL_RUNNER", raising=False)
    monkeypatch.delenv("SPYRE_MRV2_KERNELS", raising=False)
    envs.clear_env_cache()
    assert envs.SPYRE_MRV2_KERNELS == "host"
    monkeypatch.setattr(triton_gate, "has_triton_cpu", lambda: True)
    monkeypatch.setenv("SPYRE_MRV2_KERNELS", "triton")

    with pytest.raises(ValueError, match="SPYRE_MRV2_KERNELS=triton needs HAS_TRITON=True"):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


def test_register_logs_a_gate_error_and_keeps_the_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """vLLM's plugin probe would swallow a raise and silently pick another platform."""

    def _fail() -> None:
        raise ModuleNotFoundError("triton.backends")

    logged = []
    monkeypatch.setattr(triton_gate, "close", _fail)
    monkeypatch.setattr(triton_gate, "open", _fail)
    monkeypatch.setattr(
        vllm.logger,
        "init_logger",
        lambda name: type("L", (), {"exception": lambda self, msg: logged.append(msg)})(),
    )

    assert spyre_inference.register() == "spyre_inference.platform.TorchSpyrePlatform"
    assert logged == ["Spyre Triton gate could not be applied"]


def test_the_config_hook_sweeps_the_launch_sites(
    monkeypatch: pytest.MonkeyPatch, vllm_config: VllmConfig
) -> None:
    """Once per engine here, rather than parsing vLLM's sources in every worker."""
    from spyre_inference.v1.worker.spyre import kernels

    _set_runner(monkeypatch, "v2")

    def swept() -> None:
        raise RuntimeError("swept")

    monkeypatch.setattr(kernels, "check_launch_sites", swept)
    with pytest.raises(RuntimeError, match="swept"):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


def test_every_speculator_the_kernel_sweep_skips_is_refused(
    monkeypatch: pytest.MonkeyPatch, vllm_config: VllmConfig
) -> None:
    """The sweep leaves out the kernels of the speculators the platform refuses; one it
    started accepting would launch kernels nothing binds."""
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.worker.gpu.spec_decode import speculator_config

    from spyre_inference.v1.worker.spyre import kernels

    _set_runner(monkeypatch, "v2")
    skipped = []
    for method, qualname in speculator_config._CONFIG_BY_METHOD.items():
        target = resolve_obj_by_qualname(qualname).speculator_class
        module = (target or "").rpartition(".")[0].removeprefix("vllm.v1.worker.")
        if module not in kernels._sweep()[0]:
            continue
        skipped.append(method)
        vllm_config.speculative_config = SimpleNamespace(method=method)  # ty: ignore[invalid-assignment]
        with pytest.raises(ValueError, match="speculative decoding other than DFlash"):
            TorchSpyrePlatform._reject_unsupported_v2_features(vllm_config)
    assert skipped and "dflash" not in skipped
    # Modules DFlash imports from a refused speculator's package are swept.
    assert "gpu.spec_decode.eagle.eagle3_utils" not in kernels._sweep()[0]


def test_every_accepted_dflash_draft_runs_a_swept_speculator() -> None:
    """Under method="dflash" the draft's declared config picks the speculator, which the
    method walk above can't see; the draft allowlist must not admit a skipped one."""
    from vllm.model_executor.models.registry import _SPECULATIVE_DECODING_MODELS
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

    from spyre_inference.v1.spec_decode.config import SUPPORTED_DRAFTS
    from spyre_inference.v1.worker.spyre import kernels

    for architecture in sorted(SUPPORTED_DRAFTS):
        module, name = _SPECULATIVE_DECODING_MODELS[architecture]
        model = resolve_obj_by_qualname(f"vllm.model_executor.models.{module}.{name}")
        config = getattr(model, "speculator_config_class", None) or DFlashSpeculatorConfig
        if isinstance(config, str):
            config = resolve_obj_by_qualname(config)
        assert issubclass(config, DFlashSpeculatorConfig), architecture
        speculator = config.speculator_class.rpartition(".")[0].removeprefix("vllm.v1.worker.")
        assert speculator not in kernels._sweep()[0], (architecture, speculator)

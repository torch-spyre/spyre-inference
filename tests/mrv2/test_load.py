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

"""load.py: the wrapped loader, the swapped upstream names, and a real
SpyreModelRunnerV2.load_model through upstream's own body."""

import os
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from vllm.config import CompilationMode
from vllm.model_executor.models.interfaces import SupportsEagle3, supports_eagle3
from vllm.v1.worker.gpu import model_runner as upstream
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import set_eagle3_aux_hidden_state_layers

from spyre_inference.v1.worker.spyre import load
from spyre_inference.v1.worker.spyre.model_states.base import SpyreModelStateMixin
from spyre_inference.v1.worker.spyre.model_wrapper import _SpyreModelWrapper, unwrap_model
from spyre_inference.v1.worker.spyre.pool.pooling_runner import SpyrePoolingRunner

from .fakes import FakeModel

_ALL = ("get_model_loader", "init_model_state", "PoolingRunner", "compile_model_with_stock_torch")


def _snapshot() -> dict[str, object]:
    return {name: getattr(upstream, name) for name in _ALL}


def _runner(**attrs) -> SimpleNamespace:
    defaults = {
        "spyre_device": torch.device("cpu"),
        "max_num_reqs": 4,
        "max_num_tokens": 2048,
        "lora_config": None,
        "speculator": None,
        "num_speculative_steps": 0,
        "use_aux_hidden_state_outputs": False,
        "parallel_config": SimpleNamespace(enable_batch_sharded_sampling=False),
        "is_pooling_model": False,
        "compilation_config": SimpleNamespace(mode=CompilationMode.STOCK_TORCH_COMPILE),
    }
    return SimpleNamespace(**{**defaults, **attrs})


def _vllm_config(runner_type: str = "generate", max_logprobs: int = 20) -> SimpleNamespace:
    return SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=CompilationMode.STOCK_TORCH_COMPILE, static_forward_context={}
        ),
        model_config=SimpleNamespace(
            enforce_eager=False,
            runner_type=runner_type,
            dtype=torch.float16,
            max_logprobs=max_logprobs,
            model_class_overrides={},
        ),
    )


class _Loader:
    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.load_config = "load-config"

    def load_model(self, *, vllm_config, model_config) -> nn.Module:
        return self.model


def _wrap(loader: "_Loader", runner: SimpleNamespace) -> "load._SpyreModelLoaderWrapper":
    """The wrapper over a fake loader and runner, which stand in for the typed ones."""
    return load._SpyreModelLoaderWrapper(loader, runner)  # ty: ignore[invalid-argument-type]


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the shared load steps _SpyreModelLoaderWrapper runs, in order."""
    calls: list[str] = []

    def record(name, result=None):
        return lambda *args, **kwargs: calls.append(name) or result

    for name in (
        "install_pad_loaders",
        "check_spyre_model",
        "fix_padded_model",
        "resolve_kv_scales",
        "move_model_to_spyre",
        "check_multimodal_towers",
    ):
        monkeypatch.setattr(load, name, record(name))
    monkeypatch.setattr(load, "get_model_architecture", lambda config: (None, "FakeModel"))
    monkeypatch.setattr(load, "configure_pooling_for_spyre", record("configure_pooling", True))
    monkeypatch.setattr(load, "encoder_len_ladder", lambda config: [])
    monkeypatch.setattr(
        load, "compile_for_spyre", lambda model, config: calls.append("compile") or model
    )
    monkeypatch.setattr(load.SpyreShapeBucketer, "for_config", staticmethod(lambda config: None))
    return calls


def test_the_loader_runs_the_shared_steps_and_returns_the_wrapper(steps) -> None:
    model = FakeModel()
    runner = _runner()
    config = _vllm_config()

    wrapper = _wrap(_Loader(model), runner).load_model(
        vllm_config=config, model_config=config.model_config
    )

    assert steps == [
        "install_pad_loaders",
        "check_spyre_model",
        "fix_padded_model",
        "resolve_kv_scales",
        "move_model_to_spyre",
        "check_multimodal_towers",
        "compile",
    ]
    assert isinstance(wrapper, _SpyreModelWrapper) and wrapper._model is model
    assert runner.pooling_on_spyre is False
    assert wrapper._keep_outputs_on_device is False


@pytest.mark.parametrize(
    ("architecture", "overrides", "check_ran"),
    [
        pytest.param("LlamaForCausalLM", {}, True, id="no-override-runs-the-check"),
        pytest.param(
            "LlamaForCausalLM",
            {"LlamaForCausalLM": "vllm.model_executor.models.llama:LlamaForCausalLM"},
            False,
            id="native-llama-a-b-leg-skips-the-check",
        ),
        pytest.param(
            "Qwen3ForCausalLM",
            {"LlamaForCausalLM": "vllm.model_executor.models.llama:LlamaForCausalLM"},
            True,
            id="override-for-another-architecture-still-checks",
        ),
        pytest.param(
            "LlamaForCausalLM",
            {"LlamaForCausalLM": "spyre_inference.models.gemma4:SpyreGemma4ForCausalLM"},
            True,
            id="non-vllm-override-runs-the-check",
        ),
        pytest.param(
            "LlamaForCausalLM",
            {"LlamaForCausalLM": "my_local_models:LlamaForCausalLM"},
            True,
            id="off-tree-override-runs-the-check",
        ),
        # The documented limitation: an in-tree target that is not the architecture's own
        # class still skips the check — there is no in-tree marker to tell it apart.
        pytest.param(
            "LlamaForCausalLM",
            {"LlamaForCausalLM": "vllm.model_executor.models.qwen3:Qwen3ForCausalLM"},
            False,
            id="in-tree-override-skips-even-when-the-class-is-wrong",
        ),
    ],
)
def test_override_decides_whether_the_spyre_check_runs(
    steps, monkeypatch, architecture, overrides, check_ran
) -> None:
    config = _vllm_config()
    config.model_config.model_class_overrides = overrides
    monkeypatch.setattr(load, "get_model_architecture", lambda config: (None, architecture))

    _wrap(_Loader(FakeModel()), _runner()).load_model(
        vllm_config=config, model_config=config.model_config
    )

    assert ("check_spyre_model" in steps) is check_ran


def test_a_pooling_model_keeps_its_outputs_on_spyre(steps) -> None:
    runner = _runner()
    config = _vllm_config("pooling")

    wrapper = _wrap(_Loader(FakeModel()), runner).load_model(
        vllm_config=config, model_config=config.model_config
    )

    assert "configure_pooling" in steps
    assert runner.pooling_on_spyre is True and wrapper._keep_outputs_on_device is True


@pytest.mark.parametrize(
    ("runner_type", "max_logprobs", "max_num_tokens", "want"),
    [
        pytest.param("generate", 20, 2048, [4, 1024], id="prompt-logprobs-chunk"),
        pytest.param("generate", 20, 512, [4, 512], id="chunk-capped-at-the-batch"),
        pytest.param("generate", 0, 2048, [4], id="logprobs-disabled"),
        pytest.param("pooling", 20, 2048, [4], id="pooling"),
    ],
)
def test_row_buckets_cover_the_prompt_logprobs_chunk(
    steps, monkeypatch, runner_type, max_logprobs, max_num_tokens, want
) -> None:
    """MRV2 projects prompt logprobs 1024 rows at a time, wider than any sampled-row
    bucket, so compiled serving would compile that width mid-request."""
    bucketer = SimpleNamespace(bucket_sizes=[64, 128, 2048])
    monkeypatch.setattr(load.SpyreShapeBucketer, "for_config", staticmethod(lambda c: bucketer))
    config = _vllm_config(runner_type, max_logprobs)

    wrapper = _wrap(_Loader(FakeModel()), _runner(max_num_tokens=max_num_tokens)).load_model(
        vllm_config=config, model_config=config.model_config
    )

    assert wrapper._logits_row_buckets == want


@pytest.mark.parametrize(
    ("runner_type", "bucketed", "want"),
    [
        pytest.param("generate", True, True, id="generate"),
        pytest.param("generate", False, False, id="unbucketed"),
        pytest.param("pooling", True, False, id="pooling"),
    ],
)
def test_a_bucketed_decoder_selects_sampled_rows_on_spyre(
    steps, monkeypatch, runner_type, bucketed, want
) -> None:
    """As V1 does, so only the logits cross to the host, not the whole body output."""
    bucketer = SimpleNamespace(bucket_sizes=[4, 512]) if bucketed else None
    monkeypatch.setattr(load.SpyreShapeBucketer, "for_config", staticmethod(lambda c: bucketer))
    config = _vllm_config(runner_type)

    wrapper = _wrap(_Loader(FakeModel()), _runner()).load_model(
        vllm_config=config, model_config=config.model_config
    )

    assert wrapper._sample_rows_on_device is want


def test_row_buckets_cover_every_verified_draft_row(steps, monkeypatch) -> None:
    """A verify step projects num_reqs x (drafts + 1) rows, not one row per request."""
    bucketer = SimpleNamespace(bucket_sizes=[16, 32, 64, 128])
    monkeypatch.setattr(load.SpyreShapeBucketer, "for_config", staticmethod(lambda c: bucketer))
    config = _vllm_config(max_logprobs=0)
    runner = _runner(num_speculative_steps=15, use_aux_hidden_state_outputs=True)

    wrapper = _wrap(_Loader(FakeModel()), runner).load_model(
        vllm_config=config, model_config=config.model_config
    )

    assert wrapper._logits_row_buckets == [16, 32, 64]
    assert wrapper._keep_aux_hidden_states_on_device is True


class _Eagle3Model(FakeModel, SupportsEagle3):
    def __init__(self) -> None:
        super().__init__()
        self.aux_layers: tuple[int, ...] = ()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.aux_layers = layers

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return (1, 2)


def test_upstreams_aux_layer_setup_accepts_an_eagle3_models_wrapper(steps) -> None:
    """SupportsEagle3 is a runtime Protocol, which attribute forwarding alone doesn't
    satisfy; upstream's set_eagle3_aux_hidden_state_layers raises on a plain wrapper."""
    config = _vllm_config()
    model = _Eagle3Model()
    wrapper = _wrap(_Loader(model), _runner()).load_model(
        vllm_config=config, model_config=config.model_config
    )
    spec = SimpleNamespace(draft_model_config=None)

    set_eagle3_aux_hidden_state_layers(wrapper, spec)

    assert isinstance(wrapper, _SpyreModelWrapper) and model.aux_layers == (1, 2)


def test_a_model_without_the_interface_gets_the_plain_wrapper(steps) -> None:
    config = _vllm_config()
    wrapper = _wrap(_Loader(FakeModel()), _runner()).load_model(
        vllm_config=config, model_config=config.model_config
    )
    assert not supports_eagle3(wrapper)
    with pytest.raises(RuntimeError, match="EAGLE3 interface"):
        set_eagle3_aux_hidden_state_layers(wrapper, SimpleNamespace(draft_model_config=None))


def test_the_loader_forwards_everything_else() -> None:
    loader = _wrap(_Loader(FakeModel()), _runner())
    assert loader.load_config == "load-config"


def test_swapped_names_are_restored_after_a_raise() -> None:
    before = _snapshot()
    with pytest.raises(RuntimeError, match="boom"), load._patched(_runner()):
        during = _snapshot()
        assert all(during[name] is not before[name] for name in during)
        assert issubclass(upstream.PoolingRunner, SpyrePoolingRunner)
        raise RuntimeError("boom")
    assert _snapshot() == before


def _load_through(runner, reached: set[str]) -> None:
    """Stand in for upstream's load_model, looking up only the names in ``reached``."""
    if "get_model_loader" in reached:
        upstream.get_model_loader(None)
    if "init_model_state" in reached:
        upstream.init_model_state(None, None, None, None)
    if "PoolingRunner" in reached:
        upstream.PoolingRunner(FakeModel(), _vllm_config(runner_type="pooling"))
    if "compile_model_with_stock_torch" in reached:
        upstream.compile_model_with_stock_torch(FakeModel(), _vllm_config())


@pytest.fixture
def stub_targets(monkeypatch):
    """The swapped-in callables' own work, which this check doesn't need."""
    monkeypatch.setattr(upstream, "get_model_loader", lambda load_config: None)
    monkeypatch.setattr(load, "_SpyreModelLoaderWrapper", lambda loader, runner: None)
    monkeypatch.setattr(load, "resolve_spyre_model_state", lambda *args: None)
    monkeypatch.setattr(SpyrePoolingRunner, "__init__", lambda self, *args: None)


def test_upstreams_stock_compile_is_a_no_op_inside(monkeypatch, stub_targets) -> None:
    compiled = []
    monkeypatch.setattr(nn.Module, "compile", lambda self, **kw: compiled.append(self))
    with load._patched(_runner()):
        _load_through(
            _runner(), {"get_model_loader", "init_model_state", "compile_model_with_stock_torch"}
        )
    assert compiled == []


@pytest.mark.parametrize(
    "bypassed",
    _ALL,
)
def test_a_swap_upstream_bypasses_fails_loudly(stub_targets, bypassed) -> None:
    """A vLLM bump that imports one of these locally would otherwise make the swap a
    silent no-op: Spyre's loader or model state never installed, or a whole-model
    stock compile over the block graphs."""
    runner = _runner(is_pooling_model=True)
    reached = set(_ALL) - {bypassed}
    with pytest.raises(RuntimeError, match=bypassed), load._patched(runner):
        _load_through(runner, reached)


def test_swaps_load_model_may_skip_are_not_required(stub_targets) -> None:
    """No PoolingRunner for a generative model, no stock compile when eager."""
    runner = _runner(compilation_config=SimpleNamespace(mode=CompilationMode.NONE))
    with load._patched(runner):
        _load_through(runner, {"get_model_loader", "init_model_state"})


def test_every_swap_is_checked(stub_targets) -> None:
    """A fifth swap without its _required entry would never report a bypass."""
    assert set(load._required(_runner(is_pooling_model=True))) == set(_ALL)


def test_a_bypass_is_reported_when_load_model_then_fails(stub_targets) -> None:
    """A bypassed loader can be what makes load_model fail further on; the original
    error still propagates, carrying the bypass."""
    with pytest.raises(ValueError, match="bad checkpoint") as info, load._patched(_runner()):
        _load_through(_runner(), {"init_model_state"})
        raise ValueError("bad checkpoint")
    assert any("bypassed Spyre's swap of ['get_model_loader']" in n for n in info.value.__notes__)


def test_a_failure_before_any_swap_adds_no_note(stub_targets) -> None:
    """A bad config fails before load_model reaches a swap; that's no evidence of a
    bypass, so a note there would only mislead."""
    with pytest.raises(ValueError, match="bad config") as info, load._patched(_runner()):
        raise ValueError("bad config")
    assert not getattr(info.value, "__notes__", None)


def test_a_failure_after_the_swaps_ran_adds_no_note(stub_targets) -> None:
    with pytest.raises(ValueError) as info, load._patched(_runner()):
        _load_through(_runner(), set(_ALL) - {"PoolingRunner"})
        raise ValueError("late failure")
    assert not getattr(info.value, "__notes__", None)


def test_load_refuses_batch_sharding_and_caller_built_models() -> None:
    with pytest.raises(NotImplementedError, match="Batch-sharded sampling"):
        load.load_and_wrap(
            _runner(parallel_config=SimpleNamespace(enable_batch_sharded_sampling=True))
        )
    with pytest.raises(NotImplementedError, match="caller-built"):
        load.load_and_wrap(_runner(), model=FakeModel())


def test_load_wires_the_pooling_runner_to_the_model_state(monkeypatch, stub_targets) -> None:
    pooling_runner = SpyrePoolingRunner.__new__(SpyrePoolingRunner)
    model_state = SimpleNamespace(encoder_plan="plan")

    def upstream_load_model(runner, *args, **kwargs):
        _load_through(runner, set(_ALL))
        runner.model_state, runner.pooling_runner = model_state, pooling_runner
        runner.pooling_on_spyre = True
        runner.model_memory_usage = 123

    monkeypatch.setattr(GPUModelRunner, "load_model", upstream_load_model)
    runner = _runner(spyre_device=torch.device("meta"), is_pooling_model=True)

    load.load_and_wrap(runner)

    assert runner.model_memory_usage == 0
    assert pooling_runner.pooling_on_spyre is True
    assert pooling_runner.spyre_device == torch.device("meta")
    assert pooling_runner.encoder_plan_source() == "plan"


def test_unwrap_reaches_the_bare_model() -> None:
    model = FakeModel()
    compiled = SimpleNamespace(_orig_mod=model)
    wrapper = _SpyreModelWrapper(compiled, torch.device("cpu"), model_dtype=torch.float16)  # ty: ignore[invalid-argument-type]
    assert unwrap_model(wrapper) is model
    assert unwrap_model(model) is model


def test_generation_tasks_are_read_off_the_bare_model() -> None:
    """Upstream's is_text_generation_model needs a vllm_config kwarg on __init__,
    which the wrapper lacks, so a generative model would report no tasks."""
    model = FakeModel()

    class Upstream:
        def get_supported_generation_tasks(self):
            return (self.model,)

    class State(SpyreModelStateMixin, Upstream):
        pass

    state = State.__new__(State)
    wrapper = _SpyreModelWrapper(model, torch.device("cpu"), model_dtype=torch.float16)
    state.model = wrapper

    assert state.get_supported_generation_tasks() == (model,)
    assert state.model is wrapper


def test_load_model_through_upstreams_body() -> None:
    """A real SpyreModelRunnerV2 and upstream's load_model, on a dummy-weight decoder
    kept on the host, in a fresh process for its distributed groups and device shims."""
    script = textwrap.dedent("""
        import torch
        from vllm.config import (
            CacheConfig, CompilationConfig, CompilationMode, LoadConfig, ModelConfig,
            VllmConfig, set_current_vllm_config,
        )
        from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment
        from vllm.v1.worker.gpu import model_runner as upstream

        from spyre_inference.v1.worker.spyre import device_shims
        from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2
        from spyre_inference.v1.worker.spyre.model_states.base import SpyreModelStateMixin
        from spyre_inference.v1.worker.spyre.model_wrapper import _SpyreModelWrapper

        from spyre_inference.v1.worker.spyre import load

        stock = []
        upstream.compile_model_with_stock_torch = lambda model, config: stock.append(model)
        # Not enforce_eager: that resets the mode to NONE and upstream's stock branch
        # would never run. The block compile itself is stubbed to keep the model on CPU.
        load.compile_for_spyre = lambda model, config: model
        device_shims.install()
        config = VllmConfig(
            model_config=ModelConfig(
                model="ibm-ai-platform/micro-g3.3-8b-instruct-1b", max_model_len=256,
            ),
            cache_config=CacheConfig(block_size=64),
            load_config=LoadConfig(load_format="dummy"),
            compilation_config=CompilationConfig(mode=CompilationMode.STOCK_TORCH_COMPILE),
        )
        with set_current_vllm_config(config):
            init_distributed_environment(1, 0, "file://{store}", 0, "gloo")
            ensure_model_parallel_initialized(1, 1)
            runner = SpyreModelRunnerV2(config, torch.device("cpu"))
            runner.load_model()
            print("MODE", config.compilation_config.mode.name)
            print("WRAPPER", isinstance(runner.model, _SpyreModelWrapper))
            print("STATE", isinstance(runner.model_state, SpyreModelStateMixin))
            print("STATE_HOLDS_WRAPPER", runner.model_state.model is runner.model)
            print("SAMPLER", runner.sampler is not None)
            print("UNWRAPPED", type(runner.get_model()).__name__)
            print("TASKS", runner.get_supported_tasks())
            print("STOCK_COMPILES", len(stock))
            print("MEMORY", runner.model_memory_usage)
    """)
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [sys.executable, "-c", script.replace("{store}", os.path.join(tmp, "store"))],
            capture_output=True,
            text=True,
            env=os.environ,
            timeout=600,
        )
    assert result.returncode == 0, result.stderr[-4000:]
    got = dict(
        line.split(" ", 1) for line in result.stdout.splitlines() if line.split(" ")[0].isupper()
    )
    assert got == {
        "MODE": "STOCK_TORCH_COMPILE",
        "WRAPPER": "True",
        "STATE": "True",
        "STATE_HOLDS_WRAPPER": "True",
        "SAMPLER": "True",
        "UNWRAPPED": "GraniteForCausalLM",
        "TASKS": "('generate',)",
        "STOCK_COMPILES": "0",
        "MEMORY": "0",
    }, result.stdout[-3000:]


@pytest.mark.subprocess_isolated
def test_load_model_with_lora_wraps_spyre_layers_before_compile() -> None:
    """LoRA through a real SpyreModelRunnerV2: the layers are wrapped in the host model
    the blocks compile from, the run stays compiled, and an adapter set on the packed QKV
    layer adds the per-token delta upstream's punica semantics define."""
    script = textwrap.dedent("""
        import torch
        from vllm.config import (
            CacheConfig, CompilationConfig, CompilationMode, LoadConfig, LoRAConfig,
            ModelConfig, VllmConfig, set_current_vllm_config,
        )
        from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment
        from vllm.lora.layers import BaseLayerWithLoRA, LoRAMapping

        from spyre_inference.lora import SpyreLinearLoRAMixin
        from spyre_inference.v1.worker.spyre import device_shims, load
        from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2

        compiled = []
        load.compile_for_spyre = lambda model, config: (compiled.append(model) or model, 0)
        device_shims.install()
        config = VllmConfig(
            model_config=ModelConfig(
                model="ibm-ai-platform/micro-g3.3-8b-instruct-1b", max_model_len=256,
            ),
            cache_config=CacheConfig(block_size=64),
            load_config=LoadConfig(load_format="dummy"),
            compilation_config=CompilationConfig(mode=CompilationMode.STOCK_TORCH_COMPILE),
            lora_config=LoRAConfig(max_loras=2, max_lora_rank=8),
        )
        with set_current_vllm_config(config):
            init_distributed_environment(1, 0, "file://{store}", 0, "gloo")
            ensure_model_parallel_initialized(1, 1)
            runner = SpyreModelRunnerV2(config, torch.device("cpu"))
            runner.load_model()
            model = runner.get_model()
            lora_layers = [m for m in model.modules() if isinstance(m, BaseLayerWithLoRA)]
            print("MODE", config.compilation_config.mode.name)
            print("COMPILED_HOLDS_LORA", any(
                isinstance(m, BaseLayerWithLoRA) for m in compiled[0].modules()
            ))
            print("ALL_SPYRE", bool(lora_layers) and all(
                isinstance(m, SpyreLinearLoRAMixin) for m in lora_layers
            ))

            qkv = next(m for m in lora_layers if len(m.lora_a_stacked) == 3)
            gen = torch.Generator().manual_seed(0)
            a = [torch.randn(8, qkv.input_size, generator=gen).half() for _ in range(3)]
            b = [torch.randn(n, 8, generator=gen).half() * 0.1 for n in qkv.output_slices]
            qkv.set_lora(1, a, b)
            # Token 0 uses the adapter in slot 1 (id 7), token 1 none, rows 2-3 are padding.
            mapping = LoRAMapping((7, 0), (7, 0), is_prefill=True)
            qkv.punica_wrapper.update_metadata(mapping, [None, 7], 3, 32)
            x = torch.randn(4, qkv.input_size, generator=gen).half()
            first = lambda out: out[0] if isinstance(out, tuple) else out
            got = first(qkv(x)).float()
            base = first(qkv.base_layer(x)).float()
            delta = torch.cat([x[0].float() @ ai.float().T @ bi.float().T for ai, bi in zip(a, b)])
            print("LORA_TOKEN", torch.allclose(got[0], base[0] + delta, atol=0.1, rtol=0.05))
            print("PLAIN_ROWS", torch.allclose(got[1:], base[1:]))
    """)
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [sys.executable, "-c", script.replace("{store}", os.path.join(tmp, "store"))],
            capture_output=True,
            text=True,
            env={**os.environ, "SPYRE_MODEL_RUNNER": "v2"},
            timeout=600,
        )
    assert result.returncode == 0, result.stderr[-4000:]
    got = dict(
        line.split(" ", 1) for line in result.stdout.splitlines() if line.split(" ")[0].isupper()
    )
    assert got == {
        "MODE": "STOCK_TORCH_COMPILE",
        "COMPILED_HOLDS_LORA": "True",
        "ALL_SPYRE": "True",
        "LORA_TOKEN": "True",
        "PLAIN_ROWS": "True",
    }, result.stdout[-3000:]

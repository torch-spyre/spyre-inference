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

"""Per-block compile granularity: block discovery, in-place wrapping, artifact reuse.

Only the artifact-reuse test traces, and tracing resolves the accelerator stream,
which opens the single contested Spyre card -- hence its ``compile`` marker. The
rest is device-free and stays in the smoke job.
"""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn
from vllm.config import CompilationMode
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.models.utils import PPMissingLayer

from spyre_inference.v1.worker import compile_guard
from spyre_inference.v1.worker.compile_granularity import (
    _is_decoder_attention_like,
    block_group_size,
    compile_block_runs,
    compile_blocks,
    compile_for_spyre,
    compile_granularity,
    repeated_block_lists,
)


@pytest.fixture
def isolated_dynamo_state():
    """Bound this test's Dynamo cache churn; save and restore the global counters."""
    import copy

    import torch._dynamo as dynamo
    from torch._dynamo.utils import counters

    saved = copy.deepcopy(counters)
    dynamo.reset()
    try:
        yield
    finally:
        dynamo.reset()
        counters.clear()
        counters.update(saved)


def _fake_attention() -> Attention:
    """Skips ``Attention.__init__``, which needs a full model config."""
    attn = Attention.__new__(Attention)
    nn.Module.__init__(attn)
    return attn


def _hf_decoder_attention(implementation: str = "vllm", layer_idx: int = 0) -> nn.Module:
    """HF dispatcher that TransformersForCausalLM points at vLLM KV-cache attention."""

    class GraniteAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.config = types.SimpleNamespace(_attn_implementation=implementation)
            self.q_proj = nn.Linear(4, 4)

    return GraniteAttention()


def _hf_decoder_stack(implementation: str = "vllm") -> nn.Module:
    class GraniteDecoderLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _hf_decoder_attention(implementation)

        # The compile guard registers a block's own `forward`; nn.Module's placeholder
        # is skipped.
        def forward(self, x):
            return x

    class GraniteModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([GraniteDecoderLayer() for _ in range(3)])

    return GraniteModel()


class _Block(nn.Module):
    """Threads a residual like a real decoder layer: ``residual is None`` on layer 0
    is a trace-time branch, so layer 0 compiles to its own graph."""

    def __init__(self, hidden: int):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.attn = _fake_attention()
        self.o_proj = nn.Linear(hidden, hidden)
        self.post_attention_layernorm = nn.LayerNorm(hidden)
        self.up = nn.Linear(hidden, 2 * hidden)
        self.down = nn.Linear(2 * hidden, hidden)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = x
            h = self.input_layernorm(x)
        else:
            residual = x + residual
            h = self.input_layernorm(residual)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        x = self.o_proj(torch.softmax(q * k, dim=-1) * v)
        h = self.post_attention_layernorm(x)
        return self.down(torch.relu(self.up(h))), residual


class _MambaBlock(nn.Module):
    """Attention-free layer, as in a hybrid Mamba+attention stack."""

    def __init__(self, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.proj = nn.Linear(hidden, hidden)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = x
        else:
            residual = x + residual
        return self.proj(self.norm(residual)), residual


class _Backbone(nn.Module):
    def __init__(self, hidden: int, num_layers: int, num_missing: int = 0, hybrid: bool = False):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, hidden)
        blocks: list[nn.Module] = []
        for i in range(num_layers):
            blocks.append(_MambaBlock(hidden) if hybrid and i % 2 else _Block(hidden))
        self.layers = nn.ModuleList(blocks + [PPMissingLayer() for _ in range(num_missing)])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            x, residual = layer(x, residual)
        return self.norm(x + residual)


class _Model(nn.Module):
    def __init__(
        self, hidden: int = 32, num_layers: int = 4, num_missing: int = 0, hybrid: bool = False
    ):
        super().__init__()
        self.model = _Backbone(hidden, num_layers, num_missing, hybrid)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)


def _compile(
    model: nn.Module, enforce_eager: bool = False, speculative_config: object | None = None
) -> nn.Module:
    vllm_config = types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(mode=CompilationMode.STOCK_TORCH_COMPILE),
        model_config=types.SimpleNamespace(enforce_eager=enforce_eager),
        speculative_config=speculative_config,
    )
    return compile_for_spyre(model, vllm_config)  # ty: ignore[invalid-argument-type]


def _compile_blocks(model: nn.Module) -> int:
    return compile_blocks(repeated_block_lists(model))


def test_finds_the_transformer_block_list() -> None:
    model = _Model(num_layers=4)
    found = repeated_block_lists(model)
    assert found == [model.model.layers]


def test_ignores_module_lists_without_attention() -> None:
    class NoAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])

    assert repeated_block_lists(NoAttention()) == []


def test_pp_missing_layers_do_not_break_discovery() -> None:
    model = _Model(num_layers=2, num_missing=2)
    assert repeated_block_lists(model) == [model.model.layers]


def test_ignores_a_module_list_of_bare_attention_layers() -> None:
    """Zamba2's shared ``dpa_list`` holds bare Attention layers, not blocks."""

    class SharedAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.dpa_list = nn.ModuleList([_fake_attention() for _ in range(2)])

    assert repeated_block_lists(SharedAttention()) == []


def test_finds_heterogeneous_hybrid_stacks() -> None:
    """Hybrid Mamba+attention stacks (Granite 4.0, Jamba, Nemotron-H) mix classes."""
    model = _Model(num_layers=4, hybrid=True)
    assert len({type(b) for b in model.model.layers}) == 2
    assert repeated_block_lists(model) == [model.model.layers]


def test_decoder_attention_like_uses_kv_cache_dispatch_not_class_name() -> None:
    native = _fake_attention()
    assert _is_decoder_attention_like(native)

    hf = _hf_decoder_attention()
    assert not isinstance(hf, Attention)
    assert _is_decoder_attention_like(hf)
    assert _is_decoder_attention_like(_hf_decoder_attention("paged|vllm"))

    class GraniteAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_idx = 0
            self.config = types.SimpleNamespace(_attn_implementation="sdpa")
            self.q_proj = nn.Linear(4, 4)

    assert not _is_decoder_attention_like(GraniteAttention())


@pytest.mark.parametrize("implementation", ["vllm", "paged|vllm"])
def test_finds_blocks_with_hf_decoder_kv_cache_attention(implementation: str) -> None:
    """TransformersForCausalLM keeps HF layers and sets ``_attn_implementation`` to vLLM.

    ``test_transformers_backend_compile`` only asserts tokens. Dropping this
    dispatch check still compiles the whole model and would pass; discovery here
    is the signal.
    """
    model = _hf_decoder_stack(implementation)
    assert not isinstance(model.layers[0].self_attn, Attention)
    assert repeated_block_lists(model) == [model.layers]


def test_ignores_hf_attention_without_vllm_kv_cache_dispatch() -> None:
    """Class name ``*Attention`` is not enough; vision towers keep ``sdpa``."""

    class GraniteAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(4, 4)

    class GraniteDecoderLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = GraniteAttention()

    class GraniteModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([GraniteDecoderLayer() for _ in range(3)])

    assert repeated_block_lists(GraniteModel()) == []
    sdpa = _hf_decoder_stack("sdpa")
    assert repeated_block_lists(sdpa) == []


def test_does_not_treat_pixtral_vision_attention_as_decoder_blocks() -> None:
    """Pixtral's tower uses a local ``class Attention`` and ``MMEncoderAttention``.

    Those keep HF ``sdpa`` (or no vLLM dispatch at all), so they are not decoder
    KV-cache attention. Wrapping them traces RoPE+SDPA graphs that coarse-tile
    cannot lower (``hint_id`` split across nests).
    """

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(4, 4)

    class MMEncoderAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = 1.0

    class VisionBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = Attention()
            self.attn = MMEncoderAttention()

    class VisionTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([VisionBlock() for _ in range(2)])

    class Pixtral(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_encoder = VisionTransformer()

    class PixtralHFAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_idx = 0
            self.config = types.SimpleNamespace(_attn_implementation="sdpa")
            self.q_proj = nn.Linear(4, 4)

    class PixtralHFBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = PixtralHFAttention()

    class PixtralHF(nn.Module):
        def __init__(self):
            super().__init__()
            # No vision_* path segment: decoder-attention dispatch must be enough.
            self.layers = nn.ModuleList([PixtralHFBlock() for _ in range(2)])

    assert repeated_block_lists(Pixtral()) == []
    assert repeated_block_lists(PixtralHF()) == []


def test_vlm_discovers_decoder_blocks_not_vision_blocks() -> None:
    """Ministral-style VLM: decoder KV-cache attention compiles; vision stays eager."""

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(4, 4)

    class MMEncoderAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = 1.0

    class VisionBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = Attention()
            self.attn = MMEncoderAttention()

    class DecoderLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _hf_decoder_attention()

    class VLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_encoder = nn.Module()
            self.vision_encoder.transformer = nn.Module()
            self.vision_encoder.transformer.layers = nn.ModuleList(
                [VisionBlock() for _ in range(2)]
            )
            self.language_model = nn.Module()
            self.language_model.layers = nn.ModuleList([DecoderLayer() for _ in range(3)])

    model = VLM()
    vision_layers = model.vision_encoder.transformer.layers
    decoder_layers = model.language_model.layers
    assert repeated_block_lists(model) == [decoder_layers]

    originals = list(vision_layers)
    assert _compile_blocks(model) == 3
    assert all(block._compiled_call_impl is None for block in originals)
    assert all(layer._compiled_call_impl is not None for layer in decoder_layers)


def test_compile_blocks_wraps_every_block_in_place() -> None:
    model = _Model(num_layers=4)
    originals = list(model.model.layers)

    assert _compile_blocks(model) == 4

    for i, original in enumerate(originals):
        assert model.model.layers[i] is original
        assert isinstance(original, _Block)
        assert original._compiled_call_impl is not None


def test_compile_blocks_registers_each_block_with_the_compile_guard() -> None:
    """A block compile after warmup is a shape warmup missed."""
    compile_guard.reset()
    _compile_blocks(_Model(num_layers=2))
    assert "_Block (transformer block)" in compile_guard._guard.watched_labels().values()


def test_compile_blocks_counts_a_block_shared_by_two_lists_once() -> None:
    """Gemma-4 slices ``layers`` into a self- and a cross-decoder, aliasing every block."""
    model = _Model(num_layers=4)
    model.model.self_decoder = nn.Module()
    model.model.self_decoder.decoder_layers = model.model.layers[:2]
    model.model.cross_decoder = nn.Module()
    model.model.cross_decoder.decoder_layers = model.model.layers[2:]
    assert len(repeated_block_lists(model)) == 3

    assert _compile_blocks(model) == 4
    assert all(block._compiled_call_impl is not None for block in model.model.layers)


def test_compile_blocks_preserves_parameter_names() -> None:
    """An ``_orig_mod.`` segment in a parameter path breaks weight save/reload."""
    model = _Model(num_layers=4)
    before = [name for name, _ in model.named_parameters()]

    _compile_blocks(model)

    after = [name for name, _ in model.named_parameters()]
    assert after == before
    assert not any("_orig_mod" in name for name in after)


def test_pp_missing_layers_are_not_compiled() -> None:
    model = _Model(num_layers=2, num_missing=2)
    assert _compile_blocks(model) == 2
    assert all(isinstance(layer, PPMissingLayer) for layer in model.model.layers[2:])


def test_rejects_an_unknown_granularity_even_when_eager(monkeypatch) -> None:
    """Validation runs before the eager short-circuit, so typos are never silent."""
    monkeypatch.setenv("SPYRE_COMPILE_GRANULARITY", "blocks")
    with pytest.raises(ValueError, match="SPYRE_COMPILE_GRANULARITY"):
        _compile(_Model(num_layers=2), enforce_eager=True)


def test_empty_granularity_falls_back_to_block(monkeypatch) -> None:
    """`export SPYRE_COMPILE_GRANULARITY=$UNSET` must mean unset, not invalid."""
    monkeypatch.setenv("SPYRE_COMPILE_GRANULARITY", "")
    model = _Model(num_layers=2)
    _compile(model)
    assert all(block._compiled_call_impl is not None for block in model.model.layers)


def test_model_granularity_compiles_the_whole_model(monkeypatch) -> None:
    monkeypatch.setenv("SPYRE_COMPILE_GRANULARITY", "model")
    compiled: list[nn.Module] = []
    monkeypatch.setattr(torch, "compile", lambda m, **kw: compiled.append(m) or m)

    model = _Model(num_layers=2)
    assert _compile(model) is model

    assert compiled == [model]
    assert all(block._compiled_call_impl is None for block in model.model.layers)


def test_falls_back_to_whole_model_when_no_blocks_are_found(monkeypatch) -> None:
    """The path every MLA and vision-tower model takes."""
    compiled: list[nn.Module] = []
    monkeypatch.setattr(torch, "compile", lambda m, **kw: compiled.append(m) or m)

    class NoBlocks(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4)

    model = NoBlocks()
    _compile(model)
    assert compiled == [model]


def test_eager_compiles_nothing(monkeypatch) -> None:
    compiled: list[nn.Module] = []
    monkeypatch.setattr(torch, "compile", lambda m, **kw: compiled.append(m) or m)

    model = _Model(num_layers=2)
    assert _compile(model, enforce_eager=True) is model

    assert compiled == []
    assert all(block._compiled_call_impl is None for block in model.model.layers)


def test_identical_blocks_share_compiled_artifacts_regardless_of_depth(
    isolated_dynamo_state,
) -> None:
    """Backend compile count must not grow with layer count -- and is 2, not 1,
    because layer 0 specializes on ``residual is None``."""
    import torch._dynamo as dynamo
    from torch._dynamo.utils import counters
    from torch._inductor.utils import fresh_cache

    def compile_counts(num_layers: int) -> tuple[int, int]:
        dynamo.reset()
        counters.clear()
        with fresh_cache():
            model = _Model(hidden=32, num_layers=num_layers)
            _compile_blocks(model)
            with torch.inference_mode():
                model(torch.zeros(2, 4, dtype=torch.long))
            return (
                counters["stats"]["unique_graphs"],
                counters["inductor"]["fxgraph_cache_miss"],
            )

    shallow_graphs, shallow_backend = compile_counts(2)
    deep_graphs, deep_backend = compile_counts(8)

    assert deep_backend == shallow_backend
    assert deep_graphs == shallow_graphs
    assert deep_backend < 8


@pytest.fixture
def uncompiled_runs(monkeypatch):
    """Runs execute their blocks eagerly: tests the threading, not Dynamo."""
    monkeypatch.setattr(nn.Module, "compile", lambda self, **kw: None)


def _run_model(model: nn.Module) -> torch.Tensor:
    with torch.inference_mode():
        return model(torch.arange(8).reshape(2, 4))


@pytest.mark.parametrize(
    ("value", "size", "granularity"),
    [
        ("block", 1, "block"),
        ("1", 1, "block"),
        ("model", -1, "model"),
        ("-1", -1, "model"),
        ("4", 4, "group"),
    ],
)
def test_granularity_accepts_names_and_block_counts(monkeypatch, value, size, granularity) -> None:
    monkeypatch.setenv("SPYRE_COMPILE_GRANULARITY", value)
    assert block_group_size() == size
    assert compile_granularity() == granularity


@pytest.mark.parametrize("value", ["0", "-2", "4.5", "two"])
def test_rejects_an_invalid_block_count(monkeypatch, value) -> None:
    monkeypatch.setenv("SPYRE_COMPILE_GRANULARITY", value)
    with pytest.raises(ValueError, match="SPYRE_COMPILE_GRANULARITY"):
        block_group_size()


@pytest.mark.parametrize("hybrid", [False, True])
def test_block_runs_compute_what_the_blocks_compute(uncompiled_runs, hybrid) -> None:
    """Six blocks in runs of four and two: outputs thread through each run, and the
    short last run is a run of its own."""
    torch.manual_seed(0)
    model = _Model(num_layers=6, hybrid=hybrid)
    expected = _run_model(model)

    assert compile_block_runs(repeated_block_lists(model), 4) == 2

    torch.testing.assert_close(_run_model(model), expected)
    torch.testing.assert_close(_run_model(model), expected)


def test_block_runs_keep_the_blocks_and_their_parameter_names(uncompiled_runs) -> None:
    model = _Model(num_layers=4)
    originals = list(model.model.layers)
    before = [name for name, _ in model.named_parameters()]

    compile_block_runs(repeated_block_lists(model), 2)

    assert list(model.model.layers) == originals
    assert [name for name, _ in model.named_parameters()] == before


def test_block_runs_skip_pp_missing_layers(uncompiled_runs) -> None:
    torch.manual_seed(0)
    model = _Model(num_layers=4, num_missing=2)
    expected = _run_model(model)

    assert compile_block_runs(repeated_block_lists(model), 4) == 1
    torch.testing.assert_close(_run_model(model), expected)


def test_block_runs_reject_a_loop_that_changes_values_between_layers(uncompiled_runs) -> None:
    """Inside a run the loop's change would be lost; it must fail, not compute stale."""

    class ScalingBackbone(_Backbone):
        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            x, residual = self.embed_tokens(input_ids), None
            for layer in self.layers:
                x, residual = layer(x, residual)
                x = x * 0.5
            return self.norm(x + residual)

    model = _Model(num_layers=4)
    model.model.__class__ = ScalingBackbone
    compile_block_runs(repeated_block_lists(model), 2)
    with pytest.raises(RuntimeError, match="SPYRE_COMPILE_GRANULARITY=block"):
        _run_model(model)


def test_block_runs_reject_keyword_calls(uncompiled_runs) -> None:
    class KeywordBackbone(_Backbone):
        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            x, residual = self.embed_tokens(input_ids), None
            for layer in self.layers:
                x, residual = layer(x=x, residual=residual)
            return self.norm(x + residual)

    model = _Model(num_layers=4)
    model.model.__class__ = KeywordBackbone
    compile_block_runs(repeated_block_lists(model), 2)
    with pytest.raises(RuntimeError, match="keyword arguments"):
        _run_model(model)


def test_block_runs_register_with_the_compile_guard(uncompiled_runs) -> None:
    compile_guard.reset()
    compile_block_runs(repeated_block_lists(_Model(num_layers=4)), 2)
    assert "run of transformer blocks" in compile_guard._guard.watched_labels().values()


def test_group_granularity_compiles_runs_not_blocks(monkeypatch, uncompiled_runs) -> None:
    monkeypatch.setenv("SPYRE_COMPILE_GRANULARITY", "2")
    torch.manual_seed(0)
    model = _Model(num_layers=4)
    expected = _run_model(model)

    assert _compile(model) is model

    assert all(block._compiled_call_impl is None for block in model.model.layers)
    torch.testing.assert_close(_run_model(model), expected)


def test_group_granularity_compiles_per_block_with_speculative_decoding(monkeypatch) -> None:
    """EAGLE-3 reads hidden states of chosen layers in the loop; a run hides them."""
    monkeypatch.setenv("SPYRE_COMPILE_GRANULARITY", "4")
    model = _Model(num_layers=4)
    _compile(model, speculative_config=types.SimpleNamespace(method="eagle3"))
    assert all(block._compiled_call_impl is not None for block in model.model.layers)


def test_equal_block_runs_share_compiled_artifacts_regardless_of_depth(
    isolated_dynamo_state,
) -> None:
    """Runs of one size share a graph, so the compile count does not grow with depth;
    the first run specializes on ``residual is None``, like layer 0 per block."""
    import torch._dynamo as dynamo
    from torch._dynamo.utils import counters
    from torch._inductor.utils import fresh_cache

    def compile_counts(num_layers: int) -> tuple[int, int]:
        dynamo.reset()
        counters.clear()
        with fresh_cache():
            model = _Model(hidden=32, num_layers=num_layers)
            compile_block_runs(repeated_block_lists(model), 4)
            _run_model(model)
            return (
                counters["stats"]["unique_graphs"],
                counters["inductor"]["fxgraph_cache_miss"],
            )

    shallow_graphs, shallow_backend = compile_counts(8)
    deep_graphs, deep_backend = compile_counts(16)

    assert deep_graphs == shallow_graphs
    assert deep_backend == shallow_backend
    assert deep_backend < 4

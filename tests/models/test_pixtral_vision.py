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

"""``SpyrePixtralForConditionalGeneration``'s vision pipeline against upstream Pixtral.

The pipeline reorders patches, folds the conv into a linear, permutes the merger weight
and pads to a bucket; these tests pin each of those to the upstream result on CPU. The
on-card twin at the bottom skips without a device.
"""

import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from spyre_testing_plugin.pytest_plugin import spyre_available

pixtral = pytest.importorskip("vllm.model_executor.models.pixtral")

PATCH = 7  # 3*7*7 = 147 values per patch: exercises the patch-width padding to 192
MERGE = 2


@pytest.fixture(autouse=True)
def _engine_ir_dispatch():
    """Trace vLLM IR ops such as ``RMSNorm`` inline, as the worker does under
    STOCK_TORCH_COMPILE; the wrapped op fails a layout check the engine never reaches."""
    import vllm.ir

    with vllm.ir.enable_torch_wrap(False):
        yield


def _args(num_layers: int = 2) -> "pixtral.VisionEncoderArgs":
    return pixtral.VisionEncoderArgs(
        hidden_size=128,
        num_channels=3,
        image_size=112,
        patch_size=PATCH,
        intermediate_size=256,
        num_hidden_layers=num_layers,
        num_attention_heads=2,  # head_dim 64
        rope_theta=10000.0,
        image_token_id=10,
        adapter_bias=True,
        spatial_merge_size=MERGE,
        add_pre_mm_projector_layer_norm=True,
        mm_projector_id="patch_merge",
    )


def _finish_weight_loading(module: nn.Module) -> None:
    from vllm.model_executor.layers.linear import LinearBase

    for m in module.modules():
        if isinstance(m, LinearBase):
            m.quant_method.process_weights_after_loading(m)


def _upstream_modules(args) -> nn.ModuleDict:
    from vllm.model_executor.layers.layernorm import RMSNorm

    torch.manual_seed(0)
    mods = nn.ModuleDict(
        {
            "vision_encoder": pixtral.VisionTransformer(args),
            "pre_mm_projector_norm": RMSNorm(args.hidden_size, eps=1e-5),
            "patch_merger": pixtral.PatchMerger(args.hidden_size, MERGE, use_mlp_bias=False),
            "vision_language_adapter": pixtral.VisionLanguageAdapter(args, dim=args.hidden_size),
        }
    )
    for p in mods.parameters():
        p.data.normal_(std=0.05)
    for name, p in mods.named_parameters():
        if name.endswith("norm.weight"):
            p.data.add_(1.0)
    # Unfinished on purpose: the Spyre linears transpose `weight` when loading finishes,
    # so each side copies raw weights first and finishes on its own.
    return mods


def _reference(args, images: list[torch.Tensor]) -> list[torch.Tensor]:
    """Upstream ``PixtralForConditionalGeneration._process_image_input``."""
    mods = _upstream_modules(args)
    _finish_weight_loading(mods)
    feats = mods["vision_encoder"](images)
    sizes = [f.shape[0] // MERGE**2 for f in feats]
    x = mods["pre_mm_projector_norm"](torch.cat(feats))
    dims = [(img.shape[1] // PATCH, img.shape[2] // PATCH) for img in images]
    x = mods["patch_merger"](x, image_sizes=dims)
    return list(torch.split(mods["vision_language_adapter"](x), sizes))


def _spyre_model(args, dtype=torch.float16):
    """A ``SpyrePixtralForConditionalGeneration`` around the same (seeded) upstream
    modules as ``_reference``, with the steps weight loading performs."""
    from spyre_inference.models.pixtral import SpyrePixtralForConditionalGeneration

    model = SpyrePixtralForConditionalGeneration.__new__(SpyrePixtralForConditionalGeneration)
    nn.Module.__init__(model)
    model.vision_args = args
    model.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=args.hidden_size))
    for name, mod in _upstream_modules(args).items():
        setattr(model, name, mod)
    # The Spyre blocks replace upstream's whole, so they get the same seeded weights back.
    states = [layer.state_dict() for layer in model.vision_encoder.transformer.layers]
    model._init_spyre_vision(prefix="")
    for layer, state in zip(model.vision_encoder.transformer.layers, states, strict=True):
        layer.load_state_dict(state)
    # The loader's finish steps, in its order: per-layer first, then the model hook.
    _finish_weight_loading(model)
    model.process_weights_after_loading()
    return model.to(dtype)


def _images() -> list[torch.Tensor]:
    torch.manual_seed(1)
    # Non-square, 96 + 24 = 120 patches: off the 64 stick, so padding slots are live.
    return [torch.randn(3, 8 * PATCH, 12 * PATCH), torch.randn(3, 6 * PATCH, 4 * PATCH)]


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0
    ).item()


@pytest.mark.parametrize("num_images", [1, 2])
def test_pipeline_matches_upstream(tp_group, num_images):
    args = _args()
    images = _images()[:num_images]

    with torch.inference_mode():
        expected = _reference(args, images)
        actual = _spyre_model(args).embed_multimodal(images=images)

    assert [t.shape for t in actual] == [t.shape for t in expected]
    for got, want in zip(actual, expected, strict=True):
        assert got.device.type == "cpu"
        assert _cosine(got, want) > 0.999


def test_padding_does_not_leak_into_images(tp_group):
    """Bucket padding must not change the image's embedding: padding keys are masked, and each
    offset block is padded separately."""
    args = _args(num_layers=1)
    model = _spyre_model(args)
    images = _images()[:1]
    values = model.prepare_encoder_cudagraph_replay_buffers({"images": images}, 0, 0).values
    config = model.get_encoder_cudagraph_config()

    def run(num_patches):
        bufs = model._vision_empty(num_patches)
        for key, src in values.items():
            config.padding_logics.get(key, lambda d, s: d[: s.shape[0]].copy_(s))(bufs[key], src)
        return model.encoder_cudagraph_forward(bufs)

    with torch.inference_mode():
        tight, loose = run(128), run(256)
    n = sum(t.shape[0] for t in model.embed_multimodal(images=images))
    torch.testing.assert_close(tight[:n], loose[:n], atol=1e-3, rtol=1e-3)


def test_encoder_call_carries_one_image(tp_group):
    """The key-pad mask has no same-image term, so a packed call must never reach it."""
    model = _spyre_model(_args(num_layers=1))
    assert model.vision_max_items_per_call == 1
    with pytest.raises(ValueError, match="one image per encoder call"):
        model.vision_inputs({"images": _images()})


def test_offset_major_merge_matches_upstream_merger(tp_group):
    """Offset-major patches times the per-offset weight equal ``unfold`` plus the original."""
    from spyre_inference.models._vision_encoder import offset_major
    from spyre_inference.models.pixtral import offset_major_merge_weight

    torch.manual_seed(2)
    hp, wp, d = 6, 4, 16
    x = torch.randn(hp * wp, d)
    merger = pixtral.PatchMerger(d, MERGE, use_mlp_bias=False)
    merger.merging_layer.weight.data.normal_()
    weight = offset_major_merge_weight(merger.merging_layer.weight.data, MERGE)
    _finish_weight_loading(merger)
    expected = merger(x, image_sizes=[(hp, wp)])

    blocks = offset_major(x.reshape(hp, wp, d), MERGE)
    torch.testing.assert_close((blocks @ weight).sum(0), expected, atol=1e-5, rtol=1e-5)


def test_rope_tables_match_upstream_complex_rope():
    from spyre_inference.models.pixtral import pixtral_rope_tables
    from spyre_inference.multimodal.utils import rope_perm_matrix, rope_rotate_matmul

    head_dim, side = 64, 16
    cos, sin = pixtral_rope_tables(head_dim, side, 10000.0)
    torch.manual_seed(3)
    rows, cols = torch.randint(0, side, (2, 40))
    q, k = torch.randn(2, 1, 40, 2, head_dim).unbind(0)
    freqs = torch.view_as_real(pixtral.precompute_freqs_cis_2d(head_dim, side, side, 10000.0))
    freqs = freqs[rows, cols]
    want_q, want_k = pixtral.apply_rotary_emb_vit(q, k, freqs_cis=freqs)

    flat = rows * side + cols
    perm = rope_perm_matrix("pair", head_dim, torch.device("cpu")).float()
    c, s = cos[flat][None, :, None], sin[flat][None, :, None]
    torch.testing.assert_close(rope_rotate_matmul(q, c, s, perm), want_q, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rope_rotate_matmul(k, c, s, perm), want_k, atol=1e-5, rtol=1e-5)


def test_upstream_tower_contract_is_unchanged():
    """What the Spyre blocks still take from upstream's: the constructors, the submodules the
    residual path calls and the attention's projections. Diff it on a vLLM bump."""
    params = list(inspect.signature(pixtral.Attention.__init__).parameters)
    assert params == ["self", "args", "quant_config", "prefix", "disable_tp"]
    # TransformerBlock's signature is support_torch_compile's wrapper; construct it instead.
    block = pixtral.TransformerBlock(_args(), quant_config=None, prefix="", disable_tp=True)
    for name in ("attention", "attention_norm", "feed_forward", "ffn_norm"):
        assert hasattr(block, name), f"upstream TransformerBlock no longer has {name}"
    for name in ("qkv_proj", "o_proj", "n_heads", "head_dim"):
        assert hasattr(block.attention, name), f"upstream Attention no longer has {name}"
    init_src = inspect.getsource(pixtral.PixtralForConditionalGeneration.__init__)
    for name in (
        "vision_encoder",
        "pre_mm_projector_norm",
        "patch_merger",
        "vision_language_adapter",
    ):
        assert f"self.{name} =" in init_src, f"upstream Pixtral no longer builds {name}"


def test_registry_resolves_to_spyre_class_and_keeps_processor():
    from spyre_inference.models import spyre_models
    from spyre_inference.models.pixtral import SpyrePixtralForConditionalGeneration

    assert (
        spyre_models()["PixtralForConditionalGeneration"]
        == "spyre_inference.models.pixtral:SpyrePixtralForConditionalGeneration"
    )
    upstream = pixtral.PixtralForConditionalGeneration
    assert SpyrePixtralForConditionalGeneration._processor_factory is upstream._processor_factory


def test_construction_reaches_upstream_init_and_protocol():
    """``super().__init__`` must land on upstream's: a ``Protocol`` base ahead of it in the
    MRO would substitute its placeholder ``__init__`` and skip building the model."""
    from vllm.model_executor.models.interfaces import supports_encoder_cudagraph

    from spyre_inference.models.pixtral import SpyrePixtralForConditionalGeneration

    mro = SpyrePixtralForConditionalGeneration.__mro__[1:]
    first_init = next(cls for cls in mro if "__init__" in cls.__dict__)
    assert first_init is pixtral.PixtralForConditionalGeneration
    assert supports_encoder_cudagraph(SpyrePixtralForConditionalGeneration)


def test_loaded_vision_weights_are_reshaped_in_place(tp_group):
    """The patch-conv and merging weights become the graphs' layouts under their own names,
    so one copy of each reaches the card."""
    args = _args()
    model = _spyre_model(args)
    tower, merger = model.vision_encoder, model.patch_merger
    from spyre_inference.custom_ops.conv import SpyreConv2d

    assert not isinstance(tower.patch_conv, SpyreConv2d), "the runner would tile a conv copy"
    assert tower.patch_conv.weight.shape == (model._patch_width, args.hidden_size)
    assert merger.merging_layer.weight.shape == (MERGE**2, args.hidden_size, args.hidden_size)
    names = {name for name, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    assert not any("spyre_patch_weight" in n or "spyre_merge_weight" in n for n in names)


_HF_PREFIXES = {
    "vision_encoder.": "vision_tower.",
    "patch_merger.": "multi_modal_projector.patch_merger.",
    "pre_mm_projector_norm.": "multi_modal_projector.norm.",
    "vision_language_adapter.w_in.": "multi_modal_projector.linear_1.",
    "vision_language_adapter.w_out.": "multi_modal_projector.linear_2.",
}


def _hf_checkpoint(model: nn.Module) -> dict[str, torch.Tensor]:
    """Vision and projector weights as Ministral-3's HF shards hold them, q/k in rotate-half."""
    heads = model.vision_args.num_attention_heads
    out = {}
    for name, p in model.named_parameters():
        prefix = next((k for k in _HF_PREFIXES if name.startswith(k)), None)
        if prefix is None:
            continue
        hf = _HF_PREFIXES[prefix] + name.removeprefix(prefix)
        if ".qkv_proj." in hf:
            for shard, w in zip(("q", "k", "v"), p.detach().chunk(3), strict=True):
                if shard != "v":
                    # transformers' convert_pixtral_weights_to_hf permute_for_rope
                    w = w.view(heads, -1, 2, w.shape[1]).transpose(1, 2).reshape(w.shape)
                out[hf.replace(".qkv_proj.", f".{shard}_proj.")] = w.clone()
        elif ".gate_up_proj." in hf:
            for shard, w in zip(("gate", "up"), p.detach().chunk(2), strict=True):
                out[hf.replace(".gate_up_proj.", f".{shard}_proj.")] = w.clone()
        else:
            out[hf] = p.detach().clone()
    return out


class _LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.LayerNorm(8)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        for name, w in weights:
            params[name].data.copy_(w)
            loaded.add(name)
        return loaded


@pytest.mark.parametrize(
    ("drop", "missing"),
    [
        (None, None),
        ("multi_modal_projector.linear_1.weight", "vision_language_adapter.w_in.weight"),
        ("model.language_model.weight", "language_model.model.weight"),
    ],
)
def test_load_weights_places_and_reports_the_hf_keys(tp_group, drop, missing):
    """Through upstream's load_weights, so a vLLM bump that un-permutes HF q/k itself fails here."""
    from spyre_inference.model_loader import _check_all_weights_loaded
    from spyre_inference.models.pixtral import SpyrePixtralForConditionalGeneration

    args = _args()
    model = SpyrePixtralForConditionalGeneration.__new__(SpyrePixtralForConditionalGeneration)
    nn.Module.__init__(model)
    model.vision_args = args
    for name, mod in _upstream_modules(args).items():
        setattr(model, name, mod)
    model.language_model = _LanguageModel()
    for p in model.language_model.parameters():
        nn.init.normal_(p)
    expected = {name: p.detach().clone() for name, p in model.named_parameters()}
    checkpoint = _hf_checkpoint(model) | {
        f"model.language_model.{n}": p.detach().clone()
        for n, p in model.language_model.model.named_parameters()
    }
    assert drop is None or drop in checkpoint
    checkpoint.pop(drop, None)

    loaded = model.load_weights(checkpoint.items())

    if drop is None:
        assert loaded == set(expected)
        _check_all_weights_loaded(model, loaded)
        for name, p in model.named_parameters():
            assert torch.equal(p, expected[name]), name
    else:
        assert set(expected) - loaded == {missing}
        with pytest.raises(ValueError, match=missing):
            _check_all_weights_loaded(model, loaded)


def test_load_weights_drops_the_hf_vision_keys_without_a_tower(tp_group, monkeypatch):
    from vllm.model_executor.models.utils import StageMissingLayer

    import spyre_inference.models.pixtral as spyre_pixtral
    from spyre_inference.model_loader import _check_all_weights_loaded

    args = _args()
    model = spyre_pixtral.SpyrePixtralForConditionalGeneration.__new__(
        spyre_pixtral.SpyrePixtralForConditionalGeneration
    )
    nn.Module.__init__(model)
    model.vision_args = args
    for name, mod in _upstream_modules(args).items():
        setattr(model, name, mod)
    checkpoint = _hf_checkpoint(model)
    for name, mod in list(model.named_children()):
        setattr(model, name, StageMissingLayer("image", mod))
    model.language_model = _LanguageModel()
    checkpoint |= {
        f"model.language_model.{n}": torch.ones_like(p)
        for n, p in model.language_model.model.named_parameters()
    }

    def unpermute(*_):
        raise AssertionError("un-permuted a placeholder tower's weights")

    monkeypatch.setattr(spyre_pixtral, "unpermute_hf_vision_rope", unpermute)
    loaded = model.load_weights(checkpoint.items())

    assert loaded == {name for name, _ in model.named_parameters()}
    _check_all_weights_loaded(model, loaded)


def test_pipeline_matches_upstream_on_spyre(tp_group):
    """Same comparison with the encoder on the card, uncompiled (the eager path)."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    args = _args()
    images = _images()

    with torch.inference_mode():
        expected = _reference(args, images)
        actual = _spyre_model(args).to("spyre").embed_multimodal(images=images)

    for got, want in zip(actual, expected, strict=True):
        assert _cosine(got, want) > 0.995


@pytest.mark.parametrize("token_budget", [32, 64])
@pytest.mark.unit_smoke(rows=["32"])
def test_compiled_pipeline_matches_upstream_on_spyre(tp_group, token_budget):
    """The three compiled graphs at one bucket, fed the way the manager feeds them."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops.utils import convert

    args = _args()
    images = _images()[:1]
    model = _spyre_model(args).to("spyre")
    model.compile_vision_graphs()
    values = model.prepare_encoder_cudagraph_replay_buffers({"images": images}, 0, 0).values
    config = model.get_encoder_cudagraph_config()
    bufs = model.prepare_encoder_cudagraph_capture_inputs(
        token_budget, 1, 1, torch.device("cpu"), torch.float16
    ).values
    for key, src in values.items():
        config.padding_logics.get(key, lambda d, s: (d.zero_(), d[: s.shape[0]].copy_(s)))(
            bufs[key], src
        )

    with torch.inference_mode():
        expected = torch.cat(_reference(args, images))
        out = model.encoder_cudagraph_forward(
            {k: convert(v, device="spyre") for k, v in bufs.items()}
        )
    actual = convert(out, device="cpu")[: expected.shape[0]]
    assert _cosine(actual, expected) > 0.995


def _manager(model, budgets=(), max_model_len=4096, device="cpu"):
    from spyre_inference.v1.worker.spyre_encoder_graph import SpyreEncoderGraphManager

    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            encoder_cudagraph_token_budgets=list(budgets),
            encoder_cudagraph_max_token_budget=5120,
            encoder_cudagraph_max_vision_items_per_batch=0,
            encoder_cudagraph_max_frames_per_batch=None,
        ),
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            multimodal_config=SimpleNamespace(
                get_limit_per_prompt=lambda modality: 0 if modality == "video" else 2,
                mm_encoder_tp_mode="weights",
            ),
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    return SpyreEncoderGraphManager(vllm_config, torch.device(device), torch.float16, model)


@pytest.mark.parametrize(
    ("max_tokens", "max_model_len", "expected"),
    [
        # Ministral-3's largest image, 1540 px: 55 x 55 tokens.
        (3025, 32768, [2048, 3040]),
        (3025, 2048, [2048]),
        (1000, 32768, [1008]),
    ],
)
def test_default_budgets_start_at_the_floor(max_tokens, max_model_len, expected):
    model = _spyre_model(_args(num_layers=1))
    model.max_tokens_per_item = max_tokens
    manager = _manager(model, max_model_len=max_model_len)
    assert manager.token_budgets == expected
    assert manager.max_batch_size == 1


def test_listed_budgets_replace_the_default():
    model = _spyre_model(_args(num_layers=1))
    model.max_tokens_per_item = 3025
    small = [256, 512, 1024]
    assert _manager(model, (*small, 2048, 3025)).token_budgets == [*small, 2048, 3040]
    assert _manager(model, (2048, 2560, 3025)).token_budgets == [2048, 2560, 3040]


def test_compiled_manager_runs_one_call_per_image_on_spyre(tp_group):
    """Two images through ``SpyreEncoderGraphManager`` at compiled budgets: one budget
    graph per image, and each output still matches upstream."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    args = _args()
    images = _images()
    model = _spyre_model(args).to("spyre")
    model.compile_vision_graphs()
    model.max_tokens_per_item = max(model.vision_item_tokens({"images": images}))
    manager = _manager(model, device="spyre")
    assert manager.max_batch_size == 1

    with torch.inference_mode():
        expected = _reference(args, images)
        manager.capture(graph_pool=None)
        actual = manager.execute({"images": images})

    assert manager.graph_hits == len(images) and manager.graph_misses == 0
    assert [t.shape for t in actual] == [t.shape for t in expected]
    for got, want in zip(actual, expected, strict=True):
        assert _cosine(got, want) > 0.995


def _padded_device_inputs(model, images, token_budget):
    from spyre_inference.custom_ops.utils import convert

    values = model.prepare_encoder_cudagraph_replay_buffers({"images": images}, 0, 0).values
    padding = model.get_encoder_cudagraph_config().padding_logics
    bufs = model.prepare_encoder_cudagraph_capture_inputs(
        token_budget, 1, 1, torch.device("cpu"), torch.float16
    ).values
    for key, src in values.items():
        padding[key](bufs[key], src)
    return {k: convert(v, device="spyre") for k, v in bufs.items()}


def test_compiled_graphs_match_eager_on_the_same_inputs_on_spyre(tp_group):
    """The same padded device buffers through the uncompiled and the compiled pipeline."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    args = _args()
    images = _images()[:1]
    model = _spyre_model(args).to("spyre")
    inputs = _padded_device_inputs(model, images, token_budget=64)
    tokens = sum(model.vision_item_tokens({"images": images}))

    with torch.inference_mode():
        eager = model.encoder_cudagraph_forward(inputs)[:tokens]
        model.compile_vision_graphs()
        compiled = model.encoder_cudagraph_forward(inputs)[:tokens]

    assert _cosine(compiled, eager) > 0.9999
    torch.testing.assert_close(compiled.float(), eager.float(), atol=2e-2, rtol=2e-2)


def test_layer_zero_reads_the_layout_every_block_returns_on_spyre(tp_group):
    """Layer 0's input needs the blocks' layout, or every budget compiles the block twice."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    images = _images()[:1]
    model = _spyre_model(_args(num_layers=1)).to("spyre")
    with torch.inference_mode():
        model.compile_vision_graphs()
        x, block_kwargs = model._spyre_vision_embed(_padded_device_inputs(model, images, 64))
        out = model.vision_call_block(model.vision_blocks()[0], x, block_kwargs)

    assert x.device_tensor_layout() == out.device_tensor_layout()


@pytest.mark.unit_smoke
def test_gather_table_gathers_exact_rows_on_spyre():
    """Rows gathered on the card, eager and inside a compiled graph, are exactly the table's
    rows. Compared with the table as the card holds it: uploading fp16 rounds to the card's
    16-bit format, so the host values are not the reference."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    from spyre_inference.custom_ops.utils import convert
    from spyre_inference.models._vision_encoder import GatherTable

    torch.manual_seed(0)
    host = torch.randn(256, 128).half()
    # Off the stick and out of order, with repeats, like Pixtral's positions.
    index = torch.randint(0, 256, (120,))
    table = GatherTable(host.clone()).to("spyre")
    device_index = convert(index, device="spyre")

    with torch.inference_mode():
        rows = convert(table.table, device="cpu")[index]
        eager = convert(table.gather(device_index), device="cpu")
        compiled_gather = torch.compile(table.gather, backend="inductor", dynamic=False)
        compiled = convert(compiled_gather(device_index), device="cpu")

    assert torch.equal(eager, rows)
    assert torch.equal(compiled, rows)
    torch.testing.assert_close(rows, host[index], atol=4e-3, rtol=1e-3)


def test_block_compile_is_honoured(tp_group):
    """Upstream's ``support_torch_compile`` ``__call__`` must not bypass the graph that
    ``block.compile`` installs."""
    block = _spyre_model(_args(), dtype=torch.float32).vision_encoder.transformer.layers[0]
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    block.compile(backend=backend, fullgraph=True, dynamic=False)
    head_dim = block.attention.head_dim
    x = torch.randn(1, 4, block.attention.n_heads * head_dim)
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    block(x, mask, (torch.ones(4, head_dim), torch.zeros(4, head_dim)))
    assert graphs

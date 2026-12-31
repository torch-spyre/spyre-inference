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

"""Unit tests for SpyreModelLoader and direct-to-device weight loading."""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.config import LoadConfig, ModelConfig, ParallelConfig, VllmConfig
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.models.utils import StageMissingLayer, WeightsMapper
from vllm.model_executor.parameter import BasevLLMParameter, ModelWeightParameter

import spyre_inference.model_loader as loader_mod
import spyre_inference.platform as plat_mod
from spyre_inference.model_loader import (
    SpyreFp8CardWeight,
    SpyreModelLoader,
    _check_all_weights_loaded,
    _fp8_card_writes,
    _get_host_loaded_param_names,
    _hf_to_vllm_name,
    _iter_tp_sharded_weights,
    _param_name_for,
    _place_fp8_weights_on_card,
    _read_ahead,
    _resolve_module,
    _shard_plan,
)
from spyre_inference.platform import (
    TorchSpyrePlatform,
    _spyre_loader_supported,
)


def test_spyre_model_loader_registration():
    """Verify that --load-format spyre returns SpyreModelLoader."""
    load_config = LoadConfig(load_format="spyre")
    loader = get_model_loader(load_config)
    assert isinstance(loader, SpyreModelLoader)


def _make_vllm_config(
    tp_size=1,
    quantization=None,
    runner_type="generate",
    load_format="auto",
    transformers_backend=False,
    moe=False,
):
    model_config = ModelConfig(
        model="Qwen/Qwen3-0.6B",
        max_model_len=1,
        dtype=torch.float16,
        trust_remote_code=True,
        quantization=quantization,
    )
    if runner_type != "generate":
        model_config.runner_type = runner_type
    if transformers_backend:
        model_config.using_transformers_backend = lambda: True
    if moe:
        model_config.hf_text_config.num_experts = 8
    return VllmConfig(
        model_config=model_config,
        load_config=LoadConfig(load_format=load_format),
        parallel_config=ParallelConfig(tensor_parallel_size=tp_size),
    )


def test_platform_defaults_load_format_to_spyre():
    """Positive control: a plain TP=1 text-generation config flips auto → spyre."""
    vllm_config = _make_vllm_config()
    assert vllm_config.load_config.load_format == "spyre"


def test_platform_defaults_load_format_to_spyre_tp2():
    """TP>1 is supported: auto resolves to spyre (linear weights shard on read)."""
    vllm_config = _make_vllm_config(tp_size=2)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)
    assert vllm_config.load_config.load_format == "spyre"


def test_platform_defaults_load_format_to_spyre_multimodal():
    """Multimodal models are supported: auto resolves to spyre."""
    vllm_config = _make_vllm_config()
    vllm_config.model_config.multimodal_config = object()
    vllm_config.load_config.load_format = "auto"
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)
    assert vllm_config.load_config.load_format == "spyre"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quantization": "fp8"},  # quantized
        {"runner_type": "pooling"},  # pooling
    ],
    ids=["quantized", "pooling"],
)
def test_platform_load_format_stays_auto(kwargs):
    """load_format stays 'auto' for configs SpyreModelLoader doesn't support."""
    vllm_config = _make_vllm_config(**kwargs)
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)
    assert vllm_config.load_config.load_format == "auto"


# ---------------------------------------------------------------------------
# _spyre_loader_supported unit tests
# ---------------------------------------------------------------------------


def _make_ns(
    tp_size=1,
    runner_type="generate",
    quantization=None,
    transformers_backend=False,
    moe=False,
    multimodal=False,
    quant_cfg=None,
):
    """Build a minimal SimpleNamespace config for _spyre_loader_supported tests."""
    model_config = SimpleNamespace(
        runner_type=runner_type,
        quantization=quantization,
        hf_config=SimpleNamespace(quantization_config=quant_cfg),
        hf_text_config=SimpleNamespace(num_experts=8) if moe else SimpleNamespace(),
        multimodal_config=object() if multimodal else None,
    )
    if transformers_backend:
        model_config.using_transformers_backend = lambda: True
    parallel_config = SimpleNamespace(tensor_parallel_size=tp_size)
    return SimpleNamespace(model_config=model_config, parallel_config=parallel_config)


def test_spyre_loader_supported_accepts_valid_config():
    """Positive case: generate, unquantized, dense, non-transformers-backend is supported."""
    assert _spyre_loader_supported(_make_ns())


@pytest.mark.parametrize(
    "kwargs",
    [{"tp_size": 2}, {"tp_size": 4}, {"multimodal": True}, {"tp_size": 2, "multimodal": True}],
    ids=["tp2", "tp4", "multimodal", "tp2-multimodal"],
)
def test_spyre_loader_supported_accepts_tp_and_multimodal(kwargs):
    """TP > 1 and multimodal models are supported by the direct-to-device loader."""
    assert _spyre_loader_supported(_make_ns(**kwargs))


@pytest.mark.parametrize(
    ("kwargs", "description"),
    [
        ({"runner_type": "pooling"}, "pooling runner"),
        ({"runner_type": "unknown_future_runner"}, "unknown runner type"),
        ({"quantization": "awq", "quant_cfg": {"quant_method": "awq"}}, "quantized"),
        ({"transformers_backend": True}, "transformers backend"),
        ({"moe": True}, "MoE"),
    ],
)
def test_spyre_loader_supported_rejects_unsupported(kwargs, description):
    """_spyre_loader_supported returns False for each excluded config class."""
    assert not _spyre_loader_supported(_make_ns(**kwargs)), description


def _ct_groups(*strategies, num_bits=8):
    return {
        f"group_{i}": {"weights": {"type": "float", "num_bits": num_bits, "strategy": strategy}}
        for i, strategy in enumerate(strategies)
    }


@pytest.mark.parametrize(
    ("quantization", "quant_cfg", "supported"),
    [
        ("fp8", {"quant_method": "fp8"}, True),
        ("fp8", {"quant_method": "fp8", "weight_block_size": [128, 128]}, False),
        ("compressed-tensors", {"config_groups": _ct_groups("channel", "channel")}, True),
        ("compressed-tensors", {"config_groups": _ct_groups("tensor")}, False),
        ("compressed-tensors", {"config_groups": _ct_groups("channel", "tensor")}, False),
        ("compressed-tensors", {"config_groups": _ct_groups("channel", num_bits=4)}, False),
        ("compressed-tensors", {"config_groups": {}}, False),
    ],
    ids=["fp8", "fp8-block", "ct-channel", "ct-tensor", "ct-mixed", "ct-4bit", "ct-no-groups"],
)
def test_spyre_loader_supported_fp8(quantization, quant_cfg, supported):
    ns = _make_ns(quantization=quantization, quant_cfg=quant_cfg)
    assert _spyre_loader_supported(ns) is supported


def test_platform_load_format_stays_auto_transformers_backend():
    """load_format stays 'auto' for the transformers backend."""
    assert _make_vllm_config(transformers_backend=True).load_config.load_format == "auto"


def test_platform_load_format_stays_auto_moe():
    """load_format stays 'auto' for MoE models."""
    assert _make_vllm_config(moe=True).load_config.load_format == "auto"


def test_explicit_spyre_load_format_rejected_for_unsupported_config():
    """--load-format spyre passed explicitly raises for unsupported configs.

    VllmConfig is built normally (load_format="auto"), then load_format is
    patched to "spyre" directly on the load_config object to bypass pydantic
    validation (which only accepts registered formats at construction time).
    _spyre_loader_supported is mocked to False to simulate an unsupported config.
    """
    import unittest.mock as mock

    vllm_config = _make_vllm_config()
    vllm_config.load_config.load_format = "spyre"
    with (
        mock.patch.object(plat_mod, "_spyre_loader_supported", return_value=False),
        pytest.raises(ValueError, match="--load-format spyre is not supported"),
    ):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


def test_get_host_loaded_param_names(tp_group):
    """Verify VocabParallelEmbedding parameters stay host-loaded."""

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = VocabParallelEmbedding(10, 10)
            self.dense = nn.Linear(10, 10)

    model = DummyModel()
    host_names = _get_host_loaded_param_names(model)
    assert "embed.weight" in host_names
    assert "dense.weight" not in host_names


def test_check_all_weights_loaded_passes_when_complete():
    model = nn.Sequential(nn.Linear(2, 2))
    _check_all_weights_loaded(model, {"0.weight", "0.bias"})


def test_check_all_weights_loaded_raises_on_missing_param():
    """A parameter with no checkpoint tensor would keep its uninitialized placeholder."""
    model = nn.Sequential(nn.Linear(2, 2))
    with pytest.raises(ValueError, match="not initialized from checkpoint.*0.bias"):
        _check_all_weights_loaded(model, {"0.weight"})


def test_check_all_weights_loaded_skips_untracked_models():
    """A model whose load_weights returns None cannot be checked; it must not raise."""
    model = nn.Sequential(nn.Linear(2, 2))
    _check_all_weights_loaded(model, None)


@pytest.mark.parametrize("attr", ["_spyre_orig_head_dim", "_spyre_orig_intermediate_size"])
def test_spyre_loader_supported_rejects_padded(attr):
    ns = _make_ns()
    ns.model_config.hf_text_config = SimpleNamespace(**{attr: 16})
    assert not _spyre_loader_supported(ns)


def test_spyre_loader_supported_accepts_unpadded_text_config():
    ns = _make_ns()
    ns.model_config.hf_text_config = SimpleNamespace()
    assert _spyre_loader_supported(ns)


def test_gate_sees_padding_applied_by_the_hook(monkeypatch):
    """The hook must pad before gating, since check_and_update_config runs later."""
    vllm_config = _make_vllm_config()
    vllm_config.load_config.load_format = "auto"

    def fake_pad(cls, config):
        config.model_config.hf_text_config._spyre_orig_head_dim = 16

    monkeypatch.setattr(TorchSpyrePlatform, "_maybe_pad_head_dim", classmethod(fake_pad))
    TorchSpyrePlatform.apply_config_platform_defaults(vllm_config)
    assert vllm_config.load_config.load_format == "auto"


def test_explicit_spyre_load_format_rejected_for_padded_config():
    vllm_config = _make_vllm_config()
    vllm_config.model_config.hf_text_config._spyre_orig_intermediate_size = 160
    vllm_config.load_config.load_format = "spyre"
    with pytest.raises(ValueError, match="--load-format spyre is not supported"):
        TorchSpyrePlatform.check_and_update_config(vllm_config)


class _FakeMultimodal(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.Linear(2, 2)
        self.vision_tower = nn.Linear(2, 2)
        self.projector = nn.Linear(2, 2)


_NON_TEXT = {"vision_tower.weight", "vision_tower.bias", "projector.weight", "projector.bias"}


def test_host_loaded_names_include_vision_tower(monkeypatch):
    from spyre_inference.custom_ops import text_backbone

    model = _FakeMultimodal()
    monkeypatch.setattr(
        text_backbone, "_language_backbones", lambda m: [("language_model", m.language_model)]
    )
    assert _get_host_loaded_param_names(model) == _NON_TEXT


def test_non_text_parameter_names_text_only_model(monkeypatch):
    from spyre_inference.custom_ops import text_backbone

    model = nn.Sequential(nn.Linear(2, 2))
    monkeypatch.setattr(text_backbone, "_language_backbones", lambda m: [("", m)])
    assert text_backbone.non_text_parameter_names(model) == set()


def test_non_text_parameter_names_unisolatable_backbone_is_conservative(monkeypatch):
    from spyre_inference.custom_ops import text_backbone

    model = _FakeMultimodal()
    monkeypatch.setattr(text_backbone, "_language_backbones", lambda m: None)
    assert text_backbone.non_text_parameter_names(model) == {n for n, _ in model.named_parameters()}


def test_load_model_patches_attention_before_building_the_model(monkeypatch):
    """SpyreModelLoader keeps Attention buffers on the host before any module exists."""
    import spyre_inference.model_loader as loader_module
    import spyre_inference.v1.worker.model_load as model_load

    calls = []
    monkeypatch.setattr(
        model_load, "keep_attention_buffers_on_host", lambda: calls.append("patched")
    )

    def stop(**kwargs):
        calls.append("init")
        raise RuntimeError("stop")

    monkeypatch.setattr(loader_module, "initialize_model", stop)
    monkeypatch.setattr(loader_module, "_has_safetensors_checkpoint", lambda *a: True)
    loader = SpyreModelLoader(LoadConfig(load_format="spyre"))
    with pytest.raises(RuntimeError, match="stop"):
        loader.load_model(SimpleNamespace(), SimpleNamespace(dtype=torch.float16))
    assert calls == ["patched", "init"]


class _MappedModel(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "language_model.model.",
            "model.vision_tower.": "vision_tower.",
        }
    )
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }


def test_hf_to_vllm_name_applies_the_mapper():
    model = _MappedModel()
    assert (
        _hf_to_vllm_name(model, "model.language_model.embed_tokens.weight")
        == "language_model.model.embed_tokens.weight"
    )


def test_hf_to_vllm_name_without_a_mapper_is_a_noop():
    assert (
        _hf_to_vllm_name(nn.Linear(2, 2), "model.embed_tokens.weight")
        == "model.embed_tokens.weight"
    )


def test_mistral_format_keys_are_untouched():
    """Mistral-format keys are renamed inside the model's own load_weights, not the mapper."""
    assert _param_name_for(_MappedModel(), "tok_embeddings.weight") == "tok_embeddings.weight"


def test_param_name_for_resolves_fused_layers():
    model = _MappedModel()
    key = "model.vision_tower.transformer.layers.0.attention.q_proj.weight"
    assert (
        _param_name_for(model, key) == "vision_tower.transformer.layers.0.attention.qkv_proj.weight"
    )
    key = "model.vision_tower.transformer.layers.0.feed_forward.up_proj.weight"
    assert (
        _param_name_for(model, key)
        == "vision_tower.transformer.layers.0.feed_forward.gate_up_proj.weight"
    )


def test_hf_to_vllm_name_matches_the_real_mistral3_mapper():
    from vllm.model_executor.models.mistral3 import Mistral3ForConditionalGeneration as M

    model = SimpleNamespace(hf_to_vllm_mapper=M.hf_to_vllm_mapper)
    assert (
        _hf_to_vllm_name(model, "model.language_model.embed_tokens.weight")
        == "language_model.model.embed_tokens.weight"
    )
    # The pre-4.52 layout already matches vLLM's names and must pass through unchanged.
    legacy = "language_model.model.embed_tokens.weight"
    assert _hf_to_vllm_name(model, legacy) == legacy


def test_hf_to_vllm_name_matches_the_real_pixtral_mapper():
    from vllm.model_executor.models.pixtral import PixtralForConditionalGeneration as P

    model = SimpleNamespace(hf_to_vllm_mapper=P.hf_to_vllm_mapper)
    assert (
        _hf_to_vllm_name(model, "model.language_model.embed_tokens.weight")
        == "language_model.model.embed_tokens.weight"
    )
    assert (
        _hf_to_vllm_name(model, "model.vision_tower.transformer.layers.0.attention.q_proj.weight")
        == "vision_encoder.transformer.layers.0.attention.q_proj.weight"
    )
    legacy = "language_model.model.embed_tokens.weight"
    assert _hf_to_vllm_name(model, legacy) == legacy


@pytest.mark.parametrize("root", ["", "model."])
def test_spyre_pixtral_mapper_maps_hf_format_vision_keys(root):
    from spyre_inference.models.pixtral import SpyrePixtralForConditionalGeneration as P

    expected = {
        "vision_tower.transformer.layers.0.attention.q_proj.weight": (
            "vision_encoder.transformer.layers.0.attention.q_proj.weight"
        ),
        "multi_modal_projector.linear_1.weight": "vision_language_adapter.w_in.weight",
        "multi_modal_projector.linear_2.weight": "vision_language_adapter.w_out.weight",
        "multi_modal_projector.norm.weight": "pre_mm_projector_norm.weight",
        "multi_modal_projector.patch_merger.merging_layer.weight": (
            "patch_merger.merging_layer.weight"
        ),
    }
    model = SimpleNamespace(hf_to_vllm_mapper=P.hf_to_vllm_mapper)
    for hf, vllm_name in expected.items():
        assert _hf_to_vllm_name(model, root + hf) == vllm_name
    legacy = "language_model.model.embed_tokens.weight"
    assert _hf_to_vllm_name(model, legacy) == legacy
    assert _hf_to_vllm_name(model, "model.language_model.embed_tokens.weight") == legacy
    # Upstream's renames of the consolidated names survive, for the quantization layer lists.
    assert (
        _hf_to_vllm_name(model, "vision_encoder.transformer.layers.0.attention.wq.weight")
        == "vision_encoder.transformer.layers.0.attention.q_proj.weight"
    )


@pytest.mark.parametrize("root", ["", "model."])
@pytest.mark.parametrize("shards", [1, 2])
def test_unpermute_hf_vision_rope_inverts_hf_permute(shards, root):
    from spyre_inference.models.pixtral import unpermute_hf_vision_rope

    heads, head_dim, cols = 4, 8, 3
    mistral = torch.arange(heads * head_dim * cols, dtype=torch.float32).view(-1, cols)
    # transformers' convert_pixtral_weights_to_hf permute_for_rope
    hf = mistral.view(heads, head_dim // 2, 2, cols).transpose(1, 2).reshape(-1, cols)
    args = SimpleNamespace(hidden_size=heads * head_dim, num_attention_heads=heads)
    layer = f"{root}vision_tower.transformer.layers.0.attention"
    for shard_hf, shard_mistral in zip(hf.chunk(shards), mistral.chunk(shards)):
        weights = [(f"{layer}.{n}.weight", shard_hf) for n in ("q_proj", "k_proj", "v_proj")]
        out = dict(unpermute_hf_vision_rope(weights, args))
        for n in ("q_proj", "k_proj"):
            assert torch.equal(out[f"{layer}.{n}.weight"], shard_mistral)
        assert out[f"{layer}.v_proj.weight"] is shard_hf


@pytest.mark.parametrize(
    "name",
    [
        "vision_encoder.transformer.layers.0.attention.wq.weight",
        "language_model.model.layers.0.self_attn.q_proj.weight",
    ],
)
def test_unpermute_hf_vision_rope_leaves_other_weights_alone(name):
    """Consolidated wq/wk are already interleaved; the text model rotates halves."""
    from spyre_inference.models.pixtral import unpermute_hf_vision_rope

    w = torch.randn(32, 3)
    args = SimpleNamespace(hidden_size=32, num_attention_heads=4)
    assert next(unpermute_hf_vision_rope([(name, w)], args))[1] is w


def test_spyre_loader_supported_rejects_speculative_decoding():
    """The draft model reuses the target's load_config; drafters need host tensors."""
    ns = _make_ns()
    ns.speculative_config = object()
    assert not _spyre_loader_supported(ns)


def test_spyre_loader_supported_accepts_no_speculative_config():
    ns = _make_ns()
    ns.speculative_config = None
    assert _spyre_loader_supported(ns)


def _loader_and_config(tmp_path):
    loader = SpyreModelLoader(LoadConfig(load_format="spyre"))
    config = SimpleNamespace(model=str(tmp_path), revision=None, dtype=torch.float16)
    return loader, config


@pytest.mark.parametrize(
    "files", [["pytorch_model.bin"], ["consolidated.safetensors", "params.json"]]
)
def test_load_model_uses_default_loader_without_hf_safetensors(tmp_path, monkeypatch, files):
    import spyre_inference.model_loader as loader_module

    for name in files:
        (tmp_path / name).write_bytes(b"")
    seen = {}

    class FakeDefaultLoader:
        def __init__(self, load_config):
            seen["load_format"] = load_config.load_format

        def load_model(self, vllm_config, model_config, prefix=""):
            seen["loaded"] = True
            return "model"

    monkeypatch.setattr(loader_module, "DefaultModelLoader", FakeDefaultLoader)
    loader, config = _loader_and_config(tmp_path)

    assert loader.load_model(SimpleNamespace(), config) == "model"
    assert seen == {"load_format": "auto", "loaded": True}
    assert loader.load_config.load_format == "spyre"  # the caller's config is untouched


@pytest.mark.parametrize(
    "files", [["model.safetensors"], ["model.safetensors", "consolidated.safetensors"]]
)
def test_load_model_does_not_fall_back_when_hf_safetensors_exist(tmp_path, monkeypatch, files):
    import spyre_inference.model_loader as loader_module

    for name in files:
        (tmp_path / name).write_bytes(b"")

    def stop(**kwargs):
        raise RuntimeError("stop")

    monkeypatch.setattr(loader_module, "initialize_model", stop)
    loader, config = _loader_and_config(tmp_path)

    with pytest.raises(RuntimeError, match="stop"):
        loader.load_model(SimpleNamespace(), config)


@pytest.mark.parametrize("index", [False, True])
def test_resolve_checkpoint_files_drops_consolidated_beside_hf_shards(tmp_path, index):
    from spyre_inference.model_loader import _resolve_checkpoint_files

    for name in ("model.safetensors", "consolidated.safetensors"):
        (tmp_path / name).write_bytes(b"")
    if index:
        weight_map = {"w": "model.safetensors"}
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )
    loader, config = _loader_and_config(tmp_path)

    _, files = _resolve_checkpoint_files(config, loader.load_config)

    assert [os.path.basename(f) for f in files] == ["model.safetensors"]


_PHI3 = {"qkv_proj": ["qkv_proj"], "gate_up_proj": ["gate_up_proj"]}
_LLAMA = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}


def _bare(cls, **attrs):
    """A layer of ``cls`` without running its __init__ (no TP group or device needed)."""
    layer = cls.__new__(cls)
    nn.Module.__init__(layer)
    layer.weight = nn.Parameter(torch.zeros(1))
    for name, value in attrs.items():
        setattr(layer, name, value)
    return layer


def _packed_model(mapping):
    model = nn.Module()
    model.packed_modules_mapping = mapping
    model.self_attn, model.mlp = nn.Module(), nn.Module()
    model.self_attn.qkv_proj = _bare(
        QKVParallelLinear, head_size=16, num_heads=2, num_kv_heads=2, num_kv_head_replicas=1
    )
    model.mlp.gate_up_proj = _bare(MergedColumnParallelLinear)
    return model


def test_resolve_module_reports_no_shard_for_a_fused_checkpoint_key():
    model = _packed_model(_PHI3)
    module, shard = _resolve_module(model, "self_attn.qkv_proj.weight")
    assert module is model.self_attn.qkv_proj and shard is None


@pytest.mark.parametrize("mapping", [_PHI3, _LLAMA, {}], ids=["phi3", "llama", "no-mapping"])
def test_fused_checkpoint_tensors_take_the_host_path(mapping):
    """A fused qkv / gate_up checkpoint tensor can't be pre-sharded as one contiguous block."""
    model = _packed_model(mapping)
    assert _shard_plan(model, "self_attn.qkv_proj.weight", (192, 64), 2, 1) is None
    assert _shard_plan(model, "mlp.gate_up_proj.weight", (256, 64), 2, 1) is None


def test_unfused_checkpoint_tensors_are_still_sharded_on_read():
    model = _packed_model(_LLAMA)
    q = _shard_plan(model, "self_attn.q_proj.weight", (64, 64), 2, 1)
    k = _shard_plan(model, "self_attn.k_proj.weight", (64, 64), 2, 1)
    gate = _shard_plan(model, "mlp.gate_proj.weight", (128, 64), 2, 1)
    assert q[1:] == (0, 32, 32) and k[1:] == (0, 32, 32) and gate[1:] == (0, 64, 64)


class _TwoLinearModel(nn.Module):
    """A normal linear layer plus one whose weight must stay on the host."""

    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(64, 64, bias=False, dtype=torch.float16)
        self.fallback = nn.Linear(64, 64, bias=False, dtype=torch.float16)

    def load_weights(self, weights):
        loaded = set()
        for name, tensor in weights:
            self.get_parameter(name).data.copy_(tensor)
            loaded.add(name)
        return loaded


def _reads(count, read=lambda i: i):
    return ((i, partial(read, i)) for i in range(count))


def _pool_threads():
    return [t for t in threading.enumerate() if t.name.startswith("spyre-load")]


def _pool(num_threads=4):
    return ThreadPoolExecutor(num_threads, thread_name_prefix="spyre-load")


@pytest.fixture
def host_only(monkeypatch):
    """The fake handles return host tensors, whatever an earlier test initialized."""
    if hasattr(torch, "spyre"):
        monkeypatch.setattr(torch.spyre, "is_initialized", lambda: False)


def test_read_ahead_keeps_order_when_reads_finish_out_of_order():
    last_read = threading.Event()

    def read(i):
        if i == 0:
            assert last_read.wait(30)
        if i == 3:
            last_read.set()
        return i * 10

    with _pool() as pool:
        assert list(_read_ahead(_reads(4, read), pool, 4)) == [(i, i * 10) for i in range(4)]


def test_read_ahead_bounds_the_reads_not_yet_consumed():
    issued = consumed = 0
    outstanding = []

    def reads():
        nonlocal issued
        for item in _reads(20):
            issued += 1
            outstanding.append(issued - consumed)
            yield item

    with _pool() as pool:
        for _ in _read_ahead(reads(), pool, 4):
            consumed += 1
    assert consumed == 20 and max(outstanding) == 4


def test_read_ahead_without_a_pool_reads_on_the_calling_thread_one_at_a_time():
    events = []

    def read(i):
        events.append(("read", i, threading.get_ident()))
        return i

    for tag, _ in _read_ahead(_reads(3, read), None, 1):
        events.append(("got", tag, threading.get_ident()))
    me = threading.get_ident()
    assert events == [(kind, i, me) for i in range(3) for kind in ("read", "got")]


def test_read_ahead_raises_a_failed_read_in_the_caller():
    def read(i):
        if i == 2:
            raise RuntimeError("bad read")
        return i

    got = []
    with _pool() as pool, pytest.raises(RuntimeError, match="bad read"):
        for tag, _ in _read_ahead(_reads(8, read), pool, 4):
            got.append(tag)
    assert got == [0, 1]


def _extra_config_loader(extra_config):
    return SpyreModelLoader(LoadConfig(load_format="spyre", model_loader_extra_config=extra_config))


@pytest.mark.parametrize(
    ("extra_config", "num_threads"),
    [
        ({}, 8),
        ({"num_threads": 4}, 4),
        ({"enable_multithread_load": False}, 1),
        ({"enable_multithread_load": False, "num_threads": 4}, 1),
        ({"enable_weights_track": True, "some_other_loaders_key": "x"}, 8),
    ],
    ids=["empty", "threads-only", "disabled", "disabled-4", "other-keys"],
)
def test_multithread_load_is_on_by_default_with_vllms_keys(extra_config, num_threads):
    assert _extra_config_loader(extra_config)._load_threads == num_threads


@pytest.mark.parametrize(
    "extra_config",
    [
        {"enable_multithread_load": "yes"},
        {"num_threads": 0},
        {"num_threads": "8"},
        {"num_threads": True},
    ],
    ids=["enable-str", "threads-zero", "threads-str", "threads-bool"],
)
def test_bad_multithread_load_values_are_rejected(extra_config):
    with pytest.raises(ValueError, match="enable_multithread_load|num_threads"):
        _extra_config_loader(extra_config)


@pytest.mark.parametrize(
    ("extra_config", "warned"),
    [
        ({"num_thread": 2}, ["num_thread"]),
        ({"enable_weights_track": True, "num_threads": 4}, ["enable_weights_track"]),
        ({"enable_multithread_load": True, "num_threads": 4}, None),
    ],
    ids=["typo", "weights-track", "known-keys"],
)
def test_unknown_extra_config_keys_are_ignored_with_a_warning(caplog, extra_config, warned):
    with caplog.at_level("WARNING", logger="spyre_inference.model_loader"):
        loader = _extra_config_loader(extra_config)

    messages = [r.getMessage() for r in caplog.records if "unknown" in r.getMessage()]
    assert messages == (
        [f"SpyreModelLoader: ignoring unknown model_loader_extra_config keys {warned}"]
        if warned
        else []
    )
    assert loader._load_threads == extra_config.get("num_threads", 8)


class _RecordingHandle:
    """A CPU safetensors handle that records which thread read each tensor."""

    def __init__(self, path, readers):
        self._handle = safe_open(path, framework="pt", device="cpu")
        self._readers = readers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._handle.__exit__(*exc)

    def offset_keys(self):
        return self._handle.offset_keys()

    def get_tensor(self, name):
        self._readers[name] = threading.current_thread().name
        return self._handle.get_tensor(name)

    def get_slice(self, name):
        self._readers[name] = threading.current_thread().name
        return self._handle.get_slice(name)


def _recorded_checkpoint(tmp_path, monkeypatch, weights):
    ckpt = tmp_path / "model.safetensors"
    save_file(weights, str(ckpt))
    readers: dict[str, str] = {}
    monkeypatch.setattr(
        "safetensors.safe_open", lambda path, **kwargs: _RecordingHandle(path, readers)
    )
    monkeypatch.setattr(
        "spyre_inference.model_loader._resolve_checkpoint_files",
        lambda model_config, load_config: (str(tmp_path), [str(ckpt)]),
    )
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    return readers


@pytest.mark.parametrize(
    ("extra_config", "torch_threads", "pooled"),
    [
        ({}, 8, True),
        ({"enable_multithread_load": False}, 8, False),
        ({}, 1, False),
    ],
    ids=["default", "disabled", "default-one-cpu"],
)
def test_get_all_weights_reads_on_the_pool_only_when_enabled(
    tmp_path, monkeypatch, tp_group, host_only, extra_config, torch_threads, pooled
):
    weights = {f"w{i}": torch.full((4,), float(i)) for i in range(6)}
    readers = _recorded_checkpoint(tmp_path, monkeypatch, weights)
    monkeypatch.setattr(torch, "get_num_threads", lambda: torch_threads)

    loader = _extra_config_loader(extra_config)
    loaded = dict(loader.get_all_weights(SimpleNamespace(dtype=torch.float16), nn.Module()))

    assert list(loaded) == list(weights)
    assert all(torch.equal(loaded[name], weights[name]) for name in weights)
    assert all(reader.startswith("spyre-load") == pooled for reader in readers.values())
    assert not _pool_threads()


def test_pool_is_capped_at_the_device_stream_count(tmp_path, monkeypatch, tp_group, host_only):
    _recorded_checkpoint(tmp_path, monkeypatch, {"w0": torch.zeros(4)})
    monkeypatch.setattr(torch, "get_num_threads", lambda: 64)
    widths = []
    monkeypatch.setattr(
        loader_mod,
        "ThreadPoolExecutor",
        lambda num_threads, **kwargs: (
            widths.append(num_threads) or ThreadPoolExecutor(num_threads, **kwargs)
        ),
    )

    loader = _extra_config_loader({"num_threads": 64})
    list(loader.get_all_weights(SimpleNamespace(dtype=torch.float16), nn.Module()))

    assert widths == [32]


def test_only_scales_and_dropped_tower_keys_of_a_quantized_model_are_read_on_the_host(
    tmp_path, monkeypatch, tp_group, host_only
):
    names = ["weight", "unmatched.weight", "k_proj.output_scale", "tower.weight"]
    weights = {name: torch.zeros(1, 4) for name in names}
    _recorded_checkpoint(tmp_path, monkeypatch, weights)
    reads = {}
    monkeypatch.setattr(loader_mod, "_read_ahead", lambda r, *_: iter(reads.update(r) or ()))

    model_config = SimpleNamespace(dtype=torch.float16, quantization="fp8")
    model = nn.Linear(4, 1, bias=False)
    model.tower = StageMissingLayer("image", nn.Linear(4, 1))
    list(_extra_config_loader({}).get_all_weights(model_config, model))

    assert {name for name, read in reads.items() if isinstance(read, loader_mod._CardRead)} == {
        "weight",
        "unmatched.weight",
    }


def test_hf_format_fp8_scales_load_under_vllms_names(tmp_path, monkeypatch, tp_group):
    """As in Ministral-3's HF shards, whose vLLM class has no rename for them."""
    weights = {
        "proj.weight": torch.zeros(1, 4),
        "proj.activation_scale": torch.tensor(2.0),
        "proj.weight_scale_inv": torch.tensor(3.0),
    }
    _recorded_checkpoint(tmp_path, monkeypatch, weights)
    monkeypatch.delattr(torch, "spyre", raising=False)  # the fake handles return host tensors
    got = {}

    class Model(nn.Module):
        def load_weights(self, weights):
            got.update(weights)

    model_config = SimpleNamespace(dtype=torch.float16, quantization="fp8")
    _extra_config_loader({}).load_weights(Model(), model_config)

    assert got.keys() == {"proj.weight", "proj.input_scale", "proj.weight_scale"}
    assert (got["proj.input_scale"], got["proj.weight_scale"]) == (2.0, 3.0)


def test_closing_get_all_weights_early_stops_the_pool(tmp_path, monkeypatch, tp_group, host_only):
    _recorded_checkpoint(tmp_path, monkeypatch, {f"w{i}": torch.zeros(4) for i in range(8)})
    loaded = _extra_config_loader({}).get_all_weights(
        SimpleNamespace(dtype=torch.float16), nn.Module()
    )
    assert next(loaded)[0] == "w0"
    assert _pool_threads()
    loaded.close()
    assert not _pool_threads()


def test_a_failing_weight_loader_stops_the_pool(tmp_path, monkeypatch, tp_group):
    _recorded_checkpoint(tmp_path, monkeypatch, {f"w{i}": torch.zeros(4) for i in range(8)})
    monkeypatch.delattr(torch, "spyre", raising=False)  # the fake handles return host tensors

    class Model(nn.Module):
        def load_weights(self, weights):
            next(iter(weights))
            raise RuntimeError("bad weight")

    with pytest.raises(RuntimeError, match="bad weight") as raised:
        _extra_config_loader({}).load_weights(Model(), SimpleNamespace(dtype=torch.float16))
    assert raised.traceback and not _pool_threads()


def test_pool_threads_take_their_own_stream_and_never_allocate(tmp_path, monkeypatch, tp_group):
    """On the card a pool thread only fills a tensor the loading thread allocated."""
    weights = {f"w{i}": torch.full((4,), float(i)) for i in range(16)}
    _recorded_checkpoint(tmp_path, monkeypatch, weights)
    spyre = SimpleNamespace(is_initialized=lambda: True, current_device=lambda: 3)
    monkeypatch.setattr(torch, "spyre", spyre, raising=False)
    streams, allocated, filled = [], [], []
    monkeypatch.setattr(
        "torch_spyre.model_utils._start_upload_thread",
        lambda device: streams.append((device, threading.get_ident())),
    )

    def alloc(read):
        allocated.append(threading.get_ident())
        return None if read.name == "w5" else read.name

    def fill(read, dst):
        filled.append(threading.get_ident())
        return read.f_cpu.get_tensor(dst)

    monkeypatch.setattr(loader_mod._CardRead, "alloc", alloc)
    monkeypatch.setattr(loader_mod._CardRead, "fill", fill)

    loaded = dict(
        _extra_config_loader({}).get_all_weights(SimpleNamespace(dtype=torch.float16), nn.Module())
    )

    me = threading.get_ident()
    assert list(loaded) == sorted(weights)
    assert all(torch.equal(loaded[name], weights[name]) for name in weights)
    assert allocated == [me] * 16
    assert len(filled) == 15 and me not in filled
    assert {device for device, _ in streams} == {3}
    idents = [ident for _, ident in streams]
    assert len(idents) == len(set(idents)) and set(filled) <= set(idents)


@pytest.mark.parametrize("num_threads", [1, 4])
def test_tp_sharded_reads_take_this_ranks_slice(tmp_path, monkeypatch, host_only, num_threads):
    weights = {f"w{i}": torch.arange(8.0).reshape(4, 2) + i for i in range(6)}
    ckpt = tmp_path / "model.safetensors"
    save_file(weights, str(ckpt))
    handle = _RecordingHandle(str(ckpt), {})
    params = {}
    for name in weights:
        params[name] = BasevLLMParameter(data=torch.empty(2, 2), weight_loader=lambda *args: None)
        params[name].tp_rank = 1
    monkeypatch.setattr(loader_mod, "_hf_to_vllm_name", lambda model, name: name)
    monkeypatch.setattr(
        loader_mod,
        "_shard_plan",
        lambda model, name, shape, tp_size, tp_rank: (params[name], 0, 2, 2),
    )

    seen = []
    with _pool(num_threads) if num_threads > 1 else nullcontext() as pool:
        sharded = _iter_tp_sharded_weights(
            nn.Module(),
            handle,
            handle,
            list(weights),
            set(),
            2,
            1,
            torch.float16,
            pool,
            num_threads,
        )
        for name, tensor in sharded:
            assert torch.equal(tensor, weights[name][2:4])
            assert params[name].tp_rank == 0
            seen.append(name)
    assert seen == list(weights)
    assert all(param.tp_rank == 1 for param in params.values())


@pytest.mark.parametrize(
    "extra_config", [{}, {"enable_multithread_load": False}], ids=["default", "serial"]
)
def test_loader_places_weights_on_the_right_device(tmp_path, monkeypatch, tp_group, extra_config):
    """A normal weight is streamed to Spyre, a host-loaded one stays on the CPU, and both
    hold the checkpoint's values."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    w_dense = torch.randn(64, 64, dtype=torch.float16)
    w_fallback = torch.randn(64, 64, dtype=torch.float16)
    ckpt = tmp_path / "model.safetensors"
    save_file({"dense.weight": w_dense, "fallback.weight": w_fallback}, str(ckpt))

    monkeypatch.setattr(
        "spyre_inference.model_loader._get_host_loaded_param_names",
        lambda model: {"fallback.weight"},
    )
    monkeypatch.setattr(
        "spyre_inference.model_loader._resolve_checkpoint_files",
        lambda model_config, load_config: (str(tmp_path), [str(ckpt)]),
    )

    model = _TwoLinearModel()
    # What SpyreModelLoader.load_model does before loading: a Spyre placeholder for every
    # parameter that is not host-loaded. Creating it also initializes the device.
    model.dense.weight = nn.Parameter(
        torch.empty(64, 64, dtype=torch.float16, device="spyre"), requires_grad=False
    )

    loader = _extra_config_loader(extra_config)
    loader.load_weights(model, SimpleNamespace(dtype=torch.float16))

    assert model.dense.weight.device.type == "spyre"
    assert model.fallback.weight.device.type == "cpu"
    assert torch.allclose(model.dense.weight.cpu(), w_dense, atol=1e-3, rtol=1e-3)
    assert torch.equal(model.fallback.weight, w_fallback)


def _card_read(tmp_path, stack, name, tensor, index=None):
    ckpt = tmp_path / "model.safetensors"
    save_file({name: tensor}, str(ckpt))
    f_spyre = stack.enter_context(
        safe_open(
            str(ckpt),
            framework="pt",
            device="spyre",
            target_dtype=torch.float16,  # ty: ignore[unknown-argument]
        )
    )
    f_cpu = stack.enter_context(safe_open(str(ckpt), framework="pt", device="cpu"))
    return loader_mod._CardRead(f_spyre, f_cpu, name, torch.float16, index)


@pytest.mark.parametrize(
    ("name", "tensor", "index"),
    [
        ("dense.weight", torch.randn(128, 64, dtype=torch.float16), None),
        ("dense.bias", torch.randn(64, dtype=torch.float16), None),
        ("conv.weight", torch.randn(4, 8, 64, dtype=torch.float16), None),
        (
            "dense.weight",
            torch.randn(128, 64, dtype=torch.float16),
            (slice(32, 64), slice(None)),
        ),
        ("dense.weight", torch.randn(128, 64, dtype=torch.float32), None),
        ("position_ids", torch.arange(64, dtype=torch.int64), None),
    ],
    ids=["linear", "other", "other-3d", "tp-shard", "float32", "int"],
)
def test_card_read_alloc_matches_the_safetensors_hook(tmp_path, name, tensor, index):
    """The tensor the pool path allocates and fills is the one torch-spyre's hook builds."""
    if not spyre_available():
        pytest.skip("Spyre device not available")

    with ExitStack() as stack:
        read = _card_read(tmp_path, stack, name, tensor, index)
        hooked = read()
        dst = read.alloc()
        assert dst is not None
        pooled = read.fill(dst)

        expected = tensor if index is None else tensor[index]
        if expected.dtype.is_floating_point:
            expected = expected.to(torch.float16)
        assert pooled.device_tensor_layout() == hooked.device_tensor_layout()
        assert pooled.dtype == hooked.dtype == expected.dtype
        assert pooled.shape == hooked.shape == expected.shape
        assert torch.equal(pooled.cpu(), hooked.cpu())
        assert torch.allclose(pooled.cpu().double(), expected.double(), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    ("name", "tensor"),
    [
        ("embed_tokens.weight", torch.randn(128, 64, dtype=torch.float16)),
        ("scale", torch.tensor(2.0, dtype=torch.float16)),
        ("empty.weight", torch.empty(0, 64, dtype=torch.float16)),
    ],
    ids=["embedding", "0-dim", "empty"],
)
def test_card_read_alloc_defers_to_the_hook(tmp_path, name, tensor):
    if not spyre_available():
        pytest.skip("Spyre device not available")

    with ExitStack() as stack:
        assert _card_read(tmp_path, stack, name, tensor).alloc() is None


def _fp8_weight(rows, cols):
    data = torch.randint(0, 256, (rows, cols), dtype=torch.uint8)
    return data.view(torch.float8_e4m3fn)


def _vllm_fp8_param(rows, cols, tp_rank=0):
    param = ModelWeightParameter(
        data=torch.zeros(rows, cols, dtype=torch.float8_e4m3fn),
        weight_loader=lambda *args: None,
        output_dim=0,
        input_dim=1,
    )
    param.tp_rank = tp_rank
    return param


def _host_card_weight(rows, cols, tp_rank=0):
    data = torch.zeros(rows, cols, dtype=torch.float8_e4m3fn)
    param = torch.Tensor._make_subclass(SpyreFp8CardWeight, data, False)
    param.strips = torch.zeros(rows // 64, cols, 64, dtype=torch.float8_e4m3fn)
    param.weight_name = "layer.weight"
    param.write = lambda src, dst: dst.copy_(src)
    param.tp_rank = tp_rank
    return param


def _load_qkv(param, q, k, v, q_size, kv_size, ranks_per_kv_head=1):
    offset = 0
    for shard_id, weight, size in (("q", q, q_size), ("k", k, kv_size), ("v", v, kv_size)):
        param.load_qkv_weight(
            weight,
            shard_id=shard_id,
            shard_size=size,
            shard_offset=offset,
            num_heads=ranks_per_kv_head,
        )
        offset += size


@pytest.mark.parametrize("tp_rank", [0, 1, 3])
@pytest.mark.parametrize("ranks_per_kv_head", [1, 2])
def test_fp8_card_weight_loads_what_vllms_parameter_loads(tp_group, tp_rank, ranks_per_kv_head):
    kv_rows = 4 // ranks_per_kv_head * 64
    q, k, v = _fp8_weight(512, 128), _fp8_weight(kv_rows, 128), _fp8_weight(kv_rows, 128)
    gate, up = _fp8_weight(512, 128), _fp8_weight(512, 128)
    row = _fp8_weight(128, 512)

    def loaded(make):
        qkv, gate_up, column, row_param = (
            make(rows, 128, tp_rank) for rows in (128 + 2 * 64, 2 * 128, 128, 128)
        )
        _load_qkv(qkv, q, k, v, 128, 64, ranks_per_kv_head)
        gate_up.load_merged_column_weight(gate, shard_size=128, shard_offset=0)
        gate_up.load_merged_column_weight(up, shard_size=128, shard_offset=128)
        column.load_column_parallel_weight(gate)
        row_param.load_row_parallel_weight(row)
        return qkv, gate_up, column, row_param

    for card, vllm in zip(loaded(_host_card_weight), loaded(_vllm_fp8_param)):
        matrix = card.strips.transpose(1, 2).reshape(vllm.shape)
        assert torch.equal(matrix.view(torch.uint8), vllm.data.view(torch.uint8))


@pytest.mark.parametrize(
    "weight",
    [torch.zeros(128, 256, dtype=torch.bfloat16), _fp8_weight(128, 192)],
    ids=["dtype", "shape"],
)
def test_fp8_card_weight_names_a_mismatched_checkpoint_weight(tp_group, weight):
    param = _host_card_weight(128, 128, tp_rank=1)
    with pytest.raises(ValueError, match=r"layer\.weight: expected .*float8_e4m3fn.*\(128, 128\)"):
        param.load_row_parallel_weight(weight)


def _fp8_model():
    model = nn.Module()
    model.fp8, model.fp16, model.attn = nn.Module(), nn.Module(), nn.Module()
    model.fp8.weight = nn.Parameter(torch.zeros(64, 64, dtype=torch.float8_e4m3fn), False)
    model.fp8.weight_scale = nn.Parameter(torch.ones(64), False)
    model.fp16.weight = nn.Parameter(torch.zeros(64, 64, dtype=torch.float16), False)
    model.attn.quant_method = BaseKVCacheMethod(None)
    model.attn.k_scale = nn.Parameter(torch.tensor(1.0), False)
    return model


def test_fp8_linears_and_kv_scales_are_host_loaded():
    names = _get_host_loaded_param_names(_fp8_model())
    assert {"fp8.weight", "fp8.weight_scale", "attn.k_scale"} <= names
    assert "fp16.weight" not in names


def test_check_all_weights_loaded_lets_only_kv_scales_be_missing():
    _check_all_weights_loaded(_fp8_model(), {"fp8.weight", "fp8.weight_scale", "fp16.weight"})
    with pytest.raises(ValueError, match=r"\['fp8.weight_scale'\]"):
        _check_all_weights_loaded(_fp8_model(), {"fp8.weight", "fp16.weight"})


def test_fp8_card_writes_finish_before_the_checkpoint_closes(monkeypatch):
    leaving, events = threading.Event(), []

    def copy(src, dst, non_blocking):
        assert leaving.wait(30)
        events.append("written")

    monkeypatch.setattr("torch_spyre._C.copy_tensor", copy)
    model = nn.Module()
    model.weight = _host_card_weight(64, 64)
    with _pool() as pool:
        with _fp8_card_writes(model, pool, 2):
            model.weight.load_column_parallel_weight(_fp8_weight(64, 64))
            threading.Timer(0.2, leaving.set).start()
        events.append("closed")
    assert events == ["written", "closed"]


def test_fp8_card_writes_are_capped(monkeypatch):
    release, capped = threading.Event(), threading.Event()
    monkeypatch.setattr(
        "torch_spyre._C.copy_tensor", lambda src, dst, non_blocking: release.wait(30)
    )
    model = nn.Module()
    model.weight = _host_card_weight(64, 64)
    submitted = []

    def load():
        for i in range(3):
            model.weight.load_column_parallel_weight(_fp8_weight(64, 64))
            submitted.append(i)
        capped.set()

    with _pool() as pool, _fp8_card_writes(model, pool, 2):
        loading = threading.Thread(target=load)
        loading.start()
        assert not capped.wait(0.5)
        assert submitted == [0, 1]
        release.set()
        loading.join(30)
    assert submitted == [0, 1, 2]


def test_fp8_card_writes_raise_a_failed_write(monkeypatch):
    def copy(src, dst, non_blocking):
        raise RuntimeError("bad write")

    monkeypatch.setattr("torch_spyre._C.copy_tensor", copy)
    model = nn.Module()
    model.weight = _host_card_weight(64, 64)
    with (
        _pool() as pool,
        pytest.raises(RuntimeError, match="bad write"),
        _fp8_card_writes(model, pool, 2),
    ):
        model.weight.load_column_parallel_weight(_fp8_weight(64, 64))


@pytest.mark.parametrize("pooled", [False, True], ids=["serial", "pool"])
def test_fp8_shards_on_card_match_the_whole_weight_dma(tp_group, pooled):
    if not spyre_available():
        pytest.skip("Spyre device not available")
    from torch_spyre.model_utils import _start_upload_thread

    from spyre_inference.custom_ops.fp8_linear_kernel import _dma_checkpoint_qfp8wt

    q, k, v = _fp8_weight(256, 192), _fp8_weight(128, 192), _fp8_weight(128, 192)
    row = _fp8_weight(128, 384)
    model = nn.Module()
    model.qkv_proj = _bare(QKVParallelLinear, logical_widths=[256, 128, 128])
    model.qkv_proj.weight = _vllm_fp8_param(512, 192)
    model.o_proj = _bare(RowParallelLinear, logical_widths=[128])
    model.o_proj.weight = _vllm_fp8_param(128, 192, tp_rank=1)
    torch.empty(1, device="spyre")
    _place_fp8_weights_on_card(model)
    qkv_param, row_param = model.qkv_proj.weight, model.o_proj.weight
    assert isinstance(qkv_param, SpyreFp8CardWeight) and isinstance(row_param, SpyreFp8CardWeight)

    pool = ThreadPoolExecutor(
        2, initializer=_start_upload_thread, initargs=(torch.spyre.current_device(),)
    )
    with pool, _fp8_card_writes(model, pool if pooled else None, 2):
        _load_qkv(qkv_param, q, k, v, 256, 128)
        row_param.load_row_parallel_weight(row)

    for param, weight in ((qkv_param, torch.cat([q, k, v])), (row_param, row[:, 192:])):
        whole = _dma_checkpoint_qfp8wt(weight.t().contiguous())
        written = param.data.t()
        assert written.device_tensor_layout() == whole.device_tensor_layout()
        assert torch.equal(written.cpu().view(torch.uint8), whole.cpu().view(torch.uint8))

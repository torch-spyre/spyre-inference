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

"""Host-side Transformers-backend checks: RoPE rebuild, padded QK logits, the rotary
patch, Mistral/HF config parsing and the encoder embedding/position patches. No card
needed."""

from __future__ import annotations

import functools
import inspect
import json

import pytest
import torch


def test_rope_frequencies_rebuilt_at_the_pre_pad_head_dim():
    """HF derives inv_freq from the widened head_dim, so the rebuild has to undo it."""
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    from spyre_inference.transformers_backend import _rope_at_original_head_dim

    orig, padded = 4, 128
    cfg = LlamaConfig(
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=1,
        head_dim=orig,
        max_position_embeddings=256,
    )
    expected = LlamaRotaryEmbedding(config=cfg).inv_freq.clone()
    assert expected.shape == (orig // 2,)

    cfg.head_dim = padded
    padded_rope = LlamaRotaryEmbedding(config=cfg)
    # What HF built off the padded config: too many frequencies, wrong spacing.
    assert padded_rope.inv_freq.shape == (padded // 2,)
    assert not torch.equal(padded_rope.inv_freq[: orig // 2], expected)

    rebuilt = _rope_at_original_head_dim(cfg, padded_rope, orig)

    assert torch.equal(rebuilt.inv_freq, expected)
    assert cfg.head_dim == padded, "the padded width must be restored for the model"


def test_padded_qk_logits_match_the_unpadded_reference():
    """Weight padding + rebuilt rotation + 1/sqrt(orig) scale must leave the logits
    unchanged versus stock HF at the native head_dim."""
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import (
        LlamaRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    from spyre_inference.custom_ops.head_pad import _pad_weight
    from spyre_inference.transformers_backend import (
        _rope_at_original_head_dim,
        _spyre_apply_rotary,
        _SpyreRotaryEmbedding,
    )

    orig, padded = 4, 128
    n_heads, hidden, seq = 4, 16, 6
    torch.manual_seed(0)

    cfg = LlamaConfig(
        hidden_size=hidden,
        num_attention_heads=n_heads,
        num_key_value_heads=n_heads,
        num_hidden_layers=1,
        head_dim=orig,
        max_position_embeddings=64,
    )
    x = torch.randn(1, seq, hidden)
    position_ids = torch.arange(seq).unsqueeze(0)
    q_w, k_w = torch.randn(n_heads * orig, hidden), torch.randn(n_heads * orig, hidden)

    def heads(inputs, weight, head_dim):
        # [B, L, hidden] -> [B, H, L, head_dim], the layout RoPE and attention use.
        return (inputs @ weight.T).view(1, seq, n_heads, head_dim).transpose(1, 2)

    hf_rope = LlamaRotaryEmbedding(config=cfg)
    cos, sin = hf_rope(x, position_ids)
    q_ref, k_ref = apply_rotary_pos_emb(heads(x, q_w, orig), heads(x, k_w, orig), cos, sin)
    logits_ref = (q_ref @ k_ref.transpose(-1, -2)) * orig**-0.5

    cfg.head_dim = padded
    q_pad = heads(x, _pad_weight("q_proj.weight", q_w, n_heads, n_heads, orig, padded), padded)
    k_pad = heads(x, _pad_weight("k_proj.weight", k_w, n_heads, n_heads, orig, padded), padded)

    spyre_rope = _SpyreRotaryEmbedding(
        _rope_at_original_head_dim(cfg, hf_rope, orig),
        cfg.max_position_embeddings,
        padded,
        torch.float32,
    )
    rotation, _ = spyre_rope(x, position_ids)

    q_rot, k_rot = _spyre_apply_rotary(q_pad, k_pad, rotation)
    logits_pad = (q_rot @ k_rot.transpose(-1, -2)) * orig**-0.5

    torch.testing.assert_close(logits_pad, logits_ref, rtol=1e-5, atol=1e-5)

    half, padded_half = orig // 2, padded // 2
    assert torch.allclose(q_rot[..., :half], q_ref[..., :half], atol=1e-6)
    assert torch.allclose(
        q_rot[..., padded_half : padded_half + half], q_ref[..., half:], atol=1e-6
    )
    assert not q_rot[..., half:padded_half].any()
    assert not q_rot[..., padded_half + half :].any()


def _gemma3_text_config():
    """A Gemma 3 text config with both attention types, so its rope is layer-typed and
    the two types rotate at different thetas."""
    from transformers import Gemma3TextConfig

    return Gemma3TextConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=1,
        num_hidden_layers=4,
        intermediate_size=64,
        vocab_size=100,
        head_dim=8,
        max_position_embeddings=64,
        sliding_window=16,
        layer_types=["sliding_attention"] * 3 + ["full_attention"],
    )


def test_layer_typed_rope_rotates_each_layer_type_at_its_own_frequencies():
    """Layer-typed ropes key their frequencies on a third ``layer_type`` argument, so the
    replacement needs one cache per type; one cache rotates sliding layers globally."""
    from transformers.models.gemma3.modeling_gemma3 import (
        Gemma3RotaryEmbedding,
        apply_rotary_pos_emb,
    )

    from spyre_inference.transformers_backend import (
        _rope_frequencies,
        _spyre_apply_rotary,
        _SpyreRotaryEmbedding,
    )

    cfg = _gemma3_text_config()
    hf_rope = Gemma3RotaryEmbedding(cfg)
    assert sorted(_rope_frequencies(hf_rope)) == ["full_attention", "sliding_attention"]

    torch.manual_seed(0)
    seq = 5
    x = torch.randn(2, seq, cfg.hidden_size)
    position_ids = torch.arange(seq).expand(2, seq)
    q = torch.randn(2, cfg.num_attention_heads, seq, cfg.head_dim)
    k = torch.randn(2, cfg.num_key_value_heads, seq, cfg.head_dim)

    spyre_rope = _SpyreRotaryEmbedding(hf_rope, cfg.max_position_embeddings, None, torch.float32)

    for layer_type in ("full_attention", "sliding_attention"):
        cos, sin = hf_rope(x, position_ids, layer_type)
        q_ref, k_ref = apply_rotary_pos_emb(q, k, cos, sin)

        # Third argument positional, the way Gemma3TextModel.forward passes it.
        rotation, second = spyre_rope(x, position_ids, layer_type)
        assert second is None
        q_rot, k_rot = _spyre_apply_rotary(q, k, rotation)

        torch.testing.assert_close(q_rot, q_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(k_rot, k_ref, rtol=1e-5, atol=1e-5)

    assert not torch.allclose(
        spyre_rope._caches["full_attention"], spyre_rope._caches["sliding_attention"]
    ), "one cache serving both layer types is the bug this guards"


def test_patched_apply_rotary_leaves_stock_hf_callers_working():
    """The patch is never lifted from sys.modules, so an HF model built later in the same
    process — a CPU reference next to the vLLM one — has to keep getting HF's rotation."""
    from transformers import LlamaConfig
    from transformers.models.llama import modeling_llama

    from spyre_inference.transformers_backend import (
        _rope_dispatch,
        _spyre_apply_rotary,
        _SpyreRotaryEmbedding,
    )

    torch.manual_seed(0)
    cfg = LlamaConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=2,
        intermediate_size=64,
        vocab_size=100,
        head_dim=8,
        max_position_embeddings=64,
    )
    model = modeling_llama.LlamaModel(cfg).eval()
    input_ids = torch.randint(0, cfg.vocab_size, (1, 6))
    with torch.no_grad():
        reference = model(input_ids=input_ids).last_hidden_state.clone()

    original = modeling_llama.apply_rotary_pos_emb
    patched = _rope_dispatch(original)
    assert patched._spyre_patched, "the marker stops _patch_rope wrapping twice"

    modeling_llama.apply_rotary_pos_emb = patched
    try:
        with torch.no_grad():
            after = model(input_ids=input_ids).last_hidden_state
        torch.testing.assert_close(after, reference, rtol=0, atol=0)

        q = torch.randn(1, 4, 6, cfg.head_dim)
        k = torch.randn(1, 4, 6, cfg.head_dim)
        spyre_rope = _SpyreRotaryEmbedding(
            model.rotary_emb, cfg.max_position_embeddings, None, torch.float32
        )
        rotation, second = spyre_rope(q, torch.arange(6).unsqueeze(0))
        expected = _spyre_apply_rotary(q, k, rotation)
        for got, want in zip(patched(q, k, rotation, second), expected):
            assert torch.equal(got, want), "a Spyre rotation must still take the matmul path"
    finally:
        modeling_llama.apply_rotary_pos_emb = original


def _model_repo(path, *, mistral_format: bool) -> str:
    """A local llama repo; with *mistral_format*, also the ``params.json`` and
    ``consolidated*.safetensors`` that make ``config_format="auto"`` pick Mistral."""
    from transformers import LlamaConfig

    hf_config = LlamaConfig(
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=2,
        intermediate_size=512,
        vocab_size=1000,
        head_dim=64,
        max_position_embeddings=128,
    )
    (path / "config.json").write_text(json.dumps(hf_config.to_dict()))

    if mistral_format:
        (path / "params.json").write_text(
            json.dumps(
                {
                    "dim": 256,
                    "n_layers": 2,
                    "n_heads": 4,
                    "n_kv_heads": 4,
                    "hidden_dim": 512,
                    "head_dim": 64,
                    "vocab_size": 1000,
                    "norm_eps": 1e-5,
                    "rope_theta": 10000.0,
                    "max_position_embeddings": 128,
                    "dtype": "float16",
                }
            )
        )
        # is_mistral_model_repo() only checks the filename, never the contents.
        (path / "consolidated.safetensors").write_bytes(b"")

    return str(path)


def _vllm_config(model: str, model_impl: str = "auto"):
    from vllm.config import LoadConfig, ModelConfig, VllmConfig

    model_config = ModelConfig(
        model=model,
        trust_remote_code=False,
        dtype="float16",
        seed=0,
        max_model_len=128,
        model_impl=model_impl,
    )
    return VllmConfig(model_config=model_config, load_config=LoadConfig())


def test_mistral_format_repo_parses_to_a_config_hf_cannot_build_from(tmp_path):
    """The premise of _fix_generic_config: for a repo carrying both params.json and
    config.json, vLLM checks Mistral first and ends at a bare PretrainedConfig."""
    from transformers import AutoModel
    from transformers.configuration_utils import PretrainedConfig
    from vllm.transformers_utils.config import get_config

    hf_config = get_config(_model_repo(tmp_path, mistral_format=True), trust_remote_code=False)

    assert type(hf_config) is PretrainedConfig
    assert hf_config.model_type == "transformer"
    with pytest.raises(ValueError, match="Unrecognized configuration class"):
        AutoModel.from_config(hf_config)


def test_fix_generic_config_re_resolves_and_forces_hf_weights(tmp_path):
    from transformers import AutoModel, LlamaConfig

    from spyre_inference.transformers_backend import SpyreTransformersForCausalLM

    # _fix_generic_config only runs on the Transformers backend, the one path that still
    # pads head_dim 64 -> 128.
    vllm_config = _vllm_config(_model_repo(tmp_path, mistral_format=True), "transformers")
    assert vllm_config.load_config.load_format == "auto"

    SpyreTransformersForCausalLM._fix_generic_config(vllm_config)

    resolved = vllm_config.model_config.hf_config
    assert type(resolved) is LlamaConfig
    assert vllm_config.model_config.hf_text_config is resolved
    # The re-resolved config only describes the HF-format weights, so the load format
    # has to follow it.
    assert vllm_config.load_config.load_format == "hf"

    # Fields the Mistral parser and the platform set must carry over; head_dim in
    # particular sizes the KV cache.
    assert resolved.vocab_size == 1000
    assert resolved.head_dim == 128
    assert resolved._spyre_orig_head_dim == 64

    assert type(AutoModel.from_config(resolved)).__name__ == "LlamaModel"


def test_fix_generic_config_leaves_an_hf_format_repo_alone(tmp_path):
    from transformers import LlamaConfig

    from spyre_inference.transformers_backend import SpyreTransformersForCausalLM

    vllm_config = _vllm_config(_model_repo(tmp_path, mistral_format=False))
    assert type(vllm_config.model_config.hf_config) is LlamaConfig

    # The platform resolves "auto" to "spyre" for a native dense model while the
    # config is built; restore it so this checks what _fix_generic_config does with "auto".
    vllm_config.load_config.load_format = "auto"
    before = vllm_config.model_config.hf_config
    SpyreTransformersForCausalLM._fix_generic_config(vllm_config)

    assert vllm_config.model_config.hf_config is before
    assert vllm_config.load_config.load_format == "auto"


def _patch_rope_on(model, monkeypatch):
    from types import SimpleNamespace

    from spyre_inference.transformers_backend import _SpyreTransformersMixin

    modeling = __import__(type(model).__module__, fromlist=["apply_rotary_pos_emb"])
    monkeypatch.setattr(modeling, "apply_rotary_pos_emb", modeling.apply_rotary_pos_emb)
    owner = SimpleNamespace(model=model, _max_position=32)
    _SpyreTransformersMixin._patch_rope(owner)  # ty: ignore[invalid-argument-type]
    return modeling


def test_patch_rope_finds_qwen2_rotary_embedding(monkeypatch):
    """Qwen2 takes the Transformers backend by default since vLLM 0.35."""
    from transformers import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Model

    from spyre_inference.transformers_backend import _SpyreRotaryEmbedding

    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    model = Qwen2Model(cfg)
    modeling = _patch_rope_on(model, monkeypatch)

    assert isinstance(model.rotary_emb, _SpyreRotaryEmbedding)
    assert getattr(modeling.apply_rotary_pos_emb, "_spyre_patched", False)


def test_patch_rope_refuses_partial_rotary(monkeypatch):
    from transformers import Phi3Config
    from transformers.models.phi3.modeling_phi3 import Phi3Model

    cfg = Phi3Config(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        partial_rotary_factor=0.75,
        pad_token_id=0,
    )
    with pytest.raises(ValueError, match="partial_rotary_factor"):
        _patch_rope_on(Phi3Model(cfg), monkeypatch)


def test_default_transformers_archs_map_to_the_spyre_classes():
    from vllm.model_executor.models.registry import _VLLM_MODELS

    from spyre_inference.models import spyre_models

    expected = {
        "TransformersForCausalLM": (
            "spyre_inference.transformers_backend:SpyreTransformersForCausalLM"
        ),
        "TransformersEmbeddingModel": (
            "spyre_inference.transformers_encoder:SpyreTransformersEmbeddingModel"
        ),
        "TransformersForSequenceClassification": (
            "spyre_inference.transformers_encoder:SpyreTransformersForSequenceClassification"
        ),
    }
    models = spyre_models()
    for arch, (module, cls_name) in _VLLM_MODELS.items():
        if module != "transformers":
            continue
        if cls_name in expected:
            assert models[arch] == expected[cls_name], arch
        else:
            # The MoE, MTP and multimodal classes are unsupported.
            assert arch not in models
    assert "Qwen2MoeForCausalLM" not in models


def test_patch_encoder_gather_wraps_module_forward():
    pytest.importorskip("transformers")
    import torch.nn as nn
    from transformers.models.roberta.modeling_roberta import RobertaConfig, RobertaEmbeddings

    from spyre_inference.transformers_encoder import _patch_encoder_gather

    cfg = RobertaConfig(
        hidden_size=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
        vocab_size=100,
    )

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = RobertaEmbeddings(cfg)

    model = FakeModel()
    received_token_type_ids = []
    orig_forward = model.embeddings.forward

    @functools.wraps(orig_forward)
    def intercept_forward(*args, **kwargs):
        bound = inspect.signature(orig_forward).bind_partial(*args, **kwargs)
        if "token_type_ids" in bound.arguments:
            received_token_type_ids.append(bound.arguments["token_type_ids"])
        return orig_forward(*args, **kwargs)

    model.embeddings.forward = intercept_forward
    _patch_encoder_gather(model)

    assert model.embeddings.forward is not orig_forward

    # 1. Keyword call with token_type_ids=None -> receives int32 zeros
    x = torch.randint(0, 100, (1, 4))
    out = model.embeddings(input_ids=x)
    assert out.shape == (1, 4, 16)
    assert len(received_token_type_ids) == 1
    t = received_token_type_ids[0]
    assert isinstance(t, torch.Tensor)
    assert t.dtype == torch.int32
    assert t.shape == (1, 4)
    assert torch.equal(t, torch.zeros((1, 4), dtype=torch.int32))

    # 2. Positional call (x, None)
    received_token_type_ids.clear()
    out = model.embeddings(x, None)
    assert out.shape == (1, 4, 16)
    assert len(received_token_type_ids) == 1
    t = received_token_type_ids[0]
    assert isinstance(t, torch.Tensor)
    assert t.dtype == torch.int32
    assert torch.equal(t, torch.zeros((1, 4), dtype=torch.int32))

    # 3. Explicit non-zero segment ids preserved
    received_token_type_ids.clear()
    seg = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32)
    model.embeddings(input_ids=x, token_type_ids=seg)
    assert len(received_token_type_ids) == 1
    assert torch.equal(received_token_type_ids[0], seg)


def test_patch_encoder_gather_wraps_bert_embeddings():
    pytest.importorskip("transformers")
    import torch.nn as nn
    from transformers.models.bert.modeling_bert import BertConfig, BertEmbeddings

    from spyre_inference.transformers_encoder import _patch_encoder_gather

    cfg = BertConfig(
        hidden_size=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
        vocab_size=100,
    )

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = BertEmbeddings(cfg)

    model = FakeModel()
    orig_forward = model.embeddings.forward

    _patch_encoder_gather(model)

    assert model.embeddings.forward is not orig_forward
    x = torch.randint(0, 100, (1, 4))
    out = model.embeddings(input_ids=x)
    assert out.shape == (1, 4, 16)


def test_patch_encoder_gather_wraps_albert_embeddings():
    pytest.importorskip("transformers")
    import torch.nn as nn
    from transformers.models.albert.modeling_albert import AlbertConfig, AlbertEmbeddings

    from spyre_inference.transformers_encoder import _patch_encoder_gather

    cfg = AlbertConfig(
        embedding_size=16,
        hidden_size=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
        vocab_size=100,
    )

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = AlbertEmbeddings(cfg)

    model = FakeModel()
    x = torch.randint(0, 100, (1, 4))
    ref = model.embeddings(input_ids=x)

    _patch_encoder_gather(model)
    out = model.embeddings(input_ids=x)
    assert out.shape == (1, 4, 16)
    assert torch.equal(out, ref)


def test_patch_encoder_gather_noop_without_buffer():
    import torch.nn as nn

    from spyre_inference.transformers_encoder import _patch_encoder_gather

    class FakeLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 8)

        def forward(self, x):
            return self.linear(x)

    model = FakeLayer()
    _patch_encoder_gather(model)
    assert "forward" not in model.__dict__
    assert all("forward" not in m.__dict__ for m in model.modules())


def _positions_reaching_hf(cls, model_type, pad_token_id, positions, architectures=None):
    """Run ``cls.forward`` with a stand-in HF model; return what it got as ``position_ids``."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch.nn as nn
    from vllm.model_executor.models.interfaces_base import VllmModelForPooling
    from vllm.model_executor.models.transformers.base import Base
    from vllm.model_executor.models.transformers.pooling import (
        EmbeddingMixin,
        SequenceClassificationMixin,
    )
    from vllm.model_executor.models.utils import WeightsMapper

    from spyre_inference.transformers_backend import _SpyreTransformersMixin

    seen = {}

    class HFModel(nn.Module):
        def __init__(self):
            super().__init__()
            # LegacyMixin reads the offset from the position embedding's padding_idx.
            padding_idx = pad_token_id if "roberta" in model_type else None
            self.position_embeddings = nn.Embedding(40, 4, padding_idx=padding_idx)

        def forward(self, **kwargs):
            seen.update(kwargs)
            return (torch.zeros(1, kwargs["position_ids"].shape[-1], 4),)

    hf_model = HFModel()

    # Only Base's heavy setup is replaced; LegacyMixin.__init__ and both forwards run for real.
    def base_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        self.config = self.text_config = SimpleNamespace(
            model_type=model_type, pad_token_id=pad_token_id, architectures=architectures
        )
        self.hf_to_vllm_mapper = WeightsMapper()
        self.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        self.model = hf_model
        self.attention_instances = {}
        self._output_aux_hidden_states_kwargs = {}
        self._aux_hidden_states = []

    def pooling_init(self, *, vllm_config, prefix=""):
        super(VllmModelForPooling, self).__init__(vllm_config=vllm_config, prefix=prefix)

    # vllm_config is None here; the Spyre mixin's own __init__ needs a real one.
    def spyre_mixin_init(self, *, vllm_config, prefix=""):
        self._max_position = 32
        super(_SpyreTransformersMixin, self).__init__(vllm_config=vllm_config, prefix=prefix)

    with (
        patch.object(Base, "__init__", base_init),
        patch.object(EmbeddingMixin, "__init__", pooling_init),
        patch.object(SequenceClassificationMixin, "__init__", pooling_init),
        patch.object(_SpyreTransformersMixin, "__init__", spyre_mixin_init),
    ):
        model = cls(vllm_config=None)
    model.forward(input_ids=torch.tensor([5, 6, 7, 8, 9]), positions=positions)
    return seen["position_ids"][0]


@pytest.mark.parametrize(
    "wrapper_name",
    ["SpyreTransformersEmbeddingModel", "SpyreTransformersForSequenceClassification"],
)
@pytest.mark.parametrize(
    ("model_type", "pad_token_id", "architectures"),
    [
        ("xlm-roberta", 1, ["XLMRobertaModel"]),
        ("roberta", 1, ["RobertaModel"]),
        ("bert", 0, ["BertModel"]),
        # The runner doesn't recognise it, so upstream's offset must stay.
        ("roberta", 1, None),
    ],
)
def test_spyre_encoder_wrappers_offset_roberta_positions_once(
    wrapper_name, model_type, pad_token_id, architectures
):
    """HF gets RoBERTa positions offset by padding_idx + 1 exactly once, runner or upstream."""
    from types import SimpleNamespace

    from spyre_inference import transformers_encoder
    from spyre_inference.models.roberta import roberta_position_delta

    config = SimpleNamespace(architectures=architectures, pad_token_id=pad_token_id)
    runner_delta = roberta_position_delta(config)
    expected = torch.arange(5) + (pad_token_id + 1 if "roberta" in model_type else 0)
    got = _positions_reaching_hf(
        getattr(transformers_encoder, wrapper_name),
        model_type,
        pad_token_id,
        torch.arange(5) + runner_delta,
        architectures,
    )
    assert torch.equal(got, expected)


@pytest.mark.parametrize(("model_type", "shift"), [("xlm-roberta", 2), ("bert", 0)])
def test_upstream_legacy_mixin_shifts_roberta_positions_again(model_type, shift):
    """Control: without the Spyre override upstream adds padding_idx + 1 a second time."""
    from vllm.model_executor.models.transformers import TransformersEmbeddingModel

    pad_token_id = 1 if model_type == "xlm-roberta" else 0
    positions = torch.arange(5) + shift
    got = _positions_reaching_hf(TransformersEmbeddingModel, model_type, pad_token_id, positions)
    assert torch.equal(got, positions + shift)


def test_encoder_load_weights_patches_rope_per_backbone(monkeypatch):
    """The pooling/classifier classes share the decoder's RoPE replacement: a RoPE
    backbone must come out with a _SpyreRotaryEmbedding (llama, qwen2, mistral); an
    absolute-position backbone (bert) must keep HF's position path without error."""
    from transformers import BertConfig, BertModel, LlamaConfig, LlamaModel
    from transformers.models.llama import modeling_llama

    from spyre_inference import transformers_encoder
    from spyre_inference.transformers_backend import _SpyreRotaryEmbedding

    # Each _patch_rope wraps the modeling module's apply_rotary_pos_emb in place; restore
    # it at teardown like _patch_rope_on does, since the wrap is never lifted.
    monkeypatch.setattr(modeling_llama, "apply_rotary_pos_emb", modeling_llama.apply_rotary_pos_emb)

    # Stub only the upstream loader; the Spyre mixins' load_weights chain runs for real.
    monkeypatch.setattr(
        transformers_encoder.TransformersEmbeddingModel,
        "load_weights",
        lambda self, weights: set(),
    )

    # __new__ skips the heavy __init__; nn.Module's bookkeeping still has to exist.
    import torch.nn as nn

    def bare_instance():
        instance = transformers_encoder.SpyreTransformersEmbeddingModel.__new__(
            transformers_encoder.SpyreTransformersEmbeddingModel
        )
        nn.Module.__init__(instance)
        return instance

    llama_cfg = LlamaConfig(
        hidden_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        intermediate_size=64,
        vocab_size=100,
        head_dim=8,
        max_position_embeddings=64,
    )
    bert_cfg = BertConfig(
        hidden_size=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
        vocab_size=100,
        max_position_embeddings=64,
    )

    llama = bare_instance()
    llama.model = LlamaModel(llama_cfg)
    llama._max_position = 64
    llama.load_weights([])

    assert isinstance(llama.model.rotary_emb, _SpyreRotaryEmbedding)
    assert getattr(modeling_llama.apply_rotary_pos_emb, "_spyre_patched", False)

    bert = bare_instance()
    bert.model = BertModel(bert_cfg)
    bert._max_position = 64
    bert.load_weights([])  # must not raise: no rotary_emb to find

    assert not hasattr(bert.model, "rotary_emb")
    assert "rotary_emb" not in dict(bert.model.named_modules())
    # The encoder gather patch still runs on a ropeless backbone.
    assert bert.model.embeddings.forward.__name__ == "_patched_forward"

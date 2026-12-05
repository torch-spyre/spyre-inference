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

"""Qwen4's QSA attention layer on Spyre against transformers' fp32 ``Qwen4ExpTextAttention``.

The layer runs as serving runs it: the Spyre metadata builder installs the traced KV
write, the KV pages and the raw index-key sidecar come from the impl, and the forward is
compiled like a block graph.
"""

import glob
import json

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

pytestmark = pytest.mark.attention

BLOCK = 128
CHUNK = 512
WEIGHTS = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "q_norm.weight",
    "k_norm.weight",
    "indexer.index_qk_proj.weight",
    "indexer.q_layernorm.weight",
    "indexer.k_layernorm.weight",
)


@pytest.fixture()
def device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


def _reference(cfg, layer_idx, weights, hidden):
    """transformers' QSA attention in fp32 over each full sequence."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextAttention,
        Qwen4ExpTextRotaryEmbedding,
    )

    cfg._attn_implementation = "eager"
    attn = Qwen4ExpTextAttention(cfg, layer_idx).float().eval()
    attn.load_state_dict({n: w.float() for n, w in weights.items()})
    rope = Qwen4ExpTextRotaryEmbedding(cfg)
    out = {}
    with torch.no_grad():
        for key, h in hidden.items():
            t = h.shape[0]
            causal = torch.full((t, t), torch.finfo(torch.float32).min).triu(1)[None, None]
            out[key] = attn(h[None], rope(h[None], torch.arange(t)[None]), causal)[0][0]
    return out


def _spyre_layer(cfg, layer_idx, weights, device):
    """``SpyreQsaAttention`` with ``weights`` loaded and post-processed as vLLM loads them."""
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
    from vllm.utils.torch_utils import set_default_torch_dtype

    from spyre_inference.v1.attention.qsa import SpyreQsaAttention

    vllm_config = get_current_vllm_config()
    prefix = f"model.layers.{layer_idx}.self_attn"
    with set_default_torch_dtype(torch.float16):
        layer = SpyreQsaAttention(
            vllm_config=vllm_config, config=cfg, layer_id=layer_idx, prefix=prefix
        )
    qkv = torch.cat([weights[n] for n in ("q_proj.weight", "k_proj.weight", "v_proj.weight")])
    with torch.no_grad():
        for param, value in (
            (layer.qkv_proj.weight, qkv),
            (layer.o_proj.weight, weights["o_proj.weight"]),
            (layer.q_norm.weight, weights["q_norm.weight"]),
            (layer.k_norm.weight, weights["k_norm.weight"]),
            (layer.indexer.index_qk_proj.weight, weights["indexer.index_qk_proj.weight"]),
            (layer.indexer.q_layernorm.weight, weights["indexer.q_layernorm.weight"]),
            (layer.indexer.k_layernorm.weight, weights["indexer.k_layernorm.weight"]),
        ):
            param.data.copy_(value.to(param.dtype))
    for module in (layer.qkv_proj, layer.o_proj, layer.indexer.index_qk_proj):
        module.quant_method.process_weights_after_loading(module)
    finalize_model_weights(layer)
    for name, module in layer.named_children():
        if name != "attn":
            module.to(device)
    return layer, f"{prefix}.attn"


def _run_steps(layer, attn_name, hidden, schedule, device, num_pages=64):
    """Drive the layer through ``schedule`` (lists of ``(request, start, count)``); returns
    each request's output rows in the order the schedule produced them."""
    from vllm.config import get_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.v1.attention.backend import CommonAttentionMetadata

    from spyre_inference.custom_ops.utils import convert
    from spyre_inference.v1.attention.backends.spyre_attn import (
        SpyreAttentionMetadataBuilder,
        allocate_staging_buffers,
    )

    vllm_config = get_current_vllm_config()
    impl = layer.attn.impl
    spec = layer.attn.get_kv_cache_spec(vllm_config)
    layer.attn.kv_cache = impl.allocate_pages(num_pages, spec, device)
    impl.allocate_extra_pages(num_pages, spec, device)
    builder = SpyreAttentionMetadataBuilder(spec, [attn_name], vllm_config, torch.device("cpu"))
    allocate_staging_buffers(vllm_config.compilation_config.static_forward_context, device)
    forward = torch.compile(layer.forward, dynamic=False)

    first_page, tables = 1, {}
    for request, rows in hidden.items():
        pages = -(-rows.shape[0] // BLOCK)
        tables[request] = list(range(first_page, first_page + pages))
        first_page += pages
    assert first_page <= num_pages
    width = max(len(t) for t in tables.values())
    outputs = {request: [] for request in hidden}
    for step in schedule:
        step = sorted(step, key=lambda s: s[2] != 1)  # decodes first, as scheduled
        total = sum(c for *_, c in step)
        padded = max(32, 1 << (total - 1).bit_length())
        x = torch.zeros(padded, next(iter(hidden.values())).shape[1])
        x[:total] = torch.cat([hidden[r][s : s + c] for r, s, c in step])
        positions = torch.zeros(padded, dtype=torch.int64)
        positions[:total] = torch.cat([torch.arange(s, s + c) for _, s, c in step])
        slots = torch.full((padded,), -1, dtype=torch.int64)
        slots[:total] = torch.tensor(
            [tables[r][t // BLOCK] * BLOCK + t % BLOCK for r, s, c in step for t in range(s, s + c)]
        )
        query_lens = [c for *_, c in step]
        query_start = torch.tensor(
            [0, *torch.tensor(query_lens).cumsum(0).tolist()], dtype=torch.int32
        )
        seq_lens = torch.tensor([s + c for _, s, c in step], dtype=torch.int32)
        block_table = torch.zeros(len(step), width, dtype=torch.int32)
        for i, (r, *_) in enumerate(step):
            block_table[i, : len(tables[r])] = torch.tensor(tables[r])
        metadata = builder.build(
            0,
            CommonAttentionMetadata(
                query_start_loc=query_start,
                query_start_loc_cpu=query_start,
                seq_lens=seq_lens,
                num_reqs=len(step),
                num_actual_tokens=total,
                max_query_len=max(query_lens),
                max_seq_len=int(seq_lens.max()),
                block_table_tensor=block_table,
                slot_mapping=slots[:total],
                causal=True,
                is_prefilling=torch.tensor([c > 1 for *_, c in step]),
            ),
        )
        builder.publish_slot_mapping(slots)
        with (
            set_forward_context(
                {attn_name: metadata}, vllm_config, num_tokens=padded, slot_mapping={}
            ),
            torch.inference_mode(),
        ):
            out = (
                forward(convert(positions, device=device), convert(x.half(), device=device))
                .cpu()
                .float()
            )
        offset = 0
        for request, _, count in step:
            outputs[request].append(out[offset : offset + count])
            offset += count
    return {request: torch.cat(rows) for request, rows in outputs.items()}


def _schedule(len_a: int, len_b: int, decodes: int):
    """A chunked past the budget, its last chunk with all of B, then decodes of both."""
    steps, done = [], 0
    while len_a - done > CHUNK:
        steps.append([("A", done, CHUNK)])
        done += CHUNK
    steps.append([("A", done, len_a - done), ("B", 0, len_b)])
    steps += [[("A", len_a + i, 1), ("B", len_b + i, 1)] for i in range(decodes)]
    return steps


def _assert_matches(got, want, rtol):
    for request in want:
        err = ((got[request] - want[request]).norm() / want[request].norm()).item()
        assert err < rtol, f"request {request}: relative error {err:.3e}"


def _cutoff_gaps(cfg, weights, hidden):
    """Per row of ``hidden``, how many fp16 ulps separate its k-th and (k+1)-th group
    scores in transformers' indexer; inf while every complete group is kept."""
    import math

    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    heads, dim, ratio = cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio
    topk = cfg.indexer_budget // ratio
    t = hidden.shape[0]
    qk = hidden.float() @ weights["indexer.index_qk_proj.weight"].float().t()
    q, k = qk[:, : heads * dim].view(t, heads, dim), qk[:, heads * dim :]

    def norm(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * (1 + w.float())

    cos, sin = Qwen4ExpTextRotaryEmbedding(cfg)(hidden[None], torch.arange(t)[None])
    q = norm(q, weights["indexer.q_layernorm.weight"])
    q = apply_rotary_pos_emb(q[None], cos=cos, sin=sin, unsqueeze_dim=2)[0]
    gaps = torch.full((t,), float("inf"))
    for p in range(t):
        n = (p + 1) // ratio
        if n <= topk:
            continue
        starts = torch.arange(n) * ratio
        keys = norm(
            k[: n * ratio].view(n, ratio, dim).mean(1), weights["indexer.k_layernorm.weight"]
        )
        keys = apply_rotary_pos_emb(keys[:, None], cos=cos[0, starts], sin=sin[0, starts])[:, 0]
        top = (torch.relu(q[p] @ keys.t()).sum(0) / math.sqrt(dim)).sort(descending=True).values
        # An exact tie, at 0 when relu clips every head, is no gap at all.
        ulp = max(top[topk - 1].abs().item(), 1.0) * 2**-10
        gaps[p] = (top[topk - 1] - top[topk]) / ulp
    return gaps


@pytest.fixture()
def long_context(default_vllm_config):
    """Contexts past the budget, in the fp16 the Spyre platform runs."""
    from vllm.config import get_current_vllm_config

    vllm_config = get_current_vllm_config()
    vllm_config.model_config.dtype = torch.float16
    vllm_config.model_config.max_model_len = 8192
    vllm_config.cache_config.block_size = BLOCK
    return vllm_config


def test_qsa_layer_matches_transformers(long_context, tp_group, device):
    """Random weights, a 256-token budget: past it the layer attends to what transformers'
    indexer selects, through chunked prefill, a mixed step and decodes."""
    from transformers import Qwen4ExpTextConfig

    cfg = Qwen4ExpTextConfig(
        hidden_size=512,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        rms_norm_eps=1e-6,
        max_position_embeddings=8192,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25},
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=256,
        indexer_compress_ratio=4,
    )
    torch.manual_seed(0)
    hf = {}
    for name in WEIGHTS:
        rows, *cols = {
            "q_proj.weight": (16 * 2 * 256, 512),
            "k_proj.weight": (2 * 256, 512),
            "v_proj.weight": (2 * 256, 512),
            "o_proj.weight": (512, 16 * 256),
            "indexer.index_qk_proj.weight": (5 * 128, 512),
            "q_norm.weight": (256,),
            "k_norm.weight": (256,),
            "indexer.q_layernorm.weight": (128,),
            "indexer.k_layernorm.weight": (128,),
        }[name]
        hf[name] = torch.randn(rows, *cols) * (cols[0] ** -0.5 if cols else 0.1)
    hidden = {"A": torch.randn(700 + 2, 512), "B": torch.randn(120 + 2, 512)}
    want = _reference(cfg, 0, hf, hidden)
    layer, name = _spyre_layer(cfg, 0, hf, device)
    got = _run_steps(layer, name, hidden, _schedule(700, 120, 2), device)

    # Random scores put many rows' k-th and (k+1)-th groups within the device's fp16 score
    # error (pooling, norm, RoPE and dots: up to ~13 ulps of the k-th score), where its
    # selection may swap them, and keeps every tie at the cut-off: only rows whose
    # selection that error cannot flip are compared.
    gaps = _cutoff_gaps(cfg, hf, hidden["A"])
    past = gaps.isfinite()
    decided = gaps >= 16
    assert decided.sum() >= 100, f"{int(decided.sum())} decided rows cannot test the selection"
    _assert_matches({"B": got["B"]}, {"B": want["B"]}, 2e-2)
    err = (got["A"] - want["A"]).norm(dim=-1) / want["A"].norm(dim=-1)
    assert err[~past].max() < 2e-2, f"dense rows: worst {err[~past].max():.3e}"
    assert err[decided].max() < 2e-2, f"selected rows: worst {err[decided].max():.3e}"


def _load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _qwen4_snapshot() -> str | None:
    snaps = glob.glob("/models/huggingface_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/")
    if not snaps:
        return None
    index = _load_json(snaps[0] + "model.safetensors.index.json")["weight_map"]
    needed = {index[f"model.language_model.layers.3.self_attn.{n}"] for n in WEIGHTS}
    needed.add(index["model.language_model.embed_tokens.weight"])
    return snaps[0] if all(glob.glob(snaps[0] + f) for f in needed) else None


@pytest.mark.skipif(_qwen4_snapshot() is None, reason="Qwen4-35B-A3B attention shards not cached")
def test_qsa_layer_matches_transformers_on_qwen4_weights(long_context, tp_group, device):
    """Qwen4-35B-A3B layer 3's real weights, past its 2048-token budget, where its
    selection moves the output ~5% from dense attention."""
    from safetensors import safe_open
    from transformers import Qwen4ExpTextConfig

    snap = _qwen4_snapshot()
    text = _load_json(snap + "config.json")["text_config"]
    cfg = Qwen4ExpTextConfig(**{k: v for k, v in text.items() if k != "model_type"})
    index = _load_json(snap + "model.safetensors.index.json")["weight_map"]

    def tensor(name):
        with safe_open(snap + index[name], "pt") as f:
            return f.get_tensor(name)

    weights = {n: tensor(f"model.language_model.layers.3.self_attn.{n}") for n in WEIGHTS}
    embed = tensor("model.language_model.embed_tokens.weight")
    gen = torch.Generator().manual_seed(0)
    hidden = {}
    # Layer 3 mixes hyper-connection streams into its input; normalized embeddings of
    # random tokens stand in for that mix.
    for request, n in (("A", 2200 + 2), ("B", 300 + 2)):
        e = embed[torch.randint(0, 50000, (n,), generator=gen)].float()
        hidden[request] = e * torch.rsqrt(e.pow(2).mean(-1, keepdim=True) + 1e-6)
    want = _reference(cfg, 3, weights, hidden)
    layer, name = _spyre_layer(cfg, 3, weights, device)
    _assert_matches(_run_steps(layer, name, hidden, _schedule(2200, 300, 2), device), want, 2e-2)


def test_qwen4_architectures_build_the_spyre_qsa_layer():
    """Both Qwen4 architectures resolve to the Spyre adapters, and the adapter swaps the
    QSA class only while upstream builds the model."""
    from vllm.models.qwen4_exp.nvidia import model as qwen4_model

    from spyre_inference.models import spyre_models
    from spyre_inference.models.qwen4 import spyre_qsa_layers
    from spyre_inference.v1.attention.qsa import SpyreQsaAttention

    models = spyre_models()
    assert models["Qwen4ExpForConditionalGeneration"].endswith(
        "qwen4:SpyreQwen4ExpForConditionalGeneration"
    )
    assert models["Qwen4ExpForCausalLM"].endswith("qwen4:SpyreQwen4ExpForCausalLM")
    upstream = qwen4_model.Qwen4ExpQSAAttention
    with spyre_qsa_layers():
        assert qwen4_model.Qwen4ExpQSAAttention is SpyreQsaAttention
    assert qwen4_model.Qwen4ExpQSAAttention is upstream

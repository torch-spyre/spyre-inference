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

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig
from vllm.v1.worker.utils import AttentionGroup

from spyre_inference.models.gemma4 import SpyreGemma4ForCausalLM
from spyre_inference.models.gemma4_mm import SpyreGemma4ForConditionalGeneration
from spyre_inference.models.qwen3_dflash import SpyreDFlashQwen3Model
from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionBackend
from spyre_inference.v1.worker.kv_cache_setup import split_attn_groups_by_window


def _config(method: str | None = "dflash", manager_disabled: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        speculative_config=(None if method is None else SimpleNamespace(method=method)),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=manager_disabled),
        model_config=SimpleNamespace(max_model_len=4096),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )


def _layer(
    window: int | None,
    is_draft: bool = False,
    block_size: int = 128,
    **shape,
) -> KVCacheLayerConfig:
    spec = AttentionSpec(block_size=block_size, dtype=torch.float16, **shape)
    if window is None:
        return KVCacheLayerConfig(FullAttentionManager.config(), spec, is_draft=is_draft)
    return KVCacheLayerConfig(
        SlidingWindowManager.config(sliding_window=window), spec, is_draft=is_draft
    )


@pytest.mark.parametrize("draft_window", [1024, 2048])
def test_gemma4_draft_kv_group_preserves_head_shapes(draft_window):
    """vLLM's grouping gives gemma-4 DFlash one full-allocation group, head shapes kept."""
    config = _config()
    layer_configs = {
        "target.sliding": _layer(1024, num_kv_heads=8, head_size=256),
        "target.full": _layer(None, num_kv_heads=2, head_size=512),
        "draft.sliding": _layer(draft_window, is_draft=True, num_kv_heads=8, head_size=128),
        "draft.full": _layer(None, is_draft=True, num_kv_heads=8, head_size=128),
    }
    original = dict(layer_configs)
    (group,) = get_kv_cache_groups(config, dict(layer_configs))
    assert group.manager_cls is FullAttentionManager
    assert set(group.layer_names) == set(original)
    for name, spec in group.kv_cache_specs.items():
        before = original[name].spec
        assert (spec.num_kv_heads, spec.head_size) == (before.num_kv_heads, before.head_size)


@pytest.mark.parametrize("model_cls", [SpyreGemma4ForCausalLM, SpyreGemma4ForConditionalGeneration])
def test_gemma4_dflash_forces_one_full_allocation_group_with_hma_on(model_cls):
    """Model-declared grouping overrides upstream's multi-group HMA plan for dflash."""
    config = _config(manager_disabled=False)
    layer_configs = {
        "target.sliding": _layer(1024, num_kv_heads=8, head_size=256),
        "target.full": _layer(None, num_kv_heads=2, head_size=512),
        "draft.sliding": _layer(2048, is_draft=True, num_kv_heads=8, head_size=128),
        "draft.full": _layer(None, is_draft=True, num_kv_heads=8, head_size=128),
    }
    (group,) = model_cls.get_kv_cache_groups(config, dict(layer_configs))
    assert group.manager_cls is FullAttentionManager
    assert set(group.layer_names) == set(layer_configs)


def test_gemma4_dflash_backstop_rejects_non_uniform_full_block_sizes():
    config = _config(manager_disabled=False)
    layer_configs = {
        "target.sliding": _layer(1024, block_size=128, num_kv_heads=8, head_size=256),
        "target.full.a": _layer(None, block_size=128, num_kv_heads=2, head_size=512),
        "target.full.b": _layer(None, block_size=256, num_kv_heads=2, head_size=512),
    }
    with pytest.raises(ValueError, match="one full-allocation KV cache group"):
        SpyreGemma4ForCausalLM.get_kv_cache_groups(config, dict(layer_configs))


def test_gemma4_non_dflash_defers_to_upstream_grouping():
    config = _config(method=None, manager_disabled=True)
    layer_configs = {
        "target.sliding": _layer(1024, num_kv_heads=8, head_size=256),
        "target.full": _layer(None, num_kv_heads=2, head_size=512),
    }
    (group,) = SpyreGemma4ForCausalLM.get_kv_cache_groups(config, dict(layer_configs))
    assert group.manager_cls is FullAttentionManager
    assert set(group.layer_names) == set(layer_configs)


def test_qwen3_mixed_draft_groups_preserve_target_full_attention():
    config = _config()
    common = dict(num_kv_heads=8, head_size=128)
    windows = {"target.full": None, "draft.sliding": 2048, "draft.full": None}
    layer_configs = {
        name: _layer(window, is_draft=name.startswith("draft."), **common)
        for name, window in windows.items()
    }
    (group,) = get_kv_cache_groups(config, dict(layer_configs))
    assert group.manager_cls is FullAttentionManager
    (spec,) = set(group.kv_cache_specs.values())
    layers = {name: SimpleNamespace(sliding_window=window) for name, window in windows.items()}
    # The target runner sees all layers; the proposer rebuilds only the draft groups.
    for names in (list(windows), [name for name in windows if name.startswith("draft.")]):
        attn_groups = [[AttentionGroup(SpyreAttentionBackend, names, spec, 0)]]
        assert split_attn_groups_by_window(attn_groups, layers) == attn_groups[0]
        assert len(attn_groups[0]) == 2
        for split in attn_groups[0]:
            assert split.kv_cache_group_id == 0
            assert split.kv_cache_spec is spec
            assert len({layers[name].sliding_window for name in split.layer_names}) == 1


@pytest.mark.parametrize("rows", [1, 16, 64])
def test_context_projection_packs_live_transposed_weights_without_query_columns(monkeypatch, rows):
    torch.manual_seed(93)
    attentions, references = [], []
    for _ in range(2):
        query = torch.randn(256, 192)
        key, value = torch.randn(2, 128, 192)
        attention = torch.nn.Module()
        attention.qkv_proj = torch.nn.Module()
        attention.qkv_proj.weight = torch.nn.Parameter(
            torch.cat((query, key, value)).t().contiguous()
        )
        attention.q_size, attention.kv_size = 256, 128
        attention.num_kv_heads, attention.head_dim = 2, 64
        attention.k_norm = torch.nn.Identity()
        attention.rotary_emb = lambda positions, query, key: (query, key)
        attentions.append(attention)
        references.append((key, value))
    model = SimpleNamespace(
        layers=[SimpleNamespace(self_attn=attention) for attention in attentions],
        hidden_norm=torch.nn.Identity(),
    )
    monkeypatch.setattr(torch, "compile", lambda function, **kwargs: function)
    SpyreDFlashQwen3Model.prepare_for_spyre(model)
    context = torch.randn(rows, 192)
    for attention, reference in zip(attentions, references):
        assert attention._context_kv_weight_t.shape == (192, 256)
        assert attention._context_kv_weight_t.is_contiguous()
        assert "_context_kv_weight_t" not in attention.state_dict()
        actual = model._context_project(attention, context, torch.arange(rows))
        for result, weight in zip(actual, reference):
            expected = torch.nn.functional.linear(context, weight).view(rows, 2, 64)
            torch.testing.assert_close(result, expected)

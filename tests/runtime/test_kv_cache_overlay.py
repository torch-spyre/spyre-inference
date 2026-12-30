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

"""allocate_spyre_kv_caches follows upstream's KVCacheTensor placement: layer l of every
cache group shares one K/V pair, which each layer views in its own page shape.

Card-free: upstream's real grouping and placement run on CPU, and the impl's
allocate_pages / view_pages are stubbed to record what they were asked for."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups_from_builder
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec

from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionImpl
from spyre_inference.v1.worker import kv_cache_setup
from spyre_inference.v1.worker.spyre.worker import _kv_block_layout

MiB = 1 << 20


def _single_full_attention_config(num_blocks: int = 10):
    """One full-attention layer, as upstream places it for a KV-sharing model's target."""
    layer_configs = {
        "layers.0.attn": FullAttentionManager.layer_config(
            AttentionSpec(block_size=128, num_kv_heads=2, head_size=64, dtype=torch.float16)
        )
    }
    return _kv_cache_config(_config(hybrid=False), layer_configs, num_blocks)


def _gemma4_26b() -> dict:
    """gemma-4-26B-A4B: 30 layers, every sixth global, as vLLM configures them at TP=1."""
    layer_configs = {}
    for i in range(30):
        if i % 6 == 5:
            config = FullAttentionManager.layer_config(
                AttentionSpec(block_size=128, num_kv_heads=2, head_size=512, dtype=torch.float16)
            )
        else:
            config = SlidingWindowManager.layer_config(
                AttentionSpec(block_size=128, num_kv_heads=8, head_size=256, dtype=torch.float16),
                sliding_window=1024,
            )
        layer_configs[f"layers.{i}.attn"] = config
    return layer_configs


def _config(hybrid: bool = True) -> VllmConfig:
    vllm_config = VllmConfig()
    vllm_config.model_config = SimpleNamespace(
        max_model_len=4096, multimodal_config=None, supports_kv_cache_grouping=False
    )
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    vllm_config.cache_config.block_size = 128
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = not hybrid
    return vllm_config


def _kv_cache_config(vllm_config: VllmConfig, specs: dict, num_blocks: int):
    builder = get_kv_cache_config_builder(vllm_config)
    groups = get_kv_cache_groups_from_builder(builder, vllm_config, specs)
    return builder.get_kv_cache_config_from_groups(vllm_config, groups, num_blocks)


@pytest.fixture
def recorded(monkeypatch):
    calls = []

    def allocate_pages(cls, num_pages, spec, device):
        pages = (object(), object())
        calls.append(("allocate", num_pages, spec, pages))
        return pages

    def view_pages(cls, base, num_pages, spec):
        pages = (object(), object())
        calls.append(("view", num_pages, spec, base))
        return pages

    monkeypatch.setattr(SpyreAttentionImpl, "allocate_pages", classmethod(allocate_pages))
    monkeypatch.setattr(SpyreAttentionImpl, "view_pages", classmethod(view_pages))
    return calls


def test_gemma4_keeps_upstreams_groups_and_block_sizes():
    """Upstream grows the global group's blocks to 256 tokens so every page is 1 MiB."""
    config = _kv_cache_config(_config(), _gemma4_26b(), num_blocks=100)

    sizes = sorted(g.block_size for g in config.kv_cache_groups)
    assert sizes == [128] * 5 + [256]
    assert {
        s.page_size_bytes for g in config.kv_cache_groups for s in g.kv_cache_specs.values()
    } == {1 * MiB}


def test_gemma4_layers_of_one_slot_share_one_allocation(recorded):
    """Five slots, one K/V pair each; the global layer views it as 128-token pages."""
    num_blocks = 100
    config = _kv_cache_config(_config(), _gemma4_26b(), num_blocks)
    global_group = next(i for i, g in enumerate(config.kv_cache_groups) if g.block_size == 256)
    kernel_block_sizes = [128] * len(config.kv_cache_groups)

    kv_caches = kv_cache_setup.allocate_spyre_kv_caches(
        config, {}, {}, torch.device("cpu"), kernel_block_sizes
    )

    allocations = [c for c in recorded if c[0] == "allocate"]
    views = [c for c in recorded if c[0] == "view"]
    assert len(allocations) == 5
    assert len(views) == 25
    assert len({id(kv_caches[name]) for name in kv_caches}) == 30
    bases = {id(c[3]) for c in allocations}
    assert {id(c[3]) for c in views} == bases
    for kind, num_pages, spec, _ in recorded:
        assert spec.block_size == 128
        if spec.head_size == 512:
            assert (kind, num_pages, spec.num_kv_heads) == ("view", 2 * num_blocks, 2)
        else:
            assert (num_pages, spec.num_kv_heads) == (num_blocks, 8)
    global_layers = [n for n, c in _gemma4_26b().items() if c.manager_cls is FullAttentionManager]
    assert sorted(config.kv_cache_groups[global_group].layer_names) == sorted(global_layers)


def test_without_the_hybrid_manager_every_layer_gets_its_own_pages(recorded):
    """One group: no layer overlays another, so nothing is viewed, as on main."""
    config = _kv_cache_config(_config(hybrid=False), _gemma4_26b(), num_blocks=50)

    kv_cache_setup.allocate_spyre_kv_caches(config, {}, {}, torch.device("cpu"))

    assert [c[0] for c in recorded] == ["allocate"] * 30
    by_head = {c[2].head_size: c[2] for c in recorded}
    assert by_head[256].num_kv_heads == 8 and by_head[512].num_kv_heads == 2


def test_a_kv_sharing_layer_aliases_its_targets_pages(recorded):
    """Gemma-4 E2B/E4B: upstream drops KV-sharing layers from its layer configs, so they
    never reach the KVCacheTensors and are absent from the allocated pages. The
    `shared_layers` loop is the only thing that gives such a layer pages to bind."""
    config = _single_full_attention_config()

    kv_caches = kv_cache_setup.allocate_spyre_kv_caches(
        config, {}, {"layers.1.attn": "layers.0.attn"}, torch.device("cpu")
    )

    assert [c[0] for c in recorded] == ["allocate"], (
        "the sharing layer must not get its own pages"
    )
    assert kv_caches["layers.1.attn"] is kv_caches["layers.0.attn"]


def test_a_kv_sharing_target_outside_the_config_fails_loudly(recorded):
    """A shared_layers entry whose target allocates no pages must not leave the sharing
    layer silently uncached; it fails as a KeyError naming the target."""
    config = _single_full_attention_config()

    with pytest.raises(KeyError, match="layers.9.attn"):
        kv_cache_setup.allocate_spyre_kv_caches(
            config, {}, {"layers.1.attn": "layers.9.attn"}, torch.device("cpu")
        )


def test_two_layers_of_one_group_at_one_offset_are_rejected(recorded):
    """Only layers of different groups may share bytes; two of one group would overwrite
    each other's KV."""
    config = _kv_cache_config(_config(hybrid=False), _gemma4_26b(), num_blocks=50)
    first, second = config.kv_cache_tensors
    second.offset = first.offset

    with pytest.raises(RuntimeError, match="KV cache group 0 already holds"):
        kv_cache_setup.allocate_spyre_kv_caches(config, {}, {}, torch.device("cpu"))


def test_sizing_counts_one_k_v_pair_per_slot():
    """Upstream's bytes per block: five 1 MiB pages, as five K and five V tensors."""
    layout = _kv_block_layout(_config(), _gemma4_26b())

    assert layout is not None
    pool_bytes, tensor_bytes, _ = layout
    assert pool_bytes == 5 * MiB
    assert sorted(tensor_bytes) == [MiB // 2] * 10


def test_a_block_outer_kv_cache_layout_is_rejected_at_startup(monkeypatch):
    """The allocator reads a KVCacheTensor's block stride as one layer's page, so only a
    layer-outer layout resolves; a block-outer one would pack a block's layers together."""
    from vllm.v1.attention.backends.utils import (
        get_supported_kv_cache_layouts,
        resolve_kv_cache_layout,
    )

    from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionBackend

    supported = [
        [layout.name for layout in get_supported_kv_cache_layouts([SpyreAttentionBackend])]
    ]
    assert resolve_kv_cache_layout(VllmConfig(), supported).name == "LBNHC"

    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "BLHNC")
    with pytest.raises(ValueError, match="VLLM_KV_CACHE_LAYOUT=BLHNC"):
        resolve_kv_cache_layout(VllmConfig(), supported)

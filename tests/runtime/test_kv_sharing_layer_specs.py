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

"""Device-free tests for remapping KV-sharing layers onto their targets' specs.

A KV-sharing layer reads the target's pages, so it has to be looked up under the
target's spec; allocate_spyre_kv_caches already places it on those pages, and the
attention impl decodes them through the group's UniformTypeKVCacheSpecs dict. A
sharing layer left under its own spec would read the target's pages with the
wrong page geometry. Groups carrying a plain per-group spec hold no per-layer
dict, so they have to pass through untouched. No card needed; everything here
runs on CPU.
"""

from __future__ import annotations

import torch
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    UniformTypeKVCacheSpecs,
)

from spyre_inference.v1.worker.kv_cache_setup import with_kv_sharing_layer_specs

_SHAPE = dict(block_size=64, num_kv_heads=1, head_size=256, dtype=torch.float16)
_TARGET = "model.layers.5.self_attn.attn"
_BYSTANDER = "model.layers.6.self_attn.attn"
_SHARED = "model.layers.26.self_attn.attn"


def _spec(window: int | None) -> FullAttentionSpec:
    return FullAttentionSpec(sliding_window=window, **_SHAPE)


def _uniform_group(specs: dict[str, FullAttentionSpec]) -> KVCacheGroupSpec:
    return KVCacheGroupSpec(
        layer_names=list(specs),
        kv_cache_spec=UniformTypeKVCacheSpecs(block_size=64, kv_cache_specs=specs),
    )


def _config(groups: list[KVCacheGroupSpec]) -> KVCacheConfig:
    return KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=groups)


def test_empty_shared_layers_returns_the_same_config() -> None:
    """Nothing to remap means the fast path hands the config straight back."""
    config = _config([_uniform_group({_TARGET: _spec(1024), _SHARED: _spec(512)})])

    assert with_kv_sharing_layer_specs(config, {}) is config


def test_sharing_layer_is_mapped_to_the_targets_spec() -> None:
    """The sharing layer's entry becomes the target's spec object, everyone else's is kept."""
    target, bystander, shared = _spec(1024), _spec(512), _spec(512)
    config = _config(
        [_uniform_group({_TARGET: target, _BYSTANDER: bystander, _SHARED: shared})]
    )

    result = with_kv_sharing_layer_specs(config, {_SHARED: _TARGET})

    specs = result.kv_cache_groups[0].kv_cache_spec.kv_cache_specs
    assert specs[_SHARED] is target
    assert specs[_TARGET] is target
    assert specs[_BYSTANDER] is bystander
    # The group's layers and the rest of the group survive the rewrite.
    assert result.kv_cache_groups[0].layer_names == [_TARGET, _BYSTANDER, _SHARED]
    assert result.num_blocks == config.num_blocks


def test_sharing_layer_missing_from_the_uniform_specs_is_added() -> None:
    """A sharing layer with no entry of its own gets the target's spec under its name."""
    target = _spec(1024)
    config = _config([_uniform_group({_TARGET: target})])

    result = with_kv_sharing_layer_specs(config, {_SHARED: _TARGET})

    specs = result.kv_cache_groups[0].kv_cache_spec.kv_cache_specs
    assert specs[_SHARED] is target


def test_target_outside_the_group_leaves_the_entries_alone() -> None:
    """An unknown target is not invented, and no other layer is disturbed."""
    bystander = _spec(512)
    config = _config([_uniform_group({_BYSTANDER: bystander})])

    result = with_kv_sharing_layer_specs(config, {_SHARED: _TARGET})

    specs = result.kv_cache_groups[0].kv_cache_spec.kv_cache_specs
    assert specs == {_BYSTANDER: bystander}
    assert _SHARED not in specs


def test_non_uniform_groups_pass_through_untouched() -> None:
    """A plain per-group spec holds no per-layer dict, so the group object survives."""
    plain = KVCacheGroupSpec(layer_names=[_TARGET], kv_cache_spec=_spec(1024))
    config = _config([plain])

    result = with_kv_sharing_layer_specs(config, {_SHARED: _TARGET})

    assert result is not config
    assert result.kv_cache_groups[0] is plain


def test_rewrite_is_per_group() -> None:
    """Only groups whose dicts hold the target change entries; others keep their specs."""
    target, shared = _spec(1024), _spec(512)
    hybrid = _uniform_group({_TARGET: target, _SHARED: shared})
    unrelated = _uniform_group({_BYSTANDER: _spec(512)})
    config = _config([hybrid, unrelated])

    result = with_kv_sharing_layer_specs(config, {_SHARED: _TARGET})

    first, second = result.kv_cache_groups
    assert first.kv_cache_spec.kv_cache_specs[_SHARED] is target
    assert second.kv_cache_spec.kv_cache_specs == unrelated.kv_cache_spec.kv_cache_specs
    assert second.kv_cache_spec.kv_cache_specs[_BYSTANDER] is unrelated.kv_cache_spec.kv_cache_specs[
        _BYSTANDER
    ]


def test_caller_config_is_not_mutated() -> None:
    """The rewrite copies the config and the spec dicts; the caller's objects survive."""
    target, shared = _spec(1024), _spec(512)
    group = _uniform_group({_TARGET: target, _SHARED: shared})
    config = _config([group])

    result = with_kv_sharing_layer_specs(config, {_SHARED: _TARGET})

    assert result is not config
    assert result.kv_cache_groups is not config.kv_cache_groups
    assert config.kv_cache_groups[0] is group
    assert group.kv_cache_spec.kv_cache_specs[_SHARED] is shared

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

"""Head / MLP padding passes tell streaming loaders which tensors need the host.

The pad transforms assume full, unsharded, host-resident tensors. SpyreModelLoader
reads any tensor matching ``host_tensor_predicates`` through its host handle, so
these tests pin (a) that the installers register the predicates and (b) that each
predicate covers the names its ``_pad_weight`` rewrites, so the two cannot drift apart.
"""

from types import SimpleNamespace

import pytest
import torch

from spyre_inference.custom_ops import head_pad, mlp_pad
from spyre_inference.model_loader import _is_host_loaded

# Head padding: 4 query heads, 2 kv heads, head_dim 16 -> 64, hidden size 32.
_N_HEADS, _N_KV, _ORIG, _PADDED, _HIDDEN = 4, 2, 16, 64, 32

_HEAD_PADDED = {
    "m.self_attn.q_proj.weight": (_N_HEADS * _ORIG, _HIDDEN),
    "m.self_attn.q_proj.bias": (_N_HEADS * _ORIG,),
    "m.self_attn.k_proj.weight": (_N_KV * _ORIG, _HIDDEN),
    "m.self_attn.k_proj.bias": (_N_KV * _ORIG,),
    "m.self_attn.v_proj.weight": (_N_KV * _ORIG, _HIDDEN),
    "m.self_attn.v_proj.bias": (_N_KV * _ORIG,),
    "m.self_attn.qkv_proj.weight": ((_N_HEADS + 2 * _N_KV) * _ORIG, _HIDDEN),
    "m.self_attn.qkv_proj.bias": ((_N_HEADS + 2 * _N_KV) * _ORIG,),
    "m.self_attn.o_proj.weight": (_HIDDEN, _N_HEADS * _ORIG),
    "m.self_attn.q_norm.weight": (_ORIG,),
    "m.self_attn.k_norm.weight": (_ORIG,),
    "m.attention.self.query.weight": (_N_HEADS * _ORIG, _HIDDEN),
    "m.attention.self.key.weight": (_N_KV * _ORIG, _HIDDEN),
    "m.attention.self.value.bias": (_N_KV * _ORIG,),
    "m.attention.output.dense.weight": (_HIDDEN, _N_HEADS * _ORIG),
}
_HEAD_UNTOUCHED = {
    "m.embed_tokens.weight": (100, _HIDDEN),
    "m.input_layernorm.weight": (_HIDDEN,),
    "m.mlp.down_proj.weight": (_HIDDEN, 96),
    "m.mlp.gate_up_proj.weight": (192, _HIDDEN),
}

# MLP padding: intermediate_size 96 -> 128, hidden size 32.
_M_ORIG, _M_PADDED = 96, 128

_MLP_PADDED = {
    "m.mlp.gate_proj.weight": (_M_ORIG, _HIDDEN),
    "m.mlp.gate_proj.bias": (_M_ORIG,),
    "m.mlp.up_proj.weight": (_M_ORIG, _HIDDEN),
    "m.mlp.up_proj.bias": (_M_ORIG,),
    "m.mlp.gate_up_proj.weight": (2 * _M_ORIG, _HIDDEN),
    "m.mlp.gate_up_proj.bias": (2 * _M_ORIG,),
    "m.mlp.down_proj.weight": (_HIDDEN, _M_ORIG),
}
_MLP_UNTOUCHED = {
    "m.embed_tokens.weight": (100, _HIDDEN),
    "m.self_attn.q_proj.weight": (64, _HIDDEN),
    "m.mlp.down_proj.bias": (_HIDDEN,),
}


def _head_pad(name: str, w: torch.Tensor) -> torch.Tensor:
    return head_pad._pad_weight(name, w, _N_HEADS, _N_KV, _ORIG, _PADDED)


def _mlp_pad(name: str, w: torch.Tensor) -> torch.Tensor:
    return mlp_pad._pad_weight(name, w, _M_ORIG, _M_PADDED)


@pytest.mark.parametrize("name", sorted(_HEAD_PADDED))
def test_head_pad_predicate_covers_every_padded_name(name):
    w = torch.zeros(_HEAD_PADDED[name])
    assert _head_pad(name, w).shape != w.shape, f"{name}: _pad_weight no longer pads it"
    assert head_pad.pads_weight(name), f"{name}: pads_weight misses a padded tensor"


@pytest.mark.parametrize("name", sorted(_HEAD_UNTOUCHED))
def test_head_pad_predicate_skips_untouched_names(name):
    w = torch.zeros(_HEAD_UNTOUCHED[name])
    assert _head_pad(name, w).shape == w.shape
    assert not head_pad.pads_weight(name)


@pytest.mark.parametrize("name", sorted(_MLP_PADDED))
def test_mlp_pad_predicate_covers_every_padded_name(name):
    w = torch.zeros(_MLP_PADDED[name])
    assert _mlp_pad(name, w).shape != w.shape, f"{name}: _pad_weight no longer pads it"
    assert mlp_pad.pads_weight(name), f"{name}: pads_weight misses a padded tensor"


@pytest.mark.parametrize("name", sorted(_MLP_UNTOUCHED))
def test_mlp_pad_predicate_skips_untouched_names(name):
    w = torch.zeros(_MLP_UNTOUCHED[name])
    assert _mlp_pad(name, w).shape == w.shape
    assert not mlp_pad.pads_weight(name)


def test_pads_weight_respects_text_prefix():
    """On a composite model only the language backbone's tensors are padded."""
    prefix = "language_model."
    assert head_pad.pads_weight("language_model.model.layers.0.self_attn.q_proj.weight", prefix)
    assert not head_pad.pads_weight("vision_tower.layers.0.attention.q_proj.weight", prefix)
    assert mlp_pad.pads_weight("language_model.model.layers.0.mlp.down_proj.weight", prefix)
    assert not mlp_pad.pads_weight("vision_tower.layers.0.mlp.down_proj.weight", prefix)


class _FakeLoader:
    def get_all_weights(self, model_config, model):
        return iter(())


def _hf_config():
    return SimpleNamespace(
        _spyre_orig_head_dim=_ORIG,
        head_dim=_PADDED,
        num_attention_heads=_N_HEADS,
        num_key_value_heads=_N_KV,
        _spyre_orig_intermediate_size=_M_ORIG,
        intermediate_size=_M_PADDED,
    )


def test_pad_installers_register_host_predicates():
    loader = _FakeLoader()
    cfg = _hf_config()
    head_pad.install_head_pad_weight_loader(loader, cfg)
    mlp_pad.install_mlp_pad_weight_loader(loader, cfg)
    assert len(loader.host_tensor_predicates) == 2
    for name in (
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.mlp.gate_up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
    ):
        assert _is_host_loaded(loader, name, name, set()), name
    for name in ("model.embed_tokens.weight", "model.layers.0.input_layernorm.weight"):
        assert not _is_host_loaded(loader, name, name, set()), name


def test_pad_installers_register_nothing_when_padding_inactive():
    loader = _FakeLoader()
    head_pad.install_head_pad_weight_loader(loader, SimpleNamespace())
    mlp_pad.install_mlp_pad_weight_loader(loader, SimpleNamespace())
    assert not hasattr(loader, "host_tensor_predicates")


def test_is_host_loaded_matches_the_host_param_names():
    """Host-resident parameters (vocab tables, ...) are matched on the vLLM param name."""
    loader = _FakeLoader()
    assert _is_host_loaded(loader, "raw.key", "embed.weight", {"embed.weight"})
    assert not _is_host_loaded(loader, "raw.key", "dense.weight", {"embed.weight"})


def test_is_host_loaded_predicates_see_the_raw_checkpoint_key():
    """The pad wrappers match raw keys (before the WeightsMapper), so the predicates must too."""
    loader = _FakeLoader()
    loader.host_tensor_predicates = [lambda n: n.endswith("down_proj.weight")]
    assert _is_host_loaded(loader, "m.mlp.down_proj.weight", "renamed.mlp.down.weight", set())
    assert not _is_host_loaded(loader, "m.mlp.up.weight", "m.mlp.down_proj.weight", set())

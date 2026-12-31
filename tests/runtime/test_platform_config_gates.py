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

"""Unit tests for platform.py's loader and KV-cache decision helpers.

``_spyre_loader_supported`` gates the direct-to-device Spyre loader; the helpers it
consults (``_hf_config_has_moe``, ``_padding_active``, ``_has_fp8_weights``) and
``_has_fp8_weights`` itself decide the FP8 KV cache. A mistake in either direction is
silent: too open and a config loads through a path its weights cannot survive, too
tight and a supported config quietly stays on the stock loader.
"""

from types import SimpleNamespace

import pytest


def test_hf_config_has_moe_handles_a_missing_config():
    from spyre_inference.platform import _hf_config_has_moe

    assert _hf_config_has_moe(None) is False
    assert _hf_config_has_moe(SimpleNamespace()) is False


@pytest.mark.parametrize("attr", ["num_experts", "num_local_experts", "n_routed_experts"])
@pytest.mark.parametrize(
    ("value", "expected"),
    [(0, False), (1, False), (2, True), (64, True), (None, False)],
    ids=["zero", "one", "two", "many", "unset"],
)
def test_hf_config_has_moe_expert_count_decides(attr, value, expected):
    from spyre_inference.platform import _hf_config_has_moe

    assert _hf_config_has_moe(SimpleNamespace(**{attr: value})) is expected


def test_hf_config_has_moe_needs_only_one_set_attr():
    from spyre_inference.platform import _hf_config_has_moe

    config = SimpleNamespace(num_experts=1, num_local_experts=0, n_routed_experts=8)
    assert _hf_config_has_moe(config) is True


def _padding_config(text_config):
    return SimpleNamespace(model_config=SimpleNamespace(hf_text_config=text_config))


def test_padding_active_without_model_or_text_config():
    from spyre_inference.platform import _padding_active

    assert _padding_active(SimpleNamespace()) is False
    assert _padding_active(_padding_config(None)) is False
    assert _padding_active(_padding_config(SimpleNamespace())) is False


def test_padding_active_sees_either_pad_marker():
    from spyre_inference.platform import _padding_active

    assert _padding_active(_padding_config(SimpleNamespace(_spyre_orig_head_dim=16))) is True
    assert (
        _padding_active(_padding_config(SimpleNamespace(_spyre_orig_intermediate_size=1408)))
        is True
    )


def _fp8_model_config(quantization, quant_cfg=None, *, text_quant_cfg="unset"):
    hf_config = SimpleNamespace()
    if quant_cfg is not None or text_quant_cfg != "unset":
        hf_config.quantization_config = quant_cfg
    text_cfg = SimpleNamespace()
    if text_quant_cfg != "unset":
        text_cfg.quantization_config = text_quant_cfg
    return SimpleNamespace(quantization=quantization, hf_config=hf_config, hf_text_config=text_cfg)


def test_has_fp8_weights_by_quantization_method():
    from spyre_inference.platform import _has_fp8_weights

    assert _has_fp8_weights(_fp8_model_config("fp8")) is True
    assert _has_fp8_weights(_fp8_model_config(None)) is False
    assert _has_fp8_weights(_fp8_model_config("gptq")) is False


def test_has_fp8_weights_compressed_tensors_needs_a_dict_config():
    from spyre_inference.platform import _has_fp8_weights

    assert _has_fp8_weights(_fp8_model_config("compressed-tensors")) is False
    assert _has_fp8_weights(_fp8_model_config("compressed-tensors", "not-a-dict")) is False
    assert _has_fp8_weights(_fp8_model_config("compressed-tensors", {})) is False


def test_has_fp8_weights_reads_the_text_config_when_the_root_lacks_one():
    from spyre_inference.platform import _has_fp8_weights

    cfg = {
        "config_groups": {
            "group_0": {
                "weights": {"type": "float", "num_bits": 8},
                "targets": ["qkv_proj"],
            }
        }
    }
    config = _fp8_model_config("compressed-tensors", text_quant_cfg=cfg)
    assert _has_fp8_weights(config) is True


def _compressed_config(group):
    return {"config_groups": {"group_0": group}}


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        ({"weights": {"type": "float", "num_bits": 8}, "targets": ["qkv_proj"]}, True),
        ({"weights": {"type": "float", "num_bits": 8}, "targets": ["lm_head"]}, False),
        ({"weights": {"type": "float", "num_bits": 8}, "targets": ["lm_head", "qkv_proj"]}, True),
        ({"weights": {"type": "float", "num_bits": 8}, "targets": []}, False),
        ({"weights": {"type": "int", "num_bits": 8}, "targets": ["qkv_proj"]}, False),
        ({"weights": {"type": "float", "num_bits": 4}, "targets": ["qkv_proj"]}, False),
        ({"weights": {}, "targets": ["qkv_proj"]}, False),
        ({"targets": ["qkv_proj"]}, False),
    ],
    ids=[
        "float8-linear",
        "lm-head-only",
        "lm-head-and-linear",
        "empty-targets",
        "int8",
        "float4",
        "no-weight-type",
        "no-weights",
    ],
)
def test_has_fp8_weights_compressed_tensors_groups(group, expected):
    from spyre_inference.platform import _has_fp8_weights

    config = _fp8_model_config("compressed-tensors", _compressed_config(group))
    assert _has_fp8_weights(config) is expected


def _loader_gate_config(
    *,
    quantization=None,
    runner_type="generate",
    speculative_config=None,
    transformers_backend=False,
    text_config=None,
):
    model_config = SimpleNamespace(
        quantization=quantization,
        runner_type=runner_type,
        hf_text_config=text_config if text_config is not None else SimpleNamespace(),
        using_transformers_backend=lambda: transformers_backend,
    )
    return SimpleNamespace(model_config=model_config, speculative_config=speculative_config)


def test_loader_supported_for_a_dense_unquantized_generate_config():
    from spyre_inference.platform import _spyre_loader_supported

    assert _spyre_loader_supported(_loader_gate_config()) is True
    assert (
        _spyre_loader_supported(_loader_gate_config(text_config=SimpleNamespace(num_experts=1)))
        is True
    )


def test_loader_supported_requires_a_model_config():
    from spyre_inference.platform import _spyre_loader_supported

    assert _spyre_loader_supported(SimpleNamespace()) is False
    assert _spyre_loader_supported(SimpleNamespace(model_config=None)) is False


def test_loader_supported_rejects_quantization():
    from spyre_inference.platform import _spyre_loader_supported

    assert _spyre_loader_supported(_loader_gate_config(quantization="fp8")) is False


def test_loader_supported_rejects_pooling_and_speculative_decoding():
    from spyre_inference.platform import _spyre_loader_supported

    assert _spyre_loader_supported(_loader_gate_config(runner_type="pooling")) is False
    assert (
        _spyre_loader_supported(_loader_gate_config(speculative_config=SimpleNamespace())) is False
    )


def test_loader_supported_rejects_the_transformers_backend():
    from spyre_inference.platform import _spyre_loader_supported

    assert _spyre_loader_supported(_loader_gate_config(transformers_backend=True)) is False


def test_loader_supported_rejects_moe_text_configs():
    from spyre_inference.platform import _spyre_loader_supported

    text = SimpleNamespace(num_local_experts=8)
    assert _spyre_loader_supported(_loader_gate_config(text_config=text)) is False


def test_loader_supported_rejects_padded_text_configs():
    from spyre_inference.platform import _spyre_loader_supported

    padded_head = SimpleNamespace(_spyre_orig_head_dim=16)
    assert _spyre_loader_supported(_loader_gate_config(text_config=padded_head)) is False
    padded_mlp = SimpleNamespace(_spyre_orig_intermediate_size=1408)
    assert _spyre_loader_supported(_loader_gate_config(text_config=padded_mlp)) is False


def test_loader_supported_without_the_transformers_backend_hook():
    from spyre_inference.platform import _spyre_loader_supported

    model_config = SimpleNamespace(
        quantization=None,
        runner_type="generate",
        hf_text_config=SimpleNamespace(),
    )
    config = SimpleNamespace(model_config=model_config, speculative_config=None)
    assert _spyre_loader_supported(config) is True

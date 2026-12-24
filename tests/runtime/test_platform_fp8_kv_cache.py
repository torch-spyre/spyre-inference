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

"""The platform's FP8 KV cache auto default: `_has_fp8_weights` picks checkpoints with
float8 linear weights (the `fp8` method, or a compressed-tensors group with 8-bit float
weights beyond the LM head), and `_resolve_kv_cache_dtype` turns `auto` into `fp8` for
those decoders with a stick-aligned head."""

from types import SimpleNamespace


def _fp8_model_config(
    *,
    quantization="fp8",
    runner_type="generate",
    head_size=128,
    hf_quant_config=None,
    text_quant_config=None,
    hf_config_missing=False,
):
    """Minimal ModelConfig stand-in for the FP8 KV cache default."""
    model_config = SimpleNamespace(
        quantization=quantization,
        runner_type=runner_type,
        hf_config=None
        if hf_config_missing
        else SimpleNamespace(quantization_config=hf_quant_config),
        hf_text_config=SimpleNamespace(quantization_config=text_quant_config),
    )
    model_config.get_head_size = lambda: head_size
    return model_config


def _compressed_tensors_cfg(*, weight_type="float", num_bits=8, targets=("model.layers.0",)):
    return {
        "config_groups": {
            "group_0": {
                "weights": {"type": weight_type, "num_bits": num_bits},
                "targets": list(targets),
            }
        }
    }


def test_has_fp8_weights_for_the_fp8_method():
    from spyre_inference.platform import _has_fp8_weights

    assert _has_fp8_weights(_fp8_model_config(quantization="fp8"))
    assert not _has_fp8_weights(_fp8_model_config(quantization=None))
    assert not _has_fp8_weights(_fp8_model_config(quantization="awq"))


def test_has_fp8_weights_compressed_tensors_float8_linear_layers():
    from spyre_inference.platform import _has_fp8_weights

    cfg = _compressed_tensors_cfg()
    assert _has_fp8_weights(
        _fp8_model_config(quantization="compressed-tensors", hf_quant_config=cfg)
    )


def test_has_fp8_weights_compressed_tensors_lm_head_only_is_not_fp8():
    from spyre_inference.platform import _has_fp8_weights

    cfg = _compressed_tensors_cfg(targets=("lm_head",))
    assert not _has_fp8_weights(
        _fp8_model_config(quantization="compressed-tensors", hf_quant_config=cfg)
    )


def test_has_fp8_weights_compressed_tensors_requires_8_bit_float():
    from spyre_inference.platform import _has_fp8_weights

    for weights in ({"type": "int", "num_bits": 8}, {"type": "float", "num_bits": 4}):
        cfg = _compressed_tensors_cfg()
        cfg["config_groups"]["group_0"]["weights"] = weights
        assert not _has_fp8_weights(
            _fp8_model_config(quantization="compressed-tensors", hf_quant_config=cfg)
        )


def test_has_fp8_weights_compressed_tensors_reads_the_text_config():
    from spyre_inference.platform import _has_fp8_weights

    cfg = _compressed_tensors_cfg()
    assert _has_fp8_weights(
        _fp8_model_config(quantization="compressed-tensors", text_quant_config=cfg)
    )
    assert _has_fp8_weights(
        _fp8_model_config(
            quantization="compressed-tensors", hf_config_missing=True, text_quant_config=cfg
        )
    )


def test_has_fp8_weights_compressed_tensors_malformed_configs():
    from spyre_inference.platform import _has_fp8_weights

    configs = [
        "fp8",  # not a dict
        {},  # no config_groups
        {"config_groups": {}},  # no groups
        {"config_groups": {"g": {"weights": {"type": "float", "num_bits": 8}}}},  # no targets
        {
            "config_groups": {"g": {"weights": {"type": "float", "num_bits": 8}, "targets": []}}
        },  # empty targets
    ]
    for quant_cfg in configs:
        assert not _has_fp8_weights(
            _fp8_model_config(quantization="compressed-tensors", hf_quant_config=quant_cfg)
        )


def _resolve_kv_cache_dtype(model_config, cache_dtype="auto"):
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = SimpleNamespace(
        model_config=model_config,
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
    )
    TorchSpyrePlatform._resolve_kv_cache_dtype(vllm_config)
    return vllm_config.cache_config.cache_dtype


def test_auto_becomes_fp8_for_an_fp8_decoder_with_a_full_stick_head():
    assert _resolve_kv_cache_dtype(_fp8_model_config(head_size=128)) == "fp8"


def test_auto_stays_auto_for_non_fp8_weights():
    assert _resolve_kv_cache_dtype(_fp8_model_config(quantization=None)) == "auto"


def test_auto_stays_auto_when_the_head_does_not_fill_a_float8_stick():
    assert _resolve_kv_cache_dtype(_fp8_model_config(head_size=64)) == "auto"


def test_pooling_decoder_keeps_auto():
    assert _resolve_kv_cache_dtype(_fp8_model_config(runner_type="pooling")) == "auto"


def test_explicit_cache_dtypes_are_kept():
    assert _resolve_kv_cache_dtype(_fp8_model_config(quantization=None), "fp8") == "fp8"
    assert _resolve_kv_cache_dtype(_fp8_model_config(), "float16") == "float16"


def test_bfloat16_becomes_float16():
    assert _resolve_kv_cache_dtype(_fp8_model_config(), "bfloat16") == "float16"
    assert _resolve_kv_cache_dtype(_fp8_model_config(quantization=None), "bfloat16") == "float16"


def test_resolve_kv_cache_dtype_is_a_fixed_point():
    from spyre_inference.platform import TorchSpyrePlatform

    vllm_config = SimpleNamespace(
        model_config=_fp8_model_config(head_size=128),
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )
    TorchSpyrePlatform._resolve_kv_cache_dtype(vllm_config)
    TorchSpyrePlatform._resolve_kv_cache_dtype(vllm_config)
    assert vllm_config.cache_config.cache_dtype == "fp8"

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

"""TorchSpyrePlatform.get_attn_backend_cls: encoder layers route to the SDPA backend,
everything else to the paged backend, and each call re-registers the CUSTOM backend."""

import pytest
import torch

_DECODER_BACKEND = "spyre_inference.v1.attention.backends.spyre_attn.SpyreAttentionBackend"
_ENCODER_BACKEND = (
    "spyre_inference.v1.attention.backends.spyre_encoder_attn.SpyreEncoderAttentionBackend"
)


@pytest.fixture
def restore_custom_backend():
    """The CUSTOM registration is process-global; leave it where the import put it."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    saved = AttentionBackendEnum.CUSTOM.get_path()
    try:
        yield
    finally:
        register_backend(AttentionBackendEnum.CUSTOM, saved)


def _selector_config(attn_type):
    from vllm.v1.attention.selector import AttentionSelectorConfig

    return AttentionSelectorConfig(
        head_size=64,
        dtype=torch.float16,
        kv_cache_dtype="auto",
        block_size=128,
        attn_type=attn_type,
    )


@pytest.mark.parametrize("attn_type", ["decoder", "encoder_decoder"])
def test_get_attn_backend_cls_selects_the_paged_backend(restore_custom_backend, attn_type):
    """Only ENCODER/ENCODER_ONLY route to the SDPA backend; anything else stays paged."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from spyre_inference.platform import TorchSpyrePlatform

    returned = TorchSpyrePlatform.get_attn_backend_cls(
        None, attn_selector_config=_selector_config(AttentionType(attn_type))
    )

    assert returned == _DECODER_BACKEND
    assert AttentionBackendEnum.CUSTOM.get_path() == _DECODER_BACKEND


@pytest.mark.parametrize("attn_type", ["encoder", "encoder_only"])
def test_get_attn_backend_cls_selects_the_encoder_backend(restore_custom_backend, attn_type):
    """Encoder pooling layers have no KV cache; they must not get the paged backend."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from spyre_inference.platform import TorchSpyrePlatform

    returned = TorchSpyrePlatform.get_attn_backend_cls(
        None, attn_selector_config=_selector_config(AttentionType(attn_type))
    )

    assert returned == _ENCODER_BACKEND
    assert AttentionBackendEnum.CUSTOM.get_path() == _ENCODER_BACKEND


def test_get_attn_backend_cls_defaults_to_the_paged_backend(restore_custom_backend):
    """vLLM always passes the selector config; a bare call keeps the decoder default."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from spyre_inference.platform import TorchSpyrePlatform

    returned = TorchSpyrePlatform.get_attn_backend_cls(None)

    assert returned == _DECODER_BACKEND
    assert AttentionBackendEnum.CUSTOM.get_path() == _DECODER_BACKEND


def test_get_attn_backend_cls_accepts_a_positional_selector_config(restore_custom_backend):
    """The selector may pass the config positionally after the backend name."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from spyre_inference.platform import TorchSpyrePlatform

    returned = TorchSpyrePlatform.get_attn_backend_cls(
        None, _selector_config(AttentionType.ENCODER_ONLY)
    )

    assert returned == _ENCODER_BACKEND
    assert AttentionBackendEnum.CUSTOM.get_path() == _ENCODER_BACKEND


def test_get_attn_backend_cls_re_registers_the_decoder_backend(restore_custom_backend):
    """A selection re-registers CUSTOM each call, so an encoder pass never leaks into a
    later decoder selection in the same process."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from spyre_inference.platform import TorchSpyrePlatform

    TorchSpyrePlatform.get_attn_backend_cls(
        None, attn_selector_config=_selector_config(AttentionType.ENCODER_ONLY)
    )
    assert AttentionBackendEnum.CUSTOM.get_path() == _ENCODER_BACKEND

    returned = TorchSpyrePlatform.get_attn_backend_cls(
        None, attn_selector_config=_selector_config(AttentionType.DECODER)
    )

    assert returned == _DECODER_BACKEND
    assert AttentionBackendEnum.CUSTOM.get_path() == _DECODER_BACKEND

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

"""Qwen4 (``vllm.models.qwen4_exp``, e.g. Qwen4-35B-A3B) with its attention on Spyre.

Upstream's ``Qwen4ExpDecoderLayer`` builds ``Qwen4ExpQSAAttention`` for every
``indexed_attention`` layer; it requires BF16 and CUDA kernels. These classes build
``SpyreQsaAttention`` there instead, under the same weight names.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

from vllm.models.qwen4_exp.nvidia import model as qwen4_model

from spyre_inference.v1.attention.qsa import SpyreQsaAttention


@contextlib.contextmanager
def spyre_qsa_layers() -> Iterator[None]:
    """Build every QSA layer constructed inside the block as ``SpyreQsaAttention``."""
    upstream = qwen4_model.Qwen4ExpQSAAttention
    qwen4_model.Qwen4ExpQSAAttention = SpyreQsaAttention  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        qwen4_model.Qwen4ExpQSAAttention = upstream


class SpyreQwen4ExpForCausalLM(qwen4_model.Qwen4ExpForCausalLM):
    """``Qwen4ExpForCausalLM`` with Spyre QSA layers."""

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        with spyre_qsa_layers():
            super().__init__(vllm_config=vllm_config, prefix=prefix)


class SpyreQwen4ExpForConditionalGeneration(qwen4_model.Qwen4ExpForConditionalGeneration):
    """``Qwen4ExpForConditionalGeneration`` with Spyre QSA layers."""

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        with spyre_qsa_layers():
            super().__init__(vllm_config=vllm_config, prefix=prefix)

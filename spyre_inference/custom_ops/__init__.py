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

"""This module contains all custom ops for spyre"""

from functools import lru_cache

from vllm.logger import init_logger

from spyre_inference import moe  # noqa: F401
from spyre_inference.quantization.fp8 import register_spyre_fp8_config

from . import (
    conv,  # noqa: F401
    gate_linear,  # noqa: F401
    gemma_rms_norm,  # noqa: F401
    layer_norm,  # noqa: F401
    linear,
    logits_processor,  # noqa: F401
    multimodal_embeddings,
    parallel_lm_head,
    qwen_gdn_linear_attn,  # noqa: F401
    rms_norm,  # noqa: F401
    rotary_embedding,
    utils,
    vit_attn,  # noqa: F401
    vocab_parallel_embedding,  # noqa: F401
)
from .fp8_linear_kernel import register_spyre_fp8_linear_kernel

logger = init_logger(__name__)


@lru_cache(maxsize=1)
def register_all():
    logger.info("Registering custom ops for spyre_inference")
    register_spyre_fp8_linear_kernel()
    register_spyre_fp8_config()
    utils.register()
    multimodal_embeddings.register()

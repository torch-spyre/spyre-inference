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

"""Unit tests for the fused RoBERTa classifier head.

``configure_pooling_for_spyre`` class-swaps an upstream
``RobertaClassificationHead`` into ``SpyreRobertaClassificationHead``, whose one
compiled kernel fuses ``dense -> tanh -> out_proj`` and pads short CLS row blocks
once for both matmuls. The pooler-config tests only cover the generic
per-Linear path, with a lookalike head that is not a
``RobertaClassificationHead``; nothing else exercises the swap or the fused
kernel outside the e2e reranker runs.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.model_executor.layers.pooler.seqwise.heads import ClassifierPoolerHead
from vllm.model_executor.layers.pooler.seqwise.methods import CLSPool
from vllm.model_executor.layers.pooler.seqwise.poolers import SequencePooler
from vllm.model_executor.models.roberta import RobertaClassificationHead

from spyre_inference.custom_ops.utils import register as register_spyre_convert
from spyre_inference.v1.pool.spyre_pooler import (
    SpyreClassifierLinear,
    SpyreRobertaClassificationHead,
    configure_pooling_for_spyre,
)

# Production registers it at plugin load; these tests never import the plugin.
register_spyre_convert()

_SPYRE = torch.device("cpu")  # configure only needs a device label for logging


def _roberta_head(hidden: int, num_labels: int, dtype: torch.dtype) -> RobertaClassificationHead:
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(hidden_size=hidden, num_labels=num_labels),
        head_dtype=dtype,
    )
    torch.manual_seed(0)
    return RobertaClassificationHead(model_config)


def test_configure_pooling_fuses_a_roberta_classification_head():
    head = _roberta_head(8, 2, torch.float32)
    pooler = SequencePooler(
        pooling=CLSPool(),
        head=ClassifierPoolerHead(classifier=head, head_dtype=torch.float32),
    )
    model = nn.Module()
    model.pooler = pooler
    model.classifier = head

    assert configure_pooling_for_spyre(model, _SPYRE) is True
    assert isinstance(head, SpyreRobertaClassificationHead)
    assert isinstance(head.dense, SpyreClassifierLinear)
    assert isinstance(head.out_proj, SpyreClassifierLinear)
    assert head.dense.weight.dtype == torch.float16
    assert head.out_proj.weight.dtype == torch.float16
    assert model.pooler.head.head_dtype == torch.float16


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_fused_roberta_head_matches_dense_tanh_out_proj(rows):
    """The fused kernel matches the unfused head, including the short-row pad/slice
    below ``_PAD_ROWS`` (1 and 3 rows) and the exact-width case at 8."""
    head = _roberta_head(64, 2, torch.float32)
    x = torch.randn(rows, 64)
    ref = head(x)

    SpyreRobertaClassificationHead.convert(head)
    got = head(x)

    assert got.shape == (rows, 2)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_fused_roberta_head_matches_reference_on_spyre(rows):
    """The reranker's head shape (CLS rows, one score) in fp16 on the card, against
    an fp32 CPU reference through the unfused head."""
    if not spyre_available():
        pytest.skip("needs Spyre")

    head = _roberta_head(1024, 1, torch.float32)
    x = torch.randn(rows, 1024)
    ref = head(x)

    head.to(torch.float16)
    SpyreRobertaClassificationHead.convert(head)
    head.to("spyre")
    got = head(x.to(torch.float16).to("spyre"))

    assert got.shape == (rows, 1)
    assert got.device.type == "spyre"
    torch.testing.assert_close(got.cpu().float(), ref, atol=5e-2, rtol=5e-2)

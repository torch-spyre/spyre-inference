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

"""The fused RoBERTa classifier head: patch wiring and numerics.

vLLM's ``RobertaClassificationHead`` is a ``dense -> tanh -> out_proj`` chain.
The generic classifier path would run it as two ``SpyreClassifierLinear`` calls
on either side of a tanh; ``patch_classifier_linears_for_spyre`` swaps the head
to ``SpyreRobertaClassificationHead`` instead, which runs one compiled kernel
and does the short-row pad/slice once (torch-spyre#4032) instead of per linear.

No Spyre hardware: fp32 weights on CPU, compiled by inductor for the host.
The existing unfused reference is ``test_spyre_classifier_linear_matches_nn_linear_on_cpu``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor.layers.pooler.seqwise.heads import ClassifierPoolerHead
from vllm.model_executor.layers.pooler.seqwise.methods import CLSPool
from vllm.model_executor.layers.pooler.seqwise.poolers import SequencePooler
from vllm.model_executor.models.roberta import RobertaClassificationHead

from spyre_inference.custom_ops.utils import register as register_spyre_convert
from spyre_inference.v1.pool.spyre_pooler import (
    SpyreClassifierLinear,
    SpyreRobertaClassificationHead,
    configure_pooling_for_spyre,
    patch_classifier_linears_for_spyre,
)

# Downcast goes through spyre_convert. Production registers it at plugin load;
# these tests pass a CPU device and never import the plugin.
register_spyre_convert()

_SPYRE = torch.device("cpu")  # configure only needs a device label for logging
_HIDDEN, _NUM_LABELS = 8, 2


def _model_config(head_dtype: torch.dtype):
    return SimpleNamespace(
        hf_config=SimpleNamespace(hidden_size=_HIDDEN, num_labels=_NUM_LABELS),
        head_dtype=head_dtype,
    )


def _head(seed: int = 0) -> RobertaClassificationHead:
    torch.manual_seed(seed)
    return RobertaClassificationHead(_model_config(torch.float32))


def _reference(x, dense_w, dense_b, out_w, out_b):
    return F.linear(torch.tanh(F.linear(x, dense_w, dense_b)), out_w, out_b)


def _model_with_pooler(pooler: torch.nn.Module) -> torch.nn.Module:
    model = torch.nn.Module()
    model.pooler = pooler
    return model


def test_patch_fuses_a_real_roberta_head():
    head = _head()
    dense_w = head.dense.weight.detach().clone()
    out_w = head.out_proj.weight.detach().clone()

    n = patch_classifier_linears_for_spyre([head])

    assert n == 2
    assert type(head) is SpyreRobertaClassificationHead
    assert type(head.dense) is SpyreClassifierLinear
    assert type(head.out_proj) is SpyreClassifierLinear
    # SpyreClassifierLinear stores Wᵀ; dense is square so only the values show it.
    assert torch.equal(head.dense.weight.detach(), dense_w.t().contiguous())
    assert head.out_proj.weight.shape == (_HIDDEN, _NUM_LABELS)
    assert torch.equal(head.out_proj.weight.detach(), out_w.t().contiguous())


@pytest.mark.parametrize("rows", [3, 8], ids=["short-row", "pad-boundary"])
def test_patched_head_matches_unfused_reference(rows):
    head = _head()
    dense_w, dense_b = head.dense.weight.detach().clone(), head.dense.bias.detach().clone()
    out_w, out_b = head.out_proj.weight.detach().clone(), head.out_proj.bias.detach().clone()
    patch_classifier_linears_for_spyre([head])

    torch.manual_seed(rows)
    x = torch.randn(rows, _HIDDEN)
    torch.testing.assert_close(
        head(x), _reference(x, dense_w, dense_b, out_w, out_b), atol=1e-5, rtol=1e-5
    )


def test_configure_pooling_fuses_a_real_roberta_head():
    head = _head()
    dense_w = head.dense.weight.detach().clone()
    out_w = head.out_proj.weight.detach().clone()
    pooler = SequencePooler(
        pooling=CLSPool(),
        head=ClassifierPoolerHead(classifier=head, head_dtype=torch.float32),
    )
    model = _model_with_pooler(pooler)
    model.classifier = head
    model.head_dtype = torch.float32

    assert configure_pooling_for_spyre(model, _SPYRE) is True

    assert type(head) is SpyreRobertaClassificationHead
    assert head.dense.weight.dtype == torch.float16
    assert head.out_proj.weight.dtype == torch.float16
    # Downcast happens before the transpose: values match the fp16 original.
    assert torch.equal(head.dense.weight.detach(), dense_w.to(torch.float16).t().contiguous())
    assert torch.equal(head.out_proj.weight.detach(), out_w.to(torch.float16).t().contiguous())
    assert head.dense.bias is not None and head.dense.bias.dtype == torch.float16
    assert head.out_proj.bias is not None and head.out_proj.bias.dtype == torch.float16
    assert isinstance(model.pooler.head, ClassifierPoolerHead)
    assert model.pooler.head.head_dtype == torch.float16
    assert model.head_dtype == torch.float16


def test_configured_head_forward_matches_fp32_reference():
    head = _head()
    dense_w, dense_b = head.dense.weight.detach().clone(), head.dense.bias.detach().clone()
    out_w, out_b = head.out_proj.weight.detach().clone(), head.out_proj.bias.detach().clone()
    pooler = SequencePooler(
        pooling=CLSPool(),
        head=ClassifierPoolerHead(classifier=head, head_dtype=torch.float32),
    )
    model = _model_with_pooler(pooler)
    model.classifier = head
    assert configure_pooling_for_spyre(model, _SPYRE) is True

    torch.manual_seed(1)
    x = torch.randn(1, _HIDDEN)  # CLS pooling leaves one row per request
    out = head(x.to(torch.float16))
    torch.testing.assert_close(
        out.float(), _reference(x, dense_w, dense_b, out_w, out_b), atol=1e-2, rtol=1e-2
    )

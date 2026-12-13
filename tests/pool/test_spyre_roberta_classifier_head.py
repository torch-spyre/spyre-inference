# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The fused RoBERTa classification head (dense -> tanh -> out_proj) on Spyre.

``patch_classifier_linears_for_spyre`` swaps vLLM's ``RobertaClassificationHead``
for ``SpyreRobertaClassificationHead``: one compiled kernel instead of two
``spyre_linear_t`` calls, with the short-row pad handled once. The plain
``SpyreClassifierLinear`` conversion is covered by ``test_spyre_pooler_config.py``;
the class swap and the fused kernel are not covered anywhere.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.custom_ops.utils import register as register_spyre_convert
from spyre_inference.v1.pool.spyre_pooler import (
    SpyreClassifierLinear,
    SpyreRobertaClassificationHead,
    patch_classifier_linears_for_spyre,
)

register_spyre_convert()


def _head(hidden=64, num_labels=3, dtype=torch.float16):
    from vllm.model_executor.models.roberta import RobertaClassificationHead

    config = SimpleNamespace(hidden_size=hidden, num_labels=num_labels)
    return RobertaClassificationHead(SimpleNamespace(hf_config=config, head_dtype=dtype))


def test_convert_swaps_the_head_and_stores_transposed_weights():
    torch.manual_seed(0)
    head = _head(dtype=torch.float32)
    dense_w, dense_b = head.dense.weight.detach().clone(), head.dense.bias.detach().clone()
    out_w, out_b = head.out_proj.weight.detach().clone(), head.out_proj.bias.detach().clone()

    out = SpyreRobertaClassificationHead.convert(head)

    assert out is head
    assert type(head) is SpyreRobertaClassificationHead
    assert isinstance(head.dense, SpyreClassifierLinear)
    assert isinstance(head.out_proj, SpyreClassifierLinear)
    assert head.dense.weight.shape == dense_w.t().shape
    assert head.out_proj.weight.shape == out_w.t().shape
    assert head.dense.weight.is_contiguous()
    assert head.out_proj.weight.is_contiguous()
    torch.testing.assert_close(head.dense.weight.data, dense_w.t().contiguous(), atol=0, rtol=0)
    torch.testing.assert_close(head.out_proj.weight.data, out_w.t().contiguous(), atol=0, rtol=0)
    torch.testing.assert_close(head.dense.bias.data, dense_b, atol=0, rtol=0)
    torch.testing.assert_close(head.out_proj.bias.data, out_b, atol=0, rtol=0)


def test_patch_classifier_linears_fuses_a_roberta_head_root():
    head = _head()

    n = patch_classifier_linears_for_spyre([head])

    assert n == 2
    assert type(head) is SpyreRobertaClassificationHead
    assert isinstance(head.dense, SpyreClassifierLinear)
    assert isinstance(head.out_proj, SpyreClassifierLinear)


@pytest.mark.parametrize("rows", [1, 5, 16])
def test_fused_head_matches_host_reference_on_spyre(rows):
    """One compiled call matches the two-op reference; rows < 8 exercise the pad path."""
    if not spyre_available():
        pytest.skip("needs Spyre")

    torch.manual_seed(0)
    head = _head(hidden=64, num_labels=3, dtype=torch.float16)
    dense_w = head.dense.weight.detach().float().clone()
    dense_b = head.dense.bias.detach().float().clone()
    out_w = head.out_proj.weight.detach().float().clone()
    out_b = head.out_proj.bias.detach().float().clone()
    x = torch.randn(rows, 64, dtype=torch.float16)

    SpyreRobertaClassificationHead.convert(head)
    head = head.to("spyre")
    out = head(x.to("spyre"))

    assert out.device.type == "spyre"
    assert out.shape == (rows, 3)
    ref = F.linear(torch.tanh(F.linear(x.float(), dense_w, dense_b)), out_w, out_b)
    torch.testing.assert_close(out.cpu().float(), ref, atol=2e-2, rtol=2e-2)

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

"""The fused RoBERTa classification head: dense -> tanh -> out_proj in one compiled call.

``patch_classifier_linears_for_spyre`` swaps a real vLLM ``RobertaClassificationHead``
for ``SpyreRobertaClassificationHead`` instead of converting the two Linears separately,
so the short-row pad happens once for the pair. The swap and the compiled kernel had no
direct coverage; these tests pin the class swap, the transposed weight storage and the
on-device numerics.
"""

from types import SimpleNamespace

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.model_executor.models.roberta import RobertaClassificationHead

from spyre_inference.custom_ops.utils import register as register_spyre_convert
from spyre_inference.v1.pool.spyre_pooler import (
    SpyreClassifierLinear,
    SpyreRobertaClassificationHead,
    patch_classifier_linears_for_spyre,
)

# Production registers it at plugin load; these tests never import the plugin.
register_spyre_convert()

HIDDEN = 64
NUM_LABELS = 4


def _head(head_dtype=torch.float16) -> RobertaClassificationHead:
    torch.manual_seed(0)
    config = SimpleNamespace(
        hf_config=SimpleNamespace(hidden_size=HIDDEN, num_labels=NUM_LABELS),
        head_dtype=head_dtype,
    )
    return RobertaClassificationHead(config)


def test_patch_classifier_linears_swaps_real_roberta_head_for_fused_head():
    head = _head()
    dense_weight = head.dense.weight.detach().clone()
    dense_bias = head.dense.bias.detach().clone()
    out_weight = head.out_proj.weight.detach().clone()
    out_bias = head.out_proj.bias.detach().clone()

    n = patch_classifier_linears_for_spyre([head])

    assert n == 2
    assert type(head) is SpyreRobertaClassificationHead
    assert type(head.dense) is SpyreClassifierLinear
    assert type(head.out_proj) is SpyreClassifierLinear
    torch.testing.assert_close(head.dense.weight.detach(), dense_weight.t().contiguous())
    torch.testing.assert_close(head.out_proj.weight.detach(), out_weight.t().contiguous())
    torch.testing.assert_close(head.dense.bias.detach(), dense_bias)
    torch.testing.assert_close(head.out_proj.bias.detach(), out_bias)
    assert head.dense.weight.requires_grad is False


def test_plain_linear_root_still_converts_one_gemm():
    root = torch.nn.Linear(8, 8)
    n = patch_classifier_linears_for_spyre([root])
    assert n == 1
    assert type(root) is SpyreClassifierLinear


@pytest.mark.parametrize("rows", [1, 3, 8, 17])
def test_fused_roberta_head_matches_cpu_reference_on_spyre(rows):
    if not spyre_available():
        pytest.skip("needs Spyre")

    head = _head()
    dense_w = head.dense.weight.detach().float()
    dense_b = head.dense.bias.detach().float()
    out_w = head.out_proj.weight.detach().float()
    out_b = head.out_proj.bias.detach().float()
    patch_classifier_linears_for_spyre([head])
    head.to("spyre")

    torch.manual_seed(1)
    x = torch.randn(rows, HIDDEN, dtype=torch.float16)
    out = head(x.to("spyre"))
    assert out.shape == (rows, NUM_LABELS)
    assert out.device.type == "spyre"

    ref = torch.tanh(x.float() @ dense_w.t() + dense_b) @ out_w.t() + out_b
    torch.testing.assert_close(out.cpu().float(), ref, atol=2e-2, rtol=2e-2)

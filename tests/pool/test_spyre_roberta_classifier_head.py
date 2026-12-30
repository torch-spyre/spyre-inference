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

"""The fused RoBERTa classifier head: class swap, short-row pad, device forward."""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.model_executor.models.roberta import RobertaClassificationHead

from spyre_inference.v1.pool.spyre_pooler import (
    SpyreClassifierLinear,
    SpyreRobertaClassificationHead,
    patch_classifier_linears_for_spyre,
)


def _head(hidden: int = 8, labels: int = 2, dtype: torch.dtype = torch.float16) -> RobertaClassificationHead:
    torch.manual_seed(0)
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(hidden_size=hidden, num_labels=labels),
        head_dtype=dtype,
    )
    return RobertaClassificationHead(model_config)


def _unfused_reference(head: RobertaClassificationHead, x: torch.Tensor) -> torch.Tensor:
    return head.out_proj(torch.tanh(head.dense(x)))


def test_patch_classifier_linears_fuses_an_upstream_roberta_head():
    head = _head()
    reference = copy.deepcopy(head)

    n = patch_classifier_linears_for_spyre([head])

    assert n == 2
    assert type(head) is SpyreRobertaClassificationHead
    assert isinstance(head.dense, SpyreClassifierLinear)
    assert isinstance(head.out_proj, SpyreClassifierLinear)
    # Weights are stored transposed, as the decoder-style linear expects.
    assert tuple(head.out_proj.weight.shape) == (8, 2)
    assert torch.equal(head.dense.weight.detach(), reference.dense.weight.detach().t().contiguous())
    assert torch.equal(
        head.out_proj.weight.detach(), reference.out_proj.weight.detach().t().contiguous()
    )


def test_patch_classifier_linears_leaves_plain_linears_unfused():
    roots = [nn.Linear(4, 4, dtype=torch.float16), nn.Linear(4, 2, dtype=torch.float16)]

    n = patch_classifier_linears_for_spyre(roots)

    assert n == 2
    assert all(isinstance(root, SpyreClassifierLinear) for root in roots)


def test_fused_head_matches_the_unfused_chain_on_cpu():
    head = _head()
    reference = copy.deepcopy(head)
    x = torch.randn(3, 8, dtype=torch.float16)
    ref = _unfused_reference(reference, x)

    fused = SpyreRobertaClassificationHead.convert(head)
    out = fused(x)

    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


def test_fused_head_pads_a_short_row_block_like_cls_pooling():
    head = _head()
    reference = copy.deepcopy(head)
    x = torch.randn(1, 8, dtype=torch.float16)
    ref = _unfused_reference(reference, x)

    fused = SpyreRobertaClassificationHead.convert(head)
    out = fused(x)

    assert out.shape == (1, 2)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


def test_fused_head_forward_on_spyre_matches_the_cpu_reference():
    if not spyre_available():
        pytest.skip("needs Spyre: the fused kernel must lower on the card")

    head = _head(hidden=1024, labels=1)
    reference = copy.deepcopy(head).float()
    x = torch.randn(1, 1024, dtype=torch.float16)
    ref = _unfused_reference(reference, x.float())

    fused = SpyreRobertaClassificationHead.convert(head).to("spyre")
    out = fused(x.to("spyre"))

    assert out.shape == (1, 1)
    assert out.device.type == "spyre"
    torch.testing.assert_close(out.cpu().float(), ref, atol=2e-2, rtol=2e-2)

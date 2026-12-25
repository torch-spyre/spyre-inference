# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law and agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""`retype` reclasses an already-built upstream module to its Spyre subclass.

The Spyre adaptations (gemma4's decoder, the token-type encoders) subclass upstream
modules only to override ``forward``; rebuilding them would re-read the checkpoint and
re-run ``__init__``. ``retype`` swaps ``__class__`` on the built module instead, so the
parameters, buffers, submodule tree and compile state survive untouched. The whole
scheme rests on two properties: the swap really takes effect at call time, and a drift
between the upstream class and the Spyre subclass's final base is a loud error rather
than a silently upstream-running module.
"""

import pytest
import torch
from torch import nn

from spyre_inference.models._retype import retype


class UpstreamEmbeddings(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
        self.child = nn.Linear(3, 3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full_like(x, 1.0)


class SpyreEmbeddings(UpstreamEmbeddings):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full_like(x, 2.0)


class OtherBase(nn.Module):
    pass


class SpyreMultiBase(OtherBase, UpstreamEmbeddings):
    """The final base, not the first, is the class retype checks against."""


class SubclassedUpstream(UpstreamEmbeddings):
    """An instance of a subclass is not the exact class retype expects."""


def test_retype_swaps_the_class_in_place_keeping_the_module_tree() -> None:
    module = UpstreamEmbeddings()
    sentinel = module.weight.detach().clone()
    child = module.child
    params = module._parameters

    returned = retype(module, SpyreEmbeddings)

    assert returned is module
    assert type(module) is SpyreEmbeddings
    assert module.weight.data.equal(sentinel)
    assert module._parameters is params
    assert module.child is child
    assert type(module.child) is nn.Linear


def test_retype_makes_the_spyre_forward_take_effect_without_rerunning_init() -> None:
    module = UpstreamEmbeddings()
    retype(module, SpyreEmbeddings)

    out = module(torch.zeros(1))

    assert torch.equal(out, torch.full((1,), 2.0))


def test_retype_uses_the_final_base_of_a_multi_base_subclass() -> None:
    module = UpstreamEmbeddings()

    retype(module, SpyreMultiBase)

    assert type(module) is SpyreMultiBase


def test_retype_rejects_an_instance_whose_type_is_not_the_expected_one() -> None:
    module = OtherBase()

    with pytest.raises(RuntimeError) as excinfo:
        retype(module, SpyreMultiBase)

    message = str(excinfo.value)
    assert "expected UpstreamEmbeddings, got OtherBase" in message
    assert "SpyreMultiBase adaptation needs updating" in message
    assert type(module) is OtherBase, "a rejected module keeps its original class"


def test_retype_rejects_a_subclass_of_the_expected_base() -> None:
    module = SubclassedUpstream()

    with pytest.raises(RuntimeError, match="expected UpstreamEmbeddings, got SubclassedUpstream"):
        retype(module, SpyreEmbeddings)

    assert type(module) is SubclassedUpstream

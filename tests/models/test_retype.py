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

"""The exact-type tripwire behind the Spyre module retypes.

``retype`` is the one place that swaps an upstream-built module for its Spyre
subclass in place (gemma4's PLE decoder, the token-type embeddings). vLLM can
grow an intermediate class between the module and the Spyre subclass's final
base when the pin moves; the Spyre class would then silently claim a module
whose init and invariants it never accounted for. The refusal is the point of
the helper, so it is pinned here on host, without a model.
"""

from __future__ import annotations

import pytest
import torch.nn as nn

from spyre_inference.models._retype import retype


class _UpstreamBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4)


class _SpyreCompileMixin:
    """Stands in for CompileOutermost: Spyre classes end in the upstream base."""

    def spyre_tag(self) -> str:
        return "spyre"


class _SpyreBlock(_SpyreCompileMixin, _UpstreamBlock):
    pass


class _InterposedBlock(_UpstreamBlock):
    """What upstream becomes when a version grows an intermediate class."""


class _Unrelated(nn.Module):
    pass


class _UpstreamFirstBlock(_UpstreamBlock, _SpyreCompileMixin):
    """The upstream base listed first; the final base is then the mixin."""


def test_retype_returns_the_same_object_with_the_spyre_class() -> None:
    module = _UpstreamBlock()
    returned = retype(module, _SpyreBlock)
    assert returned is module
    assert type(module) is _SpyreBlock


def test_retype_does_not_rerun_init_or_rebuild_the_tree() -> None:
    module = _UpstreamBlock()
    weight = module.proj.weight
    bias = module.proj.bias
    retype(module, _SpyreBlock)
    assert module.proj.weight is weight
    assert module.proj.bias is bias


def test_retype_enables_the_spyre_mixin_behavior() -> None:
    module = _UpstreamBlock()
    assert not hasattr(module, "spyre_tag")
    retype(module, _SpyreBlock)
    assert module.spyre_tag() == "spyre"


def test_retype_refuses_an_interposed_upstream_subclass() -> None:
    module = _InterposedBlock()
    with pytest.raises(RuntimeError) as excinfo:
        retype(module, _SpyreBlock)
    message = str(excinfo.value)
    assert "expected _UpstreamBlock" in message
    assert "got _InterposedBlock" in message
    assert "_SpyreBlock" in message
    assert "needs updating for this vLLM version" in message


def test_retype_refuses_an_unrelated_module() -> None:
    module = _Unrelated()
    with pytest.raises(RuntimeError, match="expected _UpstreamBlock, got _Unrelated"):
        retype(module, _SpyreBlock)


def test_retype_refuses_a_final_base_that_is_not_upstream() -> None:
    module = _UpstreamBlock()
    with pytest.raises(RuntimeError, match="expected _SpyreCompileMixin"):
        retype(module, _UpstreamFirstBlock)


def test_a_refused_retype_leaves_the_module_alone() -> None:
    module = _InterposedBlock()
    with pytest.raises(RuntimeError):
        retype(module, _SpyreBlock)
    assert type(module) is _InterposedBlock

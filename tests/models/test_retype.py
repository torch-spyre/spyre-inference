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

"""retype: the final base names the upstream class the module must be built as."""

import pytest
from torch import nn

from spyre_inference.models._retype import retype


class Upstream(nn.Module):
    pass


class OtherUpstream(nn.Module):
    pass


class SpyreAdapter(Upstream):
    pass


class Mixin:
    pass


class SpyreWithMixin(Mixin, Upstream):
    """The adapted classes list mixins first; the upstream class is always the final base."""


class SpyreMixinLast(Upstream, Mixin):
    """An adaptation that lists its mixin last retypes against the mixin, not upstream."""


def test_retype_rebinds_the_class_in_place():
    module = Upstream()
    retyped = retype(module, SpyreAdapter)

    assert retyped is module
    assert type(module) is SpyreAdapter


def test_retype_preserves_the_modules_parameters():
    class BuiltUpstream(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4)

    class BuiltSpyre(BuiltUpstream):
        pass

    module = BuiltUpstream()
    weight, bias = module.linear.weight, module.linear.bias
    retype(module, BuiltSpyre)

    assert module.linear.weight is weight
    assert module.linear.bias is bias


def test_retype_anchors_on_the_final_base_class():
    module = Upstream()
    retype(module, SpyreWithMixin)

    assert type(module) is SpyreWithMixin


def test_retype_rejects_a_module_built_as_anything_but_the_final_base():
    module = Upstream()
    with pytest.raises(RuntimeError, match="expected Mixin, got Upstream"):
        retype(module, SpyreMixinLast)
    assert type(module) is Upstream


def test_retype_rejects_a_module_of_another_upstream_type():
    module = OtherUpstream()
    with pytest.raises(RuntimeError) as excinfo:
        retype(module, SpyreAdapter)

    message = str(excinfo.value)
    assert "expected Upstream, got OtherUpstream" in message
    assert "SpyreAdapter adaptation needs updating" in message
    assert type(module) is OtherUpstream


def test_retype_requires_the_exact_upstream_type_not_a_subclass():
    class Built(Upstream):
        pass

    with pytest.raises(RuntimeError, match="expected Upstream, got Built"):
        retype(Built(), SpyreAdapter)

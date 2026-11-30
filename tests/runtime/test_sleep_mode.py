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

"""Sleep mode frees the weights' and KV cache's storage and wake_up brings them back
into the same tensor objects. Card-free: the same code runs on CPU tensors."""

import torch

from spyre_inference.platform import TorchSpyrePlatform
from spyre_inference.v1.attention.backends.spyre_attn import SpyrePagedKVCache
from spyre_inference.v1.worker.spyre.sleep_mode import SleepMode

CPU = torch.device("cpu")


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(8, 4)
        self.register_buffer("table", torch.arange(6.0))
        self.cache = torch.randn(3, 5)
        self.cache_rows = self.cache[1:]  # a view: shares the cache's storage
        self.kv_cache = [SpyrePagedKVCache(torch.ones(2, 3), torch.ones(2, 3))]


def _model_and_kv() -> tuple[_Model, dict[str, SpyrePagedKVCache]]:
    model = _Model().requires_grad_(False)
    return model, {"proj.attn": model.kv_cache[0]}


def test_sleep_frees_and_wake_up_restores_the_same_objects():
    sleeper = SleepMode(CPU)
    model, kv = _model_and_kv()
    weights = [model.proj.weight, model.proj.bias, model.table, model.cache, model.cache_rows]
    before = [w.clone() for w in weights]
    kept = sleeper.sleep(model, kv)

    assert kept == 0
    for t in [*weights, kv["proj.attn"].k_pages, kv["proj.attn"].v_pages]:
        assert t.untyped_storage().nbytes() == 0

    sleeper.wake_up()

    for w, b in zip(weights, before):
        assert torch.equal(w, b)
    assert model.cache_rows.untyped_storage().data_ptr() == model.cache.untyped_storage().data_ptr()
    assert model.proj.weight is weights[0]
    assert isinstance(model.proj.weight, torch.nn.Parameter)
    assert torch.equal(kv["proj.attn"].k_pages, torch.zeros(2, 3))


def test_wake_up_by_tag():
    model, kv = _model_and_kv()
    weight = model.proj.weight.clone()
    sleeper = SleepMode(CPU)
    sleeper.sleep(model, kv)

    sleeper.wake_up(["weights"])
    assert torch.equal(model.proj.weight, weight)
    assert kv["proj.attn"].k_pages.untyped_storage().nbytes() == 0

    sleeper.wake_up(["kv_cache"])
    assert kv["proj.attn"].k_pages.shape == (2, 3)


def test_platform_reports_sleep_mode():
    assert TorchSpyrePlatform().is_sleep_mode_available()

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
from spyre_inference.v1.worker.spyre.sleep_mode import SleepMode, Uploads, record_uploads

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


def _uploaded(model: _Model, sources: list[torch.Tensor]) -> Uploads:
    """Uploads as record_uploads would have seen them: one source per weight."""
    uploads = Uploads()
    for w, src in zip([model.proj.weight, model.proj.bias], sources):
        w.copy_(src)
        uploads.add(src, w)
    return uploads


def test_recorded_weights_come_back_from_their_sources(monkeypatch):
    model, kv = _model_and_kv()
    sources = [torch.randn(4, 8), torch.randn(4)]
    sleeper = SleepMode(CPU, _uploaded(model, sources))
    read = []
    real_to = torch.Tensor.to

    def to(t: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        read.append(t.shape)
        return real_to(t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    for _ in range(2):  # the second cycle finds the storages wake_up allocated
        sleeper.sleep(model, kv)
        sleeper.wake_up()
        assert (4, 8) not in read and (4,) not in read  # not read back
        assert torch.equal(model.proj.weight, sources[0])
        assert torch.equal(model.proj.bias, sources[1])
        read.clear()


def test_staged_upload_moves_to_the_parameter():
    """A loader that uploads to a staging tensor, then copies it into the parameter."""
    model, kv = _model_and_kv()
    source = torch.randn(4, 8)
    uploads = Uploads()
    staging = torch.empty(4, 8)
    staging.copy_(source)
    uploads.add(source, staging)
    model.proj.weight.copy_(staging)
    host = uploads.take(staging)  # what record_uploads does on a device-to-device copy
    assert host is source
    uploads.add(host, model.proj.weight)
    stray = torch.empty(4)  # an upload nothing else keeps, as a dropped staging tensor
    uploads.add(torch.randn(4), stray)
    uploads.keep_for(model)
    assert [d.shape for d, _ in uploads.writes] == [(4, 8)]

    sleeper = SleepMode(CPU, uploads)
    sleeper.sleep(model, kv)
    sleeper.wake_up()
    assert torch.equal(model.proj.weight, source)


def test_weight_transposed_on_the_device_keeps_its_source():
    """A loader that fills a parameter in parts, then stores it transposed."""
    model, kv = _model_and_kv()
    parts = [torch.randn(2, 4), torch.randn(4, 4)]
    uploads = Uploads()
    param = torch.empty(6, 4)
    for rows, part in ((param[:2], parts[0]), (param[2:], parts[1])):
        rows.copy_(part)
        uploads.add(part, rows)
    assert uploads.host_of(param[:2]) is not None
    assert Uploads().host_of(param) is None  # nothing recorded
    host = uploads.host_of(param.t(), take=True)  # as record_uploads on contiguous()
    assert host is not None and torch.equal(host, param.t())
    model.weight_t = param.t().contiguous()
    uploads.add(host.contiguous(), model.weight_t)
    expected = torch.cat(parts).t()
    uploads.keep_for(model)
    assert [d.shape for d, _ in uploads.writes] == [(4, 6)]

    sleeper = SleepMode(CPU, uploads)
    sleeper.sleep(model, kv)
    assert all(e.writes for e in sleeper._weights if e.size == (4, 6))  # not read back
    sleeper.wake_up()
    assert torch.equal(model.weight_t, expected)


def test_half_precision_is_read_back_as_float32():
    model, kv = _model_and_kv()
    model.half_table = torch.randn(5).half()
    before = model.half_table.clone()
    sleeper = SleepMode(CPU)
    sleeper.sleep(model, kv)
    assert sleeper.read_back > 0
    hosts = [e.host for e in sleeper._weights if e.dtype == torch.float16]
    assert [h.dtype for h in hosts] == [torch.float32]
    sleeper.wake_up()
    assert model.half_table.dtype == torch.float16 and torch.equal(model.half_table, before)


def test_reused_host_buffer_is_read_back():
    model, kv = _model_and_kv()
    buffer = torch.randn(4)
    uploads = Uploads()
    model.proj.bias.copy_(buffer)
    uploads.add(buffer, model.proj.bias)
    model.table[:4].copy_(buffer)
    uploads.add(buffer, model.table)  # same host buffer, second storage
    bias = model.proj.bias.clone()
    buffer.zero_()
    sleeper = SleepMode(CPU, uploads)
    sleeper.sleep(model, kv)
    sleeper.wake_up()
    assert torch.equal(model.proj.bias, bias)


def test_copy_without_storage_is_not_recorded():
    """A copy traced while the model loads (a compiled device copy writing back a mutated
    input) runs on tensors without storage: it is skipped, not recorded."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

    uploads = Uploads()
    with record_uploads(uploads), FakeTensorMode():
        src = torch.empty(4, 8, device="spyre")
        dst = torch.empty(4, 8, device="spyre")
        with FunctionalTensorMode():
            FunctionalTensor.to_functional(dst).copy_(FunctionalTensor.to_functional(src))
    assert uploads.writes == []


def test_platform_reports_sleep_mode():
    assert TorchSpyrePlatform().is_sleep_mode_available()

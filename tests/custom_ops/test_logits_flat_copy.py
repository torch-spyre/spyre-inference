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

"""SPYRE_LOGITS_FLAT_COPY: the logits cross to the host as one dense row and are viewed back."""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference import envs
from spyre_inference.custom_ops import logits_processor


def _switch(monkeypatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("SPYRE_LOGITS_FLAT_COPY", raising=False)
    else:
        monkeypatch.setenv("SPYRE_LOGITS_FLAT_COPY", value)
    envs.clear_env_cache()


def _record_copies(monkeypatch) -> list[tuple[int, ...]]:
    copies: list[tuple[int, ...]] = []

    def fake_convert(tensor, device=None, **kwargs):
        copies.append(tuple(tensor.shape))
        return torch.arange(tensor.numel(), dtype=torch.float16).reshape(tensor.shape)

    monkeypatch.setattr(logits_processor, "convert", fake_convert)
    monkeypatch.setattr(logits_processor, "_flat_copy_fn", lambda: lambda t: t.reshape(-1))
    return copies


@pytest.mark.parametrize("value", [None, "0"])
def test_off_copies_the_logits_as_they_are(monkeypatch, value):
    _switch(monkeypatch, value)
    copies = _record_copies(monkeypatch)
    out = logits_processor.logits_to_host(torch.empty(3, 128, dtype=torch.float16, device="meta"))
    assert copies == [(3, 128)]
    assert out.shape == (3, 128)


def test_on_copies_one_flat_row_and_views_it_back(monkeypatch):
    _switch(monkeypatch, "1")
    copies = _record_copies(monkeypatch)
    out = logits_processor.logits_to_host(torch.empty(3, 128, dtype=torch.float16, device="meta"))
    assert copies == [(384,)]
    assert out.shape == (3, 128)
    assert torch.equal(out[1], torch.arange(128, 256, dtype=torch.float16))


@pytest.mark.parametrize(
    "logits", [torch.zeros(3, 128, dtype=torch.float16), torch.empty(128, device="meta")]
)
def test_on_leaves_host_and_1d_tensors_alone(monkeypatch, logits):
    _switch(monkeypatch, "1")
    copies = _record_copies(monkeypatch)
    logits_processor.logits_to_host(logits)
    assert copies == [tuple(logits.shape)]


@pytest.mark.parametrize("rows", [1, 7, 64])
@pytest.mark.parametrize("vocab", [128, 49216, 262144])
def test_the_flat_copy_matches_the_plain_copy_on_the_card(monkeypatch, rows, vocab):
    if not spyre_available():
        pytest.skip("needs a Spyre card")
    _switch(monkeypatch, "1")
    g = torch.Generator().manual_seed(rows * vocab)
    logits = (torch.randn(rows, vocab, generator=g) * 4).half().to("spyre")
    out = logits_processor.logits_to_host(logits)
    assert out.device.type == "cpu" and out.shape == (rows, vocab) and out.is_contiguous()
    assert torch.equal(out, logits.cpu())

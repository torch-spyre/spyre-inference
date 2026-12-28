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

"""MRV2 device greedy: the ``sample`` hook and the runner override."""

from types import SimpleNamespace

import pytest
import torch
import vllm.v1.worker.gpu.input_batch as vllm_input_batch

from spyre_inference.v1.sample import device_greedy as dg
from spyre_inference.v1.sample import device_verify as dv
from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2


def _step():
    seen: dict = {}

    def compute_greedy_ids(hidden_states):
        seen["hidden_states"] = hidden_states
        return torch.tensor([3, 11, 0])

    runner = SimpleNamespace(
        model=SimpleNamespace(compute_greedy_ids=compute_greedy_ids),
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.tensor([4, 4, 4]))),
    )
    input_batch = SimpleNamespace(
        num_reqs=3,
        logits_indices=torch.tensor([1, 3, 4]),
        seq_lens=torch.tensor([5, 6, 7], dtype=torch.int32),
        cu_num_logits=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        idx_mapping=torch.tensor([0, 1, 2], dtype=torch.int32),
    )
    return runner, input_batch, seen


def test_sample_returns_the_ids_in_the_shape_the_sampler_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, input_batch, seen = _step()
    calls: list = []

    def fake_counts(num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len):
        calls.append((num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len))
        return num_sampled, torch.zeros_like(num_sampled)

    monkeypatch.setattr(vllm_input_batch, "get_num_sampled_and_rejected", fake_counts)
    hidden_states = torch.arange(10, dtype=torch.float32).reshape(5, 2)

    output, num_sampled, num_rejected = dg.sample(runner, hidden_states, input_batch)

    assert torch.equal(seen["hidden_states"], hidden_states[input_batch.logits_indices])
    assert output.sampled_token_ids.dtype == torch.int64
    assert output.sampled_token_ids.shape == (3, 1)
    assert output.sampled_token_ids.flatten().tolist() == [3, 11, 0]
    assert output.logprobs_tensors is None and output.num_nans is None
    assert output.num_sampled is num_sampled and output.num_rejected is num_rejected
    ((num_ones, seq_lens, cu_num_logits, idx_mapping, prefill_len),) = calls
    assert num_ones.tolist() == [1, 1, 1] and num_ones.dtype == seq_lens.dtype
    assert seq_lens is input_batch.seq_lens
    assert cu_num_logits is input_batch.cu_num_logits
    assert idx_mapping is input_batch.idx_mapping
    assert prefill_len is runner.req_states.prefill_len.gpu


def test_runner_takes_the_device_path_only_when_eligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = object.__new__(SpyreModelRunnerV2)
    marker = (object(), object(), object())
    monkeypatch.setattr(dg, "sample", lambda *args: marker)

    monkeypatch.setattr(dg, "eligible", lambda *args: True)
    assert runner.sample(torch.zeros(1, 1), object(), None) is marker

    host = (object(), object(), object())
    monkeypatch.setattr(dg, "eligible", lambda *args: False)
    # The verify path's gate would read a bare runner's flags; this test isolates
    # greedy's routing, so it stays off.
    monkeypatch.setattr(dv, "refusal_reason", lambda *args: "a test refusal")
    monkeypatch.setattr(
        SpyreModelRunnerV2.__mro__[1], "sample", lambda self, *args: host, raising=False
    )
    assert runner.sample(torch.zeros(1, 1), object(), None) is host

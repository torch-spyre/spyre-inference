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

"""Upstream's V2 SuffixSpeculator, run as Spyre runs it: on host tensors, with its
Triton kernels bound to the host implementations by kernels.bind()."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spyre_inference.v1.worker.spyre import kernels

K = 3
MAX_REQS = 4
MAX_LEN = 64


@pytest.fixture()
def speculator():
    kernels.bind(force_host=True)
    try:
        from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator

        vllm_config = SimpleNamespace(
            speculative_config=SimpleNamespace(
                num_speculative_tokens=K,
                suffix_decoding_max_tree_depth=8,
                suffix_decoding_corpus_tokens=1024,
                suffix_decoding_max_cached_requests=10000,
                enable_adaptive_verification=False,
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=MAX_REQS),
            model_config=SimpleNamespace(max_model_len=MAX_LEN),
        )
        req_states = SimpleNamespace(
            all_token_ids=SimpleNamespace(gpu=torch.zeros(MAX_REQS, MAX_LEN, dtype=torch.int32)),
            total_len=SimpleNamespace(gpu=torch.zeros(MAX_REQS, dtype=torch.int32)),
            prompt_len=SimpleNamespace(np=np.zeros(MAX_REQS, dtype=np.int32)),
            req_id_to_index={},
        )
        yield SuffixSpeculator(vllm_config, torch.device("cpu"), req_states)
    finally:
        kernels.unbind()


def _put(spec, slot: int, tokens: list[int], prompt_len: int, req_id: str) -> None:
    states = spec.req_states
    states.all_token_ids.gpu[slot, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
    states.total_len.gpu[slot] = len(tokens)
    states.prompt_len.np[slot] = prompt_len
    states.req_id_to_index[req_id] = slot


def _propose(spec, slots: list[int], num_sampled: list[int]):
    batch = SimpleNamespace(num_reqs=len(slots), idx_mapping=torch.tensor(slots, dtype=torch.int32))
    # Indexed by slot, like req_states.last_sampled_tokens.
    states = spec.req_states
    last = torch.zeros(MAX_REQS, 1, dtype=torch.int64)
    for s in slots:
        last[s] = states.all_token_ids.gpu[s, states.total_len.gpu[s] - 1]
    drafts = spec.propose(
        batch,
        None,
        None,
        None,
        None,
        torch.tensor(num_sampled, dtype=torch.int32),
        torch.zeros(len(slots), dtype=torch.int32),
        last,
        None,
        None,
        None,
    )
    return drafts.tolist(), spec.num_valid[: len(slots)].tolist()


def test_drafts_from_own_history_filler_and_partial_prefill(speculator):
    # Slot 0 ends in "1 2", which occurred before and was followed by "3 9 1".
    _put(speculator, 0, [5, 6, 7, 8, 1, 2, 3, 9, 1, 2], 4, "a")
    # No repeat: every slot is filler (the last sampled token).
    _put(speculator, 1, [10, 11, 12, 13], 2, "b")
    # Same history as slot 0, but still prefilling: nothing sampled, nothing drafted.
    _put(speculator, 2, [5, 6, 7, 8, 1, 2, 3, 9, 1, 2], 10, "c")
    drafts, num_valid = _propose(speculator, [0, 1, 2], [1, 1, 0])
    assert drafts == [[3, 9, 1], [13, 13, 13], [2, 2, 2]]
    assert num_valid == [K, 0, 0]


def test_a_finished_response_drafts_for_a_new_request_until_reset(speculator):
    _put(speculator, 0, [5, 6, 7, 8, 1, 2, 3, 9, 1, 2], 4, "a")
    speculator.on_requests_finished(["a"])
    # A new request whose tail "7 8 1 2" only occurs in the finished response.
    _put(speculator, 1, [20, 21, 7, 8, 1, 2], 4, "b")
    assert _propose(speculator, [1], [1]) == ([[3, 9, 1]], [K])

    # Runs after the warmup requests: their responses must not draft for real ones.
    speculator.reset_state()
    assert _propose(speculator, [1], [1]) == ([[2, 2, 2]], [0])

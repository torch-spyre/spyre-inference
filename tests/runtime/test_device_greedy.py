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

"""Device greedy argmax, checked on CPU against ``torch.argmax``.

The card path is the same function; torch-spyre #5901 runs ``argmax`` on the
device with PyTorch tie and NaN rules. Eligibility is checked
against fakes shaped like the MRV2 sampler state.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spyre_inference.v1.sample import device_greedy as dg

VOCAB = 128
PADDED = 192
MAX_REQS = 8


def _runner(
    *,
    temperature: tuple[float, ...] = (0.0, 0.0, 0.0),
    ready: bool = True,
    tp: int = 1,
    pp: int = 1,
    speculator: object | None = None,
    batch_sharder: object | None = None,
    needs_processing: tuple[int, ...] = (),
    logprobs_dims: tuple[int, int] | None = None,
    has_needs_attr: bool = True,
    sampler_flags: dict | None = None,
) -> SimpleNamespace:
    temps = np.zeros(MAX_REQS, dtype=np.float32)
    temps[: len(temperature)] = temperature
    needs = np.zeros(MAX_REQS, dtype=bool)
    needs[list(needs_processing)] = True
    sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(temperature=SimpleNamespace(np=temps)),
        get_logprobs_dims=lambda idx: logprobs_dims,
        trace_replay_state=None,
        return_sampling_mask=False,
        compute_nans=False,
    )
    vars(sampler).update(sampler_flags or {})
    if has_needs_attr:
        sampler.needs_logits_processing = needs
    return SimpleNamespace(
        device_greedy_ready=ready,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=pp)
        ),
        speculator=speculator,
        batch_sharder=batch_sharder,
        sampler=sampler,
    )


def _batch(idx: tuple[int, ...] = (0, 1, 2), structured: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        num_reqs=len(idx),
        idx_mapping_np=np.array(idx),
        has_structured_output_reqs=structured,
    )


def test_all_greedy_batch_is_eligible() -> None:
    assert dg.eligible(_runner(), _batch(), None)


def test_random_or_mixed_batch_stays_on_the_host() -> None:
    assert not dg.eligible(_runner(temperature=(0.8, 0.8, 0.8)), _batch(), None)
    assert not dg.eligible(_runner(temperature=(0.0, 0.7, 0.0)), _batch(), None)


def test_only_the_requests_in_the_step_are_read() -> None:
    runner = _runner(temperature=(0.0, 0.0, 0.0, 0.9), needs_processing=(3,))
    assert dg.eligible(runner, _batch((0, 1, 2)), None)
    assert not dg.eligible(runner, _batch((0, 3)), None)


def test_not_armed_or_empty_step_stays_on_the_host() -> None:
    assert not dg.eligible(_runner(ready=False), _batch(), None)
    assert not dg.eligible(_runner(), _batch(()), None)


@pytest.mark.parametrize("tp", [2, 4])
def test_tensor_parallel_is_eligible(tp: int) -> None:
    assert dg.eligible(_runner(tp=tp), _batch(), None)


@pytest.mark.parametrize("tp", [2, 4])
def test_tensor_parallel_single_row_stays_on_the_host(tp: int) -> None:
    assert not dg.eligible(_runner(tp=tp), _batch((0,)), None)
    assert dg.eligible(_runner(tp=tp), _batch((0, 1)), None)
    # A single card has no host gather: one row takes the device path.
    assert dg.eligible(_runner(), _batch((0,)), None)


@pytest.mark.parametrize(
    "runner_kwargs",
    [
        {"pp": 2},
        {"speculator": object()},
        {"batch_sharder": object()},
    ],
)
def test_runner_features_that_read_the_logits_stay_on_the_host(runner_kwargs: dict) -> None:
    assert not dg.eligible(_runner(**runner_kwargs), _batch(), None)


def test_structured_output_stays_on_the_host() -> None:
    assert not dg.eligible(_runner(), _batch(), grammar_output=object())
    assert not dg.eligible(_runner(), _batch(structured=True), None)


def test_penalties_logit_bias_and_bad_words_stay_on_the_host() -> None:
    assert not dg.eligible(_runner(needs_processing=(1,)), _batch(), None)


def test_logprobs_stay_on_the_host() -> None:
    assert not dg.eligible(_runner(logprobs_dims=(5, 0)), _batch(), None)


@pytest.mark.parametrize(
    "flags",
    [{"trace_replay_state": object()}, {"return_sampling_mask": True}, {"compute_nans": True}],
)
def test_sampler_outputs_that_need_the_full_logits_stay_on_the_host(flags: dict) -> None:
    assert not dg.eligible(_runner(sampler_flags=flags), _batch(), None)


def test_a_sampler_without_the_processing_flag_fails_closed() -> None:
    assert not dg.eligible(_runner(has_needs_attr=False), _batch(), None)


def test_argmax_matches_cpu_including_ties_and_nan() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, VOCAB).half()
    assert torch.equal(dg.greedy_token_ids(logits, VOCAB), logits.argmax(dim=-1))

    logits = logits.clone()
    logits[0, 3] = logits[0].max() + 1
    logits[0, 90] = logits[0, 3]
    assert dg.greedy_token_ids(logits, VOCAB)[0] == 3

    logits = torch.randn(2, VOCAB).half()
    logits[1, 11] = float("nan")
    assert dg.greedy_token_ids(logits, VOCAB)[1] == 11


def test_padding_columns_cannot_win() -> None:
    logits = torch.randn(2, PADDED).half()
    logits[0, VOCAB + 4] = 100
    got = dg.greedy_token_ids(logits, VOCAB)
    assert got[0] == logits[0, :VOCAB].argmax()
    assert int(got.max()) < VOCAB


def _tp_ids(logits: torch.Tensor, tp: int, failed_rank: int | None = None) -> torch.Tensor:
    """What every rank gets from the TP path for ``[B, PADDED]`` logits split over ``tp``."""
    per_rank = PADDED // tp
    rows = logits.shape[0]
    gathered = []
    for rank in range(tp):
        start = rank * per_rank
        num_real = max(0, min(VOCAB, start + per_rank) - start)
        shard = logits[:, start : start + per_rank]

        def local(shard=shard, num_real=num_real, rank=rank):
            if rank == failed_rank:
                raise RuntimeError("DL16_TO_FP32")
            if num_real <= 0:
                return torch.full((rows,), float("-inf")), torch.zeros(rows, dtype=torch.int64)
            return dg.shard_max(shard, num_real)

        gathered.append(dg.pack_shard(local, start, rows))
    return dg.combine_shards(gathered, rows)


@pytest.mark.parametrize("tp", [2, 4])
def test_tp_shards_combine_to_the_full_vocab_argmax(tp: int) -> None:
    torch.manual_seed(0)
    logits = torch.randn(16, PADDED).half()
    logits[:, VOCAB:] = 100  # padding never wins
    assert torch.equal(_tp_ids(logits, tp), logits[:, :VOCAB].argmax(dim=-1))


@pytest.mark.parametrize("tp", [2, 4])
def test_tp_ties_and_nan_follow_torch_argmax(tp: int) -> None:
    per_rank = PADDED // tp
    logits = torch.randn(4, PADDED).half()
    logits[:, VOCAB:] = 0
    # Row 0: the same max on two ranks, the lower id wins.
    logits[0, per_rank + 1] = 50
    logits[0, 5] = 50
    # Row 1: NaN on a later rank beats a larger value on an earlier one.
    logits[1, 2] = 60
    logits[1, per_rank + 3] = float("nan")
    # Row 2: NaN on two ranks, the first one wins.
    logits[2, per_rank + 7] = float("nan")
    logits[2, 9] = float("nan")
    # Row 3: every logit -inf.
    logits[3] = float("-inf")
    expected = [5, per_rank + 3, 9, 0]
    assert logits[:, :VOCAB].float().argmax(dim=-1).tolist() == expected
    assert _tp_ids(logits, tp).tolist() == expected


def test_tp_rank_with_only_padding_cannot_win() -> None:
    """A vocab small enough that the last rank's shard is all padding."""
    logits = torch.full((2, PADDED), float("-inf")).half()
    logits[0, 3] = 1.0
    got = _tp_ids(logits, tp=PADDED // 32)  # 32 columns per rank, rank 4 and 5 all padding
    assert got.tolist() == [3, 0]


def test_tp_failure_on_one_rank_fails_every_rank() -> None:
    logits = torch.randn(2, PADDED).half()
    with pytest.raises(RuntimeError, match="tensor-parallel rank"):
        _tp_ids(logits, tp=2, failed_rank=1)


def _head(logits: torch.Tensor, ids: object = None, error: bool = False):
    """compute_logits as the logits processor answers it: ids under ``activated()``."""

    def compute_logits(hidden: torch.Tensor):
        if dg.sampling_active():
            if error:
                raise RuntimeError("DL16_TO_FP32")
            return logits.argmax(-1) if ids is None else ids
        return logits

    return compute_logits


def test_warm_and_check_accepts_ids_that_match_the_host_argmax() -> None:
    logits = torch.randn(4, VOCAB).half()
    assert dg.warm_and_check(_head(logits), torch.zeros(4, 2))


def test_warm_and_check_runs_on_distinct_rows() -> None:
    """The dummy batch repeats one token; each checked row needs its own argmax."""
    seen = []
    head = torch.randn(2, VOCAB)

    def compute_logits(hidden: torch.Tensor) -> torch.Tensor:
        seen.append(hidden)
        logits = hidden @ head
        return logits.argmax(-1) if dg.sampling_active() else logits

    assert dg.warm_and_check(compute_logits, torch.zeros(4, 2))
    assert not torch.equal(seen[0][0], seen[0][1])
    assert seen[0] is seen[1]


@pytest.mark.parametrize(
    "head_kwargs",
    [
        {"ids": torch.tensor([0, 1, 2, 3])},  # differs from the host argmax
        {"error": True},  # torch-spyre without the device argmax or the id copy
        {"ids": torch.zeros(4, VOCAB)},  # soft-cap or TP: full logits come back
    ],
)
def test_warm_and_check_keeps_the_host_sampler(head_kwargs: dict) -> None:
    logits = torch.randn(4, VOCAB).half()
    logits[:, 0:4] = -100.0
    assert not dg.warm_and_check(_head(logits, **head_kwargs), torch.zeros(4, 2))


def test_sampling_context_restores() -> None:
    assert not dg.sampling_active()
    with dg.activated():
        assert dg.sampling_active()
    assert not dg.sampling_active()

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

The card runs the same functions; torch-spyre #5901 gives its ``argmax`` PyTorch's tie
and NaN rules, and ``tests/custom_ops/test_parallel_lm_head.py`` runs them on the card.
Eligibility is checked against fakes shaped like the MRV2 sampler state.
"""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spyre_inference.custom_ops.logits_processor import SpyreLogitsProcessor
from spyre_inference.v1.sample import device_greedy as dg

VOCAB = 128
PADDED = 192
MAX_REQS = 8


def _runner(
    *,
    temperature: tuple[float, ...] = (0.0, 0.0, 0.0),
    ready: bool = True,
    tp: int = 1,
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
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=tp)),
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


_PROCESSOR = SimpleNamespace(org_vocab_size=VOCAB)
_argmax = partial(SpyreLogitsProcessor._argmax.__wrapped__, _PROCESSOR)


def argmax(logits: torch.Tensor) -> torch.Tensor:
    real_columns = SpyreLogitsProcessor._real_columns(SimpleNamespace(), logits, VOCAB)
    return _argmax(logits, real_columns)


_shard_argmax = partial(SpyreLogitsProcessor._shard_argmax.__wrapped__, _PROCESSOR)


def shard_argmax(logits: torch.Tensor, num_real: int) -> tuple[torch.Tensor, torch.Tensor]:
    real_columns = SpyreLogitsProcessor._real_columns(SimpleNamespace(), logits, num_real)
    return _shard_argmax(logits, real_columns)


def test_argmax_matches_cpu_including_ties_and_nan() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, VOCAB).half()
    assert torch.equal(argmax(logits), logits.argmax(dim=-1))

    logits = logits.clone()
    logits[0, 3] = logits[0].max() + 1
    logits[0, 90] = logits[0, 3]
    assert argmax(logits)[0] == 3

    logits = torch.randn(2, VOCAB).half()
    logits[1, 11] = float("nan")
    logits[1, 40] = float("nan")
    assert argmax(logits)[1] == 11


def test_padding_columns_cannot_win() -> None:
    logits = torch.randn(3, PADDED).half()
    logits[0, VOCAB + 4] = 100
    logits[1, VOCAB + 2] = float("nan")  # NaN in a pad column is not the row's NaN
    logits[2, :VOCAB] = float("-inf")  # every real logit -inf: the first real id
    got = argmax(logits)
    assert got.tolist() == logits[:, :VOCAB].float().argmax(dim=-1).tolist()
    assert got[2] == 0


def test_shard_argmax_flags_nan_in_the_value() -> None:
    logits = torch.randn(3, PADDED).half()
    logits[0, 7] = float("nan")
    logits[1, VOCAB + 1] = float("nan")  # padding: not this shard's real columns
    logits[2] = float("-inf")
    values, ids = shard_argmax(logits, VOCAB)
    assert values[0].isnan() and ids[0] == 7
    assert values[1] == logits[1, :VOCAB].max() and ids[1] == logits[1, :VOCAB].argmax()
    assert values[2] == float("-inf") and ids[2] == 0


def _tp_ids(logits: torch.Tensor, tp: int, failed_rank: int | None = None) -> torch.Tensor:
    """What every rank gets from the TP path for ``[B, PADDED]`` logits split over ``tp``."""
    per_rank = PADDED // tp
    rows = logits.shape[0]
    gathered = []
    for rank in range(tp):
        start = rank * per_rank
        num_real = min(VOCAB, start + per_rank) - start
        shard = logits[:, start : start + per_rank]

        def local(shard=shard, num_real=num_real, rank=rank):
            if rank == failed_rank:
                raise RuntimeError("DL16_TO_FP32")
            if num_real <= 0:
                return torch.full((rows,), float("-inf")), torch.zeros(rows, dtype=torch.int64)
            return shard_argmax(shard, num_real)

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


@pytest.mark.parametrize(
    ("scale", "soft_cap", "logits_as_input", "supported"),
    [
        (1.0, None, False, True),
        (0.5, None, False, True),
        (1.0 / 16, None, False, True),
        (1.0 / 6, None, False, False),  # the fp16 multiply rounds
        (2.0, None, False, False),  # can overflow
        (0.0, None, False, False),
        (1.0, 30.0, False, True),  # the cap is applied on card
        (1.0, None, True, False),
    ],
)
def test_unsupported_reason_names_what_keeps_the_device_paths_off(
    scale: float, soft_cap: float | None, logits_as_input: bool, supported: bool
) -> None:
    processor = SimpleNamespace(scale=scale, soft_cap=soft_cap, logits_as_input=logits_as_input)
    assert (SpyreLogitsProcessor.unsupported_reason(processor, False) is None) is supported
    # The verify reductions additionally need the raw logits to be the final ones.
    assert (SpyreLogitsProcessor.unsupported_reason(processor, True) is None) is (
        supported and scale == 1.0
    )


def test_the_supported_gates_read_the_named_reason() -> None:
    """One source: flipping the reason flips both gates with it."""
    processor = object.__new__(SpyreLogitsProcessor)
    processor.logits_as_input = False
    processor.soft_cap = None
    processor.scale = 1.0
    assert processor.greedy_supported() and processor.reductions_supported()
    # A soft-cap no longer refuses: the device paths apply the cap on card.
    processor.soft_cap = 30.0
    assert processor.greedy_supported() and processor.reductions_supported()
    processor.soft_cap = None
    processor.scale = 0.5
    assert processor.greedy_supported() and not processor.reductions_supported()


class _Processor(SpyreLogitsProcessor):
    """A processor built without the vLLM config context, for ``model_supported``."""

    def __init__(self, *, scale: float = 1.0) -> None:
        self.scale = scale
        self.soft_cap = None
        self.logits_as_input = False


def _model(name: str = "LlamaForCausalLM", supported: bool = True, **attrs) -> object:
    attrs.setdefault("lm_head", object())
    attrs.setdefault(
        "logits_processor", _Processor() if supported else _Processor(scale=2.0)
    )
    return type(name, (), attrs)()


def test_model_supported_for_listed_architectures() -> None:
    assert dg.model_supported(_model())
    assert dg.model_supported(_model("SpyreGemma4ForCausalLM"))


@pytest.mark.parametrize(
    "model",
    [
        _model("SomeOtherForCausalLM"),  # compute_logits may do more than the processor
        _model(supported=False),
        _model(lm_head=None),
        _model(logits_processor=SimpleNamespace(greedy_supported=lambda: True)),
    ],
)
def test_model_supported_fails_closed(model: object) -> None:
    assert not dg.model_supported(model)


@pytest.mark.parametrize(
    "model",
    [
        _model(),
        _model("SpyreGemma4ForCausalLM"),
        _model("SomeOtherForCausalLM"),
        _model(supported=False),
        _model(lm_head=None),
        _model(logits_processor=SimpleNamespace(greedy_supported=lambda: True)),
    ],
)
def test_unsupported_reason_agrees_with_model_supported(model: object) -> None:
    """The named gate and the boolean gate read the same conditions."""
    reason = dg.unsupported_reason(model)
    assert (reason is None) is dg.model_supported(model)
    if not dg.model_supported(model):
        assert isinstance(reason, str) and reason

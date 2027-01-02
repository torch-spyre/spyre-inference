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

"""Lever #6 unit 3: the serving wiring for on-card verify reductions.

``device_verify`` intercepts a spec-decode verify step in
``SpyreModelRunnerV2.sample``: the lm_head projects on the card, unit 1's reductions
replace the full-logits D2H, and unit 2's kernel decides acceptance from them, with
the requests the card cannot finish served by the existing full-input kernels.

These tests hold that wiring to the contract the units below it established:
eligibility fails closed on every branch that needs the full logits (fakes shaped
like the MRV2 sampler state, as ``test_device_greedy.py``); the parity gate runs the
same seeded step through the existing full path -- upstream ``rejection_sample``
over the whole logits, the kernels ``bind()`` serves -- and the reduced path, and
asserts identical tokens and ``num_sampled``; the fallback slicing re-runs an
undecidable request's own rows through the full-input kernels; and the row transfer
the fallback rests on stays the clone-first form the pod probe measured.

The kernel-backed tests skip until the csrc extension is built; the transfer test
needs the card. Everything else runs on CPU.
"""

import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

from spyre_inference.custom_ops.logits_processor import SpyreLogitsProcessor
from spyre_inference.custom_ops.utils import convert
from spyre_inference.v1.sample import device_random, device_reductions
from spyre_inference.v1.sample import device_verify as dv
from spyre_inference.v1.sample.sampling_kernels import has_sampling_kernels
from spyre_inference.v1.worker.spyre import model_wrapper
from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2

TOPK = device_reductions.TOPK
STEPS = 5
MAX_REQS = 8
HIDDEN = 32
VOCAB = 1088
# The crafted decisions sit 5% past the drawn uniform in log space: past the ~1e-6
# fp32 window between the two paths' LSE computations and the fp16 rounding of the
# card's reductions alike, well inside any stream or q shift.
MARGIN = 0.05

requires_kernels = pytest.mark.skipif(
    not has_sampling_kernels() or not hasattr(torch.ops._spyre_C, "mrv2_reduced_rejection"),
    reason="csrc/ sampling kernels are not built or predate mrv2_reduced_rejection",
)


@pytest.fixture(scope="module")
def _host_kernels():
    """Both the reference and the wiring drive upstream rejection kernels, whose
    Triton launch sites bind() replaces with the csrc host ops."""
    from spyre_inference.v1.worker.spyre import kernels

    kernels.bind()
    yield
    kernels.unbind()


class _Processor(SpyreLogitsProcessor):
    """A processor built without the vLLM config context, as test_device_greedy's."""

    def __init__(self, org_vocab_size: int = VOCAB, *, scale: float = 1.0) -> None:
        self.org_vocab_size = org_vocab_size
        self.head_dtype = None
        self.scale = scale
        self.soft_cap = None
        self.logits_as_input = False


def _head(rows: torch.Tensor) -> SimpleNamespace:
    """A TP1 lm_head behind the quant-method interface ``_apply_head`` calls: it
    hands out the seeded logits table's first rows. A matmul cannot be crafted (a
    row of -inf has no hidden state), and the crafted two-token rows are what keep
    the sampled decisions deterministic, so the head serves the table both paths
    reduce -- the projection itself is unit 1's tested territory."""
    return SimpleNamespace(
        tp_size=1,
        rows=rows,
        shard_indices=SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=rows.shape[1]),
        quant_method=SimpleNamespace(
            apply=lambda head, hidden, bias=None: head.rows[: hidden.shape[0]]
        ),
    )


def _model(
    name: str = "LlamaForCausalLM", *, rows: torch.Tensor | None = None, processor=None
) -> Any:
    """A causal LM named into ``PLAIN_COMPUTE_LOGITS``, whose compute_logits is
    exactly the logits processor over the lm_head this path calls directly. The
    default head is inert; only the fakes that never run it use it."""
    if rows is None:
        rows = torch.zeros(8, VOCAB, dtype=torch.float16)
    attrs = {"lm_head": _head(rows)}
    if processor is not None:
        attrs["logits_processor"] = processor
    else:
        attrs["logits_processor"] = _Processor()
    return type(name, (), attrs)()


# --------------------------------------------------------------- eligibility


def _gate_sampler(
    *,
    needs: tuple[int, ...] = (),
    logprobs_dims: Any = None,
    flags: dict | None = None,
    has_needs_attr: bool = True,
    temperature: float | tuple[float, ...] = 0.0,
    top_k: int | None = None,
    top_p: float = 1.0,
    min_p: float = 0.0,
    may_mask: tuple[int, ...] = (),
    vocab_size: int = 64,
) -> SimpleNamespace:
    processing = np.zeros(MAX_REQS, dtype=bool)
    processing[list(needs)] = True
    if isinstance(temperature, tuple):
        temperatures = np.ones(MAX_REQS, dtype=np.float32)
        temperatures[: len(temperature)] = temperature
    else:
        temperatures = np.full(MAX_REQS, temperature, dtype=np.float32)
    states = SimpleNamespace(
        vocab_size=vocab_size,
        temperature=SimpleNamespace(np=temperatures),
        top_k=SimpleNamespace(np=np.full(MAX_REQS, top_k or vocab_size, dtype=np.int32)),
        top_p=SimpleNamespace(np=np.full(MAX_REQS, top_p, dtype=np.float32)),
        min_p=SimpleNamespace(np=np.full(MAX_REQS, min_p, dtype=np.float32)),
    )
    masked = np.zeros(MAX_REQS, dtype=bool)
    masked[list(may_mask)] = True
    sampler = SimpleNamespace(
        get_logprobs_dims=lambda idx: logprobs_dims,
        trace_replay_state=None,
        return_sampling_mask=False,
        compute_nans=False,
        sampling_states=states,
        may_mask_logits=masked,
    )
    if has_needs_attr:
        sampler.needs_logits_processing = processing
    vars(sampler).update(flags or {})
    return sampler


_ABSENT = object()
_PRESENT = object()


def _gate_runner(
    *,
    ready: bool = True,
    speculator: Any = _PRESENT,
    rejection_sampler: Any = _PRESENT,
    batch_sharder: Any = None,
    sampler: Any = _ABSENT,
    tp: int = 1,
    masked_token_ids: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        device_reductions_ready=ready,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=tp),
            speculative_config=SimpleNamespace(
                rejection_sample_method="standard", enable_adaptive_verification=False
            ),
        ),
        speculator=None if speculator is _ABSENT else speculator,
        rejection_sampler=None if rejection_sampler is _ABSENT else rejection_sampler,
        batch_sharder=batch_sharder,
        sampler=_gate_sampler() if sampler is _ABSENT else sampler,
        masked_token_ids=masked_token_ids,
    )


def _gate_batch(
    *, num_reqs: int = 3, drafts: int = STEPS, structured: bool = False
) -> SimpleNamespace:
    return SimpleNamespace(
        num_reqs=num_reqs,
        num_draft_tokens=drafts,
        has_structured_output_reqs=structured,
        idx_mapping_np=np.arange(num_reqs),
    )


def test_a_verify_step_is_eligible() -> None:
    assert dv.eligible(_gate_runner(), _gate_batch(), None) is True


def test_not_armed_stays_on_the_host() -> None:
    # The flag folds the kill switch and the warmup outcome: neither leaves the
    # reduced path armed.
    assert not dv.eligible(_gate_runner(ready=False), _gate_batch(), None)


def test_an_empty_step_stays_on_the_host() -> None:
    assert not dv.eligible(_gate_runner(), _gate_batch(num_reqs=0), None)


def test_a_plain_decode_step_stays_on_the_host() -> None:
    # num_draft_tokens == 0: not a verify step, upstream's own branch condition.
    assert not dv.eligible(_gate_runner(), _gate_batch(drafts=0), None)


def test_without_a_rejection_sampler_stays_on_the_host() -> None:
    assert not dv.eligible(_gate_runner(rejection_sampler=None), _gate_batch(), None)


def test_without_a_speculator_stays_on_the_host() -> None:
    # The inverse of device_greedy's gate: this path exists for spec decode.
    assert not dv.eligible(_gate_runner(speculator=None), _gate_batch(), None)


def test_watermarking_stays_on_the_host() -> None:
    # The full path's rejection kernels raise on a watermark key; this path would
    # silently serve unwatermarked tokens, so it keeps the loud failure.
    runner = _gate_runner(rejection_sampler=SimpleNamespace(watermark_key=7))
    assert not dv.eligible(runner, _gate_batch(), None)


def test_masked_token_ids_stay_on_the_host() -> None:
    # The host path masks the configured token ids out of the logits before sampling.
    runner = _gate_runner(masked_token_ids=torch.tensor([1, 2]))
    assert not dv.eligible(runner, _gate_batch(), None)
    assert dv.eligible(_gate_runner(masked_token_ids=None), _gate_batch(), None)


def test_model_supported_for_listed_architectures() -> None:
    assert dv.model_supported(_model())
    assert dv.model_supported(_model("SpyreGemma4ForCausalLM"))


@pytest.mark.parametrize(
    "model",
    [
        _model("SomeOtherForCausalLM"),  # compute_logits may do more than the processor
        type("LlamaForCausalLM", (), {"logits_processor": _Processor()})(),  # no lm_head
        _model(processor=SimpleNamespace(reductions_supported=lambda: True)),
        _model(processor=_Processor(scale=0.5)),  # a power-of-two scale keeps the
        # argmax but moves every logprob the rejection test compares
    ],
)
def test_model_supported_fails_closed(model: Any) -> None:
    assert not dv.model_supported(model)


def test_unsupported_reason_agrees_with_model_supported() -> None:
    """The named gate and the boolean gate read the same conditions, and the
    Gemma soft-cap arms: the device paths apply the cap on card."""
    supported = _model(processor=_Processor())
    assert dv.unsupported_reason(supported) is None
    assert dv.model_supported(supported)
    scaled = _model(processor=_Processor(scale=0.5))
    assert dv.unsupported_reason(scaled) == "the logit scale is 0.5"
    assert not dv.model_supported(scaled)
    capped = _model(processor=_Processor())
    capped.logits_processor.soft_cap = 30.0
    assert dv.unsupported_reason(capped) is None
    assert dv.model_supported(capped)


def test_sample_announces_its_first_served_step(monkeypatch) -> None:
    monkeypatch.setattr(dv, "_first_step_logged", False)
    monkeypatch.setattr(dv, "_sample", lambda runner, hidden, batch: "sampled")
    lines: list[str] = []
    monkeypatch.setattr(dv.logger, "info", lambda msg, *args: lines.append(msg % args))
    assert dv.sample(object(), torch.zeros(1), None) == "sampled"
    assert dv.sample(object(), torch.zeros(1), None) == "sampled"
    assert lines == ["Device verify sampling served its first step."]


def test_a_batch_sharder_stays_on_the_host() -> None:
    assert not dv.eligible(_gate_runner(batch_sharder=object()), _gate_batch(), None)


def test_grammar_stays_on_the_host() -> None:
    # The grammar bitmask edits the full logits in place; the reductions never see it.
    assert not dv.eligible(_gate_runner(), _gate_batch(), object())


def test_structured_output_stays_on_the_host() -> None:
    assert not dv.eligible(_gate_runner(), _gate_batch(structured=True), None)


def test_tensor_parallel_single_row_stays_on_the_host() -> None:
    # The reductions meet in a host all_gather; one row is not worth the sync.
    assert not dv.eligible(_gate_runner(tp=4), _gate_batch(num_reqs=1), None)


def test_tensor_parallel_is_eligible_from_two_rows() -> None:
    assert dv.eligible(_gate_runner(tp=4), _gate_batch(num_reqs=2), None) is True


def test_no_sampler_stays_on_the_host() -> None:
    assert not dv.eligible(_gate_runner(sampler=None), _gate_batch(), None)


@pytest.mark.parametrize(
    "flags",
    [
        {"trace_replay_state": object()},
        {"return_sampling_mask": True},
        {"compute_nans": True},
    ],
)
def test_sampler_outputs_that_need_the_full_logits_stay_on_the_host(flags: dict) -> None:
    assert not dv.eligible(_gate_runner(sampler=_gate_sampler(flags=flags)), _gate_batch(), None)


def test_logprobs_stay_on_the_host() -> None:
    runner = _gate_runner(sampler=_gate_sampler(logprobs_dims=(1, 0)))
    assert not dv.eligible(runner, _gate_batch(), None)


def test_temperature_only_and_mixed_rows_are_eligible() -> None:
    # A plain temperature draw needs needs_logits_processing set exactly when
    # temperature is neither 0 nor 1; mixed greedy and sampled rows are one group.
    assert dv.eligible(
        _gate_runner(sampler=_gate_sampler(temperature=0.6, needs=(0, 1, 2))), _gate_batch(), None
    )
    assert dv.eligible(
        _gate_runner(sampler=_gate_sampler(temperature=(0.0, 0.8, 1.0), needs=(1,))),
        _gate_batch(),
        None,
    )
    assert dv.eligible(_gate_runner(sampler=_gate_sampler(temperature=1.0)), _gate_batch(), None)


def test_truncation_and_processors_stay_on_the_host() -> None:
    for sampler in (
        _gate_sampler(temperature=0.8, top_k=8, needs=(0, 1, 2)),
        _gate_sampler(temperature=0.8, top_p=0.9, needs=(0, 1, 2)),
        _gate_sampler(temperature=0.8, min_p=0.1, needs=(0, 1, 2)),
        _gate_sampler(temperature=0.8, needs=(0, 1, 2), may_mask=(1,)),
    ):
        assert not dv.eligible(_gate_runner(sampler=sampler), _gate_batch(), None)


def test_penalties_logit_bias_and_bad_words_stay_on_the_host() -> None:
    runner = _gate_runner(sampler=_gate_sampler(temperature=0.8, needs=(0, 1, 2), may_mask=(1,)))
    assert not dv.eligible(runner, _gate_batch(), None)


def test_a_sampler_without_the_processing_flag_fails_closed() -> None:
    runner = _gate_runner(sampler=_gate_sampler(has_needs_attr=False))
    assert not dv.eligible(runner, _gate_batch(), None)


@pytest.mark.parametrize("flags", [{"sampling_states": None}, {"may_mask_logits": None}])
def test_a_sampler_without_its_gate_state_fails_closed(flags: dict) -> None:
    runner = _gate_runner(sampler=_gate_sampler(flags=flags))
    assert not dv.eligible(runner, _gate_batch(), None)


@pytest.mark.parametrize("temperature", [float("nan"), float("inf"), -0.5])
def test_invalid_temperatures_stay_on_the_host(temperature: float) -> None:
    runner = _gate_runner(sampler=_gate_sampler(temperature=temperature))
    assert not dv.eligible(runner, _gate_batch(), None)
    assert "invalid temperature" in (dv.refusal_reason(runner, _gate_batch(), None) or "")


def test_without_a_speculative_config_stays_on_the_host() -> None:
    runner = _gate_runner()
    runner.vllm_config.speculative_config = None
    assert not dv.eligible(runner, _gate_batch(), None)


def test_a_nonstandard_rejection_method_stays_on_the_host() -> None:
    # The reduced kernel has no synthetic-rates arm.
    runner = _gate_runner()
    runner.vllm_config.speculative_config.rejection_sample_method = "block"
    assert not dv.eligible(runner, _gate_batch(), None)


def test_adaptive_verification_stays_on_the_host() -> None:
    # It re-compacts the logits rows behind cu_num_logits' back.
    runner = _gate_runner()
    runner.vllm_config.speculative_config.enable_adaptive_verification = True
    assert not dv.eligible(runner, _gate_batch(), None)


# ---------------------------------------------------------- refusal naming (B5)


@pytest.mark.parametrize(
    "runner_kwargs,batch_kwargs,grammar,expected",
    [
        (dict(ready=False), dict(), None, "armed"),
        (dict(), dict(num_reqs=0), None, "armed"),
        (dict(), dict(drafts=0), None, "verify step"),
        (dict(rejection_sampler=None), dict(), None, "verify step"),
        (dict(speculator=None), dict(), None, "verify step"),
        (dict(rejection_sampler=SimpleNamespace(watermark_key=7)), dict(), None, "watermarked"),
        (dict(masked_token_ids=torch.tensor([1, 2])), dict(), None, "masked token ids"),
        (dict(batch_sharder=object()), dict(), None, "batch sharder"),
        (dict(), dict(), object(), "grammar"),
        (dict(), dict(structured=True), None, "structured-output"),
        (dict(tp=4), dict(num_reqs=1), None, "fewer rows"),
        (dict(sampler=None), dict(), None, "no sampler"),
        (
            dict(sampler=_gate_sampler(flags={"trace_replay_state": object()})),
            dict(),
            None,
            "trace replay",
        ),
        (
            dict(sampler=_gate_sampler(flags={"return_sampling_mask": True})),
            dict(),
            None,
            "sampling mask",
        ),
        (dict(sampler=_gate_sampler(flags={"compute_nans": True})), dict(), None, "NaN count"),
        (dict(sampler=_gate_sampler(needs=(1,))), dict(), None, "logits processing"),
        (dict(sampler=_gate_sampler(temperature=0.8, top_k=8)), dict(), None, "logits processing"),
        (
            dict(sampler=_gate_sampler(temperature=0.8, needs=(0, 1, 2), may_mask=(1,))),
            dict(),
            None,
            "logits processing",
        ),
        (dict(sampler=_gate_sampler(logprobs_dims=(1, 0))), dict(), None, "logprobs"),
    ],
)
def test_refusal_reason_names_the_refusing_condition(
    runner_kwargs, batch_kwargs, grammar, expected
) -> None:
    reason = dv.refusal_reason(_gate_runner(**runner_kwargs), _gate_batch(**batch_kwargs), grammar)
    assert reason is not None and expected in reason


def test_refusal_reason_is_none_exactly_when_eligible() -> None:
    assert dv.refusal_reason(_gate_runner(), _gate_batch(), None) is None
    assert dv.refusal_reason(_gate_runner(tp=4), _gate_batch(num_reqs=1), None) is not None
    runner = _gate_runner()
    runner.vllm_config.speculative_config.rejection_sample_method = "block"
    assert "rejection method" in dv.refusal_reason(runner, _gate_batch(), None)
    runner = _gate_runner()
    runner.vllm_config.speculative_config.enable_adaptive_verification = True
    assert "adaptive" in dv.refusal_reason(runner, _gate_batch(), None)


def test_unsupported_draft_logits_cache_is_refused() -> None:
    runner = _gate_runner(speculator=SimpleNamespace(draft_logits=object()))
    reason = dv.refusal_reason(runner, _gate_batch(), None)
    assert reason is not None and "draft logits" in reason
    sharded = SimpleNamespace(draft_logits=SimpleNamespace(values=object(), row_mapping=object()))
    assert "draft logits" in dv.refusal_reason(
        _gate_runner(speculator=sharded), _gate_batch(), None
    )
    replicated = SimpleNamespace(draft_logits=SimpleNamespace(values=object(), row_mapping=None))
    assert dv.refusal_reason(_gate_runner(speculator=replicated), _gate_batch(), None) is None


def test_note_refusal_logs_on_change_only(monkeypatch) -> None:
    monkeypatch.setattr(dv, "_last_refusal", None)
    monkeypatch.setattr(dv, "_refusals", 0)
    lines: list[str] = []
    monkeypatch.setattr(dv.logger, "info", lambda msg, *args: lines.append(msg % args))
    dv.note_refusal("reason A")
    dv.note_refusal("reason A")
    dv.note_refusal("reason A")
    dv.note_refusal("reason B")
    assert len(lines) == 2  # one line per transition, not per step
    assert "reason A" in lines[0] and "1 steps" in lines[0]
    assert "reason B" in lines[1] and "4 steps" in lines[1]


def test_the_runner_takes_the_reduced_path_only_when_eligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = object.__new__(SpyreModelRunnerV2)
    runner.device_greedy_ready = False  # a spec-decode engine never serves device greedy
    marker = (object(), object(), object())
    monkeypatch.setattr(dv, "sample", lambda *args: marker)

    monkeypatch.setattr(dv, "refusal_reason", lambda *args: None)
    assert runner.sample(torch.zeros(1, 1), object(), None) is marker

    host = (object(), object(), object())
    monkeypatch.setattr(dv, "refusal_reason", lambda *args: "a test refusal")
    monkeypatch.setattr(
        SpyreModelRunnerV2.__mro__[1], "sample", lambda self, *args: host, raising=False
    )
    assert runner.sample(torch.zeros(1, 1), object(), None) is host


def test_a_reduced_path_failure_falls_back_to_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The fail-closed contract: any failure inside _sample hands the step to
    # GPUModelRunner.sample (no grammar bitmask -- eligible() ruled one out),
    # so a card-path defect degrades to the host path instead of the step.
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    step = _serving_step(5, [STEPS])
    served: list[tuple[Any, Any, Any]] = []

    def _host(self, hidden, batch, grammar):
        served.append((hidden, batch, grammar))
        return "host"

    def _fail(*args):
        raise RuntimeError("the reduced path failed")

    monkeypatch.setattr(GPUModelRunner, "sample", _host)
    monkeypatch.setattr(dv, "_sample", _fail)
    assert dv.sample(step.runner, step.hidden, step.batch) == "host"
    assert served == [(step.hidden, step.batch, None)]


def test_agree_failed_is_the_min_of_the_ranks(monkeypatch) -> None:
    calls = []

    def all_reduce(flag, op=None, group=None):
        calls.append((float(flag), op, group))
        flag.fill_(min(float(flag), 0.0))  # a peer failed

    monkeypatch.setattr(dv, "get_tp_group", lambda: SimpleNamespace(cpu_group="tp-cpu"))
    monkeypatch.setattr(
        dv, "dist", SimpleNamespace(all_reduce=all_reduce, ReduceOp=SimpleNamespace(MIN="min"))
    )
    assert dv._agree_failed(False, 4) is True
    assert calls == [(1.0, "min", "tp-cpu")]


def test_agree_failed_on_a_single_card_skips_the_collective(monkeypatch) -> None:
    def no_tp_group():
        raise AssertionError("no collective on a single card")

    monkeypatch.setattr(dv, "get_tp_group", no_tp_group)
    assert dv._agree_failed(True, 1) is True
    assert dv._agree_failed(False, 1) is False


@requires_kernels
def test_a_healthy_rank_still_falls_back_when_a_tp_peer_failed(monkeypatch, _host_kernels) -> None:
    """The reduced decision's failure is agreed before the fallback's collectives:
    a healthy rank raises with the agreed failure instead of continuing alone."""
    step = _serving_step(5, [3], greedy=[0])
    step.runner.vllm_config.parallel_config.tensor_parallel_size = 4
    seen = []
    monkeypatch.setattr(dv, "_agree_failed", lambda failed, tp: seen.append((failed, tp)) or True)

    def no_fallback(*args):
        raise AssertionError("the fallback must not run when the agreed step failed")

    monkeypatch.setattr(dv, "_fallback", no_fallback)
    with pytest.raises(RuntimeError, match="tensor-parallel rank"):
        dv._sample(step.runner, step.hidden, step.batch)
    assert seen == [(False, 4)]


@requires_kernels
def test_a_local_reduced_failure_is_agreed_with_the_tp_group(monkeypatch, _host_kernels) -> None:
    step = _serving_step(5, [3], greedy=[0])
    step.runner.vllm_config.parallel_config.tensor_parallel_size = 4
    calls = []

    def all_reduce(flag, op=None, group=None):
        calls.append((float(flag), op, group))
        flag.fill_(min(float(flag), 1.0))  # every peer healthy

    def boom(self, hidden, temperature=None):
        raise RuntimeError("card reduction failed")

    monkeypatch.setattr(dv, "get_tp_group", lambda: SimpleNamespace(cpu_group="tp-cpu"))
    monkeypatch.setattr(
        dv, "dist", SimpleNamespace(all_reduce=all_reduce, ReduceOp=SimpleNamespace(MIN="min"))
    )
    monkeypatch.setattr(type(step.runner.model), "compute_verify_reductions", boom)

    with pytest.raises(RuntimeError, match="tensor-parallel rank") as caught:
        dv._sample(step.runner, step.hidden, step.batch)
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert calls == [(0.0, "min", "tp-cpu")]


def test_transfer_gather_failure_is_agreed_without_hanging(monkeypatch) -> None:
    step = _serving_step(5, [3])
    step.runner.vllm_config.parallel_config.tensor_parallel_size = 2
    status = []

    def all_gather(shards, tensor, group=None):
        raise RuntimeError("host gather failed")

    def all_reduce(flag, op=None, group=None):
        status.append((float(flag), op, group))
        flag.fill_(min(float(flag), 0.0))

    monkeypatch.setattr(
        dv, "get_tp_group", lambda: SimpleNamespace(world_size=2, cpu_group="tp-cpu")
    )
    monkeypatch.setattr(
        dv,
        "dist",
        SimpleNamespace(
            all_gather=all_gather, all_reduce=all_reduce, ReduceOp=SimpleNamespace(MIN="min")
        ),
    )
    logits = torch.zeros(8, 64, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="row transfer failed"):
        dv._transfer(step.runner, logits, [(0, 4)], 64)
    assert status == [(0.0, "min", "tp-cpu")]


def test_transfer_batches_the_host_gather_for_multiple_ranges(monkeypatch) -> None:
    step = _serving_step(5, [3])
    step.runner.vllm_config.parallel_config.tensor_parallel_size = 2
    logits = torch.arange(8 * 4, dtype=torch.float16).reshape(8, 4)
    calls = []

    def convert(t, device=None, dtype=None, **kwargs):
        return t

    def all_gather(shards, tensor, group=None):
        calls.append(tuple(tensor.shape))
        shards[0].copy_(tensor)
        shards[1].copy_(tensor + 100)

    def all_reduce(flag, op=None, group=None):
        pass

    monkeypatch.setattr(dv, "convert", convert)
    monkeypatch.setattr(
        dv, "get_tp_group", lambda: SimpleNamespace(world_size=2, cpu_group="tp-cpu")
    )
    monkeypatch.setattr(
        dv,
        "dist",
        SimpleNamespace(
            all_gather=all_gather, all_reduce=all_reduce, ReduceOp=SimpleNamespace(MIN="min")
        ),
    )
    host = dv._transfer(step.runner, logits, [(1, 2), (5, 1)], 8)
    assert calls == [(3, 4)]
    local_rows = torch.cat([logits[1:3], logits[5:6]], dim=0)
    assert torch.equal(host, torch.cat([local_rows, local_rows + 100], dim=-1))


def test_residual_top2_combine_skips_the_rejected_token(monkeypatch) -> None:
    def fake_uniform(keys, cols):
        rows = keys.shape[0]
        base = torch.arange(rows, dtype=torch.float32).unsqueeze(1) * 0.01
        col = torch.arange(cols, dtype=torch.float32).unsqueeze(0)
        return 0.2 + 0.6 * ((base + col * 0.13) % 1.0)

    monkeypatch.setattr(device_random, "_stateless_uniform", fake_uniform)
    logits = torch.zeros(2, 4, dtype=torch.float16)
    logits[0] = torch.tensor([0.0, 20.0, 1.0, 50.0], dtype=torch.float16)
    logits[1] = torch.tensor([0.0, 1.0, 20.0, 50.0], dtype=torch.float16)
    real_columns = torch.tensor([[True, True, True, False]])
    temperature = torch.full((2,), 0.01, dtype=torch.float32)
    keys = torch.zeros(2, dtype=torch.int32)
    values, ids = dv._residual_partial(logits, real_columns, temperature, keys, 4, 0)
    assert ids.tolist() == [[1, 2], [2, 1]]
    assert values[0, 0] > values[0, 1] and values[1, 0] > values[1, 1]
    packed = dv._pack_residual_top2(lambda: (values, ids), 2)
    assert dv._combine_residual_top2([packed], 2, torch.tensor([-1, -1]), 4).tolist() == [1, 2]
    assert dv._combine_residual_top2([packed], 2, torch.tensor([1, 2]), 4).tolist() == [2, 1]
    other = dv._pack_residual_top2(
        lambda: (
            torch.tensor([[1500.0, 1.0], [1.0, 1500.0]]),
            torch.tensor([[4, 5], [5, 4]]),
        ),
        2,
    )
    assert dv._combine_residual_top2([packed, other], 2, torch.tensor([1, 2]), 6).tolist() == [
        4,
        4,
    ]
    assert dv._combine_residual_top2([packed, other], 2, torch.tensor([2, 1]), 6).tolist() == [
        1,
        2,
    ]
    bad = dv._pack_residual_top2(lambda: (torch.tensor([[float("nan"), 0.0], [1.0, 0.0]]), ids), 2)
    with pytest.raises(RuntimeError, match="non-finite"):
        dv._combine_residual_top2([bad], 2, torch.tensor([-1, -1]), 4)
    empty = dv._pack_residual_top2(
        lambda: (torch.tensor([[float("-inf"), float("-inf")], [1.0, 0.0]]), ids),
        2,
    )
    with pytest.raises(RuntimeError, match="no finite"):
        dv._combine_residual_top2([empty], 2, torch.tensor([-1, -1]), 4)


def test_residual_draw_matches_softmax_with_excluded_token(monkeypatch) -> None:
    rows = 4000

    def fake_uniform(keys, cols):
        generator = torch.Generator().manual_seed(1234)
        return torch.rand(keys.shape[0], cols, generator=generator)

    monkeypatch.setattr(device_random, "_stateless_uniform", fake_uniform)
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]], dtype=torch.float16).expand(rows, -1)
    real_columns = torch.ones(1, 4, dtype=torch.bool)
    temperature = torch.ones(rows, dtype=torch.float32)
    keys = torch.zeros(rows, dtype=torch.int32)
    values, ids = dv._residual_partial(logits, real_columns, temperature, keys, 4, 0)
    packed = dv._pack_residual_top2(lambda: (values, ids), rows)
    base = torch.softmax(torch.tensor([0.0, 1.0, 2.0, 3.0]), dim=-1)
    tokens = dv._combine_residual_top2([packed], rows, torch.full((rows,), -1), 4)
    counts = torch.bincount(tokens, minlength=4).float() / rows
    assert float((counts - base).abs().max()) < 0.05
    tokens = dv._combine_residual_top2([packed], rows, torch.full((rows,), 3), 4)
    residual = base.clone()
    residual[3] = 0.0
    residual /= residual.sum()
    counts = torch.bincount(tokens, minlength=4).float() / rows
    assert float((counts - residual).abs().max()) < 0.05
    assert counts[3] == 0.0


def test_rejected_tokens_handles_bonus_invalid_and_out_of_vocab() -> None:
    first = torch.tensor([0, 2, 0, 0, 0])
    spans = torch.tensor([3, 3, 1, 2, 2])
    stop = torch.tensor([0, 5, 9, 12, 14])
    draft_sampled = torch.full((20,), -1, dtype=torch.int64)
    draft_sampled[1] = 7
    draft_sampled[13] = 3
    draft_sampled[15] = VOCAB
    assert dv._rejected_tokens(first, spans, stop, draft_sampled, [0, 1, 2, 3, 4], VOCAB) == [
        7,
        -1,
        -1,
        3,
        -1,
    ]


def test_fallback_prefers_card_residual_only_when_armed(monkeypatch) -> None:
    step = _serving_step(5, [3], temperatures=[0.8])
    batch = step.batch
    rows = int(batch.cu_num_logits[-1])
    first = torch.zeros(1, dtype=torch.int32)
    needs = torch.zeros(1, dtype=torch.bool)
    sampled = torch.zeros(1, STEPS + 1, dtype=torch.int64)
    num_sampled = torch.zeros(1, dtype=torch.int32)
    draft_sampled = torch.full((rows,), -1, dtype=torch.int64)
    pos = torch.zeros(rows, dtype=torch.int64)
    calls: list[tuple] = []

    def card(
        runner, input_batch, hidden, draft, p, f, s, n, spans, stop, sel, vocab, temps, bucket
    ):
        calls.append(("card", sel, bucket))

    monkeypatch.setattr(dv, "_resample_on_card", card)
    monkeypatch.setattr(dv, "_resample_only", lambda *args: calls.append(("host",)))
    spyre_logits = SimpleNamespace(device=SimpleNamespace(type="spyre"))

    def run(logits):
        dv._fallback(
            step.runner,
            batch,
            step.hidden,
            logits,
            draft_sampled,
            pos,
            first,
            needs,
            sampled,
            num_sampled,
            VOCAB,
        )

    run(spyre_logits)
    assert calls == [("host",)]
    step.runner.device_residual_ready = True
    run(spyre_logits)
    assert calls[-1] == ("card", [0], 8)
    step.runner.speculator.draft_logits = SimpleNamespace(values=torch.zeros(1), row_mapping=None)
    run(spyre_logits)
    assert calls[-1] == ("host",)
    step.runner.speculator.draft_logits = None
    run(SimpleNamespace(device=SimpleNamespace(type="cpu")))
    assert calls[-1] == ("host",)


def test_warm_residual_warms_buckets_through_max_reqs(monkeypatch) -> None:
    rows_seen: list[int] = []

    def fake_kernel(logits, real_columns, temperature, keys, full_cols, start):
        rows = logits.shape[0]
        rows_seen.append(rows)
        return torch.zeros(rows, 2), torch.zeros(rows, 2, dtype=torch.int64)

    processor = SimpleNamespace(
        org_vocab_size=4,
        spyre_compile_enabled=False,
        _device_logits=lambda lm_head, padded: torch.zeros(padded.shape[0], 4),
        _real_columns=lambda logits, num_real: torch.ones(1, 4, dtype=torch.bool),
    )
    fake_model = SimpleNamespace(
        _logits_row_buckets=[32, 8, 1],
        _padded_logits_rows=lambda hidden: hidden,
        logits_processor=processor,
        lm_head=SimpleNamespace(tp_size=1),
    )
    runner = SimpleNamespace(model=fake_model, max_num_reqs=10)
    monkeypatch.setattr(dv, "_residual_kernel", lambda compile_kernel: fake_kernel)
    monkeypatch.setattr(device_random, "_tp_full_cols", lambda runner, logits: logits.shape[-1])
    monkeypatch.setattr(
        device_random, "_device_temperature", lambda temperature, device: temperature
    )
    monkeypatch.setattr(
        device_random,
        "row_keys",
        lambda seeds, positions: torch.zeros(len(seeds), dtype=torch.int32),
    )
    monkeypatch.setattr(dv, "convert", lambda t, device=None, dtype=None, **kwargs: t)
    assert dv.warm_residual(runner, torch.zeros(2, 4)) is True
    assert rows_seen == [1, 8, 32]


def test_tp_verify_reductions_contains_a_promote_failure_in_the_status_row(monkeypatch) -> None:
    """A tied head's promotion runs inside the packed local: a rank-local failure
    lands in the status row and combine_reductions fails every rank alike, instead
    of escaping before the gather peers joined."""
    from spyre_inference.custom_ops import logits_processor as lp

    def boom(head):
        raise RuntimeError("promotion failed")

    def all_gather(gathered, packed, group=None):
        for g in gathered:
            g.copy_(packed)

    processor = object.__new__(SpyreLogitsProcessor)
    processor.org_vocab_size = 64
    processor.soft_cap = None
    processor.head_dtype = None
    lm_head = SimpleNamespace(
        tp_size=2,
        shard_indices=SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=64),
    )
    hidden = torch.zeros(2, 8, dtype=torch.float16)
    monkeypatch.setattr(lp, "promote_tied_lm_head", boom)
    monkeypatch.setattr(
        lp, "get_tp_group", lambda: SimpleNamespace(world_size=1, cpu_group="tp-cpu")
    )
    monkeypatch.setattr(lp, "dist", SimpleNamespace(all_gather=all_gather))
    with pytest.raises(RuntimeError, match="tensor-parallel rank"):
        processor.verify_reductions(lm_head, hidden)


# ------------------------------------------------------------- a verify step

M32 = 0xFFFFFFFF
_PHILOX_M = (0xD2511F53, 0xCD9E8D57)
_PHILOX_W = (0x9E3779B9, 0xBB67AE85)


def _philox(c: list[np.ndarray], k0: int, k1: int) -> list[np.ndarray]:
    c = [w.astype(np.uint64) for w in c]
    for rnd in range(10):
        p0 = np.uint64(_PHILOX_M[0]) * c[0]
        p1 = np.uint64(_PHILOX_M[1]) * c[2]
        c = [(p1 >> 32) ^ c[1] ^ k0, p1 & M32, (p0 >> 32) ^ c[3] ^ k1, p0 & M32]
        if rnd != 9:
            k0, k1 = (k0 + _PHILOX_W[0]) & M32, (k1 + _PHILOX_W[1]) & M32
    return c


def _tl_rand32(seed: int, pos: int) -> float:
    """The uniform both rejection kernels draw at (seed, pos): Triton's tl.rand."""
    s = seed & 0xFFFFFFFFFFFFFFFF
    c = _philox(
        [np.array([w], dtype=np.uint64) for w in (pos & M32, (pos >> 32) & M32, 0, 0)],
        s & M32,
        (s >> 32) & M32,
    )
    x = int(c[0][0])
    if x >= 1 << 31:
        x = M32 - x
    return float(max(np.float32(x) * np.float32(4.6566127342e-10), np.float32(4.6566127342e-10)))


def _draw_pos(seed: int, lo: float, hi: float, floor: int = 0) -> int:
    """A position at or above ``floor`` whose drawn uniform lands in [lo, hi)."""
    for p in range(floor, 100_000):
        if lo <= _tl_rand32(seed, p) < hi:
            return p
    raise AssertionError("no position drew inside the band")


def _drafts(
    g: torch.Generator,
    target: torch.Tensor,
    cu: torch.Tensor,
    temps: torch.Tensor,
    counts: list[int],
) -> torch.Tensor:
    """Draft tokens: the row argmax most of the time (so acceptance varies), else a
    random top-64 entry for a sampled target or any vocab token. A greedy target's
    token needs no logprob, so any id stays decidable."""
    num_reqs = len(counts)
    vocab = target.shape[1]
    _, ids = torch.topk(target, TOPK, dim=-1)
    tokens = torch.full((num_reqs, STEPS), -1, dtype=torch.int64)
    for r in range(num_reqs):
        for s in range(counts[r]):
            if torch.rand(1, generator=g) < 0.6:
                token = int(ids[int(cu[r]) + s, 0])
            elif float(temps[r]) != 0.0:
                pick = int(torch.randint(0, TOPK, (1,), generator=g))
                token = int(ids[int(cu[r]) + s, pick])
            else:
                token = int(torch.randint(0, vocab, (1,), generator=g))
            tokens[r, s] = token
    return tokens


def _serving_step(
    seed: int,
    counts: list[int],
    *,
    greedy: list[int] | None = None,
    temperature: float = 1.0,
    temperatures: list[float] | None = None,
    draft_cache: bool = False,
    spyre: torch.device | None = None,
    edit_table: Callable[[torch.Tensor], None] | None = None,
) -> SimpleNamespace:
    """One verify step, seeded. The lm_head serves a seeded fp16 logits table, so
    both paths decide from bitwise the same rows -- on CPU the table view itself,
    which is what the crafts write, on the card the table the full-tensor D2H
    copies back. The drafts, temperatures, seeds and positions ride the runner and
    input batch in their production layouts: request-state-indexed draft tokens,
    absolute positions per logits row, an input_ids gather_draft_sampled
    re-gathers the drafts from."""
    g = torch.Generator().manual_seed(seed)
    num_reqs = len(counts)
    rows = sum(c + 1 for c in counts)
    stray = 3  # tokens no logits row gathers, so the row gather is not the identity
    logits_indices = torch.arange(stray, stray + rows)
    hidden = (torch.randn(stray + rows, HIDDEN, generator=g) * 0.5).half()
    # Scale 4 keeps the top of each row sharp enough that argmax drafts accept and
    # reject across a step instead of clustering at one extreme.
    buckets = [8, 16, 32, 64]
    padded_rows = next(b for b in buckets + [rows] if b >= rows)
    table = (torch.randn(padded_rows, VOCAB, generator=g) * 4).half()
    if edit_table is not None:
        edit_table(table)

    model = _model(rows=table if spyre is None else convert(table, device=spyre))
    wrapper = model_wrapper._SpyreModelWrapper(
        model,
        spyre or torch.device("cpu"),
        logits_row_buckets=buckets,
        model_dtype=torch.float16,
    )
    # The reference sees exactly what the card holds: on CPU the head's own table
    # (crafts write the view), on the card the full-tensor D2H -- the one form every
    # probe case measured bitwise right.
    target = table[:rows] if spyre is None else convert(model.lm_head.rows, device="cpu")[:rows]

    cu = torch.zeros(num_reqs + 1, dtype=torch.int32)
    for r, count in enumerate(counts):
        cu[r + 1] = cu[r] + count + 1

    temps = torch.full((MAX_REQS,), temperature)
    if temperatures is not None:
        temps[: len(temperatures)] = torch.tensor(temperatures, dtype=torch.float32)
    if greedy is not None:
        temps[greedy] = 0.0
    seeds = torch.randint(-(2**62), 2**62, (MAX_REQS,), generator=g)
    tokens = _drafts(g, target, cu, temps, counts)

    req_states = SimpleNamespace(
        draft_tokens=torch.full((MAX_REQS, STEPS), -1, dtype=torch.int64),
        prefill_len=SimpleNamespace(gpu=torch.zeros(MAX_REQS, dtype=torch.int32)),
    )
    batch = SimpleNamespace(
        num_reqs=num_reqs,
        num_draft_tokens=rows - num_reqs,
        logits_indices=logits_indices,
        input_ids=torch.full((stray + rows,), 7, dtype=torch.int32),
        positions=torch.zeros(stray + rows, dtype=torch.int64),
        cu_num_logits=cu,
        idx_mapping=torch.arange(num_reqs, dtype=torch.int32),
        idx_mapping_np=np.arange(num_reqs),
        expanded_idx_mapping=torch.zeros(rows, dtype=torch.int32),
        expanded_local_pos=torch.zeros(rows, dtype=torch.int32),
        seq_lens=torch.full((num_reqs,), 64, dtype=torch.int32),
        has_structured_output_reqs=False,
    )
    for r in range(num_reqs):
        for i in range(counts[r] + 1):
            row = int(cu[r]) + i
            batch.expanded_idx_mapping[row] = r
            batch.expanded_local_pos[row] = i
            batch.positions[stray + row] = 1000 * r + i

    draft_values = None
    if draft_cache:
        draft_values = torch.randn(MAX_REQS, STEPS, VOCAB, generator=g) * 4
    speculator = SimpleNamespace(
        draft_logits=(
            None if draft_values is None else SimpleNamespace(values=draft_values, row_mapping=None)
        )
    )
    sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=temps, np=temps.numpy()),
            seeds=SimpleNamespace(gpu=seeds),
        ),
        req_states=req_states,
        use_fp64_gumbel=False,
    )
    runner = SimpleNamespace(
        model=wrapper,
        speculator=speculator,
        rejection_sampler=object(),
        sampler=sampler,
        req_states=req_states,
        num_speculative_steps=STEPS,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            speculative_config=SimpleNamespace(
                rejection_sample_method="standard", enable_adaptive_verification=False
            ),
        ),
        batch_sharder=None,
    )
    step = SimpleNamespace(
        runner=runner,
        batch=batch,
        hidden=hidden,
        target=target,
        tokens=tokens,
        temps=temps,
        seeds=seeds,
        cu=cu,
        counts=counts,
        num_reqs=num_reqs,
        stray=stray,
        req_states=req_states,
        draft_values=draft_values,
    )
    _sync_drafts(step)
    return step


def _sync_drafts(step: SimpleNamespace) -> None:
    """step.tokens into every carrier the wiring may read: the request-state draft
    buffer, and the input_ids gather_draft_sampled re-gathers the drafts from (row
    cu[r] holds the anchor token's, row cu[r]+s+1 draft s's)."""
    for r in range(step.num_reqs):
        step.req_states.draft_tokens[r, :STEPS] = step.tokens[r]
        for i in range(step.counts[r] + 1):
            token = 7 if i == 0 else int(step.tokens[r, i - 1])
            step.batch.input_ids[step.stray + int(step.cu[r]) + i] = token


def _set_draft(step: SimpleNamespace, r: int, s: int, token: int) -> None:
    step.tokens[r, s] = token
    step.req_states.draft_tokens[r, s] = token
    step.batch.input_ids[step.stray + int(step.cu[r]) + s + 1] = token


def _craft(step: SimpleNamespace, r: int, s: int, sign: int, q: float | None = None) -> None:
    """Request r's draft s becomes a two-token row whose drafted token sits at
    u * (1 + sign * MARGIN) -- q-scaled when the drafter keeps a cache -- u the
    uniform drawn at (seed, pos): a wrong pos convention, a shifted draw stream or
    a wrong draft_logprobs read flips it. Rows after a request's stop are never
    decided, so only the decided prefix needs crafting."""
    row = int(step.cu[r]) + s
    # A draft row's position is at least its local position in production, and
    # gather_draft_sampled voids a row's token as a placeholder otherwise (the
    # wiring applies that rule, like upstream's RejectionSampler).
    at = _draw_pos(int(step.seeds[r]), 0.05, 0.95, floor=s)
    step.batch.positions[step.stray + row] = at
    u = _tl_rand32(int(step.seeds[r]), at)
    p = u * (1 + sign * MARGIN) * (q if q is not None else 1.0)
    temp = float(step.temps[r])
    step.target[row] = float("-inf")
    step.target[row, 7] = math.log(p / (1 - p)) * (temp if temp > 0 else 1.0)
    step.target[row, 881] = 0.0
    _set_draft(step, r, s, 7)
    if q is not None:
        step.draft_values[r, s] = float("-inf")
        step.draft_values[r, s, 7] = math.log(q) * float(step.temps[r])
        step.draft_values[r, s, 881] = math.log(1 - q) * float(step.temps[r])


def _safe_draft(step: SimpleNamespace, r: int, s: int) -> None:
    """Draft the top-64 token whose decision sits furthest from the drawn uniform.
    The row comes from the head's table as-is (the card's own logits), but the
    drafted token is ours; staying inside the top-64 keeps the row decidable, and
    the furthest gap keeps the fp16 LSE the card computes from mattering."""
    row = int(step.cu[r]) + s
    pos = int(step.batch.positions[step.stray + row])
    gap = torch.log_softmax(step.target[row].float(), dim=-1) - math.log(
        _tl_rand32(int(step.seeds[r]), pos)
    )
    _, top = torch.topk(step.target[row], TOPK, dim=-1)
    _set_draft(step, r, s, int(top[gap[top].abs().argmax()]))


def _full_path(step: SimpleNamespace) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The existing serving path on the same step: upstream rejection_sample over
    the full logits, then the num_sampled/num_rejected correction
    RejectionSampler.__call__ applies -- the chain the reduced path replaces."""
    batch = step.batch
    rows = batch.logits_indices
    cache = (
        None
        if step.draft_values is None
        else SimpleNamespace(values=step.draft_values, row_mapping=None)
    )
    row_temps = step.temps[batch.expanded_idx_mapping]
    scale = torch.where(row_temps > 0, row_temps, torch.ones_like(row_temps)).float()
    processed = step.target.to(torch.float32) / scale.unsqueeze(1)
    sampled, num_sampled = rejection_sample(
        processed,
        cache,
        batch.input_ids[rows],
        step.cu,
        batch.positions[rows],
        batch.idx_mapping,
        batch.expanded_idx_mapping,
        batch.expanded_local_pos,
        step.temps,
        step.seeds,
        STEPS,
    )
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num_sampled,
        batch.seq_lens,
        step.cu,
        batch.idx_mapping,
        step.runner.req_states.prefill_len.gpu,
    )
    return sampled, num_sampled, num_rejected


def _assert_parity(
    output: Any, num_sampled: torch.Tensor, num_rejected: torch.Tensor, ref: tuple
) -> None:
    ref_sampled, ref_num_sampled, ref_num_rejected = ref
    assert torch.equal(num_sampled, ref_num_sampled)
    assert torch.equal(num_rejected, ref_num_rejected)
    # The kernels leave the slots past each request's stop unwritten (new_empty
    # scratch), so only the committed prefix is comparable.
    keep = torch.arange(STEPS + 1)[None, :] < ref_num_sampled[:, None]
    assert torch.equal(output.sampled_token_ids[keep], ref_sampled[keep])
    assert torch.equal(output.num_sampled, ref_num_sampled)


@requires_kernels
def test_greedy_drafting_matches_the_full_serving_path(_host_kernels) -> None:
    # The benchmark config: greedy targets, greedy drafting (the speculator keeps no
    # draft logits, so both paths take q as one-hot). Every decision is an argmax
    # equality the reductions hold exactly, so no request ever needs a full row.
    step = _serving_step(0, [STEPS] * 4, greedy=[0, 1, 2, 3])
    ref = _full_path(step)
    output, num_sampled, num_rejected = dv.sample(step.runner, step.hidden, step.batch)
    _assert_parity(output, num_sampled, num_rejected, ref)
    # Accepts and rejections both occur, so the comparison is not vacuous.
    assert int(ref[1].min()) < STEPS + 1 and int(ref[1].max()) > 1


@requires_kernels
def test_sampled_targets_match_the_full_serving_path(_host_kernels) -> None:
    # Greedy drafting, sampled targets: every decided row is crafted just above and
    # below the drawn uniform, so the decisions flip with the draw stream, the pos
    # convention or the LSE. The rejecting requests keep one row on the host for
    # the residual resample, which the fallback must run on exactly that row.
    step = _serving_step(1, [3, 3, 2])
    _craft(step, 0, 0, 1)
    _craft(step, 0, 1, -1)  # accept, reject: resample at the reject row
    _craft(step, 1, 0, -1)  # reject at once
    _craft(step, 2, 0, 1)
    _craft(step, 2, 1, 1)  # both accepted: the bonus row's resample
    ref = _full_path(step)
    output, num_sampled, num_rejected = dv.sample(step.runner, step.hidden, step.batch)
    _assert_parity(output, num_sampled, num_rejected, ref)
    assert ref[1].tolist() == [2, 1, 3]


@requires_kernels
@pytest.mark.parametrize(
    "temperatures",
    [
        pytest.param([0.6, 0.8, 1.0], id="sampled_only"),
        pytest.param([0.6, 0.0, 0.8], id="mixed_greedy_sampled"),
    ],
)
def test_temperature_only_verification_matches_the_full_serving_path(
    _host_kernels, temperatures
) -> None:
    # The verify gate accepts temperature-only steps; the card reductions scale each
    # row by its temperature before top-k/LSE and the host fallback scales the rows
    # it re-runs, matching the full path's apply_sampling_params.
    step = _serving_step(9, [3, 3, 2], temperatures=temperatures)
    for r, count in enumerate(step.counts):
        if float(step.temps[r]) != 0.0:
            for s in range(count - 1):
                _craft(step, r, s, 1 if (r + s) % 2 == 0 else -1)
    ref = _full_path(step)
    output, num_sampled, num_rejected = dv.sample(step.runner, step.hidden, step.batch)
    _assert_parity(output, num_sampled, num_rejected, ref)
    assert int(ref[1].min()) < STEPS + 1 and int(ref[1].max()) > 1


@requires_kernels
def test_probabilistic_drafting_with_temperature_matches_the_full_serving_path(
    _host_kernels,
) -> None:
    step = _serving_step(12, [3, 3, 2], temperatures=[0.6, 0.8, 1.0], draft_cache=True)
    _craft(step, 0, 0, 1, q=0.1)
    _craft(step, 0, 1, -1, q=0.9)
    _craft(step, 1, 0, -1, q=0.9)
    _craft(step, 2, 0, 1, q=0.9)
    _craft(step, 2, 1, 1, q=0.1)
    ref = _full_path(step)
    output, num_sampled, num_rejected = dv.sample(step.runner, step.hidden, step.batch)
    _assert_parity(output, num_sampled, num_rejected, ref)


@requires_kernels
def test_probabilistic_drafting_matches_the_full_serving_path(_host_kernels) -> None:
    # A draft-logprob cache: q at each drafted token derives from the cache row, the
    # mid-chain rejections a cache makes re-run the full rejection (the resample's
    # draft-ratio branch needs mrv2_rejection's LSEs), and the all-accepting request
    # keeps the card's decisions and resamples its bonus through the cache-aware
    # resample kernels.
    step = _serving_step(2, [3, 3, 2], draft_cache=True)
    _craft(step, 0, 0, 1, q=0.1)
    _craft(step, 0, 1, -1, q=0.9)  # accept, reject mid-chain: the full rerun
    _craft(step, 1, 0, -1, q=0.9)  # reject at once: the full rerun
    _craft(step, 2, 0, 1, q=0.9)
    _craft(step, 2, 1, 1, q=0.1)  # both accepted: the bonus resample stands
    ref = _full_path(step)
    output, num_sampled, num_rejected = dv.sample(step.runner, step.hidden, step.batch)
    _assert_parity(output, num_sampled, num_rejected, ref)
    assert ref[1].tolist() == [2, 1, 3]


@requires_kernels
def test_undecidable_requests_run_the_full_path_on_their_rows(_host_kernels) -> None:
    # Request 1's drafted token falls outside its row top-64 with an open bound (the
    # K-th value minus the LSE sits above log u): the reduced kernel cannot decide the
    # request, and the fallback must compact exactly its rows -- the re-derived cu,
    # the sliced carriers, the request-state ids kept -- and scatter the full-input
    # kernels' result back. Request 0 is greedy with a padded -1 mid-chain, request 2
    # rejects and resamples, request 3 is short (padded -1 drafts).
    step = _serving_step(3, [STEPS, STEPS, STEPS, 2], greedy=[0, 3])
    _, ids = torch.topk(step.target, TOPK, dim=-1)
    for s in range(2):
        _set_draft(step, 0, s, int(ids[int(step.cu[0]) + s, 0]))  # argmax picks: accept
    _set_draft(step, 0, 2, -1)  # a padded slot the count still claims: reject, replace
    row = int(step.cu[1])
    step.batch.positions[step.stray + row] = _draw_pos(int(step.seeds[1]), 0.001, 0.01)
    step.target[row] = float("-inf")
    step.target[row, :TOPK] = 0.0
    step.target[row, TOPK] = -1.0  # bound ~-4.16 > log u
    _set_draft(step, 1, 0, TOPK)  # outside the top-64: needs_full_row
    _craft(step, 2, 0, 1)
    _craft(step, 2, 1, -1)  # accept then reject: the residual resample
    ref = _full_path(step)
    output, num_sampled, num_rejected = dv.sample(step.runner, step.hidden, step.batch)
    _assert_parity(output, num_sampled, num_rejected, ref)
    assert int(ref[1][0]) == 3  # the -1 stopped the greedy chain at draft 2


@requires_kernels
def test_out_of_topk_decisive_rejection_transfers_only_the_resample_row(
    _host_kernels, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = _serving_step(15, [3, 3, 2], temperatures=[0.8, 0.8, 0.8])
    row = int(step.cu[0])
    step.batch.positions[step.stray + row] = _draw_pos(int(step.seeds[0]), 0.2, 0.8)
    step.target[row] = float("-inf")
    step.target[row, :TOPK] = 0.0
    step.target[row, TOPK] = -100.0  # bound ~-4.16 <= log u: reject without the full row
    _set_draft(step, 0, 0, TOPK)
    seen: list[tuple[int, int]] = []
    real_transfer = dv._transfer

    def record(runner, logits, ranges, vocab):
        seen.extend((int(start), int(rows)) for start, rows in ranges)
        return real_transfer(runner, logits, ranges, vocab)

    monkeypatch.setattr(dv, "_transfer", record)
    ref = _full_path(step)
    output, num_sampled, num_rejected = dv.sample(step.runner, step.hidden, step.batch)
    _assert_parity(output, num_sampled, num_rejected, ref)
    # Request 0's rejected row is served by the resample-only path, which transfers
    # its stop row alone instead of the whole span.
    assert (0, 1) in seen
    assert (0, 4) not in seen


@requires_kernels
@pytest.mark.parametrize(
    "temperatures",
    [
        pytest.param([0.6, 0.8, 1.0], id="sampled_only"),
        pytest.param([0.6, 0.0, 0.8], id="mixed_greedy_sampled"),
    ],
)
def test_card_temperature_verification_matches_the_full_serving_path(
    temperatures,
) -> None:
    from spyre_testing_plugin.pytest_plugin import spyre_available

    if not spyre_available():
        pytest.skip("requires Spyre hardware")
    step = _serving_step(13, [3, 3, 2], temperatures=temperatures, spyre=torch.device("spyre"))
    for r, count in enumerate(step.counts):
        for s in range(count):
            _safe_draft(step, r, s)
    ref = _full_path(step)
    output, num_sampled, num_rejected = dv.sample(step.runner, step.hidden, step.batch)
    _assert_parity(output, num_sampled, num_rejected, ref)


@requires_kernels
def test_the_fallback_transfers_clone_backed_row_spans(
    monkeypatch: pytest.MonkeyPatch, _host_kernels
) -> None:
    from spyre_testing_plugin.pytest_plugin import spyre_available

    if not spyre_available():
        pytest.skip("requires Spyre hardware")

    # On the card: request 1 is undecidable (its whole span transfers), request 2
    # rejects (one resample row transfers), and the greedy requests never transfer.
    row1 = STEPS + 1  # request 1's first row (request 0's span comes first)

    def open_bound(table: torch.Tensor) -> None:
        table[row1] = float("-inf")
        table[row1, :TOPK] = 0.0
        table[row1, TOPK] = -1.0

    step = _serving_step(
        4, [STEPS] * 4, greedy=[0, 3], spyre=torch.device("spyre"), edit_table=open_bound
    )
    row = int(step.cu[1])
    assert row == row1
    step.batch.positions[step.stray + row] = _draw_pos(int(step.seeds[1]), 0.001, 0.01)
    _set_draft(step, 1, 0, TOPK)
    for s in range(STEPS):
        _safe_draft(step, 2, s)

    # Compile the card's graphs before the recorders go up: an inductor-internal
    # copy would read as a transfer.
    step.runner.model.compute_verify_reductions(step.hidden[step.batch.logits_indices])

    # Record every D2H the step performs: each must be a device-fresh clone
    # (storage offset 0), same-dtype -- a cast riding a view copy is silently wrong
    # (probe P7/P8) and an offset view's copy, while bitwise right, is far slower
    # than a fresh tensor's (P1-P6). The fallback's own transfers also land in
    # spans (dv.convert is only its entry point; the reductions transfer through
    # their own convert).
    transfers: list[tuple[int, torch.dtype, Any, int]] = []
    spans: list[int] = []
    real_convert = dv.convert

    def _record(t, device=None, dtype=None, **kwargs):
        if t.device.type == "spyre" and str(device) == "cpu":
            transfers.append((t.storage_offset(), t.dtype, dtype, t.numel()))
            spans.append(t.numel())
        return real_convert(t, device=device, dtype=dtype, **kwargs)

    monkeypatch.setattr(dv, "convert", _record)
    real_to = torch.Tensor.to

    def _to(self, *args, **kwargs):
        device = kwargs.get("device", args[0] if args else None)
        dtype = kwargs.get("dtype", args[1] if len(args) > 1 else None)
        if self.device.type == "spyre" and device is not None and str(device) == "cpu":
            transfers.append((self.storage_offset(), self.dtype, dtype, self.numel()))
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _to)

    ref = _full_path(step)
    output, num_sampled, num_rejected = dv.sample(step.runner, step.hidden, step.batch)
    _assert_parity(output, num_sampled, num_rejected, ref)

    large = [t for t in transfers if t[3] >= VOCAB]
    for offset, src, dst, _ in large:
        assert offset == 0
        assert dst is None or dst == src
    # Request 1's whole span (the card cannot decide it) plus request 2's single
    # resample row: never the full logits, one cloned range per call.
    from torch_spyre._C import get_elem_in_stick

    stick = get_elem_in_stick(torch.float16)
    assert spans, "the fallback transferred no row span"
    assert len(spans) == 2
    exact = (STEPS + 1 + 1) * VOCAB
    assert exact <= sum(spans) < exact + 2 * stick


# ------------------------------------------------------ all-greedy skip (B1)


@requires_kernels
def test_an_all_greedy_batch_skips_the_draft_logprob_pass(monkeypatch) -> None:
    # Argmax-only verification never reads q, so the draft-logprob pass is
    # skipped outright when every request is greedy (device_greedy's all()
    # pattern, host-side).
    step = _serving_step(3, [STEPS] * 4, greedy=[0, 1, 2, 3], draft_cache=True)
    calls: list[Any] = []
    monkeypatch.setattr(
        dv,
        "_draft_logprobs",
        lambda *args: calls.append(args) or torch.zeros(4, STEPS),
    )
    dv._sample(step.runner, step.hidden, step.batch)
    assert calls == []


@requires_kernels
def test_a_mixed_batch_computes_the_draft_logprob_pass(monkeypatch) -> None:
    # One sampled request is enough: the cache-aware q pass runs.
    step = _serving_step(4, [STEPS] * 4, greedy=[0, 1, 2], draft_cache=True)
    calls: list[Any] = []
    monkeypatch.setattr(
        dv,
        "_draft_logprobs",
        lambda *args: calls.append(args) or torch.zeros(4, STEPS),
    )
    dv._sample(step.runner, step.hidden, step.batch)
    assert len(calls) == 1


# ------------------------------------------------------ the soft-cap on card (F1)


@requires_kernels
def test_a_capped_model_matches_the_capped_full_path(_host_kernels) -> None:
    # F1: the device paths apply forward's soft-cap on card, so a capped
    # model's reduced decisions match the full path's host-capped decisions
    # on the same step. The reference caps the target rows exactly as forward
    # would before rejection_sample sees them.
    #
    # No razor-edge crafts here, deliberately: _craft lands a decision exactly
    # at the drawn uniform, where the card's tanh and the host's legitimately
    # differ (~2e-2) and either answer is a valid draw -- that near-tie flip is
    # the accepted F1 risk the fixed-prompt probes arbitrate, not a parity
    # violation. The contract is asserted on naturally-posed decisions (the
    # harness drafts mostly argmax tokens, which sit far from the threshold).
    step = _serving_step(6, [3, 3, 2])
    step.runner.model._model.logits_processor.soft_cap = 30.0
    step.target = torch.tanh(step.target / 30.0) * 30.0
    ref = _full_path(step)
    output, num_sampled, num_rejected = dv.sample(step.runner, step.hidden, step.batch)
    _assert_parity(output, num_sampled, num_rejected, ref)


@requires_kernels
def test_a_capped_model_all_greedy_matches_the_capped_full_path(_host_kernels) -> None:
    # The greedy arm under the cap: argmax over the card-capped logits equals
    # the full path's argmax over the host-capped logits (tanh is monotonic,
    # so the order survives; saturation ties break at the lowest index on both
    # sides).
    step = _serving_step(7, [STEPS] * 3, greedy=[0, 1, 2])
    step.runner.model._model.logits_processor.soft_cap = 30.0
    step.target = torch.tanh(step.target / 30.0) * 30.0
    ref = _full_path(step)
    output, num_sampled, num_rejected = dv.sample(step.runner, step.hidden, step.batch)
    _assert_parity(output, num_sampled, num_rejected, ref)

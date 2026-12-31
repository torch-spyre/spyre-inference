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

"""warmup.plan() and the dummy-run wrapper, without executing a model."""

import contextlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from vllm.config import CompilationMode

from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionMetadataBuilder
from spyre_inference.v1.worker.spyre import warmup
from spyre_inference.v1.worker.spyre.model_wrapper import _SpyreModelWrapper
from spyre_inference.v1.worker.spyre.spec_decode import SpyreDFlashSpeculator


def _wrapper(**kwargs) -> _SpyreModelWrapper:
    return _SpyreModelWrapper(
        nn.Identity(), torch.device("cpu"), model_dtype=torch.float16, **kwargs
    )


def _runner(*, pooling=False, eager=False, buckets=(1, 2, 4, 64, 512), max_reqs=8, max_tokens=512):
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(compile_sizes=list(buckets)),
        model_config=SimpleNamespace(runner_type="pooling" if pooling else "generate"),
    )
    return SimpleNamespace(
        vllm_config=vllm_config,
        model_config=SimpleNamespace(enforce_eager=eager),
        is_pooling_model=pooling,
        max_num_reqs=max_reqs,
        max_num_tokens=max_tokens,
        num_speculative_steps=0,
        speculator=None,
    )


@pytest.fixture(autouse=True)
def _bucketer(monkeypatch):
    """SpyreShapeBucketer.for_config with only what plan() reads: the bucket list, or
    None for an eager decoder (which runs no bucketer)."""

    def for_config(config):
        sizes = config.compilation_config.compile_sizes
        return SimpleNamespace(bucket_sizes=sorted(sizes)) if sizes else None

    monkeypatch.setattr(warmup.SpyreShapeBucketer, "for_config", staticmethod(for_config))


def test_decoder_dummies_cover_every_bucket_largest_first_and_skip_attention() -> None:
    calls = warmup.plan(_runner())
    assert [c.num_tokens for c in calls] == [512, 64, 4, 2, 1]
    assert all(c.skip_attn for c in calls)


def test_pooling_dummies_keep_attention() -> None:
    calls = warmup.plan(_runner(pooling=True, buckets=(2048,)))
    assert [(c.num_tokens, c.skip_attn) for c in calls] == [(2048, False)]


@pytest.mark.parametrize(
    "runner",
    [
        pytest.param(_runner(buckets=()), id="no-bucketer"),
        pytest.param(_runner(pooling=True, eager=True), id="eager-pooling"),
    ],
)
def test_without_buckets_one_short_dummy_runs(runner) -> None:
    calls = warmup.plan(runner)
    assert [c.num_tokens for c in calls] == [16]


def test_a_decoder_dummy_publishes_null_slots_and_a_pooling_one_does_not(monkeypatch) -> None:
    published = []
    monkeypatch.setattr(warmup.attn_layer, "publish_null_slots", published.append)
    seen = []
    wrapper = _wrapper(keep_outputs_on_device=False)

    def upstream(num_tokens, *, skip_attn, is_profile):
        seen.append((num_tokens, skip_attn, is_profile))
        return torch.zeros(num_tokens, 4), torch.zeros(1, 4)

    runner = SimpleNamespace(model=wrapper, _dummy_run=upstream, spyre_device="cpu")

    warmup._dummy_run(runner, 8, skip_attn=True)
    warmup._dummy_run(runner, 16, skip_attn=False)

    assert published == [8]
    assert seen == [(8, True, True), (16, False, True)]


class _DeviceOutput(nn.Module):
    """Stands in for a Spyre model: its output layout is one a host copy doesn't keep."""

    def __init__(self) -> None:
        super().__init__()
        self.out = torch.arange(24, dtype=torch.float16).reshape(4, 6).t()

    def forward(self, x):
        return self.out


@pytest.mark.parametrize("fail", [False, True])
def test_a_pooling_dummy_hands_the_pooler_the_raw_device_output(fail) -> None:
    """Upstream gathers logits_indices on the host, so the wrapper D2Hs for the call; a
    round trip would change the Spyre layout, so the pooler gets the model's own output."""
    model = _DeviceOutput()
    wrapper = _SpyreModelWrapper(
        model, torch.device("cpu"), model_dtype=torch.float16, keep_outputs_on_device=True
    )
    flags = []

    def upstream(num_tokens, *, skip_attn, is_profile):
        flags.append(wrapper._keep_outputs_on_device)
        wrapper(torch.zeros(num_tokens))
        if fail:
            raise RuntimeError("dummy failed")
        host = model.out.contiguous()
        return host, host[-1:]

    runner = SimpleNamespace(model=wrapper, _dummy_run=upstream, spyre_device="cpu")

    if fail:
        with pytest.raises(RuntimeError, match="dummy failed"):
            warmup._dummy_run(runner, 6, skip_attn=False)
    else:
        hidden, last = warmup._dummy_run(runner, 6, skip_attn=False)
        assert hidden is model.out
        torch.testing.assert_close(last, model.out[-1:])
    assert flags == [False]
    assert wrapper._keep_outputs_on_device is True
    assert wrapper._model is model


def test_a_pooling_warmup_warms_the_row_widths_on_the_recompacted_output(monkeypatch) -> None:
    """LAST and token poolers read select_rows' output, whose layout can differ."""
    hidden = torch.zeros(8, 4)
    packed = torch.zeros(8, 4)
    warmed = []
    monkeypatch.setattr(
        warmup, "encoder_shape_tables", lambda config: SimpleNamespace(rectangles=[(4, 2)])
    )
    monkeypatch.setattr(warmup, "select_rows", lambda source, rows: packed)
    monkeypatch.setattr(
        warmup, "warm_pooler_row_widths", lambda pooler, h, rects, n: warmed.append(h)
    )
    runner = SimpleNamespace(
        pooling_runner=SimpleNamespace(dummy_pooler_run=lambda h: None),
        pooling_on_spyre=True,
        vllm_config=None,
        get_model=lambda: SimpleNamespace(pooler=None),
        max_num_reqs=2,
    )

    warmup._warm_pooling(runner, hidden)

    assert len(warmed) == 2 and warmed[0] is hidden and warmed[1] is packed


def _mm_runner(*, pooling=False, encoder_only=False, mm=True):
    wrapper = SimpleNamespace(embedded=[], encoded=[])
    wrapper.embed_input_ids = lambda ids, *a, **kw: wrapper.embedded.append(ids.shape[0])
    wrapper.embed_multimodal = lambda **kw: wrapper.encoded.append(kw)
    model_config = SimpleNamespace(
        is_encoder_decoder=False,
        multimodal_config=SimpleNamespace(mm_encoder_only=encoder_only),
    )
    return SimpleNamespace(
        model=wrapper,
        model_config=model_config,
        supports_mm_inputs=mm,
        is_pooling_model=pooling,
    )


def test_a_text_only_model_warms_no_multimodal_path() -> None:
    runner = _mm_runner(mm=False)
    warmup._warm_multimodal(runner, [8, 1])
    assert runner.model.embedded == [] and runner.model.encoded == []


def test_a_vlm_warms_the_embedding_and_leaves_its_tower_alone() -> None:
    """An eager tower's ops compile per op on first use, which the guard expects."""
    runner = _mm_runner()
    warmup._warm_multimodal(runner, [8, 1])
    assert runner.model.embedded == [8, 1] and runner.model.encoded == []


def test_a_pooling_encoder_warms_no_text_embedding() -> None:
    """An encoder-only model never embeds through embed_input_ids."""
    runner = _mm_runner(pooling=True, encoder_only=True)
    warmup._warm_multimodal(runner, [128])
    assert runner.model.embedded == [] and runner.model.encoded == []


@pytest.mark.parametrize("mm", [False, True], ids=["text", "multimodal"])
def test_a_pooling_encoder_traces_its_rectangles_multimodal_or_not(monkeypatch, mm) -> None:
    forced = []

    def forced_plan(rect=None, ragged=False):
        forced.append((rect, ragged))
        return contextlib.nullcontext()

    tables = SimpleNamespace(rectangles=[(64, 2)], tier_groups=[(128, ((64, 2),))])
    monkeypatch.setattr(warmup, "encoder_shape_tables", lambda config: tables)
    monkeypatch.setattr(warmup, "encoder_inline_active", lambda: True)
    monkeypatch.setattr(warmup, "_dummy_run", lambda runner, n, skip_attn: None)
    runner = _encoder_runner(forced_plan, max_num_reqs=8, max_model_len=512)
    runner.supports_mm_inputs = mm
    warmup._warm_encoder_inline_paths(runner, {128})
    assert forced == [((64, 2), False), (None, True)]


def _encoder_runner(forced_plan, *, max_num_reqs, max_model_len):
    return SimpleNamespace(
        model_state=SimpleNamespace(forced_plan=forced_plan),
        vllm_config=None,
        supports_mm_inputs=False,
        max_num_reqs=max_num_reqs,
        max_model_len=max_model_len,
    )


def test_a_rectangle_past_max_model_len_is_warmed_at_its_body(monkeypatch) -> None:
    """CLIP text: one sequence of at most 77 tokens, whose serving step pads to the
    128x1 body. _dummy_run clamps to num_reqs * max_model_len, so warmup lifts it."""
    runs = []

    def forced_plan(rect=None, ragged=False):
        return contextlib.nullcontext()

    tables = SimpleNamespace(rectangles=[(128, 1)], tier_groups=[])
    monkeypatch.setattr(warmup, "encoder_shape_tables", lambda config: tables)
    monkeypatch.setattr(warmup, "encoder_inline_active", lambda: True)
    monkeypatch.setattr(
        warmup, "_dummy_run", lambda runner, n, skip_attn: runs.append((n, runner.max_model_len))
    )
    runner = _encoder_runner(forced_plan, max_num_reqs=1, max_model_len=77)
    warmup._warm_encoder_inline_paths(runner, {128})
    assert runs == [(128, 128)]
    assert runner.max_model_len == 77


@pytest.mark.parametrize("mm", [False, True], ids=["text", "multimodal"])
def test_a_multimodal_encoder_warms_the_embeds_gather_once_per_rectangle_body(
    monkeypatch, mm
) -> None:
    gathers = []

    def select_rows(src, idx):
        gathers.append((src.shape[0], idx.shape[0]))
        return src.clone()

    monkeypatch.setattr(warmup, "select_rows", select_rows)
    tables = SimpleNamespace(rectangles=[(64, 2), (32, 4), (64, 8)])
    monkeypatch.setattr(warmup, "encoder_shape_tables", lambda config: tables)
    buffer = torch.zeros(512, 4)
    runner = SimpleNamespace(
        model_state=SimpleNamespace(encoder_runner=SimpleNamespace(inputs_embeds=buffer)),
        vllm_config=None,
        supports_mm_inputs=mm,
    )
    # 512 is not a warmed body, and 64 is no rectangle's.
    warmup._warm_encoder_embed_gather(runner, {64, 128})
    assert gathers == ([(128, 128)] if mm else [])


def test_run_warms_every_logits_row_bucket_including_the_prompt_logprobs_chunk(
    monkeypatch,
) -> None:
    """The sampled rows top out at max_num_reqs, but the prompt-logprobs chunk is wider
    and reaches compute_logits alone; slicing it to the sampled rows left it cold."""
    max_reqs, chunk = 2, 8
    monkeypatch.setattr(warmup.envs, "SPYRE_DEVICE_GREEDY", False, raising=False)
    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    dummies = []

    def dummy_run(runner, num_tokens, skip_attn):
        dummies.append(num_tokens)
        return torch.zeros(num_tokens, 4), torch.zeros(min(num_tokens, max_reqs), 4)

    monkeypatch.setattr(warmup, "_dummy_run", dummy_run)
    sampled, projected = [], []
    wrapper = SimpleNamespace(
        _logits_row_buckets=[1, max_reqs, chunk],
        compute_logits=lambda hidden: projected.append(hidden.shape[0]),
    )
    runner = _runner(buckets=(1, chunk), max_reqs=max_reqs, max_tokens=chunk)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("cpu")
    runner.model = wrapper
    runner._dummy_sampler_run = lambda hidden: sampled.append(hidden.shape[0])

    warmup.run(runner)

    assert dummies == [chunk, 1]
    assert sampled == [max_reqs, 1]
    assert projected == [chunk]


@pytest.mark.parametrize(
    ("env", "supported", "armed"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_run_arms_device_greedy_for_a_supported_model_and_warms_its_widths(
    monkeypatch, env: bool, supported: bool, armed: bool
) -> None:
    monkeypatch.setattr(warmup.envs, "SPYRE_DEVICE_GREEDY", env, raising=False)
    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        warmup,
        "_dummy_run",
        lambda runner, num_tokens, skip_attn: (
            torch.zeros(num_tokens, 4),
            torch.zeros(min(num_tokens, 2), 4),
        ),
    )
    monkeypatch.setattr(
        warmup.device_greedy, "unsupported_reason", lambda model: None if supported else "off"
    )
    greedy = []
    runner = _runner(buckets=(1, 2), max_reqs=2, max_tokens=2)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("cpu")
    runner.model = SimpleNamespace(
        _logits_row_buckets=[1, 2],
        compute_logits=lambda h: None,
        compute_greedy_ids=lambda h: greedy.append(h.shape[0]),
    )
    runner._dummy_sampler_run = lambda hidden: None

    warmup.run(runner)

    assert greedy == ([2, 1] if armed else [])
    assert runner.device_greedy_ready is armed


@pytest.mark.parametrize(
    ("env", "draft", "supported", "armed"),
    [
        (True, True, True, True),
        (False, True, True, False),
        (True, False, True, False),
        (True, True, False, False),
    ],
)
def test_run_warms_device_reductions_only_for_a_supported_spec_decode_model(
    monkeypatch, env: bool, draft: bool, supported: bool, armed: bool
) -> None:
    class _Speculator:
        def warm_draft_batches(self) -> None:
            pass

    monkeypatch.setattr(warmup, "SpyreDFlashSpeculator", _Speculator)
    monkeypatch.setattr(warmup.envs, "SPYRE_DEVICE_REDUCTIONS", env, raising=False)
    monkeypatch.setattr(warmup.envs, "SPYRE_DEVICE_GREEDY", False, raising=False)
    monkeypatch.setattr(
        warmup.device_verify, "unsupported_reason", lambda model: None if supported else "off"
    )
    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        warmup,
        "_dummy_run",
        lambda runner, num_tokens, skip_attn: (
            torch.zeros(num_tokens, 4),
            torch.zeros(min(num_tokens, 2), 4),
        ),
    )
    warmed = []
    monkeypatch.setattr(
        warmup,
        "_warm_shard_reductions",
        lambda wrapper, hidden_states: warmed.append(hidden_states.shape[0]) or True,
    )
    runner = _runner(buckets=(1, 2), max_reqs=2, max_tokens=2)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("cpu")
    runner.model = SimpleNamespace(
        _logits_row_buckets=[1, 2],
        compute_logits=lambda h: None,
    )
    runner._dummy_sampler_run = lambda hidden: None
    runner.speculator = _Speculator() if draft else None

    warmup.run(runner)

    assert warmed == ([2, 1] if armed else [])
    assert runner.device_reductions_ready is armed


def test_warm_logits_widths_compiles_device_greedy_only_when_asked() -> None:
    # The precompile pool calls it without `greedy`: at TP > 1 the device path's host
    # all_gather would meet the pool's stand-ins there.
    greedy, sampled = [], []
    runner = SimpleNamespace(
        model=SimpleNamespace(
            _logits_row_buckets=[1, 2, 8],
            compute_logits=lambda h: None,
            compute_greedy_ids=lambda h: greedy.append(h.shape[0]),
        ),
        _dummy_sampler_run=lambda hidden: sampled.append(hidden.shape[0]),
    )
    widest = torch.zeros(2, 4)

    warmup._warm_logits_widths(runner, widest)
    assert sampled == [2, 1] and greedy == []
    # The prompt-logprobs width never samples, so it never takes the device argmax.
    warmup._warm_logits_widths(runner, widest, greedy=True)
    assert greedy == [2, 1]


def test_warm_logits_widths_keeps_the_host_sampler_when_device_greedy_fails() -> None:
    """A device greedy failure is logged, not raised: the engine still starts."""
    calls = []

    def compute_greedy_ids(hidden):
        calls.append(hidden.shape[0])
        raise RuntimeError("DL16_TO_FP32")

    runner = SimpleNamespace(
        model=SimpleNamespace(
            _logits_row_buckets=[1, 2],
            compute_logits=lambda h: None,
            compute_greedy_ids=compute_greedy_ids,
        ),
        _dummy_sampler_run=lambda hidden: None,
    )

    assert warmup._warm_logits_widths(runner, torch.zeros(2, 4), greedy=True) == (False, False)
    assert calls == [2]  # no further widths once it failed


def test_warm_logits_widths_warms_reductions_at_verify_widths_above_widest(
    monkeypatch,
) -> None:
    """A verify step pads up to max_num_reqs * (num_speculative_steps + 1) rows,
    above the dummy run's max_num_reqs rows: those buckets warm verify_reductions
    too, while a bucket past that cap (the prompt-logprobs chunk) only warms
    compute_logits."""
    sampled, greedy_rows, reduced, projected = [], [], [], []
    runner = SimpleNamespace(
        model=SimpleNamespace(
            _logits_row_buckets=[1, 16, 64, 128, 1024],
            compute_logits=lambda h: projected.append(h.shape[0]),
            compute_greedy_ids=lambda h: greedy_rows.append(h.shape[0]),
        ),
        _dummy_sampler_run=lambda hidden: sampled.append(hidden.shape[0]),
        max_num_reqs=8,
        num_speculative_steps=15,
    )
    monkeypatch.setattr(
        warmup,
        "_warm_shard_reductions",
        lambda wrapper, hidden: reduced.append(hidden.shape[0]) or True,
    )
    widest = torch.zeros(8, 4)

    assert warmup._warm_logits_widths(runner, widest, greedy=True, reductions=True) == (True, True)
    assert sampled == [1] and greedy_rows == [1]
    assert reduced == [128, 64, 16, 1]
    assert projected == [1024, 128, 64, 16]


def test_warm_logits_widths_refuses_to_arm_reductions_with_no_warmed_widths() -> None:
    """An empty row-bucket list (compile_sizes opt-out, or --enforce-eager) warms
    no width: the verify reductions may not arm untested; device greedy is left
    as the caller passed it."""
    runner = SimpleNamespace(
        model=SimpleNamespace(
            _logits_row_buckets=[],
            compute_logits=lambda h: None,
            compute_greedy_ids=lambda h: None,
        ),
        _dummy_sampler_run=lambda hidden: None,
    )
    assert warmup._warm_logits_widths(runner, torch.zeros(2, 4), greedy=True, reductions=True) == (
        True,
        False,
    )


def test_run_does_not_arm_reductions_without_warmed_logits_widths(monkeypatch) -> None:
    class _Speculator:
        def warm_draft_batches(self) -> None:
            pass

    monkeypatch.setattr(warmup, "SpyreDFlashSpeculator", _Speculator)
    monkeypatch.setattr(warmup.envs, "SPYRE_DEVICE_REDUCTIONS", True, raising=False)
    monkeypatch.setattr(warmup.envs, "SPYRE_DEVICE_GREEDY", True, raising=False)
    monkeypatch.setattr(warmup.device_verify, "unsupported_reason", lambda model: None)
    monkeypatch.setattr(warmup.device_greedy, "unsupported_reason", lambda model: None)
    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        warmup,
        "_dummy_run",
        lambda runner, num_tokens, skip_attn: (
            torch.zeros(num_tokens, 4),
            torch.zeros(min(num_tokens, 2), 4),
        ),
    )

    runner = _runner(buckets=(1, 2), max_reqs=2, max_tokens=2)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("cpu")
    runner.model = SimpleNamespace(
        _logits_row_buckets=[],
        compute_logits=lambda h: None,
        compute_greedy_ids=lambda h: None,
    )
    runner._dummy_sampler_run = lambda hidden: None
    runner.speculator = _Speculator()

    warmup.run(runner)

    assert runner.device_reductions_ready is False


def test_run_does_not_arm_device_greedy_after_a_warmup_failure(monkeypatch) -> None:
    monkeypatch.setattr(warmup.envs, "SPYRE_DEVICE_GREEDY", True, raising=False)
    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        warmup,
        "_dummy_run",
        lambda runner, num_tokens, skip_attn: (
            torch.zeros(num_tokens, 4),
            torch.zeros(min(num_tokens, 2), 4),
        ),
    )
    monkeypatch.setattr(warmup.device_greedy, "unsupported_reason", lambda model: None)

    def compute_greedy_ids(hidden):
        raise RuntimeError("DL16_TO_FP32")

    runner = _runner(buckets=(1, 2), max_reqs=2, max_tokens=2)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("cpu")
    runner.model = SimpleNamespace(
        _logits_row_buckets=[1, 2],
        compute_logits=lambda h: None,
        compute_greedy_ids=compute_greedy_ids,
    )
    runner._dummy_sampler_run = lambda hidden: None

    warmup.run(runner)

    assert runner.device_greedy_ready is False


def test_run_does_not_arm_device_reductions_after_a_warmup_failure(monkeypatch) -> None:
    """The last fail-closed layer before serving: an exception in the shard
    reductions at any warmed width leaves the flag off -- the host sampler serves,
    not the engine failing to start."""

    class _Speculator:
        def warm_draft_batches(self) -> None:
            pass

    monkeypatch.setattr(warmup, "SpyreDFlashSpeculator", _Speculator)
    monkeypatch.setattr(warmup.envs, "SPYRE_DEVICE_REDUCTIONS", True, raising=False)
    monkeypatch.setattr(warmup.device_verify, "unsupported_reason", lambda model: None)
    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        warmup,
        "_dummy_run",
        lambda runner, num_tokens, skip_attn: (
            torch.zeros(num_tokens, 4),
            torch.zeros(min(num_tokens, 2), 4),
        ),
    )

    # _warm_shard_reductions is its own exception boundary: a caught failure is
    # what reaches _warm_logits_widths as False.
    monkeypatch.setattr(warmup, "_warm_shard_reductions", lambda wrapper, hidden: False)
    runner = _runner(buckets=(1, 2), max_reqs=2, max_tokens=2)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("cpu")
    runner.model = SimpleNamespace(
        _logits_row_buckets=[1, 2],
        compute_logits=lambda h: None,
    )
    runner._dummy_sampler_run = lambda hidden: None
    runner.speculator = _Speculator()

    warmup.run(runner)

    assert runner.device_reductions_ready is False


def _reductions_call(monkeypatch, *, tp_size: int):
    """The pieces ``_warm_shard_reductions`` reads: a fake processor whose
    ``verify_reductions`` returns CPU logits, the head projection, and the
    cross-check verdict (monkeypatched per test)."""
    logits = torch.randn(2, 128, dtype=torch.float16)
    shard = SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=128)
    lm_head = SimpleNamespace(tp_size=tp_size, shard_indices=shard)
    processor = SimpleNamespace(
        org_vocab_size=128,
        soft_cap=None,
        verify_reductions=lambda head, padded, temperature=None: (None, None, None, logits),
        _real_columns=lambda t, num_real: (torch.arange(t.shape[-1]) < num_real).reshape(1, -1),
    )
    monkeypatch.setattr(
        warmup.LogitsProcessor,
        "_apply_head",
        staticmethod(lambda processor, head, hidden, bias=None: logits),
    )
    monkeypatch.setattr(
        warmup.device_reductions, "crosscheck", lambda *args, **kwargs: (True, "test")
    )
    wrapper = SimpleNamespace(
        lm_head=lm_head,
        logits_processor=processor,
        _padded_logits_rows=lambda hidden: hidden,
    )
    return wrapper, torch.zeros(2, 4)


def _fake_tp_reduce(monkeypatch, *, peer_ok: bool):
    """Agree over a fake TP group: MIN of this rank's vote and ``peer_ok``'s."""
    calls = []

    def all_reduce(tensor, op=None, group=None):
        calls.append((float(tensor), op, group))
        peer = 1.0 if peer_ok else 0.0
        tensor.fill_(min(float(tensor), peer))

    monkeypatch.setattr(warmup, "get_tp_group", lambda: SimpleNamespace(cpu_group="tp-cpu"))
    monkeypatch.setattr(
        warmup, "dist", SimpleNamespace(all_reduce=all_reduce, ReduceOp=SimpleNamespace(MIN="min"))
    )
    return calls


def test_tp_reductions_verdict_is_agreed_over_the_tp_group(monkeypatch) -> None:
    """A rank-local mismatch on one rank disarms every rank: the cross-check
    verdict is MIN-reduced over the TP group before it is returned."""
    wrapper, hidden = _reductions_call(monkeypatch, tp_size=4)
    calls = _fake_tp_reduce(monkeypatch, peer_ok=False)
    warnings = []
    monkeypatch.setattr(warmup.logger, "warning", lambda msg, *args: warnings.append(msg % args))

    assert warmup._warm_shard_reductions(wrapper, hidden) is False
    assert calls == [(1.0, "min", "tp-cpu")]
    assert any("another tensor-parallel rank" in line for line in warnings)


def test_tp_reductions_verdict_agrees_when_every_rank_passes(monkeypatch) -> None:
    wrapper, hidden = _reductions_call(monkeypatch, tp_size=4)
    calls = _fake_tp_reduce(monkeypatch, peer_ok=True)

    assert warmup._warm_shard_reductions(wrapper, hidden) is True
    assert calls == [(1.0, "min", "tp-cpu")]


def test_tp_reductions_local_failure_still_votes_in_the_agreement(monkeypatch) -> None:
    """An exception on this rank must not skip the collective: it votes 0 and
    every rank gets the agreed False instead of hanging at the next width."""

    def verify_raises(head, padded, temperature=None):
        raise RuntimeError("card reduction failed")

    wrapper, hidden = _reductions_call(monkeypatch, tp_size=4)
    wrapper.logits_processor.verify_reductions = verify_raises
    calls = _fake_tp_reduce(monkeypatch, peer_ok=True)

    assert warmup._warm_shard_reductions(wrapper, hidden) is False
    assert calls == [(0.0, "min", "tp-cpu")]


def test_single_card_reductions_verdict_skips_the_collective(monkeypatch) -> None:
    wrapper, hidden = _reductions_call(monkeypatch, tp_size=1)

    def no_tp_group():
        raise AssertionError("no collective on a single card")

    monkeypatch.setattr(warmup, "get_tp_group", no_tp_group)
    assert warmup._warm_shard_reductions(wrapper, hidden) is True


def test_run_logs_the_warmup_line_the_bench_tooling_parses(monkeypatch) -> None:
    """vllm-bench-serve's collect.py reads the model-graph warmup time from this line."""
    import re

    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        warmup, "_dummy_run", lambda runner, n, skip: (torch.zeros(n, 4), torch.zeros(1, 4))
    )
    lines = []
    monkeypatch.setattr(warmup.logger, "info", lambda msg, *args: lines.append(msg % args))
    runner = _runner(buckets=(1, 8), max_reqs=2, max_tokens=8)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("cpu")
    runner.model = SimpleNamespace(_logits_row_buckets=[], compute_logits=lambda hidden: None)

    warmup.run(runner)

    pattern = re.compile(r"Warmup complete in ([\d.]+)s for (\d+) buckets")
    assert [m.group(2) for line in lines if (m := pattern.search(line))] == ["2"]


def test_run_names_why_a_device_sampling_path_stayed_off(monkeypatch) -> None:
    """The arming line states both paths and names the refusal: a gate that
    refuses is otherwise silent, and this line is the only diagnosis."""
    monkeypatch.setattr(warmup.envs, "SPYRE_DEVICE_GREEDY", True, raising=False)
    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        warmup,
        "_dummy_run",
        lambda runner, n, skip: (torch.zeros(n, 4), torch.zeros(1, 4)),
    )
    monkeypatch.setattr(warmup.device_greedy, "unsupported_reason", lambda model: None)
    # A passthrough: this test warms no real device graphs.
    monkeypatch.setattr(warmup, "warm_sample_row_gathers", lambda wrapper, h, w, greedy: greedy)
    lines: list[str] = []
    monkeypatch.setattr(warmup.logger, "info", lambda msg, *args: lines.append(msg % args))
    runner = _runner(buckets=(1, 8), max_reqs=2, max_tokens=8)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("cpu")
    runner.model = SimpleNamespace(_logits_row_buckets=[], compute_logits=lambda hidden: None)

    warmup.run(runner)

    # The runner carries no speculator, so the verify path names that refusal.
    assert (
        "Device sampling paths: greedy armed, verify reductions off -- no DFlash speculator, "
        "random off -- SPYRE_DEVICE_RANDOM=0." in lines
    )


def test_run_warms_the_sampled_row_gathers_at_every_draft_width(monkeypatch) -> None:
    """A spec-decode step samples every draft position and the bonus row per request."""
    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        warmup, "_dummy_run", lambda runner, n, skip: (torch.zeros(n, 4), torch.zeros(1, 4))
    )
    widths = []
    monkeypatch.setattr(
        warmup,
        "warm_sample_row_gathers",
        lambda model, hidden, rows, greedy=False: widths.append(rows),
    )
    runner = _runner(buckets=(1, 4, 16, 64), max_reqs=4, max_tokens=64)
    runner.num_speculative_steps = 3
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("cpu")
    runner.model = SimpleNamespace(_logits_row_buckets=[], compute_logits=lambda h: None)
    runner._dummy_sampler_run = lambda hidden: None

    warmup.run(runner)

    assert widths and all(rows == [1, 4, 16] for rows in widths)


def _builder() -> SpyreAttentionMetadataBuilder:
    return SpyreAttentionMetadataBuilder.__new__(SpyreAttentionMetadataBuilder)


def _group(names, builder) -> SimpleNamespace:
    return SimpleNamespace(layer_names=list(names), metadata_builders=[builder])


def test_draft_layers_record_with_the_drafts_builders_and_its_causality(monkeypatch) -> None:
    """The target's group also lists the draft layers, which share its KV group; recording
    them causal through the target's builder would trace a kernel serving never runs."""
    target, draft = _builder(), _builder()
    recorded = {}

    def record(ctx, caches, builders, *, causal_by_layer):
        recorded.update(builders=builders, causal=causal_by_layer)

    monkeypatch.setattr(warmup, "record_attention_graphs", record)
    model = SimpleNamespace(
        get_draft_kv_cache_layer_names=lambda: ["draft.0", "draft.1"],
        get_draft_attn_causal=lambda: [False, False],
    )
    runner = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=CompilationMode.STOCK_TORCH_COMPILE, static_forward_context={}
        ),
        spyre_kv_caches={},
        attn_groups=[[_group(["target.0", "draft.0", "draft.1"], target)]],
        speculator=SimpleNamespace(
            attn_groups=[[_group(["draft.0", "draft.1"], draft)]], model=model
        ),
    )

    warmup._record_attention(runner)

    assert recorded["builders"] == {"target.0": target, "draft.0": draft, "draft.1": draft}
    assert recorded["causal"] == {"target.0": True, "draft.0": False, "draft.1": False}


def test_run_warms_the_draft_batches_once(monkeypatch) -> None:
    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        warmup, "_dummy_run", lambda runner, n, skip: (torch.zeros(n, 4), torch.zeros(1, 4))
    )
    warmed = []
    speculator = SpyreDFlashSpeculator.__new__(SpyreDFlashSpeculator)
    speculator.warm_draft_batches = lambda: warmed.append(True)
    runner = _runner(buckets=(1,), max_reqs=1, max_tokens=1)
    runner.speculator = speculator
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("cpu")
    runner.model = SimpleNamespace(_logits_row_buckets=[], compute_logits=lambda h: None)
    runner._dummy_sampler_run = lambda hidden: None

    warmup.run(runner)

    assert warmed == [True]


def _parallel_runner(monkeypatch, *, cold, max_reqs=2, chunk=8):
    """run() with the first pass in a fake fork pool: records every dummy run, sampler width
    and MoE warm-up as ("pool" | "loop", what)."""
    import sys
    import types

    from spyre_inference import envs, moe

    monkeypatch.setenv("SPYRE_PARALLEL_WARMUP_PRECOMPILE", "3")
    # These tests count every compute_logits call; device greedy adds its own
    # (test_warm_logits_widths_compiles_device_greedy_only_when_asked covers it).
    monkeypatch.setenv("SPYRE_DEVICE_GREEDY", "0")
    envs.clear_env_cache()
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    runs, pools, checks, resets, in_pool = [], [], [], [], []

    @contextlib.contextmanager
    def fork_inner_compiles(n, timeout_s, placeholders):
        assert placeholders is True
        pool = SimpleNamespace(submitted=0, ok=0, failed=0, time_limited=0, workers=n)
        pools.append(pool)
        in_pool.append(True)
        try:
            yield pool
        finally:
            in_pool.pop()
        pool.ok = pool.submitted

    def second_pass_check(expected=None):
        check = SimpleNamespace(expected=expected, finished=False)
        check.finish = lambda: setattr(check, "finished", True)
        checks.append(check)
        return check

    module = types.SimpleNamespace(
        fork_inner_compiles=fork_inner_compiles, SecondPassCheck=second_pass_check
    )
    monkeypatch.setitem(sys.modules, "torch_spyre._inductor.parallel_precompile", module)
    monkeypatch.setattr(torch._dynamo, "reset", lambda: resets.append(True))

    def where():
        return "pool" if in_pool else "loop"

    def dummy_run(runner, num_tokens, skip_attn):
        runs.append((where(), num_tokens))
        if cold and in_pool:
            pools[-1].submitted += 1
        return torch.zeros(num_tokens, 4), torch.zeros(min(num_tokens, max_reqs), 4)

    monkeypatch.setattr(warmup, "_dummy_run", dummy_run)
    wrapper = SimpleNamespace(
        _logits_row_buckets=[1, max_reqs, chunk],
        compute_logits=lambda hidden: runs.append((where(), f"logits={hidden.shape[0]}")),
    )
    runner = _runner(buckets=(1, chunk), max_reqs=max_reqs, max_tokens=chunk)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("cpu")
    runner.model = wrapper
    runner._dummy_sampler_run = lambda hidden: runs.append((where(), f"rows={hidden.shape[0]}"))

    def warm_opaque_regions(model, sizes, device):
        assert model is wrapper and device == runner.spyre_device
        runs.append((where(), f"moe={sizes}"))

    monkeypatch.setattr(moe, "warm_opaque_regions", warm_opaque_regions)
    return runner, runs, pools, checks, resets


def test_run_precompiles_the_dummies_in_workers_then_runs_the_normal_pass(monkeypatch) -> None:
    runner, runs, pools, checks, resets = _parallel_runner(monkeypatch, cold=True)

    warmup.run(runner)

    # The pool pass runs what the normal pass runs, every bucket then the logits widths, and
    # ends with the experts the opaque MoE op hides from the stand-in blocks.
    one_pass = [8, 1, "logits=8", "rows=2", "rows=1"]
    assert runs == [("pool", s) for s in one_pass] + [("pool", "moe=[8, 1]")] + [
        ("loop", s) for s in one_pass
    ]
    assert pools[0].workers == 3 and pools[0].submitted == 2
    assert resets == [True]  # the stand-in graphs are forgotten before the normal pass
    assert checks[0].expected is None and checks[0].finished  # it warns on misses only


def test_run_on_warm_caches_stops_the_pool_pass_after_the_first_bucket(monkeypatch) -> None:
    runner, runs, pools, checks, resets = _parallel_runner(monkeypatch, cold=False)

    warmup.run(runner)

    one_pass = [8, 1, "logits=8", "rows=2", "rows=1"]
    assert runs == [("pool", 8)] + [("loop", s) for s in one_pass]  # no MoE warm-up either
    assert resets == [] and checks == []  # the first bucket's real graphs stay


def test_run_finishes_the_second_pass_check_before_the_paths_the_pool_skips(monkeypatch) -> None:
    runner, runs, pools, checks, resets = _parallel_runner(monkeypatch, cold=True)
    seen = []
    monkeypatch.setattr(warmup, "_warm_multimodal", lambda *args: seen.append(checks[0].finished))

    warmup.run(runner)

    assert seen == [True]  # the vision graphs do not count as the pool's misses


def test_run_warms_the_logits_widths_after_the_second_pass_check(monkeypatch) -> None:
    runner, runs, pools, checks, resets = _parallel_runner(monkeypatch, cold=True)
    seen = []
    monkeypatch.setattr(
        warmup,
        "_warm_logits_widths",
        lambda *args: seen.append(checks[0].finished if checks else "pool") or (False, False),
    )

    warmup.run(runner)

    # At TP > 1 the copies after the logits all-gather compile only in the normal pass.
    assert seen == ["pool", True]


def test_run_with_enforce_eager_starts_no_workers(monkeypatch) -> None:
    runner, runs, pools, checks, resets = _parallel_runner(monkeypatch, cold=True)
    runner.model_config.enforce_eager = True

    warmup.run(runner)

    assert pools == [] and checks == [] and resets == []
    assert all(where == "loop" for where, _ in runs)


@pytest.mark.parametrize("rows, expected", [(1, [0.6]), (2, [0.6, 0.0])])
def test_warm_shard_reductions_crosschecks_with_a_mixed_temperature_vector(
    monkeypatch, rows, expected
) -> None:
    logits = torch.randn(2, 128, dtype=torch.float16)
    shard = SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=128)
    lm_head = SimpleNamespace(tp_size=1, shard_indices=shard)
    seen = {}

    def verify(head, padded, temperature=None):
        seen["verify"] = temperature
        return None, None, None, logits

    processor = SimpleNamespace(
        org_vocab_size=128,
        soft_cap=None,
        verify_reductions=verify,
        _real_columns=lambda t, num_real: (torch.arange(t.shape[-1]) < num_real).reshape(1, -1),
    )
    monkeypatch.setattr(
        warmup.LogitsProcessor,
        "_apply_head",
        staticmethod(lambda processor, head, hidden, bias=None: logits),
    )

    def crosscheck(raw, values, lse, num_real, soft_cap=None, temperature=None):
        seen["crosscheck"] = temperature
        seen["values"] = values
        return True, "test"

    monkeypatch.setattr(warmup.device_reductions, "crosscheck", crosscheck)
    wrapper = SimpleNamespace(
        lm_head=lm_head,
        logits_processor=processor,
        _padded_logits_rows=lambda hidden: hidden,
    )
    assert warmup._warm_shard_reductions(wrapper, torch.zeros(rows, 4)) is True
    assert seen["verify"].tolist() == pytest.approx(expected)
    assert seen["crosscheck"].tolist() == pytest.approx(expected)
    assert seen["values"].dtype == torch.float32


def test_warm_device_random_warms_each_bucket(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        warmup.device_random, "warm", lambda runner, hidden: calls.append(hidden.shape[0]) or True
    )
    runner = SimpleNamespace(model=SimpleNamespace(_logits_row_buckets=[8, 4, 2]))
    assert warmup._warm_device_random(runner, torch.zeros(6, 4)) is True
    assert calls == [4, 2]


def test_warm_device_random_stops_on_failure(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        warmup.device_random, "warm", lambda runner, hidden: calls.append(hidden.shape[0]) or False
    )
    runner = SimpleNamespace(model=SimpleNamespace(_logits_row_buckets=[8, 4, 2]))
    assert warmup._warm_device_random(runner, torch.zeros(6, 4)) is False
    assert calls == [4]


def test_warm_device_random_refuses_when_no_bucket_was_warmed(monkeypatch) -> None:
    calls = []
    lines: list[str] = []
    monkeypatch.setattr(
        warmup.device_random, "warm", lambda runner, hidden: calls.append(hidden.shape[0]) or True
    )
    monkeypatch.setattr(warmup.logger, "warning", lambda msg, *args: lines.append(msg % args))
    runner = SimpleNamespace(model=SimpleNamespace(_logits_row_buckets=[8, 4]))
    assert warmup._warm_device_random(runner, torch.zeros(2, 4)) is False
    assert calls == []
    runner = SimpleNamespace(model=SimpleNamespace(_logits_row_buckets=[]))
    assert warmup._warm_device_random(runner, torch.zeros(2, 4)) is False
    assert calls == [] and len(lines) == 2


def test_warm_device_residual_agrees_over_tp(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(warmup.device_verify, "warm_residual", lambda runner, widest: True)
    monkeypatch.setattr(
        warmup.device_random,
        "_tp_all_ok",
        lambda ok, tp: calls.append((ok, tp)) or True,
    )
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=2))
    )
    assert warmup._warm_device_residual(runner, torch.zeros(2, 4)) is True
    assert calls == [(True, 2)]


def test_warm_device_residual_disables_on_failure(monkeypatch) -> None:
    calls = []
    lines: list[str] = []

    def boom(runner, widest):
        raise RuntimeError("compile failed")

    monkeypatch.setattr(warmup.device_verify, "warm_residual", boom)
    monkeypatch.setattr(
        warmup.device_random,
        "_tp_all_ok",
        lambda ok, tp: calls.append((ok, tp)) or False,
    )
    monkeypatch.setattr(
        warmup.logger, "warning", lambda msg, *args, **kwargs: lines.append(msg % args)
    )
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1))
    )
    assert warmup._warm_device_residual(runner, torch.zeros(2, 4)) is False
    assert calls == [(False, 1)]
    assert any("warmup failed" in line for line in lines)


@pytest.mark.parametrize("draft_logits,expected", [(None, True), (object(), False)])
def test_run_arms_device_residual_only_for_greedy_drafting(
    monkeypatch, draft_logits, expected
) -> None:
    class _Speculator:
        def __init__(self, draft_logits) -> None:
            self.draft_logits = draft_logits

        def warm_draft_batches(self) -> None:
            pass

    monkeypatch.setattr(warmup, "SpyreDFlashSpeculator", _Speculator)
    monkeypatch.setattr(warmup.envs, "SPYRE_DEVICE_REDUCTIONS", True, raising=False)
    monkeypatch.setattr(warmup.envs, "SPYRE_DEVICE_GREEDY", False, raising=False)
    monkeypatch.setattr(warmup.device_verify, "unsupported_reason", lambda model: None)
    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        warmup,
        "_dummy_run",
        lambda runner, num_tokens, skip_attn: (
            torch.zeros(num_tokens, 4),
            torch.zeros(min(num_tokens, 2), 4),
        ),
    )
    monkeypatch.setattr(warmup, "_warm_shard_reductions", lambda wrapper, hidden: True)
    monkeypatch.setattr(
        warmup, "warm_sample_row_gathers", lambda wrapper, hidden, widths, greedy: greedy
    )
    called: list[int] = []
    monkeypatch.setattr(
        warmup,
        "_warm_device_residual",
        lambda runner, widest: called.append(widest.shape[0]) or True,
    )
    runner = _runner(buckets=(1, 2), max_reqs=2, max_tokens=2)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("spyre")
    runner.model = SimpleNamespace(_logits_row_buckets=[1, 2], compute_logits=lambda h: None)
    runner._dummy_sampler_run = lambda hidden: None
    runner.speculator = _Speculator(draft_logits)

    warmup.run(runner)

    assert runner.device_reductions_ready is True
    assert runner.device_residual_ready is expected
    assert bool(called) is expected


def _random_run_runner(monkeypatch, *, buckets, speculator=None):
    monkeypatch.setattr(warmup.envs, "SPYRE_DEVICE_RANDOM", True, raising=False)
    monkeypatch.setattr(warmup, "allocate_staging_buffers", lambda *args: None)
    monkeypatch.setattr(
        warmup, "_set_spyre_compilation_settings", lambda config: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        warmup, "_dummy_run", lambda runner, n, skip: (torch.zeros(n, 4), torch.zeros(1, 4))
    )
    monkeypatch.setattr(warmup.device_greedy, "unsupported_reason", lambda model: None)
    monkeypatch.setattr(warmup, "warm_sample_row_gathers", lambda wrapper, h, w, greedy: greedy)
    monkeypatch.setattr(warmup, "warm_greedy_ids", lambda wrapper, hidden: True)
    runner = _runner(buckets=(1, 8), max_reqs=2, max_tokens=8)
    runner.speculator = speculator
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.pooling_runner = None
    runner.supports_mm_inputs = False
    runner.get_model = lambda: None
    runner.spyre_kv_caches = {}
    runner.spyre_device = torch.device("cpu")
    runner.model = SimpleNamespace(_logits_row_buckets=buckets, compute_logits=lambda hidden: None)
    runner._dummy_sampler_run = lambda hidden: None
    return runner


def test_run_arms_device_random_when_a_width_warms(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(
        warmup.device_random, "warm", lambda runner, hidden: seen.append(hidden.shape[0]) or True
    )
    lines: list[str] = []
    monkeypatch.setattr(warmup.logger, "info", lambda msg, *args: lines.append(msg % args))
    runner = _random_run_runner(monkeypatch, buckets=[1, 8])

    warmup.run(runner)

    assert seen == [1]  # widest is the dummy's 1 sample row
    assert runner.device_random_ready is True
    assert any("random armed" in line for line in lines)


def test_run_leaves_device_random_off_without_a_warmed_width(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        warmup.device_random, "warm", lambda runner, hidden: calls.append(hidden.shape[0]) or True
    )
    lines: list[str] = []
    monkeypatch.setattr(warmup.logger, "info", lambda msg, *args: lines.append(msg % args))
    runner = _random_run_runner(monkeypatch, buckets=[])

    warmup.run(runner)

    assert calls == []
    assert runner.device_random_ready is False
    assert any("random off -- no width warmed successfully" in line for line in lines)


def test_run_names_a_speculator_as_the_random_refusal(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        warmup.device_random, "warm", lambda runner, hidden: calls.append(hidden.shape[0]) or True
    )
    lines: list[str] = []
    monkeypatch.setattr(warmup.logger, "info", lambda msg, *args: lines.append(msg % args))
    runner = _random_run_runner(monkeypatch, buckets=[1, 8], speculator=SimpleNamespace())

    warmup.run(runner)

    assert calls == []
    assert runner.device_random_ready is False
    assert any("random off -- a speculator" in line for line in lines)


def test_run_names_an_unsupported_model_as_the_random_refusal(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        warmup.device_random, "warm", lambda runner, hidden: calls.append(hidden.shape[0]) or True
    )
    lines: list[str] = []
    monkeypatch.setattr(warmup.logger, "info", lambda msg, *args: lines.append(msg % args))
    runner = _random_run_runner(monkeypatch, buckets=[1, 8])
    monkeypatch.setattr(
        warmup.device_greedy,
        "unsupported_reason",
        lambda model: "the logits are an input",
    )

    warmup.run(runner)

    assert calls == []
    assert runner.device_random_ready is False
    assert any("random off -- the logits are an input" in line for line in lines)


def test_run_disarms_random_when_warm_raises(monkeypatch) -> None:
    def boom(runner, hidden):
        raise RuntimeError("warm failed")

    monkeypatch.setattr(warmup.device_random, "warm", boom)
    lines: list[str] = []
    monkeypatch.setattr(warmup.logger, "info", lambda msg, *args: lines.append(msg % args))
    runner = _random_run_runner(monkeypatch, buckets=[1, 8])

    warmup.run(runner)

    assert runner.device_random_ready is False
    assert any("random off -- no width warmed successfully" in line for line in lines)

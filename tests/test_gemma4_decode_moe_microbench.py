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

"""Tests for the Gemma 4 MoE decode microbench (scripts/microbench/).

``gemma4_decode_moe_microbench.py`` had no tests, unlike its sibling
``spyre_attn_microbench.py``. What a typo would silently break: the argparse
contract (a non-power-of-two or duplicate batch size, or a zero iteration count,
must be refused before the card is touched), the reported stats, the incremental
JSON output, and the dense CPU reference every on-card measurement is checked
against. The on-card test runs the measured region for real: the compiled
``_gathered_tokens`` path at Gemma 4 26B A4B expert dimensions against that
reference, plus the FallbackWarning gate.

Profiling is stubbed in the on-card test: ``_profile_once`` needs a
profiler-enabled torch-spyre build (AIUPTI), which the default wheel lacks, so
the stub keeps the event-aggregation checks deterministic on every build.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "microbench" / "gemma4_decode_moe_microbench.py"

# Written by the script at import time, before any spyre_inference import.
_IMPORT_ENV = ("SPYRE_NUM_CPUS", "VLLM_PLUGINS")


@pytest.fixture(scope="module")
def mb():
    """Load the script as a module with its import-time env writes observable.

    The writes are ``setdefault``, so they only land when the vars are unset:
    pop them first, and restore the process env afterwards, since a direct
    ``os.environ`` write is invisible to monkeypatch.
    """
    saved = {name: os.environ.get(name) for name in _IMPORT_ENV}
    for name in _IMPORT_ENV:
        os.environ.pop(name, None)
    try:
        spec = importlib.util.spec_from_file_location("gemma4_decode_moe_microbench", _SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert os.environ["SPYRE_NUM_CPUS"] == "8"
        assert os.environ["VLLM_PLUGINS"] == "spyre_inference"
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return module


def test_measures_the_gemma4_26b_expert_dimensions(mb):
    """The constants are the layer the benchmark claims to measure."""
    assert (mb.EXPERTS, mb.HIDDEN, mb.INTER, mb.TOP_K) == (128, 2816, 704, 8)
    assert mb.DTYPE is torch.float16
    assert mb.SPAN == "gemma4_decode_moe"


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--batch-sizes", "3"], id="not_a_power_of_two"),
        pytest.param(["--batch-sizes", "0"], id="zero"),
        pytest.param(["--batch-sizes", "4", "4"], id="duplicate"),
        pytest.param(["--iterations", "0"], id="zero_iterations"),
        pytest.param(["--profile-iters", "0"], id="zero_profile_iters"),
        pytest.param(["--warmup-iters", "-1"], id="negative_warmup"),
    ],
)
def test_main_refuses_bad_arguments_before_touching_the_card(mb, monkeypatch, capsys, argv):
    monkeypatch.setattr(sys, "argv", ["microbench", *argv])
    with pytest.raises(SystemExit) as exc:
        mb.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert (
        "must contain positive powers of two" in err
        or "must not contain duplicates" in err
        or "must be positive and warmup-iters non-negative" in err
    )


def test_main_defaults_and_incremental_output(mb, monkeypatch, capsys, tmp_path):
    """The defaults reach _run_batch, and --output is rewritten after every batch."""
    monkeypatch.setenv("SPYRE_NUM_CPUS", "8")
    monkeypatch.setattr(mb.torch, "set_num_threads", lambda n: None)
    seen = []

    def fake_run(batch_size, layer, weights, args):
        seen.append((batch_size, args))
        return {
            "latency_ms": {"median_ms": 1.0},
            "compute_device_event_sum_ms": {"median_ms": 0.5},
            "memcpy_memset_event_sum_ms": {"median_ms": 0.1},
            "device_event_counts": [1],
            "fallback_clean": True,
        }

    monkeypatch.setattr(mb, "_device_layer", lambda seed: (object(), {}))
    monkeypatch.setattr(mb, "_run_batch", fake_run)
    out = tmp_path / "results.json"
    monkeypatch.setattr(
        sys, "argv", ["microbench", "--batch-sizes", "1", "2", "--output", str(out)]
    )
    mb.main()

    assert [batch for batch, _ in seen] == [1, 2]
    args = seen[0][1]
    assert (args.iterations, args.warmup_iters, args.profile_iters, args.seed) == (10, 3, 3, 0)
    assert args.output == out

    payload = json.loads(out.read_text())
    assert payload["shape"] == {
        "experts": mb.EXPERTS,
        "hidden": mb.HIDDEN,
        "intermediate": mb.INTER,
        "top_k": mb.TOP_K,
        "dtype": str(mb.DTYPE),
    }
    assert [m["latency_ms"]["median_ms"] for m in payload["measurements"]] == [1.0, 1.0]
    assert not list(tmp_path.rglob("*.tmp"))

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(line["batch_size"], line["fallback_clean"]) for line in lines] == [
        (1, True),
        (2, True),
    ]


def test_stats_reports_mean_median_min_max_and_samples(mb):
    assert mb._stats([3.0, 1.0, 2.0]) == {
        "mean_ms": 2.0,
        "median_ms": 2.0,
        "min_ms": 1.0,
        "max_ms": 3.0,
        "samples_ms": [3.0, 1.0, 2.0],
    }


def test_write_output_creates_parents_and_leaves_no_temporary(mb, tmp_path):
    path = tmp_path / "nested" / "results.json"
    payload = {"measurements": [{"batch_size": 1}]}
    mb._write_output(path, payload)
    assert json.loads(path.read_text()) == payload
    assert path.read_text().endswith("\n")
    assert not list(tmp_path.rglob("*.tmp"))
    mb._write_output(path, {"measurements": []})
    assert json.loads(path.read_text()) == {"measurements": []}


def test_dense_reference_matches_an_independent_moe(mb):
    """The reference every on-card measurement is gated on, checked against an
    independently-formulated batched computation."""
    torch.manual_seed(0)
    tokens, experts, hidden, inter = 5, 10, 4, 3
    x = torch.randn(tokens, hidden)
    router_logits = torch.randn(tokens, experts)
    weights = {
        "gate": torch.randn(experts, hidden, inter) * 0.5,
        "up": torch.randn(experts, hidden, inter) * 0.5,
        "down": torch.randn(experts, inter, hidden) * 0.5,
    }

    out = mb._dense_reference(x, router_logits, weights)

    probs = torch.softmax(router_logits, dim=-1)
    selected, indices = torch.topk(probs, mb.TOP_K, dim=-1)
    route_weights = selected / selected.sum(-1, keepdim=True)
    gate = torch.nn.functional.gelu(
        torch.einsum("th,ehi->tei", x, weights["gate"]), approximate="tanh"
    )
    up = torch.einsum("th,ehi->tei", x, weights["up"])
    expert_out = torch.einsum("tei,eid->ted", gate * up, weights["down"])
    ref = torch.zeros(tokens, hidden)
    for token in range(tokens):
        for slot in range(mb.TOP_K):
            expert = int(indices[token, slot])
            ref[token] += expert_out[token, expert] * float(route_weights[token, slot])
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_run_batch_matches_the_reference_and_is_fallback_clean(mb, monkeypatch):
    """The measured path on the card: the compiled _gathered_tokens region at
    Gemma 4 expert dimensions, checked against the dense CPU reference, with the
    FallbackWarning gate armed. Profiling is stubbed; see the module docstring."""
    if not spyre_available():
        pytest.skip("needs Spyre")

    layer, weights = mb._device_layer(0)
    events = [
        {"name": "spyre::moe_gathered", "duration_us": 500.0},
        {"name": "Memcpy DtoH", "duration_us": 100.0},
    ]
    monkeypatch.setattr(mb, "_profile_once", lambda region, args: (1.5, events))

    args = SimpleNamespace(seed=0, warmup_iters=0, iterations=1, profile_iters=1)
    result = mb._run_batch(1, layer, weights, args)

    assert result["batch_size"] == 1
    assert result["shape"] == {
        "experts": mb.EXPERTS,
        "hidden": mb.HIDDEN,
        "intermediate": mb.INTER,
        "top_k": mb.TOP_K,
        "dtype": str(mb.DTYPE),
    }
    assert result["fallback_clean"] is True
    assert result["correctness"] == "matches dense CPU reference"
    assert result["compile_and_first_run_s"] > 0
    assert (result["warmup_iters"], result["iterations"], result["profile_iters"]) == (0, 1, 1)

    assert len(result["latency_ms"]["samples_ms"]) == 1
    assert result["latency_ms"]["samples_ms"][0] > 0

    assert result["profiled_cpu_span_ms"]["samples_ms"] == [1.5]
    assert result["all_device_event_sum_ms"]["samples_ms"] == [0.6]
    assert result["compute_device_event_sum_ms"]["samples_ms"] == [0.5]
    assert result["memcpy_memset_event_sum_ms"]["samples_ms"] == [0.1]
    assert result["device_event_counts"] == [2]
    assert result["profiled_device_events"] == [{"iteration": 1, "events": events}]

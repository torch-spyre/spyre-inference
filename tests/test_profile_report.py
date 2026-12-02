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

"""CPU-only tests for scripts/profile_report.py, on synthetic traces (no hardware).

The reasons this tool exists are the invariants worth holding: a step is timed
start-to-start and not by its own box, the trailing 0-token step is what times the last
decode, and neither TTFT nor ITL is reported when the trace cannot support it (a window
that opens mid-generation, or steps that aggregate several requests).
"""

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "profile_report.py"
_spec = importlib.util.spec_from_file_location("profile_report", _SCRIPT)
assert _spec and _spec.loader
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

PREFILL = "execute_context_1(512)_generation_0(0)"
CHUNK = "execute_context_1(256)_generation_0(0)"
DECODE = "execute_context_0(0)_generation_1(1)"
IDLE = "execute_context_0(0)_generation_0(0)"
DETAILED = "execute_512_context_1(sq512sk512sqsq262144sqsk262144)_generation_0(sq0sk0sqsq0sqsk0)"


def _trace(path: Path, boxes, cat: str = "user_annotation") -> Path:
    """Write a chrome trace of (name, start_ms, duration_ms) boxes."""
    events = [
        {
            "ph": "X",
            "cat": cat,
            "name": name,
            "ts": start_ms * 1000.0,
            "dur": duration_ms * 1000.0,
            "pid": 1,
            "tid": 1,
        }
        for name, start_ms, duration_ms in boxes
    ]
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as f:
            json.dump({"traceEvents": events}, f)
    else:
        path.write_text(json.dumps({"traceEvents": events}))
    return path


def test_a_step_is_timed_start_to_start_not_by_its_own_box(tmp_path):
    # The box wraps execute_model, which only queues the forward; sample_tokens runs after
    # it closes and holds the device sync, so the box is a fraction of the step.
    trace = _trace(
        tmp_path / "a.pt.trace.json",
        [(PREFILL, 0, 134), (DECODE, 569, 52), (DECODE, 658, 52), (IDLE, 747, 0.03)],
    )
    result = tool.report(trace)

    assert result["ttft_ms"] == pytest.approx(569)
    assert result["itl_ms"] == pytest.approx([89, 89])
    # The durations that would have been reported instead, had the boxes been trusted.
    assert [step["queue_ms"] for step in result["steps"]] == pytest.approx([134, 52, 52])


def test_the_trailing_idle_step_times_the_last_decode_without_being_a_token(tmp_path):
    boxes = [(PREFILL, 0, 134), (DECODE, 569, 52), (IDLE, 658, 0.03)]
    result = tool.report(_trace(tmp_path / "with.pt.trace.json", boxes))

    assert [step["label"] for step in result["steps"]] == ["prefill_0001", "itl_0001"]
    assert result["idle_steps"] == 1
    assert result["untimed_steps"] == 0
    assert result["itl_ms"] == pytest.approx([89])

    # Without it the final decode has nothing to measure against, and is not guessed at.
    cut = tool.report(_trace(tmp_path / "without.pt.trace.json", boxes[:-1]))
    assert cut["itl_ms"] == []
    assert cut["untimed_steps"] == 1
    assert cut["steps"][-1]["total_ms"] is None


def test_the_detailed_annotation_form_is_read_too(tmp_path):
    result = tool.report(
        _trace(tmp_path / "d.pt.trace.json", [(DETAILED, 0, 134), (DECODE, 569, 52)])
    )

    assert result["steps"][0]["kind"] == "prefill"
    assert result["steps"][0]["tokens"] == 512
    assert result["ttft_ms"] == pytest.approx(569)


def test_a_step_is_not_counted_twice_when_the_device_projects_the_annotation(tmp_path):
    path = tmp_path / "both.pt.trace.json"
    host = [
        {"ph": "X", "cat": "user_annotation", "name": name, "ts": ts, "dur": 1000, "pid": 1}
        for name, ts in [(PREFILL, 0), (DECODE, 569_000), (IDLE, 658_000)]
    ]
    device = [dict(event, cat="gpu_user_annotation", ts=event["ts"] + 40) for event in host]
    path.write_text(json.dumps({"traceEvents": host + device}))

    result = tool.report(path)

    assert len(result["steps"]) == 2
    assert result["ttft_ms"] == pytest.approx(569)


def test_a_chunked_prefill_spans_every_chunk_in_ttft(tmp_path):
    # The first token lands in the sample_tokens of the *last* chunk.
    result = tool.report(
        _trace(
            tmp_path / "c.pt.trace.json",
            [(CHUNK, 0, 70), (CHUNK, 300, 70), (DECODE, 700, 52), (IDLE, 789, 0.03)],
        )
    )

    assert result["ttft_ms"] == pytest.approx(700)
    assert [step["label"] for step in result["steps"]][:2] == ["prefill_0001", "prefill_0002"]
    assert result["itl_ms"] == pytest.approx([89])


def test_a_window_that_opens_mid_generation_reports_itl_but_no_ttft(tmp_path):
    result = tool.report(
        _trace(tmp_path / "m.pt.trace.json", [(DECODE, 0, 52), (DECODE, 89, 52), (IDLE, 178, 0.03)])
    )

    assert result["ttft_ms"] is None
    assert result["itl_ms"] == pytest.approx([89, 89])


def test_steps_carrying_several_requests_are_reported_but_not_attributed(tmp_path):
    # The annotation sums over the batch, so this spacing is not one request's ITL.
    batched = "execute_context_0(0)_generation_4(4)"
    result = tool.report(
        _trace(tmp_path / "b.pt.trace.json", [(batched, 0, 60), (batched, 95, 60)])
    )

    assert result["batched"] is True
    assert result["ttft_ms"] is None
    assert result["itl_ms"] == []
    assert [step["label"] for step in result["steps"]] == ["step_0001", "step_0002"]


def test_a_trace_without_engine_steps_reports_nothing(tmp_path):
    result = tool.report(
        _trace(tmp_path / "n.pt.trace.json", [("aten::mm", 0, 3), ("host::synchronize", 4, 90)])
    )

    assert result["steps"] == []
    assert result["ttft_ms"] is None


def test_a_compressed_trace_is_read(tmp_path):
    trace = _trace(
        tmp_path / "z.pt.trace.json.gz", [(PREFILL, 0, 134), (DECODE, 569, 52), (IDLE, 658, 0.03)]
    )

    assert tool.report(trace)["ttft_ms"] == pytest.approx(569)


def test_the_sidecars_beside_the_trace_carry_load_and_compile(tmp_path):
    (tmp_path / "engine.7.json").write_text(json.dumps({"max_num_seqs": 1, "max_model_len": 520}))
    (tmp_path / "phases.7.jsonl").write_text(
        "\n".join(
            json.dumps({"t": t, "phase": phase, "pid": 7})
            for t, phase in [
                (100.0, "weight_load"),
                (156.2, "compile_warmup"),
                (294.6, "ready"),
                (767.9, "shutdown"),
                (768.4, "stopped"),
            ]
        )
    )

    limits, phases = tool.read_sidecars(tmp_path)

    assert limits == {"7": {"max_num_seqs": 1, "max_model_len": 520}}
    # Every phase has a duration: the worker's last mark is the end of the timeline.
    assert phases["7"] == [
        {"phase": "weight_load", "seconds": pytest.approx(56.2)},
        {"phase": "compile_warmup", "seconds": pytest.approx(138.4)},
        {"phase": "ready", "seconds": pytest.approx(473.3)},
        {"phase": "shutdown", "seconds": pytest.approx(0.5)},
        {"phase": "stopped", "seconds": None},
    ]


def test_a_truncated_sidecar_is_skipped_rather_than_raising(tmp_path):
    (tmp_path / "engine.7.json").write_text('{"max_num_seqs": 1')
    (tmp_path / "phases.7.jsonl").write_text('{"t": 1.0, "phase": "weight_load"}\n{"t": 2.0')

    assert tool.read_sidecars(tmp_path) == ({}, {})


def test_the_cli_prints_the_table_and_the_summary(tmp_path, capsys):
    _trace(tmp_path / "x.pt.trace.json", [(PREFILL, 0, 134), (DECODE, 569, 52), (IDLE, 658, 0.03)])
    (tmp_path / "engine.7.json").write_text(json.dumps({"max_num_seqs": 1}))

    assert tool.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out

    assert "engine pid 7  max_num_seqs=1" in out
    assert "ttft   569.0 ms" in out
    assert "itl    1 steps" in out
    assert "prefill_0001" in out and "itl_0001" in out


def test_the_cli_emits_json(tmp_path, capsys):
    _trace(tmp_path / "x.pt.trace.json", [(PREFILL, 0, 134), (DECODE, 569, 52), (IDLE, 658, 0.03)])

    assert tool.main([str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["traces"][0]["ttft_ms"] == pytest.approx(569)
    assert payload["traces"][0]["steps"][0]["kind"] == "prefill"


def test_a_path_with_no_trace_fails(tmp_path, capsys):
    assert tool.main([str(tmp_path)]) == 1
    assert "no .pt.trace.json" in capsys.readouterr().err

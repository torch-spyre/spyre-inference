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

"""The per-rank step trace: its rows, and the worker overrides that fill them.

No device: the writer is host code, and upstream's execute path is replaced.
"""

import json
import logging
import os
from pathlib import Path

import pytest
from vllm.v1.core.sched.output import IterationDetails
from vllm.v1.worker.gpu_worker import Worker

from spyre_inference.v1.worker.spyre.step_trace import StepTraceWriter
from spyre_inference.v1.worker.spyre.worker import SpyreWorkerV2

from .fakes import make_fake_scheduler_output

_LOGGER = "spyre_inference.v1.worker.spyre.step_trace"


def _rows(directory: Path, rank: int = 0) -> list[dict]:
    return [
        json.loads(line)
        for path in sorted(directory.glob(f"step_trace.rank{rank}.*.jsonl"))
        for line in path.read_text().splitlines()
    ]


def _prefill(tokens: int = 64) -> IterationDetails:
    return IterationDetails(num_prefill_requests=1, num_prefill_tokens=tokens)


def _decode(requests: int = 4) -> IterationDetails:
    return IterationDetails(num_decode_requests=requests, num_decode_tokens=requests)


def test_a_row_lands_per_step_and_prefill_is_told_from_decode(tmp_path: Path) -> None:
    writer = StepTraceWriter(str(tmp_path), 0)
    writer.record(_prefill(2048), 2696.0)
    writer.record(_decode(), 41.9)
    writer.record(_decode(), 23.41)
    writer.close()

    rows = _rows(tmp_path)
    assert [row["kind"] for row in rows] == ["ttft", "itl", "itl"]
    assert [row["index"] for row in rows] == [0, 1, 2]
    assert rows[0] == {
        "index": 0,
        "kind": "ttft",
        "step_ms": 2696.0,
        "ctx_requests": 1,
        "ctx_tokens": 2048,
        "gen_requests": 0,
        "gen_tokens": 0,
    }
    assert rows[2]["step_ms"] == 23.41 and rows[2]["gen_tokens"] == 4


def test_each_rank_keeps_its_own_file(tmp_path: Path) -> None:
    """A TP case runs one worker per rank, all pointed at one directory."""
    for rank in range(4):
        writer = StepTraceWriter(str(tmp_path), rank)
        writer.record(_decode(rank + 1), 10.0 * (rank + 1))
        writer.close()

    assert len(list(tmp_path.iterdir())) == 4
    assert [_rows(tmp_path, rank)[0]["step_ms"] for rank in range(4)] == [10.0, 20.0, 30.0, 40.0]


def test_the_file_is_named_for_the_rank_and_the_process(tmp_path: Path) -> None:
    """A repeated case restarts the server into one dir; the pid splits them."""
    StepTraceWriter(str(tmp_path), 2).close()

    (path,) = tmp_path.iterdir()
    assert path.name == f"step_trace.rank2.{os.getpid()}.jsonl"


def test_an_undescribed_iteration_warns_once_and_records_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    writer = StepTraceWriter(str(tmp_path), 0)
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        caplog.clear()
        writer.record(None, 10.0)
        writer.record(None, 11.0)
    writer.close()

    assert len(caplog.records) == 1
    assert _rows(tmp_path) == []


def test_upstream_still_names_the_counts_the_rows_carry() -> None:
    """IterationDetails calls these "temporary aliases"; a rename must not
    silently record zeros.
    """
    details = IterationDetails(
        num_prefill_requests=1, num_prefill_tokens=8, num_decode_requests=2, num_decode_tokens=2
    )
    assert (details.num_ctx_requests, details.num_ctx_tokens) == (1, 8)
    assert (details.num_generation_requests, details.num_generation_tokens) == (2, 2)


def _worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: object = "out"
) -> SpyreWorkerV2:
    """A worker with only the step-trace state, over a stubbed execute path."""
    monkeypatch.setattr(Worker, "execute_model", lambda self, scheduler_output: output)
    monkeypatch.setattr(Worker, "sample_tokens", lambda self, grammar_output: output)
    # Upstream's own shutdown reads attributes object.__new__ never set.
    monkeypatch.setattr(Worker, "shutdown", lambda self: None)
    worker = object.__new__(SpyreWorkerV2)
    worker._step_trace = StepTraceWriter(str(tmp_path), 0)
    return worker


def test_a_step_is_recorded_from_execute_through_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = _worker(tmp_path, monkeypatch)
    scheduler_output = make_fake_scheduler_output({"req": 8})
    scheduler_output.iteration_details = _prefill(8)

    worker.execute_model(scheduler_output)
    worker.sample_tokens(None)
    worker.shutdown()

    (row,) = _rows(tmp_path)
    assert row["kind"] == "ttft" and row["ctx_tokens"] == 8
    assert row["step_ms"] >= 0


def test_a_step_scheduling_nothing_is_not_a_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine skips a 0-token iteration, so the axis skips it too."""
    worker = _worker(tmp_path, monkeypatch)
    scheduler_output = make_fake_scheduler_output({})
    scheduler_output.iteration_details = IterationDetails()

    worker.execute_model(scheduler_output)
    worker.sample_tokens(None)
    worker.shutdown()

    assert _rows(tmp_path) == []


def test_a_failed_step_records_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """sample_tokens returns None when its execute_model failed."""
    worker = _worker(tmp_path, monkeypatch, output=None)
    scheduler_output = make_fake_scheduler_output({"req": 8})
    scheduler_output.iteration_details = _decode()

    worker.execute_model(scheduler_output)
    worker.sample_tokens(None)
    worker.shutdown()

    assert _rows(tmp_path) == []


def test_with_tracing_off_the_overrides_write_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Worker, "execute_model", lambda self, scheduler_output: "out")
    monkeypatch.setattr(Worker, "sample_tokens", lambda self, grammar_output: "out")
    worker = object.__new__(SpyreWorkerV2)
    scheduler_output = make_fake_scheduler_output({"req": 8})
    scheduler_output.iteration_details = _prefill(8)

    worker.execute_model(scheduler_output)
    worker.sample_tokens(None)

    assert list(tmp_path.iterdir()) == []

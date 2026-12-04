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

"""CPU-only tests for the report renderer (no hardware, no result of a real run).

What a reader of the HTML depends on: the statistic is the one that was asked for,
a delta is coloured by whether it is better for that metric, a count stays whole,
repeats are found wherever the plan put them, and a number whose case the catalog
does not declare says so instead of looking comparable.
"""

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "benchmarks" / "tools" / "report.py"
sys.path.insert(0, str(_SCRIPT.parent))
_spec = importlib.util.spec_from_file_location("bench_report", _SCRIPT)
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)

CASE = "serve_granite41-8b_tp4_cics"


def _result(**overrides) -> dict:
    data = {
        "completed": 100,
        "failed": 0,
        "duration": 1800.0,
        "output_throughput": 50.0,
        "mean_itl_ms": 95.0,
        "mean_ttft_ms": 2000.0,
        "p99_itl_ms": 300.0,
        "server_startup_sec": 400.0,
    }
    data.update(overrides)
    return data


def _leg(root: Path, *results: dict) -> Path:
    """One leg directory, one repeat-NNN subdir per result, as the plan lays them out."""
    for i, data in enumerate(results, 1):
        d = root / f"repeat-{i:03d}"
        d.mkdir(parents=True)
        (d / f"{CASE}.json").write_text(json.dumps(data))
    return root


def _catalog(tmp_path: Path, **context) -> Path:
    """A one-case catalog, so the method line has something to read."""
    out = tmp_path / "catalog" / "decoder"
    out.mkdir(parents=True)
    spec = {
        "spec": {
            "workload": {"load": {"concurrency": 4, "requests": 100}},
            "run": {"cache": "warm"},
            **({"context": context} if context else {}),
        }
    }
    (out / f"{CASE.replace('_', '-')}.yaml").write_text(json.dumps(spec))
    return tmp_path / "catalog"


# ── aggregation ──


@pytest.mark.parametrize("statistic,expected", [("median", 50.0), ("mean", 51.0)])
def test_the_statistic_is_the_one_asked_for(statistic, expected):
    runs = [_result(output_throughput=48.0), _result(output_throughput=50.0)]
    runs.append(_result(output_throughput=55.0))
    assert report.aggregate(runs, "output_throughput", statistic) == expected


def test_a_single_repeat_is_its_own_value():
    assert report.aggregate([_result()], "output_throughput", "median") == 50.0


def test_a_key_no_repeat_carries_is_absent_not_zero():
    assert report.aggregate([_result()], "fallback_count", "median") is None
    assert report.aggregate([], "output_throughput", "median") is None


# ── deltas ──


@pytest.mark.parametrize(
    "base,target,kind,cls",
    [
        (50.0, 60.0, "higher", "d-good"),
        (50.0, 50.5, "higher", ""),
        (50.0, 47.0, "higher", "d-warn"),
        (50.0, 40.0, "higher", "d-bad"),
        (100.0, 80.0, "lower", "d-good"),
        (100.0, 105.0, "lower", "d-warn"),
        (100.0, 150.0, "lower", "d-bad"),
    ],
)
def test_a_delta_is_coloured_by_whether_it_is_better(base, target, kind, cls):
    text, got = report.delta(base, target, kind)
    assert got == cls and text


def test_a_count_that_did_not_move_gets_no_delta():
    assert report.delta(100, 100, "count") == ("", "")
    assert report.delta(100, 99, "count") == ("−1.0%", "")


def test_a_missing_or_zero_baseline_gets_no_delta():
    assert report.delta(None, 50.0, "higher") == ("", "")
    assert report.delta(0, 50.0, "higher") == ("", "")


def test_a_count_stays_whole_after_the_median_makes_it_a_float():
    assert report.fmt(100.0, "completed", "count") == "100"
    assert report.fmt(400.0, "server_startup_sec", "lower") == "400.0"
    assert report.fmt(None, "completed", "count") == report.DASH


# ── reading a leg ──


def test_repeats_are_found_and_fallbacks_hoisted(tmp_path):
    _leg(tmp_path / "main", _result(spyre_fallbacks={"count": 2, "ops": ["aten.cos.default"]}))
    (tmp_path / "main" / f"{CASE}_startup.json").write_text(json.dumps({"mode": "default"}))

    runs = report.read_leg(tmp_path / "main")

    assert list(runs) == [CASE]
    assert runs[CASE][0]["fallback_count"] == 2


def test_a_file_that_is_not_a_benchmark_result_is_skipped(tmp_path):
    root = tmp_path / "main"
    root.mkdir()
    (root / "leg.json").write_text(json.dumps({"label": "main"}))
    (root / "broken.json").write_text("{not json")

    assert report.read_leg(root) == {}


# ── the document ──


def _render(tmp_path, catalog: Path, statistic: str = "median") -> str:
    legs = {
        "main": report.read_leg(_leg(tmp_path / "main", _result(), _result())),
        "pr": report.read_leg(
            _leg(
                tmp_path / "pr",
                _result(output_throughput=60.0, mean_itl_ms=80.0),
                _result(output_throughput=60.0, mean_itl_ms=80.0),
            )
        ),
    }
    args = Namespace(baseline="main", title="t", statistic=statistic, catalog=catalog)
    return report.render(args, legs, [CASE])


def test_the_method_line_states_the_declared_facets(tmp_path):
    catalog = _catalog(tmp_path, length_mode="dataset", itl_def="token_gap")

    out = _render(tmp_path, catalog)

    assert "length_mode <b>dataset</b>" in out
    assert "itl_def <b>token_gap</b>" in out
    assert "concurrency <b>4</b>" in out


def test_an_undeclared_case_says_its_method_is_unstated(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()

    out = _render(tmp_path, empty)

    assert "method is unstated" in out or "unstated" in out
    assert "length_mode" not in out


def test_the_table_carries_the_baseline_the_target_and_the_delta(tmp_path):
    out = _render(tmp_path, _catalog(tmp_path))

    assert "<th>main</th>" in out and "<th>pr</th>" in out
    assert "+20.0%" in out and "d-good" in out
    assert "−15.8%" in out
    assert "median of a leg&#x27;s repeats" in out or "median of a leg's repeats" in out
    assert "main: 2 repeat(s)" in out and "pr: 2 repeat(s)" in out


def test_the_statistic_named_in_the_prose_is_the_one_used(tmp_path):
    out = _render(tmp_path, _catalog(tmp_path), statistic="mean")

    assert "mean of a leg" in out

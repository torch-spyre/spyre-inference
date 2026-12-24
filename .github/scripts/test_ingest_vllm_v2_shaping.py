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

"""The vLLM v2 write path: the entry shaping, and what the shared writer makes of it.

benchmark_runs is the ONLY perf fact written -- the HUD's oss_ci_benchmark_v3 pair is a
materialized view over it -- so everything the dashboard reads has to survive this shaping.
The collapse and merge assertions run through the real insert_benchmarks rather than a local
copy of its rules, because a reimplementation here would stay green while the library moved.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import types

import pytest

_SCRIPT = pathlib.Path(__file__).resolve().parent / "ingest_vllm_benchmarks.py"
# The shaping lives in the ingest library, shared with offline results bundles.
vllm = pytest.importorskip("spyre_clickhouse_ingest.vllm")
_DbError = pytest.importorskip("clickhouse_connect.driver.exceptions").DatabaseError
_RUN = "dab2a67f-14bf-53be-b6e4-fc9642086e47"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("ingest_vllm_benchmarks", _SCRIPT)
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    except ModuleNotFoundError as exc:
        pytest.skip(f"ingest deps unavailable: {exc}")
    return m


class _Client:
    """Captures what the writer would send. `query` answers the identity-dedup probe with
    no known ids, so every identity row this leg derives is offered for insert."""

    def __init__(self):
        self.inserted: dict[str, list] = {}

    def query(self, *_a, **_k):
        return types.SimpleNamespace(result_rows=[])

    def insert(self, table, rows, column_names=None, database=None):
        self.inserted.setdefault(table, []).extend(
            [dict(zip(column_names, r, strict=True)) for r in rows]
        )


def _flat(metric="latency", actual=1.5, test_name="latency_tp1_in64_out64", **extra):
    """One flat results_v3 row, the only input shape the v2 write path accepts."""
    base = {
        "test_name": test_name,
        "head_sha": "abc123",
        "model": "granite",
        "device": "spyre",
        "arch": "x86_64",
        "hardware_type": "IBM_Spyre",
    }
    base.update(extra)
    return {
        "timestamp": 1,
        "repo": "torch-spyre/spyre-inference",
        "head_branch": "main",
        "workflow_id": 7,
        "run_attempt": 1,
        "job_id": 9,
        "metric": metric,
        "actual": actual,
        "target": 2.0,
        "extra": json.dumps(base),
    }


def _write(mod, rows):
    """Run the real writer over these flat rows and return (benchmarks, benchmark_runs)."""
    from spyre_clickhouse_ingest import insert_benchmarks

    client = _Client()
    insert_benchmarks(
        client, "v2", mod.BENCH_COMPONENT, _RUN, vllm.bench_entries(rows), report_kind="vllm"
    )
    return client.inserted.get("benchmarks", []), client.inserted.get("benchmark_runs", [])


# --- _parse_input_shapes ---------------------------------------------------------------


def test_parse_input_shapes_reads_all_three_discriminators(mod):
    assert vllm.parse_input_shapes("latency_tp4_in128_out256") == {
        "tensor_parallel": "4",
        "input_len": "128",
        "output_len": "256",
    }


@pytest.mark.parametrize("name", ["", "latency", "serve_tpX_inY", "throughput_tp_in_out"])
def test_parse_input_shapes_ignores_non_numeric_tokens(mod, name):
    # A bare prefix with no digits is not a shape; emitting one would fabricate a
    # discriminator and split one benchmark's history in two.
    assert vllm.parse_input_shapes(name) == {}


def test_shapes_discriminate_two_runs_of_one_benchmark(mod):
    # tp1 and tp4 were indistinguishable in the flat table, and they are hash inputs here.
    idents_a, _ = _write(mod, [_flat(test_name="latency_tp1_in64_out64")])
    idents_b, _ = _write(mod, [_flat(test_name="latency_tp4_in64_out64")])
    assert idents_a[0]["benchmark_id"] != idents_b[0]["benchmark_id"]


# --- entry shaping ---------------------------------------------------------------------


def test_entries_carry_what_the_flat_write_dropped(mod):
    (entry,) = vllm.bench_entries([_flat()])
    assert entry["name"] == "latency_tp1_in64_out64", "the flat write hardcodes one constant"
    assert entry["backend"] == "spyre", "backend is the HUD's pivot axis"
    assert entry["props"]["model"] == "granite"
    assert entry["measurements"] == {"latency": [1.5]}, "samples are an Array, not a scalar"


def test_run_props_carry_the_ci_coordinates_the_hud_view_reads(mod):
    # oss_ci_benchmark_v3_mv reads these off benchmark_runs.props; it cannot see them
    # otherwise, and a guess would put a wrong commit on a chart.
    (entry,) = vllm.bench_entries([_flat()])
    assert entry["run_props"] == {
        "repo": "torch-spyre/spyre-inference",
        "head_branch": "main",
        "workflow_id": "7",
        "run_attempt": "1",
        "job_id": "9",
        "head_sha": "abc123",
        "arch": "x86_64",
        "hardware_type": "IBM_Spyre",
        "unit.latency": "s",
    }


def test_metric_samples_stay_floats(mod):
    (entry,) = vllm.bench_entries([_flat(actual="2.5")])
    (samples,) = entry["measurements"].values()
    assert samples == [2.5] and all(isinstance(s, float) for s in samples)


def test_run_mode_comes_from_the_test_name_prefix(mod):
    for name, mode in (("serve_tp1", "serve"), ("throughput_tp1", "throughput")):
        (entry,) = vllm.bench_entries([_flat(test_name=name)])
        assert entry["props"]["run_mode"] == mode


def test_which_file_reported_it_does_not_split_the_benchmark(mod):
    # Both the native json and the .pytorch.json feed one benchmark, and a benchmark_id is
    # a content hash of the name -- so the two must converge before they reach the hash.
    assert vllm.bench_name("latency_tp1.json") == vllm.bench_name("latency_tp1.pytorch.json")
    a = _flat(test_name="latency_tp1")
    b = _flat(test_name="latency_tp1", metric="p90")
    idents, _facts = _write(mod, [a, b])
    assert len(idents) == 1


def test_unnamed_benchmarks_are_skipped_not_merged(mod):
    # An id over a blank name would collide every unidentifiable benchmark onto one identity.
    assert vllm.bench_entries([_flat(test_name="")]) == []


def test_iterations_stays_zero_when_unreported(mod):
    flat = [_flat(metric=m) for m in ("p50", "p90", "p99")]
    _idents, (fact,) = _write(mod, flat)
    assert fact["iterations"] == 0


def test_iterations_is_counted_once_per_benchmark(mod):
    # insert_benchmarks SUMS iterations across merged entries; per-metric copies would
    # report 3 metrics x 10 iterations as 30.
    flat = [_flat(metric=m, iterations=10) for m in ("avg_latency", "p50_latency", "p99_latency")]
    _idents, (fact,) = _write(mod, flat)
    assert fact["iterations"] == 10


@pytest.mark.parametrize(
    "record, n",
    [
        ({"avg_latency": 1.0, "latencies": [1.0] * 10, "percentiles": {}}, 10),
        ({"requests_per_second": 2.0, "tokens_per_second": 3.0, "num_requests": 16}, 1),
        # serve also carries a `latencies` list; its n is the completed request count.
        ({"request_throughput": 1.0, "completed": 32, "latencies": [1.0] * 40}, 32),
        ({"benchmark": {}, "metric": {}}, 0),
    ],
)
def test_sample_count_per_vllm_schema(mod, record, n):
    assert vllm.sample_count(record) == n


def test_units_ride_run_props_per_metric(mod):
    flat = [
        _flat(metric=m) for m in ("latency", "p99_latency", "mean_ttft_ms", "tokens_per_second")
    ]
    _idents, (fact,) = _write(mod, flat)
    assert {k: v for k, v in fact["props"].items() if k.startswith("unit.")} == {
        "unit.latency": "s",
        "unit.p99_latency": "s",
        "unit.mean_ttft_ms": "ms",
        "unit.tokens_per_second": "tok/s",
    }


# --- extract_rows: one source per metric -----------------------------------------------


def _extract(mod, monkeypatch, tmp_path, files):
    for name, record in files.items():
        (tmp_path / name).write_text(json.dumps(record), encoding="utf-8")

    return vllm.extract_rows(str(tmp_path), "main", "abc", "7", "0", "wf", 0)


def _pytorch(name, values, model="granite"):
    return {
        "benchmark": {"name": "vLLM benchmark"},
        "model": {"name": model},
        "metric": {"name": name, "benchmark_values": values},
    }


def test_a_metric_in_both_files_is_stored_once(mod, monkeypatch, tmp_path):
    rows = _extract(
        mod,
        monkeypatch,
        tmp_path,
        {
            "throughput_x.pytorch.json": [
                _pytorch("requests_per_second", [2.0]),
                _pytorch("tokens_per_second", [280.0]),
            ],
            "throughput_x.json": {
                "elapsed_time": 7.3,
                "num_requests": 16,
                "requests_per_second": 2.0,
                "tokens_per_second": 280.0,
            },
        },
    )
    _idents, (fact,) = _write(mod, rows)
    assert fact["measurements"] == {
        "requests_per_second": [2.0],
        "tokens_per_second": [280.0],
        "elapsed_time": [7.3],
    }
    assert fact["iterations"] == 1


def test_iterations_survive_when_every_native_metric_dedups_away(mod, monkeypatch, tmp_path):
    rows = _extract(
        mod,
        monkeypatch,
        tmp_path,
        {
            "throughput_x.pytorch.json": [
                _pytorch("requests_per_second", [2.0]),
                _pytorch("tokens_per_second", [280.0]),
            ],
            "throughput_x.json": {
                "num_requests": 16,
                "requests_per_second": 2.0,
                "tokens_per_second": 280.0,
            },
        },
    )
    _idents, (fact,) = _write(mod, rows)
    assert set(fact["measurements"]) == {"requests_per_second", "tokens_per_second"}
    assert fact["iterations"] == 1


def test_native_adds_only_what_pytorch_lacks(mod, monkeypatch, tmp_path):
    rows = _extract(
        mod,
        monkeypatch,
        tmp_path,
        {
            "latency_x.pytorch.json": [_pytorch("latency", [1.5, 1.6])],
            "latency_x.json": {
                "avg_latency": 1.55,
                "latencies": [1.5, 1.6],
                "percentiles": {"50": 1.55},
            },
        },
    )
    _idents, (fact,) = _write(mod, rows)
    assert fact["measurements"] == {
        "latency": [1.5, 1.6],
        "avg_latency": [1.55],
        "p50_latency": [1.55],
    }
    assert fact["iterations"] == 2


def test_native_alone_is_ingested_whole(mod, monkeypatch, tmp_path):
    # SAVE_TO_PYTORCH_BENCHMARK_FORMAT unset: the native file is the only source.
    rows = _extract(
        mod,
        monkeypatch,
        tmp_path,
        {"throughput_x.json": {"elapsed_time": 7.3, "requests_per_second": 2.0}},
    )
    assert {r["metric"] for r in rows} == {"elapsed_time", "requests_per_second"}


# --- what the shared writer makes of them ----------------------------------------------


def test_many_metrics_of_one_benchmark_collapse_to_one_row(mod):
    # 26 metrics of one benchmark are ONE measurement. A row per metric would multiply
    # every trend point by the metric count.
    flat = [_flat(metric=m, actual=i) for i, m in enumerate(["p50", "p90", "p99", "mean"])]
    idents, facts = _write(mod, flat)
    assert len(facts) == 1, f"expected one collapsed row, got {len(facts)}"
    assert set(facts[0]["measurements"]) == {"p50", "p90", "p99", "mean"}
    assert len(idents) == 1


def test_backend_splits_facts_but_not_identity(mod):
    # backend is a COLUMN, never a hash input: it is the axis a cross-backend comparison
    # pivots on, so folding it into identity would make the two sides different benchmarks.
    idents, facts = _write(mod, [_flat(device="spyre"), _flat(device="cpu")])
    assert len(idents) == 1, "one benchmark identity across backends"
    assert {f["backend"] for f in facts} == {"spyre", "cpu"}
    assert len({f["benchmark_id"] for f in facts}) == 1


def test_two_files_reporting_one_benchmark_merge_richer_props(mod):
    # The merge must not lose a field when the same benchmark arrives twice.
    a = _flat(test_name="latency_tp1_in64_out64", model="latency_tp1_in64_out64")
    b = _flat(test_name="latency_tp1_in64_out64", model="granite-3b")
    (ident,), _facts = _write(mod, [a, b])
    assert ident["props"]["tensor_parallel"] == "1"
    assert ident["props"]["model"] == "granite-3b"


def test_repeated_metrics_of_one_benchmark_become_samples(mod):
    # Map(String, Array(Float64)) exists to keep both: overwriting froze variance at zero.
    _idents, (fact,) = _write(
        mod, [_flat(metric="p50", actual=1.0), _flat(metric="p50", actual=2.0)]
    )
    assert fact["measurements"]["p50"] == [1.0, 2.0]


def test_run_id_and_report_kind_are_stamped_on_every_fact_row(mod):
    # report_kind scopes the dedup probe, so it must reach the row the probe reads.
    flat = [_flat(metric="p50"), _flat(metric="p90", test_name="serve_tp1_in8_out8")]
    _idents, facts = _write(mod, flat)
    assert facts and all(f["run_id"] == _RUN for f in facts)
    assert all(f["props"]["report_kind"] == "vllm" for f in facts)


# --- _write_artifact_results: the leg's artifact and its verdict ------------------------

_BASE = "6ecddb3f-1809-533f-9552-fafdba8a331d"


def _artifact_write(mod, rows, monkeypatch, base=_BASE, tables=True, **leg):
    """Run the real _write_artifact_results over these flat rows; return what it inserted."""
    monkeypatch.setattr(mod, "base_artifact_id", lambda *a, **k: base)
    monkeypatch.setattr(mod, "tables_present", lambda *a, **k: tables)
    fields = dict(
        sha="abc123def4567890",
        rpm_lock="",
        installed="",
        arch="amd64",
        test_type="perf",
        state="passed",
        repository="torch-spyre/spyre-inference",
        gha_run_id="36128188844",
        branch="main",
    )
    fields.update(leg)
    client = _Client()
    mod._write_artifact_results(client, "v2", rows, _RUN, types.SimpleNamespace(**fields))
    return client.inserted


def test_leg_writes_its_artifact_and_a_performance_verdict(mod, monkeypatch):
    got = _artifact_write(mod, [_flat()], monkeypatch, state="failed")
    (artifact,) = got["artifacts"]
    (result,) = got["artifact_results"]
    assert artifact["component"] == "spyre-inference"
    assert artifact["props"]["base_artifact_id"] == _BASE
    assert artifact["props"]["installed"] == "spyre-inference@abc123def456"
    assert (artifact["identity_deps"], artifact["props"]["source"]) == ([f"base={_BASE}"], "gha")
    assert result["artifact_id"] == artifact["artifact_id"] != _BASE
    assert (result["run_id"], result["result_kind"], result["test_type"]) == (
        _RUN,
        "performance",
        "perf",
    )
    assert result["state"] == "failed"
    assert result["props"]["run_url"].endswith(
        "/torch-spyre/spyre-inference/actions/runs/36128188844"
    )


def test_a_refused_record_skips_the_link_not_the_ingest(mod, monkeypatch, caplog):
    def refuse(*_a, **_k):
        raise ValueError("gha record: its inputs hash to another id")

    monkeypatch.setattr(mod, "ensure", refuse)
    with caplog.at_level("WARNING"):
        assert _artifact_write(mod, [_flat()], monkeypatch) == {}
    assert "benchmark rows unaffected" in caplog.text


def test_no_base_id_means_no_link(mod, monkeypatch):
    assert _artifact_write(mod, [_flat()], monkeypatch, base="") == {}


def test_missing_artifact_tables_skip_the_link_quietly(mod, monkeypatch, caplog):
    with caplog.at_level("INFO"):
        assert _artifact_write(mod, [_flat()], monkeypatch, tables=False) == {}
    assert "artifact link skipped" in caplog.text
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_artifact_results_duration_sums_elapsed_time_rows(mod, monkeypatch):
    rows = [
        _flat(metric="elapsed_time", actual=12.5, test_name="throughput_a"),
        _flat(metric="elapsed_time", actual=7.5, test_name="throughput_b"),
        _flat(metric="requests_per_second", actual=42.0, test_name="throughput_a"),
    ]
    (result,) = _artifact_write(mod, rows, monkeypatch)["artifact_results"]
    assert result["duration_s"] == pytest.approx(20.0)


def test_artifact_results_duration_is_zero_without_elapsed_time(mod, monkeypatch):
    # A latency/serve-only leg reports no elapsed_time metric, so duration_s stays 0.0.
    rows = [_flat(metric="avg_latency", actual=0.42, test_name="latency_a")]
    (result,) = _artifact_write(mod, rows, monkeypatch)["artifact_results"]
    assert result["duration_s"] == 0.0


def test_the_leg_artifact_carries_the_ci_tags(mod, monkeypatch):
    import spyre_clickhouse_ingest as lib

    seen = {}

    def ci_tags(event, repo, branch, sha, pr, day=None):
        seen.update(event=event, repo=repo, branch=branch, sha=sha, day=day)
        return [("spyre-inference@abc123def456", "main")]

    monkeypatch.setattr(lib, "ci_tags", ci_tags, raising=False)
    got = _artifact_write(mod, [_flat()], monkeypatch, ci_event="push", pr_number="0")
    assert [(t["tag"], t["tag_family"]) for t in got["artifact_tags"]] == [
        ("spyre-inference@abc123def456", "main")
    ]
    assert (seen["event"], seen["branch"], seen["sha"]) == ("push", "main", "abc123def4567890")


# --- parallel perf legs sharing one run_id -------------------------------------------------


def test_a_keyed_leg_dedups_on_its_own_key(mod, monkeypatch):
    calls = []
    monkeypatch.setattr(mod, "write_benchmarks", lambda *a, **k: calls.append(k))

    mod._write_v2_benchmarks(_Client(), "v2", [_flat()], _RUN, "org-m-tp4")
    mod._write_v2_benchmarks(_Client(), "v2", [_flat()], _RUN)

    # append rides with the leg key, not with row_props: the dedup probe reads only upload_id.
    assert calls == [
        {"row_props": {"upload_id": "org-m-tp4"}, "append": True},
        {"row_props": None, "append": False},
    ]


def test_the_purpose_reaches_benchmark_runs_props_on_both_calls(mod, monkeypatch):
    """row_props lands in benchmark_runs.props, which the views expose as run_props. The unkeyed call
    passed none at all before, so a leg without a leg key silently dropped its cadence."""
    calls = []
    monkeypatch.setattr(mod, "write_benchmarks", lambda *a, **k: calls.append(k))

    mod._write_v2_benchmarks(_Client(), "v2", [_flat()], _RUN, "org-m-tp4", "nightly")
    mod._write_v2_benchmarks(_Client(), "v2", [_flat()], _RUN, "", "nightly")

    assert calls == [
        {"row_props": {"upload_id": "org-m-tp4", "run.purpose": "nightly"}, "append": True},
        {"row_props": {"run.purpose": "nightly"}, "append": False},
    ]


def test_no_purpose_writes_no_purpose_key(mod, monkeypatch):
    """An absent cadence is absent, never the empty string: the verdict views test the key's value."""
    calls = []
    monkeypatch.setattr(mod, "write_benchmarks", lambda *a, **k: calls.append(k))
    mod._write_v2_benchmarks(_Client(), "v2", [_flat()], _RUN, "org-m-tp4", "")
    assert "run.purpose" not in calls[0]["row_props"]


@pytest.mark.parametrize(
    ("given", "stored"),
    [("nightly", "nightly"), ("  Nightly  ", "nightly"), ("on-demand", "on-demand"), ("", "")],
)
def test_a_purpose_is_normalised_the_way_the_ingest_normalises_it(mod, given, stored):
    assert mod.purpose_value(given) == stored


@pytest.mark.parametrize("bad", ["9lives", "a" * 33, "has space", "semi;colon", "-leading"])
def test_a_purpose_the_warehouse_would_reject_fails_here_instead(mod, bad):
    """Better a failed leg than a row carrying a cadence nothing matches."""
    with pytest.raises(SystemExit):
        mod.purpose_value(bad)


@pytest.mark.parametrize(
    ("leg_key", "state", "supersede"),
    [("org-m-tp4", "failed", True), ("org-m-tp4", "passed", False), ("", "failed", False)],
)
def test_only_a_failed_keyed_leg_supersedes_the_verdict(
    mod, monkeypatch, leg_key, state, supersede
):
    seen = {}
    monkeypatch.setattr(mod, "insert_artifact_result", lambda *a, **k: seen.update(k) or True)

    _artifact_write(mod, [_flat()], monkeypatch, state=state, leg_key=leg_key)

    assert seen["supersede"] is supersede


# --- what a denied write costs the leg -----------------------------------------------------
#
# oss_ci_benchmark_metadata_mv reads oss_ci_benchmark_v3 back, so a login inserting
# benchmark_runs needs SELECT there too, and only an admin can add that grant.

_DENIED = (
    "Received ClickHouse exception, code: 497, server response: Code: 497. DB::Exception: "
    "***: Not enough privileges. To execute this query, it's necessary to have the grant "
    "SELECT(repo, benchmark, model, runners, metric, head_branch, head_sha, workflow_id, "
    "timestamp) ON spyre_v2.oss_ci_benchmark_v3: while pushing to view "
    "spyre_v2.oss_ci_benchmark_metadata_mv: while pushing to view "
    "spyre_v2.oss_ci_benchmark_v3_mv: While executing WaitForAsyncInsert. (ACCESS_DENIED)"
)


class _Coded(Exception):
    """show_clickhouse_errors=False: the code survives only as the attribute."""

    def __init__(self, code):
        super().__init__("Unrecognized ClickHouse error")
        self.code = code


def _main(mod, monkeypatch, boom=None):
    argv = ["ingest", "--results-dir", "d", "--branch", "main", "--sha", "abc", "--gha-run-id", "7"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(mod, "extract_rows", lambda **_k: [_flat()])

    def insert(*_a, **_k):
        if boom is not None:
            raise boom

    monkeypatch.setattr(mod, "insert_to_clickhouse", insert)
    mod.main()


def test_a_denied_write_annotates_instead_of_failing_the_leg(mod, monkeypatch, capsys):
    _main(mod, monkeypatch, boom=_DbError(_DENIED))
    out = capsys.readouterr().out
    assert out.startswith("::error title=ClickHouse ingest denied::")
    # GitHub reads a workflow command to the end of the line, so a wrapped message loses its tail.
    assert len(out.splitlines()) == 1
    assert "CLICKHOUSE_V2_USER" in out
    assert "SELECT(repo" in out and "spyre_v2.oss_ci_benchmark_v3" in out


def test_any_other_write_failure_still_fails_the_leg(mod, monkeypatch):
    with pytest.raises(_DbError):
        _main(mod, monkeypatch, boom=_DbError("Code: 241. DB::Exception: Memory limit exceeded"))


def test_denied_is_read_from_the_code_when_the_detail_is_suppressed(mod):
    assert mod.denied_grant(_Coded(497))
    assert not mod.denied_grant(_Coded(241))


def test_denied_is_seen_through_a_wrapped_error(mod):
    try:
        try:
            raise _DbError(_DENIED)
        except _DbError as exc:
            raise RuntimeError("v2 perf write failed") from exc
    except RuntimeError as exc:
        assert mod.denied_grant(exc)


def test_a_bare_code_in_a_message_is_not_a_grant_gap(mod):
    # Benchmark text can carry anything; only the server's own `Code: N. DB::Exception:` counts.
    assert not mod.denied_grant(_DbError("benchmark name: Code: 497 ON a bench"))

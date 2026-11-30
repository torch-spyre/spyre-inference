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

"""The per-test env/phases/compile-summary records written beside a benchmark.

No card and no vLLM: the records are host facts plus bookkeeping, and the one
end-to-end case fakes the bench subprocess.
"""

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / ".github" / "scripts" / "run_vllm_benchmarks.py"
sys.path.insert(0, str(_SCRIPT.parent))
bench_support = importlib.import_module("bench_support")
_spec = importlib.util.spec_from_file_location("run_vllm_benchmarks", _SCRIPT)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

Recorder = bench_support.Recorder


def _rec(tmp_path, name="t", config=None):
    return Recorder(tmp_path, name, config if config is not None else {"bench_type": "latency"})


def _summary(total_s, passes, cache):
    return json.dumps({"v": 1, "total_s": total_s, "passes": passes, "cache": cache})


def _knobs_of(results_dir, name="t"):
    return json.loads((Path(results_dir) / name / "env.json").read_text())["knobs"]


# ── where the records land ──


def test_records_land_in_a_subdirectory_not_the_results_root(tmp_path):
    """The ingest globs `<results-dir>/*.json`; these must never appear in it."""
    _rec(tmp_path).write()
    assert sorted(p.name for p in (tmp_path / "t").iterdir()) == ["env.json", "phases.json"]
    assert list(tmp_path.glob("*.json")) == []


def test_two_tests_do_not_share_a_directory(tmp_path):
    _rec(tmp_path, "a").write()
    _rec(tmp_path, "b").write()
    assert (tmp_path / "a" / "env.json").is_file()
    assert (tmp_path / "b" / "env.json").is_file()


# ── phases ──


def test_phases_are_closed_in_order(tmp_path):
    rec = _rec(tmp_path)
    rec.mark("load")
    rec.mark("serve")
    rec.write()
    phases = json.loads((tmp_path / "t" / "phases.json").read_text())["phases"]
    assert [p["name"] for p in phases] == ["load", "serve"]
    assert all(p["t_end"] is not None for p in phases), "write() must close the open phase"
    assert all(p["t_end"] >= p["t_start"] for p in phases)
    assert phases[1]["t_start"] >= phases[0]["t_end"]


def test_phases_file_is_written_even_with_no_marks(tmp_path):
    _rec(tmp_path).write()
    assert json.loads((tmp_path / "t" / "phases.json").read_text())["phases"] == []


def test_server_startup_is_recorded(tmp_path):
    rec = _rec(tmp_path)
    rec.set_server_startup(12.5)
    rec.write()
    d = json.loads((tmp_path / "t" / "phases.json").read_text())
    assert d["server_startup_sec"] == 12.5
    assert d["clock"] == "monotonic"


# ── merging profile_hooks' per-process phase boundaries ──


def _marks(*rows):
    return "".join(json.dumps({"t": t, "phase": p, "pid": i}) + "\n" for t, p, i in rows)


def _phases_of(results_dir, name="t"):
    return json.loads((Path(results_dir) / name / "phases.json").read_text())["phases"]


def _dur(phase):
    return round(phase["t_end"] - phase["t_start"], 3)


def test_worker_boundaries_become_spans_beside_the_harness_ones(tmp_path):
    rec = _rec(tmp_path)
    rec.mark("load")
    rec.profile_dir.mkdir(parents=True)
    t0 = time.time()
    (rec.profile_dir / "phases.7.jsonl").write_text(
        _marks(
            (t0, "weight_load", 7),
            (t0 + 2, "compile_warmup", 7),
            (t0 + 5, "ready", 7),
        )
    )
    rec.write()
    phases = _phases_of(tmp_path)
    worker = {p["name"]: p for p in phases if p["source"] == "worker"}
    assert [p["name"] for p in phases if p["source"] == "harness"] == ["load"]
    # The wall -> monotonic shift is one subtraction, so a span keeps its duration.
    assert _dur(worker["weight_load"]) == 2.0
    assert _dur(worker["compile_warmup"]) == 3.0
    assert worker["ready"]["t_end"] is None, "nobody closed the last phase"


def test_a_phase_runs_from_the_first_rank_in_to_the_last_rank_out(tmp_path):
    rec = _rec(tmp_path)
    rec.profile_dir.mkdir(parents=True)
    t0 = time.time()
    (rec.profile_dir / "phases.1.jsonl").write_text(
        _marks((t0, "weight_load", 1), (t0 + 2, "ready", 1))
    )
    (rec.profile_dir / "phases.2.jsonl").write_text(
        _marks((t0 + 1, "weight_load", 2), (t0 + 6, "ready", 2))
    )
    rec.write()
    wl = next(p for p in _phases_of(tmp_path) if p["name"] == "weight_load")
    assert _dur(wl) == 6.0, "the slowest rank bounds the phase"


def test_malformed_worker_marks_are_skipped_not_raised(tmp_path):
    rec = _rec(tmp_path)
    rec.profile_dir.mkdir(parents=True)
    t0 = time.time()
    (rec.profile_dir / "phases.3.jsonl").write_text(
        "not json\n"
        + json.dumps({"t": float("inf"), "phase": "infinite"})
        + "\n"
        + json.dumps({"t": t0, "phase": ""})
        + "\n"
        + json.dumps({"t": None, "phase": "no_time"})
        + "\n"
        + _marks((t0, "weight_load", 3), (t0 + 1, "ready", 3))
    )
    rec.write()
    assert {p["name"] for p in _phases_of(tmp_path) if p["source"] == "worker"} == {
        "weight_load",
        "ready",
    }


def test_no_worker_files_leaves_the_harness_phases_alone(tmp_path):
    rec = _rec(tmp_path)
    rec.mark("load")
    rec.write()
    assert [p["name"] for p in _phases_of(tmp_path)] == ["load"]


# ── the child's environment ──


def test_child_env_points_at_this_test_and_turns_timing_on(tmp_path):
    rec = _rec(tmp_path)
    env = {}
    rec.child_env(env)
    assert env[bench_support.COMPILE_SUMMARY_VAR] == str(tmp_path / "t" / "compile")
    assert env[bench_support.TIMING_VAR] == "1"


def test_child_env_does_not_overrule_an_operator(tmp_path):
    env = {bench_support.COMPILE_SUMMARY_VAR: "/their/dir", bench_support.TIMING_VAR: "0"}
    _rec(tmp_path).child_env(env)
    assert env[bench_support.COMPILE_SUMMARY_VAR] == "/their/dir"
    assert env[bench_support.TIMING_VAR] == "0"


# ── which knobs the record names ──


def test_knobs_are_the_benchmarks_own_env_not_this_process(tmp_path, monkeypatch):
    """The per-test `environment_variables:` block is merged into the child env alone."""
    monkeypatch.setenv("SPYRE_ATTN_KV_LADDER", "the runners value")
    rec = _rec(tmp_path)
    rec.child_env({"SPYRE_ATTN_KV_LADDER": "this tests value", "AIU_WORLD_SIZE": "4"})
    rec.write()
    knobs = _knobs_of(tmp_path)
    assert knobs["SPYRE_ATTN_KV_LADDER"] == "this tests value"
    assert knobs["AIU_WORLD_SIZE"] == "4", "the card count a run asked for is a knob"
    assert knobs[bench_support.TIMING_VAR] == "1", "including the ones child_env itself set"


def test_two_tests_record_their_own_knobs(tmp_path):
    """env_fingerprint is cached, so the knobs must not be frozen along with it."""
    one, four = _rec(tmp_path, "one"), _rec(tmp_path, "four")
    one.child_env({"SPYRE_DEVICES": "0"})
    four.child_env({"SPYRE_DEVICES": "0,1,2,3"})
    one.write()
    four.write()
    assert _knobs_of(tmp_path, "one")["SPYRE_DEVICES"] == "0"
    assert _knobs_of(tmp_path, "four")["SPYRE_DEVICES"] == "0,1,2,3"


def test_knobs_leave_out_what_does_not_steer_the_stack(tmp_path):
    """The record is shared: it names stack knobs, not the whole environment."""
    rec = _rec(tmp_path)
    rec.child_env({"HF_TOKEN": "a secret", "PATH": "/usr/bin", "SPYRE_DEVICES": "0"})
    rec.write()
    assert _knobs_of(tmp_path) == {
        "SPYRE_DEVICES": "0",
        bench_support.COMPILE_SUMMARY_VAR: str(tmp_path / "t" / "compile"),
        bench_support.TIMING_VAR: "1",
        bench_support.PROFILE_DIR_VAR: str(tmp_path / "t" / "profile"),
    }


def test_knobs_leave_out_the_services_kubernetes_injects(tmp_path):
    """Half a pod's SPYRE_/VLLM_ variables are Service addresses, and cluster IPs are not knobs."""
    rec = _rec(tmp_path)
    rec.child_env(
        {
            "SPYRE_GRAFANA_SERVICE_HOST": "172.30.9.129",
            "SPYRE_GRAFANA_SERVICE_PORT": "3000",
            "SPYRE_GRAFANA_SERVICE_PORT_SERVICE": "3000",
            "SPYRE_GRAFANA_PORT": "tcp://172.30.9.129:3000",
            "SPYRE_GRAFANA_PORT_3000_TCP": "tcp://172.30.9.129:3000",
            "SPYRE_GRAFANA_PORT_3000_TCP_ADDR": "172.30.9.129",
            "SPYRE_GRAFANA_PORT_3000_TCP_PORT": "3000",
            "SPYRE_GRAFANA_PORT_3000_TCP_PROTO": "tcp",
            "VLLM_BENCH_SPYRE_SVC_SERVICE_PORT_HTTP": "3000",
            # Kept: a port a run chose is a knob, unlike a Service address it was handed.
            "VLLM_PORT": "8000",
            "SPYRE_DEVICES": "0",
        }
    )
    rec.write()
    knobs = _knobs_of(tmp_path)
    assert {k for k in knobs if "172.30" in knobs[k]} == set()
    assert knobs["VLLM_PORT"] == "8000"
    assert knobs["SPYRE_DEVICES"] == "0"
    assert [k for k in knobs if "GRAFANA" in k or "_SVC_" in k] == []


# ── merging torch-spyre's per-process summaries ──


def test_compile_summaries_merge_across_processes(tmp_path):
    rec = _rec(tmp_path)
    rec.compile_dir.mkdir(parents=True)
    (rec.compile_dir / "compile_summary.1.json").write_text(
        _summary(2.0, {"P:a": 0.5}, {"entries": 2, "hits": 1, "misses": 1})
    )
    (rec.compile_dir / "compile_summary.2.json").write_text(
        _summary(3.0, {"P:a": 0.25, "P:b": 1.0}, {"entries": 1, "hits": 0, "misses": 1})
    )
    rec.write()
    merged = json.loads((tmp_path / "t" / "compile_summary.json").read_text())
    assert merged["total_s"] == 5.0
    assert merged["passes"] == {"P:a": 0.75, "P:b": 1.0}
    assert merged["cache"] == {"entries": 3, "hits": 1, "misses": 2}
    assert merged["n_processes"] == 2


def test_no_summary_file_when_the_image_wrote_none(tmp_path):
    """An older image writes nothing; that is absence, not an empty measurement."""
    rec = _rec(tmp_path)
    rec.write()
    assert not (tmp_path / "t" / "compile_summary.json").exists()


def test_a_malformed_summary_is_skipped_not_fatal(tmp_path):
    rec = _rec(tmp_path)
    rec.compile_dir.mkdir(parents=True)
    (rec.compile_dir / "compile_summary.1.json").write_text("{not json")
    (rec.compile_dir / "compile_summary.2.json").write_text(
        _summary(4.0, {}, {"entries": 1, "hits": 0, "misses": 1})
    )
    rec.write()
    merged = json.loads((tmp_path / "t" / "compile_summary.json").read_text())
    assert merged["total_s"] == 4.0
    assert merged["n_processes"] == 2, "both files were seen; one carried nothing usable"


def test_a_summary_with_null_fields_does_not_break_the_merge(tmp_path):
    rec = _rec(tmp_path)
    rec.compile_dir.mkdir(parents=True)
    (rec.compile_dir / "compile_summary.1.json").write_text(
        json.dumps({"total_s": None, "passes": None, "cache": None})
    )
    rec.write()
    merged = json.loads((tmp_path / "t" / "compile_summary.json").read_text())
    assert merged["total_s"] == 0.0 and merged["passes"] == {}


# ── which cards the record names ──


@pytest.fixture
def fake_host(tmp_path, monkeypatch):
    """A host whose /sys, and a container whose /dev/vfio, are under tmp_path."""
    root = tmp_path / "host"
    (root / "dev/vfio").mkdir(parents=True)
    (root / "dev/vfio/vfio").touch()  # the VFIO container node; not a card
    monkeypatch.setattr(bench_support, "VFIO_DIR", str(root / "dev/vfio"))
    monkeypatch.setattr(bench_support, "IOMMU_GROUPS", str(root / "sys/kernel/iommu_groups"))
    monkeypatch.setattr(bench_support, "PCI_DEVICES", str(root / "sys/bus/pci/devices"))
    return root


def _card(root: Path, pci: str, group: str | None = None) -> None:
    """A Spyre card on the host; with `group`, one assigned to this container too."""
    dev = root / "sys/bus/pci/devices" / pci
    dev.mkdir(parents=True)
    (dev / "vendor").write_text("0x1014\n")
    (dev / "class").write_text("0x120000\n")
    (dev / "device").write_text("0x06a7\n")
    (dev / "current_link_width").write_text("16\n")
    if group is None:
        return
    (root / "dev/vfio" / group).touch()
    devices = root / "sys/kernel/iommu_groups" / group / "devices"
    devices.mkdir(parents=True)
    (devices / pci).symlink_to(dev)


def test_cards_are_the_ones_assigned_here_not_every_card_on_the_machine(fake_host):
    """/sys is not namespaced: a pod sees all twelve and can open only the one it was given."""
    _card(fake_host, "0000:a1:00.0", group="47")
    for slot in range(2, 13):
        _card(fake_host, f"0000:a{slot}:00.0")
    missing = {}
    cards = bench_support._cards(missing)
    assert [c["pci"] for c in cards] == ["0000:a1:00.0"]
    assert cards[0]["iommu_group"] == "47"
    assert cards[0]["current_link_width"] == "16", "the per-card sysfs detail still comes along"
    assert missing == {}
    assert bench_support._cards_on_host() == 12, "the machine's own count stays, as context"


def test_no_assigned_card_is_reported_as_none(fake_host):
    _card(fake_host, "0000:a1:00.0")
    missing = {}
    assert bench_support._cards(missing) == []
    assert "cards" in missing


def test_an_assigned_group_with_no_visible_device_still_counts(fake_host):
    """A restricted /sys must not make an assigned card vanish from the count."""
    (fake_host / "dev/vfio/47").touch()
    missing = {}
    cards = bench_support._cards(missing)
    assert cards == [{"iommu_group": "47"}]
    assert "card.47" in missing


# ── the environment fingerprint ──


def test_env_fingerprint_never_raises_and_says_what_it_could_not_read():
    """Runs on any host: off Linux the /proc and /sys reads fail and must be reported."""
    fp = bench_support.env_fingerprint()
    assert isinstance(fp, dict)
    assert isinstance(fp["_missing"], dict)


def test_env_fingerprint_is_cached():
    assert bench_support.env_fingerprint() is bench_support.env_fingerprint()


def test_env_json_carries_the_keys_the_ingest_reads(tmp_path):
    """torch-spyre's benchmeta reader keys off these names; renaming one drops a prop."""
    _rec(tmp_path).write()
    env = json.loads((tmp_path / "t" / "env.json").read_text())
    keys = ("host", "cpu", "cgroup", "mem_total_b", "kernel", "os", "cards", "card_kind", "knobs")
    for key in keys:
        assert key in env, key
    assert {"model", "threads"} <= set(env["cpu"])
    assert {"cpu_max", "memory_max"} <= set(env["cgroup"])


def test_runtime_config_is_kept_beside_the_host_facts(tmp_path):
    _rec(tmp_path, config={"bench_type": "serve", "parameters": {"num-prompts": 8}}).write()
    env = json.loads((tmp_path / "t" / "env.json").read_text())
    assert env["runtime_config"]["parameters"]["num-prompts"] == 8


def test_an_unwritable_directory_does_not_fail_the_benchmark(tmp_path):
    """A record is best-effort: losing it must never turn a passing run into a failure."""
    blocked = tmp_path / "file"
    blocked.write_text("not a directory")
    Recorder(blocked, "t", {}).write()


# ── end to end through the runner, with the bench subprocess faked ──


def test_run_benchmark_writes_the_records_and_no_extra_result_json(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, env=None, **kwargs):
        seen["env"] = env
        # vllm bench writes its own result JSON; stand in for it.
        (tmp_path / "t.json").write_text("{}")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setattr(runner, "_make_sampler", lambda: runner._Noop())
    monkeypatch.setattr(runner, "write_resource_metrics", lambda *a, **k: None)

    failure = runner.run_benchmark(
        bench_type="latency",
        test_name="t",
        parameters={"model": "m"},
        env_config={},
        results_dir=tmp_path,
        spyre_devices="0",
        aiu_world_size="1",
    )
    assert failure is None
    assert (tmp_path / "t" / "env.json").is_file()
    assert (tmp_path / "t" / "phases.json").is_file()
    # The ingest reads this glob: only the bench's own result may appear in it.
    assert [p.name for p in tmp_path.glob("*.json")] == ["t.json"]
    assert seen["env"][bench_support.COMPILE_SUMMARY_VAR] == str(tmp_path / "t" / "compile")
    phases = json.loads((tmp_path / "t" / "phases.json").read_text())["phases"]
    assert [p["name"] for p in phases] == ["run"]


def test_the_record_names_the_knobs_the_run_was_actually_given(tmp_path, monkeypatch):
    """Through the runner: the per-test block and the device vars reach env.json."""
    monkeypatch.setattr(
        runner.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", "")
    )
    monkeypatch.setattr(runner, "_make_sampler", lambda: runner._Noop())
    monkeypatch.setattr(runner, "write_resource_metrics", lambda *a, **k: None)

    runner.run_benchmark(
        bench_type="latency",
        test_name="t",
        parameters={"model": "m"},
        env_config={"SPYRE_ATTN_KV_LADDER": "1"},
        results_dir=tmp_path,
        spyre_devices="0,1",
        aiu_world_size="2",
    )
    knobs = _knobs_of(tmp_path)
    assert knobs["SPYRE_ATTN_KV_LADDER"] == "1"
    assert knobs["SPYRE_DEVICES"] == "0,1"
    assert knobs["AIU_WORLD_SIZE"] == "2"


def test_records_are_written_when_the_benchmark_fails(tmp_path, monkeypatch):
    def fake_run(cmd, env=None, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", "boom")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setattr(runner, "_make_sampler", lambda: runner._Noop())
    monkeypatch.setattr(runner, "write_resource_metrics", lambda *a, **k: None)

    failure = runner.run_benchmark(
        bench_type="latency",
        test_name="t",
        parameters={"model": "m"},
        env_config={},
        results_dir=tmp_path,
        spyre_devices="0",
        aiu_world_size="1",
    )
    assert failure is not None, "the failure must still be reported"
    assert (tmp_path / "t" / "env.json").is_file(), "and the records must say where it ran"

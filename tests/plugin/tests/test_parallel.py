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

"""CPU-only tests for `make tests PARALLEL=...` (spyre_testing_plugin/parallel.py)."""

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
import yaml
from spyre_testing_plugin import parallel as rtp
from spyre_testing_plugin import vfio_reaper
from spyre_testing_plugin.sharding import COLLECT_REPORT_ENV

_PLUGIN = Path(__file__).resolve().parents[1]
_REPO = _PLUGIN.parents[1]
_MATRIX = _REPO / ".github" / "test-matrix.yaml"

# Under CI's `make test-smoke-shard-N`, make exports its command-line vars (PYTEST_ARGS with
# the shard flags) to the environment, where a nested make's `?=` picks them up.
_CLEAN_MAKE_ENV = {k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}
_PYTHONPATH = {"PYTHONPATH": os.pathsep.join([str(_PLUGIN), os.environ.get("PYTHONPATH", "")])}


def _make_targets() -> list[str]:
    out = subprocess.run(
        ["make", "-s", "--no-print-directory", "print-test-targets"],
        cwd=_REPO,
        env=_CLEAN_MAKE_ENV,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return out.split()


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
@pytest.mark.parametrize("tier", ["trunk"])
def test_targets_match_the_ci_matrix(tier):
    spec = importlib.util.spec_from_file_location(
        "plan_test_matrix", _REPO / ".github" / "scripts" / "plan_test_matrix.py"
    )
    planner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(planner)
    # Legs with extra_groups (triton-cpu) are not in the serial run either.
    ci = {
        e["test_target"]
        for e in planner.load_legs(_MATRIX)
        if tier in e["test_types"].split() and not e.get("extra_groups")
    }
    targets = _make_targets()
    assert len(targets) == len(set(targets))
    assert set(targets) == ci


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
def test_every_target_has_a_card_count():
    targets = _make_targets()
    needs = rtp.card_needs_from_matrix(_MATRIX, targets)
    for t in targets:
        assert needs[t] in (1, 2, 4), t
    assert needs["test-smoke-shard-0"] == 1
    assert needs["test-distributed-shard-0"] == 2
    assert needs["test-distributed-tp4"] == 4


@pytest.mark.parametrize(
    ("env", "requested", "want"),
    [
        ({"AIU_WORLD_SIZE": "4"}, "auto", ["0", "1", "2", "3"]),
        ({"AIU_WORLD_SIZE": "4"}, "2", ["0", "1"]),
        (
            {"PCIDEVICE_IBM_COM_AIU_PF": "0000:1a:00.0,0000:1b:00.0", "AIU_WORLD_SIZE": "8"},
            "auto",
            ["0", "1"],
        ),
        ({"SPYRE_DEVICES": "1,5,7", "AIU_WORLD_SIZE": "8"}, "auto", ["1", "5", "7"]),
        ({"SPYRE_DEVICES": "1,5,7"}, "2", ["1", "5"]),
    ],
)
def test_detect_devices(env, requested, want):
    assert rtp.detect_devices(env, requested) == want


@pytest.mark.parametrize(
    ("env", "requested", "msg"),
    [
        ({}, "auto", "no Spyre cards"),
        ({"AIU_WORLD_SIZE": "2"}, "4", "only 2 card"),
        ({"AIU_WORLD_SIZE": "2"}, "0", "positive integer"),
        ({"AIU_WORLD_SIZE": "2"}, "two", "positive integer"),
    ],
)
def test_detect_devices_errors(env, requested, msg):
    with pytest.raises(ValueError, match=msg):
        rtp.detect_devices(env, requested)


def test_card_pool_never_shares_a_card():
    pool = rtp.CardPool(["0", "1", "2", "3"])
    in_use: set[str] = set()
    lock = threading.Lock()
    errors = []

    def job(need):
        cards = pool.acquire(need)
        with lock:
            if in_use & set(cards):
                errors.append(f"overlap {cards} with {in_use}")
            in_use.update(cards)
        time.sleep(0.002)
        with lock:
            in_use.difference_update(cards)
        pool.release(cards)

    threads = [threading.Thread(target=job, args=(n,)) for n in [4, 2, 2, 1, 1, 1, 1] * 10]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert sorted(pool._free) == ["0", "1", "2", "3"]


def test_job_wider_than_host_gets_every_card():
    # As in a serial run on a 2-card host, the TP=4 job runs with both cards (and skips).
    assert rtp.CardPool(["0", "1"]).acquire(4) == ["0", "1"]


def test_job_env_pins_cards_and_scopes_the_reaper():
    env = rtp.job_env({"PATH": "/bin"}, ["2", "3"])
    assert env["SPYRE_DEVICES"] == "2,3"
    assert env["AIU_WORLD_SIZE"] == "2"
    assert env["SPYRE_PARALLEL_WORKER"] == "1"
    assert env[vfio_reaper.CARD_SCOPE_ENV].startswith("cards-2-3-")
    assert env["TORCHINDUCTOR_CACHE_DIR"].endswith("__card_2")
    assert env["VLLM_CACHE_ROOT"].endswith("__card_2")


def test_job_env_gives_each_job_its_own_spyre_comms_session():
    a = rtp.job_env({"SPYRE_COMMS_SESSION_DIR": "shared"}, ["0", "1"])["SPYRE_COMMS_SESSION_DIR"]
    b = rtp.job_env({}, ["2", "3"])["SPYRE_COMMS_SESSION_DIR"]
    c = rtp.job_env({}, ["0", "1"])["SPYRE_COMMS_SESSION_DIR"]  # a later job on the same cards
    assert len({a, b, c}) == 3
    for name in (a, b, c):  # spyre-comms: one path component, at most NAME_MAX bytes
        assert "/" not in name and name not in (".", "..") and len(name.encode()) <= 255


def test_job_env_drops_the_jobserver_fds():
    env = rtp.job_env({"MAKEFLAGS": " -j4 --jobserver-auth=3,4 -- TEST_TYPE=trunk"}, ["0"])
    assert env["MAKEFLAGS"] == "-j4 -- TEST_TYPE=trunk"


def test_seed_card_caches_adds_new_entries_and_keeps_the_cards_own(tmp_path):
    base = tmp_path / "inductor"
    (base / "sub").mkdir(parents=True)
    (base / "sub" / "a").write_text("base-a")
    env = {"TORCHINDUCTOR_CACHE_DIR": str(base), "VLLM_CACHE_ROOT": str(tmp_path / "none")}
    rtp.seed_card_caches(env, ["0", "1"])
    card0 = tmp_path / "inductor__card_0"
    assert (card0 / "sub" / "a").read_text() == "base-a"
    (card0 / "sub" / "a").unlink()
    (card0 / "sub" / "a").write_text("card-a")  # the card compiled its own entry
    (base / "sub" / "b").write_text("base-b")  # a later serial run added one
    rtp.seed_card_caches(env, ["0", "1"])
    assert (card0 / "sub" / "a").read_text() == "card-a"
    assert (card0 / "sub" / "b").read_text() == "base-b"
    assert (base / "sub" / "a").read_text() == "base-a"
    assert not (tmp_path / "none__card_0").exists()


def test_run_order_widest_first():
    needs = {"a": 1, "b": 4, "c": 2, "d": 1}
    assert rtp.run_order(list(needs), needs) == ["b", "c", "a", "d"]


def test_junit_key_matches_pytest_junitxml():
    assert rtp.junit_key("tests/e2e/test_a.py::TestK::test_x[a::b/c.py]") == (
        "tests.e2e.test_a.TestK",
        "test_x[a::b/c.py]",
    )
    assert rtp.junit_key("tests/test_b.py::test_y") == ("tests.test_b", "test_y")


# ---------------------------------------------------------------------------
# Collection report (sharding.pytest_collection_finish) and the parity guard
# ---------------------------------------------------------------------------

_COLLECTION_CONFTEST = """\
from spyre_testing_plugin import sharding


def pytest_addoption(parser):
    sharding.add_shard_options(parser)


def pytest_configure(config):
    config.pluginmanager.register(sharding, "spyre-sharding")
"""


def _collect_report(project: Path, *args: str) -> dict:
    report = project / f"report{'-'.join(args)}.json"
    subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *args],
        cwd=project,
        env={**os.environ, **_PYTHONPATH, COLLECT_REPORT_ENV: str(report)},
        capture_output=True,
        check=False,
    )
    return json.loads(report.read_text())


def test_collection_report_from_a_real_sharded_collection(tmp_path):
    (tmp_path / "conftest.py").write_text(_COLLECTION_CONFTEST)
    (tmp_path / "test_x.py").write_text("\n".join(f"def test_{i}():\n    pass\n" for i in range(7)))
    reports = {
        f"test-smoke-shard-{i}": _collect_report(
            tmp_path, "--smoke-shards", "3", "--smoke-shard-id", str(i)
        )
        for i in range(3)
    }
    for i, r in enumerate(reports.values()):
        assert r["shard"]["suite"] == "smoke"
        assert (r["shard"]["num_shards"], r["shard"]["shard_id"]) == (3, i)
        assert len(r["shard"]["selection"]) == 7
    assert sorted(sum((r["collected"] for r in reports.values()), [])) == sorted(
        f"test_x.py::test_{i}" for i in range(7)
    )
    assert rtp.check_collection(reports) == []
    # Without shard flags there is no partition to report.
    assert _collect_report(tmp_path)["shard"] is None


def _shard(suite, n, i, selection):
    return {"suite": suite, "num_shards": n, "shard_id": i, "selection": selection}


def _reports(*slices, selection=("a", "b", "c")):
    n = len(slices)
    return {
        f"test-smoke-shard-{i}": {"collected": list(s), "shard": _shard("smoke", n, i, selection)}
        for i, s in enumerate(slices)
    }


def test_check_collection_ok():
    assert rtp.check_collection(_reports(["a", "c"], ["b"])) == []


def test_check_collection_flags_a_dropped_test():
    assert rtp.check_collection(_reports(["a"], ["b"])) == ["smoke: 1 test(s) in no shard, e.g. c"]


def test_check_collection_flags_an_empty_shard():
    assert rtp.check_collection(_reports(["a", "b", "c"], [])) == [
        "test-smoke-shard-1: collected 0 test IDs"
    ]


def test_check_collection_flags_a_test_in_two_shards():
    assert rtp.check_collection(_reports(["a", "b"], ["b", "c"])) == [
        "b: in both test-smoke-shard-0 and test-smoke-shard-1"
    ]


def test_check_collection_flags_shards_that_disagree_on_the_selection():
    reports = _reports(["a", "c"], ["b"])
    reports["test-smoke-shard-1"]["shard"]["selection"] = ["a", "b"]
    assert rtp.check_collection(reports) == ["smoke: shards computed different selections"]


def test_check_collection_flags_a_test_every_shard_keeps():
    # A test the shards collect but `select` rejects stays in every shard (sharding._apply_shard).
    assert rtp.check_collection(_reports(["a", "c", "x"], ["b", "x"])) == [
        "x: in both test-smoke-shard-0 and test-smoke-shard-1"
    ]


def test_check_collection_skips_a_subset_of_a_suites_shards():
    reports = _reports(["a"], ["b"], ["c"])
    del reports["test-smoke-shard-2"]
    assert rtp.check_collection(reports) == []


def _junit(path: Path, keys: list[tuple[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cases = "".join(f'<testcase classname="{c}" name="{n}"/>' for c, n in keys)
    path.write_text(f'<testsuites><testsuite name="pytest">{cases}</testsuite></testsuites>')
    return path


def test_check_results(tmp_path):
    ids = ["tests/t.py::a", "tests/t.py::b"]
    paths = {
        # extra entries (module-level skip, teardown error) are fine
        "ok": _junit(tmp_path / "ok.xml", [("tests.t", "a"), ("tests.t", "b"), ("tests.u", "u")]),
        "short": _junit(tmp_path / "short.xml", [("tests.t", "a"), ("tests.t", "a")]),
        "gone": tmp_path / "missing.xml",
    }
    assert rtp.check_results({"ok": ids, "short": ids, "gone": ids}, paths) == [
        "short: 1 of 2 collected test(s) not in JUnit, e.g. tests/t.py::b",
        f"gone: no JUnit file at {tmp_path / 'missing.xml'}",
    ]


def test_cross_target_overlap_is_reported():
    reports = {"x": {"collected": ["t::a"]}, "y": {"collected": ["t::a", "t::b"]}}
    assert rtp.cross_target_overlap(reports, ["x", "y"]) == ["t::a: in both x and y"]


# ---------------------------------------------------------------------------
# End to end, with a fake `make` that stands in for pytest
# ---------------------------------------------------------------------------

_FAKE_MAKE = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    # argv: target, then VAR=value pairs. Writes the collection report, or JUnit.
    import json, os, sys, time
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    target, kv = args[0], dict(a.split("=", 1) for a in args[1:] if "=" in a)
    plan = json.load(open(os.environ["FAKE_PLAN"]))
    if "--collect-only" in kv.get("PYTEST_ARGS", ""):
        with open(os.environ["FAKE_LOG"] + ".collect", "a") as f:
            f.write(json.dumps({"t": target, "pytest_args": kv["PYTEST_ARGS"],
                                "cards": os.environ.get("SPYRE_DEVICES"),
                                "world": os.environ.get("AIU_WORLD_SIZE")}) + "\\n")
        report = plan["collect"][target]
        json.dump(report, open(os.environ["SPYRE_COLLECT_REPORT"], "w"))
        sys.exit(0 if report["collected"] else 2)  # make exits 2 when pytest exits 5
    ids = plan["run"].get(target, plan["collect"][target]["collected"])
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps({"t": target, "cards": os.environ["SPYRE_DEVICES"],
                            "start": time.time()}) + "\\n")
    time.sleep(0.05)
    if target in plan.get("crash", []):
        sys.exit(2)  # make's exit when pytest fails
    keys = [(i.split("::")[0].replace("/", ".")[:-3], i.split("::")[1]) for i in ids]
    cases = "".join(f'<testcase classname="{c}" name="{n}"/>' for c, n in keys)
    open(kv["JUNIT_XML"], "w").write(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps({"t": target, "end": time.time()}) + "\\n")
    """
)


def _ids(*names):
    return [f"tests/t.py::{n}" for n in names]


def _suite(suite, prefix, *slices):
    selection = sorted(sum(slices, []))
    return {
        f"{prefix}-{i}": {"collected": s, "shard": _shard(suite, len(slices), i, selection)}
        for i, s in enumerate(slices)
    }


_COLLECT = {
    **_suite("smoke", "test-smoke-shard", _ids("s1", "s3"), _ids("s2"), _ids("s4")),
    **_suite("dist", "test-distributed-shard", _ids("d1"), _ids("d2")),
}


def _fake_run(tmp_path, collect, run=None, cards="auto", world="4", crash=(), extra_env=None):
    make = tmp_path / "fake-make"
    make.write_text(_FAKE_MAKE)
    make.chmod(0o755)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"collect": collect, "run": run or {}, "crash": list(crash)}))
    matrix = tmp_path / "matrix.yaml"
    suites = {
        re.sub(r"-\d+$", "", t): {"cards": 2 if "dist" in t else 1, "sharded": True}
        for t in {**_COLLECT, **collect}
    }
    matrix.write_text(yaml.safe_dump([{"test_target": t, **s} for t, s in suites.items()]))
    log = tmp_path / "log.jsonl"
    env = {
        **os.environ,
        **_PYTHONPATH,
        "FAKE_PLAN": str(plan),
        "FAKE_LOG": str(log),
        "AIU_WORLD_SIZE": world,
        "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "inductor"),
        "VLLM_CACHE_ROOT": str(tmp_path / "vllm"),
    }
    for var in ("SPYRE_DEVICES", "PCIDEVICE_IBM_COM_AIU_PF", rtp.PYTEST_ARGS_ENV):
        env.pop(var, None)
    env.update(extra_env or {})
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "spyre_testing_plugin.parallel",
            "--make",
            str(make),
            "--cards",
            cards,
            "--matrix",
            str(matrix),
            "--results-dir",
            str(tmp_path / "out"),
            *collect,
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    return proc, log


def test_end_to_end_runs_every_shard_on_its_own_cards(tmp_path):
    proc, log = _fake_run(tmp_path, _COLLECT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    events = [json.loads(line) for line in log.read_text().splitlines()]
    starts = {e["t"]: e for e in events if "start" in e}
    ends = {e["t"]: e["end"] for e in events if "end" in e}
    assert set(starts) == set(_COLLECT)
    assert len(starts["test-distributed-shard-0"]["cards"].split(",")) == 2
    # Jobs that overlapped in time never shared a card.
    for a in starts:
        for b in starts:
            if a < b and starts[a]["start"] < ends[b] and starts[b]["start"] < ends[a]:
                assert not set(starts[a]["cards"].split(",")) & set(
                    starts[b]["cards"].split(",")
                ), (a, b)
    assert "collected 6 test(s)" in proc.stdout


def test_end_to_end_stops_when_a_shard_drops_a_test(tmp_path):
    collect = json.loads(json.dumps(_COLLECT))
    collect["test-smoke-shard-2"]["collected"] = []
    proc, log = _fake_run(tmp_path, collect)
    assert proc.returncode == 3
    assert "test-smoke-shard-2: collected 0 test IDs" in proc.stdout
    assert "smoke: 1 test(s) in no shard, e.g. tests/t.py::s4" in proc.stdout
    assert not log.exists()  # nothing ran


def test_end_to_end_exits_nonzero_when_one_shard_fails(tmp_path):
    proc, log = _fake_run(tmp_path, _COLLECT, crash=["test-distributed-shard-1"])
    assert proc.returncode == 1
    assert "FAILED test-distributed-shard-1 rc=2" in proc.stdout
    # The other shards still ran to the end.
    assert len([e for e in map(json.loads, log.read_text().splitlines()) if "end" in e]) == 4


def test_end_to_end_subset_of_a_suite_skips_the_suite_check(tmp_path):
    collect = {k: v for k, v in _COLLECT.items() if k != "test-smoke-shard-2"}
    proc, _ = _fake_run(tmp_path, collect)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_end_to_end_fails_when_a_shard_runs_fewer_tests(tmp_path):
    proc, _ = _fake_run(tmp_path, _COLLECT, run={"test-smoke-shard-0": _ids("s1")})
    assert proc.returncode == 1
    assert "test-smoke-shard-0: 1 of 2 collected test(s) not in JUnit" in proc.stdout


def test_end_to_end_refuses_more_cards_than_the_host_has(tmp_path):
    proc, _ = _fake_run(tmp_path, _COLLECT, cards="8", world="4")
    assert proc.returncode == 2
    assert "PARALLEL=8 but only 4 card(s) detected" in proc.stdout


def _collect_log(log):
    return {e["t"]: e for e in map(json.loads, Path(f"{log}.collect").read_text().splitlines())}


def test_end_to_end_collects_with_the_users_pytest_args(tmp_path):
    user = "-k 's1 or d1' -x"
    proc, log = _fake_run(tmp_path, _COLLECT, extra_env={rtp.PYTEST_ARGS_ENV: user})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for e in _collect_log(log).values():
        assert e["pytest_args"].startswith(user + " --collect-only"), e


def test_end_to_end_collects_each_shard_with_its_own_card_count(tmp_path):
    # PARALLEL=1 on a 4-card host: the 2-card shards collect and run with 1 card.
    for cards, dist_cards in (("auto", "0,1"), ("1", "0")):
        (tmp_path / cards).mkdir()
        proc, log = _fake_run(tmp_path / cards, _COLLECT, cards=cards)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        got = {t: (e["cards"], e["world"]) for t, e in _collect_log(log).items()}
        assert got["test-distributed-shard-0"] == (dist_cards, str(len(dist_cards.split(","))))
        assert got["test-smoke-shard-0"] == ("0", "1")


def test_end_to_end_merges_card_caches_back_and_removes_them(tmp_path):
    base = tmp_path / "inductor"
    base.mkdir(parents=True)
    (base / "old").write_text("base")
    card0 = tmp_path / "inductor__card_0"
    card0.mkdir()
    (card0 / "old").write_text("card")  # a stale card copy never overwrites the user's entry
    (card0 / "new").write_text("compiled on card 0")
    proc, _ = _fake_run(tmp_path, _COLLECT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (base / "old").read_text() == "base"
    assert (base / "new").read_text() == "compiled on card 0"
    assert sorted(p.name for p in tmp_path.iterdir() if "__card_" in p.name) == []


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
def test_tests_parallel_hands_the_users_pytest_args_to_the_runner(tmp_path):
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(f'#!/bin/sh\nprintf %s "${rtp.PYTEST_ARGS_ENV}"\n')
    fake_uv.chmod(0o755)
    env = {**_CLEAN_MAKE_ENV, "PATH": f"{tmp_path}{os.pathsep}{_CLEAN_MAKE_ENV['PATH']}"}
    user = "-k 'gemma and not tp4' -x"
    out = subprocess.run(
        [
            "make",
            "-s",
            "--no-print-directory",
            "tests-parallel",
            "AIU_SETUP_CMD=true",
            f"PYTEST_ARGS={user}",
        ],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out == user


# ---------------------------------------------------------------------------
# The VFIO reaper only spares holders of another shard's cards
# ---------------------------------------------------------------------------


def test_scope_cards():
    assert vfio_reaper._scope_cards("cards-0-1-4242") == {"0", "1"}
    assert vfio_reaper._scope_cards("cards-3-77") == {"3"}


def _holder(scope: str | None) -> subprocess.Popen:
    env = dict(os.environ)
    env.pop(vfio_reaper.CARD_SCOPE_ENV, None)
    if scope:
        env[vfio_reaper.CARD_SCOPE_ENV] = scope
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], env=env)
    time.sleep(0.2)  # let the child exec, so /proc/<pid>/environ is its own
    return child


@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="needs /proc")
@pytest.mark.parametrize(
    ("holder", "mine", "reapable"),
    [
        ("cards-1-42", "cards-1-42", True),  # this shard's own worker
        ("cards-1-42", "cards-2-42", False),  # a live shard on another card
        ("cards-0-1-2-3-7", "cards-0-42", True),  # a TP4 leftover on our card
        ("cards-1-7", "cards-1-42", True),  # an earlier run's orphan on our card
        ("cards-2-3-42", "cards-0-1-42", False),  # disjoint card sets
        (None, "cards-1-42", True),  # no scope: an earlier serial run's orphan
        ("cards-1-42", None, True),  # serial run: every holder
    ],
)
def test_reaper_scope(holder, mine, reapable):
    child = _holder(holder)
    try:
        assert vfio_reaper._in_card_scope(child.pid, mine) is reapable
    finally:
        child.kill()
        child.wait()

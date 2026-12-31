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

"""The leg matrix bench-on-demand derives from a plan, run as the workflow spells it.

The snippet is read out of the YAML and executed, not reimplemented here.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest
import yaml

_WF = pathlib.Path(__file__).resolve().parents[1] / "workflows/bench-on-demand.yml"


def _heredoc(step, what: str) -> str:
    m = re.search(r"<<'PY'[^\n]*\n(.*?)\n\s*PY\b", step["run"], re.DOTALL)
    assert m, f"the {what} step no longer runs a PY heredoc"
    return textwrap.dedent(m.group(1))


def _legs_snippet() -> str:
    doc = yaml.safe_load(_WF.read_text())
    for job in doc["jobs"].values():
        for step in job.get("steps") or []:
            if step.get("id") == "legs":
                return _heredoc(step, "Legs")
    pytest.fail("no step with id 'legs' in bench-on-demand.yml")


def _run(tmp_path, cases) -> tuple[int, str, str]:
    plan = tmp_path / "bench-plan/plan/plan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text(json.dumps({"cases": cases}))
    (tmp_path / "legs.py").write_text(_legs_snippet())
    p = subprocess.run([sys.executable, "legs.py"], cwd=tmp_path, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def _case(**kw):
    return {"name": "c", "action": "run", "accelerators": 1, **kw}


def _legs(stdout):
    (line,) = [x for x in stdout.splitlines() if x.startswith("legs=")]
    return json.loads(line[len("legs=") :])


@pytest.mark.parametrize(
    ("repeats", "timeout_min", "expected"),
    [
        (3, 60, 240),  # the shape that cancelled a leg at the old flat 120
        (1, 60, 120),
        (3, 30, 150),
        (None, 60, 120),
    ],
)
def test_the_leg_timeout_covers_every_repeat(tmp_path, repeats, timeout_min, expected):
    # The engine spends run.timeout per repeat, so a flat budget cannot hold three.
    case = _case(timeout_min=timeout_min, **({} if repeats is None else {"repeats": repeats}))
    code, out, err = _run(tmp_path, [case])
    assert code == 0, err
    assert _legs(out)[0]["timeout"] == expected


def test_the_run_step_stops_before_the_job_is_cancelled(tmp_path):
    # Collect, Verdict and the failure dump are all `!cancelled()`: if the JOB
    # times out they never run, so the overrun has to fail the step instead.
    job = yaml.safe_load(_WF.read_text())["jobs"]["bench"]
    (run,) = [s for s in job["steps"] if s.get("id") == "bench"]
    assert job["timeout-minutes"] == "${{ matrix.timeout }}"
    assert run["timeout-minutes"] == "${{ matrix.step_timeout }}"
    code, out, err = _run(tmp_path, [_case(timeout_min=60, repeats=3)])
    assert code == 0, err
    (leg,) = _legs(out)
    assert leg["step_timeout"] == leg["timeout"] - 10


def test_only_runnable_cases_become_legs(tmp_path):
    cases = [_case(name="a", repeats=1), _case(name="b", action="reuse", repeats=1)]
    code, out, err = _run(tmp_path, cases)
    assert code == 0, err
    assert [leg["case"] for leg in _legs(out)] == ["a"]


def test_a_card_count_with_no_runner_label_fails_the_plan(tmp_path):
    code, _out, err = _run(tmp_path, [_case(accelerators=2, repeats=1)])
    assert code == 1
    assert "no runner label" in err


@pytest.mark.parametrize(("route", "engine_ingests"), [("vllm", True), ("native", False)])
def test_only_one_route_ingests_the_run(route, engine_ingests):
    # One leg derives one run id, so both routes would write two rows under it.
    steps = yaml.safe_load(_WF.read_text())["jobs"]["bench"]["steps"]
    (run,) = [s for s in steps if s.get("id") == "bench"]
    m = re.search(r"BENCH_INGEST=\"\$\{\{(.+?)\}\}\"", run["run"])
    assert m, "the Run step no longer sets BENCH_INGEST from an expression"
    py = m.group(1).replace("&&", " and ").replace("||", " or ")
    py = re.sub(r"\binputs\.(\w+)", r"inputs['\1']", py)
    ns = {"inputs": {"ingest": "true", "route": route}, "true": True, "false": False}
    assert (eval(py, {}, ns) == "1") is engine_ingests  # noqa: S307 - our own workflow text
    (bundle,) = [s for s in steps if "bench bundle" in s["name"]]
    assert "inputs.route == 'native'" in bundle["if"]
    assert "inputs.ingest" in bundle["if"]


_UUID = "6ddf01a8-b5e6-5192-ba6c-034804a4d55a"
_RECORD = f"{_UUID}|df728617-b025-5f34-9d2e-9b326d421ae2|spyre-inference@50a9be760245"


def _subject(tmp_path, route) -> str:
    steps = yaml.safe_load(_WF.read_text())["jobs"]["bench"]["steps"]
    (step,) = [s for s in steps if s["name"] == "Describe the runner and the subject"]
    (tmp_path / "subject.py").write_text(_heredoc(step, "subject"))
    gh_env = tmp_path / "gh_env"
    gh_env.touch()
    env = {
        **os.environ,
        "PROBE_JSON": "{}",
        "ARTIFACT_RECORD": _RECORD,
        "ROUTE_IN": route,
        "PREBAKED_IMAGE": "icr.io/x:amd64-dev",
        "REF_IN": "",
        "BRANCH_IN": "main",
        "ATTRS_IN": "",
        "TARGET_SHA": "0" * 40,
        "GITHUB_ENV": str(gh_env),
    }
    p = subprocess.run(
        [sys.executable, "subject.py", str(tmp_path / "env.json")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    (line,) = [x for x in gh_env.read_text().splitlines() if x.startswith("BENCH_SUBJECT_ID=")]
    return line.partition("=")[2]


@pytest.mark.parametrize(("route", "expected"), [("native", _UUID), ("vllm", _RECORD)])
def test_the_bundle_route_names_its_subject_by_uuid(tmp_path, route, expected):
    # The sealer needs a uuid; the vLLM ingest needs the record.
    assert _subject(tmp_path, route) == expected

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
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest
import yaml

_WF = pathlib.Path(__file__).resolve().parents[1] / "workflows/bench-on-demand.yml"


def _legs_snippet() -> str:
    doc = yaml.safe_load(_WF.read_text())
    for job in doc["jobs"].values():
        for step in job.get("steps") or []:
            if step.get("id") == "legs":
                m = re.search(r"<<'PY'[^\n]*\n(.*?)\n\s*PY\b", step["run"], re.DOTALL)
                assert m, "the Legs step no longer runs a PY heredoc"
                return textwrap.dedent(m.group(1))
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

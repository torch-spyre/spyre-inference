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

"""plan_test_matrix.py schedules exactly the legs a run will execute."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("plan_test_matrix", _HERE / "plan_test_matrix.py")
plan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plan)

TIERS = ("unit", "integration", "regression", "trunk")


@pytest.fixture(scope="module")
def legs() -> list[dict]:
    return plan.load_legs()


def _run_main(monkeypatch, tmp_path, *argv: str) -> dict[str, str]:
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr(sys, "argv", ["plan_test_matrix.py", *argv])
    plan.main()
    return dict(line.split("=", 1) for line in out.read_text().splitlines())


def test_every_shard_count_belongs_to_a_sharded_suite():
    suites = yaml.safe_load(plan.TEST_MATRIX.read_text())
    sharded = {s["test_target"] for s in suites if s.get("sharded")}
    assert sharded == set(plan.makefile_shard_counts())


def test_every_leg_runs_a_makefile_target(legs):
    makefile = (plan.REPO / "Makefile").read_text()
    for leg in legs:
        target = leg["test_target"]
        pattern = re.sub(r"-\d+$", "-%", target)
        assert re.search(rf"^({re.escape(target)}|{re.escape(pattern)}):", makefile, re.M), target


def test_every_leg_belongs_to_a_known_tier(legs):
    for leg in legs:
        assert set(leg["test_types"].split()) <= set(TIERS), leg["cfg"]


@pytest.mark.parametrize("tier", TIERS)
def test_every_tier_plans_a_leg(legs, tier):
    assert plan.select_legs(legs, tier, prebaked=False)


def test_trunk_plans_every_leg_but_the_regression_only_ones(legs):
    trunk = plan.select_legs(legs, "trunk", prebaked=False)
    rest = [leg for leg in legs if leg not in trunk]
    assert rest and all("trunk" not in leg["test_types"].split() for leg in rest)


def test_a_prebaked_image_plans_no_extra_groups_leg(legs):
    assert any(leg.get("extra_groups") for leg in legs)
    assert not any(
        leg.get("extra_groups") for leg in plan.select_legs(legs, "trunk", prebaked=True)
    )


def test_runner_pool_follows_cards(legs):
    tp4 = next(leg for leg in legs if leg["test_target"] == "test-distributed-tp4")
    assert tp4["runs_on"] == ["x86_64", "spyre_pf_x4", "linux"]


def test_shard_legs_are_numbered_from_the_makefile_count():
    legs = plan.load_legs(counts={**plan.makefile_shard_counts(), "test-smoke-shard": 2})
    smoke = [leg for leg in legs if leg["test_target"].startswith("test-smoke-shard-")]
    assert [(leg["cfg"], leg["test_target"]) for leg in smoke] == [
        ("Non-distributed spyre tests (shard 1/2)", "test-smoke-shard-0"),
        ("Non-distributed spyre tests (shard 2/2)", "test-smoke-shard-1"),
    ]


def test_a_missing_shard_count_fails():
    with pytest.raises(SystemExit, match="test-smoke-shard"):
        plan.load_legs(counts={})


@pytest.mark.parametrize(
    "argv", [("--test-type", "perf"), ("--test-type", "trunk", "--no-changes")]
)
def test_perf_and_unchanged_prs_schedule_nothing(monkeypatch, tmp_path, argv):
    out = _run_main(monkeypatch, tmp_path, *argv)
    assert out == {"test_matrix": '{"include": []}', "has_tests": "false"}


def test_main_writes_the_selected_legs(monkeypatch, tmp_path, legs):
    out = _run_main(monkeypatch, tmp_path, "--test-type", "integration")
    assert out["has_tests"] == "true"
    assert json.loads(out["test_matrix"])["include"] == plan.select_legs(
        legs, "integration", prebaked=False
    )


def test_a_tier_selecting_nothing_fails(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="selects no test leg"):
        _run_main(monkeypatch, tmp_path, "--test-type", "nightly")

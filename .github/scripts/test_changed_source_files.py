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

"""build_kernels detects changed source with git, not tj-actions/changed-files."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import changed_source_files as csf  # noqa: E402

_WORKFLOW = pathlib.Path(__file__).resolve().parents[1] / "workflows" / "_test_matrix.yaml"


def _step() -> dict:
    steps = yaml.safe_load(_WORKFLOW.read_text())["jobs"]["build_kernels"]["steps"]
    [step] = [s for s in steps if s.get("name") == "Get changed source files"]
    return step


def test_workflow_runs_the_script_with_pr_and_merge_queue_bases():
    step = _step()
    assert "uses" not in step
    assert "changed_source_files.py" in step["run"]
    assert "pull_request.base.sha" in step["env"]["BASE_SHA"]
    assert "merge_group.base_sha" in step["env"]["BASE_SHA"]


def _patterns() -> list[str]:
    return _step()["env"]["FILES"].split()


@pytest.mark.parametrize("base", ["", "0" * 40])
def test_fails_open_without_a_base(base):
    assert csf.source_changed(base, "HEAD", _patterns()) is True


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    _git(origin, "config", "user.email", "ci@example.com")
    _git(origin, "config", "user.name", "ci")
    for name in ("tests/test_a.py", "docs/a.md", "spyre_inference/x/y.py"):
        (origin / name).parent.mkdir(parents=True, exist_ok=True)
        (origin / name).write_text("a\n")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-q", "-m", "base")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", "--depth=1", f"file://{origin}", str(clone))
    monkeypatch.chdir(clone)
    return origin, clone


def _commit_change(origin, clone, edit):
    base = _git(origin, "rev-parse", "HEAD")
    edit(origin)
    _git(origin, "add", "-A")
    _git(origin, "commit", "-q", "-m", "change")
    head = _git(origin, "rev-parse", "HEAD")
    _git(clone, "fetch", "-q", "--depth=1", "origin", head)
    _git(clone, "checkout", "-q", head)
    return base, head


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (lambda o: (o / "docs/a.md").write_text("b\n"), False),
        (lambda o: (o / "tests/test_a.py").write_text("b\n"), True),
        (lambda o: (o / "spyre_inference/x/y.py").write_text("b\n"), True),
        (lambda o: (o / "tests/test_a.py").rename(o / "docs/test_a.py"), True),
    ],
    ids=["docs-only", "top-level-test", "nested-source", "moved-out"],
)
def test_detects_source_changes(repo, edit, expected):
    origin, clone = repo
    base, head = _commit_change(origin, clone, edit)
    assert csf.source_changed(base, head, _patterns()) is expected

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

"""_test_matrix.yaml derives the artifact id inline and detects changed source via git."""

from __future__ import annotations

import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

_WORKFLOW = pathlib.Path(__file__).resolve().parents[1] / "workflows" / "_test_matrix.yaml"


def _jobs() -> dict:
    return yaml.safe_load(_WORKFLOW.read_text())["jobs"]


def _step(job: str, name: str) -> dict:
    steps = [s for s in _jobs()[job]["steps"] if s.get("name") == name]
    assert len(steps) == 1, f"{job}: expected one step named {name!r}"
    return steps[0]


def test_changed_source_files_uses_git_script_not_changed_files_action():
    jobs = _jobs()
    step = _step("build_kernels", "Get changed source files")
    assert "tj-actions/changed-files" not in step.get("uses", "")
    assert "changed_source_files.py" in step["run"]
    expected = "${{ steps.changed-src-files.outputs.src_changed }}"
    assert jobs["build_kernels"]["outputs"]["src_changed"] == expected


def test_changed_source_files_wires_base_sha_for_pr_and_merge_queue():
    step = _step("build_kernels", "Get changed source files")
    assert step["env"]["SKIP"] == "${{ inputs.skip_if_no_changes }}"
    assert "pull_request.base.sha" in step["env"]["BASE_SHA"]
    assert "merge_group.base_sha" in step["env"]["BASE_SHA"]


def test_changed_source_files_script_fails_open_without_a_base():
    import changed_source_files as csf

    assert csf.source_changed("", "HEAD") is True
    assert csf.source_changed("0" * 40, "HEAD") is True


def test_artifact_identity_inlines_derive_and_never_fails():
    derive = _step("artifact_identity", "Derive the artifact identity")
    assert derive["continue-on-error"] is True
    assert "derive_artifact_id.py" in derive["run"]
    for step in _jobs()["artifact_identity"]["steps"]:
        assert "derive-gha-artifact-id@" not in step.get("uses", "")


def test_identity_library_checkout_matches_derive_action_pin():
    library = _step("artifact_identity", "Checkout the identity library")
    assert library["with"]["ref"] == "e4ff7fe8e86232291d5d57e3099f5dc4b49c0726"
    assert library["with"]["repository"] == "torch-spyre/torch-spyre"


def test_upload_artifact_identity_is_skipped_without_id():
    upload = _step("artifact_identity", "Upload the artifact identity")
    assert upload["if"] == "${{ steps.derive.outputs.artifact_id != '' }}"
    assert upload["with"]["name"] == "artifact-id"
    assert upload["with"]["overwrite"] is True

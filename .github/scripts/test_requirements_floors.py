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

"""The requirements files outside uv.lock must not floor a release with a known advisory.

These files are installed straight from pip (deploy-docs.yml, preview-docs.yml,
pr_reminder_slack.yaml), so the >= floor is the only pin. Pinned here rather than left to
review: Dependabot alerts are disabled for this repository, so a floor that admits a
vulnerable release is never reported.
"""

from __future__ import annotations

import pathlib
import re

_ROOT = pathlib.Path(__file__).resolve().parents[2]

# name -> (requirements file, minimum version with no published advisory at the pin, advisory)
MINIMUMS = {
    "mkdocs-material": ("docs/requirements-docs.txt", (9, 7, 7), "GHSA-xvg9-69gf-fjrf"),
    "pymdown-extensions": ("docs/requirements-docs.txt", (11, 0, 1), "GHSA-gm37-52c6-37mw"),
    "requests": ("scripts/pr_reminder/requirements.txt", (2, 33, 0), "GHSA-gc5v-m9x4-r6x2"),
}

_REQ = re.compile(r"^\s*(?P<name>[A-Za-z0-9_.\-]+)\s*(?P<spec>[><=!][^#;\n]*)?")


def _requirements(path) -> dict[str, str]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _REQ.match(line)
        assert m, f"unparseable requirement line in {path.name}: {line!r}"
        pins[m.group("name").lower()] = m.group("spec") or ""
    return pins


def _version(spec: str):
    m = re.search(r">=\s*([0-9]+(?:\.[0-9]+)*)", spec)
    return tuple(int(part) for part in m.group(1).split(".")) if m else None


def test_no_floor_admits_an_advisory_release():
    for name, (rel, minimum, advisory) in MINIMUMS.items():
        pins = _requirements(_ROOT / rel)
        floor = _version(pins.get(name, ""))
        assert floor is not None, f"{name} has no >= floor in {rel}"
        assert floor >= minimum, (
            f"{name}>={'.'.join(map(str, floor))} in {rel} admits a release affected by {advisory}; "
            f"floor must be >={'.'.join(map(str, minimum))}"
        )


def test_scans_both_requirements_files():
    # The contract the test above hangs off: both files exist and are covered.
    assert (_ROOT / "docs/requirements-docs.txt").is_file()
    assert (_ROOT / "scripts/pr_reminder/requirements.txt").is_file()
    assert MINIMUMS["requests"][0] != MINIMUMS["mkdocs-material"][0]

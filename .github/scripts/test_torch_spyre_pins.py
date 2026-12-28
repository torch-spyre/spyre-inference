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

"""CI fetches torch-spyre's clickhouse-ingest code and actions from one reviewed commit (#1541)."""

from __future__ import annotations

import pathlib
import re

_GITHUB = pathlib.Path(__file__).resolve().parents[1]
_REF = re.compile(
    r"torch-spyre/torch-spyre@(?P<install>[^#\s\"']+)#subdirectory=extensions/clickhouse-ingest"
    r"|raw\.githubusercontent\.com/torch-spyre/torch-spyre/(?P<raw>[^/\s\"']+)/extensions/clickhouse-ingest/"
    r"|uses:\s*torch-spyre/torch-spyre/[^@\s]+@(?P<uses>[^\s\"'#]+)"
)
_CHECKOUT = re.compile(
    r"^(?P<indent>\s*)repository:\s*[\"']?torch-spyre/torch-spyre[\"']?\s*(#.*)?$"
)
_CHECKOUT_REF = re.compile(r"^\s*ref:\s*[\"']?(?P<ref>[^\s\"'#]+)")
# The ingest installs and the mark_retried.py fetch; a lower count means the scan stopped
# matching. Checkouts have no floor.
_KNOWN_INGEST_SITES = 4


def _checkout_ref(lines, start, indent):
    """The ref: among the with: keys after a repository: line; none means the default branch."""
    for line in lines[start:]:
        if line.strip() and len(line) - len(line.lstrip()) < len(indent):
            break
        if m := _CHECKOUT_REF.match(line):
            return m["ref"]
    return "<default branch>"


def _refs():
    for path in sorted(_GITHUB.rglob("*")):
        if path.suffix not in (".yml", ".yaml", ".txt") or not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, 1):
            site = f"{path.relative_to(_GITHUB)}:{lineno}"
            for m in _REF.finditer(line):
                yield site, m["install"] or m["raw"] or m["uses"], not m["uses"]
            if m := _CHECKOUT.match(line):
                yield site, _checkout_ref(lines, lineno, m["indent"]), False


def test_torch_spyre_refs_are_pinned_to_one_full_commit_sha():
    found = list(_refs())
    refs = [(site, rev) for site, rev, _ in found]
    ingest = [site for site, _, is_ingest in found if is_ingest]
    assert len(ingest) >= _KNOWN_INGEST_SITES, f"found only {ingest}"
    floating = [(site, rev) for site, rev in refs if not re.fullmatch(r"[0-9a-f]{40}", rev)]
    assert not floating, f"pin these to a full 40-hex commit SHA: {floating}"
    assert len({rev for _, rev in refs}) == 1, f"pin every site to the same rev: {refs}"


def test_torch_spyre_actions_run_from_a_checkout():
    hits = [
        f"{p.relative_to(_GITHUB)}:{n}"
        for p in sorted(_GITHUB.rglob("*.y*ml"))
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"uses:\s*torch-spyre/torch-spyre/", line)
    ]
    assert not hits, f"cross-repo uses: downloads through codeload (#2020): {hits}"

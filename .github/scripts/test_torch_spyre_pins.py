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

"""CI fetches torch-spyre's clickhouse-ingest code from one reviewed commit (#1541)."""

from __future__ import annotations

import pathlib
import re

_GITHUB = pathlib.Path(__file__).resolve().parents[1]
_REF = re.compile(
    r"torch-spyre/torch-spyre@(?P<install>[^#\s\"']+)#subdirectory=extensions/clickhouse-ingest"
    r"|raw\.githubusercontent\.com/torch-spyre/torch-spyre/(?P<raw>[^/\s\"']+)/extensions/clickhouse-ingest/"
)
# requirements-benchmark.txt, the ingest and run-matrix-config actions, pre-commit.yml
# and push-to-clickhouse.yaml; a lower count means the scan stopped matching.
_KNOWN_SITES = 5


def _refs():
    for path in sorted(_GITHUB.rglob("*")):
        if path.suffix not in (".yml", ".yaml", ".txt") or not path.is_file():
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for m in _REF.finditer(line):
                yield f"{path.relative_to(_GITHUB)}:{lineno}", m["install"] or m["raw"]


def test_torch_spyre_refs_are_pinned_to_one_full_commit_sha():
    refs = list(_refs())
    assert len(refs) >= _KNOWN_SITES, f"found only {refs}"
    floating = [(site, rev) for site, rev in refs if not re.fullmatch(r"[0-9a-f]{40}", rev)]
    assert not floating, f"pin these to a full 40-hex commit SHA: {floating}"
    assert len({rev for _, rev in refs}) == 1, f"pin every site to the same rev: {refs}"

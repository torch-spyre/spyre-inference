#!/usr/bin/env python3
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

"""Report whether any source-relevant file changed between two commits.

Git in place of tj-actions/changed-files, whose base fetch hung past the job
timeout on fork PRs. Writes `src_changed=true|false` to $GITHUB_OUTPUT and
fails open: any uncertainty (no base, unreachable base, git error) reports
`true`, since a spurious run is recoverable and a skipped matrix is not.

FILES holds the patterns, one per line, as tj-actions' `files:` input did; each
is a git glob pathspec ('**' crosses directories). BASE_SHA names the base
commit to fetch at depth 1; HEAD is the checkout's own HEAD, so only the base
is fetched.
"""

import os
import subprocess
import sys


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    ).stdout


def _is_zero(sha: str) -> bool:
    return set(sha) == {"0"}


def source_changed(base: str, head: str, patterns: list[str]) -> bool:
    if not base or not head or _is_zero(base) or _is_zero(head):
        print(f"no comparable base (base={base or '<empty>'}); treating as changed")
        return True
    _git("fetch", "--no-tags", "--depth=1", "origin", base)
    pathspecs = [f":(glob){p}" for p in patterns]
    out = _git("diff", "--name-only", base, head, "--", *pathspecs)
    changed = [line for line in out.splitlines() if line.strip()]
    for name in changed:
        print(f"changed: {name}")
    if not changed:
        print("no source-relevant files changed")
    return bool(changed)


def main() -> int:
    base = os.environ.get("BASE_SHA", "").strip()
    patterns = [p.strip() for p in os.environ.get("FILES", "").splitlines() if p.strip()]
    try:
        head = os.environ.get("HEAD_SHA", "").strip() or _git("rev-parse", "HEAD").strip()
        changed = source_changed(base, head, patterns)
    except Exception as err:
        detail = getattr(err, "stderr", None) or err
        print(f"::warning::source-change detection failed ({detail!r}); treating as changed")
        changed = True
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as fh:
            fh.write(f"src_changed={'true' if changed else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

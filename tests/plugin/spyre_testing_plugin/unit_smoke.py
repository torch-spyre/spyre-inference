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

"""`@pytest.mark.unit_smoke(rows=[...])` keeps the mark on the named parametrize rows only."""

import pytest


# tryfirst: the mark must be settled before `-m` deselects.
@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    unmatched: dict[str, set[str]] = {}
    for item in items:
        mark = item.get_closest_marker("unit_smoke")
        rows = mark.kwargs.get("rows") if mark else None
        if not rows:
            continue
        function = item.nodeid.split("[", 1)[0]
        row = item.callspec.id  # ty: ignore[unresolved-attribute]
        unmatched.setdefault(function, set(rows)).discard(row)
        if row not in rows:
            item.own_markers[:] = [m for m in item.own_markers if m.name != "unit_smoke"]
    # Only a run selecting unit_smoke collects every row, so only it can tell a stale id.
    stale = [f"{f}[{r}]" for f, rs in unmatched.items() for r in sorted(rs)]
    if stale and "unit_smoke" in (config.option.markexpr or ""):
        raise pytest.UsageError("unit_smoke rows match no test:\n  " + "\n  ".join(stale))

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

import pytest

pytest_plugins = ["pytester"]

_ROWS = """
import pytest

@pytest.mark.unit_smoke(rows={rows!r})
@pytest.mark.parametrize("x", ["a", "b", "c"])
def test_rows(x):
    pass

@pytest.mark.unit_smoke
@pytest.mark.parametrize("y", [1, 2])
def test_every_row(y):
    pass

def test_untagged():
    pass
"""


@pytest.fixture
def run(pytester):
    pytester.makeini("[pytest]\nmarkers =\n    unit_smoke: test marker\n")

    def run(rows, *args):
        pytester.makepyfile(_ROWS.format(rows=rows))
        plugin = ("-p", "spyre_testing_plugin.unit_smoke")
        return pytester.runpytest(*plugin, "--collect-only", "-q", *args)

    return run


def test_rows_keep_the_mark_on_the_named_rows_only(run):
    result = run(["b"], "-m", "unit_smoke")
    assert result.ret == 0
    collected = [line for line in result.outlines if "::" in line]
    assert collected == [
        "test_rows_keep_the_mark_on_the_named_rows_only.py::test_rows[b]",
        "test_rows_keep_the_mark_on_the_named_rows_only.py::test_every_row[1]",
        "test_rows_keep_the_mark_on_the_named_rows_only.py::test_every_row[2]",
    ]


def test_a_stale_row_fails_a_unit_smoke_run(run):
    result = run(["b", "x"], "-m", "unit_smoke")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*unit_smoke rows match no test:*", "*test_rows[[]x[]]*"])


def test_a_stale_row_is_ignored_without_unit_smoke_selected(run):
    result = run(["x"])
    assert result.ret == 0
    result.stdout.fnmatch_lines(["*6 tests collected*"])

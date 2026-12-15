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

"""The integration tier's opt-in lists (spyre_testing_plugin/unit_smoke.py) name real tests."""

from pathlib import Path

import pytest
from spyre_testing_plugin.unit_smoke import UNIT_SMOKE_FILES, UNIT_SMOKE_ROWS

_REPO = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("path", sorted(UNIT_SMOKE_FILES))
def test_listed_file_exists(path):
    assert (_REPO / path).is_file()


@pytest.mark.parametrize("nodeid", sorted(UNIT_SMOKE_ROWS))
def test_kept_row_is_a_slow_compile_function_of_a_listed_file(nodeid):
    path, function = nodeid.split("[", 1)[0].split("::")
    assert path in UNIT_SMOKE_FILES
    lines = (_REPO / path).read_text().splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith(f"def {function}("))
    assert lines[index - 1] == "@pytest.mark.slow_compile"

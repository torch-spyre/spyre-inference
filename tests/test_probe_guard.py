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

"""A strict xfail outside the probe job fails collection, whatever `-m` selects."""

import pytest

pytest_plugins = ["pytester"]

_INI = "[pytest]\nmarkers =\n    probe\n    upstream\n"
_STRICT = "@pytest.mark.xfail(strict=True)\ndef test_a():\n    assert False\n"


def _run(pytester, body, *args, ini=_INI):
    pytester.makeini(ini)
    pytester.makepyfile(test_x="import pytest\n" + body)
    return pytester.runpytest(
        "-p", "spyre_testing_plugin.probe_guard", "-p", "no:cacheprovider", *args
    )


@pytest.mark.parametrize(
    "body",
    [
        _STRICT,
        "@pytest.mark.parametrize('x', [pytest.param(1, marks=pytest.mark.xfail(strict=True))])\n"
        "def test_a(x):\n    assert False\n",
    ],
    ids=["decorator", "param"],
)
@pytest.mark.parametrize("markexpr", [[], ["-m", "not probe"], ["-m", "probe"]])
def test_strict_xfail_outside_probes_fails_collection(pytester, body, markexpr):
    result = _run(pytester, body, *markexpr)
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*strict xfail outside the probe job*", "*test_x.py::test_a*"])


def test_xfail_strict_ini_default_counts(pytester):
    body = "@pytest.mark.xfail\ndef test_a():\n    assert False\n"
    result = _run(pytester, body, ini=_INI + "xfail_strict = true\n")
    assert result.ret == pytest.ExitCode.USAGE_ERROR


@pytest.mark.parametrize(
    "body",
    [
        "pytestmark = pytest.mark.probe\n" + _STRICT,
        "pytestmark = pytest.mark.upstream\n" + _STRICT,
        "@pytest.mark.xfail(strict=False)\ndef test_a():\n    assert False\n",
    ],
    ids=["probe", "upstream", "non-strict"],
)
def test_allowed_xfails_collect(pytester, body):
    _run(pytester, body).assert_outcomes(xfailed=1)

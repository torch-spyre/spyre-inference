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

"""The csrc/ host kernels match upstream's Triton kernels on triton-cpu, output
for output and buffer for buffer. One subprocess per pytest process runs the cases it
selected: the gate has to open real Triton before vLLM imports, which this process
did with it closed."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from . import parity_cases, spec_decode_cases  # noqa: F401  (registers cases)

pytestmark = pytest.mark.triton_cpu


@pytest.fixture(scope="module")
def parity_report(request: pytest.FixtureRequest) -> dict[str, list[str]]:
    # Only this shard's cases: every shard with one parity test otherwise reran them all.
    selected = sorted(
        {
            item.callspec.params["name"]
            for item in request.session.items
            if item.module is request.module and hasattr(item, "callspec")
        }
    )
    result = subprocess.run(
        [sys.executable, "-m", "mrv2.kernels.parity_cases", *selected],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "SPYRE_MRV2_KERNELS": "triton",
            # Not via `tests`: a PEP 420 namespace that upstream vLLM's tests package shadows.
            "PYTHONPATH": os.pathsep.join(
                [str(Path(__file__).parents[2]), os.environ.get("PYTHONPATH", "")]
            ),
        },
        timeout=1800,
    )
    report: dict[str, list[str]] = {}
    for line in result.stdout.splitlines():
        if line.startswith(("ok ", "FAIL ")):
            name = line.split()[1]
            report.setdefault(name, [])
            current = name
        elif line.startswith("    "):
            report[current].append(line.strip())
    assert report, result.stderr[-4000:]
    return report


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            name,
            # Not strict: whether triton-cpu gets these wrong depends on the host and on timing.
            marks=pytest.mark.xfail(reason=fn.xfail, strict=False) if fn.xfail else (),
        )
        for name, fn in sorted(parity_cases.CASES.items())
    ],
)
def test_host_kernel_matches_triton(parity_report: dict[str, list[str]], name: str) -> None:
    assert name in parity_report, f"{name} did not run"
    assert not parity_report[name], "\n".join(parity_report[name])

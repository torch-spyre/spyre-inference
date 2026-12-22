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
for output and buffer for buffer. A subprocess per pytest process runs the cases it
selected, and a second one its serial cases: the gate has to open real Triton before
vLLM imports, which this process did with it closed."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from spyre_inference.threading_config import THREADING_ENVS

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
    report: dict[str, list[str]] = {}
    for serial in (False, True):
        names = [name for name in selected if parity_cases.CASES[name].serial == serial]
        if not names:
            continue
        env = {
            **os.environ,
            "SPYRE_MRV2_KERNELS": "triton",
            # Not via `tests`: a PEP 420 namespace that upstream vLLM's tests package shadows.
            "PYTHONPATH": os.pathsep.join(
                [str(Path(__file__).parents[2]), os.environ.get("PYTHONPATH", "")]
            ),
        }
        if serial:
            # One OpenMP thread runs every program of a triton-cpu launch in grid order.
            # All of them: torch sizes the shared pool from MKL_NUM_THREADS over
            # OMP_NUM_THREADS, and configure_threading has set both in this process.
            env.update(dict.fromkeys(THREADING_ENVS, "1"))
        result = subprocess.run(
            [sys.executable, "-m", "mrv2.kernels.parity_cases", *names],
            capture_output=True,
            text=True,
            env=env,
            timeout=1800,
        )
        for line in result.stdout.splitlines():
            if line.startswith(("ok ", "FAIL ")):
                name = line.split()[1]
                report.setdefault(name, [])
                current = name
            elif line.startswith("    "):
                report[current].append(line.strip())
        assert any(name in report for name in names), result.stderr[-4000:]
    return report


@pytest.mark.parametrize("name", sorted(parity_cases.CASES))
def test_host_kernel_matches_triton(parity_report: dict[str, list[str]], name: str) -> None:
    assert name in parity_report, f"{name} did not run"
    assert not parity_report[name], "\n".join(parity_report[name])

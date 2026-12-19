# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law and agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU-budget detection behind ``configure_threading``.

In a CPU-limited container the default thread pools (OpenMP, BLAS, NumExpr)
size themselves from the host core count, which oversubscribes the pod.
``get_cpu_count`` is the resolution chain that picks the budget: cgroup v2's
``cpu.max`` quota, then psutil's core count, then ``os.cpu_count()``. Every
fallback below the cgroup path is exercised here; the override and the
``configure_threading`` behaviors around the result live in
``test_platform.py``.
"""

import builtins
import io
import sys

import spyre_inference.threading_config as tc

CGROUP = "/sys/fs/cgroup/cpu.max"


def _redirect_cpu_max(monkeypatch, content):
    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        if str(file) == CGROUP:
            return io.StringIO(content)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)


def _no_cgroup(monkeypatch):
    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        if str(file) == CGROUP:
            raise FileNotFoundError(file)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)


def _fake_psutil(monkeypatch):
    calls = []

    class FakePsutil:
        @staticmethod
        def cpu_count(logical=False):
            calls.append(logical)
            return 64 if logical else 6

    monkeypatch.setitem(sys.modules, "psutil", FakePsutil)
    return calls


def _no_psutil(monkeypatch):
    # A None entry makes `import psutil` raise ImportError.
    monkeypatch.setitem(sys.modules, "psutil", None)


def test_cgroup_v2_quota_is_used_when_present(monkeypatch):
    monkeypatch.setenv("SPYRE_NUM_CPUS", "0")
    _redirect_cpu_max(monkeypatch, "200000 100000\n")
    # psutil would disagree; the cgroup quota must win.
    _fake_psutil(monkeypatch)

    count, message = tc.get_cpu_count()

    assert count == 2.0
    assert "cgroup CPU limit of 2.0" in message


def test_cgroup_v2_max_falls_back_to_psutil(monkeypatch):
    monkeypatch.setenv("SPYRE_NUM_CPUS", "0")
    _redirect_cpu_max(monkeypatch, "max 100000\n")
    _fake_psutil(monkeypatch)

    count, message = tc.get_cpu_count()

    assert count == 6.0
    assert "psutil" in message


def test_cgroup_v2_fractional_quota_keeps_the_fraction(monkeypatch):
    monkeypatch.setenv("SPYRE_NUM_CPUS", "0")
    _redirect_cpu_max(monkeypatch, "150000 100000\n")

    count, _ = tc.get_cpu_count()

    assert count == 1.5


def test_malformed_cgroup_file_falls_back_to_psutil(monkeypatch):
    monkeypatch.setenv("SPYRE_NUM_CPUS", "0")
    for content in ("not-a-quota\n", "abc 100000\n", "100000\n"):
        _redirect_cpu_max(monkeypatch, content)
        _fake_psutil(monkeypatch)

        count, message = tc.get_cpu_count()

        assert count == 6.0, content
        assert "psutil" in message


def test_missing_cgroup_file_falls_back_to_psutil(monkeypatch):
    monkeypatch.setenv("SPYRE_NUM_CPUS", "0")
    _no_cgroup(monkeypatch)
    _fake_psutil(monkeypatch)

    count, message = tc.get_cpu_count()

    assert count == 6.0
    assert "physical CPUs from psutil" in message


def test_psutil_logical_flag_is_forwarded(monkeypatch):
    monkeypatch.setenv("SPYRE_NUM_CPUS", "0")
    _no_cgroup(monkeypatch)
    calls = _fake_psutil(monkeypatch)

    count, message = tc.get_cpu_count(use_logical_cpus=True)

    assert count == 64.0
    assert calls == [True]
    assert "logical" in message


def test_psutil_error_falls_back_to_os_cpu_count(monkeypatch):
    monkeypatch.setenv("SPYRE_NUM_CPUS", "0")
    _no_cgroup(monkeypatch)

    class BrokenPsutil:
        @staticmethod
        def cpu_count(logical=False):
            raise RuntimeError("no counters on this kernel")

    monkeypatch.setitem(sys.modules, "psutil", BrokenPsutil)
    monkeypatch.setattr("os.cpu_count", lambda: 17)

    count, message = tc.get_cpu_count()

    assert count == 17.0
    assert "os.cpu_count()" in message


def test_psutil_missing_falls_back_to_os_cpu_count(monkeypatch):
    monkeypatch.setenv("SPYRE_NUM_CPUS", "0")
    _no_cgroup(monkeypatch)
    _no_psutil(monkeypatch)
    monkeypatch.setattr("os.cpu_count", lambda: 17)

    count, message = tc.get_cpu_count()

    assert count == 17.0
    assert "os.cpu_count()" in message


def test_undetectable_budget_returns_none_and_empty_message(monkeypatch):
    monkeypatch.setenv("SPYRE_NUM_CPUS", "0")
    _no_cgroup(monkeypatch)
    _no_psutil(monkeypatch)
    monkeypatch.setattr("os.cpu_count", lambda: None)

    count, message = tc.get_cpu_count()

    assert count is None
    assert message == ""


def test_num_cpus_override_wins_over_every_detection(monkeypatch):
    monkeypatch.setenv("SPYRE_NUM_CPUS", "9")
    _redirect_cpu_max(monkeypatch, "200000 100000\n")
    _fake_psutil(monkeypatch)

    count, message = tc.get_cpu_count()

    assert count == 9.0
    assert "SPYRE_NUM_CPUS" in message

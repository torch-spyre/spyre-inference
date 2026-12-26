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

"""CPU-budget detection and the threading clamp's untested branches.

``tests/runtime/test_platform.py`` pins ``get_cpu_count`` with ``SPYRE_NUM_CPUS`` and
``tests/runtime/test_inproc_engine.py`` covers ``apply_in_process_threading``; this
file covers the detection chain those leave out (cgroup v2 quota, psutil,
``os.cpu_count``, total failure), the warn-only path's oversubscription heuristic and
the ``OMP_WAIT_POLICY`` setdefault. CPU-only: nothing here touches the device.
"""

import io
import os
import sys

import pytest

import spyre_inference.threading_config as tc

_CGROUP = "/sys/fs/cgroup/cpu.max"


def _fake_cgroup(monkeypatch, payload):
    """Route ``open(_CGROUP)`` to *payload*; None means the file is absent."""
    real_open = open

    def fake_open(path, *args, **kwargs):
        if path == _CGROUP:
            if payload is None:
                raise FileNotFoundError(path)
            if isinstance(payload, Exception):
                raise payload
            return io.StringIO(payload)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)


def _hide_psutil(monkeypatch):
    # `import psutil` with None in sys.modules raises ImportError.
    monkeypatch.setitem(sys.modules, "psutil", None)


def _pin_psutil(monkeypatch, physical, logical):
    import psutil

    def fake_cpu_count(logical=False):
        if logical:
            return logical_count
        return physical_count

    physical_count, logical_count = physical, logical
    monkeypatch.setattr(psutil, "cpu_count", fake_cpu_count)


def _force_cpu_count(monkeypatch, value):
    monkeypatch.setattr(tc, "get_cpu_count", lambda use_logical_cpus=False: (value, "forced"))


def _messages(monkeypatch, name):
    lines = []
    monkeypatch.setattr(tc.logger, name, lambda msg, *args: lines.append(msg % args))
    return lines


@pytest.fixture(autouse=True)
def _no_num_cpus_env(monkeypatch):
    monkeypatch.delenv("SPYRE_NUM_CPUS", raising=False)


def test_cgroup_quota_detects_fractional_budget(monkeypatch):
    _fake_cgroup(monkeypatch, "6000 10000\n")

    count, message = tc.get_cpu_count()

    assert count == 0.6
    assert "cgroup" in message


def test_cgroup_max_quota_falls_through_to_psutil(monkeypatch):
    _fake_cgroup(monkeypatch, "max 100000\n")
    _pin_psutil(monkeypatch, 24, 32)

    assert tc.get_cpu_count()[0] == 24.0
    assert tc.get_cpu_count(use_logical_cpus=True)[0] == 32.0


def test_cgroup_malformed_quota_falls_through_to_psutil(monkeypatch):
    _fake_cgroup(monkeypatch, "not a quota\n")
    _pin_psutil(monkeypatch, 24, 32)

    assert tc.get_cpu_count()[0] == 24.0


def test_cgroup_unreadable_falls_through_to_psutil(monkeypatch):
    _fake_cgroup(monkeypatch, None)
    _pin_psutil(monkeypatch, 24, 32)

    assert tc.get_cpu_count()[0] == 24.0


def test_cgroup_error_falls_through_to_psutil(monkeypatch):
    _fake_cgroup(monkeypatch, PermissionError("denied"))
    _pin_psutil(monkeypatch, 24, 32)

    assert tc.get_cpu_count()[0] == 24.0


def test_no_psutil_falls_back_to_os_cpu_count(monkeypatch):
    _fake_cgroup(monkeypatch, None)
    _hide_psutil(monkeypatch)
    monkeypatch.setattr(os, "cpu_count", lambda: 16)

    count, message = tc.get_cpu_count()

    assert count == 16.0
    assert "os.cpu_count()" in message


def test_nothing_detectable_returns_none(monkeypatch):
    _fake_cgroup(monkeypatch, None)
    _hide_psutil(monkeypatch)
    monkeypatch.setattr(os, "cpu_count", lambda: None)

    assert tc.get_cpu_count() == (None, "")


def test_configure_threading_rounds_up_per_worker(monkeypatch):
    """ceil: a worker never ends up with less than one whole thread."""
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "1")
    for env in tc.THREADING_ENVS:
        monkeypatch.setenv(env, "128")  # registered, so the code's writes restore
    _force_cpu_count(monkeypatch, 7.0)

    tc.configure_threading(worker_count=2)

    for env in tc.THREADING_ENVS:
        assert os.environ[env] == "4", env  # ceil(7 / 2)


def test_existing_omp_wait_policy_is_not_overridden(monkeypatch):
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "1")
    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    for env in tc.THREADING_ENVS:
        monkeypatch.setenv(env, "128")  # registered, so the code's writes restore
    _force_cpu_count(monkeypatch, 8.0)

    tc.configure_threading(worker_count=1)

    assert os.environ["OMP_WAIT_POLICY"] == "ACTIVE"


def test_warn_only_warns_when_an_env_var_is_missing(monkeypatch):
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "0")
    for env in tc.THREADING_ENVS:
        monkeypatch.delenv(env, raising=False)
    _force_cpu_count(monkeypatch, 8.0)
    warnings = _messages(monkeypatch, "warning")

    tc.configure_threading(worker_count=1)

    assert warnings
    assert os.environ.get("OMP_NUM_THREADS") is None


def test_warn_only_warns_above_1_2x_budget_and_not_at_it(monkeypatch):
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "0")
    _force_cpu_count(monkeypatch, 8.0)  # per-worker budget 8; 1.2x is 9.6
    for env in tc.THREADING_ENVS:
        monkeypatch.setenv(env, "8")

    warnings = _messages(monkeypatch, "warning")
    tc.configure_threading(worker_count=1)
    assert warnings == []

    monkeypatch.setenv("OMP_NUM_THREADS", "10")
    warnings = _messages(monkeypatch, "warning")
    tc.configure_threading(worker_count=1)
    assert warnings


def test_warn_only_without_detection_informs_instead_of_raising(monkeypatch):
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "0")
    _force_cpu_count(monkeypatch, None)
    infos = _messages(monkeypatch, "info")

    tc.configure_threading(worker_count=1)

    assert any("Unable to detect available CPUs" in line for line in infos)

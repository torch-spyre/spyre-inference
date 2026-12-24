# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Detection fallbacks and the warn-only path of `spyre_inference/threading_config.py`.

The happy paths (SPYRE_NUM_CPUS override, the enable clamp, the PASSIVE wait
policy, the undetectable RuntimeError) live in `test_platform.py`. These tests
cover what runs when detection itself fails: the cgroup quota file missing or
unparseable, psutil missing or erroring, `os.cpu_count()` as the last resort,
and the two warn-only branches that stay silent there.
"""

import os
import sys
from types import SimpleNamespace

import pytest

import spyre_inference.threading_config as tc

CGROUP_CPU_MAX = "/sys/fs/cgroup/cpu.max"


@pytest.fixture(autouse=True)
def _no_spyre_num_cpus(monkeypatch):
    monkeypatch.delenv("SPYRE_NUM_CPUS", raising=False)


class _FakeFile:
    def __init__(self, content: str):
        self._content = content

    def read(self) -> str:
        return self._content

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_open(monkeypatch, handler):
    """Route `open()` calls; `handler(path)` returns a file object or raises."""
    real_open = open

    def fake_open(file, *args, **kwargs):
        if file == CGROUP_CPU_MAX:
            return handler(file)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)


def _fake_psutil(monkeypatch, *, cpu_count):
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(cpu_count=cpu_count))


def test_cgroup_missing_falls_back_to_psutil(monkeypatch):
    _fake_open(monkeypatch, lambda path: (_ for _ in ()).throw(FileNotFoundError(path)))
    _fake_psutil(monkeypatch, cpu_count=lambda logical=False: 16)

    count, message = tc.get_cpu_count()

    assert count == 16.0
    assert "physical" in message


@pytest.mark.parametrize("content", ["max 100000", "garbage", "200000 abc"])
def test_cgroup_unusable_falls_back_to_psutil(monkeypatch, content):
    """"max" (unlimited), a torn file, or a bad period all skip the cgroup path."""
    _fake_open(monkeypatch, lambda path: _FakeFile(content))
    _fake_psutil(monkeypatch, cpu_count=lambda logical=False: 16)

    count, message = tc.get_cpu_count()

    assert count == 16.0


def test_cgroup_quota_parse_error_logs_debug_and_falls_back(monkeypatch, caplog):
    _fake_open(monkeypatch, lambda path: _FakeFile("200000"))  # one field, not two
    _fake_psutil(monkeypatch, cpu_count=lambda logical=False: 16)

    with caplog.at_level("DEBUG", logger="spyre_inference.threading_config"):
        count, _ = tc.get_cpu_count()

    assert count == 16.0
    assert "Error parsing /sys/fs/cgroup/cpu.max" in caplog.text


def test_logical_cpus_requested_uses_psutils_logical_count(monkeypatch):
    _fake_open(monkeypatch, lambda path: _FakeFile("max 100000"))
    _fake_psutil(monkeypatch, cpu_count=lambda logical=False: 32 if logical else 16)

    count, message = tc.get_cpu_count(use_logical_cpus=True)

    assert count == 32.0
    assert "logical" in message


def test_psutil_missing_falls_back_to_os_cpu_count(monkeypatch, caplog):
    _fake_open(monkeypatch, lambda path: (_ for _ in ()).throw(FileNotFoundError(path)))
    monkeypatch.setitem(sys.modules, "psutil", None)  # `import psutil` raises ImportError
    monkeypatch.setattr(os, "cpu_count", lambda: 48)

    with caplog.at_level("INFO", logger="spyre_inference.threading_config"):
        count, message = tc.get_cpu_count()

    assert count == 48.0
    assert "os.cpu_count()" in message
    assert "Install psutil" in caplog.text


def test_psutil_error_falls_back_to_os_cpu_count(monkeypatch):
    _fake_open(monkeypatch, lambda path: (_ for _ in ()).throw(FileNotFoundError(path)))

    def boom(logical=False):
        raise RuntimeError("psutil blew up")

    _fake_psutil(monkeypatch, cpu_count=boom)
    monkeypatch.setattr(os, "cpu_count", lambda: 48)

    count, message = tc.get_cpu_count()

    assert count == 48.0
    assert "os.cpu_count()" in message


def test_no_detection_source_returns_none(monkeypatch):
    _fake_open(monkeypatch, lambda path: (_ for _ in ()).throw(FileNotFoundError(path)))
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(os, "cpu_count", lambda: None)

    assert tc.get_cpu_count() == (None, "")


def test_warn_only_with_failed_detection_logs_and_leaves_envs(monkeypatch, caplog):
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "0")
    monkeypatch.setenv("OMP_NUM_THREADS", "512")
    monkeypatch.setattr(
        tc, "get_cpu_count", lambda use_logical_cpus=False: (None, "no CPUs detected")
    )

    with caplog.at_level("INFO", logger="spyre_inference.threading_config"):
        tc.configure_threading(worker_count=1)

    assert os.environ["OMP_NUM_THREADS"] == "512"  # untouched, unlike the enable path
    assert "Unable to detect available CPUs" in caplog.text


def test_warn_only_treats_unparseable_env_as_zero(monkeypatch, caplog):
    """A garbage threading env is not evidence of oversubscription."""
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "0")
    for env in tc.THREADING_ENVS:
        monkeypatch.setenv(env, "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "banana")
    monkeypatch.setattr(
        tc, "get_cpu_count", lambda use_logical_cpus=False: (8.0, "forced")
    )

    with caplog.at_level("WARNING", logger="spyre_inference.threading_config"):
        tc.configure_threading(worker_count=1)

    # banana -> 0.0, every other env is 1.0; nothing exceeds 1.2x the budget,
    # so the oversubscription warning must not fire.
    assert "Excessive threads" not in caplog.text
    assert os.environ["MKL_NUM_THREADS"] == "banana"


def test_warn_only_warns_when_an_env_exceeds_budget(monkeypatch, caplog):
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "0")
    for env in tc.THREADING_ENVS:
        monkeypatch.setenv(env, "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "64")
    monkeypatch.setattr(
        tc, "get_cpu_count", lambda use_logical_cpus=False: (8.0, "forced")
    )

    with caplog.at_level("WARNING", logger="spyre_inference.threading_config"):
        tc.configure_threading(worker_count=2)  # budget 4, 1.2x = 4.8

    assert "Excessive threads" in caplog.text
    assert os.environ["OPENBLAS_NUM_THREADS"] == "64"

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

"""Host-side tests for the paths tests/runtime/test_platform.py's threading tests don't reach.

Covers the cgroup-v2/psutil/os fallback chain of ``get_cpu_count`` (the containers the
module is for), the warn-only oversubscription and undetectable-CPU paths of
``configure_threading``, and ``apply_in_process_threading`` (the uni-executor path
``VLLM_ENABLE_V1_MULTIPROCESSING=0`` takes). All host-only by construction.
"""

import logging
import os
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import spyre_inference.threading_config as tc


def _cgroup_open(content: str | None):
    """An open() stand-in for /sys/fs/cgroup/cpu.max; None simulates a missing cgroup v2."""
    real_open = open

    def fake_open(path: str, *args: Any, **kwargs: Any):
        if path == "/sys/fs/cgroup/cpu.max":
            if content is None:
                raise FileNotFoundError(path)
            import io

            return io.StringIO(content)
        return real_open(path, *args, **kwargs)

    return fake_open


def _force_cpu_count(monkeypatch: pytest.MonkeyPatch, value):
    monkeypatch.setattr(tc, "get_cpu_count", lambda use_logical_cpus=False: (value, "forced"))


def test_cgroup_v2_finite_quota_sets_count_and_message(monkeypatch):
    monkeypatch.delenv("SPYRE_NUM_CPUS", raising=False)
    monkeypatch.setattr("builtins.open", _cgroup_open("150000 100000"))

    def psutil_must_not_run(logical: bool):
        raise AssertionError("psutil consulted despite a finite cgroup quota")

    import psutil

    monkeypatch.setattr(psutil, "cpu_count", psutil_must_not_run)
    count, message = tc.get_cpu_count()
    assert count == 1.5
    assert message == "Detected cgroup CPU limit of 1.5"


def test_cgroup_max_falls_back_to_psutil_physical(monkeypatch):
    monkeypatch.delenv("SPYRE_NUM_CPUS", raising=False)
    monkeypatch.setattr("builtins.open", _cgroup_open("max 100000"))
    import psutil

    monkeypatch.setattr(psutil, "cpu_count", lambda logical: 4)
    count, message = tc.get_cpu_count()
    assert count == 4.0
    assert message == "Detected 4.0 physical CPUs from psutil"


def test_cgroup_max_falls_back_to_psutil_logical(monkeypatch):
    monkeypatch.delenv("SPYRE_NUM_CPUS", raising=False)
    monkeypatch.setattr("builtins.open", _cgroup_open("max 100000"))
    import psutil

    seen = {}

    def cpu_count(logical: bool):
        seen["logical"] = logical
        return 8

    monkeypatch.setattr(psutil, "cpu_count", cpu_count)
    count, message = tc.get_cpu_count(use_logical_cpus=True)
    assert count == 8.0
    assert seen["logical"] is True
    assert message == "Detected 8.0 logical CPUs from psutil"


def test_cgroup_malformed_quota_falls_back_to_psutil(monkeypatch):
    monkeypatch.delenv("SPYRE_NUM_CPUS", raising=False)
    monkeypatch.setattr("builtins.open", _cgroup_open("not-a-quota"))
    import psutil

    monkeypatch.setattr(psutil, "cpu_count", lambda logical: 4)
    count, message = tc.get_cpu_count()
    assert count == 4.0
    assert "psutil" in message


def test_cgroup_zero_period_falls_back_to_psutil(monkeypatch):
    monkeypatch.delenv("SPYRE_NUM_CPUS", raising=False)
    monkeypatch.setattr("builtins.open", _cgroup_open("100000 0"))
    import psutil

    monkeypatch.setattr(psutil, "cpu_count", lambda logical: 4)
    count, message = tc.get_cpu_count()
    assert count == 4.0
    assert "psutil" in message


def test_missing_cgroup_and_psutil_falls_back_to_os_cpu_count(monkeypatch):
    monkeypatch.delenv("SPYRE_NUM_CPUS", raising=False)
    monkeypatch.setattr("builtins.open", _cgroup_open(None))
    # sys.modules["psutil"] = None makes `import psutil` raise ImportError.
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    count, message = tc.get_cpu_count()
    assert count == 8.0
    assert message == "Detected 8.0 CPUs from os.cpu_count()"


def test_psutil_failure_falls_back_to_os_cpu_count(monkeypatch):
    monkeypatch.delenv("SPYRE_NUM_CPUS", raising=False)
    monkeypatch.setattr("builtins.open", _cgroup_open(None))
    import psutil

    def boom(logical: bool):
        raise RuntimeError("psutil broken")

    monkeypatch.setattr(psutil, "cpu_count", boom)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    count, message = tc.get_cpu_count()
    assert count == 8.0
    assert message == "Detected 8.0 CPUs from os.cpu_count()"


def test_returns_none_when_nothing_detects(monkeypatch):
    monkeypatch.delenv("SPYRE_NUM_CPUS", raising=False)
    monkeypatch.setattr("builtins.open", _cgroup_open(None))
    import psutil

    # float(None) raises TypeError, which the psutil branch swallows.
    monkeypatch.setattr(psutil, "cpu_count", lambda logical: None)
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    count, message = tc.get_cpu_count()
    assert count is None
    assert message == ""


def test_num_cpus_wins_over_a_finite_cgroup_quota(monkeypatch):
    monkeypatch.setenv("SPYRE_NUM_CPUS", "6")
    monkeypatch.setattr("builtins.open", _cgroup_open("50000 100000"))
    count, message = tc.get_cpu_count()
    assert count == 6.0
    assert "SPYRE_NUM_CPUS" in message


def test_enabled_keeps_a_preset_wait_policy(monkeypatch):
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "1")
    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    _force_cpu_count(monkeypatch, 8.0)

    tc.configure_threading(worker_count=2)

    assert os.environ["OMP_WAIT_POLICY"] == "ACTIVE"
    assert os.environ["OMP_NUM_THREADS"] == "4"


def test_warn_only_logs_when_an_env_is_over_budget(monkeypatch, caplog):
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "0")
    _force_cpu_count(monkeypatch, 8.0)
    for env in tc.THREADING_ENVS:
        monkeypatch.setenv(env, "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "10")  # over 1.2 * 8

    with caplog.at_level(logging.WARNING, logger="spyre_inference.threading_config"):
        tc.configure_threading(worker_count=1)

    assert "Recommend setting each threading configuration to 8" in caplog.text
    assert os.environ["OMP_NUM_THREADS"] == "10"


def test_warn_only_treats_unparsable_values_as_zero(monkeypatch, caplog):
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "0")
    _force_cpu_count(monkeypatch, 8.0)
    for env in tc.THREADING_ENVS:
        monkeypatch.setenv(env, "garbage")

    with caplog.at_level(logging.WARNING, logger="spyre_inference.threading_config"):
        tc.configure_threading(worker_count=1)

    assert "Recommend setting" not in caplog.text


def test_warn_only_warns_when_an_env_is_missing(monkeypatch, caplog):
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "0")
    _force_cpu_count(monkeypatch, 8.0)
    for env in tc.THREADING_ENVS:
        monkeypatch.delenv(env, raising=False)

    with caplog.at_level(logging.WARNING, logger="spyre_inference.threading_config"):
        tc.configure_threading(worker_count=1)

    assert "Recommend setting each threading configuration to 8" in caplog.text


def test_warn_only_undetectable_single_worker_omits_contention_note(monkeypatch, caplog):
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "0")
    _force_cpu_count(monkeypatch, None)

    with caplog.at_level(logging.INFO, logger="spyre_inference.threading_config"):
        tc.configure_threading(worker_count=1)

    assert "Unable to detect available CPUs" in caplog.text
    assert "each worker process" not in caplog.text


def test_warn_only_undetectable_multi_worker_mentions_contention(monkeypatch, caplog):
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "0")
    _force_cpu_count(monkeypatch, None)

    with caplog.at_level(logging.INFO, logger="spyre_inference.threading_config"):
        tc.configure_threading(worker_count=2)

    assert "Unable to detect available CPUs" in caplog.text
    assert "each worker process" in caplog.text


def test_zero_workers_rejected():
    with pytest.raises(AssertionError):
        tc.configure_threading(worker_count=0)


def _uni_config():
    return SimpleNamespace(distributed_executor_backend="uni")


@pytest.fixture
def record_set_num_threads(monkeypatch):
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", lambda n: calls.append(n))
    return calls


@pytest.fixture
def dynamic_threads():
    """Hand the test the inductor SubConfigProxy with the value pinned to False.

    monkeypatch.setattr would delattr the attribute on undo, leaving the proxy broken
    for the rest of the session, so restore by assignment.
    """
    import torch._inductor.config as inductor_config

    proxy = inductor_config.cpp
    original = proxy.dynamic_threads
    proxy.dynamic_threads = False
    yield proxy
    proxy.dynamic_threads = original


def test_in_process_threading_is_a_noop_with_multiprocessing(
    monkeypatch, record_set_num_threads, dynamic_threads
):
    monkeypatch.setattr("vllm.envs.VLLM_ENABLE_V1_MULTIPROCESSING", True)
    monkeypatch.setenv("TORCHINDUCTOR_CPP_DYNAMIC_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "16")

    tc.apply_in_process_threading(_uni_config())

    assert record_set_num_threads == []
    assert dynamic_threads.dynamic_threads is False


def test_in_process_threading_is_a_noop_for_a_non_uni_backend(
    monkeypatch, record_set_num_threads, dynamic_threads
):
    monkeypatch.setattr("vllm.envs.VLLM_ENABLE_V1_MULTIPROCESSING", False)
    monkeypatch.setenv("TORCHINDUCTOR_CPP_DYNAMIC_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "16")

    tc.apply_in_process_threading(SimpleNamespace(distributed_executor_backend="mp"))

    assert record_set_num_threads == []
    assert dynamic_threads.dynamic_threads is False


def test_in_process_threading_applies_the_uni_executor_settings(
    monkeypatch, record_set_num_threads, dynamic_threads
):
    monkeypatch.setattr("vllm.envs.VLLM_ENABLE_V1_MULTIPROCESSING", False)
    monkeypatch.setenv("TORCHINDUCTOR_CPP_DYNAMIC_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "16")

    tc.apply_in_process_threading(_uni_config())

    assert dynamic_threads.dynamic_threads is True
    assert record_set_num_threads == [16]


def test_in_process_threading_without_the_dynamic_threads_flag_keeps_the_default(
    monkeypatch, record_set_num_threads, dynamic_threads
):
    monkeypatch.setattr("vllm.envs.VLLM_ENABLE_V1_MULTIPROCESSING", False)
    monkeypatch.delenv("TORCHINDUCTOR_CPP_DYNAMIC_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)

    tc.apply_in_process_threading(_uni_config())

    assert dynamic_threads.dynamic_threads is False
    assert record_set_num_threads == []


@pytest.mark.parametrize("value", ["0", "", "abc"], ids=["zero", "empty", "garbage"])
def test_in_process_threading_ignores_unusable_thread_counts(
    monkeypatch, record_set_num_threads, value
):
    monkeypatch.setattr("vllm.envs.VLLM_ENABLE_V1_MULTIPROCESSING", False)
    monkeypatch.setenv("OMP_NUM_THREADS", value)

    tc.apply_in_process_threading(_uni_config())

    assert record_set_num_threads == []

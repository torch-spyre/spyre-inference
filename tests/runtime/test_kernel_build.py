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

"""setup.py fails the install when the csrc/ kernels fail to build."""

import importlib.util
import subprocess
from pathlib import Path

import pytest
import setuptools
from setuptools.dist import Distribution


def test_failed_kernel_build_fails_the_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: None)
    spec = importlib.util.spec_from_file_location(
        "spyre_setup", Path(__file__).parents[2] / "setup.py"
    )
    assert spec is not None and spec.loader is not None
    setup_py = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup_py)

    def fail() -> None:
        raise subprocess.CalledProcessError(1, ["cmake"])

    monkeypatch.delenv("SPYRE_KERNELS_WHEEL_DIR", raising=False)
    cmd = setup_py.cmake_build_ext(Distribution())
    monkeypatch.setattr(cmd, "_build_with_cmake", fail)
    with pytest.raises(subprocess.CalledProcessError):
        cmd.build_extensions()

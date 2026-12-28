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

"""Loads the host kernels built from csrc/ (``torch.ops._spyre_C``)."""

import platform
from collections.abc import Mapping

import torch

# What cmake/cpu_extension.cmake passes for _C. AVX512F alone is Knights
# Landing, which has no VL/BW/DQ and would SIGILL in this build.
_AVX512_BUILD_FLAGS = ("avx512_f", "avx512_vl", "avx512_bw", "avx512_dq")


def isa_from_capabilities(caps: Mapping[str, object]) -> tuple[bool, bool]:
    """``(avx512, avx2_fma)`` from ``torch.cpu.get_capabilities()``.

    That map comes from cpuinfo and ignores ``ATEN_CPU_CAPABILITY``. Pinning
    ATen's dispatch level must not hide an extension the CPU can run: the V2
    model runner's host kernels have no Python path. ``avx512`` is the four flags ``_C`` is compiled
    with. ``avx2_fma`` is AVX2 plus FMA3, which ``_C_AVX2`` needs.
    """
    avx512 = all(bool(caps.get(flag)) for flag in _AVX512_BUILD_FLAGS)
    avx2_fma = bool(caps.get("avx2") and caps.get("fma3"))
    return avx512, avx2_fma


def sampling_extension_name(machine: str, *, avx512: bool, avx2_fma: bool) -> str:
    """Which csrc build this host may load: ``_C`` or ``_C_AVX2``.

    ``avx512`` and ``avx2_fma`` are hardware facts. ``_C_AVX2`` needs AVX2 and
    FMA; without FMA its exp would SIGILL. Power and Z always use ``_C``.
    """
    if machine == "x86_64":
        if avx512:
            return "_C"
        if avx2_fma:
            return "_C_AVX2"
        raise ImportError("host CPU cannot run the x86 sampling kernels")
    return "_C"


REBUILD = "rebuild spyre-inference; see the csrc/ prerequisites in the installation guide"

# A CPU the build cannot run raises here as it is: no rebuild fixes that.
try:
    _capabilities = torch.cpu.get_capabilities()
except AttributeError as e:
    raise ImportError(
        f"torch {torch.__version__} has no torch.cpu.get_capabilities, which picks the csrc/ "
        "build to load: the torch API changed; check the torch pin in pyproject.toml."
    ) from e
_avx512, _avx2_fma = isa_from_capabilities(_capabilities)
EXTENSION = sampling_extension_name(platform.machine(), avx512=_avx512, avx2_fma=_avx2_fma)
try:
    if EXTENSION == "_C_AVX2":
        import spyre_inference._C_AVX2  # noqa: F401  # ty: ignore[unresolved-import]
    else:
        import spyre_inference._C  # noqa: F401  # ty: ignore[unresolved-import]
except ImportError as e:
    raise ImportError(
        f"The V2 model runner requires the csrc/ host kernels (spyre_inference.{EXTENSION}), "
        f"which failed to import: {e}. To fix it, {REBUILD}."
    ) from e

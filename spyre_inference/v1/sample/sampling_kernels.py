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


_REBUILD = "rebuild spyre-inference; see the csrc/ prerequisites in the installation guide"

try:
    _avx512, _avx2_fma = isa_from_capabilities(torch.cpu.get_capabilities())
    _extension = sampling_extension_name(
        platform.machine(),
        avx512=_avx512,
        avx2_fma=_avx2_fma,
    )
    if _extension == "_C_AVX2":
        import spyre_inference._C_AVX2  # noqa: F401  # ty: ignore[unresolved-import]
    else:
        import spyre_inference._C  # noqa: F401  # ty: ignore[unresolved-import]
except (ImportError, AttributeError) as e:
    raise ImportError(
        f"The V2 model runner requires the csrc/ host kernels (spyre_inference._C), "
        f"which failed to import: {e}. To fix it, {_REBUILD}."
    ) from e


# kernels.py imports this module only inside functions, so this import is not circular.
from spyre_inference.v1.worker.spyre.kernels import HOST_KERNELS, TOP_K_TOP_P_OPS  # noqa: E402

if _missing := sorted(
    op for op in (*HOST_KERNELS.values(), *TOP_K_TOP_P_OPS) if not hasattr(torch.ops._spyre_C, op)
):
    raise ImportError(
        f"The loaded spyre_inference.{_extension} is a stale build without {_missing}. "
        f"To fix it, {_REBUILD}."
    )

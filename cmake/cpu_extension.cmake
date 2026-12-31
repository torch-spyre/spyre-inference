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
#
# Portions adapted from vLLM (https://github.com/vllm-project/vllm),
# Copyright contributors to the vLLM project, Apache-2.0.

# Host CPU kernels, ported from vLLM's cmake/cpu_extension.cmake for the ISAs
# spyre-inference ships on: x86_64 (AVX512 + AVX2 fallback), ppc64le (VSX) and
# s390x (VXE). Keep the flags in sync with vLLM when resyncing csrc/cpu.

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CXX_COMPILE_FLAGS "-fopenmp")

# Link the libgomp torch loads, falling back to the toolchain's when torch was
# built from source (Power, Z) or distro-packaged and vendors none.
prepare_gomp_shim(GOMP_SHIM_DIR)
if(GOMP_SHIM_DIR)
  find_library(OPEN_MP NAMES gomp PATHS "${GOMP_SHIM_DIR}" NO_DEFAULT_PATH REQUIRED)
else()
  message(FATAL_ERROR "No libgomp found: torch vendors none, and ${CMAKE_CXX_COMPILER} "
    "-print-file-name finds neither libgomp.so nor libgomp.so.1. "
    "Install GCC's OpenMP runtime.")
endif()

execute_process(COMMAND cat /proc/cpuinfo
                RESULT_VARIABLE CPUINFO_RET
                OUTPUT_VARIABLE CPUINFO)
if (NOT CPUINFO_RET EQUAL 0)
  message(FATAL_ERROR "Failed to check CPU features via /proc/cpuinfo")
endif()

function (find_isa CPUINFO TARGET OUT)
  string(FIND ${CPUINFO} ${TARGET} ISA_FOUND)
  if(NOT ISA_FOUND EQUAL -1)
    set(${OUT} ON PARENT_SCOPE)
  else()
    set(${OUT} OFF PARENT_SCOPE)
  endif()
endfunction()

find_isa(${CPUINFO} "Power11" POWER11_FOUND)
find_isa(${CPUINFO} "POWER10" POWER10_FOUND)
find_isa(${CPUINFO} "S390" S390_FOUND)

set(SPYRE_EXT_SRC
  "csrc/cpu/mrv2_kernels.cpp"
  "csrc/cpu/mrv2_ngram_kernels.cpp"
  "csrc/cpu/mrv2_spec_decode_kernels.cpp"
  "csrc/cpu/topk_topp_sampler.cpp"
  "csrc/cpu/torch_bindings.cpp")

# The MRV2 RNG must round like the Triton kernels it replaces: no contracted FMAs.
set_source_files_properties("csrc/cpu/mrv2_kernels.cpp" "csrc/cpu/mrv2_spec_decode_kernels.cpp"
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64")
  if (NOT (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
          CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12.3))
    message(FATAL_ERROR "X86 backend requires gcc/g++ >= 12.3")
  endif()
  list(APPEND CXX_COMPILE_FLAGS "-mf16c")
  set(CXX_COMPILE_FLAGS_AVX512 ${CXX_COMPILE_FLAGS}
    "-mavx512f"
    "-mavx512vl"
    "-mavx512bw"
    "-mavx512dq")
  # -mno-fma, not merely leaving -mfma off. A GCC that defaults to
  # -march=x86-64-v3 already has FMA on, and -mavx2 does not clear it, so
  # top-k was emitting vfmadd with no function attribute. The AVX2 exp and
  # the two top-p row functions opt back in with a target attribute. The
  # loader still skips _C_AVX2 when the CPU has no FMA.
  set(CXX_COMPILE_FLAGS_AVX2 ${CXX_COMPILE_FLAGS} "-mavx2" "-mno-fma")

  # Both are installed; spyre_inference picks one at import from the host ISA.
  define_extension_target(
    _C
    DESTINATION spyre_inference
    SOURCES ${SPYRE_EXT_SRC}
    LIBRARIES ${OPEN_MP}
    COMPILE_FLAGS ${CXX_COMPILE_FLAGS_AVX512})
  define_extension_target(
    _C_AVX2
    DESTINATION spyre_inference
    SOURCES ${SPYRE_EXT_SRC}
    LIBRARIES ${OPEN_MP}
    COMPILE_FLAGS ${CXX_COMPILE_FLAGS_AVX2})
  return()
endif()

if (POWER10_FOUND OR POWER11_FOUND)
  list(APPEND CXX_COMPILE_FLAGS "-mvsx" "-mcpu=power10" "-mtune=power10")
elseif (S390_FOUND)
  list(APPEND CXX_COMPILE_FLAGS "-mvx" "-mzvector" "-march=z15" "-mtune=z15")
else()
  message(FATAL_ERROR "spyre-inference CPU kernels require x86_64, Power10+ or s390x.")
endif()

define_extension_target(
  _C
  DESTINATION spyre_inference
  SOURCES ${SPYRE_EXT_SRC}
  LIBRARIES ${OPEN_MP}
  COMPILE_FLAGS ${CXX_COMPILE_FLAGS})

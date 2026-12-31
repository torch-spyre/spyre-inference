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

"""kernels.bind() covers every Triton launch site MRV2 can reach on the pinned vLLM,
with each host op taking its kernel's arguments, so a new, renamed or re-signed
kernel fails here on the bump, not mid-serving."""

import pytest

from spyre_inference.v1.worker.spyre import kernels

from .kernels import parity_cases, spec_decode_cases  # noqa: F401  (registers cases)


def test_every_launch_site_is_bound() -> None:
    bound = set(kernels.HOST_KERNELS) | set(kernels.UNSUPPORTED_KERNELS)
    sites = kernels.launch_sites()
    assert sites == bound, f"unbound: {sorted(sites - bound)}, gone: {sorted(bound - sites)}"


_FAKE_WORKER = {
    "gpu/ops.py": (
        "import triton\n\n@triton.jit\ndef _k_op(x):\n    pass\n\n"
        "@triton.jit\ndef _k_dup(x):\n    pass\n"
    ),
    # A second swept definer of _k_dup, so the launch below is a tie the import settles.
    "gpu/other_ops.py": "import triton\n\n@triton.jit\ndef _k_dup(x):\n    pass\n",
    "gpu/launcher.py": (
        "import fakeworker.gpu.ops as kops\n\ndef run():\n    kops._k_dup[(1,)](0)\n"
    ),
    # Launches a kernel it imports, with no "jit" in its text.
    "gpu/runner.py": "from fakeworker.gpu.ops import _k_op\n\ndef run():\n    _k_op[(1,)](0)\n",
    "gpu/spec_decode/ngram/speculator.py": (
        "import triton\n\n@triton.jit\ndef _k_ngram(x):\n    pass\n\n"
        "@triton.jit\ndef _k_op(x):\n    pass\n\n"
        "def go():\n    _k_ngram[(1,)](0)\n"
    ),
    "gpu/spec_decode/eagle/eagle3_utils.py": (
        "import triton\n\n@triton.jit\ndef _k_shared(x):\n    pass\n\n"
        "def go():\n    _k_shared[(1,)](0)\n"
    ),
    "gpu/spec_decode/eagle/utils.py": (
        "import triton\n\n@triton.jit\ndef _k_rel(x):\n    pass\n\ndef go():\n    _k_rel[(1,)](0)\n"
    ),
    # Reached through the package's __init__, which imports it relatively.
    "gpu/spec_decode/dspark/__init__.py": "from .kernels import go\n",
    "gpu/spec_decode/dspark/kernels.py": (
        "import triton\n\n@triton.jit\ndef _k_pkg(x):\n    pass\n\ndef go():\n    _k_pkg[(1,)](0)\n"
    ),
    # Kept: imports refused packages' helpers (absolute, relative, a whole package), and
    # launches through a module attribute.
    "gpu/spec_decode/dflash/speculator.py": (
        "from fakeworker.gpu.spec_decode.eagle.eagle3_utils import go\n"
        "from ..eagle import utils\n"
        "from fakeworker.gpu.spec_decode import dspark\n"
        "from fakeworker.gpu import ops\n\ndef run():\n    ops._k_op[(2,)](0)\n"
    ),
}


def test_sweep_skips_only_what_refused_speculators_alone_reach(tmp_path, monkeypatch) -> None:
    root = tmp_path / "fakeworker"
    for path, source in {"__init__.py": "", **_FAKE_WORKER}.items():
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        for parent in file.relative_to(root).parents:
            (root / parent / "__init__.py").touch()
        file.write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(kernels, "_WORKER", "fakeworker")
    kernels._sweep.cache_clear()
    try:
        skipped, sites = kernels._sweep()
    finally:
        kernels._sweep.cache_clear()
    assert sites == {
        "gpu.ops._k_op",
        "gpu.ops._k_dup",
        "gpu.runner._k_op",
        "gpu.spec_decode.ngram.speculator._k_ngram",
        "gpu.spec_decode.eagle.eagle3_utils._k_shared",
        "gpu.spec_decode.eagle.utils._k_rel",
        "gpu.spec_decode.dspark.kernels._k_pkg",
    }
    assert "gpu.spec_decode.ngram.speculator" not in skipped
    assert "gpu.spec_decode.eagle.eagle3_utils" not in skipped


@pytest.mark.parametrize("name", sorted(kernels.HOST_KERNELS))
def test_host_op_takes_the_kernel_arguments(name: str) -> None:
    kernel = kernels.original(name)
    assert kernels.op_params(kernels.HOST_KERNELS[name]) == kernels.kernel_params(kernel)


def test_every_host_kernel_has_a_parity_case() -> None:
    covered = {k for case in parity_cases.CASES.values() for k in case.kernels}
    assert set(kernels.HOST_KERNELS) <= covered, sorted(set(kernels.HOST_KERNELS) - covered)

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

"""kernels.py's seam: HostKernel launches like a Triton kernel, bind_or_raise()
enforces the full list, and unsupported features fail loudly."""

import re
import types

import pytest
import torch
from vllm.triton_utils.importing import TritonPlaceholder

from spyre_inference.v1.worker.spyre import kernels


def test_host_kernel_launches_by_position_and_keyword_and_drops_launch_options() -> None:
    calls = []
    kernel = kernels.HostKernel(
        "k", lambda *args: calls.append(args), ["a", "b", "C"], ["a", "b", "C"]
    )
    kernel[(3, 2)](1, b=2, C=3, num_warps=4, num_stages=1)
    assert calls == [([3, 2], 1, 2, 3)]


def test_host_kernel_binds_positionals_by_the_upstream_kernels_names() -> None:
    """An argument inserted upstream mid-signature lands in its own slot, not the next."""
    calls = []
    kernel = kernels.HostKernel(
        "k", lambda *args: calls.append(args), ["a", "new", "b"], ["a", "b", "new"]
    )
    kernel[(1,)](1, 2, 3)
    assert calls == [([1], 1, 3, 2)]


def test_host_kernel_refuses_a_signature_its_op_does_not_take() -> None:
    with pytest.raises(RuntimeError, match="port the signature change"):
        kernels.HostKernel("k", lambda *args: None, ["a", "new", "b"], ["a", "b"])


def test_host_kernel_refuses_unknown_launch_arguments() -> None:
    kernel = kernels.HostKernel("k", lambda *args: None, ["a"], ["a"])
    with pytest.raises(TypeError, match="unknown arguments"):
        kernel[(1,)](a=1, b=2)
    with pytest.raises(TypeError, match="positional"):
        kernel[(1,)](1, 2)


def test_host_kernel_resolves_a_callable_grid_after_the_heuristics() -> None:
    calls = []
    kernel = kernels.HostKernel(
        "k",
        lambda *args: calls.append(args),
        ["n", "BLOCK_SIZE"],
        ["n", "BLOCK_SIZE"],
        {"BLOCK_SIZE": lambda args: 8192},
    )
    kernel[lambda meta: (meta["n"], -(-100_000 // meta["BLOCK_SIZE"]))](3)
    assert calls == [([3, 13], 3, 8192)]


def test_a_heuristic_overrides_an_explicit_keyword() -> None:
    calls = []
    kernel = kernels.HostKernel(
        "k", lambda *args: calls.append(args), ["BLOCK"], ["BLOCK"], {"BLOCK": lambda a: 64}
    )
    kernel[(1,)](BLOCK=1024)
    assert calls == [([1], 64)]


def test_host_kernel_names_a_missing_argument() -> None:
    kernel = kernels.HostKernel("k", lambda *args: None, ["a", "BLOCK_SIZE"], ["a", "BLOCK_SIZE"])
    with pytest.raises(TypeError, match=r"missing arguments \['BLOCK_SIZE'\]"):
        kernel[lambda meta: (1,)](1)


_placeholder = TritonPlaceholder()


@_placeholder.heuristics({"BLOCK_SIZE": lambda args: 8192, "EVEN": lambda args: args["n"] % 2 == 0})
@_placeholder.jit
def _placeholder_kernel(n, BLOCK_SIZE, EVEN):
    pass


@_placeholder.jit
def _placeholder_kernel_without_heuristics(n):
    pass


@_placeholder.heuristics(values={"BLOCK_SIZE": lambda args: 64})
@_placeholder.jit
def _placeholder_kernel_keyword_heuristics(n, BLOCK_SIZE):
    pass


_VALUES = {"BLOCK_SIZE": lambda args: 64}


@_placeholder.heuristics(_VALUES)
@_placeholder.jit
def _placeholder_kernel_unreadable_heuristics(n, BLOCK_SIZE):
    pass


def test_heuristics_in_a_form_the_source_read_misses_fail_at_bind_time() -> None:
    assert kernels.kernel_heuristics(_placeholder_kernel_keyword_heuristics)["BLOCK_SIZE"]({}) == 64
    with pytest.raises(RuntimeError, match="can't read its @heuristics values"):
        kernels.kernel_heuristics(_placeholder_kernel_unreadable_heuristics)


_lambda_kernel = lambda n: None  # noqa: E731


def test_a_lambda_kernel_has_no_heuristics() -> None:
    assert kernels.kernel_heuristics(_lambda_kernel) == {}


def test_an_empty_real_heuristics_decorator_skips_the_source_read() -> None:
    real = types.SimpleNamespace(values={}, fn=_placeholder_kernel_unreadable_heuristics)
    assert kernels.kernel_heuristics(real) == {}


def test_heuristics_are_recovered_under_the_triton_placeholder() -> None:
    """The placeholder's ``heuristics`` drops its values, so they come from the source."""
    heuristics = kernels.kernel_heuristics(_placeholder_kernel)
    assert list(heuristics) == ["BLOCK_SIZE", "EVEN"]
    assert heuristics["BLOCK_SIZE"]({}) == 8192
    assert heuristics["EVEN"]({"n": 4}) is True
    assert kernels.kernel_heuristics(_placeholder_kernel_without_heuristics) == {}


def test_an_unlisted_launch_site_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(kernels.HOST_KERNELS, "gpu.sample.gumbel._gumbel_combine_kernel")
    with pytest.raises(RuntimeError, match="gumbel_combine_kernel.*neither binds"):
        kernels.check_launch_sites()


def test_unsupported_kernel_names_the_feature() -> None:
    kernel = kernels.UnsupportedKernel("gpu.x._foo_kernel", "frobnication")
    with pytest.raises(NotImplementedError, match="does not support frobnication"):
        kernel[(1,)](0)


def test_bind_or_raise_names_a_kernel_missing_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernels, "use_triton", lambda: False)
    renamed = "gpu.input_batch._renamed_kernel"
    monkeypatch.setitem(kernels.HOST_KERNELS, renamed, "mrv2_post_update")
    try:
        with pytest.raises(RuntimeError, match=re.escape(renamed)):
            kernels.bind_or_raise()
    finally:
        kernels.unbind()


def test_bind_or_raise_names_the_kernels_of_a_module_missing_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kernels, "use_triton", lambda: False)
    moved = "gpu.spec_decode._moved_module._some_kernel"
    monkeypatch.setitem(kernels.HOST_KERNELS, moved, "mrv2_post_update")
    try:
        with pytest.raises(RuntimeError, match=re.escape(moved)):
            kernels.bind_or_raise()
    finally:
        kernels.unbind()


def test_suffix_speculator_keeps_has_triton_while_a_suffix_kernel_is_unbound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.worker.gpu.spec_decode.suffix import speculator

    monkeypatch.setattr(kernels, "use_triton", lambda: False)
    monkeypatch.delattr(speculator, "_suffix_finalize_kernel")
    suffix_has_triton = speculator.HAS_TRITON
    try:
        with pytest.raises(RuntimeError, match="_suffix_finalize_kernel"):
            kernels.bind_or_raise()
        assert speculator.HAS_TRITON is suffix_has_triton
    finally:
        kernels.unbind()
    assert speculator.HAS_TRITON is suffix_has_triton


def test_bind_then_unbind_restores_upstream() -> None:
    from vllm.v1.worker.gpu import input_batch

    original = input_batch._post_update_kernel
    try:
        kernels.bind(force_host=True)
        assert input_batch._post_update_kernel is not original
        assert kernels.original("gpu.input_batch._post_update_kernel") is original
    finally:
        kernels.unbind()
    assert input_batch._post_update_kernel is original


def test_bind_also_replaces_a_copy_imported_by_name() -> None:
    """mamba_hybrid launches mamba_utils' kernel through `from mamba_utils import ...`."""
    from vllm.v1.worker import mamba_utils
    from vllm.v1.worker.gpu.model_states import mamba_hybrid

    original = mamba_utils.preprocess_mamba_align_fused_kernel
    try:
        kernels.bind(force_host=True)
        stand_in = mamba_hybrid.preprocess_mamba_align_fused_kernel
        assert stand_in is not original
        assert mamba_utils.preprocess_mamba_align_fused_kernel is stand_in
    finally:
        kernels.unbind()
    assert mamba_utils.preprocess_mamba_align_fused_kernel is original
    assert mamba_hybrid.preprocess_mamba_align_fused_kernel is original


def test_suffix_kernels_bind_as_host_kernels() -> None:
    import vllm.triton_utils
    from vllm.v1.worker.gpu.spec_decode.suffix import speculator

    global_has_triton = vllm.triton_utils.HAS_TRITON
    names = ("_suffix_local_scan_kernel", "_suffix_finalize_kernel", "_suffix_ingest_kernel")
    originals = {name: getattr(speculator, name) for name in names}
    suffix_has_triton = speculator.HAS_TRITON
    try:
        kernels.bind(force_host=True)
        for name in names:
            assert isinstance(getattr(speculator, name), kernels.HostKernel)
        assert isinstance(speculator._suffix_observe_kernel, kernels.UnsupportedKernel)
        assert speculator.HAS_TRITON is True
    finally:
        kernels.unbind()
    for name, original in originals.items():
        assert getattr(speculator, name) is original
    assert vllm.triton_utils.HAS_TRITON is global_has_triton
    assert speculator.HAS_TRITON is suffix_has_triton


def test_unbind_restores_top_k_top_p_and_triton_placeholder() -> None:
    from vllm.triton_utils import triton
    from vllm.v1.worker.gpu.sample import sampler, states

    sites = (sampler, states)
    originals = [site.apply_top_k_top_p for site in sites]
    helper = getattr(triton, "next_power_of_2", None)
    assert kernels.spyre_apply_top_k_top_p not in originals  # not leaked by an earlier test
    try:
        kernels.bind(force_host=True)
        assert all(site.apply_top_k_top_p is kernels.spyre_apply_top_k_top_p for site in sites)
        assert callable(triton.next_power_of_2)
    finally:
        kernels.unbind()
    assert all(site.apply_top_k_top_p is o for site, o in zip(sites, originals, strict=True))
    assert getattr(triton, "next_power_of_2", None) is helper


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("nan_at", [53, 517, 1023])
def test_host_greedy_sampling_skips_nan_logits(dtype: torch.dtype, nan_at: int) -> None:
    """Host policy, not Triton parity: triton-cpu's NaN pick depends on the placement
    (5, 0 and 1023 for these three), so the host skips NaNs and an all-NaN row takes 0."""
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    logits = torch.zeros(2, 1024)
    logits[0, 5] = 60.0
    logits[0, nan_at] = float("nan")
    logits[1] = float("nan")
    try:
        kernels.bind(force_host=True)
        sampled = gumbel_sample(
            logits=logits.to(dtype),
            expanded_idx_mapping=torch.arange(2, dtype=torch.int32),
            temperature=torch.zeros(2),
            seed=torch.zeros(2, dtype=torch.int64),
            pos=torch.zeros(2, dtype=torch.int64),
            apply_temperature=True,
            is_drafting=False,
        )
    finally:
        kernels.unbind()
    assert sampled.tolist() == [5, 0]


def test_placeholder_next_power_of_2() -> None:
    from vllm.triton_utils import triton

    try:
        kernels.bind(force_host=True)
        powers = [triton.next_power_of_2(n) for n in (0, 1, 2, 3, 1000, 1024)]
    finally:
        kernels.unbind()
    assert powers == [1, 1, 2, 4, 1024, 1024]


@pytest.mark.parametrize("csrc_filters", [True, False], ids=["csrc", "sort_free"])
@pytest.mark.parametrize("use_k", [True, False])
@pytest.mark.parametrize("use_p", [True, False])
def test_sort_free_top_k_top_p_keeps_the_same_tokens(
    use_k: bool, use_p: bool, csrc_filters: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

    from spyre_inference.v1.sample import sampling_kernels

    if csrc_filters and not sampling_kernels.has_topk_topp_kernels():
        pytest.skip("the csrc/ top-k/top-p filters are not built")
    monkeypatch.setattr(sampling_kernels, "has_topk_topp_kernels", lambda: csrc_filters)

    # Not torch.manual_seed: seeding every device's generator initializes Spyre.
    logits = torch.randn(4, 1000, generator=torch.Generator().manual_seed(0))
    k = torch.tensor([1, 5, 50, 1000]) if use_k else None
    p = torch.tensor([0.5, 0.9, 0.99, 1.0]) if use_p else None
    expected = apply_top_k_top_p_pytorch(logits.clone(), k, p)
    actual = kernels.spyre_apply_top_k_top_p(logits.clone(), k, p)
    kept = torch.isfinite(actual)
    assert torch.equal(actual[kept], logits[kept])
    if use_k or not use_p:
        assert torch.equal(kept, torch.isfinite(expected))
    else:
        # Top-p alone is vLLM's binary-search kernel: its cut may differ from the full
        # sort by a few boundary tokens, never keeping less than p of the mass.
        diff = (kept.sum(-1) - torch.isfinite(expected).sum(-1)).abs()
        assert int(diff.max()) <= 3
        mass = torch.where(kept, logits.softmax(-1).double(), 0.0).sum(-1)
        assert (mass >= p.double() - 1e-6).all()

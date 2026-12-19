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

"""Probes for torch-spyre primitives blocking CPU fallbacks.

Each test exercises a single primitive that spyre-inference needs on-device
(decoder forward, encoder pack, pooling). Strict xfails flag newly working
primitives so their workarounds can be removed. The timing probes (one-row
matmul, greedy vocab width) are non-strict: an XPASS calls for remeasurement
before removing their workarounds.

All device tests run against the real Spyre device when available; otherwise
they skip silently (the same pattern used by attention/test_spyre_attn.py).
"""

import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from spyre_testing_plugin.pytest_plugin import spyre_available

pytestmark = pytest.mark.probe


@pytest.fixture()
def spyre_device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


# ---------------------------------------------------------------------------
# 1. Slicing / narrow / select
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["compile", "eager"])
def test_spyre_last_dim_slice(spyre_device, mode):
    """Last-dim slice of a Spyre tensor (fused gate|up path)."""
    x = torch.randn(32, 8192, dtype=torch.float16, device=spyre_device)

    def fn(x):
        d = x.shape[-1] // 2
        gate = x[..., :d]
        up = x[..., d:]
        return F.silu(gate) * up

    if mode == "compile":
        fn = torch.compile(fn, dynamic=False, backend="inductor")

    expected = F.silu(x.cpu()[..., : x.shape[-1] // 2]) * x.cpu()[..., x.shape[-1] // 2 :]

    out = fn(x)

    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 2. Matmul output-dimension limitations
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Spyre F.linear fails when the output dimension is not a multiple "
        "of 64 * (k * 32) due to a work-division limitation. The on-device "
        "unpad slice is exercised too, but the mismatch comes from the "
        "matmul path. Tracked by torch-spyre#1918."
    ),
)
def test_spyre_lm_head_unpadded_matmul_and_slice(spyre_device):
    """F.linear with non-aligned output dim + on-device unpad slice."""
    hidden = torch.randn(32, 4096, dtype=torch.float16, device=spyre_device)
    weight = torch.randn(32000, 4096, dtype=torch.float16, device=spyre_device)
    logits = F.linear(hidden, weight)
    logits = logits[:, :32000]
    expected = F.linear(hidden.cpu(), weight.cpu())[:, :32000]
    torch.testing.assert_close(logits.cpu(), expected, atol=1e-1, rtol=5e-2)


@pytest.mark.parametrize("mode", ["eager", "compile"])
def test_spyre_matmul_output_dim_1(spyre_device, mode):
    """Mirrors spyre_linear_t: out = matmul(x[T, in], weight_t[in, out]) with out=1.

    Was strict-xfail: Spyre batchmatmul could not restickify a size-1 output
    dimension (`x[T, in] @ w[in, 1]` failed to lower with 'cannot restickify any
    input layout of x to carry x_var=d1'), which forced padding out=1->2. Fixed
    upstream by torch-spyre#4206 (matmul with unit N/M dimensions); now lowers in
    both eager and compile.
    """
    x = torch.randn(7, 128, dtype=torch.float16, device=spyre_device)
    weight_t = torch.randn(128, 1, dtype=torch.float16, device=spyre_device)

    def fn(a, b):
        return torch.matmul(a, b)

    if mode == "compile":
        fn = torch.compile(fn, dynamic=False, backend="inductor")

    out = fn(x, weight_t)
    expected = torch.matmul(x.cpu().float(), weight_t.cpu().float())
    torch.testing.assert_close(out.cpu().float(), expected, atol=1e-1, rtol=5e-2)


# ---------------------------------------------------------------------------
# 3. Scatter / index_select / embedding
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Spyre cannot use a non-contiguous (strided) tensor as the source of "
        "this eager 5D advanced-index scatter (torch-spyre#3508); the compiled "
        "index_copy_ takes one (test_spyre_slot_major_scatter_strided_source), "
        "which is how the paged KV cache write stays on device. Historically "
        "the eager gap forced SpyreQKVParallelLinear to D2H before return, and "
        "later to un-fuse QKV after load. Encoder-only attention sidesteps "
        "scatter with host indices + index_select (spyre_encoder_attn.py)."
    ),
)
def test_spyre_strided_scatter_source(spyre_device):
    """Scatter write whose source is a non-contiguous strided view.

    Failure path:
      1. qkv.split()        → strided 2D Spyre views
      2. v.view(-1, H, D)   → non-contiguous 3D Spyre tensor (Attention.forward)
      3. kv_cache[idx] = v  → scatter write with strided source
    """
    num_tokens = 16
    num_heads, num_kv_heads, head_size = 8, 2, 64
    q_size, kv_size = num_heads * head_size, num_kv_heads * head_size

    qkv = torch.randn(
        num_tokens,
        q_size + 2 * kv_size,
        dtype=torch.float16,
        device=spyre_device,
    )
    _, _, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    v = v.view(-1, num_kv_heads, head_size)

    num_blocks, block_size = 4, 8
    kv_cache = torch.zeros(
        num_blocks,
        2,
        block_size,
        num_kv_heads,
        head_size,
        dtype=torch.float16,
        device=spyre_device,
    )
    block_indices = torch.zeros(num_tokens, dtype=torch.long, device=spyre_device)
    # Avoid aten.remainder on Spyre; compute offsets on CPU and copy.
    block_offsets = torch.arange(num_tokens, dtype=torch.long) % block_size
    block_offsets = block_offsets.to(spyre_device)
    kv_cache[block_indices, 1, block_offsets] = v


def test_spyre_index_select_for_rope(spyre_device):
    """index_select rows from a cache (RoPE cos/sin gather primitive).

    torch-spyre has a multi-row index_select kernel. The single-row case now works
    too (torch-spyre#3418; see test_spyre_single_row_index_select), so the RoPE
    per-token rotation gather runs on-device in the compile graph."""
    cos_sin_cache = torch.randn(2048, 64, dtype=torch.float16, device=spyre_device)
    positions = torch.arange(32, device=spyre_device)
    out = cos_sin_cache.index_select(0, positions)
    expected = cos_sin_cache.cpu().index_select(0, positions.cpu())
    torch.testing.assert_close(out.cpu(), expected, atol=1e-3, rtol=1e-3)


def test_spyre_single_row_index_select(spyre_device):
    """A one-row index_select over the 4D RoPE rotation cache (single-token decode).

    Fixed by torch-spyre#3418; this now guards the on-device RoPE rotation-cache
    gather run inside the compile graph."""
    cache = torch.randn(2048, 2, 2, 64, dtype=torch.float16, device=spyre_device)
    idx = torch.zeros(1, dtype=torch.int64, device=spyre_device)
    out = cache.index_select(0, idx)
    expected = cache.cpu().index_select(0, idx.cpu())
    torch.testing.assert_close(out.cpu(), expected, atol=1e-3, rtol=1e-3)


# Note: the embedding single-row probe lives in
# tests/custom_ops/test_vocab_parallel_embedding.py::test_single_token_embedding_on_device.
# It is intentionally not duplicated here.


@pytest.mark.parametrize("num_tokens", [4, 40])
def test_spyre_compiled_lookup_returns_fresh_layout(spyre_device, num_tokens):
    """A compiled embedding lookup returns the layout of a fresh tensor of its shape.

    Decoder blocks compile on fresh tensors at warmup and guard on input layout, so
    layer 0 shares their graph only if the TP=1 lookup matches it.

    Was strict-xfail until torch-spyre#6539: a multi-core compile padded the gather
    output's entry dim to the index stick multiple (device_size [2, 32, 64] for 4 rows
    where a fresh tensor has [2, 4, 64]), which SpyreVocabParallelEmbedding worked
    around with a TP=1 multiply by a ones row.
    """
    from torch_spyre._C import get_spyre_tensor_layout
    from torch_spyre._inductor import config

    if config.sencores == 1:
        pytest.skip("a single-core compile never pads the gather output")
    table = torch.randn(1024, 128, dtype=torch.float16, device=spyre_device)
    ids = torch.randint(0, 1024, (num_tokens,), dtype=torch.int64)
    out = torch.compile(lambda t, i: F.embedding(i, t), dynamic=False)(table, ids.to(spyre_device))
    fresh = torch.zeros(num_tokens, 128, dtype=torch.float16).to(spyre_device)
    torch.testing.assert_close(out.cpu(), table.cpu()[ids], atol=0, rtol=0)
    assert get_spyre_tensor_layout(out) == get_spyre_tensor_layout(fresh)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "SpyreMeanPool copies packed activations once and sums in float32 on the host. "
        "This probe still uses index_add_ with repeated ids and is expected to fail "
        "(torch-spyre#3507). When it XPASS-es, MEAN can segment-sum on device."
    ),
)
def test_spyre_index_add_for_mean_pooling(spyre_device):
    """index_add_ with many tokens per sequence (upstream MeanPool shape).

    SpyreMeanPool does not use this path; it copies the packed tensor once.
    """
    num_tokens, hidden, num_seqs = 12, 64, 3
    values = torch.randn(num_tokens, hidden, dtype=torch.float16, device=spyre_device)
    # Three sequences of lengths 4, 3, 5 (ragged → flat with segment ids).
    segment_ids = torch.tensor(
        [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2],
        dtype=torch.int64,
        device=spyre_device,
    )
    out = torch.zeros(num_seqs, hidden, dtype=torch.float16, device=spyre_device)
    out.index_add_(0, segment_ids, values)

    expected = torch.zeros(num_seqs, hidden, dtype=torch.float16)
    expected.index_add_(0, segment_ids.cpu(), values.cpu())
    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)


def test_spyre_fancy_index_tensor(spyre_device):
    """Row gather via advanced indexing ``hs[idx]`` (aten::index.Tensor).

    Upstream CLSPool / logits selection use this form. torch-spyre#5978 runs it
    eagerly for a single 1-D int32/int64 index on dim 0; other index forms still
    raise. Probe uses a flat [T, H] activation and 1-D int64 row indices.
    """
    hidden_states = torch.randn(32, 128, dtype=torch.float16, device=spyre_device)
    # CLS-style first-token indices for a few sequences (not a simple arange).
    row_indices = torch.tensor([0, 7, 15, 24], dtype=torch.int64, device=spyre_device)
    out = hidden_states[row_indices]
    expected = hidden_states.cpu()[row_indices.cpu()]
    torch.testing.assert_close(out.cpu(), expected, atol=1e-3, rtol=1e-3)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Boolean-mask index_put_ (aten::_index_put_impl_) has no Spyre kernel at "
        "all -- a hard NotImplementedError, not a CPU FallbackWarning. "
        "spyre_inference.custom_ops.multimodal_embeddings works around this by "
        "monkeypatching vllm's _merge_multimodal_embeddings to scatter on CPU and "
        "torch.where the result back in. When this probe passes, revisit that "
        "workaround."
    ),
)
def test_spyre_bool_mask_index_put(spyre_device):
    """Boolean-mask scatter ``t[mask] = values`` (aten::_index_put_impl_).

    Mirrors vllm.model_executor.models.utils._merge_multimodal_embeddings'
    ``inputs_embeds[is_multimodal] = mm_embeds_flat``.
    """
    num_tokens, hidden = 8, 64
    t = torch.zeros(num_tokens, hidden, dtype=torch.float16, device=spyre_device)
    mask = torch.tensor(
        [True, False, False, True, True, False, False, True],
        device=spyre_device,
    )
    values = torch.randn(4, hidden, dtype=torch.float16, device=spyre_device)
    t[mask] = values

    expected = torch.zeros(num_tokens, hidden, dtype=torch.float16)
    expected[mask.cpu()] = values.cpu()
    torch.testing.assert_close(t.cpu(), expected, atol=1e-3, rtol=1e-3)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "A scatter along the last (stick) dim does not compile (torch-spyre#4404), and "
        "torch-spyre#3878 keeps topk's indices in fp16, which scatter rejects. With "
        "#4404's fix, a last-dim scatter still writes wrong values (torch-spyre#4403). "
        "spyre_inference.moe._topk_probs masks the logits with keep_by_index instead. "
        "When this probe passes, revisit that workaround."
    ),
)
def test_spyre_topk_scatter_dense_routing(spyre_device):
    """Dense top-k routing weights: topk, then scatter the softmaxed weights back.

    The canonical form of vLLM's ``topk_softmax`` routing, as ``_topk_probs`` wrote it
    before the keep_by_index workaround.
    """
    tokens, experts, top_k = 16, 64, 4
    gen = torch.Generator().manual_seed(0)
    # Distinct logits per row, so the selected set has no fp16 ties.
    ranks = torch.stack([torch.randperm(experts, generator=gen) for _ in range(tokens)])
    logits = (ranks.float() / experts * 4 - 2).to(torch.float16)

    @torch.compile(dynamic=False)
    def fn(logits):
        weights, ids = torch.topk(logits, top_k, dim=-1)
        return torch.zeros_like(logits).scatter(-1, ids, torch.softmax(weights, dim=-1))

    weights, ids = torch.topk(logits.float(), top_k, dim=-1)
    expected = torch.zeros(tokens, experts).scatter(-1, ids, torch.softmax(weights, dim=-1))
    out = fn(logits.to(spyre_device))
    torch.testing.assert_close(out.cpu().float(), expected, atol=2e-3, rtol=2e-3)


# ---------------------------------------------------------------------------
# 4. Indirect tensor access in matmul (attention page gathering)
# ---------------------------------------------------------------------------


def test_spyre_indirect_matmul_tensor_index(spyre_device):
    """Index a dense tensor by a 0-dim device index before matmul.

    Mirrors the paged attention page gather, but with a 0-dim
    index instead of the one-element index the kernel actually passes:
      k_page = k_pages[page_idx].unsqueeze(1).transpose(-2, -1)
      scores = torch.matmul(q, k_page)

    Pages here are head-major, so no permute: only the index form is under test.

    Was xfail(strict=True) for diverging from CPU silently; fixed in the torch-spyre
    f4f0bcc..9f975a3 range. The kernels still pass a one-element index, for unrelated
    reasons still probed by test_spyre_scatter_index_row_of_2d_table (torch-spyre#3851).
    """
    num_kv_heads = 2
    block_size = 64
    head_size = 64
    num_blocks = 4
    query_len = 32

    q = torch.randn(1, num_kv_heads, query_len, head_size, dtype=torch.float16, device=spyre_device)
    k_pages = torch.randn(
        num_blocks,
        num_kv_heads,
        block_size,
        head_size,
        dtype=torch.float16,
        device=spyre_device,
    )
    page_idx = torch.tensor(2, dtype=torch.int32, device=spyre_device)

    @torch.compile(dynamic=False)
    def page_attn(q, k_pages, page_idx):
        k_page = k_pages[page_idx].unsqueeze(1).transpose(-2, -1)
        return torch.matmul(q, k_page)

    scores = page_attn(q, k_pages, page_idx)

    expected = torch.matmul(
        q.cpu(),
        k_pages.cpu()[2].unsqueeze(1).transpose(-2, -1),
    )
    torch.testing.assert_close(scores.cpu(), expected, atol=1e-1, rtol=5e-2)


@pytest.mark.parametrize("mode", ["eager", "compile"])
@pytest.mark.parametrize("head_size", [64, 128])
def test_spyre_indirect_page_gather_one_element_index(spyre_device, head_size, mode):
    """Guard the page gather used by SpyreAttentionImpl.

    The index must be a one-element tensor taken as a row slice of a stick-wide
    table (`table[b, 0:1]`), which is what SpyreAttentionMetadata.page_index_tables
    provides. One nearby index form does NOT work and is deliberately not used: a slice
    of a plain 1-D index tensor, or of a shared table row, which fails to compile rather
    than returning wrong values. (A 0-dim scalar index works too now, but is not used --
    see test_spyre_indirect_matmul_tensor_index.)

    index_select works in both modes, so it guards the shape of the gather here.
    The subscript form the kernel uses when compiled is covered by
    test_spyre_indirect_page_gather_subscript_needs_compile.
    """
    num_kv_heads, block_size, num_blocks, query_len = 8, 64, 16, 32
    int32_elems_per_stick = 32
    page = 5

    q = torch.randn(num_kv_heads, 1, query_len, head_size, dtype=torch.float16, device=spyre_device)
    k_pages_cpu = torch.randn(num_blocks, block_size, num_kv_heads, head_size, dtype=torch.float16)
    k_pages = k_pages_cpu.to(spyre_device)

    table_cpu = torch.zeros(num_blocks, int32_elems_per_stick, dtype=torch.int32)
    table_cpu[0, 0] = page
    table = table_cpu.to(spyre_device)

    def page_attn(q, k_pages, table):
        k_page = k_pages.index_select(0, table[0, 0:1]).squeeze(0).permute(1, 0, 2).unsqueeze(1)
        return torch.matmul(q, k_page.transpose(-2, -1))

    if mode == "compile":
        page_attn = torch.compile(page_attn, dynamic=False)

    scores = page_attn(q, k_pages, table)
    expected = torch.matmul(
        q.cpu(), k_pages_cpu[page].permute(1, 0, 2).unsqueeze(1).transpose(-2, -1)
    )
    torch.testing.assert_close(scores.cpu(), expected, atol=1e-1, rtol=5e-2)


@pytest.mark.parametrize("mode", ["compile", "eager"])
def test_spyre_indirect_page_gather_subscript_needs_compile(spyre_device, mode):
    """`k_pages[idx]` for the page gather with a one-element int32 index.

    Was strict-xfail in eager: aten.index upcast the int32 index to int64 and failed.
    torch-spyre#5978 runs a 1-D integer row index eagerly, so both modes work now. The
    paged attention kernels subscript with a 2-D index instead; see the probe below.
    """
    num_kv_heads, block_size, head_size, num_blocks, query_len = 8, 64, 128, 16, 32
    int32_elems_per_stick = 32
    page = 5

    q = torch.randn(num_kv_heads, 1, query_len, head_size, dtype=torch.float16, device=spyre_device)
    k_pages_cpu = torch.randn(num_blocks, block_size, num_kv_heads, head_size, dtype=torch.float16)
    k_pages = k_pages_cpu.to(spyre_device)

    table_cpu = torch.zeros(num_blocks, int32_elems_per_stick, dtype=torch.int32)
    table_cpu[0, 0] = page
    table = table_cpu.to(spyre_device)

    def page_attn(q, k_pages, table):
        k_page = k_pages[table[0, 0:1]].squeeze(0).permute(1, 0, 2).unsqueeze(1)
        return torch.matmul(q, k_page.transpose(-2, -1))

    if mode == "compile":
        page_attn = torch.compile(page_attn, dynamic=False)

    scores = page_attn(q, k_pages, table)
    expected = torch.matmul(
        q.cpu(), k_pages_cpu[page].permute(1, 0, 2).unsqueeze(1).transpose(-2, -1)
    )
    torch.testing.assert_close(scores.cpu(), expected, atol=1e-1, rtol=5e-2)


@pytest.mark.parametrize(
    "mode",
    [
        "compile",
        pytest.param(
            "eager",
            marks=pytest.mark.xfail(
                strict=True,
                raises=NotImplementedError,
                reason=(
                    "torch-spyre#4334: eager aten::index takes only a single 1-D index on "
                    "dim 0; the compiled path lowers the 2-D one."
                ),
            ),
        ),
    ],
)
def test_spyre_indirect_page_gather_2d_index(spyre_device, mode):
    """`k_pages[kv_rows]` with a [KV, 1] int32 index, the 2-D form of batched decode's
    [entries, 1] page gather.

    This is why SpyreAttentionImpl compiles attention on Spyre even under --enforce-eager.
    When the eager case XPASSes, attention can honor --enforce-eager on Spyre.
    """
    num_kv_heads, block_size, head_size, num_pages = 8, 64, 128, 16
    page = 5

    k_pages_cpu, k_pages = _stacked_index_pages(
        num_pages, num_kv_heads, block_size, head_size, spyre_device
    )
    kv_rows_cpu = (page * num_kv_heads + torch.arange(num_kv_heads, dtype=torch.int32)).reshape(
        num_kv_heads, 1
    )
    kv_rows = kv_rows_cpu.to(spyre_device)

    def gather(k_pages, kv_rows):
        return k_pages[kv_rows].reshape(num_kv_heads, block_size, head_size)

    if mode == "compile":
        gather = torch.compile(gather, dynamic=False)

    expected = k_pages_cpu[kv_rows_cpu.to(torch.int64)].reshape(num_kv_heads, block_size, head_size)
    torch.testing.assert_close(gather(k_pages, kv_rows).cpu(), expected, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# 5. Symbolic-offset in-place write
# ---------------------------------------------------------------------------


# The per-token KV-cache write in SpyreAttentionImpl is a narrow().copy_() into a
# page at a slot offset. Eager narrow().copy_() at a constant offset works
# on-device ("eager" mode); only *compiling* it with a data-dependent (SymInt)
# offset fails to lower ("compile" mode, xfail). That is why the loop stays eager
# and copies slot offsets to host int constants rather than indexing pages
# on-device.


@pytest.mark.parametrize(
    "mode",
    [
        "eager",
        pytest.param(
            "compile",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "Compiled narrow().copy_() at a data-dependent (SymInt) offset "
                    "fails to lower ('shape error in scatter op, can not broadcast "
                    "[.,1,.] to [.,u,.]') — torch-spyre#3508. Only compilation is "
                    "blocked; the eager path works, so slot_mapping is copied to "
                    "host int constants before KV writes."
                ),
            ),
        ),
    ],
)
def test_spyre_narrow_copy_row_write(spyre_device, mode):
    """Per-token narrow().copy_() row write (KV-cache reshape_and_cache loop).

    Eager works at a constant offset; compiling with a symbolic offset does not.
    """
    page = torch.zeros(2, 256, 64, dtype=torch.float16, device=spyre_device)
    tok = torch.randn(2, 1, 64, dtype=torch.float16, device=spyre_device)

    if mode == "eager":
        page.narrow(1, 37, 1).copy_(tok)
    else:
        offset = torch.tensor(37, device=spyre_device)

        @torch.compile(dynamic=False)
        def write(page, tok, off):
            # capture_scalar_outputs keeps off.item() an unbacked SymInt, so the
            # narrow start is genuinely symbolic in the graph (not a constant).
            page.narrow(1, off.item(), 1).copy_(tok)
            return page

        with torch._dynamo.config.patch(capture_scalar_outputs=True):
            write(page, tok, offset)

    expected = torch.zeros(2, 256, 64, dtype=torch.float16)
    expected[:, 37, :] = tok.cpu()[:, 0, :]
    torch.testing.assert_close(page.cpu(), expected, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# 6. In-place mul on non-contiguous tensor (LogitsProcessor)
# ---------------------------------------------------------------------------


def test_spyre_inplace_mul_noncontiguous(spyre_device):
    """In-place mul on a transposed/logit-shaped non-contiguous Spyre tensor."""
    logits = torch.randn(32, 32000, dtype=torch.float16, device=spyre_device).t()[:32]
    assert not logits.is_contiguous()
    expected = logits.cpu().clone() * (1.0 / 6.0)
    logits *= 1.0 / 6.0
    torch.testing.assert_close(logits.cpu(), expected, atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# 7. Attention-result reshape + on-device scatter into output (issue #400)
# ---------------------------------------------------------------------------
#
# These probes guard the on-device path in
# SpyreAttentionImpl._online_softmax_attention: the attention kernel returns
# [num_kv_heads, num_queries_per_kv, aligned_q, D] and must become
# [query_len, num_heads, D] written into the caller's output buffer. The
# head-axis transpose+contiguous and the per-seq scatter both run on-device;
# these probes catch a regression if a torch-spyre bump breaks either.


@pytest.mark.parametrize(
    ("head_size", "query_len", "aligned_q"),
    [
        (128, 1, 32),  # single-token decode, Granite 3.3 head_size
        (128, 17, 32),  # prefill chunk shorter than the aligned length
        (64, 8, 32),  # stick-boundary head_size
    ],
)
def test_spyre_attn_result_reshape_head_transpose(spyre_device, head_size, query_len, aligned_q):
    """Head-axis transpose+contiguous+slice of the attention result on device.

    Guards the on-device reshape in SpyreAttentionImpl._online_softmax_attention.

    Mirrors spyre_attn.py:1035-1038:
      [num_kv_heads, num_queries_per_kv, aligned_q, D]
        -> reshape [1, num_heads, aligned_q, D]
        -> transpose(1, 2).contiguous()
        -> [0, :query_len]  == [query_len, num_heads, D]
    """
    num_kv_heads, num_queries_per_kv = 8, 4
    num_heads = num_kv_heads * num_queries_per_kv
    result = torch.randn(
        num_kv_heads,
        num_queries_per_kv,
        aligned_q,
        head_size,
        dtype=torch.float16,
        device=spyre_device,
    )

    def reshape(r):
        r = r.reshape(1, num_heads, aligned_q, head_size)
        r = r.transpose(1, 2).contiguous()
        return r[0, :query_len, :, :]

    out = reshape(result)
    expected = reshape(result.cpu())
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


def test_spyre_ondevice_scatter_into_output_at_offset(spyre_device):
    """Device->device slice-assign into output rows at a non-zero constant offset.

    q_start is a Python int per trace (spyre_attn.py:938), so the offset is a
    concrete constant. Guards the on-device scatter in
    SpyreAttentionImpl._online_softmax_attention (a non-zero dim-0 offset can
    silently write to row 0 if a torch-spyre bump regresses it)."""
    num_tokens, num_heads, head_size = 48, 32, 128
    q_start, query_len = 16, 17
    output = torch.zeros(num_tokens, num_heads, head_size, dtype=torch.float16, device=spyre_device)
    src = torch.randn(query_len, num_heads, head_size, dtype=torch.float16, device=spyre_device)

    output[q_start : q_start + query_len] = src

    expected = torch.zeros(num_tokens, num_heads, head_size, dtype=torch.float16)
    expected[q_start : q_start + query_len] = src.cpu()
    torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("source", ["clone", "view"])
def test_spyre_scatter_from_prefix_view_source(spyre_device, source):
    """Slice-assign whose source is a prefix view of a longer tensor.

    The attention kernel returns aligned_max_query_len rows and the write-back
    slices off the padding, so for any sequence shorter than the batch maximum
    the source is a prefix view rather than an exact-size tensor. Shapes mirror
    the batch that first exposed this: a 64-token sequence followed by a
    32-token one, so the short write starts at row 32 and the overrun runs to
    row 96 (q_start + aligned_q) instead of stopping at row 64.

    A single prefix-view slice write in a fresh process is always correct; the
    overrun only shows up once one at a *different* view length has already
    run. The warm-up below arms it, so the verdict does not depend on which
    other tests happened to run first in this process.

    Both sources land correctly as of torch-spyre#3826; before that the ``view``
    case overran, which forced a ``.clone()`` in the write-back.
    """
    num_heads, head_size = 32, 128
    aligned_q, query_len, q_start = 64, 32, 32
    num_tokens = 96

    warm_dst = torch.zeros(
        num_tokens, num_heads, head_size, dtype=torch.float16, device=spyre_device
    )
    warm_src = torch.randn(
        aligned_q, num_heads, head_size, dtype=torch.float16, device=spyre_device
    )
    warm_dst[q_start : q_start + 16] = warm_src[:16]

    output = torch.zeros(num_tokens, num_heads, head_size, dtype=torch.float16, device=spyre_device)
    result = torch.randn(aligned_q, num_heads, head_size, dtype=torch.float16, device=spyre_device)

    src = result[:query_len]
    if source == "clone":
        src = src.clone()
    output[q_start : q_start + query_len] = src

    expected = torch.zeros(num_tokens, num_heads, head_size, dtype=torch.float16)
    expected[q_start : q_start + query_len] = result.cpu()[:query_len]
    torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# 8. storage_offset on compiled-graph inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.int32])
def test_spyre_compile_input_honors_storage_offset(spyre_device, dtype):
    """A compiled kernel must read a device input from its own storage offset.

    These views are is_contiguous(), so .contiguous() is a no-op; only a real copy works.
    Every offset here is a whole number of sticks, so a pass does not speak for a
    row-misaligned view. For int32 this covers an elementwise read only, not an index
    (test_spyre_scatter_index_row_of_2d_table).
    """
    rows, width = 4, 64
    base_cpu = torch.stack([torch.full((rows, width), float(s)) for s in range(3)]).to(dtype)
    base = base_cpu.to(spyre_device)

    @torch.compile(dynamic=False)
    def fn(x):
        return x + x

    for s in range(3):
        view = base[s]
        assert view.is_contiguous() and view.storage_offset() == s * rows * width
        torch.testing.assert_close(fn(view).cpu(), (base_cpu[s] + base_cpu[s]), atol=0, rtol=0)


# ---------------------------------------------------------------------------
# 8b. storage_offset: the float16 view shapes the workarounds carry
# ---------------------------------------------------------------------------

# float16 elements in a 128-byte stick, i.e. get_elem_in_stick(torch.float16).
_FP16_ELEMS_PER_STICK = 64


def _fn_doubling():
    @torch.compile(dynamic=False)
    def fn(x):
        return x + x

    return fn


def test_spyre_compile_input_honors_row_offset_off_stick(spyre_device):
    """A row view whose width is not a whole number of sticks.

    test_spyre_compile_input_honors_storage_offset slices rows that are a whole number of
    sticks wide, so its offsets are stick multiples. ``_rows_are_stick_addressable`` in the MoE
    gates the per-token row clones on the same property, so an off-stick row stride is the case
    that decides whether the gate can go.
    """
    rows, width = 2, 40
    assert (rows * width) % _FP16_ELEMS_PER_STICK != 0, "row stride must not be a stick multiple"
    base_cpu = torch.stack([torch.full((rows, width), float(s)) for s in range(3)]).to(
        torch.float16
    )
    base = base_cpu.to(spyre_device)
    fn = _fn_doubling()

    for s in range(3):
        view = base[s]
        assert view.is_contiguous() and view.storage_offset() == s * rows * width
        torch.testing.assert_close(fn(view).cpu(), base_cpu[s] + base_cpu[s], atol=0, rtol=0)


@pytest.mark.parametrize(
    "start",
    [
        _FP16_ELEMS_PER_STICK,
        pytest.param(
            _FP16_ELEMS_PER_STICK // 2,
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "An innermost offset short of a whole stick has no lowering: the view "
                    "reaches the op as h_coords=[d0, d1 + 32] and it raises 'no mechanism to "
                    "resolve stick incompatibility'. A compile error, not the silent offset-0 "
                    "read of torch-spyre#3770."
                ),
            ),
        ),
    ],
)
def test_spyre_compile_input_honors_last_dim_window(spyre_device, start):
    """A last-dim window, which leaves stride(0) at the full row width.

    The shape the attention mask tiles carry: ``mask[row, :, b * block : (b + 1) * block]``
    is not contiguous, so ``.contiguous()`` is not a no-op on it and the clone it forces is a
    real copy. Non-contiguity is not what decides it -- the stick-aligned start works; only
    the offset within the stick does.
    """
    rows, window = 4, _FP16_ELEMS_PER_STICK
    blocks = 3
    base_cpu = torch.cat([torch.full((rows, window), float(b)) for b in range(blocks)], dim=1).to(
        torch.float16
    )
    base = base_cpu.to(spyre_device)
    fn = _fn_doubling()

    view, view_cpu = base[:, start : start + window], base_cpu[:, start : start + window]
    assert not view.is_contiguous() and view.storage_offset() == start
    torch.testing.assert_close(fn(view).cpu(), view_cpu + view_cpu, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# 8c. storage_offset is a graph guard, so a varying one is a recompile axis
# ---------------------------------------------------------------------------


def test_spyre_compile_input_offset_specialises_the_graph(spyre_device):
    """One compiled variant per distinct storage_offset.

    torch-spyre#4449 fixed the silent offset-0 read of torch-spyre#3770 with a Dynamo
    guard on the offset (``_monkey_patch.py``), not a runtime read, so a caller whose
    offset varies recompiles. This is what keeps the paged-attention query rows gathered.
    """
    rows, width = 4, 64
    base = torch.stack([torch.full((rows, width), float(s)) for s in range(3)])
    base = base.to(torch.float16).to(spyre_device)

    @torch.compile(dynamic=False)
    def fn(x):
        return x + x

    code = fn._torchdynamo_orig_callable.__code__  # ty: ignore[unresolved-attribute]
    for s in range(3):
        fn(base[s])
    entries = torch._dynamo.eval_frame._debug_get_cache_entry_list(code)
    assert len(entries) == 3, (
        f"expected one compiled variant per storage offset, got {len(entries)}; if this "
        "is now 1, torch-spyre reads the offset at runtime and a slice is free to "
        "replace a gather"
    )


# ---------------------------------------------------------------------------
# 8d. Slicing a stacked input INSIDE the graph, the other way to avoid offsets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("query_len", [1, 64])
def test_spyre_in_graph_slice_of_stacked_fp16_input(spyre_device, query_len):
    """One stacked mask sliced per block in-graph, the form the mask mirror uses.

    No offset reaches a guard, unlike a sliced graph input.
    """
    blocks, block_size = 8, 128
    stack_cpu = torch.stack(
        [torch.full((query_len, block_size), float(b)) for b in range(blocks)]
    ).to(torch.float16)
    stack = stack_cpu.to(spyre_device)

    @torch.compile(dynamic=False)
    def fn(s):
        acc = s[0] * 2.0
        for i in range(1, blocks):
            acc = acc + s[i] * 2.0
        return acc

    expected = sum(stack_cpu[b] * 2.0 for b in range(blocks))
    torch.testing.assert_close(fn(stack).cpu(), expected, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# 8e. The transfer collapses a host view's offset, which is what 8d relies on
# ---------------------------------------------------------------------------


def test_spyre_transfer_lands_a_host_view_at_offset_zero(spyre_device):
    """A nonzero-offset host view arrives on device contiguous at offset 0.

    The mask mirror hands over exactly this: the width-1 builder path assigns a row of
    a per-group tensor, so the host stack starts mid-storage. If the transfer preserved
    that offset, every consumer that narrows dim 0 in-graph (8d, and a tiled page walk)
    would instead be slicing a graph input at a varying offset -- one compiled variant
    per sequence at best (8c), wrong rows for int32 at worst (8).
    """
    rows, blocks, block_size = 4, 8, 128
    # Bounded like `_stacked_index_pages`: the compare is exact, so a value and its double
    # both have to be representable in fp16. Still unique per (row, block) and varying
    # inside a tile, so a misread row, block or element each show up.
    base = (
        torch.arange(rows).reshape(rows, 1, 1, 1) * 32
        + torch.arange(blocks).reshape(1, blocks, 1, 1) * 4
        + torch.arange(block_size).reshape(1, 1, 1, block_size) % 4
    ).to(torch.float16)

    @torch.compile(dynamic=False)
    def fn(s, i):
        return s[i] * 2.0

    for row in range(1, rows):
        view = base[row][: blocks - 3]
        assert view.is_contiguous() and view.storage_offset() > 0
        stack = view.to(spyre_device)
        assert stack.is_contiguous() and stack.storage_offset() == 0
        for i in (0, blocks - 4):
            torch.testing.assert_close(fn(stack, i).cpu(), view[i] * 2.0, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("query_len", [1, 64])
def test_spyre_for_each_tile_consumes_transferred_mask_stack(spyre_device, dtype, query_len):
    """The tiled attention mask layout survives transfer, broadcast, and reduction."""
    from torch_spyre._inductor.wsr import for_each_tile

    rows, blocks, kv_heads, qpk, block_size = 3, 4, 2, 2, 128
    base = torch.zeros(rows, blocks, query_len, block_size, dtype=dtype)
    for b in range(blocks):
        base[:, b] = b / 8
    host_view = base[1]
    assert host_view.storage_offset() > 0
    stack = host_view.to(spyre_device)
    assert stack.storage_offset() == 0

    @torch.compile(dynamic=False, fullgraph=True)
    def fn(mask_stack):
        scores = mask_stack.new_zeros(kv_heads, qpk, query_len, block_size)
        init = mask_stack.new_zeros(kv_heads, qpk, query_len)

        def body(total, operands):
            (mask_tile,) = operands
            probs = torch.exp(scores + mask_tile[0])
            return total + probs.sum(dim=-1), None

        total, _ = for_each_tile(
            body,
            (mask_stack,),
            dims=(0,),
            tile_size=1,
            init=init,
        )
        return total

    expected = sum(
        torch.exp(host_view[b]).sum(dim=-1).expand(kv_heads, qpk, query_len) for b in range(blocks)
    )
    torch.testing.assert_close(fn(stack).cpu(), expected, atol=0.02, rtol=0.02)


def _stacked_index_pages(blocks, entries, block_size, head_size, spyre_device):
    pages_cpu = (torch.arange(blocks * entries * block_size * head_size) % 97).reshape(
        blocks * entries, block_size, head_size
    )
    pages_cpu = pages_cpu.to(torch.float16)
    return pages_cpu, pages_cpu.to(spyre_device)


def test_spyre_in_graph_slice_of_stacked_page_index(spyre_device):
    """One stacked [num_blocks, 1] int32 table, sliced in-graph, feeding index_select.

    An index that is a row of a 2-D table argument loses all but its first stick
    (test_spyre_scatter_index_row_of_2d_table); an in-graph slice of a
    stacked table is a different mechanism and holds at this shape, which is what
    ``page_attn_prefill`` reads.
    """
    blocks, block_size, head_size = 4, 64, 64
    pages_cpu, pages = _stacked_index_pages(blocks, 1, block_size, head_size, spyre_device)
    table_cpu = torch.arange(blocks, dtype=torch.int32).reshape(blocks, 1)
    table = table_cpu.to(spyre_device)

    @torch.compile(dynamic=False)
    def fn(p, t):
        acc = p.index_select(0, t[0])
        for i in range(1, blocks):
            acc = acc + p.index_select(0, t[i])
        return acc

    expected = sum(pages_cpu.index_select(0, table_cpu[b].to(torch.int64)) for b in range(blocks))
    torch.testing.assert_close(fn(pages, table).cpu(), expected, atol=0, rtol=0)


@pytest.mark.skip(
    reason="faults the card after a large matmul earlier in the process (torch-spyre#6957)"
)
@pytest.mark.xfail(
    strict=True,
    reason=(
        "An in-graph row slice of a stacked [num_blocks, KV, 1] int32 table gathers the "
        "wrong rows -- silently, with no compile error. The [num_blocks, 1] form above "
        "works, so the head-major kv_index_tables cannot be collapsed into one transfer "
        "the way its page indices can."
    ),
)
def test_spyre_in_graph_slice_of_stacked_kv_row_index(spyre_device):
    """The same idea at a [KV, 1] entry shape, the 2-D form batched decode gathers with.

    A 2-D entry cannot go through index_select, hence the subscript.
    """
    blocks, kv, block_size, head_size = 4, 8, 64, 64
    pages_cpu, pages = _stacked_index_pages(blocks, kv, block_size, head_size, spyre_device)
    rows = torch.arange(kv, dtype=torch.int32).reshape(kv, 1)
    table_cpu = torch.stack([b * kv + rows for b in range(blocks)])
    table = table_cpu.to(spyre_device)

    @torch.compile(dynamic=False)
    def fn(p, t):
        acc = p[t[0]].reshape(kv, block_size, head_size)
        for i in range(1, blocks):
            acc = acc + p[t[i]].reshape(kv, block_size, head_size)
        return acc

    expected = sum(
        pages_cpu[table_cpu[b].to(torch.int64)].reshape(kv, block_size, head_size)
        for b in range(blocks)
    )
    torch.testing.assert_close(fn(pages, table).cpu(), expected, atol=0, rtol=0)


@pytest.mark.skip(
    reason="faults the card after a large matmul earlier in the process (torch-spyre#6957)"
)
@pytest.mark.xfail(
    strict=True,
    reason=(
        "torch-spyre#3851: an index that is a row of a 2-D table is followed for its first "
        "int32 stick only; the entries past it are dropped, silently. Offset 0 fails too."
    ),
)
def test_spyre_scatter_index_row_of_2d_table(spyre_device):
    """index_copy_ with row 0 of a [2, 64] table, the form a [KV, T] head-major write index takes.

    When this XPASS-es, SpyreAttentionImpl.kv_write_index can upload one [KV, T]
    tensor and hand the store its rows, instead of one allocation and H2D copy per KV head.
    """
    rows, entries, width = 128, 64, 128
    table_cpu = torch.stack([torch.arange(entries) * 2, torch.arange(entries) * 2 + 1])
    table = table_cpu.to(spyre_device)
    source_cpu = (1 + torch.arange(entries, dtype=torch.float16)).unsqueeze(1).expand(-1, width)
    source = source_cpu.contiguous().to(spyre_device)
    out = torch.zeros(rows, width, dtype=torch.float16).to(spyre_device)

    @torch.compile(dynamic=False)
    def fn(o, i, s):
        o.index_copy_(0, i, s)

    index = table[0]
    assert index.storage_offset() == 0
    fn(out, index, source)
    expected = torch.zeros(rows, width, dtype=torch.float16).index_copy_(
        0, table_cpu[0], source_cpu
    )
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# 9. Slot-major KV cache: the indirect scatter write
# ---------------------------------------------------------------------------


def _slot_major_cache(num_slots, num_kv_heads, head_size, spyre_device):
    return torch.zeros(num_slots, num_kv_heads, head_size, dtype=torch.float16, device=spyre_device)


def test_spyre_slot_major_scatter_hits_exact_slots(spyre_device):
    """The reshape_and_cache scatter hits exactly slot_mapping.

    Was strict-xfail on torch-spyre#3705: index_copy_ on the default device
    layout silently wrote the wrong rows, which forced a host-allocated cache
    under a pinned slot-outermost layout.
    """
    num_blocks, block_size, num_kv_heads, head_size = 8, 64, 8, 128
    num_slots = num_blocks * block_size

    # Spanning pages and out of order, as a real slot_mapping can be.
    slots = torch.tensor([5, 70, 71, 300, 200, 201, 202, 511], dtype=torch.int32)
    kv_cpu = torch.randn(slots.numel(), num_kv_heads, head_size, dtype=torch.float16)

    def scatter(pages, index, src):
        pages.index_copy_(0, index, src)

    pages = _slot_major_cache(num_slots, num_kv_heads, head_size, spyre_device)
    torch.compile(scatter, dynamic=False)(pages, slots.to(spyre_device), kv_cpu.to(spyre_device))

    expected = torch.zeros(num_slots, num_kv_heads, head_size, dtype=torch.float16)
    expected[slots.long()] = kv_cpu
    got = pages.cpu()

    written = got.ne(0).any(-1).any(-1).nonzero().flatten().tolist()
    assert written == sorted(slots.tolist()), f"scatter hit the wrong rows: {written}"
    torch.testing.assert_close(got, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "mode",
    [
        "compile",
        pytest.param(
            "eager",
            marks=pytest.mark.xfail(
                strict=True,
                raises=RuntimeError,
                reason=(
                    "Eager index_copy_ rejects an int32 index ('Expected a long tensor "
                    "for index'), and the index uploaded to Spyre is int32. This is why "
                    "SpyreAttentionImpl compiles the write kernel and the grouped decode "
                    "store unconditionally."
                ),
            ),
        ),
    ],
)
def test_spyre_slot_major_scatter_needs_compile(spyre_device, mode):
    """The write kernel must be compiled: eager rejects the int32 index Spyre carries."""
    from torch_spyre.ops.fallbacks import FallbackWarning

    num_slots, num_kv_heads, head_size = 512, 8, 128
    slots = torch.arange(64, 96, dtype=torch.int32)
    kv_cpu = torch.randn(slots.numel(), num_kv_heads, head_size, dtype=torch.float16)

    def scatter(pages, index, src):
        pages.index_copy_(0, index, src)

    if mode == "compile":
        scatter = torch.compile(scatter, dynamic=False)

    pages = _slot_major_cache(num_slots, num_kv_heads, head_size, spyre_device)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FallbackWarning)
        scatter(pages, slots.to(spyre_device), kv_cpu.to(spyre_device))

    assert pages.device.type == "spyre", "scatter left the device"
    expected = torch.zeros(num_slots, num_kv_heads, head_size, dtype=torch.float16)
    expected[slots.long()] = kv_cpu
    torch.testing.assert_close(pages.cpu(), expected, atol=1e-2, rtol=1e-2)


def test_spyre_slot_major_scatter_strided_source(spyre_device):
    """The compiled scatter takes k/v straight from the fused-QKV split; a
    regression here lands wrong data rather than raising."""
    num_tokens, num_heads, num_kv_heads, head_size = 8, 32, 8, 128
    q_size, kv_size = num_heads * head_size, num_kv_heads * head_size
    num_slots = 512
    slots = torch.tensor([5, 70, 71, 300, 200, 201, 202, 511], dtype=torch.int32)

    qkv_cpu = torch.randn(num_tokens, q_size + 2 * kv_size, dtype=torch.float16)

    def kv_views(t):
        _, k, v = t.split([q_size, kv_size, kv_size], dim=-1)
        return (
            k.view(num_tokens, num_kv_heads, head_size),
            v.view(num_tokens, num_kv_heads, head_size),
        )

    pages = _slot_major_cache(num_slots, num_kv_heads, head_size, spyre_device)
    k_dev, _ = kv_views(qkv_cpu.to(spyre_device))
    assert not k_dev.is_contiguous() and k_dev.storage_offset() > 0

    def scatter(pages, index, src):
        pages.index_copy_(0, index, src)

    torch.compile(scatter, dynamic=False)(pages, slots.to(spyre_device), k_dev)

    k_ref, _ = kv_views(qkv_cpu)
    expected = torch.zeros(num_slots, num_kv_heads, head_size, dtype=torch.float16)
    expected[slots.long()] = k_ref
    got = pages.cpu()
    written = got.ne(0).any(-1).any(-1).nonzero().flatten().tolist()
    assert written == sorted(slots.tolist()), f"scatter hit the wrong rows: {written}"
    torch.testing.assert_close(got, expected, atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 9. Scalar pow
# ---------------------------------------------------------------------------
#
# torch-spyre#4479 decomposes pow.Tensor_Scalar into a mul chain, so exponent 3
# is exact. Dispatch is on the exponent's value, and gelu_new passes the float.


@pytest.mark.parametrize("exponent", [3, 3.0])
def test_spyre_scalar_pow_cube(spyre_device, exponent):
    """torch.pow with exponent 3 on a device-produced tensor."""
    # x has to come from an on-device op: a host-copied tensor of unaligned width
    # is re-tiled and the comparison stops being meaningful.
    a = torch.randn(8, 256, dtype=torch.float16, device=spyre_device)
    b = torch.randn(256, 3072, dtype=torch.float16, device=spyre_device) / 32
    x = a @ b

    expected = x.cpu().float() ** 3
    torch.testing.assert_close(torch.pow(x, exponent).cpu().float(), expected, atol=1e-1, rtol=5e-2)


# ---------------------------------------------------------------------------
# 10. FP32 reduce then D2H (MEAN destagger)
# ---------------------------------------------------------------------------
#
# Device fp32 is staggered inside sticks (torch-spyre#2971). A reduction over a
# non-stick dim keeps that element arrangement in its output (torch-spyre#5598), and
# the copy to host restores it (torch-spyre#5484), so both reads below match the CPU
# sum. SpyreMeanPool reduces its rectangle lanes on device.


def _fp32_mean_reduction(spyre_device):
    hidden = torch.randn(32, 64, dtype=torch.float16, device=spyre_device)
    acc = hidden.sum(dim=0, dtype=torch.float32)
    ref = hidden.cpu().sum(dim=0, dtype=torch.float32)
    return acc, ref


def _destagger_fp32_to_host(tensor):
    from spyre_inference.custom_ops.utils import convert

    return convert(tensor.to(dtype=torch.float16), "cpu").to(dtype=torch.float32)


def test_spyre_fp32_reduce_d2h_without_destagger(spyre_device):
    """Raw convert of a device fp32 sum.

    Was strict-xfail on torch-spyre#2971: the copy returned the staggered order.
    """
    from spyre_inference.custom_ops.utils import convert

    acc, ref = _fp32_mean_reduction(spyre_device)
    torch.testing.assert_close(convert(acc, "cpu"), ref, atol=1e-3, rtol=1e-3)


def test_spyre_fp32_reduce_d2h_with_destagger(spyre_device):
    """to(fp16) before convert un-staggers a device fp32 sum.

    Was strict-xfail on torch-spyre#5553: the sum was tagged STANDARD, so its fp16 cast
    was tagged staggered and the copy to host permuted it.
    """
    acc, ref = _fp32_mean_reduction(spyre_device)
    torch.testing.assert_close(_destagger_fp32_to_host(acc), ref, atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 11. FP32 linear / batchmatmul (pooling classifier heads)
# ---------------------------------------------------------------------------
#
# torch-spyre SPYRE_FP32_OPS includes add/mul/sum/mean but not batchmatmul
# (torch-spyre#1794). Heads downcast to fp16 (#868); this probe tracks native
# fp32 linear.


_FP32_BMM_REASON = (
    "torch-spyre has FP32 for add/mul/sum/mean (SPYRE_FP32_OPS) but not for "
    "batchmatmul / F.linear (torch-spyre#1794). Classifier heads downcast to "
    "fp16 instead. When this XPASS-es, native fp32 linear is available."
)


@pytest.mark.parametrize("mode", ["eager", "compile"])
@pytest.mark.xfail(strict=True, reason=_FP32_BMM_REASON)
def test_spyre_fp32_linear_for_pooling_heads(spyre_device, mode):
    """FP32 F.linear used by reranker / classifier pooling heads.

    out>=2 so this is not the fp16 out=1 restickify xfail
    (test_spyre_matmul_output_dim_1).
    """
    hidden = torch.randn(4, 64, dtype=torch.float32, device=spyre_device)
    weight = torch.randn(8, 64, dtype=torch.float32, device=spyre_device)
    bias = torch.randn(8, dtype=torch.float32, device=spyre_device)

    def fn(h, w, b):
        return F.linear(h, w, b)

    if mode == "compile":
        fn = torch.compile(fn, dynamic=False, backend="inductor")

    out = fn(hidden, weight, bias)
    expected = F.linear(hidden.cpu(), weight.cpu(), bias.cpu())
    torch.testing.assert_close(out.cpu(), expected, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 12. Short-row matmul scheduling
# ---------------------------------------------------------------------------


# Non-strict: a wall-clock ratio varies by CI host, so an XPASS reports rather than fails.
@pytest.mark.xfail(
    strict=False,
    reason=(
        "A 1-row matmul against a fused gate/up weight is slower than the same weight "
        "against a full 8-row block, so padding the activation out to the 8 PT rows "
        "is faster despite the extra rows. When this XPASSes, re-measure decode and "
        "drop custom_ops/linear.py::SpyrePaddedRowsLinearMethod and the `_PAD_ROWS` "
        "constants it reads. Tracked by torch-spyre#4032."
    ),
)
def test_spyre_one_row_matmul_not_slower_than_full_row_block(spyre_device):
    """A 1-row GEMM should not cost more than the same weight against 8 rows."""
    import time

    from torch_spyre.streams import synchronize

    # granite-3.3-8b's gate_up_proj weight_t -- the shape the workaround targets.
    weight = torch.randn(4096, 25600, dtype=torch.float16, device=spyre_device)
    activations = {
        m: torch.randn(m, 4096, dtype=torch.float16, device=spyre_device) for m in (1, 8)
    }

    def best_of(rows, reps=8):
        best = float("inf")
        for _ in range(reps):
            start = time.perf_counter()
            torch.matmul(activations[rows], weight)
            synchronize()
            best = min(best, time.perf_counter() - start)
        return best

    for rows in (1, 8):  # compile and warm both kernels before timing either
        best_of(rows, reps=3)
    one_row, full_block = best_of(1), best_of(8)

    # Padding stops paying off exactly when 1 row is no slower than the 8 rows it pads to.
    assert one_row <= full_block, (
        f"1 row {one_row * 1e3:.2f} ms vs 8 rows {full_block * 1e3:.2f} ms "
        f"({100 * (one_row / full_block - 1):.0f}% slower)"
    )


# ---------------------------------------------------------------------------
# 13. Eager GemmaRMSNorm
# ---------------------------------------------------------------------------


def test_spyre_eager_gemma_rms_norm(spyre_device):
    """Upstream FP32 GemmaRMSNorm should run without a surrounding compiled graph.

    Was strict-xfail on torch-spyre#2971: the staggered-EA FP32 activation could not
    multiply the STANDARD [hidden] FP32 weight.
    """
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    torch.manual_seed(0)
    x = torch.randn(4, 256, dtype=torch.float16)
    weight = torch.randn(256, dtype=torch.float16)
    norm = GemmaRMSNorm(256, eps=1e-6).to(torch.float16)
    norm.weight.data.copy_(weight)

    x_device = x.to(spyre_device)
    norm.to(spyre_device)

    # Bypass the Spyre OOT wrapper: this probe asks whether torch-spyre can lower
    # the unchanged upstream implementation eagerly, not whether the workaround works.
    actual = GemmaRMSNorm.forward_native(norm, x_device).cpu().float()

    x_fp32 = x.float()
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    expected = (
        x_fp32 * torch.rsqrt(variance + norm.variance_epsilon) * (weight.float() + 1.0)
    ).half()
    torch.testing.assert_close(actual, expected.float(), atol=1e-2, rtol=2e-3)


# ---------------------------------------------------------------------------
# 14. Parameter identity across model.to("spyre")
# ---------------------------------------------------------------------------


def test_spyre_module_to_keeps_parameter_objects(spyre_device):
    """A holder of a parameter (an attention impl's sinks, the MoE quant config's biases)
    must see the device tensor after the move, and a reload's in-place write."""
    model = torch.nn.Module()
    model.sinks = torch.nn.Parameter(torch.arange(8, dtype=torch.float16), requires_grad=False)
    held = model.sinks

    model.to(spyre_device)

    assert model.sinks is held
    new = torch.full((8,), 3.0, dtype=torch.float16)
    model.sinks.data.copy_(new.to(spyre_device))
    torch.testing.assert_close(held.cpu(), new)


# ---------------------------------------------------------------------------
# 15. SDSC reuse in a bundle that scatters
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Reusing one SDSC in a bundle that scatters faults the card (torch-spyre#7169), "
        "and the fp8 KV store does. On XPASS, drop _without_sdsc_reuse in spyre_attn.py."
    ),
)
def test_spyre_fp8_store_with_sdsc_reuse_faults(spyre_device):
    probe = Path(__file__).with_name("fp8_store_probe.py")
    result = subprocess.run(
        [sys.executable, str(probe)], capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]


# ---------------------------------------------------------------------------
# 16. Greedy argmax over the 64-aligned vocab width
# ---------------------------------------------------------------------------


# Non-strict: a wall-clock ratio varies by CI host, so an XPASS reports rather than fails.
@pytest.mark.xfail(
    strict=False,
    reason=(
        "A masked argmax over Granite's 64-aligned vocab width (49,216, 769 sticks) is "
        "slower than over the lm_head's 2,048-aligned width (51,200): torch-spyre splits "
        "a stick dim only by whole sticks, and 769 has no divisor to spread over the "
        "cores. When this XPASSes, re-measure greedy decode and drop "
        "SpyreLogitsProcessor._aligned_head_logits and apply_aligned. Tracked by "
        "torch-spyre#2214."
    ),
)
def test_spyre_greedy_argmax_vocab_width_not_slower_than_aligned_head(spyre_device):
    """The argmax over the 64-aligned width should not cost more than the wider one."""
    import time

    from torch_spyre.streams import synchronize

    def masked_argmax(logits, real_columns):
        return torch.argmax(torch.where(real_columns, logits, float("-inf")), dim=-1)

    argmax = torch.compile(masked_argmax, dynamic=False)
    real = 49155  # granite-3.3-8b's vocab
    inputs = {
        width: (
            torch.randn(8, width, dtype=torch.float16, device=spyre_device),
            (torch.arange(width) < real).reshape(1, -1).to(spyre_device),
        )
        for width in (49216, 51200)
    }

    def best_of(width, reps=8):
        best = float("inf")
        for _ in range(reps):
            start = time.perf_counter()
            argmax(*inputs[width])
            synchronize()
            best = min(best, time.perf_counter() - start)
        return best

    for width in inputs:  # compile and warm both kernels before timing either
        best_of(width, reps=3)
    vocab, aligned = best_of(49216), best_of(51200)

    assert vocab <= aligned, (
        f"49,216 wide {vocab * 1e3:.2f} ms vs 51,200 wide {aligned * 1e3:.2f} ms "
        f"({100 * (vocab / aligned - 1):.0f}% slower)"
    )

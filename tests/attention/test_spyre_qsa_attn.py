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

"""QSA (Qwen4) group selection and the attention under it, against fp32 references of
transformers' ``Qwen4ExpTextQSAIndexer``."""

import gc

import pytest
import torch
from spyre_testing_plugin.attn_helpers import (
    _build_metadata,
    assert_close_outliers,
    random_block_tables,
)
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.v1.kv_cache_interface import AttentionSpec

from spyre_inference.custom_ops.utils import convert, row_outermost_layout
from spyre_inference.v1.attention.ops.layout import INT32_ELEMS_PER_STICK, head_major_kv_layout
from spyre_inference.v1.attention.ops.qsa_mask import qsa_mask_kernel

pytestmark = pytest.mark.attention

# Qwen4-35B-A3B at TP1: 16 Q / 2 KV heads of 256; 4 index heads of 128, 64 of them roped;
# top-512 groups of 4 tokens.
HEADS, KV_HEADS, HEAD = 16, 2, 256
INDEX_HEADS, INDEX_DIM, ROPE_DIM, RATIO, BUDGET = 4, 128, 64, 4, 2048
BLOCK = 128
GROUPS = BLOCK // RATIO
EPS = 1e-6
FLOOR = torch.finfo(torch.float16).min


def _long_context(max_model_len: int = 8192) -> None:
    """Contexts past the budget need buckets past the fixture's 2048-token default."""
    from vllm.config import get_current_vllm_config

    get_current_vllm_config().model_config.max_model_len = max_model_len


@pytest.fixture()
def device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


def _index_rope():
    """The index heads' rotary: neox over the first 64 of 128 dims, on the host."""
    from vllm.model_executor.layers.rotary_embedding import get_rope

    return get_rope(
        INDEX_DIM, max_position=8192, rope_parameters={"rope_theta": 1e7, "rope_dim": ROPE_DIM}
    )


def _group_keys(raw: torch.Tensor, weight: torch.Tensor, rope) -> torch.Tensor:
    """[groups, D] keys of the complete groups of raw [tokens, D], as transformers builds
    them: fp32 mean, GemmaRMSNorm, RoPE at each group's first position."""
    n = raw.shape[0] // RATIO
    pooled = raw[: n * RATIO].float().view(n, RATIO, INDEX_DIM).mean(1)
    normed = pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim=True) + EPS) * (1 + weight)
    cos, sin = rope.cos_sin_cache[torch.arange(n) * RATIO].float().chunk(2, dim=-1)
    x1, x2 = normed[:, : ROPE_DIM // 2], normed[:, ROPE_DIM // 2 : ROPE_DIM]
    rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return torch.cat([rotated, normed[:, ROPE_DIM:]], dim=-1)


def _reference_selection(raw, q, q_pos, weight, rope, topk_groups):
    """``keep [rows, tokens]``, ``scores [rows, groups]`` and the k-th group score per row."""
    keys = _group_keys(raw, weight, rope)
    scores = torch.relu(torch.einsum("rhd,gd->rhg", q.float(), keys)).sum(1)
    keep = torch.zeros(len(q_pos), raw.shape[0], dtype=torch.bool)
    visible = torch.zeros_like(scores, dtype=torch.bool)
    kth = torch.full((len(q_pos), 1), float("-inf"))
    for r, p in enumerate(q_pos.tolist()):
        n = (p + 1) // RATIO
        visible[r, :n] = True
        if n:
            top = scores[r, :n].topk(min(topk_groups, n))
            kth[r] = top.values[-1]
            for g in top.indices.tolist():
                keep[r, g * RATIO : (g + 1) * RATIO] = True
        keep[r, n * RATIO : p + 1] = True
    return keep, scores, visible, kth


def _assert_selection(got_groups, scores, visible, kth, topk_groups):
    """Every decision away from the k-th score is the reference's: the device scores in
    fp16, so groups tied with it within fp16 resolution may swap."""
    assert not (got_groups & ~visible).any(), "kept a group that is not complete and visible"
    tol = 2e-3 * scores.masked_fill(~visible, 0.0).abs().amax(-1, keepdim=True)
    assert not (got_groups & (scores < kth - tol)).any(), "kept a group well below the k-th"
    assert not (~got_groups & visible & (scores > kth + tol)).any(), "dropped one well above it"
    over = got_groups.sum(-1) - visible.sum(-1).clamp(max=topk_groups)
    assert over.abs().max() <= max(2, topk_groups // 100)


@pytest.mark.parametrize(
    ("kv_len", "query_len", "topk_groups"),
    [
        (4096, 64, BUDGET // RATIO),  # prefill past the budget
        (5001, 1, BUDGET // RATIO),  # decode, ragged last page and an open group
        (1500, 64, BUDGET // RATIO),  # below the budget: every complete group is kept
        (1024, 32, 64),
    ],
)
def test_qsa_mask_keeps_the_fp32_top_groups(device, kv_len, query_len, topk_groups):
    """The mask keeps the reference's top groups per query and its open group's visible
    tokens, never a future or padded one, and leaves the base mask where it keeps."""
    torch.manual_seed(0)
    num_blocks = -(-kv_len // BLOCK)
    raw = torch.randn(num_blocks * BLOCK, INDEX_DIM)
    weight = torch.randn(INDEX_DIM) * 0.1
    q = torch.randn(query_len, INDEX_HEADS, INDEX_DIM) * INDEX_DIM**-0.5
    q_pos = kv_len - query_len + torch.arange(query_len)
    rope = _index_rope()
    keep, scores, visible, kth = _reference_selection(raw, q, q_pos, weight, rope, topk_groups)

    # Pages out of order, and page 0 left unused, as vLLM's null block is.
    page_ids = torch.randperm(num_blocks) + 1
    pages = torch.zeros(num_blocks + 1, BLOCK, INDEX_DIM)
    pages[page_ids] = raw.view(num_blocks, BLOCK, INDEX_DIM)
    table = torch.zeros(num_blocks, INT32_ELEMS_PER_STICK, dtype=torch.int32)
    table[:, 0] = page_ids
    lanes = torch.arange(num_blocks * BLOCK)
    base = torch.where(lanes[None] <= q_pos[:, None], 0.0, FLOOR)
    base = base.view(query_len, num_blocks, BLOCK).transpose(0, 1).contiguous().half()
    positions = torch.arange(num_blocks)[:, None] * BLOCK + torch.arange(GROUPS)[None] * RATIO
    pool = torch.zeros(GROUPS, BLOCK)
    pool[lanes[:BLOCK] // RATIO, lanes[:BLOCK]] = 1.0 / RATIO
    rope.to(device)
    q_rows = torch.zeros(query_len + 1, INDEX_HEADS, INDEX_DIM, dtype=torch.float16)
    q_rows[1:] = q

    layout = head_major_kv_layout(num_blocks + 1, BLOCK, INDEX_DIM, torch.float16)
    mask = torch.compile(qsa_mask_kernel, dynamic=False, fullgraph=True)(
        index_q=convert(
            q_rows, device, device_layout=row_outermost_layout(q_rows.shape, torch.float16)
        ),
        query_row_index=convert(torch.arange(1, query_len + 1, dtype=torch.int32), device),
        index_pages=pages.half().to(device, device_layout=layout),
        page_index_table=convert(table, device),
        group_positions=convert(positions, device),
        rope_rows=rope._get_device_rotation_cache(),
        rotate_half=rope._rotate_half,
        k_norm_weight=convert(1.0 + weight, device),
        eps=EPS,
        pool=convert(pool.half(), device),
        expand=convert((pool * RATIO).half(), device),
        mask_stack=convert(base, device),
        num_blocks=num_blocks,
        topk_groups=topk_groups,
        steps=16,
    )
    values = mask.cpu().float().transpose(0, 1).reshape(query_len, -1)[:, :kv_len]
    got = values > FLOOR / 2

    assert not (got & (lanes[None, :kv_len] > q_pos[:, None])).any(), "kept a future token"
    assert (values[got] == 0).all(), "a kept token lost its base mask value"
    tail = lanes[None, :kv_len] >= (q_pos[:, None] + 1) // RATIO * RATIO
    assert (got | ~tail | (lanes[None, :kv_len] > q_pos[:, None])).all(), "dropped the open group"
    n = (q_pos + 1) // RATIO
    got_groups = got[:, : n.max() * RATIO].view(query_len, -1, RATIO).all(-1)
    got_groups = torch.cat(
        [
            got_groups,
            torch.zeros(query_len, scores.shape[1] - got_groups.shape[1], dtype=torch.bool),
        ],
        dim=1,
    )
    _assert_selection(got_groups, scores, visible, kth, topk_groups)


@torch.inference_mode()
def _run_qsa_attention(seq_lens: list[tuple[int, int]], device: torch.device, monkeypatch) -> None:
    """``SpyreQsaAttentionImpl.forward`` through the builder's metadata, against fp32
    attention over the reference selection."""
    from vllm.config import get_current_vllm_config

    from spyre_inference.v1.attention import qsa as qsa_module
    from spyre_inference.v1.attention.indexed import IndexStaging
    from spyre_inference.v1.attention.qsa import (
        SpyreQsaAttentionImpl,
        SpyreQsaConfig,
        SpyreQsaIndexer,
    )

    vllm_config = get_current_vllm_config()
    vllm_config.model_config.dtype = torch.float16
    _long_context()
    torch.set_default_device("cpu")
    torch.manual_seed(0)
    query_lens, kv_lens = [s[0] for s in seq_lens], [s[1] for s in seq_lens]
    num_tokens = sum(query_lens)
    num_pages = 128
    width = -(-max(kv_lens) // BLOCK)
    block_tables = random_block_tables(kv_lens, width, BLOCK, num_pages)
    slots_all = [
        [int(block_tables[s, t // BLOCK]) * BLOCK + t % BLOCK for t in range(kv)]
        for s, kv in enumerate(kv_lens)
    ]
    step_slots = torch.tensor(
        [slot for s, q in enumerate(query_lens) for slot in slots_all[s][kv_lens[s] - q :]]
    )
    attn_metadata = _build_metadata(
        num_query_heads=HEADS,
        num_kv_heads=KV_HEADS,
        head_size=HEAD,
        block_size=BLOCK,
        seq_lens=torch.tensor(kv_lens, dtype=torch.int32),
        query_start_loc=torch.tensor([0, *query_lens]).cumsum(0).to(torch.int32),
        block_table=block_tables,
        slot_mapping=step_slots,
    )

    from transformers import Qwen4ExpTextConfig

    qsa = SpyreQsaConfig(INDEX_HEADS, INDEX_DIM, RATIO, BUDGET)
    staging = IndexStaging(((num_tokens + 1, INDEX_HEADS, INDEX_DIM),), torch.float16)
    indexer = SpyreQsaIndexer(
        Qwen4ExpTextConfig(hidden_size=256, rms_norm_eps=EPS), qsa, _index_rope(), staging
    )
    indexer.k_layernorm.weight.data = torch.randn(INDEX_DIM) * 0.1
    indexer.rope.to(device)
    impl = SpyreQsaAttentionImpl(
        num_heads=HEADS,
        head_size=HEAD,
        scale=HEAD**-0.5,
        num_kv_heads=KV_HEADS,
        qsa=qsa,
        qsa_indexer=indexer,
        index_staging=staging,
    )
    spec = AttentionSpec(
        block_size=BLOCK, num_kv_heads=KV_HEADS, head_size=HEAD, dtype=torch.float16
    )
    kv_cache = impl.allocate_pages(num_pages, spec, device)
    impl.allocate_extra_pages(num_pages, spec, device)

    # Every token of every sequence: the history then this step's.
    total = sum(kv_lens)
    keys = torch.randn(total, KV_HEADS, HEAD, dtype=torch.float16)
    values = torch.randn(total, KV_HEADS, HEAD, dtype=torch.float16)
    raw = torch.randn(total, INDEX_DIM, dtype=torch.float16)
    all_slots = torch.tensor([slot for seq in slots_all for slot in seq])
    impl.do_kv_cache_update(
        None,
        convert(keys, device),
        convert(values, device),
        kv_cache,
        impl.kv_write_index(all_slots, device),
    )
    impl.do_extra_kv_update(convert(raw, device), convert(all_slots, device))

    query = torch.randn(num_tokens, HEADS, HEAD, dtype=torch.float16)
    index_q = torch.randn(num_tokens, INDEX_HEADS, INDEX_DIM) * INDEX_DIM**-0.5
    (q_buf,) = staging.buffers(device)
    q_buf[:num_tokens] = convert(index_q.half(), device)
    output = torch.full_like(query, float("nan")).to(device)
    masked = []
    real_mask = qsa_module._qsa_mask_compiled

    def spy_mask(**kwargs):
        masked.append(kwargs["page_index_table"].shape[0])
        return real_mask(**kwargs)

    monkeypatch.setattr(qsa_module, "_qsa_mask_compiled", spy_mask)
    impl.forward(
        None,
        convert(query, device),
        None,
        None,
        kv_cache,
        attn_metadata,
        output,
        extra_inputs=[q_buf],
    )

    expected, start, first = [], 0, 0
    for s, (q_len, kv_len) in enumerate(seq_lens):
        q_pos = kv_len - q_len + torch.arange(q_len)
        keep, *_ = _reference_selection(
            raw[first : first + kv_len].float(),
            index_q[start : start + q_len],
            q_pos,
            indexer.k_layernorm.weight.data,
            indexer.rope,
            qsa.topk_groups,
        )
        k = keys[first : first + kv_len].float().repeat_interleave(HEADS // KV_HEADS, dim=1)
        v = values[first : first + kv_len].float().repeat_interleave(HEADS // KV_HEADS, dim=1)
        logits = torch.einsum("qhd,khd->hqk", query[start : start + q_len].float(), k) * HEAD**-0.5
        logits = logits.masked_fill(~keep[None], float("-inf"))
        expected.append(torch.einsum("hqk,khd->qhd", logits.softmax(-1), v))
        start, first = start + q_len, first + kv_len
    assert len(masked) == sum(kv > qsa.dense_up_to for kv in kv_lens), masked
    # fp16 attention over thousands of keys, and fp16 near-ties at the k-th group.
    assert_close_outliers(
        output.cpu().float(),
        torch.cat(expected),
        max_outliers=5,
        atol=2e-2,
        rtol=2e-2,
        outlier_atol=4e-2,
        outlier_rtol=4e-2,
    )
    del kv_cache, output
    gc.collect()


@pytest.mark.parametrize(
    "seq_lens",
    [
        pytest.param([(64, 3000)], id="prefill_past_budget"),
        pytest.param([(1, 2600)], id="decode_past_budget"),
        pytest.param([(1, 2600), (32, 1000)], id="masked_decode_and_dense_prefill"),
    ],
)
def test_qsa_attention_attends_to_the_selection(
    default_vllm_config, tp_group, device, seq_lens, monkeypatch
):
    """Past the budget the paged walk attends only to what QSA selects; a sequence below
    it in the same step stays dense and skips the mask."""
    _run_qsa_attention(seq_lens, device, monkeypatch)


def test_dense_bound_is_the_longest_context_that_keeps_every_token():
    """``dense_up_to`` tokens leave every query at most ``topk_groups`` complete groups, one
    more token gives the last query one group too many."""
    from spyre_inference.v1.attention.qsa import SpyreQsaConfig

    qsa = SpyreQsaConfig(INDEX_HEADS, INDEX_DIM, RATIO, BUDGET)
    assert qsa.dense_up_to // RATIO == qsa.topk_groups
    assert (qsa.dense_up_to + 1) // RATIO == qsa.topk_groups + 1

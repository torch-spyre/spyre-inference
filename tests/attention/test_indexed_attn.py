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

"""The pieces every indexed (top-k masked) attention shares: the bisection threshold and
the dense-walk gates, on the host."""

import pytest
import torch
from spyre_testing_plugin.attn_helpers import _build_metadata, random_block_tables
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.v1.attention.ops.topk_threshold import MASKED, topk_threshold

pytestmark = pytest.mark.attention

BLOCK = 128


@pytest.mark.parametrize("k", [1, 64, 300])
def test_topk_threshold_keeps_each_rows_k_largest_candidates(k):
    """Distinct scores: a row keeps exactly its k largest candidates, every candidate when
    it has fewer, none when it has none, and never a masked entry."""
    torch.manual_seed(0)
    scores = torch.randn(6, 5, 64)
    masked = torch.rand(6, 5, 64) < 0.4
    masked[:, 4] = True  # a row with no candidate
    scores = torch.where(masked, torch.full_like(scores, -MASKED), scores)

    threshold = topk_threshold(scores, k, steps=40)
    kept = (scores >= threshold.unsqueeze(0)) & ~masked
    candidates = (~masked).sum((0, 2))
    assert (kept.sum((0, 2)) == candidates.clamp(max=k)).all()
    for row in range(5):
        want = scores[:, row][~masked[:, row]].sort(descending=True).values[:k]
        assert set(scores[:, row][kept[:, row]].tolist()) == set(want.tolist())


def test_topk_threshold_counts_past_1024_on_spyre():
    """k = 2048 (DSA's) of 4096 distinct scores per row over 32 pages: the device's fp16
    holds integers exactly only up to 1024, so a plain running count keeps too few."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    torch.manual_seed(0)
    # 512 mantissa steps over 8 octaves: distinct, and exact in IEEE fp16 and DLFloat16.
    j = torch.arange(4096)
    values = (1 + (j % 512) / 512) * 2.0 ** (j // 512 - 8)
    scores = torch.stack([values[torch.randperm(4096)] for _ in range(8)], dim=1)
    scores = scores.view(32, 128, 8).transpose(1, 2).contiguous()

    threshold = torch.compile(topk_threshold, dynamic=False, fullgraph=True)(
        scores.half().to("spyre"), 2048, 16
    )
    kept = (scores >= threshold.cpu().float().unsqueeze(0)).sum((0, 2))
    assert (kept == 2048).all(), kept.tolist()


def test_topk_threshold_rejects_pages_wider_than_its_carry():
    with pytest.raises(ValueError, match="512"):
        topk_threshold(torch.zeros(1, 1, 513), 8, steps=1)


@pytest.mark.parametrize(
    ("decode_kv_lens", "dense"),
    [((2048, 7), True), ((7, 2049), False)],
)
def test_batched_decode_runs_only_while_every_decode_is_dense(
    default_vllm_config, decode_kv_lens, dense
):
    """The batched decode kernels build their mask on the host, so a decode past the
    selection must take the per-sequence walk that applies the mask; a long prefill in
    the same step does not count."""
    from vllm.config import get_current_vllm_config

    from spyre_inference.v1.attention.indexed import SpyreIndexedAttentionImpl

    get_current_vllm_config().model_config.max_model_len = 8192
    kv_lens = [*decode_kv_lens, 4000]
    query_lens = [1, 1, 64]
    attn_metadata = _build_metadata(
        num_query_heads=16,
        num_kv_heads=2,
        head_size=256,
        block_size=BLOCK,
        seq_lens=torch.tensor(kv_lens, dtype=torch.int32),
        query_start_loc=torch.tensor([0, *query_lens]).cumsum(0).to(torch.int32),
        block_table=random_block_tables(kv_lens, -(-4000 // BLOCK), BLOCK, 128),
        slot_mapping=torch.zeros(sum(query_lens), dtype=torch.int64),
    )
    impl = SpyreIndexedAttentionImpl(
        num_heads=16, head_size=256, scale=256**-0.5, num_kv_heads=2, dense_up_to=2048
    )
    assert attn_metadata.num_decode_seqs == 2
    assert impl._decode_is_dense(attn_metadata) is dense

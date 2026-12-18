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

"""Card-free tests for splitting a batched decode into length groups."""

import pytest
import torch
from spyre_testing_plugin.attn_helpers import _build_metadata, use_per_bucket_decode

BLOCK = 128
KV_HEADS, HEAD = 2, 64


@pytest.fixture()
def decode_config(default_vllm_config, monkeypatch):
    """The per-bucket kernels' grouping; ``shared_slot_config`` covers the shared-slot one's."""
    from vllm.config import get_current_vllm_config

    use_per_bucket_decode(monkeypatch)
    cfg = get_current_vllm_config()
    cfg.scheduler_config.max_num_seqs = 8
    cfg.model_config.max_model_len = 32768
    return cfg


def _build(kv_lens: list[int], query_lens: list[int] | None = None, block_table=None):
    query_lens = query_lens or [1] * len(kv_lens)
    width = 256
    if block_table is None:
        block_table = torch.arange(len(kv_lens) * width, dtype=torch.int32).reshape(-1, width)
    query_start_loc = torch.tensor([0, *query_lens], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    return _build_metadata(
        num_query_heads=KV_HEADS,
        num_kv_heads=KV_HEADS,
        head_size=HEAD,
        block_size=BLOCK,
        seq_lens=torch.tensor(kv_lens, dtype=torch.int32),
        query_start_loc=query_start_loc,
        block_table=block_table,
        slot_mapping=torch.arange(int(query_start_loc[-1]), dtype=torch.int64),
    )


def _members(md) -> list[list[int]]:
    return [g.rows_cpu.tolist() for g in md.decode_groups]


def test_grouping_is_on_by_default(decode_config):
    assert _build([32000, 2000, 2000, 2000]).decode_groups is not None


def test_grouping_off_keeps_one_batch(decode_config, monkeypatch):
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "0")
    md = _build([32000, 2000, 2000, 2000])
    assert md.padded_num_seqs is not None
    assert md.decode_groups is None


def test_same_bucket_batch_stays_one_batch(decode_config, monkeypatch):
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    assert _build([30000, 30500, 31000, 30000]).decode_groups is None


def test_uniform_batch_skips_grouping(decode_config, monkeypatch):
    from spyre_inference.v1.attention.backends import spyre_attn

    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")

    def fail(*args, **kwargs):
        raise AssertionError("grouping evaluated for a uniform batch")

    monkeypatch.setattr(spyre_attn.SpyreAttentionMetadataBuilder, "_batched_decode_groups", fail)
    md = _build([30000, 29990, 30001, 30000])
    assert md.decode_uniformity == 1.0
    assert md.decode_groups is None


def test_multi_bucket_batch_splits_by_block_bucket(decode_config, monkeypatch):
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    md = _build([2000, 32000, 2000, 2000])
    assert _members(md) == [[1], [0, 2, 3]]
    # The single batch is still built, as the fallback.
    assert md.padded_num_seqs == 4


@pytest.mark.parametrize(
    "kv_lens", [[2000, 32000, 2000, 2000], [32000, 16000, 8000, 4000], [9000, 300, 9000, 300, 60]]
)
def test_each_group_matches_its_own_batch(decode_config, monkeypatch, kv_lens):
    """A group's precomputes are those of a batch holding only its members, with its
    query rows mapped back to their place in the full batch."""
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    width = 256
    block_table = torch.randperm(len(kv_lens) * width, dtype=torch.int32).reshape(-1, width)
    md = _build(kv_lens, block_table=block_table)
    assert md.decode_groups is not None
    seen = []
    for g in md.decode_groups:
        rows = g.rows_cpu.tolist()
        seen += rows
        alone = _build([kv_lens[r] for r in rows], block_table=block_table[rows])
        assert g.padded_num_seqs == alone.padded_num_seqs
        assert g.blocks_per_chunk == alone.blocks_per_chunk
        assert g.padded_batch_blocks == alone.padded_batch_blocks
        assert torch.equal(g.chunk_page_ids_cpu, alone.chunk_page_ids_cpu)
        assert torch.equal(g.mask_by_chunk_cpu, alone.mask_by_chunk_cpu)
        # Entry j*B+s holds slot s: real slots carry the member's batch row, padding 0.
        slot = torch.arange(g.rep_row_ids_cpu.numel()) % g.padded_num_seqs
        member_rows = torch.tensor(rows + [0] * (g.padded_num_seqs - len(rows)))
        expected = torch.where(slot < len(rows), member_rows[alone.rep_row_ids_cpu.long()], 0)
        assert torch.equal(g.rep_row_ids_cpu, expected.to(torch.int32))
    assert sorted(seen) == list(range(len(kv_lens)))


@pytest.mark.parametrize(("group_cost", "split"), [(2, True), (8, False)])
def test_groups_merge_within_the_dispatch_cost(decode_config, monkeypatch, group_cost, split):
    """256 + 2 blocks: 8 + 1 chunks apart, 16 as one batch, so a dispatch worth 8
    chunks merges them and one worth 2 does not."""
    from spyre_inference.v1.attention.backends import spyre_attn

    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    monkeypatch.setattr(spyre_attn, "_GROUP_DISPATCH_CHUNKS", group_cost)
    md = _build([32000, 200])
    assert (md.decode_groups is not None) == split


def test_neighbouring_buckets_merge(decode_config, monkeypatch):
    """3 and 5 blocks cost one chunk each, apart or together."""
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    assert _build([300, 600]).decode_groups is None


def test_groups_cover_only_the_decode_prefix(decode_config, monkeypatch):
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    md = _build([32000, 2000, 300], query_lens=[1, 1, 100])
    assert md.num_decode_seqs == 2
    assert _members(md) == [[0], [1]]


@pytest.mark.parametrize(
    ("kv_lens", "members"),
    [
        ([32000, 2000, 2000, 2000, 2000, 2000, 32000, 32000], [[0, 6, 7], [1, 2, 3, 4, 5]]),
        ([32000, 32000, 32000, 2000, 2000, 2000, 2000, 2000], [[0, 1, 2], [3, 4, 5, 6, 7]]),
    ],
)
def test_group_padding_never_overwrites_a_live_row(decode_config, monkeypatch, kv_lens, members):
    """With decodes filling the token budget, padding must not land on another group's rows."""
    from types import SimpleNamespace

    from spyre_inference.v1.attention.backends.spyre_attn import (
        SpyreAttentionImpl,
        _scatter_rows_kernel,
    )

    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    md = _build(kv_lens)
    assert _members(md) == members
    staging_rows = len(kv_lens) + 1
    owner = SimpleNamespace(staging_rows=staging_rows)
    store = torch.zeros(staging_rows, 1)
    for g in md.decode_groups:
        rows = g.rows_cpu.tolist()
        dst = SpyreAttentionImpl._group_store_rows(owner, rows, g.padded_num_seqs)
        assert dst.shape == (g.padded_num_seqs,)
        assert set(dst[len(rows) :].tolist()) <= {staging_rows - 1}
        out = torch.full((g.padded_num_seqs, 1), -1.0)
        out[: len(rows), 0] = torch.tensor(rows, dtype=torch.float) + 1
        _scatter_rows_kernel(store, dst.long(), out)
    assert store[: len(kv_lens), 0].tolist() == [r + 1.0 for r in range(len(kv_lens))]


def test_split_is_off_by_default(decode_config, monkeypatch):
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    monkeypatch.delenv("SPYRE_DECODE_SPLIT", raising=False)
    assert _build([30000] * 8).decode_groups is None


def test_split_runs_a_large_batch_as_groups_of_n(decode_config, monkeypatch):
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    monkeypatch.setenv("SPYRE_DECODE_SPLIT", "4")
    kv_lens = [30000, 29000, 30500, 28000, 30000, 31000, 29500, 30000]
    width = 256
    block_table = torch.randperm(len(kv_lens) * width, dtype=torch.int32).reshape(-1, width)
    md = _build(kv_lens, block_table=block_table)
    assert _members(md) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    for g in md.decode_groups:
        rows = g.rows_cpu.tolist()
        alone = _build([kv_lens[r] for r in rows], block_table=block_table[rows])
        assert g.padded_num_seqs == alone.padded_num_seqs == 4
        assert torch.equal(g.chunk_page_ids_cpu, alone.chunk_page_ids_cpu)
        assert torch.equal(g.mask_by_chunk_cpu, alone.mask_by_chunk_cpu)


def test_split_cuts_only_the_length_groups_above_n(decode_config, monkeypatch):
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    monkeypatch.setenv("SPYRE_DECODE_SPLIT", "4")
    md = _build([32000] + [2000] * 7)
    assert _members(md) == [[0], [1, 2, 3, 4], [5, 6, 7]]


@pytest.mark.parametrize(("jagged", "kv_lens"), [("0", [30000] * 8), ("1", [30000] * 4)])
def test_split_keeps_one_batch_without_grouping_or_at_n(
    decode_config, monkeypatch, jagged, kv_lens
):
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", jagged)
    monkeypatch.setenv("SPYRE_DECODE_SPLIT", "4")
    assert _build(kv_lens).decode_groups is None


@pytest.fixture()
def shared_slot_config(default_vllm_config, monkeypatch):
    """32 block slots per chunk, as for a wide KV row; ``test_a_narrow_kv_row_shares_64_slots``
    covers the default."""
    from vllm.config import get_current_vllm_config

    from spyre_inference.v1.attention import spyre_attn_bucketer

    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    monkeypatch.setattr(
        spyre_attn_bucketer,
        "shared_block_slots",
        lambda *args, **kwargs: 32,
    )
    cfg = get_current_vllm_config()
    cfg.scheduler_config.max_num_seqs = 32
    cfg.model_config.max_model_len = 32768
    return cfg


def test_a_narrow_kv_row_shares_64_slots(default_vllm_config, monkeypatch):
    """2 KV heads of 64 fit two pages per core: 1 x 235 + 4 x 5 blocks share 64 slots over 5
    chunks, where 32 slots took 9."""
    from vllm.config import get_current_vllm_config

    cfg = get_current_vllm_config()
    cfg.scheduler_config.max_num_seqs = 32
    cfg.model_config.max_model_len = 32768
    md = _build([235 * BLOCK] + [5 * BLOCK] * 4)
    assert md.shared_slot_seqs == 32
    assert md.blocks_per_chunk == 64
    assert md.padded_batch_blocks == 5 * 64
    assert md.decode_groups is None


def test_a_small_kv_cache_clips_the_shared_slots_to_32(default_vllm_config):
    """The builder passes the KV cache's block count on: 48 pages hold one 32-page gather, not
    a 64-page one, so a narrow KV row shares 32 slots instead of 64."""
    from vllm.config import get_current_vllm_config

    cfg = get_current_vllm_config()
    cfg.scheduler_config.max_num_seqs = 32
    cfg.model_config.max_model_len = 32768
    cfg.cache_config.num_gpu_blocks = 48
    md = _build([5 * BLOCK] * 4)
    assert md.shared_slot_seqs == 32
    assert md.blocks_per_chunk == 32


def test_shared_slot_call_keeps_a_jagged_batch_that_fits_its_slots(shared_slot_config):
    """1 x 235 + 4 x 5 blocks: 27 block slots and 1 each over 9 chunks together, 8 + 1 apart."""
    md = _build([235 * BLOCK] + [5 * BLOCK] * 4)
    assert md.shared_slot_seqs == 32
    assert md.padded_batch_blocks == 9 * 32
    assert md.decode_groups is None


def test_shared_slot_grouping_splits_one_long_sequence_from_many_short(
    shared_slot_config, monkeypatch
):
    """Without a chunk cap, 1 x 256 + 31 x 8 blocks take one block slot each over 256 chunks
    together, one call; jagged grouping runs them 8 + 8 apart."""
    from spyre_inference import envs

    monkeypatch.setenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", "0")
    envs.clear_env_cache()
    md = _build([256 * BLOCK] + [8 * BLOCK] * 31)
    assert md.padded_batch_blocks == 256 * 32
    assert _members(md) == [[0], list(range(1, 32))]
    assert [(g.shared_slot_seqs, g.padded_batch_blocks // 32) for g in md.decode_groups] == [
        (32, 8),
        (32, 8),
    ]


@pytest.mark.parametrize("jagged", ["1", "0"])
def test_a_shared_slot_batch_past_the_chunk_cap_splits_into_calls_that_fit(
    shared_slot_config, monkeypatch, jagged
):
    """With SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS=32, 32 x 256 blocks need 256 chunks in one call;
    8 calls of 4 sequences need 32 each. The split is not jagged grouping, so it happens with
    that off too."""
    from spyre_inference import envs

    monkeypatch.setenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", "32")
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", jagged)
    envs.clear_env_cache()
    md = _build([256 * BLOCK] * 32)
    assert md.padded_num_seqs is None
    assert _members(md) == [list(range(i, i + 4)) for i in range(0, 32, 4)]
    assert {(g.shared_slot_seqs, g.padded_batch_blocks // 32) for g in md.decode_groups} == {
        (32, 32)
    }


def test_a_cheaper_bucket_split_never_makes_the_batch_costlier(shared_slot_config, monkeypatch):
    """26 decodes whose 129-256 page bucket overflows one call. Split by first fit, then merged
    with its neighbours, they run 30 + 29 + 21 + 3 chunks in four calls; a cheaper split of
    that bucket alone must not leave the whole batch costlier."""
    from spyre_inference import envs

    monkeypatch.delenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", raising=False)
    envs.clear_env_cache()
    blocks = [67, 201, 236, 4, 6, 120, 5, 9, 15, 163, 173, 80, 142, 210, 3, 1, 149, 216, 127,
              240, 12, 169, 10, 4, 76, 13]  # fmt: skip
    md = _build([b * BLOCK - 10 for b in blocks])
    chunks = [g.padded_batch_blocks // g.blocks_per_chunk for g in md.decode_groups]
    assert sorted(r for g in md.decode_groups for r in g.rows_cpu.tolist()) == list(range(26))
    assert sum(chunks) + 2 * len(chunks) <= 91, chunks


def test_jagged_grouping_off_keeps_one_shared_slot_call(shared_slot_config, monkeypatch):
    """With ``SPYRE_JAGGED_DECODE=0`` and no chunk cap the batch above runs as its one call of
    256 chunks."""
    from spyre_inference import envs

    monkeypatch.setenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", "0")
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "0")
    envs.clear_env_cache()
    md = _build([256 * BLOCK] + [8 * BLOCK] * 31)
    assert md.decode_groups is None
    assert md.padded_batch_blocks == 256 * 32


def test_a_short_shared_slot_call_skips_the_group_search(shared_slot_config, monkeypatch):
    """A call of 4 chunks or fewer beats every split, so build() does not search for one."""
    from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionMetadataBuilder

    def unexpected(*args, **kwargs):
        raise AssertionError("searched for groups")

    monkeypatch.setattr(SpyreAttentionMetadataBuilder, "_batched_decode_groups", unexpected)
    md = _build([100 * BLOCK] + [1 * BLOCK] * 4)
    assert md.padded_batch_blocks == 4 * 32
    assert md.decode_groups is None


def test_each_shared_slot_group_matches_its_own_batch(shared_slot_config):
    """A shared-slot group's precomputes are those of a batch holding only its members, with its
    query rows mapped back to their place in the full batch."""
    kv_lens = [256 * BLOCK] + [8 * BLOCK] * 31
    block_table = torch.randperm(len(kv_lens) * 256, dtype=torch.int32).reshape(-1, 256)
    md = _build(kv_lens, block_table=block_table)
    assert md.decode_groups is not None
    for g in md.decode_groups:
        rows = g.rows_cpu.tolist()
        alone = _build([kv_lens[r] for r in rows], block_table=block_table[rows])
        assert alone.decode_groups is None
        for name in ("chunk_page_ids_cpu", "mask_by_chunk_cpu", "slot_onehot_cpu"):
            assert torch.equal(getattr(g, name), getattr(alone, name)), name
        # A spare block slot, in no row, reads query row 0.
        real = alone.slot_onehot_cpu.flatten(1).sum(1) > 0
        expected = torch.where(real, torch.tensor(rows)[alone.rep_row_ids_cpu.long()], 0)
        assert torch.equal(g.rep_row_ids_cpu, expected.to(torch.int32))


def test_shared_slot_groups_store_every_row_once(shared_slot_config):
    """Each shared-slot group writes all 32 rows; padding goes to the spare last row only."""
    from types import SimpleNamespace

    from spyre_inference.v1.attention.backends.spyre_attn import (
        SpyreAttentionImpl,
        _scatter_rows_kernel,
    )

    kv_lens = [256 * BLOCK] + [8 * BLOCK] * 31
    md = _build(kv_lens)
    staging_rows = len(kv_lens) + 1
    owner = SimpleNamespace(staging_rows=staging_rows)
    store = torch.zeros(staging_rows, 1)
    for g in md.decode_groups:
        rows = g.rows_cpu.tolist()
        dst = SpyreAttentionImpl._group_store_rows(owner, rows, g.shared_slot_seqs)
        assert dst.shape == (32,)
        assert set(dst[len(rows) :].tolist()) <= {staging_rows - 1}
        out = torch.full((32, 1), -1.0)
        out[: len(rows), 0] = torch.tensor(rows, dtype=torch.float) + 1
        _scatter_rows_kernel(store, dst.long(), out)
    assert store[: len(kv_lens), 0].tolist() == [r + 1.0 for r in range(len(kv_lens))]


def test_shared_slot_call_covers_only_the_decode_prefix(shared_slot_config):
    """The block slots read decode rows only, and the rows past them repeat row 0."""
    md = _build([32000, 2000, 300], query_lens=[1, 1, 100])
    assert md.num_decode_seqs == 2
    assert md.shared_slot_seqs == 32
    assert md.rep_row_ids_cpu.max() < 2
    onehot = md.slot_onehot_cpu.flatten(1)
    assert onehot.shape == (32, 32)
    assert torch.equal(onehot[:, 2:], onehot[:, :1].expand(-1, 30))


def test_split_puts_each_part_of_a_large_batch_on_the_shared_slot_kernels(
    shared_slot_config, monkeypatch
):
    """48 sequences are past the shared-slot kernels' 32, so the batch runs on its num_seqs
    bucket's kernel; split at 32, both parts run as shared-slot calls."""
    from spyre_inference import envs

    shared_slot_config.scheduler_config.max_num_seqs = 64
    monkeypatch.setenv("SPYRE_DECODE_SPLIT", "32")
    envs.clear_env_cache()
    md = _build([8 * BLOCK] * 48)
    assert _members(md) == [list(range(32)), list(range(32, 48))]
    assert [g.shared_slot_seqs for g in md.decode_groups] == [32, 32]


def test_split_runs_a_part_past_one_shared_slot_call_as_several_calls(
    shared_slot_config, monkeypatch
):
    """Split at 32, a part of 32 long sequences needs more slots than one shared-slot call
    has, so the bucketer splits that part again. Every sequence still runs exactly once."""
    from spyre_inference import envs
    from spyre_inference.v1.attention import spyre_attn_bucketer

    parts = []
    split = spyre_attn_bucketer.SpyreAttnBucketer.shared_slot_call_groups

    def record(self, blocks, *args, **kwargs):
        parts.append(len(blocks))
        return split(self, blocks, *args, **kwargs)

    monkeypatch.setattr(spyre_attn_bucketer.SpyreAttnBucketer, "shared_slot_call_groups", record)
    shared_slot_config.scheduler_config.max_num_seqs = 64
    monkeypatch.setenv("SPYRE_DECODE_SPLIT", "32")
    envs.clear_env_cache()
    kv_lens = [256 * BLOCK - 7] * 40 + [8 * BLOCK] * 8
    md = _build(kv_lens)
    assert 32 in parts
    members = _members(md)
    assert len(members) > 2
    assert sorted(r for g in members for r in g) == list(range(len(kv_lens)))

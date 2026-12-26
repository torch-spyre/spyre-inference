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

"""Unit tests for SpyreAttnBucketer. No hardware required."""

import logging
from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock

import pytest
from spyre_testing_plugin.attn_helpers import use_per_bucket_decode

from spyre_inference import envs
from spyre_inference.v1.attention.spyre_attn_bucketer import (
    SpyreAttnBucketer,
    _parse_buckets,
    batched_decode_chunking,
    batched_decode_query_len,
    share_block_slots,
    shared_block_slots,
)

BLOCK_SIZE = 64
# Per-card (num_kv_heads, head_size) rows for the shared-slot kernels: a narrow row fits two
# pages per core, 64 block slots; a wide one takes one page per core, 32.
NARROW_KV_ROW = (2, 128)
WIDE_KV_ROW = (16, 128)


def make_config(
    max_model_len=2048,
    max_num_batched_tokens=512,
    block_size=BLOCK_SIZE,
    max_num_seqs=8,
    runner_type="generate",
    num_speculative_tokens=None,
):
    config = MagicMock()
    if num_speculative_tokens is None:
        config.speculative_config = None
    else:
        config.speculative_config.num_speculative_tokens = num_speculative_tokens
        config.speculative_config.num_speculative_tokens_per_batch_size = None
        config.speculative_config.max_num_new_slots_for_drafting = 0
    config.cache_config.block_size = block_size
    config.model_config.max_model_len = max_model_len
    config.model_config.runner_type = runner_type
    config.scheduler_config.max_num_batched_tokens = max_num_batched_tokens
    config.scheduler_config.max_num_seqs = max_num_seqs
    return config


@pytest.fixture()
def bucketer():
    return SpyreAttnBucketer(make_config())


@pytest.fixture(autouse=True)
def _clear_env_cache(monkeypatch):
    """envs caches on first read, so each test must start from a clean slate."""
    envs.clear_env_cache()
    yield
    envs.clear_env_cache()


class TestBuckets:
    def test_query_buckets_lead_with_decode_case(self, bucketer):
        assert bucketer.query_buckets[0] == 1
        assert bucketer.query_buckets == [1, 512]

    @pytest.mark.parametrize("k", [1, 3, 7])
    def test_speculative_verification_width_gets_its_own_query_bucket(self, k):
        b = SpyreAttnBucketer(make_config(num_speculative_tokens=k))
        assert b.query_buckets == [1, 1 + k, 512]
        for query_len in range(2, k + 2):
            assert b.find_query_bucket(query_len) == 1 + k

    def test_speculative_width_beyond_the_prefill_cap_is_clamped(self):
        b = SpyreAttnBucketer(make_config(max_num_batched_tokens=4, num_speculative_tokens=7))
        assert b.query_buckets == [1, 4]

    def test_speculative_width_equal_to_the_step_adds_no_bucket(self):
        b = SpyreAttnBucketer(make_config(num_speculative_tokens=511))
        assert b.query_buckets == [1, 512]

    def test_env_override_wins_over_the_speculative_default(self, monkeypatch):
        monkeypatch.setenv("SPYRE_ATTN_QUERY_BUCKETS", "1,512")
        envs.clear_env_cache()
        b = SpyreAttnBucketer(make_config(num_speculative_tokens=3))
        assert b.query_buckets == [1, 512]

    def test_query_buckets_are_multiples_of_the_step(self):
        b = SpyreAttnBucketer(make_config(max_num_batched_tokens=2048))
        assert b.query_buckets == [1, 512, 1024, 1536, 2048]

    def test_query_bucket_step_capped_by_max_num_batched_tokens(self):
        b = SpyreAttnBucketer(make_config(max_num_batched_tokens=300))
        assert b.query_buckets == [1, 300]

    def test_buckets_include_non_power_of_two_limit(self):
        b = SpyreAttnBucketer(make_config(max_model_len=3000, max_num_batched_tokens=100))
        assert b.blocks_buckets() == [-(-3000 // BLOCK_SIZE)]
        assert b.query_buckets == [1, 100]

    def test_largest_bucket_is_always_the_limit(self):
        for limit in (1, 2, 3, 64, 100, 4096, 32768):
            b = SpyreAttnBucketer(make_config(max_model_len=limit, max_num_batched_tokens=limit))
            assert b.blocks_buckets() == [-(-limit // BLOCK_SIZE)]
            assert b.query_buckets[-1] == limit

    def test_buckets_have_no_duplicates(self):
        for limit in (1, 2, 3, 64, 100, 512, 513, 4096, 32768):
            b = SpyreAttnBucketer(make_config(max_model_len=limit, max_num_batched_tokens=limit))
            assert b.query_buckets == sorted(set(b.query_buckets))


class TestPoolingQueryBucketCap:
    """Pooling's query_len can't exceed max_model_len; without this cap, warmup
    could record a query bucket with no matching num_blocks bucket, crashing
    with "num_blocks=N exceeds the largest recorded bucket" (CLIP's text tower:
    max_model_len=77, max_num_batched_tokens much larger).

    Stick-aligned the same way the encoder shape ladder pads a request
    (_align_up_pow2): CLIP's max_model_len=77 pads to 128, not 77."""

    def test_pooling_caps_query_buckets_at_stick_aligned_max_model_len(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=77, max_num_batched_tokens=2048, runner_type="pooling")
        )
        assert b.query_buckets[-1] == 128
        # The largest recorded query bucket must round onto a real num_blocks
        # bucket -- this is what crashed for CLIP.
        largest_query_blocks = -(-b.query_buckets[-1] // b.block_size)
        assert b.find_blocks_bucket(largest_query_blocks) is not None

    def test_pooling_query_bucket_covers_clip_text_tower_padded_length(self):
        """CLIP's max_model_len=77 pads to query_len=128; that must round onto a bucket."""
        b = SpyreAttnBucketer(
            make_config(max_model_len=77, max_num_batched_tokens=512, runner_type="pooling")
        )
        assert b.find_query_bucket(128) == 128

    def test_generate_is_unaffected(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=77, max_num_batched_tokens=2048, runner_type="generate")
        )
        assert b.query_buckets[-1] == 2048

    def test_pooling_is_a_noop_when_max_batched_is_already_smaller(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=2048, max_num_batched_tokens=512, runner_type="pooling")
        )
        assert b.query_buckets[-1] == 512


class TestFindBucket:
    def test_exact_match(self, bucketer):
        assert bucketer.find_query_bucket(512) == 512

    def test_rounds_up(self, bucketer):
        assert bucketer.find_query_bucket(33) == 512

    def test_query_len_one_maps_to_decode_bucket(self, bucketer):
        assert bucketer.find_query_bucket(1) == 1

    def test_query_above_decode_rounds_to_the_step(self, bucketer):
        """Only two buckets by default, so every non-decode query pads to the step."""
        for query_len in (2, 33, 129, 511, 512):
            assert bucketer.find_query_bucket(query_len) == 512

    def test_every_block_count_pads_to_max_model_len(self, bucketer):
        assert {bucketer.find_blocks_bucket(n) for n in range(1, 33)} == {2048 // BLOCK_SIZE}

    def test_exceeds_max_returns_none(self, bucketer):
        assert bucketer.find_blocks_bucket(2048 // BLOCK_SIZE + 1) is None
        assert bucketer.find_query_bucket(513) is None

    def test_min_real_query_len_is_one_past_the_bucket_below(self, bucketer):
        """The length the recorder builds its synthetic sequence at, and the one
        ``variants()`` prunes against."""
        assert bucketer.min_real_query_len(1) == 1
        assert bucketer.min_real_query_len(512) == 2
        b = SpyreAttnBucketer(make_config(max_num_batched_tokens=2048))
        assert [b.min_real_query_len(q) for q in b.query_buckets] == [1, 2, 513, 1025, 1537]

    def test_min_real_query_len_rounds_back_onto_its_own_bucket(self, bucketer):
        for bucket in bucketer.query_buckets:
            assert bucketer.find_query_bucket(bucketer.min_real_query_len(bucket)) == bucket


class TestVariants:
    def test_no_duplicates(self, bucketer):
        variants = bucketer.variants()
        assert len(variants) == len(set(variants))

    def test_stable_across_calls(self, bucketer):
        assert bucketer.variants() == bucketer.variants()

    def test_largest_first(self, bucketer):
        variants = bucketer.variants()
        assert variants[0].num_blocks == max(v.num_blocks for v in variants)

    def test_descriptor_is_frozen(self, bucketer):
        with pytest.raises(FrozenInstanceError):
            bucketer.variants()[0].num_blocks = 10

    def test_query_buckets_stay_narrower_than_the_query_buffer(self):
        """``SpyreAttentionImpl`` gathers unconditionally, which faults if a
        sequence is the whole buffer, so every bucket must fit with a row spare."""
        max_batched = 512
        bucketer = SpyreAttnBucketer(make_config(max_num_batched_tokens=max_batched))
        for bucket in bucketer.query_buckets:
            assert bucket < max_batched + 1

    def test_prunes_query_buckets_no_real_query_len_can_reach(self, bucketer):
        """Pruning bounds the *smallest real* query_len that reaches a bucket, not
        the bucket itself: a 2-token query on a 1-block sequence still legitimately
        pads to 512."""
        ascending = sorted(bucketer.query_buckets)
        min_real = {b: (ascending[i - 1] + 1 if i else 1) for i, b in enumerate(ascending)}
        for v in bucketer.variants():
            assert min_real[v.padded_query_len] <= v.num_blocks * BLOCK_SIZE

    @pytest.mark.parametrize("kv_len", [1, 256, 257, 2048])
    @pytest.mark.parametrize("query_len", [1, 32, 33, 512])
    def test_every_rounded_size_lands_on_a_recorded_variant(self, bucketer, kv_len, query_len):
        """The whole point of recording: no runtime batch may miss the cache.

        Drives the two lookups production uses -- find_query_bucket, and
        _round_up onto blocks_buckets (what _pad_num_blocks calls)."""
        if query_len > kv_len:
            pytest.skip("a sequence cannot have more new tokens than total KV")
        padded_query_len = bucketer.find_query_bucket(query_len)
        num_blocks = bucketer._round_up(
            (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE, bucketer.blocks_buckets(query_len > 1)
        )
        assert padded_query_len is not None and num_blocks is not None
        sizes = {(v.num_blocks, v.padded_query_len) for v in bucketer.variants()}
        assert (num_blocks, padded_query_len) in sizes

    def test_count_stays_tractable_at_long_context(self):
        """Dense buckets here would be tens of thousands of Inductor compiles."""
        b = SpyreAttnBucketer(make_config(32768, 2048))
        assert len(b.variants()) < 500

    def test_num_seqs_buckets_ladder_from_one_to_max_num_seqs(self):
        """The ladder starts at 1 and tops out at max_num_seqs."""
        assert SpyreAttnBucketer(make_config(max_num_seqs=8)).num_seqs_buckets == [1, 2, 4, 8]
        assert SpyreAttnBucketer(make_config(max_num_seqs=6)).num_seqs_buckets == [1, 2, 4, 6]

    @pytest.mark.parametrize("max_num_seqs", [1, 2, 3])
    def test_num_seqs_buckets_cover_small_batches(self, max_num_seqs):
        """Small batches dispatch to the batched kernel too, so each has a bucket."""
        b = SpyreAttnBucketer(make_config(max_num_seqs=max_num_seqs))
        assert b.num_seqs_buckets == list(range(1, max_num_seqs + 1))
        assert b.batched_decode_variants()
        assert b.find_sequence_bucket(max_num_seqs) == max_num_seqs


class TestEnvOverride:
    def test_query_buckets_override_is_sorted_and_deduped(self, monkeypatch):
        monkeypatch.setenv("SPYRE_ATTN_QUERY_BUCKETS", "64,1,16,64")
        envs.clear_env_cache()
        b = SpyreAttnBucketer(make_config(max_num_batched_tokens=64))
        assert b.query_buckets == [1, 16, 64]

    def test_truncated_query_override_is_topped_up_to_max_batched(self, monkeypatch):
        monkeypatch.setenv("SPYRE_ATTN_QUERY_BUCKETS", "1,16")
        envs.clear_env_cache()
        b = SpyreAttnBucketer(make_config(max_num_batched_tokens=512))
        assert b.query_buckets == [1, 16, 512]
        assert b.find_query_bucket(512) == 512

    def test_override_above_the_limit_is_dropped(self, monkeypatch):
        """Entries past the limit are unreachable; drop them and cover the limit."""
        monkeypatch.setenv("SPYRE_ATTN_QUERY_BUCKETS", "16,8192")
        envs.clear_env_cache()
        b = SpyreAttnBucketer(make_config(max_num_batched_tokens=512))
        assert b.query_buckets == [16, 512]

    def test_override_entirely_above_the_limit_keeps_only_the_limit(self, monkeypatch):
        monkeypatch.setenv("SPYRE_ATTN_QUERY_BUCKETS", "4096,8192")
        envs.clear_env_cache()
        b = SpyreAttnBucketer(make_config(max_num_batched_tokens=512))
        assert b.query_buckets == [512]

    def test_covers_every_in_contract_length_under_a_short_override(self, monkeypatch):
        """The point of the top-up: no in-contract batch falls off either axis."""
        monkeypatch.setenv("SPYRE_ATTN_QUERY_BUCKETS", "1")
        envs.clear_env_cache()
        max_model_len, max_batched = 1024, 256
        b = SpyreAttnBucketer(make_config(max_model_len, max_batched))
        for kv_len in (1, 129, 500, max_model_len):
            for query_len in (1, 2, 200, max_batched):
                if query_len > kv_len:
                    continue
                assert b.find_blocks_bucket(-(-kv_len // BLOCK_SIZE)) is not None
                assert b.find_query_bucket(query_len) is not None

    def test_a_length_outside_the_contract_has_no_bucket(self, monkeypatch):
        """Past max_model_len there is no bucket by design."""
        b = SpyreAttnBucketer(make_config(max_model_len=2048))
        assert b.find_blocks_bucket(2048 // BLOCK_SIZE + 1) is None

    def test_parse_buckets_rejects_non_positive(self):
        with pytest.raises(ValueError):
            _parse_buckets("0,32")

    def test_parse_buckets_empty_is_none(self):
        assert _parse_buckets("") is None
        assert _parse_buckets(None) is None

    def test_removed_num_seqs_override_warns_and_is_ignored(self, monkeypatch, caplog):
        monkeypatch.setenv("SPYRE_ATTN_NUM_SEQS_BUCKETS", "1,3")
        with caplog.at_level(logging.WARNING, logger="spyre_inference"):
            b = SpyreAttnBucketer(make_config(max_num_seqs=8))
        assert b.num_seqs_buckets == [1, 2, 4, 8]
        assert any("SPYRE_ATTN_NUM_SEQS_BUCKETS" in r.getMessage() for r in caplog.records)


class TestBatchedDecodeVariants:
    """The batched decode enumeration, keyed on (num_seqs, blocks_per_chunk, num_chunks)."""

    @pytest.fixture()
    def enabled(self):
        return SpyreAttnBucketer(make_config())

    def test_covers_the_full_num_seqs_by_num_blocks_grid(self, enabled):
        assert {(v.num_seqs, v.num_blocks) for v in enabled.batched_decode_variants()} == {
            (s, n) for n in enabled.blocks_buckets() for s in enabled.num_seqs_buckets
        }

    def test_no_duplicates(self, enabled):
        variants = enabled.batched_decode_variants()
        assert len(set(variants)) == len(variants)

    def test_stable_across_calls(self, enabled):
        assert enabled.batched_decode_variants() == enabled.batched_decode_variants()

    def test_largest_first(self, enabled):
        blocks = [v.num_blocks for v in enabled.batched_decode_variants()]
        assert blocks == sorted(blocks, reverse=True)

    def test_descriptor_is_frozen(self, enabled):
        with pytest.raises(FrozenInstanceError):
            enabled.batched_decode_variants()[0].num_seqs = 1  # ty: ignore[invalid-assignment]

    def test_chunking_matches_the_shared_helper(self, enabled):
        for v in enabled.batched_decode_variants():
            assert batched_decode_chunking(v.num_seqs, v.num_blocks) == (
                v.blocks_per_chunk,
                v.num_chunks,
            )
            # The block axis pads up to a whole chunk, never truncates.
            assert v.blocks_per_chunk * v.num_chunks >= v.num_blocks

    def test_chunking_pads_when_the_ladder_is_not_a_power_of_two(self):
        """With power-of-two buckets the padding vanishes, so a drifting copy of the
        chunking rule would look correct."""
        assert batched_decode_chunking(8, 8) == (4, 2)  # 4*2 == 8, no padding
        assert batched_decode_chunking(6, 8) == (5, 2)  # 5*2 == 10, padded

    def test_count_stays_tractable_at_long_context(self, monkeypatch):
        b = SpyreAttnBucketer(make_config(32768, 2048, max_num_seqs=64))
        assert len(b.batched_decode_variants()) < 100


class TestSpeculativeVerifyWidth:
    def test_no_speculative_decoding_is_plain_decode(self):
        assert batched_decode_query_len(make_config()) == 1

    @pytest.mark.parametrize("k", [1, 3, 7])
    def test_speculative_decoding_verifies_one_plus_k(self, k):
        assert batched_decode_query_len(make_config(num_speculative_tokens=k)) == 1 + k

    def test_per_batch_size_k_has_no_single_width(self):
        config = make_config(num_speculative_tokens=3)
        config.speculative_config.num_speculative_tokens_per_batch_size = [(1, 3), (8, 1)]
        assert batched_decode_query_len(config) == 1

    def test_variants_wider_than_a_step_are_dropped(self):
        b = SpyreAttnBucketer(
            make_config(max_num_seqs=128, max_num_batched_tokens=512, num_speculative_tokens=7)
        )
        widths = {v.num_seqs * v.verify_len for v in b.batched_decode_variants()}
        assert widths and max(widths) <= 512

    def test_variants_carry_the_one_verification_width(self):
        plain = SpyreAttnBucketer(make_config())
        spec = SpyreAttnBucketer(make_config(num_speculative_tokens=3))
        assert {v.verify_len for v in plain.batched_decode_variants()} == {1}
        assert {v.verify_len for v in spec.batched_decode_variants()} == {4}
        assert len(spec.batched_decode_variants()) == len(plain.batched_decode_variants())

    @pytest.mark.parametrize("k", [1, 2, 3, 5, 7])
    @pytest.mark.parametrize("num_seqs", [1, 2, 4, 5, 8, 32, 48])
    @pytest.mark.parametrize("blocks", [1, 2, 3, 32, 100])
    def test_verification_chunks_gather_whole_sticks(self, k, num_seqs, blocks):
        # Spyre gathers wrong rows for an int32 index that ends mid-stick, and dropping
        # padding rows after the gather is wrong at k = 2 and 5 too.
        verify_len = 1 + k
        width, chunks = batched_decode_chunking(num_seqs, blocks, verify_len)
        assert num_seqs * width * verify_len % 32 == 0
        assert width * chunks >= blocks

    @pytest.mark.parametrize("declare_pages", [False, True])
    def test_every_verification_variant_gathers_whole_sticks(self, declare_pages):
        from torch_spyre._inductor import config as ts_config

        # Restores the limits the bucketer sets.
        with ts_config.patch(min_reserved_dim_size=8, max_buckets=32):
            # gpt-oss: 3 pages of a 128-token window at k = 5, in one chunk.
            b = SpyreAttnBucketer(
                make_config(
                    max_model_len=8192, block_size=128, max_num_seqs=32, num_speculative_tokens=5
                ),
                declare_pages=declare_pages,
                sliding_window=128,
                kv_row=(8, 64),
            )
        variants = b.batched_decode_variants()
        assert {v.num_seqs for v in variants} >= {1, 2, 4, 8}
        for v in variants:
            assert v.num_seqs * v.blocks_per_chunk * v.verify_len % 32 == 0
        plan = b.batched_decode_plan(8, 3)
        assert plan is not None and (plan.blocks_per_chunk, plan.num_chunks) == (4, 1)

    def test_a_verification_already_on_whole_sticks_keeps_plain_decode_chunking(self):
        for num_seqs, blocks in [(8, 3), (8, 100), (16, 2), (1, 32)]:
            assert batched_decode_chunking(num_seqs, blocks, 4) == batched_decode_chunking(
                num_seqs, blocks
            )


class TestDeclaredPages:
    """The per-sequence kernels take a page range instead of the num_blocks bucket when it fits."""

    @pytest.fixture(autouse=True)
    def _restore_ts_limits(self):
        from torch_spyre._inductor import config as ts_config

        # Restores the limits the bucketer sets. Not monkeypatch: its undo deletes a
        # config-module entry, hiding it for later tests.
        with ts_config.patch(min_reserved_dim_size=8, max_buckets=32):
            yield

    def test_one_variant_per_query_bucket(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=2048), declare_pages=True, kv_row=NARROW_KV_ROW
        )
        variants = b.variants()
        assert {v.num_blocks for v in variants} == {b.blocks_buckets()[-1]}
        assert [v.padded_query_len for v in variants] == sorted(b.query_buckets, reverse=True)

    def test_page_range_spans_one_page_to_max_model_len(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=2048), declare_pages=True, kv_row=NARROW_KV_ROW
        )
        assert b.page_range == {"min": 1, "max": 2048 // BLOCK_SIZE, "granularity": 1}
        assert [b.find_declared_pages(n) for n in (1, 2, 7, 32)] == [1, 2, 7, 32]

    def test_prefill_page_counts_are_multiples_of_eight(self):
        from torch_spyre._inductor import config as ts_config

        b = SpyreAttnBucketer(
            make_config(max_model_len=31 * BLOCK_SIZE), declare_pages=True, kv_row=NARROW_KV_ROW
        )
        assert b.page_range is not None
        assert b.page_range["max"] == 31
        assert b.prefill_page_range == {"min": 8, "max": 32, "granularity": 8}
        assert ts_config.max_buckets >= 32
        assert [b.find_declared_pages(n, prefill=True) for n in (1, 8, 9, 17, 32)] == [
            8,
            8,
            16,
            24,
            32,
        ]

    def test_a_prefill_on_the_per_sequence_range_covers_two_pages(self):
        """Too short for multiples of eight, prefill takes the per-sequence range, but a
        one-page prefill still runs over two: one page lets its unused slots through."""
        b = SpyreAttnBucketer(
            make_config(max_model_len=2 * BLOCK_SIZE), declare_pages=True, kv_row=NARROW_KV_ROW
        )
        assert b.page_range == {"min": 1, "max": 2, "granularity": 1}
        assert b.prefill_page_range == b.page_range
        assert b.find_declared_pages(1, prefill=True) == 2
        assert b.find_declared_pages(1) == 1

    def test_a_one_page_context_keeps_the_bucket(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=BLOCK_SIZE), declare_pages=True, kv_row=NARROW_KV_ROW
        )
        assert b.page_range is None
        assert {v.num_blocks for v in b.variants()} == {1}

    def test_max_buckets_grows_to_cover_max_model_len(self):
        from torch_spyre._inductor import config as ts_config

        b = SpyreAttnBucketer(
            make_config(max_model_len=32768), declare_pages=True, kv_row=NARROW_KV_ROW
        )
        assert b.page_range == {"min": 1, "max": 32768 // BLOCK_SIZE, "granularity": 1}
        assert ts_config.max_buckets == 32768 // BLOCK_SIZE

    def test_exported_torch_spyre_limits_leave_the_ranges_unchanged(self, monkeypatch):
        """The plugin sets the floor and the cap itself, exported or not."""
        from torch_spyre._inductor import config as ts_config

        monkeypatch.setenv("MIN_RESERVED_DIM_SIZE", "8")
        monkeypatch.setenv("MAX_BUCKETS", "32")
        # 128 sequences: the bucket above shared_slot_seqs keeps a per-bucket chunk range.
        b = SpyreAttnBucketer(
            make_config(max_model_len=33 * BLOCK_SIZE, max_num_seqs=128),
            declare_pages=True,
            kv_row=NARROW_KV_ROW,
        )
        assert b.page_range == {"min": 1, "max": 33, "granularity": 1}
        assert b.prefill_page_range == {"min": 8, "max": 40, "granularity": 8}
        assert b.shared_slot_chunk_range["min"] == 1
        assert set(b._chunk_ranges) == {128}
        assert all(r["min"] == 1 for r in b._chunk_ranges.values())
        assert (ts_config.min_reserved_dim_size, ts_config.max_buckets) == (1, 40)

    def test_without_declare_pages_keeps_the_buckets(self):
        b = SpyreAttnBucketer(make_config(max_model_len=2048))
        assert b.page_range is None


class TestDynamicChunks:
    """Batched decode takes a chunk range instead of the num_blocks bucket, one chunk included."""

    @pytest.fixture(autouse=True)
    def _declarable(self, monkeypatch):
        from torch_spyre._inductor import config as ts_config

        # The per-bucket kernels; TestSharedSlotDecode covers the shared-slot kernels that
        # replace them.
        use_per_bucket_decode(monkeypatch)
        # Restores the limits the bucketer sets. Not monkeypatch: its undo deletes a
        # config-module entry, hiding it for later tests.
        with ts_config.patch(min_reserved_dim_size=8, max_buckets=32):
            yield

    def test_one_variant_covers_every_context_a_single_chunk_included(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192), declare_pages=True, kv_row=NARROW_KV_ROW
        )
        max_pages = 8192 // BLOCK_SIZE
        for num_seqs in b.num_seqs_buckets:
            width = 32 // num_seqs
            (variant,) = [v for v in b.batched_decode_variants() if v.num_seqs == num_seqs]
            assert variant.dynamic_chunks
            assert (variant.blocks_per_chunk, variant.num_chunks) == (width, max_pages // width)
            for nb in (1, width, width + 1, 3 * width - 1, max_pages):
                plan = b.batched_decode_plan(num_seqs, nb)
                assert plan is not None
                assert plan.chunk_range == {"min": 1, "max": max_pages // width, "granularity": 1}
                assert plan.blocks_per_chunk == width
                assert (plan.num_chunks - 1) * width < nb <= plan.num_chunks * width

    def test_a_batch_size_whose_context_fits_one_chunk_keeps_the_buckets(self):
        # 32 pages: one full chunk at one sequence, two at two sequences.
        b = SpyreAttnBucketer(
            make_config(max_model_len=2048), declare_pages=True, kv_row=NARROW_KV_ROW
        )
        variants = [v for v in b.batched_decode_variants() if v.num_seqs == 1]
        assert not any(v.dynamic_chunks for v in variants)
        assert {v.num_blocks for v in variants} == set(b.blocks_buckets())
        assert any(v.dynamic_chunks for v in b.batched_decode_variants() if v.num_seqs == 2)

    def test_without_a_page_range_batched_decode_keeps_the_buckets(self):
        b = SpyreAttnBucketer(make_config(max_model_len=8192))
        assert b.page_range is None
        assert not any(v.dynamic_chunks for v in b.batched_decode_variants())
        plan = b.batched_decode_plan(4, 100)
        assert plan is not None and plan.chunk_range is None


@pytest.mark.parametrize(
    ("blocks", "chunks", "slots"),
    [
        ([256] * 3, 26, [11, 11, 10]),
        ([256] * 5, 43, [7, 7, 6, 6, 6]),
        ([256] * 10, 86, [4, 4] + [3] * 8),
        ([13] * 5, 3, [7, 7, 6, 6, 6]),
        ([235, 5, 5, 5, 5], 9, [28, 1, 1, 1, 1]),
        ([256] + [8] * 31, 256, [1] * 32),
        ([3], 1, [3]),
        ([33], 2, [32]),
        # The spare slots go to the 4-block sequences (4 chunks), not the 6-block one (3).
        ([6] + [4] * 16, 4, [2] + [2] * 14 + [1] * 2),
    ],
)
def test_share_block_slots_takes_the_fewest_chunks(blocks, chunks, slots):
    """Spare block slots are dealt evenly to the sequences that take all the chunks, at most one
    per block; the call still takes the fewest chunks, which no slot assignment can lower."""
    assert share_block_slots(blocks, 32) == (chunks, slots)
    assert sum(slots) <= 32 and all(1 <= s <= b for b, s in zip(blocks, slots, strict=True))
    assert max(-(-b // s) for b, s in zip(blocks, slots, strict=True)) == chunks
    assert chunks == 1 or sum(-(-b // (chunks - 1)) for b in blocks) > 32


@pytest.mark.parametrize("num_seqs", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("blocks", [1, 7, 32, 100, 256])
def test_share_block_slots_matches_the_per_bucket_chunks_of_a_uniform_batch(num_seqs, blocks):
    assert (
        share_block_slots([blocks] * num_seqs, 32)[0]
        == batched_decode_chunking(num_seqs, blocks)[1]
    )


class TestSharedSlotDecode:
    """Up to shared_slot_seqs decode sequences share two kernels instead of per-bucket ones.

    At 32 slots unless a test says otherwise; TestSharedSlotWidth covers the slot count."""

    @pytest.fixture(autouse=True)
    def _declarable(self, monkeypatch):
        from torch_spyre._inductor import config as ts_config

        # The derived range, without the default chunk cap; TestSharedSlotChunkCap covers it.
        monkeypatch.setenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", "0")
        envs.clear_env_cache()

        # Restores the limits the bucketer sets. Not monkeypatch: its undo deletes a
        # config-module entry, hiding it for later tests.
        with ts_config.patch(min_reserved_dim_size=8, max_buckets=32):
            yield

    def test_one_shared_slot_kernel_replaces_every_bucket_up_to_its_sequence_limit(self):
        # 128 pages; 8 sequences of 4 block slots each need 32 chunks at max_model_len.
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192), declare_pages=True, kv_row=WIDE_KV_ROW
        )
        assert b.shared_slot_seqs == 8
        assert b.shared_slot_chunk_range == {"min": 1, "max": 32, "granularity": 1}
        assert [
            (
                v.num_seqs,
                v.num_blocks,
                v.blocks_per_chunk,
                v.num_chunks,
                v.dynamic_chunks,
                v.shared_slots,
            )
            for v in b.shared_slot_variants()
        ] == [(8, 128, 32, 32, True, True)]
        assert b.batched_decode_variants() == []
        # One chunk runs on the same kernel.
        assert b.shared_slot_plan([3, 3]) == (1, b.shared_slot_chunk_range, [3, 3])
        assert b.shared_slot_plan([33]) == (2, b.shared_slot_chunk_range, [32])
        assert b.page_range == {"min": 1, "max": 128, "granularity": 1}

    def test_buckets_above_the_sequence_limit_keep_their_kernels(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192, max_num_seqs=128),
            declare_pages=True,
            kv_row=WIDE_KV_ROW,
        )
        assert b.shared_slot_seqs == 32
        # 32 sequences of 128 pages, one block slot each.
        assert b.shared_slot_chunk_range == {"min": 1, "max": 128, "granularity": 1}
        assert {v.num_seqs for v in b.batched_decode_variants()} == {64, 128}
        assert b.shared_slot_plan([1] * 33) is None

    def test_one_call_serves_every_batch_up_to_the_sequence_limit(self):
        # 32 slots for 32 sequences of 128 pages: 128 chunks at max_model_len.
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192, max_num_seqs=32), declare_pages=True, kv_row=WIDE_KV_ROW
        )
        assert b.shared_slot_chunk_range == {"min": 1, "max": 128, "granularity": 1}
        assert [(v.num_seqs, v.num_blocks, v.num_chunks) for v in b.shared_slot_variants()] == [
            (32, 128, 128)
        ]
        assert b.shared_slot_plan([128] * 32).num_chunks == 128
        assert b.shared_slot_plan([128] * 31 + [1]).num_chunks == 128

    @pytest.mark.parametrize(
        "blocks", [[1], [32], [33], [128], [128] * 8, [100, 3, 3], [5] * 6 + [128], [0, 2]]
    )
    def test_every_batch_up_to_the_sequence_limit_runs_a_recorded_shared_slot_kernel(self, blocks):
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192), declare_pages=True, kv_row=WIDE_KV_ROW
        )
        shape = b.shared_slot_plan(blocks)
        assert shape is not None
        chunks, slots = share_block_slots([max(1, n) for n in blocks], 32)
        assert shape.slots == slots
        assert shape.chunk_range == b.shared_slot_chunk_range
        assert shape.num_chunks == chunks <= b.shared_slot_chunk_range["max"]

    @pytest.mark.parametrize(
        ("k", "kv_row", "seqs"),
        [(5, NARROW_KV_ROW, 8), (3, NARROW_KV_ROW, 16), (5, WIDE_KV_ROW, 4), (15, WIDE_KV_ROW, 2)],
    )
    def test_verification_shares_slots_up_to_one_output_row_per_slot(self, k, kv_row, seqs):
        b = SpyreAttnBucketer(
            make_config(
                max_model_len=8192,
                max_num_seqs=32,
                max_num_batched_tokens=2048,
                num_speculative_tokens=k,
            ),
            declare_pages=True,
            kv_row=kv_row,
        )
        assert b.shared_slot_seqs == seqs
        (shared,) = b.shared_slot_variants()
        assert (shared.num_seqs, shared.verify_len) == (seqs, 1 + k)
        assert seqs * (1 + k) <= b.shared_slots
        # Larger batches keep their own kernels, at the same width.
        assert {v.num_seqs for v in b.batched_decode_variants()} == {
            n for n in b.num_seqs_buckets if n > seqs
        }
        assert b.shared_slot_plan([1] * seqs) is not None
        assert b.shared_slot_plan([1] * (seqs + 1)) is None

    def test_a_chunk_cap_never_splits_a_verification(self, monkeypatch):
        monkeypatch.setenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", "4")
        envs.clear_env_cache()
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192, num_speculative_tokens=5),
            declare_pages=True,
            kv_row=NARROW_KV_ROW,
        )
        assert b.shared_slot_chunk_range == {"min": 1, "max": 16, "granularity": 1}
        assert not b.splits_shared_slot_calls
        assert b.shared_slot_plan([128] * 8).num_chunks == 16

    @pytest.mark.parametrize("why", ["gather_wider_than_a_step", "wider_than_the_slots"])
    def test_a_verification_the_slots_cannot_hold_keeps_per_bucket_kernels(self, why):
        step = {"gather_wider_than_a_step": 256, "wider_than_the_slots": 8192}[why]
        k = {"gather_wider_than_a_step": 5, "wider_than_the_slots": 64}[why]
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192, max_num_batched_tokens=step, num_speculative_tokens=k),
            declare_pages=True,
            kv_row=NARROW_KV_ROW,
        )
        assert b.shared_slot_seqs is None
        assert {v.num_seqs for v in b.batched_decode_variants()} == set(b.num_seqs_buckets)

    @pytest.mark.parametrize("why", ["no_pages", "one_chunk_count"])
    def test_without_shared_slots_every_bucket_keeps_its_kernels(self, why):
        max_model_len = 8192
        if why == "one_chunk_count":
            # 4 pages: 8 sequences of 4 block slots each always fit one chunk, so a range would
            # hold that one count.
            max_model_len = 256
        b = SpyreAttnBucketer(
            make_config(max_model_len=max_model_len),
            declare_pages=why != "no_pages",
            kv_row=WIDE_KV_ROW,
        )
        assert b.shared_slot_seqs is None
        assert b.shared_slot_variants() == []
        assert b.shared_slot_plan([1]) is None
        assert {v.num_seqs for v in b.batched_decode_variants()} == set(b.num_seqs_buckets)


@pytest.mark.parametrize(
    ("num_kv_heads", "head_size", "slots"),
    [
        (1, 128, 64),  # granite-8b at TP4/TP8
        (2, 128, 64),
        (8, 128, 64),  # granite-8b at TP1: the widest row measured faster at two pages
        (4, 256, 64),
        (8, 256, 32),  # the sliding-window row of gemma-4 at TP1, were it full attention
        (16, 128, 32),
    ],
)
def test_shared_block_slots_take_two_pages_per_core_while_the_kv_row_fits(
    num_kv_heads, head_size, slots
):
    assert shared_block_slots(num_kv_heads, head_size) == slots


@pytest.mark.parametrize(("num_pages", "slots"), [(None, 64), (65, 64), (64, 32), (33, 32)])
def test_shared_block_slots_stay_below_the_kv_cache_pages(num_pages, slots):
    """A chunk gathers one page per slot, and a gather of the whole cache faults the device."""
    assert shared_block_slots(*NARROW_KV_ROW, num_pages=num_pages) == slots


class TestSharedSlotWidth:
    """The shared-slot chunk takes the layer group's slot count."""

    @pytest.fixture(autouse=True)
    def _declarable(self, monkeypatch):
        from torch_spyre._inductor import config as ts_config

        # The derived range, without the default chunk cap; TestSharedSlotChunkCap covers it.
        monkeypatch.setenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", "0")
        envs.clear_env_cache()

        with ts_config.patch(min_reserved_dim_size=8, max_buckets=32):
            yield

    def test_64_slots_halve_the_chunks_and_the_range(self):
        cfg = make_config(max_model_len=32768, max_num_seqs=32)
        # Two pages per core for the narrow row, one for the wide one.
        two = SpyreAttnBucketer(cfg, declare_pages=True, kv_row=NARROW_KV_ROW)
        one = SpyreAttnBucketer(cfg, declare_pages=True, kv_row=WIDE_KV_ROW)
        assert (two.shared_slots, one.shared_slots) == (64, 32)
        assert (two.shared_slot_seqs, one.shared_slot_seqs) == (32, 32)
        # 32 sequences of 512 pages, two block slots or one each.
        assert two.shared_slot_chunk_range["max"] == 256
        assert one.shared_slot_chunk_range["max"] == 512
        blocks = [256, 64, 16, 8, 8]
        two_plan, one_plan = two.shared_slot_plan(blocks), one.shared_slot_plan(blocks)
        assert two_plan.num_chunks == share_block_slots(blocks, 64)[0]
        assert one_plan.num_chunks == share_block_slots(blocks, 32)[0]
        assert two_plan.num_chunks < one_plan.num_chunks
        variant = two.shared_slot_variants()[0]
        assert (variant.blocks_per_chunk, variant.num_chunks) == (64, 256)

    def test_a_kv_cache_of_64_pages_or_fewer_takes_32_slots(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=2048, max_num_seqs=32),
            declare_pages=True,
            kv_row=NARROW_KV_ROW,
            kv_pages=64,
        )
        assert (b.shared_slots, b.shared_slot_seqs) == (32, 32)

    def test_a_kv_cache_no_larger_than_32_slots_gets_no_shared_slot_kernel(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192, max_num_seqs=32),
            declare_pages=True,
            kv_row=NARROW_KV_ROW,
            kv_pages=32,
        )
        assert b.shared_slot_seqs is None
        assert b.shared_slot_variants() == []
        # Every batch size keeps its per-bucket kernel instead.
        assert set(b._chunk_ranges) == set(b.num_seqs_buckets)

    def test_a_page_range_needs_the_kv_row(self):
        with pytest.raises(AssertionError, match="declare_pages needs the KV row"):
            SpyreAttnBucketer(make_config(), declare_pages=True)

    def test_up_to_64_sequences_share_one_call(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192, max_num_seqs=64),
            declare_pages=True,
            kv_row=NARROW_KV_ROW,
        )
        assert b.shared_slot_seqs == 64
        assert b.shared_slot_plan([1] * 64) is not None
        assert b.shared_slot_plan([1] * 65) is None


class TestSharedSlotChunkCap:
    """``SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS`` sets the shared-slot kernel's chunk range."""

    @pytest.fixture(autouse=True)
    def _declarable(self):
        from torch_spyre._inductor import config as ts_config

        with ts_config.patch(min_reserved_dim_size=8, max_buckets=32):
            yield

    @staticmethod
    def _bucketer(monkeypatch, cap):
        if cap is None:
            monkeypatch.delenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", raising=False)
        else:
            monkeypatch.setenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", str(cap))
        envs.clear_env_cache()
        # 512 pages; 32 sequences of 2 block slots each need 256 chunks at max_model_len.
        return SpyreAttnBucketer(
            make_config(max_model_len=32768, max_num_seqs=32),
            declare_pages=True,
            kv_row=NARROW_KV_ROW,
        )

    def test_unset_caps_the_range_at_32(self, monkeypatch):
        b = self._bucketer(monkeypatch, None)
        assert b.shared_slot_chunk_range == {"min": 1, "max": 32, "granularity": 1}
        assert b.splits_shared_slot_calls

    @pytest.mark.parametrize("cap", [0, -1])
    def test_0_or_below_derives_the_range_from_max_model_len_and_max_num_seqs(
        self, monkeypatch, cap
    ):
        b = self._bucketer(monkeypatch, cap)
        assert b.shared_slot_chunk_range == {"min": 1, "max": 256, "granularity": 1}
        assert not b.splits_shared_slot_calls

    @pytest.mark.parametrize("cap", [32, 64])
    def test_a_cap_sets_the_range_and_splits_the_batches_past_it(self, monkeypatch, cap):
        b = self._bucketer(monkeypatch, cap)
        assert b.shared_slot_chunk_range == {"min": 1, "max": cap, "granularity": 1}
        assert b.splits_shared_slot_calls
        # Recorded at the most chunks one call runs: 32 sequences of 2 slots each.
        (variant,) = b.shared_slot_variants()
        assert (variant.num_blocks, variant.num_chunks) == (2 * cap, cap)
        blocks = [512] * 32
        assert b.shared_slot_plan(blocks) is None
        groups = b.shared_slot_call_groups(blocks, 0)
        assert sorted(i for g in groups for i in g) == list(range(32))
        # A call covers cap * 64 pages: cap // 8 sequences of 512.
        assert {len(g) for g in groups} == {cap // 8}
        assert all(b.shared_slot_plan([blocks[i] for i in g]).num_chunks <= cap for g in groups)

    def test_a_split_spreads_long_sequences_over_the_calls(self, monkeypatch):
        envs.clear_env_cache()
        # 32 slots of 128 pages, at most 32 chunks per call.
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192, max_num_seqs=32),
            declare_pages=True,
            kv_row=WIDE_KV_ROW,
        )
        assert b.shared_slots == 32
        blocks = [128] * 3 + [8] * 29
        assert b.shared_slot_plan(blocks) is None

        def cost(groups):
            plans = [b.shared_slot_plan([blocks[i] for i in g]) for g in groups]
            assert all(p is not None for p in plans)
            return sum(p.num_chunks for p in plans) + 2 * len(groups)

        groups = b.shared_slot_call_groups(blocks, 2)
        assert sorted(i for g in groups for i in g) == list(range(32))
        # First fit packs two long sequences with 21 short ones into a 32-chunk call and runs
        # 32 + 3 chunks. The trip split spreads the long ones and runs 13 + 11.
        assert sorted(b.shared_slot_plan([blocks[i] for i in g]).num_chunks for g in groups) == [
            11,
            13,
        ]
        assert cost(groups) == 28
        assert all(any(i < 3 for i in g) for g in groups)

    def test_a_cap_above_the_derived_range_leaves_it(self, monkeypatch):
        b = self._bucketer(monkeypatch, 1000)
        assert b.shared_slot_chunk_range["max"] == 256
        assert not b.splits_shared_slot_calls

    def test_a_cap_below_one_sequence_is_raised_to_it(self, monkeypatch):
        # One sequence of 512 pages needs 8 chunks of 64 slots, and no call splits it.
        b = self._bucketer(monkeypatch, 4)
        assert b.shared_slot_chunk_range["max"] == 8
        assert b.shared_slot_plan([512]) is not None

    def test_per_bucket_chunk_ranges_cover_only_the_batch_sizes_above_it(self, monkeypatch):
        envs.clear_env_cache()
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192, max_num_seqs=128),
            declare_pages=True,
            kv_row=NARROW_KV_ROW,
        )
        assert b.shared_slot_seqs == 64
        assert set(b._chunk_ranges) == {128}


class TestSlidingWindowPages:
    """A sliding window ends the page ranges at the pages its queries' windows touch."""

    @pytest.fixture(autouse=True)
    def _restore_ts_limits(self):
        from torch_spyre._inductor import config as ts_config

        # Restores the limits the bucketer sets. Not monkeypatch: its undo deletes a
        # config-module entry, hiding it for later tests.
        with ts_config.patch(min_reserved_dim_size=8, max_buckets=32):
            yield

    def test_the_window_and_the_query_width_bound_the_pages(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192),
            declare_pages=True,
            sliding_window=128,
            kv_row=NARROW_KV_ROW,
        )
        # A one-token window spans 128 positions over 64-token pages, plus one for a start
        # off a page boundary; the widest query's windows 128 + 512 - 1.
        assert b.page_range == {"min": 1, "max": 3, "granularity": 1}
        assert b.prefill_page_range == {"min": 1, "max": 11, "granularity": 1}
        assert [b.find_declared_pages(n, prefill=True) for n in (1, 3, 9, 11)] == [2, 3, 9, 11]

    def test_a_verification_window_bounds_the_decode_pages(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192, num_speculative_tokens=3),
            declare_pages=True,
            sliding_window=128,
            kv_row=NARROW_KV_ROW,
        )
        # Four verification rows' windows span 128 + 4 - 1 positions: one page past a
        # one-token window's 3, or the batched kernel has no bucket for them.
        assert b.page_range == {"min": 1, "max": 4, "granularity": 1}
        assert max(v.num_blocks for v in b.batched_decode_variants()) == 4
        assert b.find_batched_blocks_bucket(4, b.num_seqs_buckets[-1]) is not None

    def test_a_window_wider_than_the_context_walks_the_context(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=2048),
            declare_pages=True,
            sliding_window=100_000,
            kv_row=NARROW_KV_ROW,
        )
        assert b.page_range is not None and b.prefill_page_range is not None
        assert b.page_range["max"] == b.prefill_page_range["max"] == 2048 // BLOCK_SIZE

    def test_each_query_bucket_records_at_the_end_of_its_range(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192, max_num_batched_tokens=2048),
            declare_pages=True,
            sliding_window=128,
            kv_row=NARROW_KV_ROW,
        )
        # 128 + 2048 - 1 positions span 35 pages.
        assert [(v.padded_query_len, v.num_blocks) for v in b.variants()] == [
            (2048, 35),
            (1536, 35),
            (1024, 35),
            (512, 35),
            (1, 3),
        ]

    def test_the_shared_slot_kernel_counts_chunks_up_to_a_one_token_window(self):
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192),
            declare_pages=True,
            sliding_window=1024,
            kv_row=NARROW_KV_ROW,
        )
        # 1024 / 64 + 1 pages: eight sequences of 8 block slots each fill 3 chunks.
        assert b.shared_slot_seqs == 8
        assert b.shared_slot_chunk_range == {"min": 1, "max": 3, "granularity": 1}
        assert [(v.num_seqs, v.num_blocks, v.num_chunks) for v in b.shared_slot_variants()] == [
            (8, 17, 3)
        ]

    def test_batched_decode_counts_chunks_up_to_a_one_token_window(self, monkeypatch):
        use_per_bucket_decode(monkeypatch)
        b = SpyreAttnBucketer(
            make_config(max_model_len=8192),
            declare_pages=True,
            sliding_window=1024,
            kv_row=NARROW_KV_ROW,
        )
        # 1024 / 64 + 1 pages: one chunk at one sequence, five of four pages at eight.
        assert [
            (v.num_seqs, v.num_blocks, v.dynamic_chunks) for v in b.batched_decode_variants()
        ] == [
            (8, 17, True),
            (4, 17, True),
            (2, 17, True),
            (1, 17, False),
        ]
        plan = b.batched_decode_plan(8, 3)
        assert plan is not None
        assert plan.chunk_range == {"min": 1, "max": 5, "granularity": 1}
        assert plan.num_chunks == 1
        assert b.batched_decode_plan(8, 18) is None

    def test_without_a_page_range_a_window_pads_to_its_pages(self):
        """Without a range a decode pads to a one-token window's pages, and a prefill to the
        widest query's."""
        b = SpyreAttnBucketer(make_config(), sliding_window=128)
        assert b.page_range is None and b.prefill_page_range is None
        assert (b.blocks_buckets(), b.blocks_buckets(prefill=True)) == ([3], [11])
        assert (b.find_blocks_bucket(1), b.find_blocks_bucket(1, prefill=True)) == (3, 11)
        assert b.find_blocks_bucket(4) is None
        assert [(v.padded_query_len, v.num_blocks) for v in b.variants()] == [(512, 11), (1, 3)]

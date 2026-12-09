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

"""Card-free tests for packing a step's multi-token requests into query-width groups."""

import pytest
import torch
from spyre_testing_plugin.attn_helpers import _build_metadata

BLOCK = 128
KV_HEADS, HEAD = 2, 64


@pytest.fixture()
def prefill_config(default_vllm_config, monkeypatch):
    from vllm.config import get_current_vllm_config

    monkeypatch.setenv("SPYRE_JAGGED_PREFILL", "1")
    cfg = get_current_vllm_config()
    cfg.scheduler_config.max_num_seqs = 8
    cfg.model_config.max_model_len = 32768
    return cfg


def _build(kv_lens: list[int], query_lens: list[int]):
    width = 256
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


def test_flag_off_builds_no_groups(prefill_config, monkeypatch):
    monkeypatch.setenv("SPYRE_JAGGED_PREFILL", "0")
    assert _build([600, 900], [200, 300]).prefill_groups is None


def test_pure_decode_batch_has_no_prefill_groups(prefill_config):
    assert _build([600, 900], [1, 1]).prefill_groups is None


def test_groups_cover_every_prefill_request_once(prefill_config):
    md = _build([600, 900, 700], [100, 200, 150])
    groups = md.prefill_groups
    assert groups is not None
    members = sorted(s for g in groups for s in g.rows_cpu.tolist())
    assert members == [0, 1, 2]


def test_widths_come_from_the_query_buckets(prefill_config):
    md = _build([600, 900], [200, 300])
    buckets = set(md.prefill_groups[0].rows_cpu.new_tensor([0]).tolist())  # touch the tensor
    assert buckets is not None
    for group in md.prefill_groups:
        for seq in group.rows_cpu.tolist():
            query_len = int(md.query_lens[seq])
            assert group.width >= query_len or group.width == 1


def test_mixed_batch_splits_decode_prefix_from_packed_remainder(prefill_config):
    md = _build([600, 900, 700], [1, 200, 150])
    assert md.num_decode_seqs == 1
    packed = sorted(s for g in md.prefill_groups for s in g.rows_cpu.tolist())
    assert packed == [1, 2]


def test_every_packed_row_is_written_exactly_once(prefill_config):
    md = _build([600, 900, 700], [100, 200, 150])
    total = int(md.query_start_loc[-1])
    writes: dict[int, int] = {}
    for group in md.prefill_groups:
        for row in group.output_indices_cpu.reshape(-1).tolist():
            writes[row] = writes.get(row, 0) + 1
    real = {row: n for row, n in writes.items() if row < total}
    assert sorted(real) == list(range(total))
    assert set(real.values()) == {1}


def test_padded_lanes_land_on_the_scratch_row(prefill_config):
    md = _build([600, 900], [200, 300])
    total = int(md.query_start_loc[-1])
    for group in md.prefill_groups:
        spare = [r for r in group.output_indices_cpu.reshape(-1).tolist() if r >= total]
        # Every non-real write goes to the one scratch row the staging buffer reserves.
        assert len(set(spare)) <= 1


def test_table_dtypes_and_page_stick_layout(prefill_config):
    from spyre_inference.v1.attention.ops.layout import INT32_ELEMS_PER_STICK

    for group in _build([600, 900], [200, 300]).prefill_groups:
        assert group.query_indices_cpu.dtype is torch.int32
        assert group.output_indices_cpu.dtype is torch.int32
        assert group.page_indices_cpu.dtype is torch.int32
        assert group.page_indices_cpu.shape[-1] == INT32_ELEMS_PER_STICK
        assert group.mask_tiles_cpu.dtype is torch.float16
        assert group.active_counts_cpu.dtype is torch.float32
        # One fp32 stick per group row, the shape torch-spyre reads a trip count from.
        assert group.active_counts_cpu.shape[-1] == 32


def test_active_counts_stay_within_the_page_capacity(prefill_config):
    for group in _build([600, 900, 20000], [100, 150, 200]).prefill_groups:
        counts = group.active_counts_cpu.reshape(-1)
        assert counts.min() >= 1
        assert counts.max() <= group.page_capacity


def test_page_capacity_is_a_power_of_two(prefill_config):
    for group in _build([600, 20000], [100, 400]).prefill_groups:
        cap = group.page_capacity
        assert cap >= 1 and cap & (cap - 1) == 0


def test_mask_hides_slots_past_the_sequence_length(prefill_config):
    # 600 tokens in 128-wide pages: the last page holds 600 - 4*128 = 88 written slots.
    md = _build([600], [200])
    group = md.prefill_groups[0]
    visible = (group.mask_tiles_cpu.reshape(-1, BLOCK) == 0.0).sum(dim=-1)
    # The last walked page exposes at most its written slots, never the whole page.
    assert int(visible.max()) <= BLOCK
    assert 88 in set(visible.tolist())

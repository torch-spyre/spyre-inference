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

"""Pure verification batches run on the shared-slot batched decode kernel."""

from types import SimpleNamespace

import torch
from spyre_testing_plugin.attn_helpers import _build_metadata

BLOCK = 128
KV_HEADS, HEAD = 2, 64


def _build(query_len: int, num_seqs: int):
    seq_lens = torch.tensor([2000] * num_seqs, dtype=torch.int32)
    query_start_loc = torch.arange(
        0, (num_seqs + 1) * query_len, query_len, dtype=torch.int32
    )
    block_table = torch.arange(num_seqs * 16, dtype=torch.int32).reshape(num_seqs, 16)
    return _build_metadata(
        num_query_heads=8,
        num_kv_heads=KV_HEADS,
        head_size=HEAD,
        block_size=BLOCK,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        block_table=block_table,
        slot_mapping=torch.arange(num_seqs * query_len, dtype=torch.int64),
    )


def test_pure_verify_batch_is_flattened_onto_shared_slots(default_vllm_config):
    from vllm.config import get_current_vllm_config

    cfg = get_current_vllm_config()
    cfg.scheduler_config.max_num_seqs = 32
    cfg.model_config.max_model_len = 32768
    cfg.speculative_config = SimpleNamespace(  # ty: ignore[invalid-assignment]
        num_speculative_tokens=2, max_num_new_slots_for_drafting=0
    )

    md = _build(query_len=3, num_seqs=4)

    assert md.verify_batch
    assert md.verify_query_len == 3
    assert md.padded_num_seqs == 1
    assert md.shared_slot_seqs == 32
    assert md.slot_onehot_cpu is not None
    assert md.slot_onehot_cpu.shape[1] == md.shared_slot_seqs
    assert md.chunk_page_ids_cpu is not None
    assert md.chunk_page_ids_cpu.shape[0] == md.padded_batch_blocks

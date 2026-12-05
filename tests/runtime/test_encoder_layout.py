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

"""The encoder body's tile layout and its pooling row selections.

``prepare_inputs`` lays packed tokens out with every request on a 64-row tile boundary;
packed-order pooling re-compacts the layout, while CLS selects each request's start row.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
from vllm.model_executor.layers.pooler.seqwise.poolers import SequencePooler
from vllm.pooling_params import PoolingParams
from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates

from spyre_inference.models.bert import SpyreBertEmbedding
from spyre_inference.models.roberta import SpyreRobertaEmbedding
from spyre_inference.v1.pool.encoder_grid import (
    direct_cls_pooling,
    pool_rows_for,
    unpad_encoder_rows,
)
from spyre_inference.v1.pool.spyre_pooler import SpyreCLSPool, SpyreMeanPool
from spyre_inference.v1.worker.encoder_grid import expand_body_to_rows
from spyre_inference.v1.worker.spyre_shape_bucketer import (
    EncoderRows,
    encoder_tile_rows,
    expand_packed_to_rows,
    expand_token_types_to_rows,
)

LAYOUTS = [[7, 1, 63], [64, 65, 1], [130], [1] * 8]


@pytest.mark.parametrize("query_lens", LAYOUTS)
def test_expand_then_gather_round_trips(query_lens):
    """Laying out and gathering the dense rows back is the identity on real tokens."""
    layout = EncoderRows.tiles(query_lens, 512)
    total = sum(query_lens)
    ids = torch.arange(1, total + 1)
    positions = torch.cat([torch.arange(n) for n in query_lens])
    laid_ids, laid_pos = expand_packed_to_rows(ids, positions, layout)
    rows = torch.tensor(layout.dense_rows())
    assert torch.equal(laid_ids[rows], ids) and torch.equal(laid_pos[rows], positions)


@pytest.mark.parametrize("query_lens", LAYOUTS)
def test_embeds_gather_lands_every_token_on_its_row(query_lens):
    layout = EncoderRows.tiles(query_lens, 512)
    source = torch.tensor(layout.source_rows())
    rows = torch.tensor(layout.dense_rows())
    assert torch.equal(source[rows], torch.arange(sum(query_lens)))
    assert source.shape == (512,)


def test_expand_body_to_rows_lays_out_ids_and_keeps_embeds():
    query_lens = [7, 1, 63]
    layout = EncoderRows.tiles(query_lens, 256)
    total = sum(query_lens)
    # Upstream hands over the whole padded body; only the first `total` rows are real.
    ids = torch.arange(1, total + 9, dtype=torch.int64)
    positions = torch.cat([torch.arange(n, dtype=torch.int64) for n in query_lens + [8]])
    embeds = torch.zeros(1)

    laid_ids, laid_embeds, laid_pos = expand_body_to_rows(
        ids, embeds, positions, layout, pad_token_id=9, position_offset=2
    )

    want_ids, want_pos = expand_packed_to_rows(
        ids[:total], positions[:total], layout, pad_token_id=9, position_offset=2
    )
    assert torch.equal(laid_ids, want_ids) and torch.equal(laid_pos, want_pos)
    assert laid_embeds is embeds


def test_expand_body_to_rows_gathers_embeds_without_ids():
    """Multimodal pooling preprocesses straight to embeddings; those move instead."""
    query_lens = [7, 1, 63]
    layout = EncoderRows.tiles(query_lens, 256)
    total = sum(query_lens)
    embeds = torch.arange(1, total + 9, dtype=torch.float16).unsqueeze(1).expand(-1, 8)
    positions = torch.cat([torch.arange(n, dtype=torch.int64) for n in query_lens + [8]])

    laid_ids, laid_embeds, laid_pos = expand_body_to_rows(
        None, embeds, positions, layout, pad_token_id=9, position_offset=0
    )

    assert laid_ids is None and laid_embeds is not None
    rows = layout.dense_rows()
    assert torch.equal(laid_embeds[rows], embeds[:total])
    assert torch.equal(laid_pos[rows], positions[:total])


def test_block_slot_layout_starts_every_request_on_a_tile_boundary():
    """Requests sit at the next 64-row boundary, their pad rows continue their positions,
    and the rows past the last request restart every tile, so every position stays below
    the aligned model length."""
    query_lens = [70, 1, 64]
    layout = EncoderRows.tiles(query_lens, 320)
    assert layout.starts == (0, 128, 192)
    assert layout.span_ends() == [128, 192, 256]
    assert encoder_tile_rows(query_lens) == 256
    ids = torch.arange(1, sum(query_lens) + 1)
    positions = torch.cat([torch.arange(n) for n in query_lens])

    got_ids, got_pos = expand_packed_to_rows(
        ids, positions, layout, pad_token_id=0, position_offset=2
    )

    rows = layout.dense_rows()
    assert torch.equal(got_ids[rows], ids) and torch.equal(got_pos[rows], positions + 2)
    assert got_pos[70:128].tolist() == list(range(72, 130))
    assert got_pos[256:].tolist() == list(range(2, 66))
    assert (got_ids[70:128] == 0).all() and (got_ids[256:] == 0).all()
    assert layout.source_rows()[128] == 70 and not layout.is_packed()
    assert EncoderRows.tiles([64, 128], 256).is_packed()


def test_a_step_past_the_body_is_rejected():
    with pytest.raises(ValueError, match="need 384 rows"):
        EncoderRows.tiles([65, 65, 65], 320)


def test_empty_batch_yields_no_rows():
    layout = EncoderRows.tiles([], 128)
    assert layout.dense_rows() == [] and layout.is_packed()


@pytest.mark.parametrize("query_lens", LAYOUTS)
def test_token_types_follow_the_same_rows_as_the_ids(query_lens):
    layout = EncoderRows.tiles(query_lens, 512)
    types = torch.cat([torch.arange(n) % 2 for n in query_lens])
    laid = expand_token_types_to_rows(types, layout)
    rows = torch.tensor(layout.dense_rows())
    assert torch.equal(laid[rows], types)
    pad = torch.ones(512, dtype=torch.bool)
    pad[rows] = False
    assert (laid[pad] == 0).all(), "every pad row is segment 0"


def _bare_embedding(cls, *, vocab: int, positions: int, types: int, hidden: int):
    """The embedding arithmetic, without VocabParallelEmbedding or a compile context.

    ``_compiled_forward`` only needs the three tables, the layer norm, and the
    compile flag. Leaving compile off runs that body eagerly on CPU.
    """
    emb = cls.__new__(cls)
    nn.Module.__init__(emb)
    emb.word_embeddings = nn.Embedding(vocab, hidden)
    emb.position_embeddings = nn.Embedding(positions, hidden)
    emb.token_type_embeddings = nn.Embedding(types, hidden)
    emb.LayerNorm = nn.LayerNorm(hidden, eps=1e-5)
    emb.spyre_token_type_ids = None
    emb.spyre_compile_enabled = False
    emb.spyre_compiled_kernels = {}
    return emb


def _unfused_embedding(emb, input_ids, position_ids, token_type_ids, inputs_embeds=None):
    """The embedding body from before the single compiled forward."""
    if inputs_embeds is None:
        inputs_embeds = emb.word_embeddings(input_ids)
    return emb.LayerNorm(
        inputs_embeds
        + emb.token_type_embeddings(token_type_ids)
        + emb.position_embeddings(position_ids)
    )


def test_fused_bert_embedding_matches_the_unfused_body():
    torch.manual_seed(0)
    emb = _bare_embedding(SpyreBertEmbedding, vocab=8, positions=6, types=2, hidden=4)
    input_ids = torch.tensor([1, 3, 0, 2])
    position_ids = torch.arange(4)
    token_types = torch.tensor([0, 1, 0, 1])
    emb.spyre_token_type_ids = token_types
    embeds = torch.randn(4, 4)

    fused = emb.forward(input_ids, position_ids)
    unfused = _unfused_embedding(emb, input_ids, position_ids, token_types)
    torch.testing.assert_close(fused, unfused)

    fused_embeds = emb.forward(input_ids, position_ids, embeds)
    unfused_embeds = _unfused_embedding(
        emb, input_ids, position_ids, token_types, inputs_embeds=embeds
    )
    torch.testing.assert_close(fused_embeds, unfused_embeds)


def test_fused_roberta_embedding_matches_the_offset_then_gather():
    """The offset stays outside the compiled body. Passing already-offset ids
    matches the old forward, which added ``padding_idx + 1`` itself."""
    torch.manual_seed(1)
    padding_idx = 1
    delta = padding_idx + 1
    emb = _bare_embedding(SpyreRobertaEmbedding, vocab=8, positions=8, types=2, hidden=4)
    emb.padding_idx = padding_idx
    input_ids = torch.tensor([2, 4, 1, 0])
    raw_positions = torch.arange(4)
    token_types = torch.zeros(4, dtype=torch.int64)
    emb.spyre_token_type_ids = token_types

    fused = emb.forward(input_ids, raw_positions + delta)
    unfused = _unfused_embedding(emb, input_ids, raw_positions + delta, token_types)
    torch.testing.assert_close(fused, unfused)
    # The compiled body does not add the offset a second time.
    doubled = _unfused_embedding(emb, input_ids, raw_positions + 2 * delta, token_types)
    assert not torch.equal(fused, doubled)


def _pooling_metadata(lengths: list[int]) -> PoolingMetadata:
    prompt = torch.tensor(lengths, dtype=torch.int64)
    metadata = PoolingMetadata(
        prompt_lens=prompt,
        prompt_token_ids=None,
        prompt_token_ids_cpu=None,
        pooling_params=[PoolingParams(task="embed") for _ in lengths],
        pooling_states=[PoolingStates() for _ in lengths],
    )
    metadata.build_pooling_cursor(
        np.array(lengths, dtype=np.int32),
        seq_lens_cpu=prompt.clone(),
        device=torch.device("cpu"),
    )
    return metadata


def test_cls_reads_each_request_start_row_like_unpad_then_gather():
    """CLS straight from the start rows names the vectors the packed cursor names after the
    unpad gather; MEAN and every other pooler take the gather."""
    query_lens = [3, 70, 2]
    layout = EncoderRows.tiles(query_lens, 256)
    hidden = torch.arange(256, dtype=torch.float32).unsqueeze(1).expand(-1, 4).contiguous()
    metadata = _pooling_metadata(query_lens)

    cls_pooler = SequencePooler(pooling=SpyreCLSPool(), head=nn.Identity())
    assert direct_cls_pooling(cls_pooler, metadata, layout)
    mean_pooler = SequencePooler(pooling=SpyreMeanPool(), head=nn.Identity())
    assert not direct_cls_pooling(mean_pooler, metadata, layout)

    from_unpad = SpyreCLSPool()(unpad_encoder_rows(hidden, layout), metadata)
    direct = pool_rows_for(hidden, cls_pooler, metadata, layout)
    assert direct is hidden
    assert metadata.get_pooling_cursor().first_token_indices_gpu.tolist() == [0, 64, 192]
    assert torch.equal(SpyreCLSPool()(direct, metadata), from_unpad)


def test_a_packed_layout_needs_no_gather():
    hidden = torch.zeros(256, 4)
    assert unpad_encoder_rows(hidden, EncoderRows.tiles([64, 128], 256)) is hidden
    assert unpad_encoder_rows(hidden, None) is hidden

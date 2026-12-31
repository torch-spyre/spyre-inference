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

"""KV-sharing fast prefill (YOCO) on Spyre: host rows, builder, Gemma 4 forward, sampler
row remap. Host-only; the card path is covered by the e2e Gemma 4 runs."""

import dataclasses
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from vllm.v1.attention.backend import AttentionBackend, CommonAttentionMetadata

from spyre_inference.models import gemma4
from spyre_inference.models.gemma4 import _PerLayerRows
from spyre_inference.v1.attention import fast_prefill
from spyre_inference.v1.attention.backends import spyre_attn
from spyre_inference.v1.attention.fast_prefill import FastPrefillRows
from spyre_inference.v1.worker.spyre.model_wrapper import _scatter_logits_rows, _SpyreHiddenStates

# A decode at position 40, a 4-token chunk at positions 10..13 and a 3-token prompt.
_QUERY_START_LOC = torch.tensor([0, 1, 5, 8], dtype=torch.int32)
_SEQ_LENS = torch.tensor([41, 14, 3], dtype=torch.int32)
# Each request's last token, padded to a bucket of 4 with the last.
_LOGITS = torch.tensor([0, 4, 7, 7], dtype=torch.int32)


def _metadata(logits_indices_padded=_LOGITS, num_logits=3, max_query_len=4):
    return CommonAttentionMetadata(
        query_start_loc=_QUERY_START_LOC,
        query_start_loc_cpu=_QUERY_START_LOC,
        seq_lens=_SEQ_LENS,
        num_reqs=3,
        num_actual_tokens=8,
        max_query_len=max_query_len,
        max_seq_len=41,
        block_table_tensor=torch.zeros(3, 1, dtype=torch.int32),
        slot_mapping=torch.zeros(8, dtype=torch.int64),
        logits_indices_padded=logits_indices_padded,
        num_logits_indices=num_logits,
        max_logits_per_req=1 if num_logits is not None else None,
    )


def _rows() -> FastPrefillRows:
    return FastPrefillRows(
        indices=_LOGITS.to(torch.int64),
        positions=torch.tensor([40, 13, 2, 2]),
        num_rows=3,
        num_tokens=8,
    )


def test_rows_carry_each_logits_token_position():
    rows = fast_prefill.fast_prefill_rows(_metadata())

    assert rows is not None
    assert rows.indices.tolist() == [0, 4, 7, 7]
    assert rows.positions.tolist() == [40, 13, 2, 2]
    assert rows.logits_indices.tolist() == [0, 4, 7]
    assert rows.num_tokens == 8


@pytest.mark.parametrize(
    "kwargs",
    [{"max_query_len": 1}, {"logits_indices_padded": None, "num_logits": None}],
    ids=["all-decode", "not-armed"],
)
def test_no_rows_when_the_cross_decoder_runs_every_token(kwargs):
    assert fast_prefill.fast_prefill_rows(_metadata(**kwargs)) is None


class _Slots:
    def __init__(self, slots=None) -> None:
        self.slots = slots

    def mirror(self, other) -> None:
        self.slots = other.slots


class _RecordingBuilder:
    kv_cache_spec = "spec"
    causal_override = None

    def __init__(self, sliding_window=None, slots=None) -> None:
        self.calls: list[tuple[CommonAttentionMetadata, dict]] = []
        self.updates = 0
        self.sliding_window = sliding_window
        self._slot_mapping = _Slots(slots)

    @spyre_attn._reuses_metadata_across_groups
    def build(
        self, common_prefix_len, common_attn_metadata, fast_build=False, per_seq_only=False, **kw
    ):
        if per_seq_only:
            kw["per_seq_only"] = per_seq_only
        self.calls.append((common_attn_metadata, kw))
        return SimpleNamespace()

    def update_block_table(self, metadata, block_table, slot_mapping):
        self.updates += 1
        return SimpleNamespace(rebound=metadata)


class _Backend(AttentionBackend):
    @staticmethod
    def get_builder_cls():
        return _RecordingBuilder


def _fast_builder(sliding_window=None):
    backend = fast_prefill.create_spyre_fast_prefill_backend("FastPrefill", _Backend)
    return backend.get_builder_cls()(sliding_window)


def _decode_step(**changes):
    common = _metadata(logits_indices_padded=None, num_logits=None, max_query_len=1)
    return dataclasses.replace(common, **changes)


def test_builder_reduces_to_logits_rows_and_keeps_spyre_kwargs():
    builder = _fast_builder()

    metadata = builder.build(0, _metadata(), per_seq_only=True, window_pages=2)

    ((reduced, kwargs),) = builder.calls
    assert kwargs == {"per_seq_only": True, "window_pages": 2}
    # One query row per request, over the whole KV it has.
    assert reduced.query_start_loc_cpu.tolist() == [0, 1, 2, 3]
    assert reduced.num_actual_tokens == 3
    assert metadata.fast_prefill_rows.positions.tolist() == [40, 13, 2, 2]


def test_builder_leaves_a_warmup_variant_alone():
    builder = _fast_builder()
    common = _metadata(logits_indices_padded=None, num_logits=None)

    metadata = builder.build(0, common, per_seq_only=True)

    assert builder.calls[0][0] is common
    assert getattr(metadata, "fast_prefill_rows", None) is None


def test_decode_step_shares_the_base_build():
    base, fast = _RecordingBuilder(slots="base-slots"), _fast_builder()
    common = _decode_step()

    with spyre_attn.reuse_metadata_across_groups():
        built = base.build(0, common)
        # vLLM hands each group its own copy of the block table.
        shared = fast.build(0, _decode_step(block_table_tensor=common.block_table_tensor.clone()))

    assert shared is built
    assert fast.calls == []
    assert fast._slot_mapping.slots == "base-slots"


def test_another_block_table_rebinds_the_shared_build():
    base, fast = _RecordingBuilder(), _fast_builder()
    common = _decode_step()

    with spyre_attn.reuse_metadata_across_groups():
        built = base.build(0, common)
        rebound = fast.build(0, _decode_step(block_table_tensor=common.block_table_tensor + 1))

    assert fast.updates == 1
    assert rebound.rebound is built


def test_prefill_step_builds_its_own_reduced_metadata():
    base, fast = _RecordingBuilder(), _fast_builder()
    common = _metadata()

    with spyre_attn.reuse_metadata_across_groups():
        fast_metadata = fast.build(0, common)
        base_metadata = base.build(0, common)

    assert fast_metadata is not base_metadata
    assert fast_metadata.fast_prefill_rows is not None
    # The reduced build is not shared: the base group built its own, full one.
    assert len(base.calls) == 1 and base.calls[0][0] is common


def test_no_sharing_across_windows():
    base, fast = _RecordingBuilder(sliding_window=None), _fast_builder(sliding_window=512)

    with spyre_attn.reuse_metadata_across_groups():
        base.build(0, _decode_step())
        fast.build(0, _decode_step())

    assert len(fast.calls) == 1


def test_logits_rows_come_from_the_step_metadata(monkeypatch):
    rows = _rows()
    context = SimpleNamespace(
        attn_metadata={
            "base.attn": SimpleNamespace(),
            "cross.attn": SimpleNamespace(fast_prefill_rows=rows),
        }
    )
    monkeypatch.setattr(fast_prefill, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fast_prefill, "get_forward_context", lambda: context)

    assert fast_prefill.logits_rows() is rows
    context.attn_metadata = {"base.attn": SimpleNamespace()}
    assert fast_prefill.logits_rows() is None
    monkeypatch.setattr(fast_prefill, "is_forward_context_available", lambda: False)
    assert fast_prefill.logits_rows() is None


def test_upstream_backend_factory_is_swapped_only_inside():
    from vllm.v1.worker.gpu import attn_utils

    original = attn_utils.create_fast_prefill_custom_backend
    with fast_prefill.spyre_fast_prefill_backends():
        assert (
            attn_utils.create_fast_prefill_custom_backend
            is fast_prefill.create_spyre_fast_prefill_backend
        )
    assert attn_utils.create_fast_prefill_custom_backend is original


class _SelfDecoder(nn.Module):
    def __init__(self, hidden_states, per_layer_inputs) -> None:
        super().__init__()
        self.out = (hidden_states, per_layer_inputs)

    def forward(self, **kwargs):
        return self.out


class _CrossDecoder(nn.Module):
    def __init__(self, layer_idx_start: int, num_layers: int) -> None:
        super().__init__()
        self.layer_idx_start = layer_idx_start
        attn = SimpleNamespace(layer_name="cross.attn")
        self.decoder_layers = [SimpleNamespace(self_attn=SimpleNamespace(attn=attn))] * num_layers
        self.seen = None

    def forward(self, positions, hidden_states, per_layer_inputs, **kwargs):
        self.seen = (positions, hidden_states, per_layer_inputs)
        return hidden_states + 1


def _model(monkeypatch, rows, num_tokens=8, num_layers=3, split=1):
    hidden = torch.arange(num_tokens, dtype=torch.float32)[:, None].expand(num_tokens, 4).clone()
    ple = torch.zeros(num_tokens, num_layers, 2).as_subclass(_PerLayerRows)
    ple.spyre_rows = tuple(
        torch.arange(num_tokens, dtype=torch.float32)[:, None].expand(num_tokens, 2) + 100 * i
        for i in range(num_layers)
    )
    model = gemma4.SpyreGemma4Model.__new__(gemma4.SpyreGemma4Model)
    nn.Module.__init__(model)
    # CompileOutermost.__init__ never runs for a retyped model; compile is off host-side.
    model.spyre_compile_enabled = False
    model.spyre_compiled_kernels = {}
    model.fast_prefill_enabled = True
    model.self_decoder = _SelfDecoder(hidden, ple)
    model.cross_decoder = _CrossDecoder(split, num_layers - split)
    model.norm = nn.Identity()
    monkeypatch.setattr(fast_prefill, "logits_rows", lambda: rows)
    return model


def test_armed_forward_gathers_every_row_in_one_call(monkeypatch):
    rows = _rows()
    model = _model(monkeypatch, rows)
    calls = []
    reference = gemma4.SpyreGemma4Model.gather_rows

    def counting(self, hidden_states, indices, *ple_rows):
        calls.append((tuple(indices.shape), indices.dtype, len(ple_rows)))
        return reference(self, hidden_states, indices, *ple_rows)

    monkeypatch.setattr(gemma4.SpyreGemma4Model, "gather_rows", counting)

    out = model.forward(None, torch.arange(8), None)

    # One call: the hidden states plus the two cross layers' PLE rows (split=1 of 3).
    assert calls == [((4,), torch.int32, 2)]
    assert out[:, 0].tolist() == [1, 5, 8, 8]


def test_row_index_is_a_fresh_int32_allocation():
    # A stride-0 index would guard the compiled gather on a layout serving never has.
    for indices in (torch.arange(1), torch.arange(512), torch.tensor(5).expand(3)):
        index = gemma4._row_index(indices, torch.device("cpu"))
        assert index.dtype is torch.int32
        assert index.shape == indices.shape
        assert index.stride() == (1,)
        assert index.storage_offset() == 0


def test_armed_forward_runs_the_cross_decoder_on_the_logits_rows(monkeypatch):
    rows = _rows()
    model = _model(monkeypatch, rows)

    out = model.forward(None, torch.arange(8), None)

    positions, hidden, per_layer = model.cross_decoder.seen
    assert positions.tolist() == [40, 13, 2, 2]
    assert hidden[:, 0].tolist() == [0, 4, 7, 7]
    assert per_layer[:, 1, :][:, 0].tolist() == [100, 104, 107, 107]
    assert per_layer[:, 2, :][:, 0].tolist() == [200, 204, 207, 207]
    assert out[:, 0].tolist() == [1, 5, 8, 8]


def test_unarmed_forward_runs_the_cross_decoder_on_every_token(monkeypatch):
    model = _model(monkeypatch, None)

    out = model.forward(None, torch.arange(8), None)

    assert model.cross_decoder.seen[0].tolist() == list(range(8))
    assert out.shape[0] == 8


def test_sampler_gather_maps_logits_indices_onto_the_rows():
    rows = _rows()
    body = torch.arange(4, dtype=torch.float32)[:, None].expand(4, 4).clone()
    hidden = _SpyreHiddenStates.wrap(body, row_buckets=[1, 2, 4], logits_rows=rows)

    sampled = hidden[rows.logits_indices.to(torch.int32)]

    assert sampled[:, 0].tolist() == [0, 1, 2]
    with pytest.raises(RuntimeError, match="only the logits rows"):
        hidden[torch.tensor([0, 1, 2])]


def test_host_sampler_gets_rows_at_their_tokens():
    rows = _rows()
    body = torch.tensor([[1.0], [2.0], [3.0], [3.0]])

    out = _scatter_logits_rows(body, rows)

    assert out.shape == (8, 1)
    assert out[rows.logits_indices, 0].tolist() == [1, 2, 3]

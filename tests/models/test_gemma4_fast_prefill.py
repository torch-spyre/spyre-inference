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
from vllm.v1.worker.utils import AttentionGroup

from spyre_inference.models import gemma4
from spyre_inference.models.gemma4 import _PerLayerRows
from spyre_inference.v1.attention import fast_prefill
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
    def __init__(self, sliding_window=None, slots=None) -> None:
        self.calls: list[tuple[CommonAttentionMetadata, dict]] = []
        self.sliding_window = sliding_window
        self._slot_mapping = _Slots(slots)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False, **kwargs):
        self.calls.append((common_attn_metadata, kwargs))
        return SimpleNamespace()


class _Backend(AttentionBackend):
    @staticmethod
    def get_builder_cls():
        return _RecordingBuilder


def test_builder_reduces_to_logits_rows_and_keeps_spyre_kwargs():
    builder = fast_prefill.create_spyre_fast_prefill_backend("FastPrefill", _Backend)
    builder = builder.get_builder_cls()()

    metadata = builder.build(0, _metadata(), per_seq_only=True, window_pages=2)

    ((reduced, kwargs),) = builder.calls
    assert kwargs == {"per_seq_only": True, "window_pages": 2}
    # One query row per request, over the whole KV it has.
    assert reduced.query_start_loc_cpu.tolist() == [0, 1, 2, 3]
    assert reduced.num_actual_tokens == 3
    assert metadata.fast_prefill_rows.positions.tolist() == [40, 13, 2, 2]


def test_builder_leaves_a_warmup_variant_alone():
    builder = fast_prefill.create_spyre_fast_prefill_backend("FastPrefill", _Backend)
    builder = builder.get_builder_cls()()
    common = _metadata(logits_indices_padded=None, num_logits=None)

    metadata = builder.build(0, common, per_seq_only=True)

    assert builder.calls[0][0] is common
    assert metadata.fast_prefill_rows is None


def _paired(fast_window=None, base_window=None):
    fast_cls = fast_prefill.create_spyre_fast_prefill_backend("FastPrefill", _Backend)
    base = AttentionGroup(_Backend, ["base"], "spec", 0)
    base.metadata_builders = [_RecordingBuilder(base_window, slots="base-slots")]
    fast = AttentionGroup(fast_cls, ["shared"], "spec", 0)
    fast.metadata_builders = [fast_cls.get_builder_cls()(fast_window)]
    paired = fast_prefill.pair_with_base_builders([[base, fast]])
    return paired, base.metadata_builders[0], fast.metadata_builders[0]


def test_decode_step_reuses_the_base_build():
    paired, base, fast = _paired()
    common = _metadata(logits_indices_padded=None, num_logits=None, max_query_len=1)

    built = base.build(0, common)
    reused = fast.build(0, common)

    assert paired == 1
    assert reused is built
    assert fast.calls == []
    assert fast._slot_mapping.slots == "base-slots"
    # Once per base build: a second ask builds.
    fast.build(0, common)
    assert len(fast.calls) == 1


def test_reuse_accepts_upstream_kernel_block_table_copy():
    _, base, fast = _paired()
    common = _metadata(logits_indices_padded=None, num_logits=None, max_query_len=1)
    built = base.build(0, common)

    copy = dataclasses.replace(common, block_table_tensor=common.block_table_tensor.clone())

    assert fast.build(0, copy) is built


@pytest.mark.parametrize(
    "change",
    [
        lambda c: dataclasses.replace(c, block_table_tensor=c.block_table_tensor + 1),
        lambda c: dataclasses.replace(c, seq_lens=c.seq_lens.clone()),
        lambda c: dataclasses.replace(c, num_reqs=2),
    ],
    ids=["block-table", "seq-lens-object", "num-reqs"],
)
def test_reuse_needs_the_same_step(change):
    _, base, fast = _paired()
    common = _metadata(logits_indices_padded=None, num_logits=None, max_query_len=1)
    base.build(0, common)

    fast.build(0, change(common))

    assert len(fast.calls) == 1


def test_reuse_needs_the_same_warmup_kwargs():
    _, base, fast = _paired()
    common = _metadata(logits_indices_padded=None, num_logits=None, max_query_len=1)
    base.build(0, common, per_seq_only=True, window_pages=2)

    fast.build(0, common, per_seq_only=True, window_pages=4)

    assert len(fast.calls) == 1


def test_prefill_step_builds_its_own_reduced_metadata():
    _, base, fast = _paired()
    common = _metadata()
    base.build(0, common)

    metadata = fast.build(0, common)

    assert len(fast.calls) == 1
    assert metadata.fast_prefill_rows is not None


def test_no_pairing_across_windows():
    paired, base, fast = _paired(fast_window=512, base_window=None)
    common = _metadata(logits_indices_padded=None, num_logits=None, max_query_len=1)
    base.build(0, common)

    fast.build(0, common)

    assert paired == 0
    assert len(fast.calls) == 1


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


def _model(monkeypatch, attn_metadata, num_tokens=8, num_layers=3, split=1):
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
    monkeypatch.setattr(
        gemma4, "get_forward_context", lambda: SimpleNamespace(attn_metadata=attn_metadata)
    )
    return model


def test_armed_forward_gathers_every_row_in_one_call(monkeypatch):
    rows = _rows()
    model = _model(monkeypatch, {"cross.attn": SimpleNamespace(fast_prefill_rows=rows)})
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
    model = _model(monkeypatch, {"cross.attn": SimpleNamespace(fast_prefill_rows=rows)})

    out = model.forward(None, torch.arange(8), None)

    positions, hidden, per_layer = model.cross_decoder.seen
    assert positions.tolist() == [40, 13, 2, 2]
    assert hidden[:, 0].tolist() == [0, 4, 7, 7]
    assert per_layer[:, 1, :][:, 0].tolist() == [100, 104, 107, 107]
    assert per_layer[:, 2, :][:, 0].tolist() == [200, 204, 207, 207]
    assert out[:, 0].tolist() == [1, 5, 8, 8]
    assert out.spyre_logits_rows is rows


@pytest.mark.parametrize("attn_metadata", [None, {"cross.attn": SimpleNamespace()}])
def test_unarmed_forward_runs_the_cross_decoder_on_every_token(monkeypatch, attn_metadata):
    model = _model(monkeypatch, attn_metadata)

    out = model.forward(None, torch.arange(8), None)

    assert model.cross_decoder.seen[0].tolist() == list(range(8))
    assert out.shape[0] == 8
    assert not hasattr(out, "spyre_logits_rows")


def test_sampler_gather_maps_logits_indices_onto_the_rows():
    rows = _rows()
    body = torch.arange(4, dtype=torch.float32)[:, None].expand(4, 4).clone()
    body.spyre_logits_rows = rows
    hidden = _SpyreHiddenStates.wrap(body, row_buckets=[1, 2, 4])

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

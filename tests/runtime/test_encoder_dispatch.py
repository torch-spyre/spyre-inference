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

"""Which layers take the encoder forward, how a step is planned, and the dispatch stats.

CPU-only: the question here is dispatch and planning, not device numerics, which
``tests/attention/test_spyre_encoder_attn.py`` covers.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.config import DeviceConfig, ModelConfig, VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationConfig
from vllm.v1.attention.backend import AttentionType

from spyre_inference.v1.attention.backends.spyre_encoder_attn import (
    SpyreEncoderAttentionImpl,
    _inline_steps,
    encoder_body_shapes,
    install_encoder,
    plan_encoder_step,
)
from spyre_inference.v1.worker.encoder_grid import EncoderDispatchStats
from spyre_inference.v1.worker.spyre_shape_bucketer import EncoderRows

pytestmark = pytest.mark.runtime


def _config() -> VllmConfig:
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(custom_ops=["all"]),
        model_config=ModelConfig(dtype=torch.float16),
    )
    config.model_config.max_model_len = 512
    return config


class _FakeLayer:
    """The attributes ``install_encoder`` reads off ``Attention``."""

    def __init__(self, *, head_size=64, head_size_v=None, attn_type=AttentionType.ENCODER_ONLY):
        with set_current_vllm_config(_config()):
            self.impl = SpyreEncoderAttentionImpl(
                num_heads=4, head_size=head_size, scale=head_size**-0.5, num_kv_heads=4
            )
        self.head_size = head_size
        self.head_size_v = head_size if head_size_v is None else head_size_v
        self.num_heads = self.num_kv_heads = 4
        self.attn_type = attn_type
        self.layer_name = "layers.0.attn"


class TestInstall:
    def test_binds_every_encoder_layer(self):
        layers = [_FakeLayer(), _FakeLayer(attn_type=AttentionType.ENCODER)]
        install_encoder(layers)
        assert all("forward" in vars(layer) for layer in layers)

    def test_ignores_decoder_layers(self):
        layer = _FakeLayer(attn_type=AttentionType.DECODER)
        install_encoder([layer])
        assert "forward" not in vars(layer)

    def test_refuses_mismatched_head_size_v(self):
        with pytest.raises(NotImplementedError, match="head_size_v"):
            install_encoder([_FakeLayer(head_size_v=128)])


def _encoder_md(query_lens, causal=False, heads=4, kv_heads=4):
    """The fields ``plan_encoder_step`` reads off the step's encoder metadata."""
    starts = [0]
    for length in query_lens:
        starts.append(starts[-1] + length)
    return SimpleNamespace(
        query_start_loc=torch.tensor(starts, dtype=torch.int32),
        num_actual_tokens=starts[-1],
        num_seqs=len(query_lens),
        apply_causal_mask=causal,
        num_heads=heads,
        num_kv_heads=kv_heads,
        encoder_plan=None,
    )


class TestPlanEncoderStep:
    @staticmethod
    def _step(metadatas, max_model_len=512, rows=2048, forced_lens=None):
        return plan_encoder_step(
            metadatas,
            shapes=encoder_body_shapes(max_model_len, rows),
            device=torch.device("cpu"),
            dtype=torch.float16,
            forced_lens=forced_lens,
        )

    def test_shared_metadata_is_planned_once(self):
        md = _encoder_md([5, 70])
        plan = self._step([md, md])
        assert md.encoder_plan is plan
        assert plan.layout == EncoderRows((0, 64), (5, 70), 2048)

    def test_non_encoder_metadata_is_skipped(self):
        assert self._step([SimpleNamespace(), object()]) is None

    def test_each_group_gets_its_own_causality(self):
        bidirectional, causal = _encoder_md([5, 7]), _encoder_md([5, 7], causal=True)
        self._step([bidirectional, causal], max_model_len=8192, rows=4096)
        assert bidirectional.encoder_plan is not causal.encoder_plan
        (group,) = bidirectional.encoder_plan.slot_groups
        assert group.mask_by_chunk.shape[-2] == 1
        (group,) = causal.encoder_plan.slot_groups
        assert group.mask_by_chunk.shape[-2] == 64

    def test_an_inline_body_refuses_mixed_causality(self):
        """Its block graph reads one record of the step's tables, not one per group."""
        with pytest.raises(NotImplementedError, match="one causality"):
            self._step([_encoder_md([5, 7]), _encoder_md([5, 7], causal=True)])

    @pytest.mark.parametrize("causal", [False, True], ids=["bidirectional", "causal"])
    def test_a_one_tile_step_plans_only_its_own_page_mask(self, causal):
        """No call tables: each tile attends its own request's keys, and a tile without a
        request its own pad keys, so no row of it is fully masked."""
        plan = self._step([_encoder_md([5, 64], causal=causal)])
        assert plan.slot_groups == []
        own = _inline_steps[2048].own_mask
        assert own.shape == (32, 1, 64 if causal else 1, 64)
        last = own[:, 0, -1]
        assert (last[0, :5] == 0).all() and (last[0, 5:] == float("-inf")).all()
        assert (last[1] == 0).all() and (last[2] == 0).all()
        if causal:
            assert own[1, 0, 0, 1] == float("-inf"), "query 0 does not see key 1"

    @pytest.mark.parametrize(
        "lens, mode, calls",
        [([5, 64], "one_tile", 0), ([300, 7], "walk", 1), ([1000, 60], "opaque", 2)],
    )
    def test_a_long_context_body_picks_its_block_graph_per_step(self, lens, mode, calls):
        """A step without a long request runs inside the block graph, as on a 512-context
        body; only one with a long request takes the opaque op."""
        plan = self._step([_encoder_md(lens)], max_model_len=2048)
        assert _inline_steps[2048].mode == mode
        assert len(plan.slot_groups) == calls

    def test_a_wide_body_always_takes_the_opaque_op(self):
        _inline_steps.pop(4096, None)
        self._step([_encoder_md([5, 7])], max_model_len=8192, rows=4096)
        assert 4096 not in _inline_steps

    def test_a_long_request_runs_on_shared_pages_and_the_rest_on_its_own_call(self):
        md = _encoder_md([1000, 60])
        plan = self._step([md], max_model_len=2048)
        long, short = plan.slot_groups
        assert long.shared and not short.shared
        assert long.chunk_page_ids.shape[0] == 8, "16 pages, two per chunk"
        assert short.chunk_page_ids.shape[0] == 1

    def test_a_forced_plan_ignores_the_batch(self):
        md = _encoder_md([2048])
        plan = self._step([md], forced_lens=[512] * 4)
        assert plan.layout.query_lens == (512,) * 4

    def test_a_step_past_the_body_raises(self):
        with pytest.raises(ValueError, match="need 4096 rows"):
            self._step([_encoder_md([65] * 32)])


class TestEncoderDispatchStats:
    def test_counts_occupancy_in_tokens_tiles_and_rows(self):
        stats = EncoderDispatchStats()
        stats.record(EncoderRows.tiles([5, 70], 256))
        stats.record(EncoderRows.tiles([64], 256))
        assert (stats.steps, stats.seqs) == (2, 3)
        assert (stats.real_tokens, stats.tile_rows, stats.body_rows) == (139, 256, 512)

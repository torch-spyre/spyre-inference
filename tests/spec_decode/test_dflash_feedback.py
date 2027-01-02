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

from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F
from xpress_reference import merged_refine

from spyre_inference.models.qwen3_dflash import SpyreDFlashQwen3ForCausalLM
from spyre_inference.v1.spec_decode.xpress_head import (
    XPressRefinerHead,
    prepare_feedback_weights,
    project_hidden_cache_weights,
    refine_feedback_weights,
    select_feedback,
)
from spyre_inference.v1.worker import compile_guard


@pytest.mark.parametrize(
    "block,topc,vocab",
    [(8, 1, 1031), (8, 7, 1031), (16, 65, 1031), (16, 256, 1031), (32, 1024, 2049), (32, 73, 73)],
)
def test_feedback_warmup_compiles_and_watches_every_helper(monkeypatch, block, topc, vocab):
    head = XPressRefinerHead(vocab, 128, block, rank=64, mlp_hidden=128, topc=topc)
    model = SimpleNamespace(
        model=SimpleNamespace(prepare_for_spyre=lambda: None, fc=torch.nn.Identity(), layers=[]),
        xpress_head=head,
        xpress_topc=topc,
        config=SimpleNamespace(vocab_size=vocab),
    )
    compiled, watched = [], []

    def compile(function, **kwargs):
        compiled.append(function)
        return function

    monkeypatch.setattr(head, "prepare_for_spyre", lambda: None)
    monkeypatch.setattr(torch, "compile", compile)
    monkeypatch.setattr(compile_guard, "watch", lambda function, label: watched.append(function))
    SpyreDFlashQwen3ForCausalLM.prepare_for_spyre(model)
    expected_order = F.pad(torch.arange(topc).half(), (0, -topc % 64), value=-1)
    assert torch.equal(model._feedback_order, expected_order)
    for function in (
        project_hidden_cache_weights,
        prepare_feedback_weights,
        refine_feedback_weights,
        select_feedback,
    ):
        assert function in compiled
    for function in (prepare_feedback_weights, refine_feedback_weights, select_feedback):
        assert function in watched


def test_prepare_for_spyre_wrappers_match_the_head(monkeypatch):
    torch.manual_seed(81)
    block, topc, vocab = 16, 7, 73
    head = XPressRefinerHead(vocab, 128, block, rank=64, mlp_hidden=128, topc=topc).eval()
    model = SimpleNamespace(
        model=SimpleNamespace(prepare_for_spyre=lambda: None, fc=torch.nn.Identity(), layers=[]),
        xpress_head=head,
        xpress_topc=topc,
        config=SimpleNamespace(vocab_size=vocab),
    )
    monkeypatch.setattr(head, "prepare_for_spyre", lambda: None)
    monkeypatch.setattr(torch, "compile", lambda function, **kwargs: function)
    SpyreDFlashQwen3ForCausalLM.prepare_for_spyre(model)

    hidden = torch.randn(2, block, 128)
    cache = model._hidden_cache(hidden)
    assert torch.equal(cache, head.project_hidden_cache(hidden))
    with pytest.raises(ValueError, match="block size"):
        model._hidden_cache(torch.zeros(1, block - 1, 128))

    candidates = torch.randint(vocab, (2 * (block - 1) * topc,))
    previous = torch.randint(vocab, (2, block))
    embeddings, feedback, readout = model._prepare_feedback(candidates, previous)
    expected = head.prepare_feedback(candidates, previous)
    for got, want in zip((embeddings, feedback, readout), expected):
        assert torch.equal(got, want)

    base = torch.randn(2, block - 1, topc)
    refined = model._refine_feedback(base, feedback, cache, readout)
    expected = head.refine_feedback(base, feedback, cache, readout)
    torch.testing.assert_close(refined, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "kind", ["random", "all_equal", "negative", "edge_ties", "nonfinite", "precision_ties"]
)
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "block,topc", [(8, 1), (8, 7), (8, 64), (16, 65), (16, 128), (16, 256), (16, 512), (32, 1024)]
)
def test_feedback_keeps_first_ties_and_request_anchors(kind, batch, block, topc):
    torch.manual_seed(39)
    slots = block - 1
    scores = torch.randn(batch, slots, topc).half()
    if kind == "all_equal":
        scores.zero_()
    elif kind == "negative":
        scores = -(torch.arange(topc) + 1).view(1, 1, -1).expand(batch, slots, -1).half()
    elif kind == "edge_ties":
        scores.fill_(-4)
        for row in range(slots):
            index = (31, 32, 63, 64, topc // 2 - 1, topc // 2, topc - 2, topc - 1)[row % 8]
            index = min(topc - 1, max(0, index))
            scores[:, row, index] = scores[:, row, topc - 1] = 9
    elif kind == "nonfinite":
        scores[:, 0] = torch.nan
        scores[:, 1] = -torch.inf
        scores[:, 2] = torch.inf
        scores[:, 3, 0] = torch.inf
        scores[:, 3, topc // 2 :] = torch.nan
    elif kind == "precision_ties":
        scores.fill_(-4)
        scores[:, :, 0] = torch.tensor(1.0001).half()
        scores[:, :, -1] = torch.tensor(1.0002).half()
    expected = scores.argmax(-1)
    count = topc + -topc % 64
    scores = F.pad(scores, (0, count - topc), value=torch.nan)
    order = F.pad(torch.arange(topc).half(), (0, count - topc), value=-1)
    embeddings = torch.randn(batch * slots * count, 64).half()
    previous = torch.randn(batch, block, 64).half()
    indices, feedback = select_feedback(scores, embeddings, order, previous)
    assert torch.equal(indices.long(), expected)
    winners = (
        embeddings.view(batch, slots, count, 64)
        .gather(2, expected[..., None, None].expand(-1, -1, 1, 64))
        .squeeze(2)
    )
    assert torch.equal(feedback, torch.cat((previous[:, :2], winners[:, :-1]), dim=1))


@pytest.mark.parametrize("passes", [0, 1, 6])
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@pytest.mark.parametrize("block,topc", [(8, 7), (8, 65), (16, 128), (16, 512), (32, 256)])
def test_feedback_serving_loop_matches_upstream_without_per_pass_logit_copies(
    passes, batch, block, topc
):
    torch.manual_seed(81)
    head = XPressRefinerHead(1031, 128, block, rank=64, mlp_hidden=128, topc=topc).eval()
    head.fold_from_raw_(torch.randn_like(head.mix_L) * 0.01)
    hidden, base = torch.randn(batch * block, 128), torch.randn(batch * block, 1031)
    anchor = torch.arange(batch) + 1023
    model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=1031),
        xpress_head=head,
        xpress_num_passes=passes,
        xpress_topc=topc,
        _feedback_order=F.pad(torch.arange(topc).half(), (0, -topc % 64), value=-1),
        compute_device_logits=lambda _: base,
        _hidden_cache=head.project_hidden_cache,
        _prepare_feedback=Mock(wraps=head.prepare_feedback),
        _refine_feedback=Mock(wraps=head.refine_feedback),
        _select_feedback=Mock(wraps=select_feedback),
    )
    for name in ("_copy_logits_to_cpu", "_argmax_on_cpu"):
        method = MethodType(getattr(SpyreDFlashQwen3ForCausalLM, name), model)
        setattr(model, name, Mock(wraps=method))
    with torch.inference_mode():
        expected = merged_refine(
            head, base.view(batch, block, 1031), hidden.view(batch, block, 128), anchor, passes
        ).tolist()
        actual = SpyreDFlashQwen3ForCausalLM.propose_block(model, hidden, anchor)
    assert actual == expected
    assert model._copy_logits_to_cpu.call_count == 1
    assert model._copy_logits_to_cpu.call_args.args[0].numel() == base.numel()
    assert model._argmax_on_cpu.call_count == 1
    assert model._prepare_feedback.call_count == bool(passes)
    assert model._refine_feedback.call_count == model._select_feedback.call_count == passes


def test_probabilistic_dflash_samples_real_rows_and_keeps_greedy_padding():
    torch.manual_seed(53)
    vocab, block, batch, num_reqs = 11, 4, 3, 2
    hidden = torch.randn(batch * block, 128)
    logits = torch.randn(batch * block, vocab)
    model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=vocab),
        xpress_head=None,
        xpress_num_passes=0,
        compute_device_logits=lambda _: logits,
    )
    for name in ("_copy_logits_to_cpu", "_argmax_on_cpu"):
        setattr(model, name, MethodType(getattr(SpyreDFlashQwen3ForCausalLM, name), model))
    host_base = logits.view(batch, block, vocab)[:, 1:]
    greedy = host_base.argmax(-1).tolist()
    seen = []

    def sampler(row, step, num_reqs):
        seen.append((row, step, num_reqs))
        return torch.tensor([vocab - 1 - step, step])

    anchors = torch.tensor([5, 6, 7])
    with torch.inference_mode():
        sampled = SpyreDFlashQwen3ForCausalLM.propose_block(
            model, hidden, anchors, num_reqs=num_reqs, sampler=sampler
        )
        baseline = SpyreDFlashQwen3ForCausalLM.propose_block(model, hidden, anchors)
    assert baseline == greedy
    assert len(seen) == block - 1
    for step, (row, recorded_step, recorded_reqs) in enumerate(seen):
        assert recorded_step == step and recorded_reqs == num_reqs
        assert row.dtype == torch.float32
        assert torch.equal(row, host_base[:num_reqs, step])
    expected = [row.copy() for row in greedy]
    for req in range(num_reqs):
        for step in range(block - 1):
            expected[req][step] = (vocab - 1 - step) if req == 0 else step
    assert sampled == expected
    assert sampled[batch - 1] == greedy[batch - 1]

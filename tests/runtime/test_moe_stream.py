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

"""CPU-only tests for per-layer MoE expert streaming (no Spyre card needed)."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spyre_inference import moe_stream as ms

E, INTER, HIDDEN = 4, 6, 8


def _layer(
    *,
    transposed: bool = False,
    recipe: object | None = SimpleNamespace(activation="gelu_tanh"),
    w13_shape=(E, 2 * INTER, HIDDEN),
    w2_shape=(E, HIDDEN, INTER),
    tp_size: int = 1,
    tp_rank: int = 0,
) -> nn.Module:
    """A stand-in for ``RoutedExperts``: the parameters and flags the planner reads."""
    layer = nn.Module()
    layer.w13_weight = nn.Parameter(torch.empty(w13_shape, dtype=torch.float16), False)
    layer.w2_weight = nn.Parameter(torch.empty(w2_shape, dtype=torch.float16), False)
    layer.spyre_moe_recipe = recipe
    layer.is_fused_checkpoint_transposed = transposed
    parallel = SimpleNamespace(tp_size=tp_size, tp_rank=tp_rank)
    layer.moe_config = SimpleNamespace(moe_parallel_config=parallel)
    return layer


def _tp_layer(tp_size: int, tp_rank: int, **kwargs) -> nn.Module:
    """A layer whose parameters hold ``1/tp_size`` of the intermediate dim, as vLLM builds them."""
    return _layer(
        w13_shape=(E, 2 * INTER // tp_size, HIDDEN),
        w2_shape=(E, HIDDEN, INTER // tp_size),
        tp_size=tp_size,
        tp_rank=tp_rank,
        **kwargs,
    )


def _keys(idx: int, prefix: str = "model.language_model.") -> dict[str, tuple[int, ...]]:
    base = f"{prefix}layers.{idx}."
    return {
        base + "self_attn.q_proj.weight": (8, 8),
        base + "experts.gate_up_proj": (E, 2 * INTER, HIDDEN),
        base + "experts.down_proj": (E, HIDDEN, INTER),
        base + "router.per_expert_scale": (E,),
    }


# ── key matching ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name,expected",
    [
        ("model.language_model.layers.3.experts.gate_up_proj", (3, "gate_up_proj")),
        ("model.language_model.layers.12.experts.down_proj", (12, "down_proj")),
        ("model.layers.0.moe.experts.gate_up_proj", (0, "gate_up_proj")),
        ("layers.7.experts.down_proj", (7, "down_proj")),
        # Not fused expert stacks:
        ("model.layers.0.mlp.gate_up_proj.weight", None),
        ("model.layers.0.experts.5.gate_proj.weight", None),
        ("model.layers.0.router.per_expert_scale", None),
        ("model.embed_tokens.weight", None),
    ],
)
def test_expert_stack_key(name, expected):
    assert ms.expert_stack_key(name) == expected


def test_layer_index_and_is_expert_key():
    assert ms.layer_index("model.language_model.layers.31.router.proj.weight") == 31
    assert ms.layer_index("model.embed_tokens.weight") is None
    assert ms.is_expert_key("model.layers.0.experts.gate_up_proj")
    assert ms.is_expert_key("model.layers.0.experts.5.gate_proj.weight")
    assert not ms.is_expert_key("model.layers.0.router.per_expert_scale")


def test_layer_key_separates_towers_with_the_same_layer_index():
    text = ms.layer_key("model.language_model.layers.3.router.proj.weight")
    vision = ms.layer_key("model.vision_tower.encoder.layers.3.mlp.fc1.weight")
    assert text == ("model.language_model", 3)
    assert vision == ("model.vision_tower.encoder", 3)
    assert text != vision
    assert ms.layer_key("model.embed_tokens.weight") is None


# ── planning ──────────────────────────────────────────────────────────────────


def _plan(shard_dicts, layers):
    shard_keys = [list(d) for d in shard_dicts]
    shapes = {k: v for d in shard_dicts for k, v in d.items()}
    return ms.plan_streaming(shard_keys, shapes, layers)


def test_plan_eligible_and_due_after_last_key_of_layer():
    # Layer 0's per_expert_scale sits *after* layer 1's experts in the file: it must
    # still be flushed after that key, not at the layer boundary.
    keys0, keys1 = _keys(0), _keys(1)
    scale0 = "model.language_model.layers.0.router.per_expert_scale"
    ordered = {k: v for k, v in keys0.items() if k != scale0}
    ordered.update(keys1)
    ordered[scale0] = keys0[scale0]
    plan = _plan([ordered], {0: _layer(), 1: _layer()})

    assert plan.eligible == {0, 1}
    positions = list(ordered)
    assert plan.due[positions.index(scale0)] == [0]
    assert plan.due[len(positions) - 2] == [1]  # last layer-1 key (its scale, before scale0)
    assert not plan.skipped


def test_plan_due_ignores_late_keys_of_another_tower_with_the_same_index():
    # A vision/audio tower layer 0 stored after the text layers must not move the text
    # layer 0's flush to the end of the stream.
    ordered = dict(_keys(0))
    ordered["model.vision_tower.encoder.layers.0.mlp.fc1.weight"] = (8, 8)
    plan = _plan([ordered], {0: _layer()})
    assert plan.eligible == {0}
    assert plan.due == {3: [0]}  # the text layer's own last key, not the vision key at 4


def test_plan_skips_a_layer_index_with_stacks_under_two_prefixes():
    ordered = dict(_keys(0))
    ordered.update(_keys(0, prefix="model.other."))
    plan = _plan([ordered], {0: _layer()})
    assert plan.eligible == set()
    assert "several layer prefixes" in plan.skipped[0]


def test_plan_due_spans_shards():
    k0 = _keys(0)
    shard_a = {k: v for k, v in k0.items() if "experts" in k}
    shard_b = {k: v for k, v in k0.items() if "experts" not in k}
    plan = _plan([shard_a, shard_b], {0: _layer()})
    assert plan.eligible == {0}
    # Last key of layer 0 is the final key of shard b: global position 3.
    assert plan.due == {3: [0]}


def test_plan_orients_transposed_checkpoints():
    keys = _keys(0)
    keys["model.language_model.layers.0.experts.gate_up_proj"] = (E, HIDDEN, 2 * INTER)
    keys["model.language_model.layers.0.experts.down_proj"] = (E, INTER, HIDDEN)
    assert _plan([keys], {0: _layer(transposed=True)}).eligible == {0}
    assert _plan([keys], {0: _layer(transposed=False)}).eligible == set()


@pytest.mark.parametrize(
    "layer,reason",
    [
        (_layer(w13_shape=(E, INTER, HIDDEN), w2_shape=(E, HIDDEN, INTER // 2)), "sharded"),
        (_layer(recipe=None), "recipe"),
    ],
)
def test_plan_skips_ineligible_layers(layer, reason):
    plan = _plan([_keys(0)], {0: layer})
    assert plan.eligible == set()
    assert reason in plan.skipped[0]


@pytest.mark.parametrize("tp_size", [2, 3])
def test_plan_accepts_tp_sharded_params(tp_size):
    # INTER=6 divides by 2 and 3; the checkpoint is unsharded, the parameters are 1/tp.
    plan = _plan([_keys(0)], {0: _tp_layer(tp_size, 0)})
    assert plan.eligible == {0}, plan.skipped


def test_plan_accepts_tp_with_a_transposed_checkpoint():
    keys = _keys(0)
    keys["model.language_model.layers.0.experts.gate_up_proj"] = (E, HIDDEN, 2 * INTER)
    keys["model.language_model.layers.0.experts.down_proj"] = (E, INTER, HIDDEN)
    assert _plan([keys], {0: _tp_layer(2, 1, transposed=True)}).eligible == {0}


def test_plan_skips_a_tp_layer_whose_params_do_not_match_the_checkpoint():
    # INTER=6 at tp=4 is not divisible; params of width 2 are padded, not 1/tp of the checkpoint.
    layer = _layer(w13_shape=(E, 2 * 2, HIDDEN), w2_shape=(E, HIDDEN, 2), tp_size=4, tp_rank=0)
    plan = _plan([_keys(0)], {0: layer})
    assert plan.eligible == set()
    assert "tp_size=4" in plan.skipped[0]


def test_plan_skips_swigluoai_with_tp_but_not_without():
    recipe = SimpleNamespace(activation="swigluoai")
    assert _plan([_keys(0)], {0: _layer(recipe=recipe)}).eligible == {0}
    plan = _plan([_keys(0)], {0: _tp_layer(2, 0, recipe=recipe)})
    assert plan.eligible == set()
    assert "swigluoai" in plan.skipped[0]


def test_plan_skips_missing_module_and_incomplete_pair():
    plan = _plan([_keys(0)], {})
    assert 0 in plan.skipped
    keys = _keys(0)
    del keys["model.language_model.layers.0.experts.down_proj"]
    plan = _plan([keys], {0: _layer()})
    assert "pair" in plan.skipped[0]


def test_plan_ignores_rank2_stacks():
    keys = _keys(0)
    keys["model.language_model.layers.0.experts.gate_up_proj"] = (2 * INTER, HIDDEN)
    plan = _plan([keys], {0: _layer()})
    assert plan.eligible == set()


# ── streamer ──────────────────────────────────────────────────────────────────


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, layer, w13, w2, dtype):
        self.calls.append((layer, w13, w2, dtype))


def test_streamer_flush_orients_frees_params_and_marks_layer():
    layer = _layer(transposed=True)
    rec = _Recorder()
    plan = ms.StreamPlan(eligible={0}, due={})
    streamer = ms.ExpertStreamer({0: layer}, plan, rec)
    gate_up = torch.arange(E * HIDDEN * 2 * INTER, dtype=torch.float32).reshape(
        E, HIDDEN, 2 * INTER
    )
    down = torch.zeros(E, INTER, HIDDEN)
    streamer.add("model.layers.0.experts.gate_up_proj", gate_up)
    streamer.add("model.layers.0.experts.down_proj", down)
    streamer.flush(0)

    ((got_layer, w13, w2, dtype),) = rec.calls
    assert got_layer is layer
    assert dtype == torch.float16  # the model dtype, not the checkpoint's float32
    assert tuple(w13.shape) == (E, 2 * INTER, HIDDEN)
    assert torch.equal(w13, gate_up.transpose(-1, -2))
    assert tuple(w2.shape) == (E, HIDDEN, INTER)
    assert layer.spyre_moe_streamed is True
    assert not hasattr(layer, "w13_weight") and not hasattr(layer, "w2_weight")
    assert streamer.flushed == [0]


def _vllm_rank_params(gate_up, down, tp_size, tp_rank):
    """What vLLM's ``_load_w13`` / ``_load_w2`` leave in the params of one rank."""
    experts, twice_inter, hidden = gate_up.shape
    per_rank = twice_inter // 2 // tp_size
    w13 = torch.empty(experts, 2 * per_rank, hidden)
    w2 = torch.empty(experts, hidden, per_rank)
    for e, fused in enumerate(gate_up.unbind()):
        for half, part in enumerate(fused.chunk(2, dim=0)):  # w1 (gate), w3 (up)
            piece = part.narrow(0, per_rank * tp_rank, per_rank)
            w13[e].narrow(0, half * per_rank, per_rank).copy_(piece)
    for e, d in enumerate(down.unbind()):
        w2[e].copy_(d.narrow(1, per_rank * tp_rank, per_rank))
    return w13, w2


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("tp_size,tp_rank", [(2, 0), (2, 1), (3, 2), (6, 5)])
def test_streamer_flush_slices_this_ranks_part_like_vllm(tp_size, tp_rank, transposed):
    layer = _tp_layer(tp_size, tp_rank, transposed=transposed)
    rec = _Recorder()
    streamer = ms.ExpertStreamer({0: layer}, ms.StreamPlan(eligible={0}), rec)
    gate_up = torch.randn(E, 2 * INTER, HIDDEN)
    down = torch.randn(E, HIDDEN, INTER)
    swap = (lambda t: t.transpose(-1, -2).contiguous()) if transposed else (lambda t: t)
    streamer.add("model.layers.0.experts.gate_up_proj", swap(gate_up))
    streamer.add("model.layers.0.experts.down_proj", swap(down))
    streamer.flush(0)

    ((_, w13, w2, dtype),) = rec.calls
    want13, want2 = _vllm_rank_params(gate_up, down, tp_size, tp_rank)
    assert torch.equal(w13, want13) and torch.equal(w2, want2)
    assert tuple(w13.shape) == (E, 2 * INTER // tp_size, HIDDEN)
    assert dtype == torch.float16


def test_streamer_flush_does_not_slice_at_tp1():
    layer = _layer()
    rec = _Recorder()
    streamer = ms.ExpertStreamer({0: layer}, ms.StreamPlan(eligible={0}), rec)
    gate_up, down = torch.randn(E, 2 * INTER, HIDDEN), torch.randn(E, HIDDEN, INTER)
    streamer.add("model.layers.0.experts.gate_up_proj", gate_up)
    streamer.add("model.layers.0.experts.down_proj", down)
    streamer.flush(0)
    ((_, w13, w2, _),) = rec.calls
    assert w13 is gate_up and w2 is down


def test_check_all_weights_loaded_passes_after_a_streamed_load():
    """vLLM never sees a streamed layer's ``w13_weight`` / ``w2_weight``, so they are never
    reported as loaded. The check passes only because the streamer drops those parameters."""
    from spyre_inference.model_loader import _check_all_weights_loaded

    model = nn.Module()
    model.experts = _layer()
    model.scale = nn.Parameter(torch.ones(E), requires_grad=False)
    loaded = {"scale"}  # what model.load_weights() reports: the streamed stacks are absent

    with pytest.raises(ValueError, match="w13_weight"):
        _check_all_weights_loaded(model, loaded)

    streamer = ms.ExpertStreamer({0: model.experts}, ms.StreamPlan(eligible={0}), _Recorder())
    streamer.add("model.layers.0.experts.gate_up_proj", torch.zeros(E, 2 * INTER, HIDDEN))
    streamer.add("model.layers.0.experts.down_proj", torch.zeros(E, HIDDEN, INTER))
    streamer.flush(0)
    _check_all_weights_loaded(model, loaded)


def test_wait_for_pending_moe_prep_is_a_noop_outside_the_prep_context():
    moe = pytest.importorskip("spyre_inference.moe")
    assert moe.wait_for_pending_moe_prep() is None


def test_streamer_marks_layer_before_handing_work_off():
    """A prep thread may run the relayout later; the layer must already be marked so
    ``process_weights_after_loading`` does not prepare it a second time."""
    layer = _layer()
    seen = []

    def relayout(layer, w13, w2, dtype):
        seen.append(layer.spyre_moe_streamed)

    streamer = ms.ExpertStreamer({0: layer}, ms.StreamPlan(eligible={0}), relayout)
    streamer.add("model.layers.0.experts.gate_up_proj", torch.zeros(E, 2 * INTER, HIDDEN))
    streamer.add("model.layers.0.experts.down_proj", torch.zeros(E, HIDDEN, INTER))
    streamer.flush(0)
    assert seen == [True]


def test_streamer_flush_requires_both_stacks():
    streamer = ms.ExpertStreamer({0: _layer()}, ms.StreamPlan(eligible={0}), _Recorder())
    streamer.add("model.layers.0.experts.down_proj", torch.zeros(E, HIDDEN, INTER))
    with pytest.raises(RuntimeError, match="not both read"):
        streamer.flush(0)


def test_streamer_accepts_only_eligible_layers():
    streamer = ms.ExpertStreamer({}, ms.StreamPlan(eligible={2}), _Recorder())
    assert streamer.accepts("model.layers.2.experts.down_proj")
    assert not streamer.accepts("model.layers.3.experts.down_proj")
    assert not streamer.accepts("model.layers.2.mlp.down_proj.weight")


# ── stream ordering ───────────────────────────────────────────────────────────


def _emit_from(read):
    """The loader's regular per-key path: one ``(name, tensor)`` per key."""

    def emit(name):
        yield name, read(name)

    return emit


def _drive(ordered_names, layers, *, eligible):
    """Run ``stream_shard`` with a consumer that records when each tensor is *processed*."""
    events: list[str] = []
    shard_keys = list(ordered_names)
    plan = ms.plan_streaming([shard_keys], dict(ordered_names), layers)
    assert plan.eligible == eligible

    def relayout(layer, w13, w2, dtype):
        events.append(f"flush:{layer.idx}")

    for idx, layer in layers.items():
        layer.idx = idx
    streamer = ms.ExpertStreamer(layers, plan, relayout)

    def read(name):
        return torch.zeros(ordered_names[name])

    yielded = []
    gen = ms.stream_shard(shard_keys, 0, read_cpu=read, emit=_emit_from(read), streamer=streamer)
    for name, _tensor in gen:
        yielded.append(name)
        events.append(f"loaded:{name}")  # the consumer finishes this tensor before resuming
    streamer.finish()
    return events, yielded


def test_flush_runs_after_last_tensor_of_layer_is_consumed_and_before_next_layer():
    k0, k1 = _keys(0), _keys(1)
    names = {**k0, **k1}
    events, yielded = _drive(names, {0: _layer(), 1: _layer()}, eligible={0, 1})

    scale0 = "loaded:model.language_model.layers.0.router.per_expert_scale"
    q1 = "loaded:model.language_model.layers.1.self_attn.q_proj.weight"
    scale1 = "loaded:model.language_model.layers.1.router.per_expert_scale"
    assert events.index(scale0) < events.index("flush:0") < events.index(q1)
    assert events.index(scale1) < events.index("flush:1")
    # vLLM never sees the fused expert stacks of a streaming layer.
    assert not any("experts" in n for n in yielded)


def test_flush_waits_for_a_scale_stored_after_later_layers():
    k0, k1 = _keys(0), _keys(1)
    scale0 = "model.language_model.layers.0.router.per_expert_scale"
    names = {k: v for k, v in k0.items() if k != scale0}
    names.update(k1)
    names[scale0] = k0[scale0]
    events, _ = _drive(names, {0: _layer(), 1: _layer()}, eligible={0, 1})
    assert events.index("loaded:" + scale0) < events.index("flush:0")


def test_ineligible_layers_pass_through_to_the_consumer():
    layers = {0: _layer(recipe=None)}
    names = _keys(0)
    events, yielded = _drive(names, layers, eligible=set())
    assert set(yielded) == set(names)
    assert not any(e.startswith("flush") for e in events)


def test_stream_shard_without_a_streamer_is_a_passthrough():
    names = list(_keys(0))
    read = lambda n: torch.zeros(1)  # noqa: E731
    gen = ms.stream_shard(names, 5, read_cpu=read, emit=_emit_from(read), streamer=None)
    out = []
    while True:
        try:
            out.append(next(gen)[0])
        except StopIteration as stop:
            assert stop.value == 5 + len(names)
            break
    assert out == names


def test_stream_shard_runs_the_emit_cleanup_before_the_next_key():
    """``emit`` may patch state around its yield (TP shard-on-read sets ``param.tp_rank``);
    it must be restored before the next key is read."""
    state = {"patched": False}
    order = []

    def emit(name):
        state["patched"] = True
        try:
            yield name, torch.zeros(1)
        finally:
            state["patched"] = False

    def read_cpu(name):
        order.append((name, state["patched"]))
        return torch.zeros(1)

    streamer = ms.ExpertStreamer({}, ms.StreamPlan(eligible={0}), _Recorder())
    keys = ["model.layers.1.a.weight", "model.layers.0.experts.down_proj"]
    list(ms.stream_shard(keys, 0, read_cpu=read_cpu, emit=emit, streamer=streamer))
    assert order == [("model.layers.0.experts.down_proj", False)]


# ── real safetensors files ────────────────────────────────────────────────────


def test_plan_and_stream_from_real_safetensors_shards(tmp_path):
    safetensors_torch = pytest.importorskip("safetensors.torch")
    safetensors = pytest.importorskip("safetensors")

    tensors = {k: torch.randn(*shape) for k, shape in {**_keys(0), **_keys(1)}.items()}
    names = sorted(tensors)
    half = len(names) // 2
    paths = []
    for i, chunk in enumerate((names[:half], names[half:])):
        path = tmp_path / f"model-{i}.safetensors"
        safetensors_torch.save_file({k: tensors[k] for k in chunk}, str(path))
        paths.append(str(path))

    shard_keys, shapes = [], {}
    for path in paths:
        # offset_keys() on a plain CPU handle, as the loader's planner calls it.
        with safetensors.safe_open(path, framework="pt", device="cpu") as f:
            keys = list(f.offset_keys())
            for key in keys:
                if ms.expert_stack_key(key) is not None:
                    shapes[key] = tuple(f.get_slice(key).get_shape())
        shard_keys.append(keys)

    layers = {0: _layer(), 1: _layer()}
    plan = ms.plan_streaming(shard_keys, shapes, layers)
    assert plan.eligible == {0, 1}

    seen = {}

    def relayout(layer, w13, w2, dtype):
        seen[id(layer)] = (w13.clone(), w2.clone())

    streamer = ms.ExpertStreamer(layers, plan, relayout)
    pos, yielded = 0, []
    for path, keys in zip(paths, shard_keys):
        with safetensors.safe_open(path, framework="pt", device="cpu") as f:
            gen = ms.stream_shard(
                keys,
                pos,
                read_cpu=f.get_tensor,
                emit=_emit_from(f.get_tensor),
                streamer=streamer,
            )
            while True:
                try:
                    yielded.append(next(gen)[0])
                except StopIteration as stop:
                    pos = stop.value
                    break
    streamer.finish()

    assert pos == len(names)
    assert sorted(streamer.flushed) == [0, 1]
    for idx, layer in layers.items():
        prefix = f"model.language_model.layers.{idx}.experts."
        w13, w2 = seen[id(layer)]
        assert torch.equal(w13, tensors[prefix + "gate_up_proj"])
        assert torch.equal(w2, tensors[prefix + "down_proj"])
    assert not any("experts" in n for n in yielded)


# ── Gemma 4 expert-scale recipe ───────────────────────────────────────────────


def test_gemma4_scale_fold_reads_the_parameter_at_call_time():
    """A loader that swaps parameters after init must not leave the fold on a stale scale."""
    g4 = pytest.importorskip("spyre_inference.models.gemma4")
    from functools import partial

    router = nn.Module()
    router.per_expert_scale = nn.Parameter(torch.ones(E))
    fold = partial(g4._fold_gemma4_expert_scale, router=router)

    # What SpyreModelLoader does: replace the Parameter object, then load into the new one.
    router._parameters["per_expert_scale"] = nn.Parameter(
        torch.tensor([2.0, 3.0, 4.0, 5.0]), requires_grad=False
    )
    out = fold(torch.ones(E, 2, 2, dtype=torch.float16), slice(0, E))
    assert out.dtype == torch.float16
    assert out[:, 0, 0].tolist() == [2.0, 3.0, 4.0, 5.0]
    # A chunk of the stack sees the scale of its own experts.
    chunk = fold(torch.ones(2, 2, 2, dtype=torch.float16), slice(2, 4))
    assert chunk[:, 0, 0].tolist() == [4.0, 5.0]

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

"""The Gemma-4 recipe over the generic Spyre MoE backend.

The two expert forms compute the same function, so one dense reference covers both. The
tests that run them, and the relayout test, need the card: the shapes are scaled down, but
every dim the device sees stays stick-aligned, because the layouts in those regions depend
on it. The intermediate dim reaches that alignment the way a TP shard does — zero-widened
when it lands mid-stick — so the forms are exercised at both a native and a widened width.
Routing semantics, configuration and dispatch are host-side; only the promoted softmax's
lowering needs the card.
"""

import warnings
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

EXPERTS, HIDDEN, INTER, TOP_K = 16, 256, 128, 4
# Gemma 4 26B A4B expert width, split across TP ranks.
GEMMA4_EXPERT_INTER = 704
# gemma-4-26B-A4B's expert count: a whole number of fp16 sticks, so its routing promotes.
GEMMA4_EXPERTS = 128


def _dense_reference(x, probs, gate, up, down, scale, top_k, indices=None):
    """Top-k MoE evaluated one (token, expert) pair at a time, in float32."""
    if indices is None:
        weights, indices = torch.topk(probs.float(), top_k, dim=-1)
    else:
        weights = probs.float().gather(-1, indices)
    weights = weights / weights.sum(-1, keepdim=True)
    out = torch.zeros_like(x, dtype=torch.float32)
    for token in range(x.shape[0]):
        row = x[token : token + 1].float()
        for slot in range(top_k):
            expert = int(indices[token, slot])
            gated = F.gelu(row @ gate[expert].float(), approximate="tanh")
            hidden = gated * (row @ up[expert].float())
            out[token] += (
                (hidden @ down[expert].float()).squeeze(0)
                * float(weights[token, slot])
                * float(scale[expert])
            )
    return out


def _checked_route_indices(route, probs, top_k):
    """Accept either expert at a tie, but check selection and weights on the CPU."""
    assert route.shape == (*probs.shape, 1)
    route = route[..., 0].float()
    assert torch.isfinite(route).all()
    assert (route >= 0).all()
    selected = route > 0
    assert (selected.sum(-1) == top_k).all(), "each row must select exactly top_k experts"
    indices = selected.nonzero()[:, 1].reshape(probs.shape[0], top_k)
    weights = probs.float().gather(-1, indices)
    cutoff = torch.topk(probs.float(), top_k, dim=-1).values[:, -1:]
    # The card's fp16 softmax ties experts a few fp16 ulps apart in fp32.
    slack = 2.0**-8
    assert selected[probs.float() > cutoff * (1 + slack)].all(), (
        "an expert above the CPU top-k cutoff is missing"
    )
    assert (weights >= cutoff * (1 - slack)).all(), (
        "a selected expert is below the CPU top-k cutoff"
    )
    weights = weights / weights.sum(-1, keepdim=True)
    expected = torch.zeros_like(route).scatter_(-1, indices, weights)
    torch.testing.assert_close(route, expected, atol=2e-2, rtol=2e-2)
    return indices


@pytest.mark.parametrize("tied_expert", [1, 2])
def test_checked_route_accepts_either_expert_at_a_tie(tied_expert):
    probs = torch.tensor([[0.4, 0.2, 0.2, 0.1, 0.1]])
    route = torch.zeros(1, 5, 1)
    route[0, 0, 0] = 2 / 3
    route[0, tied_expert, 0] = 1 / 3
    indices = _checked_route_indices(route, probs, 2)
    torch.testing.assert_close(indices, torch.tensor([[0, tied_expert]]))


@pytest.mark.parametrize(
    "route",
    [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.25, 0.25, 0.0, 0.0],
        [0.8, 0.0, 0.0, 0.2, 0.0],
        [0.0, 0.5, 0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0, 0.0],
        [2 / 3, -1 / 3, 0.0, 0.0, 0.0],
        [2 / 3, float("nan"), 0.0, 0.0, 0.0],
    ],
    ids=[
        "too-few",
        "too-many",
        "below-cutoff",
        "drops-higher",
        "wrong-weights",
        "negative",
        "nonfinite",
    ],
)
def test_checked_route_rejects_invalid_selection_or_weights(route):
    probs = torch.tensor([[0.4, 0.2, 0.2, 0.1, 0.1]])
    with pytest.raises(AssertionError):
        _checked_route_indices(torch.tensor(route).reshape(1, 5, 1), probs, 2)


def test_dense_reference_uses_cpu_weights_for_the_selected_experts():
    x = torch.ones(1, 1)
    probs = torch.tensor([[0.4, 0.2, 0.2, 0.1, 0.1]])
    gate = up = torch.ones(5, 1, 1)
    down = torch.arange(1, 6, dtype=torch.float32).reshape(5, 1, 1)
    scale = torch.ones(5)
    results = []
    for tied_expert in (1, 2):
        indices = torch.tensor([[0, tied_expert]])
        actual = _dense_reference(x, probs, gate, up, down, scale, 2, indices)
        expected = F.gelu(x, approximate="tanh") * (2 / 3 + (tied_expert + 1) / 3)
        torch.testing.assert_close(actual, expected)
        results.append(actual)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(results[0], results[1], atol=2e-2, rtol=2e-2)
    untied_probs = torch.tensor([[0.4, 0.3, 0.1, 0.1, 0.1]])
    default_indices = torch.topk(untied_probs, 2, dim=-1).indices
    torch.testing.assert_close(
        _dense_reference(x, untied_probs, gate, up, down, scale, 2),
        _dense_reference(x, untied_probs, gate, up, down, scale, 2, default_indices),
    )


# Exercise the Gemma 4 expert widths for TP=1/2/4, including stick padding on TP shards.
@pytest.fixture(
    scope="module",
    params=[GEMMA4_EXPERT_INTER, GEMMA4_EXPERT_INTER // 2, GEMMA4_EXPERT_INTER // 4],
    ids=["tp1", "tp2", "tp4"],
)
def moe_weights(request):
    """Random expert stacks in the device layout, plus their host copies.

    ``_prepare_layer`` zero-widens an intermediate dim that does not span whole sticks, so
    the device stacks can be wider than the host copies the reference is computed from. The
    added lanes must not reach the result: that inertness is what lets TP narrow ``M``.
    """
    from torch_spyre._C import get_elem_in_stick
    from torch_spyre._inductor import config as spyre_config

    from spyre_inference.moe import (
        _chunk_pool_alias,
        _derive_moe_chunks,
        _down_chunk_pool_alias,
        _to_spyre_expert_weight,
    )

    inter = request.param
    stick = get_elem_in_stick(torch.float16)
    pad = -inter % stick
    torch.manual_seed(0)
    host = {
        "gate": torch.randn(EXPERTS, HIDDEN, inter, dtype=torch.float16) * 0.05,
        "up": torch.randn(EXPERTS, HIDDEN, inter, dtype=torch.float16) * 0.05,
        "down": torch.randn(EXPERTS, inter, HIDDEN, dtype=torch.float16) * 0.05,
    }
    host["scale"] = torch.rand(EXPERTS, dtype=torch.float16) + 0.5
    stacks = {
        "gate": host["gate"],
        "up": host["up"],
        "down": host["down"] * host["scale"].view(EXPERTS, 1, 1),
    }
    if pad:
        stacks["gate"] = F.pad(stacks["gate"], (0, pad))
        stacks["up"] = F.pad(stacks["up"], (0, pad))
        stacks["down"] = F.pad(stacks["down"], (0, 0, 0, pad))
    chunks = _derive_moe_chunks(HIDDEN, TOP_K, stick, spyre_config.sencores)
    device = {
        name: _to_spyre_expert_weight(stacks[name], (), kernel_order=False)
        for name in ("gate", "up")
    }
    device["down"] = _to_spyre_expert_weight(stacks["down"], (), kernel_order=True)
    device["down_alias"] = _down_chunk_pool_alias(device["down"], chunks)
    device["gate_alias"] = _chunk_pool_alias(device["gate"], chunks)
    device["up_alias"] = _chunk_pool_alias(device["up"], chunks)
    device["chunks"] = chunks
    return host, device


# Minimum logit gap kept at the top-k boundary: the card breaks ties toward the higher expert
# and rounds the routing softmax to 9 fraction bits, so its near-ties need not match the CPU's.
_TOPK_MARGIN = 2.0**-5


def _with_topk_margin(logits, top_k):
    # A common lift of a close row's top k keeps the selected set and its routing weights.
    order = torch.sort(logits.float(), dim=-1, descending=True, stable=True).indices
    ranked = logits.float().gather(-1, order)
    close = (ranked[:, top_k - 1] - ranked[:, top_k]) < _TOPK_MARGIN
    lift = torch.zeros_like(logits).scatter_(-1, order[:, :top_k], _TOPK_MARGIN)
    logits = torch.where(close.unsqueeze(-1), logits + lift, logits)
    ranked = torch.sort(logits.float(), dim=-1, descending=True).values
    assert (ranked[:, top_k - 1] - ranked[:, top_k] > _TOPK_MARGIN / 2).all()
    return logits


def _inputs(num_tokens, routing_margin=True):
    gen = torch.Generator().manual_seed(num_tokens)
    x = torch.randn(num_tokens, HIDDEN, dtype=torch.float16, generator=gen) * 0.5
    logits = torch.randn(num_tokens, EXPERTS, dtype=torch.float16, generator=gen)
    if routing_margin:
        logits = _with_topk_margin(logits, TOP_K)
    return x, logits


def test_routing_recipes_agree_under_renormalization():
    """Each recipe is pinned to its own formula, and to agreeing with the other.

    The backend only claims ``renormalize=True`` layers, and there both spellings are
    ``exp(logit)`` over the sum across the selected set. They differ only in the graph.
    """
    from spyre_inference.moe import _routing_weights

    logits = torch.tensor([[0.5, -1.0, 2.0, 1.5]], dtype=torch.float32)

    standard, standard_indices = _routing_weights(logits, 2, "topk_softmax", logits.dtype)
    selected, expected_indices = torch.topk(logits, 2, dim=-1)
    torch.testing.assert_close(standard_indices, expected_indices)
    torch.testing.assert_close(standard, torch.softmax(selected, dim=-1))

    gemma, gemma_indices = _routing_weights(logits, 2, "full_softmax", logits.dtype)
    top_probs, expected_indices = torch.topk(torch.softmax(logits, dim=-1), 2, dim=-1)
    torch.testing.assert_close(gemma_indices, expected_indices)
    torch.testing.assert_close(gemma, top_probs / top_probs.sum(-1, keepdim=True))

    torch.testing.assert_close(standard_indices, gemma_indices)
    torch.testing.assert_close(standard, gemma)


def test_routing_promotes_only_across_whole_transport_dtype_sticks(monkeypatch):
    """The gate is the TRANSPORT dtype's stick, not fp32's: it is the cast's source that
    has to be unpadded. The two rules differ, and getting it wrong is not caught by the
    aligned/unaligned pair alone -- a count that spans whole fp32 sticks but a partial
    fp16 one would promote and then fail to lower at one token, so it is asserted here.
    """
    from torch_spyre._C import get_elem_in_stick

    from spyre_inference import moe as moe_module

    warned = []
    monkeypatch.setattr(moe_module.logger, "warning_once", lambda msg, *args: warned.append(args))

    stick = get_elem_in_stick(torch.float16)
    assert moe_module._route_reduce_dtype(2 * stick, torch.float16) is torch.float32
    assert warned == [], "the promoted reduction is not a degraded path"
    assert moe_module._route_reduce_dtype(stick + 1, torch.float16) is torch.float16
    assert warned == [(stick + 1, torch.float16, stick)]

    # Whole fp32 sticks, partial fp16 stick: 96 experts on today's geometry. Measured on
    # a card, every such count (32/96/160/224) fails to lower at 1, 2 and 8 tokens, while
    # 64/128/192 lower at all three -- so the fp16 stick is the rule, at every shape.
    fp32_stick = get_elem_in_stick(torch.float32)
    misaligned = 3 * fp32_stick
    assert misaligned % fp32_stick == 0 and misaligned % stick != 0
    warned.clear()
    assert moe_module._route_reduce_dtype(misaligned, torch.float16) is torch.float16
    assert warned == [(misaligned, torch.float16, stick)]


def test_probs_reduce_in_the_given_dtype_and_return_the_transport_dtype():
    from spyre_inference.moe import _probs

    logits = torch.randn(4, GEMMA4_EXPERTS, dtype=torch.float16)
    promoted = _probs(logits, torch.float32)
    assert promoted.dtype == torch.float16
    torch.testing.assert_close(promoted, torch.softmax(logits.float(), dim=-1).half())
    torch.testing.assert_close(_probs(logits, torch.float16), torch.softmax(logits, dim=-1))


@pytest.mark.parametrize("tokens", [1, 8])
@pytest.mark.unit_smoke(rows=["1"])
def test_promoted_routing_softmax_lowers_on_spyre(tokens):
    """``frontend_pool_allocation`` is the config ``apply_monolithic`` runs the region under;
    a fallback that only manifests there would otherwise escape. One token is the decode
    shape and 8 a prefill one; the promoted softmax has to lower at both.
    """
    from spyre_testing_plugin.pytest_plugin import spyre_available
    from torch_spyre._inductor import config as spyre_config
    from torch_spyre.ops.fallbacks import FallbackWarning

    from spyre_inference.moe import _probs

    if not spyre_available():
        pytest.skip("Spyre device not available")

    logits = torch.randn(tokens, GEMMA4_EXPERTS, dtype=torch.float16)
    region = torch.compile(_probs, backend="inductor", fullgraph=True, dynamic=False)
    with (
        spyre_config.patch({"frontend_pool_allocation": True}),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always", FallbackWarning)
        actual = region(logits.to("spyre"), torch.float32)

    fallbacks = [str(w.message) for w in caught if issubclass(w.category, FallbackWarning)]
    assert not fallbacks, f"the promoted routing softmax fell back to CPU: {fallbacks}"
    torch.testing.assert_close(
        actual.cpu(), torch.softmax(logits.float(), dim=-1).half(), atol=2e-3, rtol=2e-3
    )


def test_dense_topk_weights_are_softmax_over_the_selected_logits():
    """The dense prefill weights, against the formula rather than against the decode form.

    Both forms now share ``_routing_weights``, so they agree by construction; what still
    needs pinning is the formula that shared helper implements.
    """
    from spyre_inference.moe import _topk_probs

    logits = torch.tensor([[0.5, -1.0, 2.0, 1.5], [-0.25, 3.0, 0.75, -2.0]], dtype=torch.float32)
    dense = _topk_probs(logits, 2)
    expected_weights, indices = torch.topk(logits, 2, dim=-1)
    expected = torch.zeros_like(logits).scatter(
        -1, indices, torch.softmax(expected_weights, dim=-1)
    )
    torch.testing.assert_close(dense, expected)


def test_selected_routing_matches_the_general_routing_form():
    """The topk path skips the re-normalize the full-softmax path needs.

    That is only legal because these weights already have exactly ``top_k`` live slots
    summing to one, so the two forms must come out identical.
    """
    from torch_spyre._C import get_elem_in_stick

    from spyre_inference.moe import (
        _moe_persistent_routing,
        _moe_persistent_selected_routing,
        _topk_probs,
    )

    torch.manual_seed(0)
    logits = torch.randn(8, EXPERTS, dtype=torch.float16)
    dense = _topk_probs(logits, TOP_K)
    assert (dense != 0).sum(-1).tolist() == [TOP_K] * logits.shape[0]
    torch.testing.assert_close(dense.sum(-1), torch.ones(logits.shape[0], dtype=torch.float16))

    stick = get_elem_in_stick(torch.float16)
    identity = torch.eye(stick, dtype=torch.float16)
    torch.testing.assert_close(
        _moe_persistent_selected_routing(dense, identity, stick),
        _moe_persistent_routing(dense, identity, TOP_K, stick),
    )


def _unquantized_method():
    """What vLLM installs for an unquantized layer — the Spyre OOT subclass, here."""
    from spyre_inference.moe import SpyreUnquantizedFusedMoEMethod

    return object.__new__(SpyreUnquantizedFusedMoEMethod)


def _generic_layer(*, moe_config=None, enable_eplb=False, **overrides):
    """An upstream ``RoutedExperts`` the backend would claim, with no model adapter."""
    moe = {
        "num_logical_experts": EXPERTS,
        "num_experts": EXPERTS,
        "tp_size": 1,
        "ep_size": 1,
        "dp_size": 1,
        "pcp_size": 1,
        "sp_size": 1,
        "is_lora_enabled": False,
        "has_bias": False,
        "in_dtype": torch.float16,
    } | (moe_config or {})
    fields = {
        "custom_routing_function": None,
        "activation": SimpleNamespace(value="silu"),
        "global_num_experts": EXPERTS,
        "local_num_experts": EXPERTS,
        "renormalize": True,
        "apply_router_weight_on_input": False,
        "quant_config": None,
        "quant_method": _unquantized_method(),
    } | overrides
    return SimpleNamespace(
        moe_config=SimpleNamespace(
            moe_parallel_config=SimpleNamespace(enable_eplb=enable_eplb), **moe
        ),
        **fields,
    )


def test_post_load_rejects_an_unconfigured_layer(monkeypatch):
    """An architecture must opt in before the backend destroys source weights."""
    from spyre_inference import moe as moe_module

    prepared = []
    monkeypatch.setattr(moe_module, "_prepare_layer", prepared.append)
    method = object.__new__(moe_module.SpyreUnquantizedFusedMoEMethod)

    with pytest.raises(NotImplementedError, match="explicit model-specific recipe"):
        method.process_weights_after_loading(_generic_layer())
    assert prepared == []


def test_post_load_advertises_no_preprocessed_weight_support(monkeypatch):
    """The destructive relayout cannot consume a vLLM preprocessed weight cache. The
    parent sets the flag per instance, so it is read off one, with the parent saying yes."""
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    from spyre_inference.moe import SpyreUnquantizedFusedMoEMethod

    def parent_init(self, moe):
        self.supports_pre_processed_weights = True

    monkeypatch.setattr(UnquantizedFusedMoEMethod, "__init__", parent_init)
    assert not SpyreUnquantizedFusedMoEMethod(object()).supports_pre_processed_weights


_STANDARD = ("silu", "topk_softmax")


def _identity_down(weight, experts):
    return weight


@pytest.mark.parametrize(
    ("overrides", "recipe_args", "match"),
    [
        # Every parallel axis but TP and one engine's EP must be local.
        ({"moe_config": {"ep_size": 2}, "expert_map": None}, _STANDARD, "contiguous block"),
        ({"moe_config": {"dp_size": 2}}, _STANDARD, "local experts"),
        ({"moe_config": {"pcp_size": 2}}, _STANDARD, "local experts"),
        ({"moe_config": {"sp_size": 2}}, _STANDARD, "local experts"),
        # Load balancing replicates experts the relayout would stack wrongly.
        ({"enable_eplb": True}, _STANDARD, "enable_eplb=True"),
        # The remaining upstream knobs the two Spyre forms cannot express.
        ({"local_num_experts": EXPERTS // 2}, _STANDARD, "remapped experts"),
        ({"renormalize": False}, _STANDARD, "normalized top-k"),
        ({"apply_router_weight_on_input": True}, _STANDARD, "input-weighted"),
        # A down-weight transform scales w2 and never sees w2_bias.
        ({"moe_config": {"has_bias": True}}, (*_STANDARD, _identity_down), "prepare_down_weight"),
        ({"quant_method": object()}, _STANDARD, "quantized experts"),
        ({"moe_config": {"is_lora_enabled": True}}, _STANDARD, "LoRA experts"),
        # The recipe's activation must be the one the layer actually asks for.
        ({}, ("gelu_tanh", "topk_softmax"), "requires activation="),
        # Only model adapters may request a non-standard upstream routing recipe.
        ({}, ("silu", "full_softmax"), "model-specific"),
    ],
)
def test_configure_rejects_what_the_spyre_forms_cannot_express(overrides, recipe_args, match):
    """Everything unsupported has to be refused here, before the post-load hook frees w13/w2."""
    from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

    layer = _generic_layer(**overrides)
    with pytest.raises(NotImplementedError, match=match):
        configure_spyre_moe_layer(layer, SpyreMoERecipe(*recipe_args))


def test_configure_accepts_tensor_parallel_experts():
    """TP only narrows each expert's intermediate dim; MoERunner all-reduces the parts."""
    from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

    layer = _generic_layer(moe_config={"tp_size": 2})
    configure_spyre_moe_layer(layer, SpyreMoERecipe(*_STANDARD))
    assert layer.spyre_moe_regions == {}


def test_configure_claims_an_unquantized_layer_of_a_quantized_model():
    """A quantized checkpoint hands its ignored MoE layers back unquantized; claim those."""
    from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

    layer = _generic_layer(quant_config=object())
    configure_spyre_moe_layer(layer, SpyreMoERecipe(*_STANDARD))
    assert layer.spyre_moe_recipe.routing == "topk_softmax"


def _dispatch_recorder(monkeypatch, fail_on=None):
    """Swap the compiled regions for recorders: dispatch order, without the device."""
    from contextlib import nullcontext

    from spyre_inference import moe as moe_module

    calls, resets = [], []

    def fake_region(layer, name, fn):
        def run(*args):
            calls.append((name, fn.__name__))
            if name == fail_on:
                raise RuntimeError("region blew up")
            return torch.zeros(args[1].shape[0] if name == "gathered_batch" else 1)

        return run

    monkeypatch.setattr(moe_module, "_region", fake_region)
    monkeypatch.setattr(moe_module, "_compiler_scopes", lambda: (nullcontext(), nullcontext()))
    monkeypatch.setattr(moe_module, "_name_persistent_dims", lambda *args: None)
    monkeypatch.setattr(moe_module, "_reset_named_dims", lambda: resets.append(1))
    return calls, resets


def _dispatch_layer(routing):
    from spyre_inference.moe import SpyreMoERecipe

    activation = "gelu_tanh" if routing == "full_softmax" else "silu"
    return SimpleNamespace(
        spyre_moe_recipe=SpyreMoERecipe(activation, routing),
        spyre_moe_gate=None,
        spyre_moe_up=None,
        spyre_moe_down=None,
        spyre_moe_down_alias=None,
        # Divides both widths ``_apply`` builds, so these tests hit the token bound, not the guard.
        spyre_moe_stick=16,
        spyre_moe_chunks=4,
        spyre_moe_route_dtype=torch.float16,
        spyre_moe_biases=None,
        top_k=TOP_K,
    )


def _apply(layer, tokens):
    from spyre_inference.moe import SpyreUnquantizedFusedMoEMethod

    method = object.__new__(SpyreUnquantizedFusedMoEMethod)
    return method.apply_monolithic(layer, torch.zeros(tokens, HIDDEN), torch.zeros(tokens, EXPERTS))


def _opaque_warm_model(monkeypatch, stick):
    """A model with one MoE layer whose ``apply_monolithic`` records the token counts it saw."""
    import sys

    from spyre_inference import moe as moe_module

    calls = []
    layer = torch.nn.Module()
    layer.spyre_moe_regions = {}
    layer.spyre_moe_gate = torch.zeros(1, dtype=torch.float16)
    layer.hidden_size, layer.global_num_experts = HIDDEN, EXPERTS
    layer.quant_method = SimpleNamespace(
        apply_monolithic=lambda layer, x, logits: calls.append((x.shape, logits.shape))
    )
    model = torch.nn.Module()
    model.dense = torch.nn.Module()
    model.experts = layer
    monkeypatch.setitem(sys.modules, "torch_spyre", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "torch_spyre._C", SimpleNamespace(get_elem_in_stick=lambda dtype: stick)
    )
    compiled = []
    monkeypatch.setattr(
        moe_module.torch, "compile", lambda fn, **kwargs: compiled.append(kwargs) or fn
    )
    return model, calls, compiled


def test_warming_the_opaque_regions_runs_the_experts_for_the_off_stick_sizes(monkeypatch):
    """Sizes that are a multiple of the stick trace into the block graph and need nothing."""
    from spyre_inference.moe import warm_opaque_regions

    model, calls, compiled = _opaque_warm_model(monkeypatch, stick=16)
    warm_opaque_regions(model, [1, 4, 16, 512], torch.device("cpu"))

    assert calls == [((1, HIDDEN), (1, EXPERTS)), ((4, HIDDEN), (4, EXPERTS))]
    # Both inputs pass through one compiled identity, so they carry a compiled layout.
    assert compiled == [{"backend": "inductor", "fullgraph": True, "dynamic": False}]


def test_warming_the_opaque_regions_is_a_no_op_without_them(monkeypatch):
    from spyre_inference.moe import warm_opaque_regions

    model, calls, compiled = _opaque_warm_model(monkeypatch, stick=1)
    warm_opaque_regions(model, [1, 4, 16], torch.device("cpu"))
    assert calls == [] and compiled == []  # every size is stick-aligned

    warm_opaque_regions(torch.nn.Module(), [1, 4, 16], torch.device("cpu"))
    assert calls == []  # a dense model has no MoE layer


def test_single_token_dispatches_to_the_gathered_form(monkeypatch):
    """One token takes the gathered region, whose combine is the only legal layout there."""
    calls, resets = _dispatch_recorder(monkeypatch)
    _apply(_dispatch_layer("full_softmax"), tokens=1)
    assert calls == [("gathered", "_gathered")]
    assert resets == [], "the gathered form declares no persistent dims to reset"


def test_a_small_batch_uses_the_compiled_gathered_loop(monkeypatch):
    """Below the bound the packed batch is handled by one compiled gathered loop."""
    monkeypatch.setenv("SPYRE_MOE_GATHERED_MAX_TOKENS", "4")
    calls, resets = _dispatch_recorder(monkeypatch)
    out = _apply(_dispatch_layer("full_softmax"), tokens=3)
    assert calls == [("gathered_batch", "_gathered_tokens")]
    assert out.shape[0] == 3, "the per-token results must be reassembled into one batch"
    assert resets == [], "the gathered form declares no persistent dims to reset"


def test_a_batch_whose_rows_are_not_stick_addressable_takes_the_all_expert_form(monkeypatch):
    """An expert count narrower than a stick leaves rows unaddressable, so gathered is skipped."""
    monkeypatch.setenv("SPYRE_MOE_GATHERED_MAX_TOKENS", "4")
    calls, resets = _dispatch_recorder(monkeypatch)
    layer = _dispatch_layer("full_softmax")
    layer.spyre_moe_stick = 64
    _apply(layer, tokens=2)
    assert calls == [("probs", "_probs"), ("route", "_route"), ("experts", "_experts")]
    assert resets == [1]


def test_a_batch_at_an_unaddressable_storage_offset_takes_the_all_expert_form(monkeypatch):
    """Both widths span whole sticks here, so a width-only check would wrongly admit the batch."""
    from spyre_inference.moe import SpyreUnquantizedFusedMoEMethod

    monkeypatch.setenv("SPYRE_MOE_GATHERED_MAX_TOKENS", "4")
    calls, resets = _dispatch_recorder(monkeypatch)
    layer = _dispatch_layer("full_softmax")
    method = object.__new__(SpyreUnquantizedFusedMoEMethod)
    offset = layer.spyre_moe_stick // 2
    x = torch.zeros(2 * HIDDEN + offset)[offset:].view(2, HIDDEN)
    logits = torch.zeros(2 * EXPERTS + offset)[offset:].view(2, EXPERTS)
    assert x.shape[-1] % layer.spyre_moe_stick == 0, "the widths must be stick multiples"
    assert logits.shape[-1] % layer.spyre_moe_stick == 0, "the widths must be stick multiples"

    method.apply_monolithic(layer, x, logits)
    assert calls == [("probs", "_probs"), ("route", "_route"), ("experts", "_experts")]
    assert resets == [1]


def test_above_the_gathered_bound_the_all_expert_form_takes_the_batch(monkeypatch):
    """The bound is the seam: one token past it the whole batch goes all-expert."""
    monkeypatch.setenv("SPYRE_MOE_GATHERED_MAX_TOKENS", "2")
    calls, resets = _dispatch_recorder(monkeypatch)
    _apply(_dispatch_layer("full_softmax"), tokens=3)
    assert calls == [("probs", "_probs"), ("route", "_route"), ("experts", "_experts")]
    assert resets == [1]


def test_single_chunk_layout_uses_gathered_dispatch(monkeypatch):
    calls, resets = _dispatch_recorder(monkeypatch)
    layer = _dispatch_layer("full_softmax")
    layer.spyre_moe_chunks = 1

    _apply(layer, tokens=1)

    assert calls == [("gathered", "_gathered")]
    assert resets == []


@pytest.mark.parametrize(
    ("routing", "routing_fn", "route_fn"),
    [("full_softmax", "_probs", "_route"), ("topk_softmax", "_topk_probs", "_route_selected")],
)
def test_multi_token_dispatch_picks_the_recipe_routing(monkeypatch, routing, routing_fn, route_fn):
    """The persistent form runs routing -> route -> experts for the selected recipe."""
    monkeypatch.setenv("SPYRE_MOE_GATHERED_MAX_TOKENS", "4")
    calls, resets = _dispatch_recorder(monkeypatch)
    _apply(_dispatch_layer(routing), tokens=8)
    assert calls == [
        ("probs" if routing == "full_softmax" else "topk_probs", routing_fn),
        ("route" if routing == "full_softmax" else "route_selected", route_fn),
        ("experts", "_experts"),
    ]
    assert resets == [1]


def test_named_dims_are_reset_when_a_region_raises(monkeypatch):
    """Unconditional reset: on an Inductor cache hit stale names leak into the next graph."""
    monkeypatch.setenv("SPYRE_MOE_GATHERED_MAX_TOKENS", "4")
    calls, resets = _dispatch_recorder(monkeypatch, fail_on="experts")
    with pytest.raises(RuntimeError, match="region blew up"):
        _apply(_dispatch_layer("topk_softmax"), tokens=8)
    assert resets == [1], "the reset must survive a failing region"


@pytest.mark.parametrize(
    ("routing", "expected"),
    [
        ("full_softmax", ["_probs", "_route", "_moe_persistent_in_graph"]),
        ("topk_softmax", ["_topk_probs", "_route_selected", "_moe_persistent_in_graph"]),
    ],
)
def test_traced_dispatch_inlines_the_persistent_form_without_compiled_regions(
    monkeypatch, routing, expected
):
    """Inside the block graph the forms are traced directly, routing in the logits' dtype."""
    from spyre_inference import moe as moe_module

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(moe_module, "_region", lambda *args: pytest.fail("entered a region"))
    calls = []
    for name in ("_gathered", "_gathered_tokens", "_probs", "_topk_probs", "_route"):
        monkeypatch.setattr(
            moe_module, name, lambda *args, _name=name: calls.append((_name, args[-1]))
        )
    monkeypatch.setattr(moe_module, "_experts", lambda *args: pytest.fail("ran the region form"))
    for name in ("_route_selected", "_moe_persistent_in_graph"):
        monkeypatch.setattr(
            moe_module, name, lambda *args, _name=name, **kwargs: calls.append((_name,))
        )

    _apply(_dispatch_layer(routing), tokens=64)
    assert [call[0] for call in calls] == expected
    if expected[0] == "_probs":
        assert calls[0][1] == torch.float32, "routing must stay in the logits' dtype in-graph"


@pytest.mark.parametrize(
    ("group", "token_range", "expected"),
    [(1, None, [1, 1, 1, 1]), (4, (256, 512), [1, 4, 4, 1]), (4, (64, 1024), [4, 4, 4, 4])],
)
def test_the_recipe_sets_the_experts_per_trip_of_each_traced_batch(
    monkeypatch, group, token_range, expected
):
    """The recipe's group applies to traced batches in its token range; others run one."""
    from torch_spyre._inductor import config as spyre_config

    from spyre_inference import moe as moe_module
    from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

    layer = _generic_layer()
    recipe = SpyreMoERecipe(*_STANDARD, expert_group=group, expert_group_tokens=token_range)
    with spyre_config.patch({"sencores": 32}):
        configure_spyre_moe_layer(layer, recipe)
    assert layer.spyre_moe_recipe == recipe

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    seen = []
    monkeypatch.setattr(moe_module, "_topk_probs", lambda *args: None)
    monkeypatch.setattr(moe_module, "_route_selected", lambda *args: None)
    monkeypatch.setattr(
        moe_module, "_moe_persistent_in_graph", lambda *args, group: seen.append(group)
    )
    dispatch = _dispatch_layer("topk_softmax")
    # The configured layer's own recipe, so the loop sees exactly what configure stored.
    dispatch.spyre_moe_recipe = layer.spyre_moe_recipe
    for tokens in (1024, 512, 256, 64):
        _apply(dispatch, tokens=tokens)
    assert seen == expected


@pytest.mark.parametrize(
    ("group", "token_range"),
    [(4, None), (4, (0, 512)), (4, (512, 256)), (0, (256, 512)), (-1, (256, 512))],
)
def test_a_grouping_recipe_needs_a_positive_group_and_a_token_range(group, token_range):
    from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

    recipe = SpyreMoERecipe(*_STANDARD, expert_group=group, expert_group_tokens=token_range)
    with pytest.raises(ValueError, match="expert_group="):
        configure_spyre_moe_layer(_generic_layer(), recipe)


@pytest.mark.parametrize(("group", "cores"), [(3, 32), (64, 32), (16, 24), (8, 24), (4, 2)])
def test_a_recipe_group_that_does_not_fit_runs_one_expert_per_trip(group, cores):
    """The cores belong to the deployment, so the group yields: 3 does not divide the 16
    experts, 64 and 4 are more than the cores, and on 24 cores 16 breaks the cores and 8 the
    64-token stick."""
    from torch_spyre._inductor import config as spyre_config

    from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

    layer = _generic_layer()
    recipe = SpyreMoERecipe(*_STANDARD, expert_group=group, expert_group_tokens=(256, 512))
    with spyre_config.patch({"sencores": cores}):
        configure_spyre_moe_layer(layer, recipe)
    assert layer.spyre_moe_recipe.expert_group == 1


def test_the_expert_group_leaves_unsupported_layers_rejected():
    """Grouping changes no admission rule."""
    from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

    recipe = SpyreMoERecipe(*_STANDARD, expert_group=4, expert_group_tokens=(256, 512))
    for overrides, match in (
        ({"quant_method": object()}, "quantized experts"),
        ({"moe_config": {"ep_size": 2}, "expert_map": None}, "contiguous block"),
        ({"moe_config": {"is_lora_enabled": True}}, "LoRA experts"),
    ):
        with pytest.raises(NotImplementedError, match=match):
            configure_spyre_moe_layer(_generic_layer(**overrides), recipe)


def test_moe_runner_traces_only_stick_aligned_batches():
    """In-graph routing only lowers at whole sticks; other batches keep the opaque op."""
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    from spyre_inference.moe import SpyreMoERunner

    assert op_registry_oot["MoERunner"] is SpyreMoERunner
    runner = object.__new__(SpyreMoERunner)
    runner.moe_config = SimpleNamespace(in_dtype=torch.float16)
    runner._shared_experts = None
    runner._select_forward()
    assert runner._entry_for(512) is moe_runner._moe_forward
    assert runner._entry_for(8) is torch.ops.vllm.moe_forward
    runner._shared_experts = object()
    assert runner._entry_for(64) is moe_runner._moe_forward_shared
    assert runner._entry_for(3) is torch.ops.vllm.moe_forward_shared


def test_post_load_builds_the_quant_config_before_the_first_traced_call(monkeypatch):
    """Built lazily in a traced block, it becomes a guard warmup flips: a re-trace mid-serving."""
    from types import MethodType

    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    from spyre_inference import moe as moe_module
    from spyre_inference.moe import SpyreUnquantizedFusedMoEMethod

    monkeypatch.setattr(moe_module, "_prepare_layer", lambda layer: None)
    method = object.__new__(SpyreUnquantizedFusedMoEMethod)
    method.moe = SimpleNamespace(has_bias=False)
    method.moe_quant_config = None
    layer = SimpleNamespace(spyre_moe_recipe=object(), quant_method=method)
    init = RoutedExperts._ensure_moe_quant_config_init
    layer._ensure_moe_quant_config_init = MethodType(init, layer)

    method.process_weights_after_loading(layer)
    assert method.moe_quant_config is not None


@pytest.mark.parametrize(
    "chunks_override", [None, 1, 2], ids=["derived", "single_chunk", "override"]
)
@pytest.mark.unit_smoke(rows=["tp1-single_chunk"])
def test_gathered_matches_dense_reference(moe_weights, chunks_override):
    """The gathered form matches the dense reference at its derived and override layouts.

    ``EXPERTS`` does not span whole sticks, so routing reduces in the transport dtype.
    """
    from torch_spyre._C import get_elem_in_stick
    from torch_spyre._inductor import config as spyre_config

    from spyre_inference.moe import (
        _chunk_entry_constants,
        _chunk_pool_alias,
        _down_chunk_pool_alias,
        _moe_gathered,
    )

    host, device = moe_weights
    x, logits = _inputs(1)
    stick = get_elem_in_stick(torch.float16)
    chunks = device["chunks"] if chunks_override is None else chunks_override
    if chunks == device["chunks"]:
        gate_alias = device["gate_alias"]
        up_alias = device["up_alias"]
        down_alias = device["down_alias"]
    else:
        gate_alias = _chunk_pool_alias(device["gate"], chunks)
        up_alias = _chunk_pool_alias(device["up"], chunks)
        down_alias = _down_chunk_pool_alias(device["down"], chunks)

    chunk_scale, chunk_offsets = _chunk_entry_constants(chunks)
    region = torch.compile(_moe_gathered, backend="inductor", fullgraph=True, dynamic=False)
    with spyre_config.patch({"frontend_pool_allocation": True}):
        actual = region(
            x.to("spyre"),
            logits.to("spyre"),
            gate_alias,
            up_alias,
            down_alias,
            TOP_K,
            chunks,
            stick,
            logits.dtype,
            "full_softmax",
            "gelu_tanh",
            chunk_scale=chunk_scale,
            chunk_offsets=chunk_offsets,
        )

    expected = _dense_reference(
        x,
        torch.softmax(logits, dim=-1),
        host["gate"],
        host["up"],
        host["down"],
        host["scale"],
        TOP_K,
    )
    torch.testing.assert_close(actual.cpu().float(), expected, atol=2e-2, rtol=2e-2)


def test_gathered_rejects_whole_expert_down_pool():
    from spyre_inference.moe import _moe_gathered

    x = torch.zeros((1, 8), dtype=torch.float16)
    logits = torch.zeros((1, 1), dtype=torch.float16)
    gate = torch.zeros((4, 2, 3), dtype=torch.float16)
    down = torch.zeros((1, 3, 8), dtype=torch.float16)

    with pytest.raises(ValueError, match="gathered down pool"):
        _moe_gathered(
            x,
            logits,
            gate,
            gate,
            down,
            1,
            4,
            4,
            torch.float16,
            "full_softmax",
            "gelu_tanh",
            chunk_scale=None,
            chunk_offsets=None,
        )


# Row ``t`` of the router logits starts at ``t * num_experts``, which must span whole sticks to
# be addressable. ``EXPERTS`` above deliberately does not, so the fallback is covered too.
STICK_EXPERTS = 64


@pytest.fixture(scope="module")
def stick_aligned_moe_weights():
    """Expert stacks whose count spans whole sticks, so a row slice is addressable."""
    from torch_spyre._C import get_elem_in_stick
    from torch_spyre._inductor import config as spyre_config

    from spyre_inference.moe import (
        _chunk_entry_constants,
        _chunk_pool_alias,
        _derive_moe_chunks,
        _down_chunk_pool_alias,
        _to_spyre_expert_weight,
    )

    torch.manual_seed(0)
    host = {
        "gate": torch.randn(STICK_EXPERTS, HIDDEN, INTER, dtype=torch.float16) * 0.05,
        "up": torch.randn(STICK_EXPERTS, HIDDEN, INTER, dtype=torch.float16) * 0.05,
        "down": torch.randn(STICK_EXPERTS, INTER, HIDDEN, dtype=torch.float16) * 0.05,
    }
    host["scale"] = torch.ones(STICK_EXPERTS, dtype=torch.float16)
    stick = get_elem_in_stick(torch.float16)
    chunks = _derive_moe_chunks(HIDDEN, TOP_K, stick, spyre_config.sencores)
    device = {
        "gate": _to_spyre_expert_weight(host["gate"], ()),
        "up": _to_spyre_expert_weight(host["up"], ()),
        "down": _to_spyre_expert_weight(host["down"], (), kernel_order=True),
    }
    device["down_alias"] = _down_chunk_pool_alias(device["down"], chunks)
    device["gate_alias"] = _chunk_pool_alias(device["gate"], chunks)
    device["up_alias"] = _chunk_pool_alias(device["up"], chunks)
    device["chunks"] = chunks
    device["chunk_scale"], device["chunk_offsets"] = _chunk_entry_constants(chunks)
    return host, device


# 3 is the bucket the e2e quality gate decodes at; ``T`` sets the row count each row is copied
# out of, so 4 does not subsume it.
@pytest.mark.parametrize("num_tokens", [2, 3, 4])
def test_gathered_loop_matches_dense_reference(stick_aligned_moe_weights, num_tokens):
    """The per-token driver over a packed batch, against the same dense reference.

    A reused region output would give a row another token's experts, which only values catch.
    A CPU fallback would still pass the tolerance while inverting the point, hence that assert.
    """
    from torch_spyre._C import get_elem_in_stick
    from torch_spyre.ops.fallbacks import FallbackWarning

    from spyre_inference.moe import SpyreMoERecipe, _gathered_tokens

    host, device = stick_aligned_moe_weights
    gen = torch.Generator().manual_seed(num_tokens)
    x = torch.randn(num_tokens, HIDDEN, dtype=torch.float16, generator=gen) * 0.5
    logits = torch.randn(num_tokens, STICK_EXPERTS, dtype=torch.float16, generator=gen)
    layer = SimpleNamespace(
        spyre_moe_recipe=SpyreMoERecipe("gelu_tanh", "full_softmax"),
        spyre_moe_gate_alias=device["gate_alias"],
        spyre_moe_up_alias=device["up_alias"],
        spyre_moe_gate=device["gate"],
        spyre_moe_up=device["up"],
        spyre_moe_down=device["down"],
        spyre_moe_down_alias=device["down_alias"],
        spyre_moe_stick=get_elem_in_stick(torch.float16),
        # The transport dtype, so the routing softmax matches the reference exactly.
        spyre_moe_route_dtype=torch.float16,
        spyre_moe_regions={},
        top_k=TOP_K,
        spyre_moe_chunks=device["chunks"],
        spyre_moe_chunk_scale=device["chunk_scale"],
        spyre_moe_chunk_offsets=device["chunk_offsets"],
        spyre_moe_biases=None,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FallbackWarning)
        region = torch.compile(_gathered_tokens, backend="inductor", fullgraph=True, dynamic=False)
        actual = region(
            layer,
            x.to("spyre"),
            logits.to("spyre"),
        )

    fallbacks = [str(w.message) for w in caught if issubclass(w.category, FallbackWarning)]
    assert not fallbacks, f"the gathered loop fell back to CPU: {fallbacks}"

    expected = _dense_reference(
        x,
        torch.softmax(logits, dim=-1),
        host["gate"],
        host["up"],
        host["down"],
        host["scale"],
        TOP_K,
    )
    assert actual.shape == x.shape
    torch.testing.assert_close(actual.cpu().float(), expected, atol=2e-2, rtol=2e-2)


# 8 and 16: decode beyond the gathered bound; 512: prefill.
@pytest.mark.parametrize(
    ("num_tokens", "routing_margin"),
    [(8, True), (16, True), (24, True), (32, True), (512, True), (512, False)],
    ids=["8", "16", "24", "32", "512", "512-tied"],
)
def test_persistent_matches_dense_reference(moe_weights, num_tokens, routing_margin):
    """The all-expert form, in the region sequence ``apply_monolithic`` uses.

    24 tokens does not divide the core count, which the work-division hint has to cope with.
    ``512-tied`` keeps the raw draw's exact ties; there the card's choices are checked against
    CPU scores.
    """
    from torch_spyre._C import get_elem_in_stick
    from torch_spyre._inductor import config as spyre_config
    from torch_spyre._inductor.wsr.propagate_named_dims import reset as reset_named_dims

    from spyre_inference.moe import (
        _moe_persistent,
        _moe_persistent_routing,
        _name_persistent_dims,
        _probs,
    )

    host, device = moe_weights
    x, logits = _inputs(num_tokens, routing_margin)
    x_dev = x.to("spyre")
    stick = get_elem_in_stick(torch.float16)
    identity = torch.eye(stick, dtype=torch.float16).to("spyre")

    routing = torch.compile(
        _moe_persistent_routing, backend="inductor", fullgraph=True, dynamic=False
    )
    probs = torch.compile(_probs, backend="inductor", fullgraph=True, dynamic=False)
    experts = torch.compile(_moe_persistent, backend="inductor", fullgraph=True, dynamic=False)

    with spyre_config.patch({"frontend_pool_allocation": True}):
        route = routing(probs(logits.to("spyre"), logits.dtype), identity, TOP_K, stick)
        _name_persistent_dims(x_dev, device["gate"], device["up"], device["down"])
        try:
            with spyre_config.patch({"allow_all_ops_in_lx_planning": True}):
                actual = experts(
                    x_dev,
                    route,
                    device["gate"],
                    device["up"],
                    device["down"],
                    "gelu_tanh",
                )
        finally:
            reset_named_dims()

    host_probs = torch.softmax(logits, dim=-1)
    indices = None
    if not routing_margin:
        indices = _checked_route_indices(route.cpu(), host_probs, TOP_K)
    expected = _dense_reference(
        x,
        host_probs,
        host["gate"],
        host["up"],
        host["down"],
        host["scale"],
        TOP_K,
        indices,
    )
    torch.testing.assert_close(actual.cpu().float(), expected, atol=2e-2, rtol=2e-2)


def _record_expert_loops(monkeypatch):
    # Each expert loop's (experts per trip, accumulators).
    from torch_spyre._inductor import wsr

    loops = []
    real = wsr.for_each_tile

    def recording(body, operands, *, dims, tile_size, init=None, **kwargs):
        loops.append((tile_size, init.shape[0]))
        return real(body, operands, dims=dims, tile_size=tile_size, init=init, **kwargs)

    monkeypatch.setattr(wsr, "for_each_tile", recording)
    return loops


def test_traced_persistent_dispatch_matches_dense_reference():
    """Traced into one graph, as a compiled block does for a stick-aligned token bucket.

    SpyreMoERunner only traces batches that span whole sticks of tokens; this is that path,
    end to end through ``apply_monolithic``, at gemma-4's expert count and one stick of tokens.
    """
    from spyre_testing_plugin.pytest_plugin import spyre_available
    from torch_spyre._C import get_elem_in_stick
    from torch_spyre.ops.fallbacks import FallbackWarning

    from spyre_inference.moe import (
        SpyreMoERecipe,
        SpyreUnquantizedFusedMoEMethod,
        _to_spyre_expert_weight,
    )

    if not spyre_available():
        pytest.skip("Spyre device not available")

    top_k = 8
    torch.manual_seed(0)
    host = {
        "gate": torch.randn(GEMMA4_EXPERTS, HIDDEN, INTER, dtype=torch.float16) * 0.05,
        "up": torch.randn(GEMMA4_EXPERTS, HIDDEN, INTER, dtype=torch.float16) * 0.05,
        "down": torch.randn(GEMMA4_EXPERTS, INTER, HIDDEN, dtype=torch.float16) * 0.05,
    }
    # The layouts ``_prepare_layer`` builds, down in kernel order, as the in-graph kernel reads it.
    device = {k: _to_spyre_expert_weight(v, (), kernel_order=k == "down") for k, v in host.items()}
    stick = get_elem_in_stick(torch.float16)
    layer = SimpleNamespace(
        spyre_moe_recipe=SpyreMoERecipe("gelu_tanh", "full_softmax"),
        spyre_moe_gate=device["gate"],
        spyre_moe_up=device["up"],
        spyre_moe_down=device["down"],
        spyre_moe_stick=stick,
        spyre_moe_route_identity=torch.eye(stick, dtype=torch.float16).to("spyre"),
        spyre_moe_biases=None,
        top_k=top_k,
    )
    gen = torch.Generator().manual_seed(stick)
    x = torch.randn(stick, HIDDEN, dtype=torch.float16, generator=gen) * 0.5
    logits = torch.randn(stick, GEMMA4_EXPERTS, dtype=torch.float16, generator=gen)

    def block(x, logits):
        # In-graph producers, so the MoE inputs are compiler-laid-out as in a decoder block.
        return SpyreUnquantizedFusedMoEMethod.apply_monolithic(None, layer, x * 1.0, logits * 1.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FallbackWarning)
        compiled = torch.compile(block, backend="inductor", fullgraph=True, dynamic=False)
        actual = compiled(x.to("spyre"), logits.to("spyre"))

    fallbacks = [str(w.message) for w in caught if issubclass(w.category, FallbackWarning)]
    assert not fallbacks, f"the traced dispatch fell back to CPU: {fallbacks}"
    expected = _dense_reference(
        x,
        torch.softmax(logits, dim=-1),
        host["gate"],
        host["up"],
        host["down"],
        torch.ones(GEMMA4_EXPERTS),
        top_k,
    )
    assert actual.shape == x.shape
    torch.testing.assert_close(actual.cpu().float(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("sticks", [2, 8])
def test_traced_grouped_dispatch_matches_dense_reference(monkeypatch, sticks):
    """The same traced path for a 128- and a 512-token chunk, four experts per trip on 32 cores.

    Over these rows some top-8 margins fall below fp16 rounding, so the logits get a margin;
    one stick of unmodified logits is covered by the test above.
    """
    from spyre_testing_plugin.pytest_plugin import spyre_available
    from torch_spyre._C import get_elem_in_stick
    from torch_spyre._inductor import config as spyre_config
    from torch_spyre.ops.fallbacks import FallbackWarning

    from spyre_inference.moe import (
        SpyreMoERecipe,
        SpyreUnquantizedFusedMoEMethod,
        _to_spyre_expert_weight,
    )

    if not spyre_available():
        pytest.skip("Spyre device not available")

    top_k, group = 8, 4
    torch.manual_seed(0)
    host = {
        "gate": torch.randn(GEMMA4_EXPERTS, HIDDEN, INTER, dtype=torch.float16) * 0.05,
        "up": torch.randn(GEMMA4_EXPERTS, HIDDEN, INTER, dtype=torch.float16) * 0.05,
        "down": torch.randn(GEMMA4_EXPERTS, INTER, HIDDEN, dtype=torch.float16) * 0.05,
    }
    device = {k: _to_spyre_expert_weight(v, (), kernel_order=k == "down") for k, v in host.items()}
    stick = get_elem_in_stick(torch.float16)
    tokens = sticks * stick
    layer = SimpleNamespace(
        spyre_moe_recipe=SpyreMoERecipe(
            "gelu_tanh", "full_softmax", expert_group=group, expert_group_tokens=(tokens, tokens)
        ),
        spyre_moe_gate=device["gate"],
        spyre_moe_up=device["up"],
        spyre_moe_down=device["down"],
        spyre_moe_stick=stick,
        spyre_moe_route_identity=torch.eye(stick, dtype=torch.float16).to("spyre"),
        spyre_moe_biases=None,
        top_k=top_k,
    )
    gen = torch.Generator().manual_seed(stick)
    x = torch.randn(tokens, HIDDEN, dtype=torch.float16, generator=gen) * 0.5
    logits = torch.randn(tokens, GEMMA4_EXPERTS, dtype=torch.float16, generator=gen)
    logits = _with_topk_margin(logits, top_k)

    def block(x, logits):
        return SpyreUnquantizedFusedMoEMethod.apply_monolithic(None, layer, x * 1.0, logits * 1.0)

    loops = _record_expert_loops(monkeypatch)
    with warnings.catch_warnings(record=True) as caught, spyre_config.patch({"sencores": 32}):
        warnings.simplefilter("always", FallbackWarning)
        compiled = torch.compile(block, backend="inductor", fullgraph=True, dynamic=False)
        actual = compiled(x.to("spyre"), logits.to("spyre"))

    assert loops == [(group, group)], loops
    fallbacks = [str(w.message) for w in caught if issubclass(w.category, FallbackWarning)]
    assert not fallbacks, f"the traced dispatch fell back to CPU: {fallbacks}"
    expected = _dense_reference(
        x,
        torch.softmax(logits, dim=-1),
        host["gate"],
        host["up"],
        host["down"],
        torch.ones(GEMMA4_EXPERTS),
        top_k,
    )
    assert actual.shape == x.shape
    torch.testing.assert_close(actual.cpu().float(), expected, atol=2e-2, rtol=2e-2)


def test_persistent_expert_loop_matches_dense_on_host():
    from spyre_inference.moe import _moe_persistent

    torch.manual_seed(0)
    tokens, experts, hidden, inter = 24, 6, 16, 24
    x = torch.randn(tokens, hidden)
    gate = torch.randn(experts, hidden, inter)
    up = torch.randn(experts, hidden, inter)
    down = torch.randn(experts, inter, hidden)
    route = torch.rand(tokens, experts, 1)

    per_expert = torch.matmul(x.unsqueeze(0), gate)
    activated = F.gelu(per_expert, approximate="tanh") * torch.matmul(x.unsqueeze(0), up)
    expected = (torch.matmul(activated, down) * route.permute(1, 0, 2)).sum(dim=0)

    actual = _moe_persistent(x, route, gate, up, down, "gelu_tanh")
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("group", [2, 4])
@pytest.mark.parametrize("biased", [False, True])
def test_grouped_in_graph_expert_loop_matches_one_expert_per_trip_on_host(
    monkeypatch, group, biased
):
    """Grouping experts per trip only regroups the sum over experts."""
    from torch_spyre._inductor import config as spyre_config

    from spyre_inference.moe import _ExpertBiases, _moe_persistent_in_graph

    torch.manual_seed(0)
    tokens, experts, hidden, inter = 256, 8, 16, 24
    x = torch.randn(tokens, hidden, dtype=torch.float64)
    gate = torch.randn(experts, hidden, inter, dtype=torch.float64)
    up = torch.randn(experts, hidden, inter, dtype=torch.float64)
    down = torch.randn(experts, inter, hidden, dtype=torch.float64)
    route = torch.rand(tokens, experts, 1, dtype=torch.float64)
    biases = None
    if biased:
        b = {
            name: torch.randn(experts, 1, width, dtype=torch.float64)
            for name, width in (("gate", inter), ("up", inter), ("down", hidden))
        }
        biases = _ExpertBiases(gate=b["gate"], up=b["up"], down=b["down"], down_chunks=b["down"])

    loops = _record_expert_loops(monkeypatch)
    expected = _moe_persistent_in_graph(x, route, gate, up, down, "gelu_tanh", biases)
    with spyre_config.patch({"sencores": 32}):
        actual = _moe_persistent_in_graph(
            x, route, gate, up, down, "gelu_tanh", biases, group=group
        )
    assert loops == [(1, 1), (group, group)], loops
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


class _RoutedExperts(torch.nn.Module):
    """Stands in for vLLM's, which needs a whole FusedMoEConfig to build."""

    def __init__(self, w13, w2):
        super().__init__()
        self.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        self.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        self.top_k = TOP_K


def test_moe_chunk_derivation_takes_the_fewest_chunks_that_fill_the_most_cores():
    from spyre_inference.moe import _derive_moe_chunks

    # Gemma 4: 8 experts × 4 hidden chunks fills 32 cores.
    assert _derive_moe_chunks(2816, 8, 64, 32) == 4
    # Five hidden sticks can use five equal chunks; no power-of-two assumption is needed.
    assert _derive_moe_chunks(320, 4, 64, 32) == 5
    # Fewer cores or a larger top_k need fewer chunks; more would only stack entries per core.
    assert _derive_moe_chunks(2816, 8, 64, 16) == 2
    assert _derive_moe_chunks(2816, 16, 64, 32) == 2
    # One core cannot be spread over, so no split pays.
    assert _derive_moe_chunks(2816, 8, 64, 1) == 1
    # 64 cores: 11 chunks give 88 entries over 44 cores, more than 4 chunks' 32.
    assert _derive_moe_chunks(2816, 8, 64, 64) == 11


def test_moe_chunk_override_is_read_and_shape_validated(monkeypatch):
    from spyre_inference import envs
    from spyre_inference.moe import _derive_moe_chunks

    monkeypatch.setenv("SPYRE_MOE_CHUNKS", "2")
    assert envs.SPYRE_MOE_CHUNKS == 2
    assert _derive_moe_chunks(2816, 8, 64, 32, envs.SPYRE_MOE_CHUNKS) == 2

    monkeypatch.setenv("SPYRE_MOE_CHUNKS", "3")
    envs.clear_env_cache()
    with pytest.raises(ValueError, match=r"SPYRE_MOE_CHUNKS=3 requires hidden size 2816"):
        _derive_moe_chunks(2816, 8, 64, 32, envs.SPYRE_MOE_CHUNKS)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((0, 8, 64, 32), "positive dimensions"),
        ((2816, 0, 64, 32), "positive dimensions"),
        ((2816, 8, 0, 32), "positive dimensions"),
        ((2816, 8, 64, 0), "at least one core"),
        ((2816, 8, 64, 32, 0), "SPYRE_MOE_CHUNKS must be positive"),
    ],
    ids=["hidden", "top_k", "stick", "max_cores", "override"],
)
def test_moe_chunk_derivation_rejects_non_positive_inputs(args, match):
    from spyre_inference.moe import _derive_moe_chunks

    with pytest.raises(ValueError, match=match):
        _derive_moe_chunks(*args)


@pytest.mark.parametrize("hidden", [HIDDEN - 1], ids=["not_stick_aligned"])
def test_prepare_layer_rejects_a_non_stick_aligned_hidden_before_relayout(hidden, monkeypatch):
    from torch_spyre._C import get_elem_in_stick

    from spyre_inference.moe import SpyreMoERecipe, _prepare_layer

    monkeypatch.delenv("SPYRE_MOE_CHUNKS", raising=False)
    stick = get_elem_in_stick(torch.float16)
    w13 = torch.empty(EXPERTS, 2 * INTER, hidden, dtype=torch.float16)
    w2 = torch.empty(EXPERTS, hidden, INTER, dtype=torch.float16)
    layer = _RoutedExperts(w13, w2)
    layer.spyre_moe_recipe = SpyreMoERecipe("gelu_tanh", "full_softmax")

    with pytest.raises(ValueError, match=rf"hidden size {hidden} must be a multiple of {stick}"):
        _prepare_layer(layer)

    assert hasattr(layer, "w13_weight")
    assert hasattr(layer, "w2_weight")
    assert not hasattr(layer, "spyre_moe_gate")


@pytest.mark.parametrize("kernel_order", [False, True], ids=["gather", "kernel"])
@pytest.mark.parametrize("inter", [INTER, GEMMA4_EXPERT_INTER // 4 + 1], ids=["aligned", "padded"])
def test_expert_stacks_stream_in_chunks_to_the_same_device_tensor(monkeypatch, inter, kernel_order):
    """Chunked copies into slices equal torch-spyre's one-shot helpers bit for bit."""
    from torch_spyre._C import get_elem_in_stick, get_spyre_tensor_layout
    from torch_spyre.model_utils import dma_moe_expert_weight_to_spyre

    from spyre_inference import moe as moe_module
    from spyre_inference.moe import _expert_kernel_layout, _to_spyre_expert_weight

    torch.manual_seed(0)
    stick = get_elem_in_stick(torch.float16)
    pad = -inter % stick
    weight = torch.randn(EXPERTS, HIDDEN, inter, dtype=torch.float16) * 0.05
    pad_spec = (0, 0, 0, pad) if kernel_order else (0, pad)
    padded = F.pad(weight.transpose(1, 2), pad_spec) if kernel_order else F.pad(weight, pad_spec)
    source = weight.transpose(1, 2) if kernel_order else weight
    # Three chunks for sixteen experts, so the loop takes a partial chunk too.
    monkeypatch.setattr(moe_module, "_EXPERT_CHUNK_BYTES", 6 * padded[0].numel() * 2)

    got = _to_spyre_expert_weight(source, pad_spec, kernel_order=kernel_order)
    if kernel_order:
        want = padded.contiguous().to(device_layout=_expert_kernel_layout(padded.contiguous()))
    else:
        want = dma_moe_expert_weight_to_spyre(padded)
        assert want is not None

    assert got.shape == want.shape
    assert get_spyre_tensor_layout(got) == get_spyre_tensor_layout(want)
    # The reference is torch-spyre's one-shot copy: the fp16 round trip through the device
    # format is not bit-exact against the host source, for either path.
    assert torch.equal(got.cpu(), want.cpu())


def test_the_down_transform_runs_per_chunk_of_experts(monkeypatch):
    """The recipe sees each chunk with its expert slice; the result equals the whole-stack fold."""
    from torch_spyre.model_utils import dma_moe_expert_weight_to_spyre

    from spyre_inference import moe as moe_module
    from spyre_inference.moe import _to_spyre_expert_weight

    torch.manual_seed(0)
    weight = torch.randn(EXPERTS, HIDDEN, INTER, dtype=torch.float16) * 0.05
    scale = torch.rand(EXPERTS, dtype=torch.float16) + 0.5
    monkeypatch.setattr(moe_module, "_EXPERT_CHUNK_BYTES", 6 * weight[0].numel() * 2)
    seen = []

    def prepare(part, experts):
        seen.append((experts, tuple(part.shape)))
        return part * scale[experts].view(-1, 1, 1)

    got = _to_spyre_expert_weight(weight, (), prepare=prepare)
    want = dma_moe_expert_weight_to_spyre(weight * scale.view(EXPERTS, 1, 1))
    assert want is not None
    assert [s for s, _ in seen] == [slice(0, 6), slice(6, 12), slice(12, 16)]
    assert [shape[0] for _, shape in seen] == [6, 6, 4]
    assert torch.equal(got.cpu(), want.cpu())


def test_layers_prepared_on_threads_match_the_caller_path(monkeypatch):
    """Thread-prepared stacks, on their own streams, equal the synchronous ones bit for bit."""
    import threading

    from torch_spyre._C import get_spyre_tensor_layout

    from spyre_inference import moe as moe_module
    from spyre_inference.moe import SpyreMoERecipe, _prepare_layer, prepare_moe_layers_on_threads

    monkeypatch.delenv("SPYRE_MOE_CHUNKS", raising=False)
    monkeypatch.setenv("SPYRE_MOE_PREP_THREADS", "2")
    torch.manual_seed(0)
    stacks = [
        (
            torch.randn(EXPERTS, 2 * INTER, HIDDEN, dtype=torch.float16) * 0.05,
            torch.randn(EXPERTS, HIDDEN, INTER, dtype=torch.float16) * 0.05,
        )
        for _ in range(3)
    ]
    # The last layer carries expert biases: their stacks go through the pool threads too.
    biases = (
        torch.randn(EXPERTS, 2 * INTER, dtype=torch.float16) * 0.5,
        torch.randn(EXPERTS, HIDDEN, dtype=torch.float16) * 0.5,
    )

    def layers():
        out = []
        for i, (w13, w2) in enumerate(stacks):
            layer = _RoutedExperts(w13.clone(), w2.clone())
            layer.spyre_moe_recipe = SpyreMoERecipe("gelu_tanh", "full_softmax")
            if i == len(stacks) - 1:
                layer.w13_bias = torch.nn.Parameter(biases[0].clone(), requires_grad=False)
                layer.w2_bias = torch.nn.Parameter(biases[1].clone(), requires_grad=False)
            out.append(layer)
        return out

    def same_device_tensor(got_x, want_x):
        torch.testing.assert_close(got_x.cpu(), want_x.cpu(), rtol=0, atol=0)
        assert get_spyre_tensor_layout(got_x) == get_spyre_tensor_layout(want_x)

    expected = layers()
    for layer in expected:
        _prepare_layer(layer)

    threaded = layers()
    prepared_on = {}

    def record(layer):
        prepared_on[id(layer)] = threading.current_thread().name
        _prepare_layer(layer)

    monkeypatch.setattr(moe_module, "_prepare_layer", record)
    with prepare_moe_layers_on_threads():
        for layer in threaded:
            moe_module._prepare_layer_soon(layer)

    assert prepared_on[id(threaded[0])] == threading.current_thread().name
    assert all(prepared_on[id(layer)].startswith("spyre-moe-prep") for layer in threaded[1:])
    for want, got in zip(expected, threaded, strict=True):
        for name in ("spyre_moe_gate", "spyre_moe_up", "spyre_moe_down"):
            same_device_tensor(getattr(got, name), getattr(want, name))
        assert got.spyre_moe_chunks == want.spyre_moe_chunks
        assert (got.spyre_moe_biases is None) == (want.spyre_moe_biases is None)
        if want.spyre_moe_biases is not None:
            for name in ("gate", "up", "down", "down_chunks"):
                same_device_tensor(
                    getattr(got.spyre_moe_biases, name), getattr(want.spyre_moe_biases, name)
                )
    assert threaded[-1].spyre_moe_biases is not None


def test_prepare_layer_honors_chunk_override(monkeypatch):
    from spyre_inference.moe import SpyreMoERecipe, _prepare_layer

    monkeypatch.setenv("SPYRE_MOE_CHUNKS", "2")
    layer = _RoutedExperts(
        torch.randn(EXPERTS, 2 * INTER, HIDDEN, dtype=torch.float16),
        torch.randn(EXPERTS, HIDDEN, INTER, dtype=torch.float16),
    )
    layer.spyre_moe_recipe = SpyreMoERecipe("gelu_tanh", "full_softmax")

    _prepare_layer(layer)

    assert layer.spyre_moe_chunks == 2
    assert layer.spyre_moe_gate_alias is not None
    assert layer.spyre_moe_up_alias is not None
    assert layer.spyre_moe_down_alias is not None
    assert layer.spyre_moe_gate_alias.shape == (EXPERTS * 2, HIDDEN // 2, INTER)
    assert layer.spyre_moe_down_alias.shape == (EXPERTS * 2, INTER, HIDDEN // 2)


# Exercise the actual Gemma 4 TP=2 and TP=4 expert widths with the reduced test hidden size.
@pytest.mark.parametrize(
    "inter",
    [INTER, GEMMA4_EXPERT_INTER // 2, GEMMA4_EXPERT_INTER // 4],
    ids=["baseline", "tp2", "tp4"],
)
def test_relayout_splits_and_transposes_the_generic_expert_stacks(inter, monkeypatch):
    """A model recipe may prepare down weights before generic relayout."""

    from torch_spyre._C import get_elem_in_stick, get_spyre_tensor_layout
    from torch_spyre.model_utils import dma_moe_expert_weight_to_spyre

    from spyre_inference.moe import SpyreMoERecipe, _prepare_layer, _to_spyre_expert_weight

    monkeypatch.delenv("SPYRE_MOE_CHUNKS", raising=False)

    torch.manual_seed(0)
    w13 = torch.randn(EXPERTS, 2 * inter, HIDDEN, dtype=torch.float16) * 0.05
    w2 = torch.randn(EXPERTS, HIDDEN, inter, dtype=torch.float16) * 0.05
    scale = torch.rand(EXPERTS, dtype=torch.float16) + 0.5
    layer = _RoutedExperts(w13.clone(), w2.clone())
    layer.spyre_moe_recipe = SpyreMoERecipe(
        "gelu_tanh",
        "full_softmax",
        prepare_down_weight=lambda weight, experts: weight * scale[experts].view(-1, 1, 1),
    )

    _prepare_layer(layer)

    stick = get_elem_in_stick(w13.dtype)
    width = inter + -inter % stick
    assert not hasattr(layer, "w13_weight"), "the fused stacks must be freed, not kept"
    assert not hasattr(layer, "w2_weight")
    chunks = layer.spyre_moe_chunks
    assert chunks is not None
    assert layer.spyre_moe_gate_alias is not None
    assert layer.spyre_moe_up_alias is not None
    assert layer.spyre_moe_down_alias is not None
    assert layer.spyre_moe_gate.shape == (EXPERTS, HIDDEN, width)
    assert layer.spyre_moe_up.shape == (EXPERTS, HIDDEN, width)
    assert layer.spyre_moe_gate_alias.shape == (EXPERTS * chunks, HIDDEN // chunks, width)
    assert layer.spyre_moe_up_alias.shape == (EXPERTS * chunks, HIDDEN // chunks, width)
    assert layer.spyre_moe_down.shape == (EXPERTS, width, HIDDEN)
    assert layer.spyre_moe_route_identity.shape == (layer.spyre_moe_stick, layer.spyre_moe_stick)
    # Both follow the stacks' dtype, not a literal: a stick's element count changes with
    # it, and the identity multiplies routing weights that arrive in that same dtype.
    assert layer.spyre_moe_stick == stick
    assert layer.spyre_moe_route_identity.dtype == w13.dtype

    # Gate/up retain gather layouts; the down decode view splits output chunks by expert.
    gather_layout = [EXPERTS, HIDDEN, width // stick, stick]
    for stack in (layer.spyre_moe_gate, layer.spyre_moe_up):
        assert get_spyre_tensor_layout(stack).device_size == gather_layout
    down_layout = get_spyre_tensor_layout(layer.spyre_moe_down)
    assert down_layout.device_size == [EXPERTS, HIDDEN // stick, width, stick]
    assert down_layout.stride_map == [width * HIDDEN, stick, HIDDEN, 1]
    down_decode_layout = get_spyre_tensor_layout(layer.spyre_moe_down_alias)
    assert layer.spyre_moe_down_alias.shape == (EXPERTS * chunks, width, HIDDEN // chunks)
    assert down_decode_layout.device_size == [
        EXPERTS * chunks,
        HIDDEN // chunks // stick,
        width,
        stick,
    ]
    assert down_decode_layout.stride_map == [width * (HIDDEN // chunks), stick, HIDDEN // chunks, 1]

    close = {"atol": 1e-4, "rtol": 1e-2}
    gate, up = (t.cpu() for t in (layer.spyre_moe_gate, layer.spyre_moe_up))
    down = layer.spyre_moe_down_alias.cpu()
    down_persist = layer.spyre_moe_down.cpu()
    down_ref = F.pad(
        (w2 * scale.view(EXPERTS, 1, 1)).transpose(1, 2),
        (0, 0, 0, width - inter),
    )
    down_chunks = torch.stack(
        [
            down_ref[..., c * (HIDDEN // chunks) : (c + 1) * (HIDDEN // chunks)]
            for c in range(chunks)
        ],
        dim=1,
    ).reshape(EXPERTS * chunks, width, HIDDEN // chunks)
    torch.testing.assert_close(gate[..., :inter], w13[:, :inter, :].transpose(1, 2), **close)
    torch.testing.assert_close(up[..., :inter], w13[:, inter:, :].transpose(1, 2), **close)
    torch.testing.assert_close(down_persist, down_ref, **close)
    torch.testing.assert_close(down, down_chunks, **close)
    for padded in (gate[..., inter:], up[..., inter:], down[:, inter:], down_persist[:, inter:]):
        assert not padded.count_nonzero()

    # The alternate device layouts read back the same padded expert stack.
    control = dma_moe_expert_weight_to_spyre(down_ref)
    candidate = _to_spyre_expert_weight(down_ref, (), kernel_order=True)
    assert control is not None
    assert get_spyre_tensor_layout(candidate).device_size == down_layout.device_size
    assert torch.equal(control.cpu(), candidate.cpu())
    assert torch.equal(candidate.cpu(), down_persist)


def test_chunk_aliases_reject_a_pool_in_the_other_layout():
    """Each alias reinterprets one assumed layout; the other would silently read wrong weights."""
    from spyre_inference.moe import (
        _chunk_pool_alias,
        _down_chunk_pool_alias,
        _to_spyre_expert_weight,
    )

    stack = torch.zeros(EXPERTS, HIDDEN, HIDDEN, dtype=torch.float16)
    gather = _to_spyre_expert_weight(stack, ())
    kernel = _to_spyre_expert_weight(stack, (), kernel_order=True)
    with pytest.raises(RuntimeError, match="its chunk alias reinterprets"):
        _chunk_pool_alias(kernel, 4)
    with pytest.raises(RuntimeError, match="its chunk alias reinterprets"):
        _down_chunk_pool_alias(gather, 4)


@pytest.mark.parametrize(("contract", "free"), [(6, 4), (7, 4), (6, 1), (1, 3)])
def test_expert_kernel_layout_keeps_experts_whole_and_stick_columns_contiguous(contract, free):
    """Checks the device-to-host address map, at even and odd stick counts."""
    from itertools import product

    from torch_spyre._C import get_elem_in_stick

    from spyre_inference.moe import _expert_kernel_layout

    experts, stick = 3, get_elem_in_stick(torch.float16)
    free_elems = free * stick
    stack = torch.empty(experts, contract, free_elems, dtype=torch.float16)
    layout = _expert_kernel_layout(stack)
    sizes, strides = list(layout.device_size), list(layout.stride_map)
    assert sizes == [experts, free, contract, stick]

    host_at = {}  # device position -> host flat index
    for position, coords in enumerate(product(*(range(n) for n in sizes))):
        host_at[position] = sum(c * s for c, s in zip(coords, strides))
    assert sorted(host_at.values()) == list(range(experts * contract * free_elems))

    block = contract * free_elems
    for position, flat in host_at.items():
        assert position // block == flat // block, "an expert must stay one contiguous block"
    for e, s, c in product(range(experts), range(free), range(contract)):
        first = ((e * free + s) * contract + c) * stick
        # Row c of column s starts this stick; row c + 1 starts the next one.
        assert host_at[first] == e * block + c * free_elems + s * stick
        if c + 1 < contract:
            assert host_at[first + stick] == host_at[first] + free_elems


# Expert parallelism within one engine: each rank holds a block of whole experts, and the
# ranks' partial outputs sum (MoERunner's all-reduce) to the one-rank layer.


def _linear_expert_map(experts, ranks, rank):
    """vLLM's linear placement: rank r holds experts [r * local, (r + 1) * local)."""
    local = experts // ranks
    expert_map = torch.full((experts,), -1, dtype=torch.int32)
    expert_map[rank * local : (rank + 1) * local] = torch.arange(local, dtype=torch.int32)
    return expert_map


def _expert_parallel_layer(ranks, rank, expert_map=None, **moe_config):
    return _generic_layer(
        moe_config={"ep_size": ranks, **moe_config},
        local_num_experts=EXPERTS // ranks,
        expert_map=_linear_expert_map(EXPERTS, ranks, rank) if expert_map is None else expert_map,
    )


@pytest.mark.parametrize(("ranks", "rank"), [(2, 0), (2, 1), (4, 0), (4, 3)])
def test_configure_takes_the_ranks_expert_block_under_expert_parallelism(ranks, rank):
    from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

    layer = _expert_parallel_layer(ranks, rank)
    configure_spyre_moe_layer(layer, SpyreMoERecipe(*_STANDARD))
    local = EXPERTS // ranks
    assert layer.spyre_moe_recipe.local_experts == (rank * local, (rank + 1) * local)
    assert layer.spyre_moe_recipe.expert_block == slice(rank * local, (rank + 1) * local)


def test_without_expert_parallelism_every_expert_is_local():
    from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

    layer = _generic_layer(moe_config={"tp_size": 2})
    configure_spyre_moe_layer(layer, SpyreMoERecipe(*_STANDARD))
    assert layer.spyre_moe_recipe.expert_block is None


def test_expert_parallelism_keeps_the_block_when_the_group_yields_to_the_cores():
    from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

    layer = _expert_parallel_layer(4, 1)
    # 3 does not divide the rank's 4 experts, so the recipe falls back to one per trip.
    configure_spyre_moe_layer(
        layer, SpyreMoERecipe(*_STANDARD, expert_group=3, expert_group_tokens=(64, 512))
    )
    assert layer.spyre_moe_recipe.expert_group == 1
    assert layer.spyre_moe_recipe.local_experts == (4, 8)


def test_expert_parallelism_needs_a_contiguous_expert_block():
    """The routing slices a block of columns, so vLLM's round-robin placement is refused."""
    from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

    round_robin = torch.full((EXPERTS,), -1, dtype=torch.int32)
    round_robin[0::2] = torch.arange(EXPERTS // 2, dtype=torch.int32)
    layer = _expert_parallel_layer(2, 0, expert_map=round_robin)
    with pytest.raises(NotImplementedError, match="contiguous block"):
        configure_spyre_moe_layer(layer, SpyreMoERecipe(*_STANDARD))


def test_expert_parallelism_refuses_expert_biases():
    """Loaders hand every rank the full down bias, which only holds with every expert local."""
    from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer

    layer = _expert_parallel_layer(2, 1, has_bias=True)
    with pytest.raises(NotImplementedError, match="expert biases"):
        configure_spyre_moe_layer(layer, SpyreMoERecipe(*_STANDARD))


def test_the_down_transform_takes_global_expert_ids_under_expert_parallelism():
    """Gemma folds per_expert_scale[experts] into the down stack, indexed by global id."""
    from spyre_inference.moe import _chunked_down_transform

    seen = []

    def transform(stack, experts):
        seen.append(experts)
        return stack

    prepare = _chunked_down_transform(transform, first_expert=8)
    part = torch.zeros(2, 3, 5)
    prepare(part, slice(0, 2))
    prepare(part, slice(2, 4))
    assert seen == [slice(8, 10), slice(10, 12)]


def _gathered_pools(gate, up, down, chunks):
    """Host stacks in the gathered form's chunked shapes: entry e * chunks + c is chunk c."""
    experts, hidden, inter = gate.shape
    rows = hidden // chunks
    return (
        gate.reshape(experts * chunks, rows, inter),
        up.reshape(experts * chunks, rows, inter),
        down.reshape(experts, inter, chunks, rows)
        .permute(0, 2, 1, 3)
        .reshape(experts * chunks, inter, rows),
    )


@pytest.mark.parametrize("tokens", [1, 3])
@pytest.mark.parametrize("chunks", [1, 2])
@pytest.mark.parametrize("ranks", [2, 4])
def test_gathered_expert_parallel_partials_sum_to_the_one_rank_layer(tokens, chunks, ranks):
    """Another rank's selected expert reads local expert 0 at weight 0, so it adds nothing."""
    from spyre_inference.moe import _moe_gathered

    torch.manual_seed(tokens)
    hidden, inter = 8, 6
    x = torch.randn(tokens, hidden)
    logits = torch.randn(tokens, EXPERTS)
    gate, up = torch.randn(EXPERTS, hidden, inter), torch.randn(EXPERTS, hidden, inter)
    down = torch.randn(EXPERTS, inter, hidden)
    chunk_scale = torch.full((1, 1, 1), float(chunks))
    chunk_offsets = torch.arange(chunks, dtype=torch.float32).reshape(1, chunks, 1)

    def run(block, expert_offset):
        pools = _gathered_pools(gate[block], up[block], down[block], chunks)
        return _moe_gathered(
            x,
            logits,
            *pools,
            TOP_K,
            chunks,
            4,
            torch.float32,
            "full_softmax",
            "gelu_tanh",
            chunk_scale=chunk_scale,
            chunk_offsets=chunk_offsets,
            expert_offset=expert_offset,
        )

    whole = run(slice(None), None)
    expected = _dense_reference(
        x, torch.softmax(logits, dim=-1), gate, up, down, torch.ones(EXPERTS), TOP_K
    )
    torch.testing.assert_close(whole, expected, atol=1e-5, rtol=1e-5)
    local = EXPERTS // ranks
    partials = [run(slice(r * local, (r + 1) * local), r * local) for r in range(ranks)]
    # Only the order of the float32 sums differs.
    torch.testing.assert_close(sum(partials), whole, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("ranks", [2, 4])
def test_persistent_expert_parallel_partials_sum_to_the_one_rank_layer(ranks):
    """Each rank's route is its block of columns; its loop runs only its experts."""
    from spyre_inference.moe import (
        _moe_persistent,
        _moe_persistent_selected_routing,
        _route_select,
    )

    torch.manual_seed(ranks)
    tokens, hidden, inter, stick = 8, 16, 24, 4
    x = torch.randn(tokens, hidden)
    gate, up = torch.randn(EXPERTS, hidden, inter), torch.randn(EXPERTS, hidden, inter)
    down = torch.randn(EXPERTS, inter, hidden)
    weights = torch.softmax(torch.randn(tokens, EXPERTS), dim=-1)
    identity = torch.eye(stick)

    route = _moe_persistent_selected_routing(weights, identity, stick)
    whole = _moe_persistent(x, route, gate, up, down, "gelu_tanh")
    local = EXPERTS // ranks
    partials = []
    for r in range(ranks):
        block = slice(r * local, (r + 1) * local)
        select = _route_select(block, EXPERTS, weights.dtype)
        rank_route = _moe_persistent_selected_routing(weights, identity, stick, select)
        torch.testing.assert_close(rank_route, route[:, block])
        partials.append(
            _moe_persistent(x, rank_route, gate[block], up[block], down[block], "gelu_tanh")
        )
    # Only the order of the float32 sums differs.
    torch.testing.assert_close(sum(partials), whole, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("num_tokens", [16, 24])
def test_region_expert_parallel_partials_sum_to_the_dense_reference(moe_weights, num_tokens):
    """The compiled regions ``apply_monolithic`` runs off whole sticks of tokens, two ranks."""
    from torch_spyre._C import get_elem_in_stick
    from torch_spyre._inductor import config as spyre_config
    from torch_spyre._inductor.wsr.propagate_named_dims import reset as reset_named_dims

    from spyre_inference.moe import (
        _moe_persistent,
        _moe_persistent_routing,
        _name_persistent_dims,
        _probs,
        _route_select,
        _to_spyre_expert_weight,
    )

    host, _ = moe_weights
    x, logits = _inputs(num_tokens)
    x_dev = x.to("spyre")
    stick = get_elem_in_stick(torch.float16)
    identity = torch.eye(stick, dtype=torch.float16).to("spyre")
    pad = -host["gate"].shape[-1] % stick
    stacks = {
        "gate": F.pad(host["gate"], (0, pad)),
        "up": F.pad(host["up"], (0, pad)),
        "down": F.pad(host["down"] * host["scale"].view(EXPERTS, 1, 1), (0, 0, 0, pad)),
    }
    routing = torch.compile(
        _moe_persistent_routing, backend="inductor", fullgraph=True, dynamic=False
    )
    probs = torch.compile(_probs, backend="inductor", fullgraph=True, dynamic=False)
    experts = torch.compile(_moe_persistent, backend="inductor", fullgraph=True, dynamic=False)

    local, partials = EXPERTS // 2, []
    with spyre_config.patch({"frontend_pool_allocation": True}):
        for first in (0, local):
            block = slice(first, first + local)
            gate = _to_spyre_expert_weight(stacks["gate"][block], ())
            up = _to_spyre_expert_weight(stacks["up"][block], ())
            down = _to_spyre_expert_weight(stacks["down"][block], (), kernel_order=True)
            select = _route_select(block, EXPERTS, torch.float16).to("spyre")
            route = routing(probs(logits.to("spyre"), logits.dtype), identity, TOP_K, stick, select)
            _name_persistent_dims(x_dev, gate, up, down)
            try:
                with spyre_config.patch({"allow_all_ops_in_lx_planning": True}):
                    partials.append(
                        experts(x_dev, route, gate, up, down, "gelu_tanh").cpu().float()
                    )
            finally:
                reset_named_dims()

    expected = _dense_reference(
        x,
        torch.softmax(logits, dim=-1),
        host["gate"],
        host["up"],
        host["down"],
        host["scale"],
        TOP_K,
    )
    torch.testing.assert_close(sum(partials), expected, atol=2e-2, rtol=2e-2)


def _rank_reference(x, probs, gate, up, down, top_k, block):
    """``_dense_reference``'s share from the experts in ``block``: one rank's partial sum."""
    keep = torch.zeros(gate.shape[0], dtype=torch.float32)
    keep[block] = 1
    return _dense_reference(x, probs, gate, up, down, keep, top_k)


@pytest.mark.parametrize("ranks", [2, 4])
def test_traced_expert_parallel_dispatch_sums_to_the_dense_reference(ranks):
    """The traced in-graph path at gemma-4's expert count, one compiled graph per rank.

    Each rank is its own process in an engine, so each compiles afresh here too.
    """
    from spyre_testing_plugin.pytest_plugin import spyre_available
    from torch_spyre._C import get_elem_in_stick
    from torch_spyre.ops.fallbacks import FallbackWarning

    from spyre_inference.moe import (
        SpyreMoERecipe,
        SpyreUnquantizedFusedMoEMethod,
        _route_select,
        _to_spyre_expert_weight,
    )

    if not spyre_available():
        pytest.skip("Spyre device not available")

    top_k, local = 8, GEMMA4_EXPERTS // ranks
    torch.manual_seed(0)
    host = {
        "gate": torch.randn(GEMMA4_EXPERTS, HIDDEN, INTER, dtype=torch.float16) * 0.05,
        "up": torch.randn(GEMMA4_EXPERTS, HIDDEN, INTER, dtype=torch.float16) * 0.05,
        "down": torch.randn(GEMMA4_EXPERTS, INTER, HIDDEN, dtype=torch.float16) * 0.05,
    }
    stick = get_elem_in_stick(torch.float16)
    gen = torch.Generator().manual_seed(stick)
    x = torch.randn(stick, HIDDEN, dtype=torch.float16, generator=gen) * 0.5
    logits = torch.randn(stick, GEMMA4_EXPERTS, dtype=torch.float16, generator=gen)

    partials = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FallbackWarning)
        for r in range(ranks):
            first = r * local
            device = {
                k: _to_spyre_expert_weight(v[first : first + local], (), kernel_order=k == "down")
                for k, v in host.items()
            }
            layer = SimpleNamespace(
                spyre_moe_recipe=SpyreMoERecipe(
                    "gelu_tanh", "full_softmax", local_experts=(first, first + local)
                ),
                spyre_moe_gate=device["gate"],
                spyre_moe_up=device["up"],
                spyre_moe_down=device["down"],
                spyre_moe_stick=stick,
                spyre_moe_route_identity=torch.eye(stick, dtype=torch.float16).to("spyre"),
                spyre_moe_route_select=_route_select(
                    slice(first, first + local), GEMMA4_EXPERTS, torch.float16
                ).to("spyre"),
                spyre_moe_biases=None,
                top_k=top_k,
            )

            def block(x, logits, layer=layer):
                return SpyreUnquantizedFusedMoEMethod.apply_monolithic(
                    None, layer, x * 1.0, logits * 1.0
                )

            torch._dynamo.reset()
            compiled = torch.compile(block, backend="inductor", fullgraph=True, dynamic=False)
            partials.append(compiled(x.to("spyre"), logits.to("spyre")).cpu().float())

    fallbacks = [str(w.message) for w in caught if issubclass(w.category, FallbackWarning)]
    assert not fallbacks, f"the traced dispatch fell back to CPU: {fallbacks}"
    probs = torch.softmax(logits, dim=-1)
    for r, partial in enumerate(partials):
        expected = _rank_reference(
            x,
            probs,
            host["gate"],
            host["up"],
            host["down"],
            top_k,
            slice(r * local, (r + 1) * local),
        )
        torch.testing.assert_close(partial, expected, atol=2e-2, rtol=2e-2, msg=f"rank {r}")
    expected = _dense_reference(
        x, probs, host["gate"], host["up"], host["down"], torch.ones(GEMMA4_EXPERTS), top_k
    )
    torch.testing.assert_close(sum(partials), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("num_tokens", [1, 3])
def test_gathered_expert_parallel_partials_sum_to_the_dense_reference(
    stick_aligned_moe_weights, num_tokens
):
    """The gathered form's index offset and 0/1 mask, compiled on the card, two ranks."""
    from torch_spyre._C import get_elem_in_stick
    from torch_spyre.ops.fallbacks import FallbackWarning

    from spyre_inference.moe import (
        SpyreMoERecipe,
        _chunk_pool_alias,
        _down_chunk_pool_alias,
        _gathered,
        _gathered_tokens,
        _to_spyre_expert_weight,
    )

    host, device = stick_aligned_moe_weights
    chunks, local = device["chunks"], STICK_EXPERTS // 2
    gen = torch.Generator().manual_seed(num_tokens)
    x = torch.randn(num_tokens, HIDDEN, dtype=torch.float16, generator=gen) * 0.5
    logits = torch.randn(num_tokens, STICK_EXPERTS, dtype=torch.float16, generator=gen)
    driver = _gathered if num_tokens == 1 else _gathered_tokens

    partials = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FallbackWarning)
        for first in (0, local):
            block = slice(first, first + local)
            gate = _to_spyre_expert_weight(host["gate"][block], ())
            up = _to_spyre_expert_weight(host["up"][block], ())
            down = _to_spyre_expert_weight(host["down"][block], (), kernel_order=True)
            layer = SimpleNamespace(
                spyre_moe_recipe=SpyreMoERecipe(
                    "gelu_tanh", "full_softmax", local_experts=(first, first + local)
                ),
                spyre_moe_gate_alias=_chunk_pool_alias(gate, chunks),
                spyre_moe_up_alias=_chunk_pool_alias(up, chunks),
                spyre_moe_down_alias=_down_chunk_pool_alias(down, chunks),
                spyre_moe_stick=get_elem_in_stick(torch.float16),
                spyre_moe_route_dtype=torch.float16,
                top_k=TOP_K,
                spyre_moe_chunks=chunks,
                spyre_moe_chunk_scale=device["chunk_scale"],
                spyre_moe_chunk_offsets=device["chunk_offsets"],
                spyre_moe_biases=None,
            )
            region = torch.compile(driver, backend="inductor", fullgraph=True, dynamic=False)
            partials.append(region(layer, x.to("spyre"), logits.to("spyre")).cpu().float())

    fallbacks = [str(w.message) for w in caught if issubclass(w.category, FallbackWarning)]
    assert not fallbacks, f"the gathered form fell back to CPU: {fallbacks}"
    expected = _dense_reference(
        x,
        torch.softmax(logits, dim=-1),
        host["gate"],
        host["up"],
        host["down"],
        host["scale"],
        TOP_K,
    )
    torch.testing.assert_close(sum(partials), expected, atol=2e-2, rtol=2e-2)

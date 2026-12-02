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

"""Per-layer streaming of fused MoE expert stacks from a checkpoint to Spyre.

Why this exists
---------------
The device tensors Spyre MoE needs (``spyre_moe_gate/up/down``, see
``moe.relayout_expert_stacks``) are not a function of one checkpoint tensor: they are
transposed halves of ``gate_up_proj``, padded, with the recipe's down transform (Gemma's
per-expert scale) folded into ``down_proj``. So the experts cannot simply be DMA'd by a
per-key safetensors hook, and vLLM's ``RoutedExperts.load_weights`` needs *host* views
(``chunk``/``unbind``/TP ``narrow``) of the tensor it is given.

Instead, ``SpyreModelLoader`` hands the fused expert tensors of a layer to
``ExpertStreamer`` rather than to vLLM. They are read on CPU (mmap views), kept until the
last checkpoint key of that layer has been consumed (so every other tensor the recipe
depends on, e.g. ``router.per_expert_scale``, is loaded), then relaid out and DMA'd once
and freed. Host memory for experts is bounded by about one layer instead of the model.

With tensor parallelism each rank reads the same checkpoint tensors and keeps only its own
slice of the intermediate dim, exactly the slice vLLM's ``_load_w13`` / ``_load_w2`` would
copy into the sharded parameters (``_shard_for_tp``); the host copy is then 1/tp of a layer.

Only the logger comes from vLLM at module level and ``RoutedExperts`` is imported lazily,
so the planning and ordering logic can be unit-tested on CPU without a Spyre card.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

import torch
from torch import nn
from vllm.logger import init_logger

logger = init_logger(__name__)

# Checkpoint keys, matched on the *raw* checkpoint name (before any vLLM name mapper), so
# they are independent of prefixes such as ``model.language_model.``.
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_EXPERT_STACK_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:[^.]+\.)*experts\.(gate_up_proj|down_proj)$"
)
_EXPERT_KEY_RE = re.compile(r"(?:^|\.)experts\.")

GATE_UP = "gate_up_proj"
DOWN = "down_proj"


def layer_index(name: str) -> int | None:
    """Decoder-layer index in a checkpoint or module name, or None."""
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def layer_key(name: str) -> tuple[str, int] | None:
    """``(prefix, idx)`` of the ``layers.<idx>.`` a checkpoint key sits in, or None.

    The prefix is what precedes ``layers`` (``model.language_model``), so the text decoder's
    layer 3 and a vision or audio tower's layer 3 are different layers.
    """
    m = _LAYER_RE.search(name)
    return (name[: m.start()], int(m.group(1))) if m else None


def expert_stack_key(name: str) -> tuple[int, str] | None:
    """``(layer_idx, 'gate_up_proj' | 'down_proj')`` for a fused expert-stack key."""
    m = _EXPERT_STACK_RE.search(name)
    return (int(m.group(1)), m.group(2)) if m else None


def is_expert_key(name: str) -> bool:
    """Any checkpoint key that belongs to a routed-experts module.

    These are always read on the host: the ``RoutedExperts`` parameters are host-resident
    and vLLM copies slices of the tensor (``chunk``/``unbind``) into them.
    """
    return bool(_EXPERT_KEY_RE.search(name))


def routed_experts_param_names(model: nn.Module) -> set[str]:
    """Names of every parameter owned directly by a ``RoutedExperts`` module.

    These stay host-resident while loading: they are either relaid out per layer straight
    from the checkpoint (``ExpertStreamer``) or, for layers that cannot stream (TP-sharded,
    unfused checkpoints), filled by vLLM's weight loader and relaid out afterwards. Neither
    works on a Spyre placeholder (host->device DMA only).
    """
    try:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    except ImportError:
        return set()
    names: set[str] = set()
    for module_name, module in model.named_modules():
        if isinstance(module, RoutedExperts):
            for param_name in module._parameters:
                names.add(f"{module_name}.{param_name}" if module_name else param_name)
    return names


def find_expert_layers(model: nn.Module) -> dict[int, nn.Module]:
    """Map decoder-layer index -> ``RoutedExperts`` module.

    A layer index that resolves to more than one module is ambiguous and is dropped, so
    those layers fall back to the regular weight-loader path.
    """
    try:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    except ImportError:
        return {}

    found: dict[int, nn.Module] = {}
    ambiguous: set[int] = set()
    for name, module in model.named_modules():
        if not isinstance(module, RoutedExperts):
            continue
        idx = layer_index(name)
        if idx is None:
            continue
        if idx in found:
            ambiguous.add(idx)
        found[idx] = module
    for idx in ambiguous:
        found.pop(idx)
    return found


def _oriented_shape(shape: Sequence[int], transposed: bool) -> tuple[int, ...]:
    shape = tuple(shape)
    return shape[:-2] + (shape[-1], shape[-2]) if transposed else shape


def _tp_of(layer: nn.Module) -> tuple[int, int]:
    """``(tp_size, tp_rank)`` of a ``RoutedExperts`` layer; ``(1, 0)`` if it has no TP."""
    parallel = getattr(getattr(layer, "moe_config", None), "moe_parallel_config", None)
    return getattr(parallel, "tp_size", 1), getattr(parallel, "tp_rank", 0)


def _shard_for_tp(
    w13: torch.Tensor, w2: torch.Tensor, tp_size: int, tp_rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's slice of oriented ``[E, 2I, H]`` / ``[E, H, I]`` stacks.

    The same slice vLLM's ``_load_w13`` / ``_load_w2`` copy into the sharded parameters:
    ``I // tp_size`` of the intermediate dim at ``tp_rank * (I // tp_size)``, taken from
    each of the gate and up halves of ``w13`` and from the last dim of ``w2``. ``w13`` is
    rebuilt from the two halves (a host copy of 1/tp of the layer); ``w2`` stays a view.
    """
    if tp_size == 1:
        return w13, w2
    per_rank = w2.shape[-1] // tp_size
    start = per_rank * tp_rank
    gate, up = w13.chunk(2, dim=1)
    w13 = torch.cat([gate.narrow(1, start, per_rank), up.narrow(1, start, per_rank)], dim=1)
    return w13, w2.narrow(2, start, per_rank)


@dataclass
class StreamPlan:
    """Which layers stream, and when each is flushed.

    ``due[pos]`` lists the layers to flush right after the checkpoint key at global
    position ``pos`` (0-based over all shards, in streaming order) has been consumed.
    """

    eligible: set[int] = field(default_factory=set)
    due: dict[int, list[int]] = field(default_factory=dict)
    skipped: dict[int, str] = field(default_factory=dict)


def plan_streaming(
    shard_keys: Sequence[Sequence[str]],
    shapes: Mapping[str, Sequence[int]],
    layers: Mapping[int, nn.Module],
) -> StreamPlan:
    """Decide which layers can stream and where to flush them.

    ``shard_keys`` are the checkpoint keys of each safetensors shard in the order they
    will be streamed; ``shapes`` maps each fused expert-stack key to its shape.

    A layer streams only if it has both a rank-3 ``gate_up_proj`` and ``down_proj`` in the
    checkpoint whose (oriented) shapes equal the model's ``w13_weight`` / ``w2_weight`` with
    the intermediate dim multiplied back by ``tp_size`` and its Spyre recipe is set.
    Anything else (padded params, unfused per-expert checkpoints, missing recipe, swigluoai
    with TP > 1) keeps the stock path.

    Each eligible layer is flushed after the last key of that layer, i.e. the last key with
    the same ``<prefix>.layers.<idx>.``. That key may be in a later shard than the experts,
    and any tensor the recipe reads (``per_expert_scale``) is consumed by then regardless
    of file order. Keys of another tower with the same index (vision, audio) do not count.
    """
    stacks: dict[int, dict[str, str]] = defaultdict(dict)
    stack_prefixes: dict[int, set[str]] = defaultdict(set)
    last_pos: dict[tuple[str, int], int] = {}
    pos = 0
    for keys in shard_keys:
        for key in keys:
            lk = layer_key(key)
            if lk is not None:
                last_pos[lk] = pos
            hit = expert_stack_key(key)
            if hit is not None and lk is not None:
                stacks[hit[0]][hit[1]] = key
                stack_prefixes[hit[0]].add(lk[0])
            pos += 1

    plan = StreamPlan()
    for idx, by_kind in stacks.items():
        if len(stack_prefixes[idx]) > 1:
            plan.skipped[idx] = (
                f"fused expert stacks under several layer prefixes {sorted(stack_prefixes[idx])}"
            )
            continue
        reason = _ineligible_reason(idx, by_kind, shapes, layers)
        if reason is not None:
            plan.skipped[idx] = reason
            continue
        (prefix,) = stack_prefixes[idx]
        plan.eligible.add(idx)
        plan.due.setdefault(last_pos[(prefix, idx)], []).append(idx)
    return plan


def _ineligible_reason(
    idx: int,
    by_kind: Mapping[str, str],
    shapes: Mapping[str, Sequence[int]],
    layers: Mapping[int, nn.Module],
) -> str | None:
    layer = layers.get(idx)
    if layer is None:
        return "no unique RoutedExperts module for this layer index"
    if GATE_UP not in by_kind or DOWN not in by_kind:
        return "checkpoint lacks a fused gate_up_proj/down_proj pair"
    recipe = getattr(layer, "spyre_moe_recipe", None)
    if recipe is None:
        return "layer has no Spyre MoE recipe"
    transposed = bool(getattr(layer, "is_fused_checkpoint_transposed", False))
    tp_size, _ = _tp_of(layer)
    if tp_size > 1 and recipe.activation == "swigluoai":
        # Interleaved gate/up rows: the per-half slice in ``_shard_for_tp`` does not apply.
        return "swigluoai experts are not streamed with TP > 1"
    for kind, param_name in ((GATE_UP, "w13_weight"), (DOWN, "w2_weight")):
        shape = shapes.get(by_kind[kind])
        param = getattr(layer, param_name, None)
        if shape is None or len(shape) != 3 or param is None:
            return f"{kind}: not a rank-3 tensor or no {param_name} parameter"
        # The parameter holds 1/tp of the intermediate dim (dim 1 of w13, dim 2 of w2).
        expected = list(param.shape)
        expected[1 if kind == GATE_UP else 2] *= tp_size
        if _oriented_shape(shape, transposed) != tuple(expected):
            return (
                f"{kind}: checkpoint shape {tuple(shape)} != {param_name} "
                f"{tuple(param.shape)} x tp_size={tp_size} (EP-sharded or padded)"
            )
    return None


class ExpertStreamer:
    """Holds a layer's fused expert tensors until it is due, then relays them out."""

    def __init__(
        self,
        layers: Mapping[int, nn.Module],
        plan: StreamPlan,
        relayout: Callable[..., None],
        orient: Callable[[torch.Tensor, bool], torch.Tensor] | None = None,
    ) -> None:
        self._layers = layers
        self._plan = plan
        self._relayout = relayout
        self._orient = orient or _default_orient
        self._pending: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)
        self.flushed: list[int] = []

    def accepts(self, name: str) -> bool:
        hit = expert_stack_key(name)
        return hit is not None and hit[0] in self._plan.eligible

    def add(self, name: str, tensor: torch.Tensor) -> None:
        idx, kind = expert_stack_key(name)  # type: ignore[misc]
        self._pending[idx][kind] = tensor

    def flush_due(self, pos: int) -> None:
        for idx in self._plan.due.get(pos, ()):
            self.flush(idx)

    def flush(self, idx: int) -> None:
        stacks = self._pending.pop(idx, None)
        if stacks is None or GATE_UP not in stacks or DOWN not in stacks:
            raise RuntimeError(
                f"MoE layer {idx}: due for relayout but its expert tensors were not both "
                f"read (have {sorted(stacks or {})}); the checkpoint stream changed "
                "between planning and loading."
            )
        layer = self._layers[idx]
        transposed = bool(getattr(layer, "is_fused_checkpoint_transposed", False))
        w13 = self._orient(stacks[GATE_UP], transposed)
        w2 = self._orient(stacks[DOWN], transposed)
        w13, w2 = _shard_for_tp(w13, w2, *_tp_of(layer))
        dtype = layer.get_parameter("w13_weight").dtype
        # Marked first: ``relayout`` may hand the work to a prep thread and return before
        # it ran, and ``process_weights_after_loading`` must not prepare the layer again.
        layer.spyre_moe_streamed = True  # ty: ignore[invalid-assignment]
        self._relayout(layer, w13, w2, dtype)
        # The parameters were never written (their pages were never touched); drop them,
        # as the stock path does after its relayout. The relayout does not read them.
        # Load-bearing: vLLM never sees these tensors, so they are never reported as loaded,
        # and ``_check_all_weights_loaded`` passes only because they are no longer parameters.
        del layer.w13_weight, layer.w2_weight
        del stacks, w13, w2
        self.flushed.append(idx)

    def finish(self) -> None:
        """Flush anything still pending (only possible if planning and streaming diverged)."""
        for idx in sorted(self._pending):
            logger.warning("MoE layer %d flushed at end of stream.", idx)
            self.flush(idx)


def _default_orient(t: torch.Tensor, transposed: bool) -> torch.Tensor:
    return t.transpose(-1, -2) if transposed else t


def stream_shard(
    keys: Sequence[str],
    start_pos: int,
    *,
    read_cpu: Callable[[str], torch.Tensor],
    emit: Callable[[str], Iterator[tuple[str, torch.Tensor]]],
    streamer: ExpertStreamer | None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield ``(name, tensor)`` for one shard; route eligible expert stacks to ``streamer``.

    Returns the next global position (``pos = yield from stream_shard(...)``).

    ``read_cpu`` reads a tensor on the host. ``emit(name)`` is the loader's regular
    per-key path (host or Spyre read, TP shard-on-read) and must yield exactly one pair;
    it is run to completion, including its cleanup after the yield, before the next key.
    Expert stacks of streaming layers are *not* emitted: vLLM never sees them.

    Layer flushes run in the code after a ``yield``, i.e. only once the consumer has fully
    processed the last tensor it was given, so ``router.per_expert_scale`` and friends are
    loaded when the recipe's down transform reads them.
    """
    pos = start_pos
    for name in keys:
        if streamer is not None and streamer.accepts(name):
            streamer.add(name, read_cpu(name))
        else:
            yield from emit(name)
        if streamer is not None:
            streamer.flush_due(pos)
        pos += 1
    return pos

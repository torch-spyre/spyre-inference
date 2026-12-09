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

"""Run a compile site's Dynamo-compiled code without evaluating its guards on every call.

Upstream vLLM, by default, calls the bytecode Dynamo produced directly once its single
graph is compiled (``VLLM_USE_BYTECODE_HOOK``). Spyre compiles one static-shape graph per
bucket, so the guards also pick the bucket, and torch-spyre adds a guard on the layout of
every Spyre tensor, weights included. This dispatches the same way per *call signature*:
the first call with a signature goes through Dynamo and all its guards, which may compile
(and the compile guard reports it), and the cache entry whose guards pass is remembered
for every later call with that signature.

The signature covers what the call passes: each tensor's size, stride, dtype, storage
offset, device, ``requires_grad`` and whether an earlier argument passed the same object,
scalar values, module identity and training flag, and grad and inference mode. Each
remembered entry also re-checks the global state it ran under, through the same
``GlobalStateGuard`` Dynamo's own lookup uses (default dtype, deterministic algorithms,
grad mode, autocast, ...). torch-spyre's layout guard (layout, sharding, ``dynamic=``
reservation) still runs on every call for the Spyre tensors passed, and a call under
autocast or an active torch function mode always takes the guarded path. State a graph
reads through ``self`` or globals (weights, KV scales, the step's slot tensors) is not
part of it: the full guards check it when a signature is first seen, and not again.
Changing it after warmup is what ``compile_guard.allow_compile`` is for, which suspends
direct dispatch and drops what it remembered.
"""

from __future__ import annotations

import enum
import inspect
import threading
import types
import weakref
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from torch._C._dynamo.guards import GlobalStateGuard
from torch.nn.modules import module as _nn_module
from vllm.logger import init_logger

logger = init_logger(__name__)


class _Unkeyable(Exception):
    """An argument the signature cannot capture; the call takes Dynamo's guarded path."""


_lock = threading.Lock()
_dispatchers: weakref.WeakSet[_Dispatcher] = weakref.WeakSet()
_enabled = False
_suspend_depth = 0
# Read on every call, so a module global rather than a property.
_active = False
_UNSEEN = object()


def _arg_key(value: Any, spyre: list[torch.Tensor], seen: list[torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        device = value.device
        if device.type == "spyre":
            spyre.append(value)
        # Dynamo guards duplicate inputs by identity: a graph compiled for f(x, x) may
        # bake the aliasing in, so it must not run for f(x, y) with y's metadata equal
        # to x's. `seen` holds the tensors, so `is` cannot hit a reused id.
        alias = next((i for i, t in enumerate(seen) if t is value), None)
        seen.append(value)
        return (
            value.shape,
            value.stride(),
            value.dtype,
            value.storage_offset(),
            device,
            value.requires_grad,
            alias,
        )
    # The class keeps True, 1 and 1.0 apart, as Dynamo's guards do.
    if value is None or isinstance(
        value, (bool, int, float, str, torch.dtype, torch.device, enum.Enum)
    ):
        return (value.__class__, value)
    if isinstance(value, (list, tuple)):
        return (value.__class__, tuple(_arg_key(v, spyre, seen) for v in value))
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise _Unkeyable
        return (dict, tuple((k, _arg_key(v, spyre, seen)) for k, v in value.items()))
    # Guarded through its attributes, which the first call's full guard check covers.
    if isinstance(value, nn.Module):
        return (nn.Module, id(value), value.training)
    raise _Unkeyable


def _call_key(
    owner: nn.Module | None, args: tuple, kwargs: dict, spyre: list[torch.Tensor]
) -> tuple:
    # Dynamo guards the autocast state and the torch function mode stack, which the
    # signature does not capture; serving never runs under either.
    if torch._C._is_any_autocast_enabled() or torch._C._len_torch_function_stack():
        raise _Unkeyable
    key: list[Any] = [torch.is_grad_enabled(), torch.is_inference_mode_enabled()]
    if owner is not None:
        key.append(owner.training)
    seen: list[torch.Tensor] = []
    key.extend(_arg_key(a, spyre, seen) for a in args)
    for name, value in kwargs.items():
        key.append(name)
        key.append(_arg_key(value, spyre, seen))
    return tuple(key)


_LayoutGuard = Callable[[torch.Tensor], bool]


def _python_layout_guard(tensor: torch.Tensor) -> _LayoutGuard | None:
    """torch-spyre's layout guard before it moved to C++: the same comparisons."""
    from torch_spyre._monkey_patch import _reserved_dims_key, _sharding_key

    layout = tensor.device_tensor_layout()
    if layout is None:
        return None
    sharding = _sharding_key(tensor)
    reserved = _reserved_dims_key(tensor)
    return lambda t: (
        t.device_tensor_layout() == layout
        and _sharding_key(t) == sharding
        and _reserved_dims_key(t) == reserved
    )


def _layout_guard(tensor: torch.Tensor) -> _LayoutGuard | None:
    """What torch-spyre's ``TENSOR_MATCH`` adds for a Spyre tensor, beyond the call key."""
    try:
        from torch_spyre._C import _spyre_layout_guard
    except ImportError:
        return _python_layout_guard(tensor)
    return _spyre_layout_guard(tensor)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or _nn_module._global_forward_hooks
        or _nn_module._global_forward_pre_hooks
        or _nn_module._global_backward_hooks
        or _nn_module._global_backward_pre_hooks
    )


class _Dispatcher:
    """Stands in for one compiled callable; ``compiled`` stays the guarded path."""

    def __init__(
        self,
        compiled: Callable[..., Any],
        func: types.FunctionType,
        label: str,
        owner: object | None = None,
        module: nn.Module | None = None,
    ) -> None:
        self._compiled = compiled
        # The function whose frame Dynamo traces; `owner` is its bound first argument.
        self._func = func
        self._owner = owner
        self._owner_module = owner if isinstance(owner, nn.Module) else None
        self._module = module
        self._module_cls = type(module) if module is not None else None
        self.label = label
        self._signature = inspect.signature(func)
        # The compiled code, its profiler region name, the layout guards of the Spyre
        # tensors passed (by position) and the global state the entry ran under. None:
        # the signature has no entry direct dispatch can run (a graph break), so it
        # takes the guarded path without being resolved again.
        self._memo: dict[
            tuple,
            tuple[
                Callable[..., Any],
                str,
                tuple[tuple[int, _LayoutGuard], ...],
                GlobalStateGuard,
            ]
            | None,
        ] = {}
        self._broken = False
        with _lock:
            _dispatchers.add(self)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # First, so Dynamo tracing through this guards on nothing that changes later.
        if torch.compiler.is_compiling() or not _active or self._broken:
            return self._compiled(*args, **kwargs)
        module = self._module
        if module is not None and (
            type(module) is not self._module_cls
            or "forward" in module.__dict__
            or _has_hooks(module)
        ):
            return self._compiled(*args, **kwargs)
        spyre: list[torch.Tensor] = []
        try:
            key = _call_key(self._owner_module, args, kwargs, spyre)
        except _Unkeyable:
            return self._compiled(*args, **kwargs)
        hit = self._memo.get(key, _UNSEEN)
        if hit is _UNSEEN:
            return self._call_and_remember(key, spyre, args, kwargs)
        if hit is None:
            return self._compiled(*args, **kwargs)
        fn, region, layouts, state = hit
        # Another global state (default dtype, deterministic algorithms, ...): Dynamo
        # picks its entry, or compiles and the compile guard reports.
        if not state.check():
            return self._compiled(*args, **kwargs)
        # Another layout: Dynamo picks its entry, or compiles and the compile guard reports.
        if layouts and not all(guard(spyre[i]) for i, guard in layouts):
            return self._compiled(*args, **kwargs)
        if torch.autograd._profiler_enabled():
            with torch.profiler.record_function(region):
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)

    def clear(self) -> None:
        self._memo.clear()

    def _frame_locals(self, args: tuple, kwargs: dict) -> dict[str, Any]:
        """What Dynamo's guards read as ``L[...]``: the traced frame's locals at entry."""
        prefix = () if self._owner is None else (self._owner,)
        bound = self._signature.bind(*prefix, *args, **kwargs)
        bound.apply_defaults()
        f_locals = dict(bound.arguments)
        if self._func.__closure__:
            for name, cell in zip(self._func.__code__.co_freevars, self._func.__closure__):
                f_locals[name] = cell.cell_contents
        return f_locals

    def _call_and_remember(
        self, key: tuple, spyre: list[torch.Tensor], args: tuple, kwargs: dict
    ) -> Any:
        try:
            # Before the call: the graph may mutate what its guards read.
            f_locals = self._frame_locals(args, kwargs)
            layouts = tuple(
                (i, guard) for i, t in enumerate(spyre) if (guard := _layout_guard(t)) is not None
            )
            state = GlobalStateGuard()
        except Exception:
            logger.warning(
                "Direct dispatch is off for %s: cannot bind its call to the traced frame "
                "or read the layout of its Spyre tensors.",
                self.label,
                exc_info=True,
            )
            self._broken = True
            return self._compiled(*args, **kwargs)
        out = self._compiled(*args, **kwargs)
        try:
            hit = self._resolve(f_locals)
        except Exception:
            # A torch upgrade moving Dynamo's cache internals lands here.
            logger.warning(
                "Direct dispatch is off for %s: cannot read Dynamo's cache entries.",
                self.label,
                exc_info=True,
            )
            self._broken = True
            return out
        self._memo[key] = None if hit is None else (*hit, layouts, state)
        return out

    def _resolve(self, f_locals: dict[str, Any]) -> tuple[Callable[..., Any], str] | None:
        """The entry Dynamo just ran: the first whose guards pass, as its own lookup."""
        from torch._C._dynamo.eval_frame import _debug_get_cache_entry_list

        func = self._func
        for entry in _debug_get_cache_entry_list(func.__code__):
            if not entry.guard_manager.check(f_locals):
                continue
            code = entry.code
            # A graph break resumes in a frame only Dynamo's frame callback compiles.
            if any(name.startswith("__resume_at") for name in code.co_names):
                logger.debug("Direct dispatch skips %s: it has a graph break.", self.label)
                return None
            fn = types.FunctionType(
                code, func.__globals__, func.__name__, func.__defaults__, func.__closure__
            )
            fn.__kwdefaults__ = func.__kwdefaults__
            bound = fn if self._owner is None else types.MethodType(fn, self._owner)
            return bound, f"Torch-Compiled Region: {entry.compile_id}"
        return None


def install_module(module: nn.Module, label: str) -> None:
    """Route ``module``'s calls through direct dispatch; after ``module.compile(...)``."""
    compiled = module._compiled_call_impl
    if compiled is None or isinstance(compiled, _Dispatcher):
        return
    forward = type(module).forward
    if not isinstance(forward, types.FunctionType):
        return
    module._compiled_call_impl = _Dispatcher(compiled, forward, label, module, module)


def wrap(
    compiled: Callable[..., Any],
    func: Callable[..., Any],
    label: str,
    owner: object | None = None,
) -> Callable[..., Any]:
    """``compiled`` (``torch.compile(func)``, or of ``func`` bound to ``owner``) with
    direct dispatch."""
    if not isinstance(func, types.FunctionType):
        return compiled
    return _Dispatcher(compiled, func, label, owner)


def _set_active() -> None:
    global _active
    _active = _enabled and _suspend_depth == 0


def enable(enabled: bool) -> None:
    """Start (or, with ``enabled=False``, stop) dispatching directly. Called after warmup."""
    global _enabled
    with _lock:
        _enabled = enabled
        dispatchers = list(_dispatchers)
        for dispatcher in dispatchers:
            dispatcher.clear()
        _set_active()
    if enabled:
        logger.info(
            "Direct dispatch on for %d compiled call sites; their guards are checked on a "
            "new call signature only. SPYRE_DIRECT_DISPATCH=0 turns it off.",
            len(dispatchers),
        )
    else:
        logger.info("Direct dispatch off (SPYRE_DIRECT_DISPATCH=0): every call checks guards.")


@contextmanager
def suspended() -> Generator[None, None, None]:
    """Every call checks guards inside, in any thread, and the remembered entries are
    dropped on the way in and out: a phase that compiles on purpose replaces some."""
    global _suspend_depth
    with _lock:
        _suspend_depth += 1
        _set_active()
        for dispatcher in list(_dispatchers):
            dispatcher.clear()
    try:
        yield
    finally:
        with _lock:
            # Process-wide, so not restored to its entry value as the compile guard's
            # per-thread depth is; floored because `reset()` inside the block zeroes it.
            _suspend_depth = max(_suspend_depth - 1, 0)
            for dispatcher in list(_dispatchers):
                dispatcher.clear()
            _set_active()


def is_active() -> bool:
    return _active


def reset() -> None:
    """Off, with nothing remembered. For tests; ``torch._dynamo.reset()`` needs it too."""
    global _enabled, _suspend_depth
    with _lock:
        _enabled = False
        _suspend_depth = 0
        for dispatcher in list(_dispatchers):
            dispatcher.clear()
            dispatcher._broken = False
        _set_active()

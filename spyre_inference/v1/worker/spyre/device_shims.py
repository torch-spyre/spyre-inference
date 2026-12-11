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

"""MRV2: process-wide torch.cuda Stream/Event/stream/current_stream placeholders.

MRV2 builds torch.cuda streams and events unconditionally, which raise on
CPU-only torch; install() swaps in placeholders, plus set_stream, which
async_utils calls, and the same behind the device-generic torch.Event and
torch.Stream that some MRV2 modules use instead. The runner's tensors live on
the host, so the only ordering needed is a Spyre-to-host copy finishing, which
every placeholder synchronize() waits for through spyre_fence().
"""

import contextlib
import importlib
import types
from typing import Any

import torch


class _Event:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def record(self, stream: Any = None) -> None:
        pass

    def wait(self, stream: Any = None) -> None:
        pass

    def synchronize(self) -> None:
        spyre_fence()

    def query(self) -> bool:
        return True

    def elapsed_time(self, end_event: "_Event") -> float:
        return 0.0


class _Stream:
    def __init__(self, device: Any = None, *args: Any, **kwargs: Any) -> None:
        self.device = device

    def wait_stream(self, stream: "_Stream") -> None:
        pass

    def wait_event(self, event: _Event) -> None:
        pass

    def record_event(self, event: _Event | None = None) -> _Event:
        return event or _Event()

    def synchronize(self) -> None:
        spyre_fence()

    def query(self) -> bool:
        return True


_current = _Stream()

_PLACEHOLDERS = {
    "Stream": _Stream,
    "Event": _Event,
    "stream": lambda stream=None: contextlib.nullcontext(stream),
    "current_stream": lambda device=None: _current,
    "set_stream": lambda stream: None,
}

_originals: dict[tuple[Any, str], Any] = {}

# MRV2 modules that build device-generic streams and events; torch.Event() defaults to
# the Spyre accelerator, which then refuses the host streams it is recorded on.
_GENERIC_STREAM_MODULES = (
    "vllm.v1.worker.gpu.async_utils",
    "vllm.v1.worker.gpu.spec_decode.utils",
    "vllm.v1.worker.gpu.spec_decode.adaptive_verification",
)


class _Accelerator:
    def current_stream(self, device: Any = None) -> _Stream:
        return _current

    def set_stream(self, stream: Any) -> None:
        pass

    def __getattr__(self, name: str) -> Any:
        return getattr(torch.accelerator, name)


class _Torch(types.ModuleType):
    """``torch`` for _GENERIC_STREAM_MODULES, with host stream and event placeholders."""

    Event = _Event
    Stream = _Stream
    accelerator = _Accelerator()

    def __getattr__(self, name: str) -> Any:
        return getattr(torch, name)


def install() -> None:
    """Install the torch.cuda placeholders (Stream, Event, stream, current_stream,
    set_stream), and the same behind torch.Event/torch.Stream/torch.accelerator in
    the MRV2 modules that use those instead. Idempotent."""
    if _originals:
        return
    targets: dict[tuple[Any, str], Any] = {
        (torch.cuda, name): placeholder for name, placeholder in _PLACEHOLDERS.items()
    }
    proxy = _Torch("torch")
    for module_name in _GENERIC_STREAM_MODULES:
        targets[importlib.import_module(module_name), "torch"] = proxy
    for (owner, name), placeholder in targets.items():
        _originals[owner, name] = getattr(owner, name)
        setattr(owner, name, placeholder)


def uninstall() -> None:
    """Undo install(), restoring the original attributes."""
    for (owner, name), original in _originals.items():
        setattr(owner, name, original)
    _originals.clear()


def is_installed() -> bool:
    """Whether install() has run and uninstall() hasn't undone it."""
    return bool(_originals)


def spyre_fence() -> None:
    """Wait for outstanding Spyre work, in place of a CUDA event or stream wait."""
    # Syncs the current device (init_device pins it); autoload alone defines torch.spyre.
    if hasattr(torch, "spyre") and torch.spyre.is_initialized():
        torch.spyre.synchronize()

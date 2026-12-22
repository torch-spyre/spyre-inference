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

"""Level-1 sleep mode for the Spyre worker.

sleep() frees the device storage of the weights and of the KV cache. Every tensor object
stays the same Python object, pointed at an empty storage, so the model, its compiled graphs
and the attention layers keep their references. wake_up() allocates each storage again with
its device layout and fills the weights back in.

The weights come back from the host tensors the model was uploaded from: record_uploads()
keeps them while the model loads, so sleep() does not read the weights back from the
device, which is much slower than the upload. A storage without a recorded source (built
on the device, or changed since) is read back to host memory instead.
"""

import gc
import sys
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any

import torch


def _tensors(value: Any, depth: int = 0) -> Iterator[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif depth < 3 and isinstance(value, (list, tuple)):
        for item in value:
            yield from _tensors(item, depth + 1)
    elif depth < 3 and isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item, depth + 1)


def _module_tensors(model: torch.nn.Module) -> Iterator[torch.Tensor]:
    for module in model.modules():
        yield from _tensors(list(module._parameters.values()))
        yield from _tensors(list(module._buffers.values()))
        yield from _tensors([v for k, v in vars(module).items() if not k.startswith("_")])


def _layout(t: torch.Tensor) -> Any:
    get = getattr(t, "device_tensor_layout", None)
    return get() if get is not None else None


def _storage_nbytes(size: torch.Size, dtype: torch.dtype, layout: Any) -> int:
    if layout is None:
        return size.numel() * dtype.itemsize
    from torch_spyre._C import get_device_size_in_bytes

    return get_device_size_in_bytes(layout)


def _by_storage(tensors: Iterable[torch.Tensor], device: torch.device) -> dict[int, list]:
    groups: dict[int, list[torch.Tensor]] = {}
    seen: set[int] = set()
    for t in tensors:
        if t is None or t.device != device or id(t) in seen:
            continue
        seen.add(id(t))
        try:
            key = t.untyped_storage().data_ptr()
        except RuntimeError:  # FakeTensor or FunctionalTensor: no storage
            continue
        if t.untyped_storage().nbytes():
            groups.setdefault(key, []).append(t)
    return groups


class Uploads:
    """The host tensors the device storages were filled from while the model loaded.

    Each write keeps its device view, which sleep mode points at every new storage, so the
    writes are grouped by storage only when sleep() needs them.
    """

    def __init__(self) -> None:
        self.writes: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._unsafe: list[torch.Tensor] = []  # views of storages that cannot be refilled
        self._sources: dict[tuple[int, int], torch.Tensor] = {}

    def add(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        if src.device.type != "cpu":
            self._unsafe.append(dst)
            return
        # A host buffer reused for another storage no longer holds the first one's data.
        first = self._sources.setdefault((src.data_ptr(), src.nbytes), dst)
        if first.untyped_storage().data_ptr() != dst.untyped_storage().data_ptr():
            self._unsafe += [first, dst]
        self.writes.append((dst, src))

    def take(self, view: torch.Tensor) -> torch.Tensor | None:
        """Remove and return the host tensor a recorded device view was filled from.

        A loader that stages a weight on the device copies it into the parameter and drops
        the staging tensor: the write moves to the parameter, and no record keeps the
        staging tensor's memory.
        """
        key = view.untyped_storage().data_ptr()
        for i in range(len(self.writes) - 1, -1, -1):
            dst, src = self.writes[i]
            if (
                dst.untyped_storage().data_ptr() == key
                and dst.storage_offset() == view.storage_offset()
                and dst.size() == view.size()
                and dst.stride() == view.stride()
                and dst.dtype == view.dtype
            ):
                del self.writes[i]
                if self._sources.get((src.data_ptr(), src.nbytes)) is dst:
                    del self._sources[(src.data_ptr(), src.nbytes)]
                return src
        return None

    def host_of(self, view: torch.Tensor, take: bool = False) -> torch.Tensor | None:
        """The host tensor ``view`` holds, if recorded writes of one dtype fill its storage.

        ``take`` also drops those writes, as for a staging tensor: the copy replaces it.
        """
        key = view.untyped_storage().data_ptr()
        writes = [(d, s) for d, s in self.writes if d.untyped_storage().data_ptr() == key]
        if not writes or len({s.dtype for _, s in writes}) != 1:
            return None
        if any(d.untyped_storage().data_ptr() == key for d in self._unsafe):
            return None
        tensors = [view] + [d for d, _ in writes]
        numel = max(
            t.storage_offset() + sum((n - 1) * st for n, st in zip(t.size(), t.stride())) + 1
            for t in tensors
        )
        if sum(d.numel() for d, _ in writes) != numel:
            return None
        flat = torch.empty(numel, dtype=writes[0][1].dtype)
        for dst, src in writes:
            flat.as_strided(dst.size(), dst.stride(), dst.storage_offset()).copy_(src)
        if take:
            self.writes = [(d, s) for d, s in self.writes if d.untyped_storage().data_ptr() != key]
            self._sources = {
                k: d for k, d in self._sources.items() if d.untyped_storage().data_ptr() != key
            }
        return flat.as_strided(view.size(), view.stride(), view.storage_offset())

    def keep_for(self, model: torch.nn.Module) -> None:
        """Keep only the writes of storages ``model`` holds, so that no record keeps a
        dropped staging tensor alive."""
        held = {t.untyped_storage().data_ptr() for t in _module_tensors(model)}
        self.writes = [(d, s) for d, s in self.writes if d.untyped_storage().data_ptr() in held]
        self._unsafe = [t for t in self._unsafe if t.untyped_storage().data_ptr() in held]
        self._sources = {}

    def by_storage(self) -> dict[int, list[tuple[torch.Tensor, torch.Tensor]]]:
        """The writes of each storage, by its current key, without unsafe storages."""
        unsafe = {t.untyped_storage().data_ptr() for t in self._unsafe}
        groups: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for dst, src in self.writes:
            groups.setdefault(dst.untyped_storage().data_ptr(), []).append((dst, src))
        return {key: writes for key, writes in groups.items() if key not in unsafe}


@contextmanager
def record_uploads(uploads: Uploads) -> Iterator[Uploads]:
    """Record every host-to-device copy inside into ``uploads``.

    A device-to-device copy of a recorded upload (a loader that stages a weight on the
    device, then copies it into the parameter) is recorded as an upload of the same host
    tensor into the copy's destination, and so is ``contiguous()`` of a recorded view (a
    weight transposed on the device after loading).
    """
    import torch_spyre._C

    original = torch_spyre._C.copy_tensor
    original_copy_ = torch.Tensor.copy_

    def copy_tensor(src: torch.Tensor, dst: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        out = original(src, dst, *args, **kwargs)
        if dst.device.type == "spyre":
            with suppress(RuntimeError):  # no storage (traced tensor): nothing to record
                uploads.add(src, dst)
        return out

    def copy_(self: torch.Tensor, src: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        out = original_copy_(self, src, *args, **kwargs)
        if self.device.type == "spyre" and src.device.type == "spyre":
            try:
                self.untyped_storage().data_ptr(), src.untyped_storage().data_ptr()
            except RuntimeError:  # no storage (traced tensor): nothing to record
                return out
            host = uploads.take(src)
            if host is not None and host.size() == self.size():
                uploads.add(host, self)
            else:
                uploads.add(src, self)  # built on the device: read back on sleep
        return out

    original_contiguous = torch.Tensor.contiguous

    def contiguous(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        out = original_contiguous(self, *args, **kwargs)
        if out is not self and self.device.type == "spyre":
            host = uploads.host_of(self, take=True)
            if host is not None:
                uploads.add(host.contiguous(), out)
        return out

    # torch_spyre modules bind copy_tensor at import, so each one is patched.
    modules = [
        m
        for name, m in list(sys.modules.items())
        if name.split(".")[0] == "torch_spyre" and getattr(m, "copy_tensor", None) is original
    ]
    patches = [(m, "copy_tensor", copy_tensor, original) for m in modules] + [
        (torch.Tensor, "copy_", copy_, original_copy_),
        (torch.Tensor, "contiguous", contiguous, original_contiguous),
    ]
    for owner, name, patched, _ in patches:
        setattr(owner, name, patched)
    try:
        yield uploads
    finally:
        for owner, name, _, unpatched in patches:
            setattr(owner, name, unpatched)


@dataclass
class _Storage:
    dtype: torch.dtype
    size: torch.Size
    layout: Any
    views: list[tuple]
    base: torch.Tensor | None
    host: torch.Tensor | None = None
    writes: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)


def _plan(tensors: list[torch.Tensor]) -> _Storage | None:
    """One device storage to free, or None to keep it resident."""
    nbytes = tensors[0].untyped_storage().nbytes()
    base = next(
        (
            t
            for t in tensors
            if t.storage_offset() == 0
            and t.is_contiguous()
            and _storage_nbytes(t.size(), t.dtype, _layout(t)) == nbytes
        ),
        None,
    )
    # A holder outside Python (or not found) would keep the storage alive.
    if (
        base is None
        or torch._C._storage_Use_Count(base.untyped_storage()._cdata) > len(tensors) + 1
    ):
        return None
    views = [(t, t.storage_offset(), t.size(), t.stride(), _layout(t)) for t in tensors]
    return _Storage(base.dtype, base.size(), _layout(base), views, base)


def _read_back(entry: _Storage) -> torch.Tensor:
    """A host copy of the storage that uploads back to the same device values.

    Half-precision values come back as float32: the device format keeps small values
    that float16 rounds, so a float16 copy would not restore the same weights.
    """
    assert entry.base is not None
    if entry.dtype in (torch.float16, torch.bfloat16):
        return entry.base.to("cpu", dtype=torch.float32, copy=True)
    return entry.base.to("cpu", copy=True)


def _free(entry: _Storage) -> None:
    for t, *_ in entry.views:
        t.set_(torch.empty(0, dtype=t.dtype, device=t.device).untyped_storage(), 0, (0,), (1,))
    entry.base = None


def _allocate(entry: _Storage, device: torch.device) -> torch.Tensor:
    kwargs = {} if entry.layout is None else {"device_layout": entry.layout}
    fresh = torch.empty(entry.size, dtype=entry.dtype, device=device, **kwargs)
    if entry.writes:
        return fresh  # filled by _refill once the recorded views point at it
    return fresh.zero_() if entry.host is None else fresh.copy_(entry.host)


def _refill(entry: _Storage) -> None:
    for dst, src in entry.writes:
        dst.copy_(src)


def _rebind(entry: _Storage, fresh: torch.Tensor) -> None:
    for t, offset, size, stride, layout in entry.views:
        t.set_(fresh.untyped_storage(), offset, size, stride)
        if layout is not None:
            from torch_spyre._C import set_spyre_tensor_layout

            set_spyre_tensor_layout(t, layout)
    entry.host = None


def _map(fn: Callable[[_Storage], Any], entries: list[_Storage], device: torch.device) -> list:
    """fn over entries on up to 8 threads, each on its own stream, as the loader uploads."""
    threads = min(8, torch.get_num_threads(), len(entries))
    if device.type != "spyre" or threads <= 1:
        return [fn(e) for e in entries]

    def init() -> None:
        torch.spyre.set_device(device.index)
        torch.spyre.Stream(device).__enter__()

    with ThreadPoolExecutor(threads, "spyre-sleep", initializer=init) as pool:
        out = list(pool.map(fn, entries))
    torch.spyre.synchronize()
    return out


class SleepMode:
    """Weights to host and KV cache freed on sleep, both back on wake_up."""

    def __init__(self, device: torch.device, uploads: Uploads | None = None) -> None:
        self.device = device
        self.uploads = uploads
        self.read_back = 0  # bytes of weights the last sleep() copied from the device
        self._weights: list[_Storage] = []
        self._kv_cache: list[_Storage] = []

    def sleep(self, model: torch.nn.Module, kv_caches: Any) -> int:
        """Free the device storage of the weights and the KV cache. Returns the bytes kept."""
        kv = _by_storage(_tensors(kv_caches), self.device).keys()
        weights = _by_storage(_module_tensors(model), self.device).keys() - kv
        # Every Python tensor on these storages, also those held outside the model (compiled
        # graphs, forward context); vLLM freezes gc after start-up, which hides them.
        frozen = gc.get_freeze_count()
        gc.unfreeze()
        gc.collect()
        objects = [o for o in gc.get_objects() if isinstance(o, torch.Tensor)]
        if frozen:
            gc.freeze()
        found = _by_storage(objects, self.device)
        del objects
        kept = 0
        uploads = self.uploads.by_storage() if self.uploads is not None else {}
        with torch.inference_mode():
            for keys, entries in ((weights, self._weights), (kv, self._kv_cache)):
                for key in keys:
                    tensors = found.get(key, [])
                    entry = _plan(tensors) if tensors else None
                    if entry is None:
                        kept += tensors[0].untyped_storage().nbytes() if tensors else 0
                        continue
                    writes = uploads.get(key, []) if entries is self._weights else []
                    if sum(d.numel() for d, _ in writes) == entry.size.numel():
                        entry.writes = writes  # refilled from the host on wake_up
                    entries.append(entry)
            read = [e for e in self._weights if not e.writes]
            self.read_back = sum(
                e.base.untyped_storage().nbytes() for e in read if e.base is not None
            )
            hosts = _map(_read_back, read, self.device)
            for entry, host in zip(read, hosts):
                entry.host = host
            for entry in self._weights + self._kv_cache:
                _free(entry)
        return kept

    def wake_up(self, tags: list[str] | None = None) -> None:
        with torch.inference_mode():
            if tags is None or "weights" in tags:
                self._restore(self._weights)
                self._weights = []
            if tags is None or "kv_cache" in tags:
                self._restore(self._kv_cache)
                self._kv_cache = []

    def _restore(self, entries: list[_Storage]) -> None:
        fresh = _map(lambda e: _allocate(e, self.device), entries, self.device)
        for entry, tensor in zip(entries, fresh):
            _rebind(entry, tensor)
        _map(_refill, [e for e in entries if e.writes], self.device)

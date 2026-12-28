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

"""Free the Spyre accelerator (VFIO) card when a test leaves it claimed.

When a vLLM engine dies abnormally (e.g. an execute_model RPC timeout during a
long Spyre compile), the worker holding the card is orphaned — reparented to
init but still holding the VFIO container (``/dev/vfio/vfio``) and device inode
(``anon_inode:[vfio-device]``) open. The next test's ``torch.spyre.set_device()``
then fails with ``RAS::VFIO::DeviceOpenFail ... "Device or resource busy"``,
cascading through the shard.

So after a failed test we find the holder by fd (a ``/proc/*/fd`` scan, not the
process tree — the holder may be reparented) and SIGKILL it, which frees the
card. The pytest process never opens the device itself, so it is excluded.
"""

from __future__ import annotations

import contextlib
import glob
import os
import signal
import time
from collections.abc import Callable


def spyre_hardware_present() -> bool:
    """True only on a real Spyre host (has /dev/vfio and AIU_WORLD_SIZE set)."""
    if not os.path.isdir("/dev/vfio"):
        return False
    try:
        return int(os.environ.get("AIU_WORLD_SIZE", "0") or 0) > 0
    except ValueError:
        return False


def _read_cmdline(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace").strip() or "<unknown>"
    except OSError:
        return "<unknown>"


# Set per shard by `make tests PARALLEL=...`: shards on other cards also hold /dev/vfio.
CARD_SCOPE_ENV = "SPYRE_TEST_CARD_SCOPE"


def _scope_cards(scope: str) -> set[str]:
    # "cards-0-1-<pid>" -> {"0", "1"}
    return set(scope.split("-")[1:-1])


def _in_card_scope(pid: int, scope: str | None) -> bool:
    # A holder with no scope (an orphan of an earlier run) stays ours to reap.
    if not scope:
        return True
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            env = f.read().split(b"\0")
    except OSError:
        return False  # another user's process, or gone: not ours
    prefix = f"{CARD_SCOPE_ENV}=".encode()
    theirs = [e for e in env if e.startswith(prefix)]
    if not theirs:
        return True
    # The pool never runs two shards on one card, so a holder tagged with one of our
    # cards is a leftover of an earlier job or run.
    return bool(_scope_cards(scope) & _scope_cards(theirs[0][len(prefix) :].decode()))


def _pids_holding_vfio(exclude_pids: set[int]) -> list[tuple[int, str, str]]:
    """(pid, device, cmdline) for every process holding the Spyre card open,
    found by scanning `/proc/*/fd` for `/dev/vfio/*` or `anon_inode:[vfio-device]`."""
    scope = os.environ.get(CARD_SCOPE_ENV)
    holders: dict[int, tuple[int, str, str]] = {}
    other_scope: set[int] = set()
    for fd_path in glob.glob("/proc/[0-9]*/fd/*"):
        pid = int(fd_path.split("/")[2])
        if pid in exclude_pids or pid in holders or pid in other_scope:
            continue
        try:
            target = os.readlink(fd_path)
        except OSError:
            continue  # fd or process vanished mid-scan — expected race
        if target.startswith("/dev/vfio/") or target == "anon_inode:[vfio-device]":
            if not _in_card_scope(pid, scope):
                other_scope.add(pid)
                continue
            holders[pid] = (pid, target, _read_cmdline(pid))
    return list(holders.values())


def wait_until_card_free(
    exclude_pids: set[int],
    log: Callable[[str], None] = print,
    timeout: float = 5.0,
    poll: float = 0.1,
) -> bool:
    """Poll until no process outside `exclude_pids` holds the Spyre card, or
    `timeout` elapses. Returns True once the card is free, False on timeout.

    Unlike `reap_vfio_holders` this kills nothing — it only waits. Use it as a
    barrier at a test boundary when the previous test's out-of-process engine is
    on its way down but not gone yet: vLLM force-kills its worker on shutdown and
    the kernel's VFIO release is asynchronous, so a passing engine test can leave
    the card transiently busy. Waiting here keeps the next test from opening the
    device mid-teardown and hitting ``RAS::VFIO::DeviceOpenFail ... "Device or
    resource busy"``.

    A timeout is not fatal: warn and let the caller proceed, so a genuinely
    stuck holder still surfaces as a loud, self-explaining failure in the test
    that actually needs the card rather than aborting the session here."""
    start = time.monotonic()
    waited = False
    while True:
        holders = _pids_holding_vfio(exclude_pids)
        if not holders:
            if waited:
                log(f"[vfio-reaper] card freed in {time.monotonic() - start:.2f}s")
            return True
        if time.monotonic() - start >= timeout:
            detail = ", ".join(f"pid={p} {dev} ({cmd!r})" for p, dev, cmd in holders)
            log(
                f"[vfio-reaper] WARNING: Spyre card still held after {timeout}s by {detail}; "
                f"later card tests may fail with DeviceOpenFail until it is freed."
            )
            return False
        waited = True
        time.sleep(poll)


def reap_vfio_holders(
    exclude_pids: set[int],
    log: Callable[[str], None] = print,
    timeout: float = 5.0,
    poll: float = 0.1,
    settle: float = 0.0,
) -> None:
    """SIGKILL every process holding a Spyre card fd, then poll until the card is
    free. If it can't be freed, warn and keep going: a best-effort cleanup should
    not abort the whole session (the holder may be an unrelated VFIO device or a
    process we can't kill), and any genuinely card-blocked test still fails loudly
    on its own.

    The fds leave /proc as soon as the holder dies, but the kernel may still be
    releasing the device, and an open right after fails with ``0x332b`` "PCIe
    address was not found". `settle` waits that much longer after a kill."""
    holders = _pids_holding_vfio(exclude_pids)
    if not holders:
        return

    for pid, device, cmdline in holders:
        log(f"[vfio-reaper] orphan pid={pid} holding {device} cmd={cmdline!r}; sending SIGKILL")
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)

    if wait_until_card_free(exclude_pids, log=log, timeout=timeout, poll=poll):
        time.sleep(settle)

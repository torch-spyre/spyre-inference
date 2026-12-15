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

"""Run `make tests`' CI shard targets at once, each on its own cards (`PARALLEL=auto|N`).

Card counts come from the spyre_pf_x<N> runner labels in _test_matrix.yaml. Every target is
collected first; empty, duplicated or dropped tests stop the run before it starts."""

from __future__ import annotations

import argparse
import getpass
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from spyre_testing_plugin.sharding import COLLECT_REPORT_ENV
from spyre_testing_plugin.vfio_reaper import CARD_SCOPE_ENV

WORKER_ENV = "SPYRE_PARALLEL_WORKER"  # tells the Makefile's AIU_SETUP_CMD not to re-run setup
# The user's PYTEST_ARGS (Makefile tests-parallel), kept in the collection so it selects what
# the shards run: a PYTEST_ARGS= on the command line would replace it.
PYTEST_ARGS_ENV = "SPYRE_PARALLEL_PYTEST_ARGS"


def log(msg: str) -> None:
    print(f"[parallel] {msg}", flush=True)


def card_needs_from_matrix(matrix_path: Path) -> dict[str, int]:
    """Map each x86_64 test_target in _test_matrix.yaml to its spyre_pf_x<N> card count."""
    import yaml

    doc = yaml.safe_load(matrix_path.read_text())
    needs: dict[str, int] = {}
    for entry in doc["jobs"]["test"]["strategy"]["matrix"]["include"]:
        labels = entry.get("runs_on", [])
        if "x86_64" not in labels:
            continue
        for label in labels:
            m = re.fullmatch(r"spyre_pf_x(\d+)", label)
            if m:
                needs[entry["test_target"]] = int(m.group(1))
    return needs


def detect_devices(env: dict[str, str], requested: str) -> list[str]:
    """SPYRE_DEVICES (kept as a restriction), else PCIDEVICE_IBM_COM_AIU_PF, else AIU_WORLD_SIZE."""
    if env.get("SPYRE_DEVICES", "").strip():
        found = [d.strip() for d in env["SPYRE_DEVICES"].split(",") if d.strip()]
    elif env.get("PCIDEVICE_IBM_COM_AIU_PF", "").strip():
        n = len([p for p in env["PCIDEVICE_IBM_COM_AIU_PF"].split(",") if p.strip()])
        found = [str(i) for i in range(n)]
    else:
        try:
            n = int(env.get("AIU_WORLD_SIZE", "0") or 0)
        except ValueError:
            n = 0
        found = [str(i) for i in range(n)]
    if not found:
        raise ValueError(
            "no Spyre cards detected (SPYRE_DEVICES, PCIDEVICE_IBM_COM_AIU_PF and "
            "AIU_WORLD_SIZE are all empty)"
        )
    if requested in ("", "auto"):
        return found
    if not requested.isdigit() or int(requested) < 1:
        raise ValueError(f"PARALLEL must be 'auto' or a positive integer, got {requested!r}")
    if int(requested) > len(found):
        raise ValueError(
            f"PARALLEL={requested} but only {len(found)} card(s) detected: {','.join(found)}"
        )
    return found[: int(requested)]


class CardPool:
    def __init__(self, devices: list[str]):
        self.devices = list(devices)
        self._free = list(devices)
        self._cv = threading.Condition()

    def effective_need(self, need: int) -> int:
        # As in a serial run, a job wider than the host gets every card and its tests skip.
        return max(1, min(need, len(self.devices)))

    def acquire(self, need: int) -> list[str]:
        need = self.effective_need(need)
        with self._cv:
            self._cv.wait_for(lambda: len(self._free) >= need)
            taken, self._free = self._free[:need], self._free[need:]
            return taken

    def release(self, cards: list[str]) -> None:
        with self._cv:
            self._free.extend(cards)
            self._free.sort(key=self.devices.index)
            self._cv.notify_all()


def run_order(targets: list[str], needs: dict[str, int]) -> list[str]:
    """Widest jobs first, so a 4-card job is not starved by a queue of 1-card jobs."""
    return sorted(targets, key=lambda t: -needs[t])


def cache_dirs(base: dict[str, str]) -> dict[str, str]:
    # The Inductor dir also holds the Spyre kernel cache (SPYRE_KERNEL_CACHE).
    return {
        "TORCHINDUCTOR_CACHE_DIR": base.get("TORCHINDUCTOR_CACHE_DIR")
        or os.path.join(tempfile.gettempdir(), f"torchinductor_{getpass.getuser()}"),
        "VLLM_CACHE_ROOT": base.get("VLLM_CACHE_ROOT")
        or os.path.join(os.path.expanduser("~"), ".cache", "vllm"),
    }


def card_cache_dir(src: str, card: str) -> str:
    # Concurrent jobs sharing one compile cache reused mismatched graphs (CI fix, PR 591),
    # so each job uses the caches of its first card, which no other running job holds.
    return f"{src}__card_{card}"


def _link_or_copy(src: str, dst: str) -> None:
    if os.path.lexists(dst):
        return  # already seeded; the card's own entry wins
    try:
        # Inductor replaces cache files by rename. The in-place writers (the Spyre kernel
        # cache's kernel-name log, vLLM's AOT index) are not used by the tests.
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def seed_card_caches(base: dict[str, str], devices: list[str]) -> None:
    for src in cache_dirs(base).values():
        if not os.path.isdir(src):
            continue
        for card in devices:
            shutil.copytree(
                src,
                card_cache_dir(src, card),
                symlinks=True,
                copy_function=_link_or_copy,
                dirs_exist_ok=True,
            )


def merge_card_caches(base: dict[str, str], devices: list[str]) -> None:
    """After the run: add each card's new entries to the user's cache, then drop the card copy,
    so the next serial or parallel run starts warm and disk holds one cache."""
    for src in cache_dirs(base).values():
        for card in devices:
            card_dir = card_cache_dir(src, card)
            if not os.path.isdir(card_dir):
                continue
            shutil.copytree(
                card_dir, src, symlinks=True, copy_function=_link_or_copy, dirs_exist_ok=True
            )
            shutil.rmtree(card_dir)


def collect_env(base: dict[str, str], devices: list[str], need: int) -> dict[str, str]:
    # The card count the shard runs with: skipif(spyre_device_count() < N) changes the
    # partition weights, so collecting with every host card would split the suite differently.
    env = dict(base)
    env["SPYRE_DEVICES"] = ",".join(devices[:need])
    env["AIU_WORLD_SIZE"] = str(need)
    return env


def _drop_jobserver(makeflags: str) -> str:
    # subprocess closes the jobserver fds, so the inner make would warn on every shard.
    return " ".join(w for w in makeflags.split() if not w.startswith("--jobserver"))


_JOB_IDS = itertools.count()


def job_env(base: dict[str, str], cards: list[str]) -> dict[str, str]:
    env = dict(base)
    env["SPYRE_DEVICES"] = ",".join(cards)
    env["AIU_WORLD_SIZE"] = str(len(cards))
    env[CARD_SCOPE_ENV] = f"cards-{'-'.join(cards)}-{os.getpid()}"
    env[WORKER_ENV] = "1"
    # Outside torchrun, spyre-comms names its session dir ibm.spyrecomms.<euid>.-1, so two
    # concurrent TP jobs share it and the first to finish deletes the other's collective
    # bundles ("bundle.mlir not found"; spyre-comms docs/SessionDir.md).
    env["SPYRE_COMMS_SESSION_DIR"] = (
        f"ibm.spyrecomms.{os.geteuid()}.parallel-{os.getpid()}-{next(_JOB_IDS)}"
        f"-cards-{'-'.join(cards)}"
    )
    for var, src in cache_dirs(base).items():
        env[var] = card_cache_dir(src, cards[0])
    if "MAKEFLAGS" in env:
        env["MAKEFLAGS"] = _drop_jobserver(env["MAKEFLAGS"])
    return env


def junit_key(node_id: str) -> tuple[str, str]:
    """(classname, name) that pytest's junitxml writes for a node id (mangle_test_address)."""
    path, bracket, params = node_id.partition("[")
    names = path.split("::")
    names[0] = re.sub(r"\.py$", "", names[0].replace("/", "."))
    names[-1] += bracket + params
    return ".".join(names[:-1]), names[-1]


def check_collection(reports: dict[str, dict]) -> list[str]:
    """Errors for an empty or duplicated collection, and for a sharded suite whose shards
    (all of them in this run) disagree on the selection, overlap or miss a test of it.
    `reports` maps each target to its collection report (sharding.pytest_collection_finish)."""
    errors = []
    suites: dict[tuple[str, int], list[str]] = {}
    for target, report in reports.items():
        ids = report["collected"]
        if not ids:
            errors.append(f"{target}: collected 0 test IDs")
        dupes = [i for i, n in Counter(ids).items() if n > 1]
        if dupes:
            errors.append(f"{target}: {len(dupes)} test ID(s) collected twice")
        if report.get("shard"):
            shard = report["shard"]
            suites.setdefault((shard["suite"], shard["num_shards"]), []).append(target)
    for (suite, num_shards), targets in suites.items():
        shard_ids = sorted(reports[t]["shard"]["shard_id"] for t in targets)
        if shard_ids != list(range(num_shards)):
            continue  # a subset of the suite's shards: nothing to add up
        selections = {tuple(reports[t]["shard"]["selection"]) for t in targets}
        if len(selections) > 1:
            errors.append(f"{suite}: shards computed different selections")
            continue
        selection = set(selections.pop())
        owner: dict[str, str] = {}
        for t in targets:
            for node in reports[t]["collected"]:
                if node in owner:
                    errors.append(f"{node}: in both {owner[node]} and {t}")
                owner[node] = t
        missing = selection - owner.keys()
        if missing:
            errors.append(f"{suite}: {len(missing)} test(s) in no shard, e.g. {sorted(missing)[0]}")
    return errors


def cross_target_overlap(reports: dict[str, dict], targets: list[str]) -> list[str]:
    # Not an error: CI and the serial run also run these twice.
    owner: dict[str, str] = {}
    notes = []
    for t in targets:
        for node in reports[t]["collected"]:
            if node in owner and owner[node] != t:
                notes.append(f"{node}: in both {owner[node]} and {t}")
            owner.setdefault(node, t)
    return notes


def junit_keys(path: Path) -> set[tuple[str, str]]:
    return {(c.get("classname", ""), c.get("name", "")) for c in ET.parse(path).iter("testcase")}


def check_results(expected: dict[str, list[str]], junit_paths: dict[str, Path]) -> list[str]:
    # Extra JUnit entries (a module-level skip, a teardown error) are fine.
    errors = []
    for target, ids in expected.items():
        path = junit_paths[target]
        if not path.is_file():
            errors.append(f"{target}: no JUnit file at {path}")
            continue
        try:
            got = junit_keys(path)
        except ET.ParseError as e:
            errors.append(f"{target}: unreadable JUnit file {path}: {e}")
            continue
        missing = [i for i in ids if junit_key(i) not in got]
        if missing:
            errors.append(
                f"{target}: {len(missing)} of {len(ids)} collected test(s) not in JUnit, "
                f"e.g. {missing[0]}"
            )
    return errors


@dataclass
class Result:
    target: str
    rc: int
    seconds: float
    cards: list[str] = field(default_factory=list)


def collect(make: list[str], target: str, env: dict[str, str], report_dir: Path) -> dict:
    report = report_dir / f"{target}.json"
    report.unlink(missing_ok=True)
    user_args = env.get(PYTEST_ARGS_ENV, "").strip()
    pytest_args = f"{user_args} --collect-only -q -p no:cacheprovider".strip()
    cmd = [*make, target, f"PYTEST_ARGS={pytest_args}", "JUNIT_XML="]
    proc = subprocess.run(  # noqa: S603
        cmd, env={**env, COLLECT_REPORT_ENV: str(report)}, capture_output=True, text=True
    )
    tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-20:])
    if not report.is_file():
        raise RuntimeError(f"collecting {target} wrote no report (rc={proc.returncode}):\n{tail}")
    data = json.loads(report.read_text())
    # An empty collection exits pytest 5, which make turns into 2; check_collection
    # reports that case as a parity error. Any other failure is a collection error.
    if proc.returncode != 0 and data["collected"]:
        raise RuntimeError(f"collecting {target} failed (rc={proc.returncode}):\n{tail}")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("targets", nargs="+", help="make targets, as the serial run lists them")
    ap.add_argument("--cards", default="auto", help="auto, or how many cards to use")
    ap.add_argument("--results-dir", type=Path, default=Path("."))
    ap.add_argument("--matrix", type=Path, default=Path(".github/workflows/_test_matrix.yaml"))
    ap.add_argument("--make", default=os.environ.get("MAKE", "make"))
    args = ap.parse_args(argv)

    make = [args.make, "--no-print-directory"]
    needs_all = card_needs_from_matrix(args.matrix)
    unknown = [t for t in args.targets if t not in needs_all]
    if unknown:
        log(f"ERROR: no spyre_pf_x<N> runner in {args.matrix} for: {' '.join(unknown)}")
        return 2
    needs = {t: needs_all[t] for t in args.targets}
    try:
        devices = detect_devices(dict(os.environ), args.cards)
    except ValueError as e:
        log(f"ERROR: {e}")
        return 2
    pool = CardPool(devices)
    log(f"{len(args.targets)} target(s) across {len(devices)} card(s): {','.join(devices)}")

    # Upstream goes first, alone: a cold run clones vLLM into a shared cache.
    to_collect = sorted(args.targets, key=lambda t: not t.startswith("test-upstream"))
    base_env = dict(os.environ)
    base_env[WORKER_ENV] = "1"
    if "MAKEFLAGS" in base_env:
        base_env["MAKEFLAGS"] = _drop_jobserver(base_env["MAKEFLAGS"])
    report_dir = args.results_dir / "parallel-collect"
    report_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    reports: dict[str, dict] = {}

    def collect_one(t: str) -> dict:
        env = collect_env(base_env, devices, pool.effective_need(needs[t]))
        return collect(make, t, env, report_dir)

    try:
        reports[to_collect[0]] = collect_one(to_collect[0])
        with ThreadPoolExecutor(max_workers=len(devices)) as ex:
            futures = {t: ex.submit(collect_one, t) for t in to_collect[1:]}
            for t, fut in futures.items():
                reports[t] = fut.result()
    except RuntimeError as e:
        log(f"ERROR: {e}")
        return 2
    errors = check_collection(reports)
    total = sum(len(reports[t]["collected"]) for t in args.targets)
    log(f"collected {total} test(s) in {time.monotonic() - start:.0f}s")
    for t in args.targets:
        log(f"  {t}: {len(reports[t]['collected'])} test(s), {needs[t]} card(s)")
    if errors:
        for e in errors:
            log(f"ERROR: {e}")
        log("parity guard failed; not running the tests")
        return 3
    overlap = cross_target_overlap(reports, args.targets)
    if overlap:
        log(f"note: {len(overlap)} test(s) run by two targets (as in CI), e.g. {overlap[0]}")

    t0 = time.monotonic()
    seed_card_caches(dict(os.environ), devices)
    log(f"seeded per-card compile caches in {time.monotonic() - t0:.0f}s")
    logs_dir = args.results_dir / "parallel-logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    junit = {t: args.results_dir / f"junit-{t}" / f"junit-{t}.xml" for t in args.targets}

    def run(target: str) -> Result:
        cards = pool.acquire(needs[target])
        t0 = time.monotonic()
        try:
            junit[target].parent.mkdir(parents=True, exist_ok=True)
            junit[target].unlink(missing_ok=True)  # a crashed shard must not pass on old results
            log(f"start {target} on card(s) {','.join(cards)}")
            with open(logs_dir / f"{target}.log", "w") as out:
                rc = subprocess.call(  # noqa: S603
                    [*make, target, f"JUNIT_XML={junit[target].resolve()}"],
                    env=job_env(dict(os.environ), cards),
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
        finally:
            pool.release(cards)
        res = Result(target, rc, time.monotonic() - t0, cards)
        log(f"done  {target} rc={rc} in {res.seconds:.0f}s (log: {logs_dir / (target + '.log')})")
        return res

    start = time.monotonic()
    width = len(devices)  # never more jobs than cards; CardPool keeps them disjoint
    try:
        with ThreadPoolExecutor(max_workers=width) as ex:
            results = list(ex.map(run, run_order(args.targets, needs)))
    finally:
        merge_card_caches(dict(os.environ), devices)
    wall = time.monotonic() - start

    errors = check_results({t: reports[t]["collected"] for t in args.targets}, junit)
    failed = [r for r in results if r.rc != 0]
    log(f"wall time {wall:.0f}s; sum of shard times {sum(r.seconds for r in results):.0f}s")
    for r in failed:
        log(f"FAILED {r.target} rc={r.rc}")
    for e in errors:
        log(f"ERROR: {e}")
    return 1 if failed or errors else 0


if __name__ == "__main__":
    sys.exit(main())

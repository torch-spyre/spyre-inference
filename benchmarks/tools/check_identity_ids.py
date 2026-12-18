#!/usr/bin/env python3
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

"""Check that every catalog case reproduces the benchmark_id the ingest already stores.

The stored id is derived from the test *name*: `run_mode` is the first `_`-separated token and the
`tp<N>_in<N>_out<N>_c<N>...` tokens become discriminators. So a renamed case, a mistyped
discriminator or a reordered key list silently starts a NEW trend line rather than failing. This
recomputes each id two ways and refuses to agree quietly:

  catalog side  `spyre-bench ids`, from the Benchmark's own `identity` block
  ingest side   `spyre_clickhouse_ingest.vllm`'s own name parser over the test names in
                vllm-benchmarks/, which is what actually ran and actually landed rows

A case the configs do not define is reported too: its command would fail at run time with
`--tests` finding no entry, which is better caught here.

A dataset digest is pinned as a content address and as a fetch gate; the two must agree.

    python3 benchmarks/tools/check_identity_ids.py [--catalog benchmarks] [--configs-dir DIR]
"""

import importlib.util
import json
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
BENCH_TYPES = ("latency", "throughput", "serve")
RUNNER = REPO / ".github" / "scripts" / "run_vllm_benchmarks.py"


def config_files(configs_dir: Path) -> list[Path]:
    """Every config file, as the runner's own discovery finds them.
    Taken from the runner, never restated: the two lists drifted apart once already."""
    spec = importlib.util.spec_from_file_location("run_vllm_benchmarks", RUNNER)
    sys.path.insert(0, str(RUNNER.parent))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return [p for _, p in runner.config_tree(configs_dir, set(BENCH_TYPES))]


def config_test_names(configs_dir: Path) -> set[str]:
    """Every `test_name` the configs define, as spelled there."""
    names = set()
    for path in config_files(configs_dir):
        raw = yaml.safe_load(path.read_text()) or {}
        tests = raw.get("tests") if isinstance(raw, dict) else raw
        for entry in tests or []:
            if isinstance(entry, dict) and entry.get("test_name"):
                names.add(str(entry["test_name"]))
    return names


def ingest_ids(names: set[str], component: str) -> dict[str, str]:
    """benchmark_id per test name, derived by the ingest's own code."""
    from spyre_clickhouse_ingest.identity import BenchmarkId
    from spyre_clickhouse_ingest.vllm import BENCH_ID_KEYS, SWEEP_ID_KEYS, parse_input_shapes

    out = {}
    for name in names:
        props = {"record_type": "model", "run_mode": name.split("_")[0]}
        props.update(parse_input_shapes(name))
        # The ingest widens the key list exactly when a sweep token is present.
        keys = SWEEP_ID_KEYS if set(props) - set(BENCH_ID_KEYS) - {"model"} else BENCH_ID_KEYS
        out[name.lower()] = BenchmarkId.derive(component, name, [], props, keys)
    return out


def catalog_ids(bench: str, catalog: Path, central: str) -> dict[str, str]:
    cmd = [bench, "ids", "--catalog", str(catalog), "--json"]
    if central:
        cmd += ["--central", central]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        print(done.stdout + done.stderr, file=sys.stderr)
        raise SystemExit(f"spyre-bench ids failed with exit {done.returncode}")
    return {r["case"]: r.get("benchmark_id", "") for r in json.loads(done.stdout)}


def shared_catalog(bench: str) -> str:
    done = subprocess.run([bench, "catalogs", "--path", "llm"], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def catalog_digests(central: str) -> dict[str, str]:
    """File name -> sha256, as the engine's shared Assets declare it."""
    out: dict[str, str] = {}
    for path in sorted(Path(central).rglob("*.yaml")) if central else []:
        for doc in yaml.safe_load_all(path.read_text()):
            if not isinstance(doc, dict) or doc.get("kind") != "Asset":
                continue
            for f in ((doc.get("spec") or {}).get("integrity") or {}).get("files") or []:
                # str(): an all-digit digest is a YAML int, and a dropped one would check nothing.
                if f.get("path") is not None and f.get("sha256") is not None:
                    out[Path(str(f["path"])).name] = str(f["sha256"])
    return out


def registry_digests(path: Path) -> dict[str, str]:
    """File name -> sha256, as the fetcher's registry pins it."""
    raw = yaml.safe_load(path.read_text()) if path.is_file() else {}
    out: dict[str, str] = {}
    for group in (raw or {}).get("artifactory_datasets") or []:
        for f in group.get("files") or []:
            if f.get("name") is not None and f.get("sha256") is not None:
                out[str(f["name"])] = str(f["sha256"])
    return out


def main() -> int:
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", type=Path, default=REPO / "benchmarks")
    ap.add_argument("--configs-dir", type=Path, default=REPO / "vllm-benchmarks/benchmarks/spyre")
    ap.add_argument("--bench", default="spyre-bench", help="the engine executable")
    ap.add_argument("--component", default="spyre-inference")
    ap.add_argument("--central", default="", help="shared catalog dir (default: the engine's own)")
    ap.add_argument(
        "--registry", type=Path, default=REPO / ".github/cache_config/artifactory_datasets.yaml"
    )
    ap.add_argument(
        "--show-unclaimed", type=int, default=10, help="how many to name; 0 counts only"
    )
    a = ap.parse_args()

    central = a.central or shared_catalog(a.bench)
    cases = catalog_ids(a.bench, a.catalog, central)
    names = config_test_names(a.configs_dir)
    expected = ingest_ids(names, a.component)

    bad, missing = [], []
    for case, got in sorted(cases.items()):
        want = expected.get(case)
        if want is None:
            missing.append(case)
        elif want != got:
            bad.append((case, got, want))

    for case in missing:
        print(
            f"NO CONFIG  {case}: no test_name in {a.configs_dir} (its --tests would match nothing)"
        )
    for case, got, want in bad:
        print(f"MISMATCH   {case}\n  catalog {got}\n  ingest  {want}")

    # Capped: most of the tree is run by hand, so the full list buries the failures.
    unclaimed = sorted(n for n in names if n.lower() not in cases)
    for name in unclaimed[: a.show_unclaimed]:
        print(f"note: config test {name} has no catalog case, so no Selection can schedule it")
    if len(unclaimed) > a.show_unclaimed:
        print(f"note: and {len(unclaimed) - a.show_unclaimed} more unclaimed config tests")

    declared, pinned = catalog_digests(central), registry_digests(a.registry)
    drifted = sorted(f for f in set(declared) & set(pinned) if declared[f] != pinned[f])
    for f in drifted:
        print(f"DIGEST     {f}\n  engine Asset {declared[f]}\n  fetch registry {pinned[f]}")
    for f in sorted(set(pinned) - set(declared)):
        print(f"note: {f} is fetched here but no shared Asset declares it, so no case can name it")

    print(
        f"{'FAIL' if bad or missing or drifted else 'PASS'}: {len(cases)} cases checked, "
        f"{len(bad)} mismatched, {len(missing)} without a config, "
        f"{len(unclaimed)} unclaimed configs, "
        f"{len(set(declared) & set(pinned))} dataset digests cross-checked, {len(drifted)} drifted"
    )
    return 2 if bad or missing or drifted else 0


if __name__ == "__main__":
    sys.exit(main())

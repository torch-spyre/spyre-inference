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

"""Write the pytest legs _test_matrix.yaml schedules for one run to GITHUB_OUTPUT."""

import json
import os
import re
import subprocess
from argparse import ArgumentParser
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
TEST_MATRIX = REPO / ".github" / "test-matrix.yaml"


def makefile_shard_counts() -> dict[str, int]:
    out = subprocess.run(
        ["make", "-s", "-C", str(REPO), "print-shards"], capture_output=True, text=True, check=True
    ).stdout
    return {target: int(n) for target, n in (line.split() for line in out.splitlines())}


def makefile_text_shard_counts(makefile: str) -> dict[str, int]:
    """`make print-shards` read off the Makefile's text, for a ref that isn't checked out."""
    recipe = re.search(r"^print-shards:.*?\n((?:\t.*\n)+)", makefile, re.M)
    defaults = dict(re.findall(r"^(\w+_SHARDS)\s*\?=\s*(\d+)", makefile, re.M))
    pairs = re.findall(r"(test-[\w-]+-shard) \$\((\w+)\)", recipe.group(1)) if recipe else []
    return {target: int(defaults[var]) for target, var in pairs if var in defaults}


def load_legs(path: Path = TEST_MATRIX, counts: dict[str, int] | None = None) -> list[dict]:
    return expand_legs(
        yaml.safe_load(path.read_text()), makefile_shard_counts() if counts is None else counts
    )


def expand_legs(suites: list[dict], counts: dict[str, int]) -> list[dict]:
    """Every leg of the matrix: a sharded suite becomes one leg per Makefile shard."""
    legs = []
    for suite in suites:
        leg = {
            "cfg": suite["cfg"],
            "test_types": suite["test_types"],
            "runs_on": ["x86_64", f"spyre_pf_x{suite['cards']}", "linux"],
            "image_label": "image_torch_spyre",
            "test_target": suite["test_target"],
        }
        if "extra_groups" in suite:
            leg["extra_groups"] = suite["extra_groups"]
        if not suite.get("sharded"):
            legs.append(leg)
            continue
        n = counts.get(leg["test_target"])
        if not n:
            raise SystemExit(f"::error::`make print-shards` has no count for {leg['test_target']}")
        legs.extend(
            {
                **leg,
                "cfg": f"{leg['cfg']} (shard {i + 1}/{n})",
                "test_target": f"{leg['test_target']}-{i}",
            }
            for i in range(n)
        )
    return legs


def select_legs(legs: list[dict], test_type: str, *, prebaked: bool) -> list[dict]:
    # A prebaked image cannot sync extra dependency groups.
    return [
        leg
        for leg in legs
        if test_type in leg["test_types"].split() and not (prebaked and leg.get("extra_groups"))
    ]


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--test-type", required=True, help="resolved by `make print-test-type`")
    parser.add_argument("--no-changes", action="store_true", help="the PR changed no source file")
    parser.add_argument("--prebaked", action="store_true")
    args = parser.parse_args()

    if args.test_type == "perf":
        legs = []
    elif args.no_changes:
        print("No source files changed; scheduling no test legs.")
        legs = []
    else:
        legs = select_legs(load_legs(), args.test_type, prebaked=args.prebaked)
        if not legs:
            # A green run that tested nothing.
            raise SystemExit(f"::error::test_type '{args.test_type}' selects no test leg")

    for leg in legs:
        print(f"{leg['cfg']}: {leg['test_target']} on {' '.join(leg['runs_on'])}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write(f"test_matrix={json.dumps({'include': legs})}\n")
        f.write(f"has_tests={'true' if legs else 'false'}\n")


if __name__ == "__main__":
    main()

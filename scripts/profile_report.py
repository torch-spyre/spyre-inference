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

"""TTFT and ITL for a profiled run, read back out of its trace.

vLLM names every engine step in the trace itself: ``Worker.annotate_profile`` wraps each
one in ``execute_context_<n>(<tokens>)_generation_<m>(<tokens>)``, which carries the
prefill/decode split and the token counts. What that box does not carry is the step's
latency, for two reasons:

* In vLLM 0.33 the annotation wraps ``execute_model`` alone, and that only queues the
  forward. ``sample_tokens`` runs after the box closes, and it holds the device
  synchronization (``compute_logits`` -> ``spyre_convert`` -> sampling) along with nearly
  every ``host::synchronize`` in the trace. On a gemma-4 run, three quarters of the prompt
  step's latency and over a third of each decode step's sat outside the box. **A step's
  latency is therefore the distance to the next step's start, not its own duration** --
  TTFT and ITL read off box durations come out far too low.
* The last box of a run is ``execute_context_0(0)_generation_0(0)``. ``EngineCore.step``
  runs while the finished request is still in the batch, so the engine schedules once
  more with nothing to do. That box is not a token -- but its start marks the end of the
  step before it, which is the only reason the final decode step can be timed at all.

Both rules are applied here. Steps carrying more than one request are reported without
labels: the annotation aggregates over the batch, so step spacing cannot be attributed to
one request's tokens. TTFT needs the traced window to open on the prompt, so it is
reported only when the first step in the trace is a prompt step.

Usage:

    python scripts/profile_report.py <trace.pt.trace.json[.gz] | run-dir> [--json]

A run directory is also where ``engine.<pid>.json`` and ``phases.<pid>.jsonl`` land (see
``spyre_inference/v1/worker/profile_hooks.py``). Both are reported when present, because
the engine's resolved limits and everything before the first step -- weight load, compile
and warmup -- are what no trace shows.
"""

import argparse
import glob
import gzip
import json
import re
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

# Both annotation forms: the default one, and --profiler-config.detailed_trace_annotation,
# which prefixes the token total and expands each bracket to sq<n>sk<n>sqsq<n>sqsk<n>.
_STEP = re.compile(
    r"^execute_(?:\d+_)?"
    r"context_(?P<ctx_reqs>\d+)\((?:sq)?(?P<ctx_tokens>\d+)[^)]*\)_"
    r"generation_(?P<gen_reqs>\d+)\((?:sq)?(?P<gen_tokens>\d+)[^)]*\)$"
)


@dataclass
class Step:
    label: str
    kind: str
    requests: int
    tokens: int
    queue_ms: float
    # Start-to-start to the next step. Absent only for the last box in the trace.
    total_ms: float | None


@dataclass
class Box:
    start_us: float
    duration_us: float
    requests: int
    ctx_tokens: int
    gen_tokens: int

    @property
    def kind(self) -> str:
        if self.ctx_tokens and self.gen_tokens:
            return "mixed"
        if self.ctx_tokens:
            return "prefill"
        return "decode" if self.gen_tokens else "idle"


def _load(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def read_boxes(path: Path) -> list[Box]:
    """Every annotated engine step in a trace, in start order, idle ones included."""
    matched = []
    for event in _load(path).get("traceEvents", []):
        if event.get("ph") != "X" or "ts" not in event:
            continue
        if match := _STEP.match(event.get("name", "")):
            matched.append((event.get("cat", ""), event, match))

    # record_function emits the annotation on the host and, when device work lands inside
    # it, again as a device-side projection: one step, two boxes.
    categories = {cat for cat, _, _ in matched}
    if len(categories) > 1:
        keep = "user_annotation" if "user_annotation" in categories else min(categories)
        matched = [entry for entry in matched if entry[0] == keep]

    boxes = [
        Box(
            start_us=float(event["ts"]),
            duration_us=float(event.get("dur", 0.0)),
            requests=int(match["ctx_reqs"]) + int(match["gen_reqs"]),
            ctx_tokens=int(match["ctx_tokens"]),
            gen_tokens=int(match["gen_tokens"]),
        )
        for _, event, match in matched
    ]
    boxes.sort(key=lambda box: box.start_us)
    return boxes


def steps_of(boxes: list[Box]) -> list[Step]:
    """The token-bearing steps, each timed against the start of whatever step follows."""
    batched = any(box.requests > 1 for box in boxes)
    steps, counts = [], {"prefill": 0, "decode": 0, "mixed": 0}
    for position, box in enumerate(boxes):
        if box.kind == "idle":
            continue
        counts[box.kind] += 1
        if batched:
            label = f"step_{position + 1:04d}"
        elif box.kind == "decode":
            label = f"itl_{counts['decode']:04d}"
        else:
            label = f"{box.kind}_{counts[box.kind]:04d}"
        following = boxes[position + 1].start_us if position + 1 < len(boxes) else None
        steps.append(
            Step(
                label=label,
                kind=box.kind,
                requests=box.requests,
                tokens=box.ctx_tokens + box.gen_tokens,
                queue_ms=box.duration_us / 1000,
                total_ms=None if following is None else (following - box.start_us) / 1000,
            )
        )
    return steps


def ttft_of(boxes: list[Box]) -> float | None:
    """Prompt start to the start of the first step that follows the prompt phase.

    The first token lands in the ``sample_tokens`` after the last prompt step, so a
    chunked prefill's TTFT spans every chunk. Needs the window to open on the prompt.
    """
    if (
        not boxes
        or boxes[0].kind not in ("prefill", "mixed")
        or any(box.requests > 1 for box in boxes)
    ):
        return None
    after = next(
        (box for box in boxes if box.kind not in ("prefill", "mixed")),
        None,
    )
    return None if after is None else (after.start_us - boxes[0].start_us) / 1000


def read_sidecars(run_dir: Path) -> tuple[dict, dict]:
    """The engine limits and phase timeline profile_hooks left beside the trace, by pid."""
    limits = {}
    for path in sorted(run_dir.glob("engine.*.json")):
        try:
            limits[path.name.split(".")[1]] = json.loads(path.read_text())
        except (OSError, ValueError, IndexError):
            continue

    phases: dict[str, list] = {}
    for path in sorted(run_dir.glob("phases.*.jsonl")):
        marks = []
        try:
            for line in path.read_text().splitlines():
                if line.strip():
                    mark = json.loads(line)
                    marks.append((float(mark["t"]), str(mark["phase"])))
        except (OSError, ValueError, KeyError):
            continue
        marks.sort()
        phases[path.name.split(".")[1]] = [
            # The last phase is open-ended: nothing marked its end.
            {"phase": phase, "seconds": (marks[i + 1][0] - t) if i + 1 < len(marks) else None}
            for i, (t, phase) in enumerate(marks)
        ]
    return limits, phases


def report(trace: Path) -> dict:
    boxes = read_boxes(trace)
    steps = steps_of(boxes)
    batched = any(box.requests > 1 for box in boxes)
    decodes = [] if batched else [step for step in steps if step.kind == "decode"]
    return {
        "trace": str(trace),
        "batched": batched,
        "ttft_ms": ttft_of(boxes),
        "itl_ms": [step.total_ms for step in decodes if step.total_ms is not None],
        "idle_steps": sum(1 for box in boxes if box.kind == "idle"),
        "untimed_steps": sum(1 for step in steps if step.total_ms is None),
        "steps": [asdict(step) for step in steps],
    }


def _render(result: dict, out) -> None:
    print(result["trace"], file=out)
    steps = result["steps"]
    if not steps:
        print("       no engine steps in this trace", file=out)
        return

    header = ("step", "label", "kind", "tokens", "queue_ms", "total_ms", "tail_ms")
    print(
        f"{header[0]:>5}  {header[1]:<12} {header[2]:<7} {header[3]:>6} "
        f"{header[4]:>9} {header[5]:>9} {header[6]:>8}",
        file=out,
    )
    for index, step in enumerate(steps, start=1):
        total, queue = step["total_ms"], step["queue_ms"]
        cells = (
            f"{queue:>9.1f}",
            "        -" if total is None else f"{total:>9.1f}",
            "       -" if total is None else f"{total - queue:>8.1f}",
        )
        print(
            f"{index:>5}  {step['label']:<12} {step['kind']:<7} {step['tokens']:>6} "
            f"{' '.join(cells)}",
            file=out,
        )

    if result["batched"]:
        print(
            "\nnote   steps carry more than one request: the annotation aggregates over the"
            " batch,\n       so spacing cannot be attributed to one request's tokens",
            file=out,
        )
        return
    if result["ttft_ms"] is not None:
        print(f"\nttft   {result['ttft_ms']:.1f} ms", file=out)
    else:
        print("\nttft   not measurable: the traced window does not open on a prompt step", file=out)
    if itl := result["itl_ms"]:
        print(
            f"itl    {len(itl)} steps  mean {statistics.fmean(itl):.1f}  "
            f"median {statistics.median(itl):.1f}  min {min(itl):.1f}  max {max(itl):.1f} ms",
            file=out,
        )
    if result["untimed_steps"]:
        print(
            f"note   {result['untimed_steps']} step(s) end the trace with no following step "
            "to time against",
            file=out,
        )


def _render_sidecars(limits: dict, phases: dict, out) -> None:
    for pid, values in limits.items():
        print(f"engine pid {pid}  " + "  ".join(f"{k}={v}" for k, v in values.items()), file=out)
    for pid, marks in phases.items():
        rendered = "  ".join(
            mark["phase"] if mark["seconds"] is None else f"{mark['phase']} {mark['seconds']:.1f}s"
            for mark in marks
        )
        print(f"phases pid {pid}  {rendered}", file=out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("path", type=Path, help="a .pt.trace.json[.gz], or the run directory")
    parser.add_argument("--json", action="store_true", dest="as_json", help="machine-readable")
    args = parser.parse_args(argv)

    if args.path.is_dir():
        traces = [Path(p) for p in sorted(glob.glob(str(args.path / "*.pt.trace.json*")))]
        run_dir = args.path
    else:
        traces, run_dir = [args.path], args.path.parent
    if not traces:
        print(f"no .pt.trace.json under {args.path}", file=sys.stderr)
        return 1

    limits, phases = read_sidecars(run_dir)
    results = [report(trace) for trace in traces]
    if args.as_json:
        json.dump({"engine": limits, "phases": phases, "traces": results}, sys.stdout, indent=2)
        print()
        return 0

    _render_sidecars(limits, phases, sys.stdout)
    for result in results:
        print()
        _render(result, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

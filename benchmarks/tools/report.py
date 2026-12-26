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

"""Render one HTML comparison from several legs of benchmark results.

    python3 benchmarks/tools/report.py --out report.html \
        --leg "main=bench/main/results" --leg "pr=bench/pr/results" --baseline main
"""

import html
import json
import re
import statistics
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CATALOG = REPO / "benchmarks"
DASH = "—"
# (key, label, kind). kind: lower/higher is better, or count -- a delta only when they differ.
SUMMARY_ROWS = [
    ("completed", "Successful requests", "count"),
    ("failed", "Failed requests", "count"),
    ("duration", "Benchmark duration (s)", "lower"),
    ("total_input_tokens", "Total input tokens", "count"),
    ("total_output_tokens", "Total generated tokens", "count"),
    ("request_throughput", "Request throughput (req/s)", "higher"),
    ("output_throughput", "Output token throughput (tok/s)", "higher"),
    ("total_token_throughput", "Total token throughput (tok/s)", "higher"),
]
LATENCY_BANDS = [("ttft", "TTFT"), ("tpot", "TPOT"), ("itl", "ITL"), ("e2el", "E2EL")]
EXTRA_ROWS = [
    ("server_startup_sec", "Server startup (s)", "lower"),
    ("fallback_count", "CPU fallback warnings", "count"),
]
TILES = [
    ("output_throughput", "Output throughput", "higher"),
    ("mean_itl_ms", "Mean ITL", "lower"),
    ("mean_ttft_ms", "Mean TTFT", "lower"),
    ("server_startup_sec", "Server startup", "lower"),
]
SECONDS = {"duration", "server_startup_sec"}
FACETS = ("length_mode", "ttft_def", "itl_def", "token_basis")


def read_leg(root: Path) -> dict[str, list[dict]]:
    """{case: [result, ...]}, one entry per repeat, flat or under repeat-*/."""
    runs: dict[str, list[dict]] = {}
    for path in sorted(root.rglob("*.json")):
        if path.name.endswith(("_startup.json", "_resources.json")):
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or "completed" not in data:
            continue
        found = data.pop("spyre_fallbacks", None)
        if isinstance(found, dict):
            data["fallback_count"] = found.get("count")
        runs.setdefault(path.stem, []).append(data)
    return runs


def aggregate(runs: list[dict], key: str, statistic: str):
    """The statistic over the repeats carrying `key`, or None when none do."""
    values = [r[key] for r in runs if isinstance(r.get(key), (int, float))]
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.median(values) if statistic == "median" else statistics.fmean(values)


def delta(base, target, kind: str) -> tuple[str, str]:
    """(text, css class) of (target - baseline) / baseline, coloured as the reports do."""
    if base is None or target is None or (kind == "count" and base == target) or not base:
        return "", ""
    d = (target - base) / base
    text = f"{d * 100:+.1f}%".replace("-", "−")
    if kind == "count":
        return text, ""
    better = d if kind == "higher" else -d
    if better >= 0.02:
        return text, "d-good"
    if better > -0.02:
        return text, ""
    return text, "d-warn" if better >= -0.10 else "d-bad"


def fmt(value, key: str, kind: str = "") -> str:
    """One cell, at the precision that metric is read at."""
    if value is None:
        return DASH
    if isinstance(value, str):
        return html.escape(value)
    # A count is whole even after the median of two repeats makes it a float.
    if kind == "count":
        return f"{value:.0f}"
    if key in SECONDS:
        return f"{value:.1f}"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def metric_rows(legs: dict[str, dict[str, list[dict]]], case: str) -> list:
    """Rows the legs have a value for, each band expanded over the percentiles present."""
    keys = {k for leg in legs.values() for run in leg.get(case, []) for k in run}
    percentiles = sorted(
        {m.group(1) for k in keys if (m := re.match(r"p([\d.]+)_\w+_ms$", k))}, key=float
    )
    rows: list = [*SUMMARY_ROWS]
    for band, short in LATENCY_BANDS:
        rows.append(short)
        rows.append((f"mean_{band}_ms", f"Mean {short} (ms)", "lower"))
        rows.append((f"median_{band}_ms", f"Median {short} (ms)", "lower"))
        rows += [(f"p{p}_{band}_ms", f"P{p} {short} (ms)", "lower") for p in percentiles]
    rows.append("Run")
    rows += EXTRA_ROWS
    return [r for r in rows if isinstance(r, str) or r[0] in keys]


def case_method(case: str, catalog: Path) -> dict:
    """How the catalog says this case's numbers were measured, if it declares the case."""
    stem = case.replace("_", "-").lower()
    for path in catalog.glob(f"*/{stem}.yaml"):
        spec = (yaml.safe_load(path.read_text()) or {}).get("spec") or {}
        context = spec.get("context") or {}
        load = (spec.get("workload") or {}).get("load") or {}
        return {
            **{f: context[f] for f in FACETS if f in context},
            "concurrency": load.get("concurrency"),
            "requests": load.get("requests"),
            "cache": (spec.get("run") or {}).get("cache"),
        }
    return {}


def tiles(legs, case, base, others, statistic) -> str:
    """The headline deltas, one per target leg and metric."""
    cells = []
    for key, label, kind in TILES:
        b = aggregate(legs[base].get(case, []), key, statistic)
        if b is None:
            continue
        for name in others:
            value = aggregate(legs[name].get(case, []), key, statistic)
            text, cls = delta(b, value, kind)
            cells.append(
                f"<div class=tile><div class=k>{html.escape(label)}</div>"
                f"<div class='v {cls}'>{text or DASH}</div>"
                f"<div class=s>{html.escape(name)} {fmt(value, key, kind)} vs "
                f"{fmt(b, key, kind)}</div></div>"
            )
    return f"<div class=tiles>{''.join(cells)}</div>" if cells else ""


def table(legs, case, base, others, statistic) -> str:
    """One case's metrics: the baseline, then each target leg with its delta."""
    head = f"<th>{html.escape(base)}</th>" + "".join(
        f"<th>{html.escape(n)}</th><th>Δ</th>" for n in others
    )
    body = []
    for row in metric_rows(legs, case):
        if isinstance(row, str):
            body.append(f"<tr class=band><td colspan={2 + 2 * len(others)}>{row}</td></tr>")
            continue
        key, label, kind = row
        b = aggregate(legs[base].get(case, []), key, statistic)
        cells = [f"<td class=k>{html.escape(label)}</td>", f"<td>{fmt(b, key, kind)}</td>"]
        for name in others:
            value = aggregate(legs[name].get(case, []), key, statistic)
            text, cls = delta(b, value, kind)
            cells.append(f"<td>{fmt(value, key, kind)}</td><td class='{cls}'>{text}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    repeats = " · ".join(
        f"{html.escape(n)}: {len(legs[n].get(case, []))} repeat(s)" for n in [base, *others]
    )
    return (
        f"<div class=scroll><table><thead><tr><th>Metric</th>{head}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div><p class=sub>{repeats}</p>"
    )


def render(args, legs: dict[str, dict[str, list[dict]]], cases: list[str]) -> str:
    """The whole document, one section per case."""
    base = args.baseline
    others = [n for n in legs if n != base]
    out = [
        "<!doctype html><html lang=en><head><meta charset=utf-8>",
        f"<title>{html.escape(args.title)}</title>",
        f"<style>{CSS}</style></head><body><div class=wrap>",
        f"<h1>{html.escape(args.title)}</h1>",
        f"<p class=sub>{len(legs)} legs, {len(cases)} case(s). Every cell is the "
        f"{args.statistic} of a leg's repeats; Δ is against "
        f"<b>{html.escape(base)}</b>. Green: better by 2% or more. "
        "Orange: 2–10% worse. Red: more than 10% worse.</p>",
    ]
    for case in cases:
        method = case_method(case, args.catalog)
        out.append(f"<h2>{html.escape(case)}</h2>")
        if method:
            spelt = ", ".join(f"{k} <b>{html.escape(str(v))}</b>" for k, v in method.items() if v)
            out.append(f"<p class=method>Measured as: {spelt}</p>")
        else:
            out.append(
                "<p class=method>No catalog case declares this name, so how these numbers "
                "were measured is unstated and another run's cannot be lined up with them.</p>"
            )
        out.append(tiles(legs, case, base, others, args.statistic))
        out.append(table(legs, case, base, others, args.statistic))
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    out.append(f"<footer>Generated {stamp} by benchmarks/tools/report.py</footer>")
    out.append("</div></body></html>")
    return "\n".join(out)


CSS = """
:root{--ground:#FAFCFD;--surface:#F0F4F6;--surface2:#E4EBEE;--ink:#0F181C;--ink2:#33454D;
--muted:#61757D;--line:#CFDBE0;--accent:#0B7285;--good:#0FA34A;--warn:#E87A00;--bad:#E02424;
--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
@media(prefers-color-scheme:dark){:root{--ground:#0B1215;--surface:#131E22;--surface2:#1B2A30;
--ink:#EAF2F4;--ink2:#BDCED4;--muted:#879BA3;--line:#2A3C43;--accent:#3FB6CB;--good:#2EE07A;
--warn:#FF9F1A;--bad:#FF4D4D}}
body{margin:0;background:var(--ground);color:var(--ink);font:15px/1.55 system-ui,sans-serif}
.wrap{max-width:1400px;margin:0 auto;padding:32px 20px 56px}
h1{font-size:28px;margin:0 0 8px}
h2{font-size:20px;margin:36px 0 6px;padding-top:12px;border-top:1px solid var(--line)}
p.sub{color:var(--muted);font-size:13px;margin:4px 0 12px}
p.method{background:var(--surface);border-left:3px solid var(--accent);border-radius:4px;
padding:8px 12px;font-size:13.5px;color:var(--ink2);margin:8px 0 14px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin:10px 0}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:4px;padding:12px 14px}
.tile .k{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.tile .v{font-size:30px;font-weight:700;line-height:1.1;margin:2px 0}
.tile .s{font-family:var(--mono);font-size:11.5px;color:var(--ink2)}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:4px;background:var(--surface)}
table{border-collapse:collapse;width:100%;font-family:var(--mono);font-size:12.5px;
font-variant-numeric:tabular-nums;white-space:nowrap}
th{background:var(--surface2);text-align:right;padding:7px 12px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left}
td{text-align:right;padding:5px 12px;border-bottom:1px solid var(--line)}
td.k{text-align:left;font-family:system-ui,sans-serif;color:var(--ink2)}
tr.band td{background:var(--surface2);color:var(--muted);font-size:11px;letter-spacing:.08em;
text-transform:uppercase;text-align:left}
.d-good{color:var(--good);font-weight:700}
.d-warn{color:var(--warn);font-weight:700}
.d-bad{color:var(--bad);font-weight:700}
footer{margin-top:36px;padding-top:12px;border-top:1px solid var(--line);color:var(--muted);
font-size:12px;font-family:var(--mono)}
"""


def main() -> int:
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True, metavar="LABEL=DIR")
    ap.add_argument("--baseline", required=True, help="label of the leg the others compare to")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--title", default="Spyre benchmark comparison")
    ap.add_argument("--statistic", choices=("median", "mean"), default="median")
    ap.add_argument(
        "--catalog",
        type=Path,
        default=CATALOG,
        help="catalog whose cases declare how each number was measured",
    )
    a = ap.parse_args()

    legs: dict[str, dict[str, list[dict]]] = {}
    for spec in a.leg:
        label, _, directory = spec.partition("=")
        if not label or not directory:
            raise SystemExit(f"--leg wants LABEL=DIR, got {spec!r}")
        legs[label] = read_leg(Path(directory))
    if a.baseline not in legs:
        raise SystemExit(f"--baseline {a.baseline!r} is not one of {', '.join(legs)}")
    cases = sorted({c for leg in legs.values() for c in leg})
    if not cases:
        raise SystemExit("no result JSON found in any leg")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render(a, legs, cases))
    print(f"wrote {a.out} ({len(legs)} legs, {len(cases)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

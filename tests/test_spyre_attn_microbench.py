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

"""Tests for the attention microbench (scripts/microbench/).

The harness resolves --timing/--threads from argv and writes the environment at
module scope — before any spyre_inference import, because spyre_attn reads
_ATTN_PROFILING at import time — so importing it in-process here would leak those
writes into this pytest run. A subprocess loads it under several argv/env
combinations and exercises measure_wall, whose 5-tuple run_config unpacks on every
wall row.

What a typo would silently break: the mode-to-SPYRE_ATTN_PROFILING mapping (an
inverted value drops the spans every profiler row depends on), the assigned-not-
setdefault thread vars (an inherited OMP_NUM_THREADS would decide the thread count
while the report records another), the argv forms, and measure_wall's shape.

The same file also covers the lowering and attribution logic between argv and the
card: grid_to_requests/entries_from_config/derive_lattice (a wrong bucket lattice
silently measures padded shapes), unreachable_reason, expected_kernels,
span_device_times (the innermost-span rule every profiler row is attributed by),
ref_attn (the reference every on-card row is gated on), and main's config
refusals. These load the script in-process with the import-time env writes saved
and restored, which is safe because the module never imports spyre_inference at
module scope.

The on-card test runs run_config end-to-end in a subprocess (a fresh process per
timing mode is the script's own contract): the compiled attention path at a small
GQA shape, with the KV write and seeded history, gated on ref_attn.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_device_count

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "microbench" / "spyre_attn_microbench.py"

# Everything the script's module scope writes; restored around the in-process
# import below so nothing leaks into the rest of the run.
_IMPORT_ENV = (
    "SPYRE_ATTN_PROFILING",
    "VLLM_PLUGINS",
    "SPYRE_NUM_CPUS",
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@pytest.fixture(scope="module")
def mb():
    """The script as a module, for its pure helper functions.

    spyre_attn reads SPYRE_ATTN_PROFILING at import time, but the script only
    imports spyre_inference inside functions, so restoring the env right after
    exec_module is enough: nothing else has read the writes yet.
    """
    saved_env = {name: os.environ.get(name) for name in _IMPORT_ENV}
    saved_argv = sys.argv
    sys.argv = ["microbench"]  # no --timing: the defaults, deterministically
    try:
        spec = importlib.util.spec_from_file_location("spyre_attn_microbench", _SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.argv = saved_argv
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return module


_PROBE = """
import gc
import importlib.util
import json
import os
import sys
import types


def load(argv):
    sys.argv = ["microbench"] + argv
    spec = importlib.util.spec_from_file_location("mb", os.environ["MB_SCRIPT"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


out = {}

# Loaded first, against inherited thread vars: a setdefault in the harness would
# keep the shell's value while the report recorded the requested one.
mod = load(["--timing", "wall", "--threads", "4"])
out["wall4"] = {
    "timing": mod.TIMING,
    "threads": mod._THREADS,
    "profiling": os.environ["SPYRE_ATTN_PROFILING"],
    "spyre_num_cpus": os.environ["SPYRE_NUM_CPUS"],
    "omp": os.environ["OMP_NUM_THREADS"],
    "numexpr": os.environ["NUMEXPR_NUM_THREADS"],
}

mod = load([])
out["default"] = {
    "timing": mod.TIMING,
    "threads": mod._THREADS,
    "profiling": os.environ["SPYRE_ATTN_PROFILING"],
    "omp": os.environ["OMP_NUM_THREADS"],
}

mod = load(["--timing=wall"])
out["wall_eq_form"] = {"timing": mod.TIMING, "threads": mod._THREADS}

# A trailing --timing has no value to read; the bound check must fall back to the
# default rather than raise. argparse reports the missing value later, in main().
mod = load(["--config", "x", "--timing"])
out["trailing_timing"] = {"timing": mod.TIMING}

try:
    load(["--timing", "bogus"])
    out["bogus"] = None
except SystemExit as exc:
    out["bogus"] = str(exc)

# measure_wall with a stubbed fence: the sync calls bound every run, and the
# 5-tuple must match what measure() returns and run_config unpacks.
syncs = []
mod.torch.spyre = types.SimpleNamespace(synchronize=lambda *a: syncs.append(1))
runs = []
dev_us, mem_us, cpu_us, n_kernels, by_op = mod.measure_wall(lambda: runs.append(1), 3)
out["measure_wall"] = {
    "n_samples": len(dev_us),
    "samples_positive": all(s > 0 for s in dev_us),
    "mem_zeroed": mem_us == [0.0] * 3,
    "kernels_zeroed": n_kernels == [0.0] * 3,
    "cpu_is_dev_copy": cpu_us == dev_us and cpu_us is not dev_us,
    "by_op_empty": by_op == {},
    "n_runs": len(runs),
    "n_syncs": len(syncs),
    "gc_enabled": gc.isenabled(),
}

print("MBPROBE" + json.dumps(out))
"""


@pytest.fixture(scope="module")
def probe():
    env = dict(os.environ)
    env.update(
        MB_SCRIPT=str(_SCRIPT),
        OMP_NUM_THREADS="96",
        SPYRE_NUM_CPUS="32",
    )
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("MBPROBE")]
    assert lines, proc.stdout + proc.stderr
    return json.loads(lines[-1][len("MBPROBE") :])


def test_wall_timing_disables_spans_and_overrides_inherited_threads(probe):
    assert probe["wall4"] == {
        "timing": "wall",
        "threads": "4",
        "profiling": "0",
        "spyre_num_cpus": "4",
        "omp": "4",
        "numexpr": "4",
    }


def test_default_is_profiler_with_one_thread(probe):
    assert probe["default"] == {
        "timing": "profiler",
        "threads": "1",
        "profiling": "1",
        "omp": "1",
    }


def test_timing_accepts_equals_form(probe):
    assert probe["wall_eq_form"] == {"timing": "wall", "threads": "8"}


def test_trailing_timing_falls_back_to_default(probe):
    assert probe["trailing_timing"] == {"timing": "profiler"}


def test_invalid_timing_is_refused_before_imports(probe):
    assert probe["bogus"] == "--timing must be wall or profiler, got 'bogus'"


def test_measure_wall_return_contract(probe):
    assert probe["measure_wall"] == {
        "n_samples": 3,
        "samples_positive": True,
        "mem_zeroed": True,
        "kernels_zeroed": True,
        "cpu_is_dev_copy": True,
        "by_op_empty": True,
        "n_runs": 3,
        "n_syncs": 6,
        "gc_enabled": True,
    }


def test_grid_to_requests_lowers_decode_share_and_partial_prefill(mb):
    """The exact requests a grid point lowers onto: decode prefix, partial-prefill
    context rounded down to a block multiple, prompt pattern cycling."""
    query_lens, seq_lens = mb.grid_to_requests(
        batch_size=4,
        seqlen=100,
        decode_share=0.5,
        partial_prefill_share=0.5,
        prompt_pattern=[1.0, 0.5],
        block_size=16,
    )
    assert query_lens == [1, 1, 52, 50]
    assert seq_lens == [100, 50, 100, 50]

    query_lens, seq_lens = mb.grid_to_requests(
        batch_size=3,
        seqlen=40,
        decode_share=1.0,
        partial_prefill_share=0.0,
        prompt_pattern=[1.0],
        block_size=16,
    )
    assert query_lens == [1, 1, 1]
    assert seq_lens == [40, 40, 40]


def test_entries_from_config_expands_rle_and_lowers_grids(mb):
    cfg = {
        "block_size": 16,
        "num_query_heads": 4,
        "num_kv_heads": 2,
        "capture_batches": [
            {"query_lens_rle": [[1, 2]], "seq_lens_rle": [[8, 2]]},
            {"name": "mixed", "query_lens": [1, 4], "seq_lens": [6, 9]},
        ],
        "grid": {
            "batch_sizes": [2],
            "sequence_lengths": [32],
            "decode_shares": [1.0],
            "prompt_patterns": [[1.0, 0.5]],
        },
    }
    entries = mb.entries_from_config(cfg)
    assert [(e["name"], e["capture_type"], e["query_lens"], e["seq_lens"]) for e in entries] == [
        ("nreqs2", "decode", [1, 1], [8, 8]),
        ("mixed", "mixed", [1, 4], [6, 9]),
        ("grid_bs2_sl32_ds1.0", "decode", [1, 1], [32, 16]),
    ]
    extra = entries[2]["extra_cols"]
    assert extra["realistic_prompt_mode"] is True
    assert extra["gqa_mode"] is True
    assert extra["prompt_pattern"] == "[1.0, 0.5]"


def test_derive_lattice_pins_one_bucket_per_declared_length(mb):
    """The lattice is what makes the builder's padding the identity, so every
    declared length (plus the decode rung and the token budget) must be a bucket."""
    entries = [
        {"query_lens": [1, 4], "seq_lens": [6, 9]},
        {"query_lens": [1, 1, 1], "seq_lens": [12, 12, 12]},
    ]
    assert mb.derive_lattice(entries, max_batched_tokens=512) == {
        "max_model_len": 12,
        "max_num_batched_tokens": 512,
        "max_num_seqs": 3,
        "SPYRE_ATTN_QUERY_BUCKETS": "1,4,512",
        "SPYRE_ATTN_NUM_SEQS_BUCKETS": "2,3",
    }


def test_unreachable_reason_flags_an_over_budget_batch(mb):
    reason = mb.unreachable_reason([256, 256, 256], 512)
    assert "batch of 768 tokens above the max_num_batched_tokens budget of 512" in reason
    assert mb.unreachable_reason([256, 256], 512) == ""


def test_expected_kernels_counts_batched_and_per_seq_paths(mb):
    row = {"num_reqs": 3, "num_decode_seqs": 1, "attn_path": "batched+per_seq", "kv_write": True}
    assert mb.expected_kernels(row, mb.SPANS["layer"]) == 4  # 1 batched + 2 prefill + write
    assert mb.expected_kernels(row, mb.SPANS["forward"]) == 3
    assert mb.expected_kernels(row, mb.SPANS["reshape_and_cache"]) == 1
    row["attn_path"] = "per_seq"
    assert mb.expected_kernels(row, mb.SPANS["layer"]) == 4  # 3 per-seq + write
    row["kv_write"] = False
    assert mb.expected_kernels(row, mb.SPANS["online_softmax"]) == 3


def _prof_event(name, start, end, dev=0.0):
    return SimpleNamespace(
        name=name,
        time_range=SimpleNamespace(start=start, end=end, elapsed_us=lambda: end - start),
        self_device_time_total=dev,
    )


def test_span_device_times_attributes_to_the_innermost_span(mb):
    """The attribution rule every profiler row depends on: a kernel belongs to the
    innermost span containing its start; an outer span takes every kernel starting
    inside any of its windows, so a kernel outliving the inner span is not lost."""
    prof = SimpleNamespace(
        events=lambda: [
            _prof_event("spyre_attn::layer", 0, 100),
            _prof_event("spyre_attn::forward", 5, 95),
            _prof_event("spyre_attn::online_softmax", 10, 60),
            _prof_event("spyre::gemm", 20, 30, dev=10.0),
            _prof_event("Memcpy DtoH", 70, 80, dev=5.0),
            _prof_event("spyre::mm", 97, 99, dev=3.0),  # starts after forward closes
            _prof_event("aten::cpu_op", 40, 45),
        ]
    )
    total, mem, n_compute, by_op = mb.span_device_times(prof, mb.SPANS["online_softmax"])
    assert (total, mem, n_compute) == (10.0, 0.0, 1)
    assert by_op == {"spyre::gemm": [10.0, 1]}

    total, mem, n_compute, by_op = mb.span_device_times(prof, mb.SPANS["forward"])
    assert (total, mem, n_compute) == (15.0, 5.0, 1)

    total, mem, n_compute, _ = mb.span_device_times(prof, mb.SPANS["layer"])
    assert (total, mem, n_compute) == (18.0, 5.0, 2)

    assert mb.span_cpu_time_us(prof, mb.SPANS["layer"]) == 100


def test_ref_attn_matches_an_independent_reference(mb):
    """The reference every on-card row is gated on, checked against an
    independently-formulated per-sequence computation, with GQA repeat and a
    sliding window."""
    torch.manual_seed(0)
    q_heads, kv_heads, d = 4, 2, 4
    block_size, scale = 2, d**-0.5
    query_lens, seq_lens = [2, 3], [4, 5]
    query = torch.randn(sum(query_lens), q_heads, d, dtype=torch.float16)
    tokens_k = torch.randn(sum(seq_lens), kv_heads, d, dtype=torch.float16)
    tokens_v = torch.randn(sum(seq_lens), kv_heads, d, dtype=torch.float16)

    # Pages filled from the contiguous per-sequence K/V, so the independent
    # computation below works on the same tokens without the page gather.
    k_pages = torch.zeros(5, block_size, kv_heads, d, dtype=torch.float16)
    v_pages = torch.zeros_like(k_pages)
    block_tables = torch.tensor([[0, 1, 4], [2, 3, 4]], dtype=torch.int32)
    token = 0
    for s, kvl in enumerate(seq_lens):
        for t in range(kvl):
            blk = int(block_tables[s, t // block_size])
            k_pages[blk, t % block_size] = tokens_k[token]
            v_pages[blk, t % block_size] = tokens_v[token]
            token += 1

    def independent(window):
        outputs, kv_off, q_off = [], 0, 0
        rep = q_heads // kv_heads
        for ql, kvl in zip(query_lens, seq_lens):
            k = tokens_k[kv_off : kv_off + kvl].repeat_interleave(rep, dim=1)
            v = tokens_v[kv_off : kv_off + kvl].repeat_interleave(rep, dim=1)
            q = query[q_off : q_off + ql]
            scores = torch.einsum("qhd,khd->hqk", q * scale, k).float()
            q_pos = torch.arange(ql) + kvl - ql
            for qi in range(ql):
                for ki in range(kvl):
                    if ki > q_pos[qi] or (window is not None and ki <= q_pos[qi] - window):
                        scores[:, qi, ki] = float("-inf")
            weights = torch.softmax(scores, dim=-1).to(v.dtype)
            outputs.append(torch.einsum("hqk,khd->qhd", weights, v))
            kv_off += kvl
            q_off += ql
        return torch.cat(outputs).float()

    args = (query, k_pages, v_pages, query_lens, seq_lens, block_tables, block_size, scale)
    torch.testing.assert_close(mb.ref_attn(*args).float(), independent(None), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        mb.ref_attn(*args, sliding_window=3).float(), independent(3), atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        pytest.param(
            {"variants": [], "max_model_len": 2048},
            "no longer configure anything",
            id="retired_keys",
        ),
        pytest.param(
            {"variants": ["online_softmax_compiled", "online_softmax_eager"]},
            "separate runs",
            id="mixed_compiled_and_eager",
        ),
        pytest.param({"variants": []}, "no available variants", id="no_variants"),
    ],
)
def test_main_refuses_broken_configs_before_the_card(mb, monkeypatch, tmp_path, config, expected):
    # The wheel check depends on the local torch-spyre build, not the config.
    monkeypatch.setattr(mb, "assert_extension_matches_timing", lambda timing: None)
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(sys, "argv", ["microbench", "--config", str(path)])
    with pytest.raises(SystemExit) as exc:
        mb.main()
    assert expected in str(exc.value.code)


# One process per timing mode is the script's own contract, and the module-scope
# env writes rule out an in-process run, so the card test is a subprocess like
# the probe above. run_config is the whole measured path: inputs, metadata, the
# compiled kernel, the padding/attn-path records, and the ref_attn gate.
_RUN_CONFIG_PROBE = """
import importlib.util
import json
import os
import sys

sys.argv = ["microbench", "--timing", "wall", "--threads", "8"]
spec = importlib.util.spec_from_file_location("mb", os.environ["MB_SCRIPT"])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

cfg = {
    "num_query_heads": 8,
    "num_kv_heads": 2,
    "head_size": 64,
    "block_size": 64,
    "num_blocks": 32,
    "max_num_batched_tokens": 512,
    "variants": ["online_softmax_compiled"],
    "kv_write": True,
    "warmup": 1,
    "iterations": 3,
    "device": "spyre",
}
entry = {
    "name": "mixed_decode_prefill",
    "capture_type": "mixed",
    "query_lens": [1, 32],
    "seq_lens": [64, 96],
}
limits = mod.derive_lattice([entry], cfg["max_num_batched_tokens"])
for key, value in limits.items():
    if key.startswith("SPYRE_"):
        os.environ[key] = value

records = []
with mod.spyre_vllm_config(True, cfg["block_size"], limits):
    import torch._dynamo

    # The kernel specializes per shape, as in main().
    torch._dynamo.config.accumulated_recompile_limit = 4096
    torch._dynamo.config.recompile_limit = 4096
    mod.run_config(entry, "online_softmax_compiled", cfg, records, None)

row = records[0]
keys = [
    "error", "allclose_pass", "fallback_clean", "late_compile", "ms", "attn_path",
    "padded_query_len", "num_decode_seqs", "num_outliers", "max_abs_diff", "kv_write",
]
print("MBROW" + json.dumps({k: row[k] for k in keys}))
"""


@pytest.mark.uses_subprocess
@pytest.mark.timeout(1500)
def test_run_config_measures_the_compiled_path_on_card():
    """The measured path on the card: run_config end-to-end (wall timing, which the
    default non-AIUPTI wheel requires) at a small GQA shape with the KV write and
    seeded history, gated on ref_attn."""
    if spyre_device_count() == 0:
        pytest.skip("needs a Spyre card")
    env = dict(os.environ)
    env["MB_SCRIPT"] = str(_SCRIPT)
    proc = subprocess.run(
        [sys.executable, "-c", _RUN_CONFIG_PROBE],
        capture_output=True,
        text=True,
        env=env,
        timeout=1400,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("MBROW")]
    assert lines, proc.stdout + proc.stderr
    row = json.loads(lines[-1][len("MBROW") :])

    assert row["error"] == ""
    assert row["allclose_pass"] is True
    assert row["fallback_clean"] is True
    assert row["late_compile"] is False
    assert row["ms"] > 0
    assert row["kv_write"] is True
    # One decode and one prefill request: the padding identity the lattice pins.
    assert row["num_decode_seqs"] == 1
    assert row["padded_query_len"] == 32
    assert row["attn_path"] in ("batched+per_seq", "per_seq")

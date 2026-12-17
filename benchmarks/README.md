# Benchmark catalog

This directory runs the Spyre vLLM benchmarks through the [`spyre-bench`][engine] engine: you name a
set (`smoke`, `perf-core`) instead of a command line full of filters, and each result is tied to the
stored series it belongs to.

**The YAML here is generated.** `vllm-benchmarks/benchmarks/spyre/*.yaml` is the source of truth;
`make bench-generate` turns those configs into this catalog. Edit the config, never the catalog.

## Install

```bash
uv pip install 'spyre-bench @ git+https://github.com/torch-spyre/torch-spyre@main#subdirectory=extensions/spyre-bench'

# Must print a path. It is the shared catalog of models, datasets and card counts
# that this one refers to; without it every reference dangles.
spyre-bench catalogs --path llm
```

## Run

No hardware needed:

```bash
make bench-list                  # every case and Selection, with the names the flags below take
make bench-explain CASE=<name>   # one case, every reference resolved
make bench-validate              # schemas, references, cross-resource rules
```

On a Spyre pod:

```bash
make bench-smoke                            # one short case on the small model
make bench-run BENCH_SELECTION=perf-core    # a named set
make bench-run BENCH_CASES=<name>           # one or two cases by name
make bench-collect                          # gather the result JSON for the ingest
```

| Selection | What it runs |
|---|---|
| `smoke` | one short case, one repeat, never ingested |
| `nightly-f1` | decoder suite, tier `core` and below |
| `perf-core` | every suite, tier `core` and below |
| `weekly-full` | every declared case |

## Add a benchmark

**1. Add an entry to the config for the kind of benchmark you want**, under
`vllm-benchmarks/benchmarks/spyre/`:

| File | Runs |
|---|---|
| `latency-tests.yaml` | `vllm bench latency` |
| `throughput-tests.yaml` | `vllm bench throughput` |
| `serve-tests.yaml` | `vllm bench serve` |
| `multimodal-serve-tests.yaml` | `vllm bench serve`, images and text |

**2. Give it a `test_name:` and a `tier:`** — `sanity`, `core` or `extended`. The tier is the only
field the catalog adds; the Selections above pick on it. Everything else is ordinary benchmark
config — in a file with a `defaults:` block, your entry only spells out what differs:

```yaml
- test_name: serve_granite33-8b_tp1_cics
  tier: core
  server_parameters:
    model: ibm-granite/granite-3.3-8b-instruct
    tensor-parallel-size: 1
    max-model-len: 8192
  parameters:
    dataset-path: ${SPYRE_CICS_DATASET}
```

**3. Generate the catalog from it and check it:**

```bash
make bench-generate      # writes benchmarks/<suite>/<name>.yaml, updates systems.yaml
make bench-validate
make bench-check-ids     # each case's identity vs the ingest's own derivation
```

**4. Commit the config and the generated files together.** CI runs `make bench-check-catalog`,
which fails if this directory is stale against the configs.

An entry is left out — with the reason printed, not silently — if it has no `tier:`, if its dataset
is not in the shared catalog, or if it sets `num-prompts: -1` ("replay every record"), which no
executor can express.

## What the generator derives

You do not restate any of this in the catalog:

| Derived | From |
|---|---|
| model, precision | the hub id in the config; an FP8 repo is `fp8` |
| tensor parallelism | the config's own `tensor-parallel-size` |
| suite | the endpoint — completions → `decoder`, embeddings/rerank → `pooling`, chat → `multimodal` |
| endpoint, requests, concurrency, shapes | the config's `parameters` |
| dataset | the config's `dataset-path` variable |
| identity | the test name, parsed by the ingest's own code |

## Two things to know

**Names are load-bearing.** The ingest builds a stored result's id from `test_name`: the first
`_`-separated token is the run mode, and the `tp<N>_in<N>_out<N>` tokens are hashed. Renaming a test
starts a new trend line instead of continuing the old one. `make bench-check-ids` recomputes every
id with the ingest's own parser and fails on any difference.

**Nothing here runs a benchmark.** `.github/scripts/run_vllm_benchmarks.py` is still the only
executor and `make perf-tests` still works unchanged. Every case reaches the runner through one
target, `make bench-case`, so its path is written down once (`mk/bench.mk`) rather than in twenty
files.

[engine]: https://github.com/torch-spyre/torch-spyre/tree/main/extensions/spyre-bench

# spyre-bench quickstart

How to run the vLLM benchmarks through the spyre-bench engine, and what the files here are.
Advisory: nothing here replaces `make perf-tests`, and no verdict blocks a merge.

## What this directory is

**Three files.** The benchmarks themselves are not here — they ship with the engine, in the
`llm-serving` bundle, because offline latency, offline throughput, trace replay, pooling and image
serving are the same measurements for anything that serves a model.

| File | What it holds |
|---|---|
| `project.yaml` | which bundles we adopt, the command that runs a case, the ingest identity, and one row per case |
| `selections.yaml` | the named sets a scheduled leg asks for: `smoke`, `nightly-f1`, `perf-core`, … |
| `systems.yaml` | the 21 Systems: a model, its precision, its card count |
| `tools/check_identity_ids.py` | checks every case's stored id against the ingest's own derivation, and the dataset digests against the fetch registry |
| `tools/report.py` | renders one HTML comparison of several legs of results |

`vllm-benchmarks/` stays the single source of truth for **how** to run one benchmark — server flags,
health timeout, dataset path, prompt counts — and `.github/scripts/run_vllm_benchmarks.py` stays the
only executor. Every case calls straight back into it through `make bench-case`.

## Install

```bash
uv pip install 'spyre-bench[ingest] @ git+https://github.com/torch-spyre/torch-spyre@main#subdirectory=extensions/spyre-bench'
```

The traces, models and card-count Environments the catalog refers to ship inside the engine
(`spyre-bench catalogs --path llm`), so a plain `make bench-validate` resolves with no arguments.

## Try it

No device needed:

```bash
make bench-validate                       # is the catalog valid?
make bench-list                           # all 56 cases, with their stored ids
make bench-explain CASE=latency_granite8b_tp1_in64_out64
make bench-check-ids                      # do our ids match what the ingest writes?
```

Needs devices:

```bash
make bench-smoke                          # one short case on the small model
make bench-run BENCH_SELECTION=nightly-f1 BENCH_PURPOSE=nightly \
               BENCH_SUBJECT_ID=<build uuid> BENCH_INGEST=1
make bench-collect                        # gather the ingest input of the cases that ran ok
make bench-verdict                        # what the store decided
```

## Nightly and weekly

A `Selection` is a named set of cases; that is the whole difference between the two runs. Nothing
here says "nightly" — a CI schedule decides when, and `BENCH_PURPOSE` records who asked so a
scheduled run can be told from an ad-hoc one.

| Selection | Cases | Used for |
|---|---|---|
| `smoke` | 1 | a fast signal that needs no long compile |
| `nightly-f1` | 19 | **nightly** — case for case, the perf set spyre-frameworks runs |
| `perf-core` | 8 | the default perf set across every suite |
| `weekly-full` | 31 | **weekly** — up to tier `extended`: quantized, MoE, pooling, image |
| `parity-serving` | 28 | **on-demand** — the long-context TP4 serving comparisons |
| `rag-sweep` | 3 | **on-demand** — the RAG case at concurrency 4, 5 and 8 |

```bash
make bench-plan BENCH_SELECTION=nightly-f1  BENCH_PURPOSE=nightly   # what tonight would run
make bench-plan BENCH_SELECTION=weekly-full BENCH_PURPOSE=weekly    # what the weekend would run
```

## Adding a case

You almost never add a file. A case is one row in `project.yaml`, under the slot of the shape it
measures:

```yaml
      slots:
        decoder_latency:
          - {name: latency_granite41-8b_tp4_in1024_out1024, system: granite-4.1-8b-tp4,
             tier: core, environment: spyre-4card, est_hours: 0.25,
             input_len: 1024, output_len: 1024}
```

| Slot | Shape it fills |
|---|---|
| `decoder_latency` | one batch end to end |
| `decoder_throughput` | an offline batch |
| `decoder_serve_cics`, `_aiops`, `_db2`, `_ims`, `_tls`, `_all_sequences` | replay of that trace against a server |
| `pooling_serve` | embedding or reranker requests |
| `multimodal_serve`, `multimodal_serve_vision` | image-and-text requests |

Then:

1. the row's `name` must equal a `test_name` in `vllm-benchmarks/`, or `bench-check-ids` fails — a
   case with no config behind it could never run;
2. the row's `system` must name a System in `systems.yaml`; its `tp` becomes the stored
   `tensor_parallel`, so the card count is written once;
3. `make bench-validate && make bench-check-ids`.

A genuinely new **shape** — a different `run_mode`, or new ingest discriminators — is a change to the
engine's bundle, not to this repo. `spyre-bench suites --path llm-serving` shows what exists.

## What is stored, and what is not

`benchmark_id` is derived from what a case asks: the component, the test name, and the five
discriminators the ingest hashes (`record_type`, `run_mode`, `tensor_parallel`, `input_len`,
`output_len`). It does not depend on where a definition lives, which is why moving these definitions
into the engine left every id untouched.

Changing a row's `name`, its System's `tp`, or its lengths is therefore a **new benchmark with a new
history**. Changing its tier, its command or its environment is not.

## When something fails

| Message | Fix |
|---|---|
| `no Model of that name` | the engine is too old to ship `catalogs`; reinstall it (see Install) |
| `is not a case` in a Selection | a Selection names a case no slot row produces; check the row's `name` |
| `has no catalog case` from `bench-check-ids` | a `vllm-benchmarks/` config nothing schedules; add a row or ignore the notice |
| `definition derives X, the ingest writes Y` | a row's lengths or its System's `tp` disagree with the config |
| `DIGEST` from `bench-check-ids` | a trace was re-recorded on one side only; re-pin it in both the Asset and `.github/cache_config/artifactory_datasets.yaml` |

## Next

- the engine, its bundles and the other kinds: `spyre-bench`'s own
  [QUICKSTART](https://github.com/torch-spyre/torch-spyre/blob/main/extensions/spyre-bench/QUICKSTART.md)
- how a result is read, and what a verdict means: the engine's `docs/user/`

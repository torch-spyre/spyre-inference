# Spyre vLLM benchmarks

Benchmark configs for the CI perf run (`integration-tests.yaml` with `test_type=perf`) and for local runs on
Spyre hardware. Each config file under `benchmarks/spyre/` is either a YAML list
of test entries or a `defaults` mapping plus a `tests` list, where each test
entry is merged over `defaults` so it only spells out what differs; one entry
per `(model, shape)`:

- `latency-tests.yaml` → `vllm bench latency`
- `throughput-tests.yaml` → `vllm bench throughput`
- `serve-tests.yaml` → `vllm bench serve` (starts a server, waits for health,
  then benchmarks against it)

A `make perf-tests` run reads only the three files above (or their `-<BENCH_SUITE>` variants) plus `multimodal-serve-tests.yaml`, so what a schedule picks up is exactly what they list. The subdirectories — `serve_tests/`, `serve-tests/`, `ppc64le_tests/` — hold entries that are run by name: a caller naming `--tests` (`make bench-case CASE=...`, which is how a `benchmarks/` catalog case runs) is the only one that reaches them, and a name is taken from the first file that defines it.

`latency-tests-dev.yaml`, `throughput-tests-dev.yaml` and `serve-tests-dev.yaml` are not run in CI. The offline ones run the offline benchmarks at the serve context lengths, and the serve one holds every `serve-tests.yaml` entry plus a 32k entry per model replaying the `all_sequences` trace. Each takes hours per model, so run them on your own pod with `make perf-tests BENCH_SUITE=dev`. `SPYRE_DEVICES` / `AIU_WORLD_SIZE` are derived from each entry's tensor-parallel size rather than spelled out per test.

Serve entries replay a recorded agentic trace: real router prompts, each request keeping the output length it actually produced, in recorded order. A trace rather than a fixed prompt shape is what makes prefill chunking, prefix reuse, and KV-block pressure visible. A serve entry's trailing suffix names the trace it replays.

Each serve entry's suffix names the `SPYRE_*_DATASET` variable its trace comes from; `.github/scripts/fetch_bench_datasets.py` is the registry of variables, paths and digests. By default `make perf-tests` resolves them from the cache under `SPYRE_BENCH_DATA_DIR`, fetching missing or corrupt copies (multi-file datasets, like the vision jsonl plus its images, arrive as a versioned archive that is extracted in the cache); an operator-set variable pointing at an existing file wins. `FETCH_BENCH_DATA=0` skips the fetch. A selected entry whose resolved file is absent fails the run.

The dev latency and throughput configs cannot replay those traces — `vllm bench latency` takes no dataset at all, and `vllm bench throughput` rejects the `custom` dataset the traces load through. They instead split each `max-model-len` evenly between prompt and output: `in2048_out2048` at 4k and `in4096_out4096` at 8k. Each model also runs `in1024_out1024` at 2k, which has no serve counterpart. `in<N>_out<N>` is part of the benchmark identity downstream, so changing a shape starts a new trend line rather than bending the old one. The `*_smoke` entries are the exception: a short shape on a small model, as a fast signal that needs no long compile.

## Running locally

Benchmarks run through the `perf-tests` Make target. Three optional filters,
which combine — a test runs only if it passes all of them:

- `MODELS` — comma-separated model names (matched case-insensitively). Empty =
  all models.
- `TPS` — comma-separated tensor-parallel sizes, e.g. `TPS=1,4`. Empty = all
  sizes.
- `BENCH_TYPES` — comma-separated subset of `latency,throughput,serve`. Empty =
  all types.

```bash
# Everything (all models, all bench types)
make perf-tests RESULTS_DIR=benchmark-results

# Just the serve benchmark for one model, at tensor-parallel 4
make perf-tests RESULTS_DIR=benchmark-results \
  MODELS=ibm-granite/granite-3.3-8b-instruct \
  TPS=4 \
  BENCH_TYPES=serve

# The long-context dev configs for one model
make perf-tests RESULTS_DIR=benchmark-results BENCH_SUITE=dev \
  MODELS=ibm-granite/granite-3.3-8b-instruct
```

# Spyre attention micro-benchmark

`spyre_attn_microbench.py` measures the Spyre paged-attention kernel with the torch
profiler. Spyre has no CUDA-graph equivalent for excluding host overhead, so device
time attributed to a `record_function` span is the signal for that harness.
`--timing wall` switches to synchronized wall latency per forward —
`perf_counter_ns` between two `torch.spyre.synchronize()` fences — which puts
dispatch and host work inside the number and needs no profiler build.

> **Notation:** `bs=64` / `bs=128` mean **`block_size`**, not batch size.

## Jagged latency comparison

`jagged_attn_latency.py` compares the real head-major backend with jagged attention
using resident Q/KV and metadata. It times backend dispatch, output stores/copies
and synchronization. It excludes compilation, metadata construction/transfers,
Q staging, KV insertion and the surrounding model. Use an idle card and a
profiler-free torch-spyre build; the harness rejects extensions linked to libaiupti.

```bash
SPYRE_DEVICES=0 SPYRE_NUM_CPUS=8 SPYRE_BACKEND_LOOP_UNROLL=0 \
uv run --no-sync python scripts/microbench/jagged_attn_latency.py \
    --contexts 1024 2048 4096 8192 16384 32768 --warmup 3 --samples 15 \
    --output microbench_results/jagged-attention.json
```

The default geometry is H32/KV8/D128, 128-token pages and a 512-token scheduler
budget. The two paths use identical Q/KV, shuffled physical pages and alternating
sample order. `L` denotes the maximum total sequence length, including new tokens:

| Scenario | Query lengths | KV sequence lengths |
| --- | --- | --- |
| `decode1` | `[1]` | `[L]` |
| `decode4` | `[1,1,1,1]` | `[L, 7L/8-13, 3L/4+7, 5L/8+17]` |
| `prefill512` | `[512]` | `[L]` |
| `ragged_prefill` | `[9,65,33]` | `[L, 3L/4+17, L/2+33]` |
| `multi_token` | `[2,3,8]` | `[L, 3L/4+17, L/2+33]` |
| `mixed512` | `[1,511]` | `[L, 3L/4+17]` |
| `jagged69` | `[1,65,3]` | `[L, 3L/4+17, L/2+33]` |

`--jagged-schedule serving` is the default. It uses the integrated mixed-width
schedule for prefill/mixed/multi-token queries, 64 parallel short-query entries
and shared output staging. Pure `decode1`/`decode4` scenarios use the existing
grouped/batched decode path in both legs; they are regression controls for the
experimental flag, not measurements of a new decode kernel. Compare matching
output-buffer modes: `--output-buffer model` uses model-sized outputs for pure
decode, while the default uses paired staging. Pre-staged prefill/mixed calls
require paired staging and cannot use a separate model-sized output.

The experimental schedules are `flat`, `nested`, `page_parallel`, `split` and
`mixed`. They permit common query widths, alternative parallel-entry budgets and
two-kernel decode. `--split-pages-per-partition` controls partial-state size;
`--mixed-decode-schedule split` also uses it for the short-query group of a mixed
batch. `--help` lists supported values. These overrides do not change serving.

Every result is checked against independent float32 attention before and after
timing, with `atol=0.002`, `rtol=0.02` and relative L2 at most 2%. At most five
outliers may use twice the elementwise tolerances; counts are reported.
`--reference-device-values` computes the reference from device-roundtripped
inputs. Failed checks receive no latency result, and any new graph during timing
invalidates the samples. JSON retains raw samples, correctness results, sample
spread, preparation time, compiler counts, source hashes and environment.

## Complete model step replay

`jagged_model_step_latency.py` loads a model through vLLM and measures prepared
CPU inputs through CPU logits: common metadata, slot publication, transfers, KV
writes, transformer layers and the LM head. Scheduler work, tokenization,
sampling and history construction are excluded.

The harness runs offline using your Hugging Face cache. Set `HF_HOME` if your
cached weights are outside the default location.

```bash
SPYRE_DEVICES=0 SPYRE_NUM_CPUS=8 SPYRE_BACKEND_LOOP_UNROLL=0 \
uv run --no-sync python scripts/microbench/jagged_model_step_latency.py \
    --model ibm-ai-platform/micro-g3.3-8b-instruct-1b --backend baseline \
    --prefill-history --contexts 1024 32768 --warmup 3 --samples 15 \
    --output microbench_results/model-baseline.json
```

After the process exits, repeat with `--backend jagged` and a different output
file on the same card. Use the same ordered cases. `--prefill-history` fills KV
with model-prefilled repeated text; its preparation is reported separately.
Without it, caches start at zero. Both modes retain preceding cases' replay
writes. This measures controlled model steps, not server or whole-generation
latency. `--generation-only --generation-smoke` exercises the normal generation
path separately.

Saved logits, token IDs and positions allow numerical comparisons. Fresh compiler
plans and independently built history can change DL16 results even within one
backend, so cross-backend logits alone do not isolate attention error. The
[architecture note](../../docs/architecture/jagged-attention.md#validation-and-remaining-limits)
records the current numerical limitations. Use common compiled model math and
history for attribution and independent references for accuracy.

## Run

```bash
SPYRE_ATTN_PROFILING=1 .venv/bin/python3 scripts/microbench/spyre_attn_microbench.py \
    --config scripts/microbench/configs/granite33_8b_e2e_ref.json
```

Reports device time for the whole emulated attention layer. `--span` narrows that
to one scope; see below.

### Wall-clock timing

```bash
.venv/bin/python3 scripts/microbench/spyre_attn_microbench.py --timing wall \
    --config scripts/microbench/configs/granite33_8b_bs128_decode.json
```

`ms`/`min_ms`/`max_ms` become synchronized wall latency per forward; the
profiler-only columns (`device_time_memory_us`, `memory_share_pct`,
`kernels_attributed`) are empty and the kernel-attribution check is skipped.
`--threads` defaults to 1 under profiler (device time is thread-insensitive, so
fewer threads means less host jitter) and 8 under wall, where host work is inside
the measured interval; the applied value is recorded in the `threads` column.

`granite33_8b_e2e_ref.json` reproduces the shapes of one specific end-to-end run,
as a reference point for checking the harness against it. It declares the shapes
that run's kernels actually got, not the request lengths it was given: its KV buckets,
pinned to 2048 (a setting since removed with the KV ladder), made every step a 16-page
kernel, so its four prefill chunks — kv 512/1024/1536/1984, query 512/512/512/448 —
were all the one `q=512, kv=2048` shape, and appear here as a single capture. Rerun
today, each chunk walks its own page count. The run it mirrors:

```bash
LAYOUT_SOLVER=greedy SPYRE_NUM_CPUS=8 \
uv run --no-sync vllm bench latency \
    --model ibm-granite/granite-3.3-8b-instruct \
    --input-len 1984 --output-len 64 --batch-size 4 \
    --num-iters-warmup 2 --num-iters 1 --max-model-len 2048 \
    --profile --profiler-config.profiler=torch \
    --profiler-config.torch_profiler_dir=<dir> \
    --profiler-config.torch_profiler_use_gzip=false \
    --profiler-config.torch_profiler_record_shapes=true
```

Add `SPYRE_ATTN_PROFILING=1` to label the `spyre_attn::*` spans in that trace;
the batched decode path depends on compilation, bucket coverage and allocated KV-cache
pages.

### Which scope to measure

```bash
--span layer              # default: KV write + attention, the whole emulated layer
--span forward            # SpyreAttentionImpl.forward
--span online_softmax     # _online_softmax_attention
--span reshape_and_cache  # the KV write alone; needs --kv-write
```

`layer` and `reshape_and_cache` are emitted by this harness. `forward` and
`online_softmax` come from `spyre_attn` itself.

`layer` is the default because it is the only span that closes after a device
synchronisation, so it provably contains every kernel's start. The leaf spans can
drop a kernel and under-report; see Attribution. Use them to apportion cost within
a layer, once `layer` has told you the total.

## What the harness emulates

Production replaces `Attention.forward` with `attn_layer._spyre_attention_forward`,
which per layer:

1. scatters K/V into the cache (`do_kv_cache_update`),
2. stages the query into the impl's constant-shaped buffer,
3. calls the attention op on those buffers,
4. copies the result back.

Steps 1, 2 and 4 are traced into the *block* graph, so only step 3 sits inside
`spyre_attn::forward`. The harness runs the same four steps in the same order and
stages the query itself, which keeps that split: passing a non-staging query would
make `pre_staged` False and move the staging copies inside the measured span.

Step 1 only runs under `--kv-write`. Without it, `reshape_and_cache` and `layer`
have no KV write to measure — `forward` has not performed the KV write since it
moved to `attn_layer`.

### The KV write has no production counterpart

Inductor fuses the KV write into the block graph's RMSNorm + QKV-projection +
RoPE kernel, so production has no standalone reshape_and_cache kernel. What
`--kv-write --span reshape_and_cache` reports is the cost of that `index_copy`
pair *in isolation*; it cannot be subtracted from, or compared against, the fused
kernel. Treat it as a bound, not as production's KV-write cost.

## Shapes are exact

A config declares `(query_lens, seq_lens)` and the kernel runs those lengths. The
bucket lattice is not a second knob: `derive_lattice` builds it from the shape list
so that every declared query length and batch size is its own bucket and the real
`SpyreAttentionMetadataBuilder`'s round-up is the identity. Page counts have no
buckets: each sequence walks its own, rounded only onto the page range (up to two
pages, and for a prefill to a multiple of 8). `max_model_len` and
`max_num_seqs` are the tops of those ladders, so they are derived too.
`max_num_batched_tokens` comes from `--max-num-batched-tokens` instead (default 512,
the platform's default prefill bucket): `staging_rows` is it plus one, and those
buffers are the kernel's query and output arguments, so deriving it from a
decode-only shape list would narrow the gather the kernel runs.
A config that sets any of the three, or the old `attn_*_buckets` keys, is rejected.

Query padding has not gone away — it is now something you ask for. The kernel
specialises on `padded_query_len`, so **to measure what a deployment's coarser query
buckets do to a length, declare the padded length**: a `q=300` chunk under the default
512 step is a `q=512` kernel, so declare `q=512`. The mask differs (fewer valid
positions) but the shape, and so the cost, is the one production runs.

Either way the realized shape is recorded per row, read back from the built metadata
rather than assumed: `num_kv_blocks_iterated` and `padded_query_len` are what the
kernel got, and a disagreement with the declared shape sets `error` instead of
quietly retitling the measurement.

`block_size` reaches `cache_config`, which the builder asserts its `kv_cache_spec`
against, so a `block_sizes` sweep runs one config context per block size. The
lattice itself is in tokens and sequences, so it is shared across that sweep —
which it has to be, since `spyre_inference.envs` caches on first read.

### Prefill is always chunked

Unless the user passes `--max-num-batched-tokens`, `apply_config_platform_defaults`
caps it at 512 for compiled decoder models (the largest default `compile_sizes`
bucket), so a longer query is unschedulable at **any** `max_model_len`: production
chunks its prefills. A prefill capture is therefore `query_len <= 512` against a
growing `seq_len`, not `query_len == seq_len`; to measure a deployment that passes a
larger budget, give the microbench the same `--max-num-batched-tokens`. The budget is
checked against the declared batch, since the
derived limits come from the shapes and so can never rule one out; a batch over it
is reported as a row with `error` set rather than an assertion mid-sweep.

### Batched decode

Every decode row runs the batched decode kernel, whichever variant is measured; the
`batched_decode_compiled` variant additionally flags a run where it did not. Even one
decode sequence uses it, provided the build is compiled, the sequence/blocks bucket
pair resolves, and the padded sequence count times blocks per chunk is strictly less
than the allocated KV-cache page count.

The batch axis is bucketed like the other two — one bucket per captured batch size,
so each of `granite33_8b_batched_decode.json`'s 4/8/16/32 captures dispatches to its
own kernel. `num_blocks` has to hold every sequence's pages at the largest of them.

When the gate declines, the impl silently falls back to the per-seq loop. The
`attn_path` column records which path actually ran, and a declined gate sets
`error`, so a per-seq measurement cannot be read as a batched one.

## Prerequisite: AIUPTI

Device events only appear if torch-spyre was built with `USE_SPYRE_PROFILER=1`
(`pyproject.toml` sets `"0"` by default). Verify:

```bash
ldd .venv/lib/python3.12/site-packages/torch_spyre/_C.so | grep libaiupti
```

`--timing wall` needs the opposite build: the AIUPTI instrumentation would land
inside the measured interval and inflate it. The runner checks the wheel with
`ldd` and refuses the mismatched build in either direction.

The runner's startup guard aborts when the probe profile has no device events
rather than reporting plausible-looking zeros.

## Input modes

Both lower onto the same `(query_lens, seq_lens)` path.

**Request list** — explicit per-request lengths:

```json
"capture_batches": [
  {"name": "prefill_chunk", "query_lens": [512], "seq_lens": [1024]},
  {"name": "decode_4seq", "query_lens_rle": [[1, 4]], "seq_lens_rle": [[2048, 4]]}
]
```

`query_lens_rle` / `seq_lens_rle` are the same two fields run-length encoded, for
batches too wide to spell out: each `[value, count]` pair expands to `count`
repeats of `value`, so `"seq_lens_rle": [[2048, 32]]` is 32 sequences of 2048.
Give one form or the other, not both.

**Cartesian grid** — `batch_size × sequence_length × decode_share × prompt_pattern`:

```json
"grid": {
  "batch_sizes": [1, 4],
  "sequence_lengths": [512, 2048],
  "decode_shares": [0.0, 0.5, 1.0],
  "partial_prefill_share": 0.0,
  "prompt_patterns": [[1.0], [1.0, 0.6, 0.3]]
}
```

`block_sizes: [64, 128]` sweeps block size as an extra axis.

## Output

Tab-separated, written after every measurement (a crash keeps what completed) plus
a `_final.csv`.

`ms`/`min_ms`/`max_ms` are **device time, not wall clock** (under `--timing wall`,
synchronized wall latency per forward) — median/min/max over `--iterations` separate
profiled windows, so they are not comparable to GPU wall-clock numbers. Spyre-specific columns: `device_time_memory_us` and
`memory_share_pct` (memcpy/memset/restickify/d2d-copy share), `cpu_time_ms`,
`fallback_clean`, `num_outliers`, `span`, `kv_write`,
`attn_path`, `num_decode_seqs`, `padded_num_seqs`, `decode_uniformity`,
`blocks_per_chunk`, `kernels_attributed`, `kernels_expected`, `late_compile`,
`num_kv_blocks_iterated`, `padded_query_len`.

One forward per profile window: the AIUPTI backend has a fixed pool of trace
buffers (`docs/user_guide/kineto_profiling.md` §4.5) and stops capturing once
full, so a single long window truncates the timeline. An end-to-end
`vllm bench latency --profile` run hits this and logs
`Exceeded max AIU buffer count`; its device timeline is truncated, which is the
reason this harness exists.

Normalize by `num_kv_blocks_iterated` before concluding anything about scaling —
raw µs can suggest a knee that vanishes once divided by pages iterated. It is the
count the kernel iterated, not one derived from `max_seq_len`, so it stays right
when a row is padded.

## Device memory

The KV cache is `num_blocks * block_size * num_kv_heads * head_size * 2 B` per
tensor, so holding `num_blocks` fixed while doubling `block_size` doubles the
footprint and allocations can fail with `RAS::FLEXALLOCATOR::OutOfMemory`. Device
memory is not fully returned between configs despite the runner's `gc.collect()`,
so it accumulates across a sweep; affected rows get
`error` set and empty `ms`.

- Pin `num_blocks` constant across runs you intend to compare.
- Block tables are as wide as vLLM's, i.e. `max_model_len / block_size`, not as
  wide as the shape needs: the builder pads each sequence's block count onto a
  bucket and the kernel gathers every padded page. So `num_blocks` has to cover
  `num_reqs * ceil(max_model_len / block_size)`. Shapes that do not fit are
  skipped with the required value in the `error` column.
- Order decode captures before prefill (or run them separately) to avoid the
  fragmentation cascade.
- A failed allocation strands memory for the rest of the process and degrades
  later rows' timings, so re-run affected shapes in a fresh process.

## Attribution

Two Kineto limitations, both confirmed on hardware, force interval-overlap
attribution:

1. Device time is not propagated to `record_function` parents — every span reports
   `self_device_time_total == 0.0`.
2. AIUPTI populates no correlation ids, so there is no CPU↔device linkage.

Each kernel is therefore attributed to the innermost span containing the kernel's
**start** timestamp. Start-based rather than containment-based because dispatch is
async: a kernel can start inside a span and end after it closes.

### Start-based attribution is fragile at the closing edge

The device queue lags the CPU by roughly one kernel, so the **last** kernel of a
multi-sequence loop starts within a few µs of the enclosing span closing — inside
or outside it depending on the run. A dropped kernel silently divides the reported
time, which is why a batch of *n* sequences could read as the cost of *n-1*.

Two mitigations:

- The `layer` span closes after a device synchronisation, so every kernel has
  started by then. Its total is exact; the leaf spans are not. Hence the default.
- `kernels_attributed` vs `kernels_expected` is checked on every row, and a
  mismatch sets `error`. A short attribution is visible rather than silent.

`forward` and `layer` enclose the leaf spans, so they credit every kernel starting
inside their window rather than using the innermost-span rule.

## Correctness gate

Every configuration is checked against a CPU reference before timing, with the
same semantics as `tests/attention/test_spyre_attn.py`: relative tolerance
`atol + rtol*|expected|` (0.3/0.2) and up to `max_outliers` (default 5) fp16
stragglers. `allclose_pass` and `max_abs_diff` are CSV columns, so a
fast-but-wrong config is visible rather than silently plotted as a win. Failures
do not stop the sweep unless `--stop-on-failure`.

`fallback_clean` records whether a `FallbackWarning` fired — torch-spyre silently
routes unsupported ops to CPU, which would otherwise be counted as a Spyre result.

`late_compile` records whether Dynamo's graph counter moved during the measured
windows, i.e. whether an Inductor compile landed inside a measurement.

## Notes

- `block_size` 128 is what you get in practice: `platform.py` sets it whenever the user
  does not pass one; a user-supplied value is rounded up to a multiple of 64, then the
  result must be a power of two.
- Compiled and eager variants need separate runs: the compilation mode is fixed per
  process.
- The kernel specializes per `(num_blocks, aligned_max_query_len)`, so a sweep
  legitimately triggers many recompiles; the dynamo recompile limit is raised to
  4096. Warmup runs before the profiled windows so no compile lands inside a
  measured window.

## Gemma 4 MoE decode micro-benchmark

`gemma4_decode_moe_microbench.py` compiles the production `_gathered_tokens` path
with Gemma 4 26B A4B expert dimensions (128 experts, hidden 2816, intermediate 704,
top-k 8). By default it sweeps batch sizes 1, 2, 4, 8, 16, and 32. It compares
each result against a dense CPU reference and aborts on `FallbackWarning` or when
the AIUPTI profile has no Spyre device events.

```bash
SPYRE_NUM_CPUS=8 uv run --no-sync python scripts/microbench/gemma4_decode_moe_microbench.py \
    --output /tmp/gemma4-decode-moe.json
```

Gate, up, and down are each stored once. Decode reads `C` expert-major hidden slices of each
through reinterpret views, where `C` is derived from the expert top-k, core count and stick
alignment; `SPYRE_MOE_CHUNKS` can override the selection. See
[MoE expert weights](../../docs/architecture/index.md#moe-expert-weights).

`latency_ms` is synchronized wall latency without an active Kineto profile.
`profiled_cpu_span_ms` and device-event samples are collected separately.
`profiled_device_events` keeps every profiled device event name and duration;
`compute_device_event_sum_ms` excludes event names containing `memcpy` or `memset`,
which are reported separately as `memcpy_memset_event_sum_ms`. Device-event sums are
not critical-path wall time. The profiler-enabled torch-spyre build is required for
device events. Compilation and warmup are outside timed samples, and results are
written after every batch size when `--output` is supplied.

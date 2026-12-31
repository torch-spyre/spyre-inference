# Configuration

## Plugin Setup

To load the plugin, set the `VLLM_PLUGINS` environment variable before running vLLM:

```bash
export VLLM_PLUGINS=spyre_inference
```

`spyre_inference` names both the platform plugin and the general plugin: the first
activates the platform, and the second registers the OOT custom ops and the Spyre
model adaptations, including the Spyre Transformers backend (used for Llama, Qwen2 and
the other architectures vLLM runs on its Transformers backend by default, and for
`model_impl="transformers"`).

## Usage

You can then use vLLM as usual:

```python
from vllm import LLM

llm = LLM(
    model="ibm-ai-platform/micro-g3.3-8b-instruct-1b",
    max_model_len=128,
    max_num_seqs=2,
)
```

See the [Examples](../examples/offline_inference/torch_spyre_inference.md) page for more usage patterns.

## Gemma-4: text-only use of a vision checkpoint

Every Gemma-4 repository carries a `vision_config`, so `google/gemma-4-31B`,
`google/gemma-4-26B-A4B`, `google/gemma-4-E2B` and `google/gemma-4-E4B` load as
`Gemma4ForConditionalGeneration` and build a vision tower — weights to load and graphs to
warm up that a text-only workload never runs.

To use one of those repositories for text only, pass vLLM's `--language-model-only`
(`language_model_only=True` offline). It sets every modality limit to 0, so the tower is
neither built nor warmed up:

```python
llm = LLM(
    model="google/gemma-4-26B-A4B",
    language_model_only=True,
    tensor_parallel_size=2,
)
```

The tensor-parallel and compile e2e tests instead pin the decoder architecture,
`hf_overrides={"architectures": ["Gemma4ForCausalLM"]}`, which loads the decoder alone
without the multimodal wrapper. A repository with no vision tower gets that override by
default.

## Gemma-4: per-request image sizes

The vision tower is compiled per token budget at warmup, for the image size the engine runs
at: `max_soft_tokens` from `--mm-processor-kwargs`, default 280. A request can ask for a
larger size (560 or 1120) in its own `mm_processor_kwargs`: offline through `LLM.chat` or
`LLM.generate`, and online only when the server runs with `--trust-request-mm-kwargs`.

By default one budget is compiled, the largest image's (`[320]` at 280), and smaller images pad
up to it. `encoder_cudagraph_token_budgets` replaces that list, so more budgets trade warmup time
for less padding when serving. Square images come out at 256 tokens (about a quarter of photos);
to give them their own budget, at one more encoder compile at warmup:

```bash
vllm serve google/gemma-4-26B-A4B-it \
  -cc '{"encoder_cudagraph_token_budgets": [256, 280]}'
```

Each larger size needs its own budget, compiled at warmup, so they are opt-in through
`encoder_cudagraph_token_budgets`. To serve requests up to 1120:

```bash
vllm serve google/gemma-4-26B-A4B-it --tensor-parallel-size 4 \
  --trust-request-mm-kwargs \
  -cc '{"encoder_cudagraph_token_budgets": [280, 576, 1152]}'
```

The list replaces the default, one budget for the largest image (`[320]` at 280), so keep that
in it: 280 covers the engine's own 280, 576 covers 560 and 1152 covers 1120. A request asking
for a smaller size (70 or 140) pads up to 320, for most images about 5x (70) or 2.5x (140) the
encoder work, unless 64 and 128 are listed too. Each budget is rounded up to a whole patch group.
An image larger than the largest entry, as listed, is rejected with a 400 (`VLLMValidationError`
offline) rather than compiled mid-request, and the encoder cache is raised to hold one at that
size. An entry above `max_num_batched_tokens` (512 unless `--max-num-batched-tokens` sets it)
needs chunked MM input, so `--disable-chunked-mm-input` with it fails at startup.
Raising the engine-wide `--mm-processor-kwargs '{"max_soft_tokens": 560}'` instead makes
every image that size.

Spyre ignores `encoder_cudagraph_max_token_budget`: the default budgets run up to the largest
image with no cap, because a batch past the largest budget would compile mid-request. To bound
the budgets, list them in `encoder_cudagraph_token_budgets`.

## Ministral-3: image budgets

The vision tower compiles two budgets by default, `[2048, 3040]` at 1540 px, and each image
pads up to the next one, so images under 2048 tokens pad up to 2048: a 256-token image then
runs the whole tower at 8x its patches, and attention costs grow faster than that. To serve
small images, list smaller budgets:

```bash
vllm serve mistralai/Ministral-3-14B-Instruct-2512 --tensor-parallel-size 4 \
  -cc '{"encoder_cudagraph_token_budgets": [256, 512, 1024, 2048, 3040]}'
```

The list must reach the largest image (3040 at 1540 px), or startup fails rather than compile
mid-request.

## Default batch size

An unset `--max-num-seqs` is vLLM's own default capped at 32, which gives 32 for every entry
point (`LLM`, `vllm serve`, `LLMEngine.from_engine_args`). `--performance-mode throughput`
does not double it. A pooling model instead defaults to the sequences at `--max-model-len`
that its body holds, at least 4.

The cap keeps decode on the shared-slot kernels described below, which run every batch of up
to 32 sequences (64 for most layer groups) in one kernel. Larger batches run per-bucket
kernels that are far slower per step: granite-4.2-8b at TP1 ran its decode steps about ten
times slower above 64 running sequences than at 38. Pass a larger `--max-num-seqs` only after
measuring it on your model.

## Decoder compile buckets

The body pads the packed token count to the next `compile_sizes` bucket, and warmup
dummies every bucket. The lm_head sits outside every body graph and compiles its own, so
it needs the same treatment: it projects one row per *sampled* request, a width that
would otherwise take every value in `1..--max-num-seqs` as requests finish. Those rows
pad onto *row buckets*: the `compile_sizes` buckets capped at `--max-num-seqs` times one
plus the number of speculative tokens, for example `{1, 2, 4, 8}` at `--max-num-seqs 8`.
Warmup projects each width, so no shape reaches the lm_head uncompiled. Pad rows are dropped before sampling.

The sampled rows are gathered on Spyre, so only the logits are copied to the host.
Warmup compiles that gather, and the lm_head on its output, for every row bucket at
every body bucket it fits in. The lm_head then sees a different device layout than the
host path gives it, so logits can differ at fp16 rounding level. The host gather is used without
buckets (`--enforce-eager` or an empty `compile_sizes`), for prompt-logprob rows, for
auxiliary hidden-state outputs, and in the V2 model runner.

## Encoder / pooling compile buckets

Spyre compile is on by default (`STOCK_TORCH_COMPILE`, `dynamic=False`). Pass
`--enforce-eager` to disable it.

Everything derives from one number, `R` — the token budget. It is
`--max-num-batched-tokens`, capped at 2048 (the measured throughput argmax across
pooling models), floored at `--max-model-len` rounded up to a power-of-two multiple of
64, and capped again at what `--max-num-seqs` sequences of that length could carry, then
floored to a whole multiple of it so that every length divides `R`. `--max-num-seqs` is
then lowered to `R / 64` if it was higher, since no batch wider than that fits.

- **Body** (Linear / LN): one shape, `R` rows. Every pooling step pads to it.
  Fixing it is what keeps the attention kernels keyed on sequence shapes alone.
- **Lengths**: powers of two from 64 (one Spyre stick) up to `--max-model-len`, rounded
  up to a power-of-two multiple of 64. Every length is then `64 * 2^k`, so each divides
  `R` and each rectangle covers the body exactly. `SPYRE_ATTN_QUERY_BUCKETS` overrides the
  ladder, rounded the same way.
- **Attention, rectangular path**: for each length `L`, one rectangle `B = R / L`. The
  runner pads every sequence to `L` and the batch to `B`, so Q/K/V *are* the grid:
  one reshape, one `F.scaled_dot_product_attention`, one store, no data movement
  inside the layer. Taken whenever `num_seqs <= B`.
- **Attention, ragged path**: for a batch too wide for any rectangle, Q/K/V stay
  packed and requests are split into *groups* — the requests sharing one padded
  length. Each group is one fused gather/attend/scatter keyed on `(group width,
  extent)`, so a ragged step makes one kernel call per group rather than per
  request. Widths are powers of two up to `B`; a wider group is chunked into
  descending powers of two.

With `--max-model-len 512 --max-num-seqs 32 --max-num-batched-tokens 2048` that is
23 shapes: one body, four rectangles (`(64,32) (128,16) (256,8) (512,4)`, each
exactly 2048 rows), and 18 group pairs. At `--max-num-seqs 4` the group family is
empty — no batch that narrow can miss the rectangular path — leaving five shapes.
Those counts assume the rectangular path is opaque; traced into the block graph (see
below), each rectangle is a block graph of its own rather than an attention kernel.

The choice is made once per step from the step's metadata, before the forward, and the
runner counts it in `spyre_encoder_stats` (`rect_steps` / `ragged_steps`). The
ragged path always runs behind the opaque attention op. When compiled and the head size
fills whole 64-element sticks, the rectangular path is traced into the block graph
instead, so each rectangle is its own block graph. In eager mode both paths stay
opaque, with no block graph; a compiled, unpadded sub-stick head size also keeps
both paths opaque, sharing one block graph. Pooling models such as granite-30m
pad their native 32-wide heads to 64 before construction.

Compiled pooling warmup runs one dummy at the body shape. With the rectangular path
opaque, the first attention call in it traces every declared rectangle and group pair,
against that call's own tensors (a Spyre tensor's device layout is part of its cache
key). With it traced in, warmup adds one dummy per rectangle, plus one forced onto the
ragged path (when any group is reachable) that traces the group pairs. A multimodal
pooling model (CLIP) also warms its embeddings-to-grid gather once per rectangle body.
Eager pooling uses one short dummy and always takes the packed path.

Example:

```bash
vllm serve ibm-granite/granite-embedding-125m-english \
  --runner pooling --max-num-seqs 4 --max-model-len 512
```

## Tuning buckets for padding

Bucketing trades warmup time for per-request padding. A request is padded up to the next
bucket on each axis and the padding is masked out, so buckets far above your real shapes
waste compute, while buckets that hug your workload cut that waste but add graphs to
compile at warmup. Full-attention layers have no KV-length buckets (see below); their query
buckets each add recorded variants, so keep that list short.

**Decoder body (packed token count).** Override the defaults with `compile_sizes`; the
platform clamps `--max-num-batched-tokens` to the largest entry. A decode-heavy run at
`--max-num-seqs 8` rarely needs the full power-of-two ladder:

```python
from vllm import LLM

llm = LLM(
    model="ibm-ai-platform/micro-g3.3-8b-instruct-1b",
    max_num_seqs=8,
    max_model_len=2048,
    compilation_config={"compile_sizes": [1, 8, 512]},
)
```

`1` and `8` cover decode steps (one token per running sequence, up to 8); `512` is the
prefill bucket.

The default prefill bucket is 512 tokens, but larger ones compile. For prompts of many
thousands of tokens, a 1024-token prefill chunk shortens time to first token, on dense
models such as granite-3.3-8b as well as on MoE models such as gemma-4, where each
prefill step reads every expert's weights however many tokens it carries. Pass a larger
`--max-num-batched-tokens` to get one; the default buckets then keep `512` too, so short
prefills don't pad up to the larger one:

```bash
vllm serve google/gemma-4-26B-A4B -tp 4 --max-model-len 32768 \
    --max-num-batched-tokens 1024 \
    --language-model-only
```

Warmup takes longer, and for prompts under a few thousand tokens it gains little; decode
can get slightly slower. At a long `--max-model-len`, a 2048-token bucket can push the
largest attention variants past torch-spyre's 60 s backend compile limit at warmup, so
they are left to compile on first use (torch-spyre#5250 makes that limit configurable).

**Speculative decoding.** A verification step is up to `1 + num_speculative_tokens`
tokens per sequence, so the default query buckets also get that width (e.g. `[1, 4, 512]`
at `num_speculative_tokens=3`), and the default `compile_sizes` get each sequence-count
bucket times that width, rounded up to a power of two. An explicit
`SPYRE_ATTN_QUERY_BUCKETS` or `compile_sizes` wins and must cover those widths itself.

**Attention (query length).** Set the query buckets as a comma-separated list. Entries
above `--max-num-batched-tokens` are dropped, and that limit is appended if missing, so every
schedulable length keeps a bucket.

```bash
export SPYRE_ATTN_QUERY_BUCKETS=1,512         # 1 = decode; 512 = prefill chunk
```

Warmup records one per-sequence kernel per query bucket. Batched decode's num-sequences
buckets are not configurable: they are powers of two up to `--max-num-seqs`, and only the
batches the shared-slot kernels below do not run get a kernel per bucket.

### One per-sequence kernel for every page count

The per-sequence kernels (`page_attn_prefill`, which also runs any decode that batched decode
does not take) do not bucket the KV length. Warmup compiles one kernel per query bucket, and that kernel runs any
sequence length up to `--max-model-len`.

Prefill sequences are padded to a multiple of 8 pages, so the prefill kernel can read 8 pages
per loop step at every sequence length. A query wider than 1024 elements (`num_heads *
head_size`, after the tensor-parallel split) reads one page per loop step, so its prefill
sequences keep their own page count, as they do when `--max-model-len` is too short for 8
pages. Either way, prefill covers at least two pages. Decode sequences keep their own page
count.

The page tables and mask stacks are copied to the device with torch-spyre's
`tensor.to("spyre", dynamic=...)`. For this, the plugin sets torch-spyre's
`MIN_RESERVED_DIM_SIZE` to 1 and raises its `MAX_BUCKETS` cap to at least
`--max-model-len / block_size`, rounded up to a multiple of 8 when prefill reads 8 pages per
loop step, whether or not you export them.

A `--max-model-len` of one page has no page range: every sequence runs that one page.

A sliding-window layer reads only the pages its window touches, so its page range ends there
instead of at `--max-model-len`: at `ceil(window / block_size) + 1` pages for decode, and at
`ceil((window + max_num_batched_tokens - 1) / block_size) + 1` for prefill. The extra page is
the one a window straddles when it does not start on a page boundary. For example, gemma-4's
1024-token window at block size 128 and 512-token batches gives 9 pages for decode and 13 for
prefill. Prefill keeps its own page count there, at least two pages, rather than a multiple
of 8.

The batched decode kernel takes its chunk count at run time in the same way, and under the
same conditions. The kernel reads the KV cache one *chunk* per loop step: the next
`32 / num_seqs` pages (at least one) of every sequence in the batch, so that each of the 32
cores reads one page. For example, a batch of 8 sequences reads 4 pages of each per chunk,
and if its longest sequence has 256 pages, the batch runs 64 chunks. Shorter sequences are
masked past their own length. The same kernel runs a batch that fits in one chunk, so warmup
compiles one batched kernel per num-sequences bucket. A num-sequences bucket whose
`--max-model-len` fits in one chunk, or any bucket under the conditions above, pads every
batch to the page count of `--max-model-len` instead. A sliding-window layer uses the decode
end of its page range here in place of `--max-model-len`.

#### One batched decode kernel for every batch size

Batched decode of up to 64 sequences (or up to `--max-num-seqs`, if that is lower) does not
compile kernels per num-sequences bucket.

Each chunk of these kernels reads 64 pages, two per core. Each of these reads is a *block
slot*. A layer group whose per-card KV heads times head size is too wide for two pages per
core (for example 16 KV heads of 128 at TP1) reads 32, one per core, and serves up to 32
sequences. So does a KV cache of 64 pages or fewer, since a chunk must not gather the whole
cache; a cache of 32 pages or fewer runs the per-bucket kernels below instead. The per-bucket kernels above give every sequence the same number of block slots, 32
divided by the bucket. These kernels share their block slots by length instead, at every step:
a long sequence gets many, a short one gets few. So a batch runs only as many chunks as all
its pages need together, not as many as its longest sequence needs.

For example, take one sequence of 235 pages and four of 5 pages. The kernel for the bucket of
8 sequences gives each sequence 4 block slots, so the batch runs 59 chunks, most of them
reading nothing but padding. Shared by length over 32 block slots, the long sequence gets 27
and each short one gets 1, and the batch runs 9 chunks; over 64, it runs 5.

Warmup compiles a single such kernel for all batch sizes up to 64, instead of one per
num-sequences bucket. It runs every chunk count, from a batch that fits in a single chunk up to
every sequence at `--max-model-len`.

Every launch of that kernel prepares data on the host for every chunk in its range, so a long
range costs every call. `SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS`, 32 by default, caps the range at
that many chunks; a range that `--max-model-len` and `--max-num-seqs` keep shorter stays as it
is. A batch that needs more chunks than the cap runs as several calls, whether or not
`SPYRE_JAGGED_DECODE` is set. A cap below what one sequence at `--max-model-len` needs is raised
to that, since no call can split a sequence. `0` or below turns the cap off, so the range
reaches what every sequence at `--max-model-len` needs and a batch never splits.

Batches of more than 64 sequences keep their per-bucket kernels. On a sliding-window layer, each
sequence counts only the pages a one-token window touches, which shortens the range. These
kernels need the same torch-spyre as the dynamic chunk count above.

## KV cache size

The KV cache is sized by vLLM's own GPU worker code: after the weights load, it reads the
card's free memory (`torch.accelerator.get_memory_info`) and gives the KV cache what is
left of `--gpu-memory-utilization` (default 0.92) × total. The cache keeps every block
that memory pays for, usually far more than `--max-num-seqs` requests at `--max-model-len`
need; with prefix caching on, the spare blocks keep earlier prompts' KV for reuse.

Spyre turns vLLM's hybrid KV cache manager off by default, so every layer allocates its own
page per block and the budget is converted into blocks at the device cost of all layers' pages.
`--no-disable-hybrid-kv-cache-manager` turns it on: a model that mixes
sliding-window and full-attention layers (Gemma-3, Gemma-4) then gets one KV cache group per
kind, sliding-window groups return blocks that fall out of the window, and the groups overlay
one another as upstream lays them out, each layer reading the shared pages in its own shape, so
a block costs what vLLM's pool counts. Either way the pages are
laid out layer-outer, so `VLLM_KV_CACHE_LAYOUT` accepts only `LBNHC` (the default) or `LBHNC`,
and a block-outer value fails at startup. Every K and V page allocation is one tensor, and the
Spyre allocator never splits a tensor across its 16 GiB memory regions, so a model with few
layers gets fewer blocks than its budget: they must still pack into the regions. When memory
runs out before a full batch fits, a warning names the knobs, and requests wait for pages
instead of all running at full length.

The profile run is skipped, as the first forward on Spyre would trace the model before
the KV cache exists: a forward's activations come out of the `1 - --gpu-memory-utilization`
headroom. Lower it if a forward fails to allocate. `--kv-cache-memory-bytes` skips the
measurement; `--num-gpu-blocks-override` replaces the block count it yields, so the
warning above checks the override instead. `VLLM_CPU_KVCACHE_SPACE`, which sets the
KV cache size on vLLM's CPU backend, is ignored, with a warning when it is set to a size;
setting it to a size next to `--kv-cache-memory-bytes` is an error.

## FP8 KV cache

An FP8 model (FP8 linear weights: the `fp8` method, or a compressed-tensors checkpoint
with 8-bit float weights) stores its KV cache in float8 (e4m3) by default, halving the
bytes each cached token takes. Any other model opts in with `--kv-cache-dtype fp8`. An FP8
model opts out with its checkpoint's 16-bit dtype, `float16` or `bfloat16`; either gives a
float16 cache, the only 16-bit cache Spyre has:

```bash
vllm serve ibm-granite/granite-4.1-8b-fp8                             # FP8 KV cache
vllm serve ibm-granite/granite-4.1-8b-fp8 --kv-cache-dtype bfloat16   # float16 cache
```

It needs a head size that is a multiple of 128; with a smaller one an FP8 model keeps a
model-dtype cache, and an explicit `--kv-cache-dtype fp8` is rejected. Other quantized cache dtypes (`fp8_e5m2`, `fp8_inc`, `nvfp4`,
...) are rejected at startup. Since the KV cache is sized from free device memory (see
[KV cache size](#kv-cache-size)), an fp8 cache fits twice the tokens of an fp16 one.
Attention still computes in the model dtype: pages are dequantized on read with the
checkpoint's per-layer KV scales, or 1.0 when it has none. The speedup grows with the number of cached tokens each decode step
reads, so it is small at short contexts; check accuracy against an fp16 cache before
relying on it.

The scales are compiled into the graphs as constants. A checkpoint whose layers carry
different KV scales therefore compiles the transformer block and each recorded attention
kernel once per distinct pair of scales, which lengthens warmup; one without scales
compiles them once, as an fp16 cache does.

## Serving layouts on several cards

An engine runs tensor parallelism only (see
[ADR 0010](../architecture/adr/0010-tensor-parallelism-only-lowered-collectives.md)), but a host
with several cards can also run several engines, each on its own cards, behind a load balancer.
`SPYRE_DEVICES` gives each engine its cards, and `SPYRE_NUM_CPUS` with `OMP_NUM_THREADS` its
share of the host's CPUs:

```bash
SPYRE_DEVICES=0,1 SPYRE_NUM_CPUS=32 OMP_NUM_THREADS=32 vllm serve google/gemma-4-26B-A4B-it \
  --tensor-parallel-size 2 --max-num-seqs 64 --kv-cache-dtype fp8 --port 8001 &
SPYRE_DEVICES=2,3 SPYRE_NUM_CPUS=32 OMP_NUM_THREADS=32 vllm serve google/gemma-4-26B-A4B-it \
  --tensor-parallel-size 2 --max-num-seqs 64 --kv-cache-dtype fp8 --port 8002 &
```

Without the CPU share every engine sizes its thread pools for the whole host, and an engine
that starts after the others can fail with `libgomp: Thread creation failed`.

Which layout serves best depends on the load. An engine fills each step from one
`max_num_batched_tokens` budget (512 by default), which the running requests' decode tokens and
the new prompts share. New requests are admitted only as fast as the budget left over prefills
them, so the number running levels off just under budget × output ÷ (prompt + output) tokens,
however high `--max-num-seqs` is: about 90 for 1k-token prompts with 256-token outputs, and the
rest wait in the queue. Several smaller engines each have a budget of their own. On 4 cards, for
`google/gemma-4-26B-A4B-it` with an FP8 KV cache, 1k-token prompts and 256-token outputs:

| Concurrent requests | Layout | Compared with one TP 4 engine |
|---|---|---|
| up to 64 | one TP 4 engine | two TP 2 engines: about 2% less throughput, 13% higher TPOT |
| 128 | two TP 2 engines, `--max-num-seqs 64` each | about 39% more throughput, 6% lower TPOT, time to first token about a ninth |

With longer outputs or shorter prompts one TP 4 engine ran all 128 requests, and two TP 2
engines still gave more throughput at 128 concurrent requests, with a lower TPOT: about 20% more
with 1k-token prompts and 512-token outputs, 16% with 256-token prompts, and 12% with GSM8K
questions as prompts. At 64, two TP 2 engines gave about 18% less than one TP 4 engine with
either kind of short prompt. Several engines gain the most when prompts are long and outputs
short.

Four TP 1 engines (`--max-num-seqs 32` each) at 128 concurrent requests gave about 35% more
throughput than one TP 4 engine, at a higher TPOT than two TP 2 engines. Raising
`--max-num-seqs` above 64 per engine didn't help with 1k-token prompts: the engine still levels
off at about 90 running, and its decode batches pad up to the next compile bucket, so more load
is better served by more engines. Raising `--max-num-batched-tokens` to 1024 on one TP 4 engine
instead lets every request run and cuts the time to first token at 128 concurrent requests by
about three quarters, but lowers the throughput and raises TPOT. GSM8K accuracy was the same in
every layout.

## Model runner

The plugin runs vLLM's Model Runner V2 (MRV2), its only model runner: the V1 runner was
removed (#1245), and `SPYRE_MODEL_RUNNER=v1` is refused at startup. MRV2's Triton
kernels are replaced by host kernels built into the plugin (`SPYRE_MRV2_KERNELS=host`), so
no Triton install is needed on any architecture. That includes Power and Z, where vLLM's
own CPU platform would pick its standalone CPU runner instead.

Differences from the removed V1 runner:

- Seeded sampling draws a different token sequence for the same seed, because MRV2
  seeds each position rather than one generator per request. Greedy output is unchanged.
- These are refused at startup: speculative decoding other than DFlash/XPress and suffix,
  adaptive draft verification, batch-sharded sampling, `cudagraph_mm_encoder`, prefill
  context parallelism, and, untested on Spyre, HiSparse, watermarking and AuxOutput (e.g.
  returning routed experts).

Suffix decoding (`"method": "suffix"`) runs upstream's V2 suffix speculator on host
kernels. Like upstream, it always verifies all `num_speculative_tokens` drafts: when it
finds fewer, the rest repeat the last sampled token.

## Multithreaded weight loading

The direct-to-device weight loader (`--load-format spyre`) is the default for the models
it supports; `--load-format safetensors` goes back to vLLM's loader. It takes vLLM's two
`--model-loader-extra-config` keys to read ahead on a thread pool. The pool is on by
default; to go back to the serial loop:

```bash
vllm serve <model> --model-loader-extra-config '{"enable_multithread_load": false}'
```

| Key | Default | Effect |
|---|---|---|
| `enable_multithread_load` | `true` | Convert and transfer tensors on a thread pool. They are still loaded in checkpoint order. |
| `num_threads` | `8` | Pool size, used only when the pool is enabled. It is capped at the process's torch thread count and at 32, the device's pool-stream count. Each pool thread's host conversion can itself use that many threads. |

Other keys are ignored with a warning. A checkpoint without safetensors files goes to vLLM's
loader instead, which rejects keys it does not know and reads serially unless
`enable_multithread_load` is set.

The pool shortens the load most at `--tensor-parallel-size 1`. With tensor parallelism the
ranks already read side by side, so the gain is smaller, and each rank uses more host
memory: the pool threads' conversion buffers stay with the process's allocator after the
load.

## Offline engine in the calling process

At `tensor_parallel_size=1`, set `VLLM_ENABLE_V1_MULTIPROCESSING=0` to run the offline
`LLM` engine in the calling process instead of a spawned EngineCore, which skips the
spawn and the second round of imports at startup. `vllm serve` always spawns EngineCore.

The engine then changes the calling process: vLLM freezes the garbage collector's heap,
caches its environment variables, seeds the global RNGs and leaves `RANK`/`WORLD_SIZE`
set, the worker sets torch's thread count, and the card stays open until the process
exits. Build an engine with `tensor_parallel_size > 1` in a new process. Set
`OMP_WAIT_POLICY=PASSIVE` before Python starts: OpenMP reads it when it loads, so the
default the plugin sets only reaches spawned processes.

## pyproject.toml Reference

The `pyproject.toml` includes several key build configurations:

### Build Configuration

```toml
[tool.uv.extra-build-variables.vllm]
VLLM_TARGET_DEVICE = "empty"
CMAKE_ARGS = "--fresh"

[tool.uv.extra-build-dependencies]
torch-spyre = ["torch==2.14.1"]
```

These settings ensure:

- torch-spyre is built against the same PyTorch version (2.14.1) the runtime pins, so its
  C++ extension cannot drift in ABI
- vLLM is built with the **empty** backend — no device-specific C kernels. This avoids
  the torch-version coupling of prebuilt CPU wheels and the dependency on `vllm._C`
  (whose CPU-optimized ops we don't need; Spyre provides its own)

### Source Repositories

The plugin pulls dependencies from specific Git repositories:

```toml
[tool.uv.sources]
vllm = { git = "https://github.com/vllm-project/vllm", rev = "..." }
torch-spyre = { git = "https://github.com/torch-spyre/torch-spyre", rev = "..." }
```

This ensures that torch-spyre and vllm are compiled/installed from source, instead of pulling pre-compiled wheels from PyPI.

### PyTorch CPU Index

```toml
[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```

This ensures the CPU flavor of PyTorch is installed, as CUDA support is not required.

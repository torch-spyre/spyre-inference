# Plugin Architecture

`spyre-inference` is a vLLM out-of-tree (OOT) platform plugin that enables inference on
IBM's Spyre AI accelerator. It integrates with vLLM's plugin system to replace key
compute layers with Spyre-optimized implementations while preserving the rest of the
vLLM execution pipeline.

## System Overview

The diagram below shows how `spyre-inference` fits into vLLM's process architecture.
Blue boxes are Spyre-specific classes provided by this plugin; dark boxes are vLLM base
classes; the gold box is the model loaded from vLLM's model registry with Spyre custom
ops injected via OOT registration.

<figure markdown="span">
  ![System Overview](system-overview.svg){: style="width: 140%; max-width: 1200px; margin-left: -20%;" }
  <figcaption>
    Process-level view of vLLM with the spyre-inference plugin. Dashed arrows (▷)
    indicate inheritance; solid arrows indicate composition or dependency.
  </figcaption>
</figure>

The plugin registers via two entry points:

| Entry Point | Target | Purpose |
|---|---|---|
| `vllm.platform_plugins` | `spyre_inference:register` | Registers `TorchSpyrePlatform` — sets dtype, worker class, attention backend, and distributed backend |
| `vllm.general_plugins` | `spyre_inference:register_ops` | Calls `register_all()` — importing the ops package triggers every `@register_oot()` layer swap, and `register_all()` additionally registers the `spyre_convert` custom op (RoPE registers no op — its rotation runs in-graph). Also overrides vLLM's `TransformersForCausalLM` with `SpyreTransformersForCausalLM` |

`vLLM` is built from source with `VLLM_TARGET_DEVICE=empty` (no device-specific C
kernels), so the platform overrides a few CPU-backend assumptions: `import_kernels()` is
a no-op (there is no `vllm._C`), and the model runner reimplements the slot-mapping
kernel in pure PyTorch. The host-side sampling kernels vLLM's CPU backend would supply
are built by the plugin itself, as `spyre_inference._C` (see
[Host-side sampling](#host-side-sampling)).

## Component view of a Granite model

<figure markdown="span">
  ![Plugin Architecture](plugin-architecture.svg){: style="width: 140%; max-width: 1000px; margin-left: -20%" }
  <figcaption>
    Static architecture of the spyre-inference plugin showing how it integrates with
    vLLM and which model layers are replaced for Spyre execution.
  </figcaption>
</figure>

## Custom Op Replacement

Most layers that require Spyre-specific handling are replaced via vLLM's
`@ClassName.register_oot()` decorator (a few, like `SiluAndMul`, need no replacement and
run upstream in the compiled graph). Most replacements are pure class swaps that run
when the ops package is imported. `register_all()` additionally registers the `spyre_convert`
custom op — the `convert` helper keeps device transfers invisible to `torch.compile`.
RoPE registers no op — its rotation-cache gather and rotation (2×2, or split-free for a
sub-stick half or a partial rotary) run directly in the compiled graph (see below).

| vLLM Layer | Spyre Replacement | Device | Notes |
|---|---|---|---|
| `RMSNorm` | `SpyreRMSNorm` | Spyre | Upstream's fp32 `forward_native`, unless the model file builds its norms inside `rms_norms_in_activation_dtype()` (Gemma-4's does). Those run `F.rms_norm`, which torch-spyre decomposes in the activation dtype: six ops (five without a weight) where `forward_native` takes eight. DLFloat16's range (~8.6e9) keeps `x * x` finite, but the reduction accumulates in 16 bits, which costs some models accuracy (Gemma-3-1b), so a model opts in once it has been measured against an fp32 reference. A variance over a channel prefix (`var_hidden_size`) keeps upstream's op. |
| `GemmaRMSNorm` | `SpyreGemmaRMSNorm` | Spyre | A `maybe_compile` `forward_native`, so the fp32 promotion is kept. Like plain `RMSNorm`, it compiles only in compiled mode: Gemma's trailing fp32 `weight` multiply, a STANDARD `[hidden]` operand against a staggered-EA activation, lowers eagerly since torch-spyre's EA shuffle (torch-spyre#5495). Built inside `rms_norms_in_activation_dtype()`, it runs the same `F.rms_norm` as `SpyreRMSNorm` instead, with Gemma's `1 + w` folded into an fp16 buffer in `process_weights_after_loading` (vLLM runs it after every load and reload). If the fold never ran, the norm raises an error instead of silently normalizing without its weight. That happens when forward runs before the loader, or when the norm sits under a quantized module, whose children `finalize_model_weights` skips. No in-tree model opts a GemmaRMSNorm in yet. |
| `RotaryEmbedding`, `Llama3RotaryEmbedding`, `YaRNScalingRotaryEmbedding`, `Gemma4RotaryEmbedding`, `MRotaryEmbedding` | `SpyreRotaryEmbedding`, `SpyreLlama3RotaryEmbedding`, `SpyreYaRNScalingRotaryEmbedding`, `SpyreGemma4RotaryEmbedding`, `SpyreMRotaryEmbedding` | Spyre | Fully on-device, no opaque op. A `[max_pos, 2, 2, rotary_dim//2]` rotation cache is built from `cos_sin_cache`, flattened to 2-D with the position axis outermost, and **primed on-device in `_apply` before `torch.compile`**; `forward_oot` then gathers this pass's per-token slice with `index_select` and applies the 2×2 rotation-matrix formulation (`_rotate_neox_2x2`) — both traced directly into the enclosing block graph. Priming before compile is the requirement: building the cache lazily inside the traced forward segfaults libsenlib during warmup, whereas a cache already materialized on-device indexes cleanly. Only neox-style rotary is supported — interleaved (GPT-J style) configs raise `NotImplementedError` at construction. The 2×2 form views a head as two halves, so it needs a stick-aligned `rotary_dim//2`. A head whose half is sub-stick (`head_size=64`) takes `_rotate_neox_split_free` instead: `x * cos + rotate_half(x) * sin`, with `rotate_half` as a matmul by a fixed signed permutation, so every view is a whole head. Its cache is `[max_pos, 2 * head_size]`, laid out `[cos \| cos \| sin \| sin]`. A partial rotary (`rotary_dim < head_size`: GLM-4.x, MiniMax-M3, Qwen3-Next) takes the same split-free form over whole heads: `rotate_half` acts on the first `rotary_dim` dims only, and the cache holds cos 1 and sin 0 past them, so the remaining dims pass through unchanged. M-RoPE (`SpyreMRotaryEmbedding`, Qwen2-VL to Qwen4) gathers the same cache once per row of its `[3, T]` T/H/W positions and keeps, per frequency, the axis its `mrope_section` assigns (chunked or interleaved), through constant 0/1 column masks; 1-D (text-only) positions take the plain path. The model wrapper uploads `[3, T]` positions rows-outermost (`mrope_positions_to_spyre`): under the default tiling a compiled gather by one row reads wrong indices once `T` fills whole sticks. The Spyre model state hands upstream's `get_rope_state` the bare model, whose `SupportsMRoPE` check the wrapper cannot satisfy. Head-dim padding then only has to make a head stick-aligned, so the native path pads to the next 64-multiple |
| `VocabParallelEmbedding` | `SpyreVocabParallelEmbedding` | Spyre (TP tables built on CPU at load) | The weight moves to Spyre with the model and the embedding gather runs on-device (`aten.embedding` now has a Spyre kernel, torch-spyre#420). TP=1 gathers directly. When TP>1, the per-vocab reindex/keep tables are built once on CPU at load and registered as device buffers; `forward` derives `masked_input`/`keep` from them on-device (`index_select`/`F.embedding`), applies the keep mask, and `all_reduce`s — no per-step CPU round-trip |
| `ColumnParallelLinear`, `MergedColumnParallelLinear`, `QKVParallelLinear`, `RowParallelLinear`, `ReplicatedLinear` | `SpyreColumnParallelLinear`, `SpyreMergedColumnParallelLinear`, `SpyreQKVParallelLinear`, `SpyreRowParallelLinear`, `SpyreReplicatedLinear` | Spyre | All five swap in `SpyreUnquantizedLinearMethod` (the transposed-weight fast path below). `SpyreQKVParallelLinear` additionally asserts `gather_output=False`; `SpyreRowParallelLinear` (`o_proj`, `down_proj`) inherits upstream's `all_reduce` when `reduce_results=True` under TP>1 |
| `SiluAndMul` | — (not replaced) | Spyre | No OOT class: vLLM's own `SiluAndMul` is traced into the compiled graph, so `silu(gate)·up` runs on Spyre and slices the fused `[..., 2*d]` on-device. The Spyre-specific piece is `mlp_pad.py`, which zero-pads `intermediate_size` to the 64-element stick at load time so that slice lands at a lowerable offset (inert since `silu(0) = 0`) |
| `NewGELU` | — (not replaced) | Spyre | No OOT class: vLLM's own `gelu_new` is traced into the compiled graph, cube term included — torch-spyre decomposes its `torch.pow(x, 3.0)` into a chain of `mul` ops (torch-spyre#4479) |
| `ParallelLMHead` | `SpyreParallelLMHead` | Spyre | TP≥1 with vocab sharding; per-rank weight padded to a multiple of 64×32 and pre-transposed; `apply` runs `x @ Wᵀ` then the un-pad slice on Spyre, compiled as its own graph (`maybe_compile`, see [Decoder compile buckets](../user_guide/configuration.md#decoder-compile-buckets)) unless compilation is off; logits stay on Spyre for the TP `all_gather` |
| `LogitsProcessor` | `SpyreLogitsProcessor` | Spyre → CPU | Moves logits to CPU so all downstream sampling runs on the host. `_apply_head` D2Hs on the single-card path; when TP>1 `_gather_logits` runs the `all_gather` on Spyre and then converts the result. Either way the sampler's `logits.to(torch.float32)` never runs on Spyre, where it would crash torch-spyre's `copy_from_d2d` |
| `GateLinear` | `SpyreGateLinear` | Spyre | Clears `out_dtype` so MoE router logits stay in the weight dtype because Spyre cannot restickify fp32 (`spyre::ReStickifyOpHBM` is unsupported for IEEE_FP32). The MoE backend promotes stick-aligned full-softmax reductions to fp32 and returns them to the transport dtype |
| FP8 `ColumnParallelLinear` / fused QKV / `MergedColumnParallelLinear` / `RowParallelLinear` | `SpyreFp8LinearKernel` | Spyre | Checkpoint FP8 is DMA'd straight into `qfp8wt` at load (torch-spyre#4663), so `model.to("spyre")` skips it. `quantscalepertokenfp8` + `qfp8ch` + `spyre.scaled_mm` trace into the block graph, or compile as their own graph (`maybe_compile`) outside one. The LM head stays FP16 unless a compressed-tensors checkpoint ships it in FP8, which `SpyreFp8LMHeadMethod` DMAs into `qfp8wt` as is, compiled even under `enforce_eager`. For `quantization="fp8"` checkpoints the plugin replaces vLLM's config with `SpyreFp8Config` (`quantization/fp8.py`): a fused module's per-tensor shard scales become one `[1]` scale when they match and an `[N, 1]` per-channel scale when they differ, so the FP8 weight is never requantized (upstream requantizes through `_C`, which the vLLM build here lacks). Compressed-tensors, Quark and ModelOpt per-tensor checkpoints still take upstream's requant |

### Transposed linear weights

`F.linear(x, W)` computes `x @ Wᵀ` however `W` is laid out, and on Spyre that transposed
matmul is ~3.5× slower than a plain `x @ A`
([torch-spyre#3512](https://github.com/torch-spyre/torch-spyre/issues/3512)).
`SpyreTransposedWeightMethod` (`custom_ops/linear.py`) is the shared base that closes that gap
in two overrides:

- `process_weights_after_loading` replaces the loaded `[out, in]` weight with a contiguous
  `[in, out]` `Wᵀ` (optionally padding the output rows first), so the transpose is paid once at
  load time rather than every forward. A plain `w.t().contiguous()` runs on one thread and is
  slow on big weights, so by default (`SPYRE_BLOCKED_TRANSPOSE=1`) the same `Wᵀ` is built 128
  source rows at a time, on torch's CPU threads (bit-identical).
- `apply` runs `spyre_linear_t` — `torch.matmul(x, Wᵀ)` plus optional bias — instead of
  `F.linear`, dropping any trailing pad columns with an on-device un-pad slice.

`SpyreUnquantizedLinearMethod` uses the base defaults (transpose in place, no padding); the five
linear subclasses install it in `__init__`, but only when `quant_method` is an
`UnquantizedLinearMethod`; quantized layers keep their own method. This is the
pure-PyTorch equivalent of torch-spyre's `[1,0]` weight layout, which only fires
for `nn.Linear` and so misses every vLLM parallel-linear. FP8 checkpoints use
`SpyreFp8LinearKernel` (`custom_ops/fp8_linear_kernel.py`) rather than `F.linear`:
load DMAs the checkpoint FP8 weight into `qfp8wt`, and the GEMM is `qfp8ch` +
`spyre.scaled_mm`.
`SpyreUnquantizedLMHeadMethod` reuses the same base with `WEIGHT_T_ATTR="padded_weight_t"` and
`ROW_ALIGN=64*32`, so the fast path and the padding/un-pad logic are defined once.

Fused projections stay fused. `SpyreQKVParallelLinear` returns the whole `[..., q+k+v]`
tensor and the unmodified upstream idiom `q, k, v = qkv.split(...)` slices it, exactly as
`SpyreMergedColumnParallelLinear`'s `[..., 2*d]` output feeds the upstream `SiluAndMul`,
which slices gate/up on-device. Earlier revisions instead split the QKV weight on CPU at load
time into three per-part GEMMs — a `SplitQKV` container built by an `analyze_and_unfuse`
pass — so that no fused output ever had to be sliced; one fused GEMM is faster than three,
so that pass is gone. Attention gathers query rows rather than passing offset views into
compiled kernels, and materializes fused K/V views before cache writes (see
[Attention Backend](#attention-backend)).

## Model adaptations

Some models need more than a swapped-out layer: a different transport for an input, a buffer
that has to follow `.to("spyre")`, an expert dispatch Spyre can lower. Those live in
`spyre_inference/models/`, one module per architecture, as **subclasses of the upstream vLLM
class** rather than runtime monkey-patches. `models/__init__.py` holds `spyre_models()`
(architecture string → Spyre class, built from the `_ADAPTED_MODULES` and `_ADAPTED_ARCHS`
tables) and `register_models()`, which points vLLM's `ModelRegistry` at them; `_`-prefixed
modules hold machinery those subclasses share or delegate to and register no architecture of
their own. Registration is lazy — nothing is imported until vLLM resolves the architecture —
and `register_models()` first checks every key against vLLM's own registry, so an upstream
rename fails loudly instead of silently falling through to the unadapted class.

Where upstream hardcodes a class and offers no hook (the BERT wrappers hardcode
`embedding_class`; gemma-4 builds its self-decoder inline), the already-built instance is **retyped** to its Spyre subclass — same
`__init__`, same parameters and module tree, but a Spyre `forward` and armed compile
state. Prefer a documented upstream extension point where one exists: `CustomOp.register_oot` /
`PluggableLayer.register_oot` for a layer, and — for a MoE — the quant-method seam the
unquantized oracle leaves open for an out-of-tree platform.

Adaptations worth knowing:

- **BERT / RoBERTa** (`models/_token_type.py`) carry `token_type_ids` in a side buffer
  owned by the embedding instead of vLLM's bit-pack into the high bits of `input_ids`,
  which Spyre cannot unpack ([torch-spyre#3509](https://github.com/torch-spyre/torch-spyre/issues/3509)).
  Their word/segment/position gathers and layer norm can form a separate compiled
  embedding prologue when no enclosing graph traces them; RoBERTa's position offset is
  applied on the host before the gather.
- **MoE** (`moe.py`) supplies the routed-expert backend vLLM's unquantized MoE oracle lacks
  for an out-of-tree platform (it selects `UnquantizedMoeBackend.OOT` — no kernel — and
  leaves `process_weights_after_loading` to the plugin). A `CustomOp.register_oot`
  replacement for `UnquantizedFusedMoEMethod` computes the experts in two Spyre forms —
  gathered, which reads only a token's routed experts but lowers one token at a time, and
  all-expert persistent. Dispatch looks only at the packed token count: up to
  `SPYRE_MOE_GATHERED_MAX_TOKENS` — a decode batch, or a prompt that buckets that short — the
  gathered form is driven once per token, and above it the all-expert form takes the whole
  batch in one call. A multi-token batch whose rows are not stick-addressable takes the
  all-expert form whatever its size, since each row's storage offset has to span whole sticks
  for the compiled loop to address it; a single token is handed to the gathered form whole, so
  it never needs that.
  Traced into a compiled block, the all-expert form is one `for_each_tile` loop over the
  experts, one expert per trip on all cores. A model's recipe can run G experts per trip
  (`SpyreMoERecipe.expert_group`, default 1) for the stick-aligned batch sizes in
  `expert_group_tokens`, both ends included: the cores form G groups, each core takes a block
  of tokens through one whole expert, each group adds into its own accumulator, and one sum
  over the G accumulators follows the loop. Only fp16 rounding changes. The range is the
  recipe's because the batch sizes where grouping pays depend on the model's expert shapes.
  G must divide the expert count and the core count, and the cores must divide a stick of
  tokens; a recipe group that does not fit runs one expert per trip, with a warning. The
  accumulators stay in LX only on a torch-spyre that gives the sum after the loop a relayout
  copy of the loop's carry; without it the values are the same and the accumulators live in
  HBM. Batches outside the range, batches that are not whole sticks of tokens (the usual decode
  sizes) and the eager forms are unchanged. The gemma-4 recipe runs G = 4 for 128 to 512
  tokens. Device tests cover a grouped loop at TP 1, and at TP 2 on the nano checkpoint.
  In the post-load hook it also rebuilds each layer's `w13 [E,2M,H]` / `w2 [E,H,M]` stacks into
  the `[E,H,M]` / `[E,M,H]` stacks those forms contract on (see
  [MoE expert weights](#moe-expert-weights)), freeing each source stack as it goes,
  since the device cannot hold both layouts at once. Tensor parallelism needs nothing
  further: upstream shards each expert's intermediate dim, so the forms just see a
  narrower `M` — zero-widened to whole sticks where a shard lands mid-stick — and
  `MoERunner` all-reduces the per-rank partial sums. Each model's own adaptation module
  supplies its recipe and any model-owned scaling (`configure_gemma4_moe_layers` in
  `models/gemma4.py`). `Gemma4DecoderLayer.forward` is untouched. `SpyreMoERunner`, an OOT
  `MoERunner`, takes vLLM's direct `_moe_forward` entry — as upstream does on CPU and TPU —
  instead of the opaque `torch.ops.vllm.moe_forward` custom op, so a compiled block traces
  the expert forms into its own graph; an eager run dispatches them to compiled regions.

- **Gemma-4 per-layer embeddings** (`models/gemma4.py`, E2B / E4B) retype the self-decoder
  to `SpyreGemma4SelfDecoderLayers`. Its upstream PLE lookup, including the in-vocab mask,
  always runs in a compiled region, including under `--enforce-eager`; an enclosing graph
  absorbs it rather than nesting a compile. The lookup and row-splitting methods cache
  their compiled callables independently. It cuts the backbone's per-layer rows in one
  compiled graph and hands each block its own offset-0 row through the `[:, layer_idx, :]`
  the backbone loop already does. A view of the packed tensor carries a different
  `storage_offset` per layer, which torch-spyre guards on, so every layer would compile
  its own block. The multimodal wrapper allocates its PLE cache on the host as a plain
  attribute, so `models/gemma4_mm.py` re-registers it as a buffer that follows the model
  to the device; that runs even text-only, since the default load keeps the wrapper with
  every modality at 0.
- **Qwen4** (`models/qwen4.py`, `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration`)
  builds every QSA layer as `SpyreQsaAttention` (see
  [Indexed attention](#indexed-attention)). Upstream constructs `Qwen4ExpQSAAttention`
  inline, and its BF16 check fails on Spyre before there is an instance to retype, so the
  model's constructor swaps that name in upstream's module for the duration of its own
  `__init__` (`spyre_qsa_layers`).

### MoE expert weights

`_prepare_layer` moves each layer's experts to the device once, as three stacks, and hands
the gathered form its own view of each: a `reinterpret_tensor_with_layout` alias over the
same storage. Prefill and decode therefore share every byte of expert memory; there is no
second weight pool.

| Attribute | Shape | Device layout | Read by |
|---|---|---|---|
| `spyre_moe_gate`, `spyre_moe_up` | `[E, H, M]` | `[E, H, M/s, s]` (gather) | persistent |
| `spyre_moe_gate_alias`, `spyre_moe_up_alias` | `[E·C, H/C, M]` | `[E·C, H/C, M/s, s]` | gathered |
| `spyre_moe_down` | `[E, M, H]` | `[E, H/s, M, s]` (`nn.Linear` order) | persistent |
| `spyre_moe_down_alias` | `[E·C, M, H/C]` | `[E·C, H/(C·s), M, s]` | gathered |

`s` is the stick (64 fp16 elements), `M` the intermediate dim zero-widened to whole sticks,
and `C` is selected once during load by `_derive_moe_chunks`: the smallest divisor of `H/s`
that spreads the `top_k·C` entries over the most cores. A core then holds
`top_k·H·M / cores` weight elements whatever `C` is, so that split also has the smallest
per-core working set. For Gemma 4 with `top_k=8` and 32 cores this selects `C=4`.
`SPYRE_MOE_CHUNKS` overrides the derived value; the override must still split `H` into
whole-stick chunks. Alias entry `e·C + c` is chunk `c` of expert `e`. TP narrows only `M`, so
the slicing is unchanged at every TP degree.

Each stack goes to the card in chunks of experts: a chunk is padded and made contiguous on the
host and copied into its slice of the device tensor. The copy is host-bound (the device-format
conversion), so the chunking costs no time, and a chunk's transpose stays in cache where a
whole stack's does not.

On a first start, `SPYRE_PARALLEL_WARMUP_PRECOMPILE=N` traces the warm-up
buckets once with each graph's Spyre inner compile in one of `N` forked processes (torch-spyre's `fork_inner_compiles`,
with stand-in graphs that return zeros of the right shape so a bucket's forward runs to its end),
then resets Dynamo and runs the normal warm-up as a second pass of cache hits. The buckets whose
token count is off the stick run their experts behind the opaque MoE op, whose compiled regions a
stand-in block never reaches, so the first pass ends by running those experts itself
(`moe.warm_opaque_regions`). A restart with warm caches skips it. The warm-up logs a warning
when a worker's LX planning stops at its time limit, since that plan is kept in the cache, and when a worker's compile fails (each
worker takes about 1 GB of host memory), and when the second pass compiles any decoder graph,
since a worker's compile was then not reused. The workers stay off under `--enforce-eager`, with the
FX graph cache disabled (the second pass could not reuse their work) and under
`TORCH_CACHING_PRECOMPILE`.

The relayout and copy of one layer's stacks are independent of every other layer's, so loading
prepares the layers on `SPYRE_MOE_PREP_THREADS` threads (default `min(8, torch threads)`, this
worker's share of the CPU budget, at most 16; `1` prepares them in order). The pool lives for
one load: the loader waits for every layer before anything reads the model, and a load that
fails joins its threads. A recipe's down-weight transform (Gemma folds its expert scale
there) runs per chunk too, and a `swigluoai` stack's gate and up rows are read as strided
views, so no recipe builds a whole stack either: a load's transient host memory is the
threads times one chunk, or two chunks for a recipe with a down transform, whose output is
staged once more before the copy.

Decode orders the `top_k·C` entries row-major (row, then chunk): the entry index is the widened
expert index times `C` plus a `[1, C, 1]` offset, both device tensors made at load, so the input
is one broadcast, the gate/up chunk sum reduces a contiguous axis and the down parts reshape
straight into `H`. Built from per-chunk `torch.cat`s instead, the region splits into four
kernels plus per-call constants, whose launch cost outweighs the narrower slices at TP4.

The gathered form slices the hidden dim because a gather divides work only along its entries.
Gate/up slice their contraction dim (rows of `H`); down slices its output dim (columns of `H`).
Persistent dispatch remains available for token batches above the gathered bound.

An alias is only valid when the sliced axis sits directly inside the expert axis in device
order, so that each slice is one contiguous block and slicing merely relabels the flat order.
That is what fixes each stack's layout. Gate/up keep `H` outer to the `M` sticks (the gather
layout); down keeps the `H` sticks outer to `M` (the `nn.Linear` order its persistent matmul
wants anyway — in the gather layout its long `H` rows would stream in short transfers). The
other layout would not alias for either stack. The selected `C` guarantees `H % (C·s) == 0`
before any weights move, and each alias checks the pool's actual device layout before
reinterpreting it.

The two forms differ numerically in one place: the gathered form sums gate/up over `C` fp16
partial products before the activation, so decode rounds up to three more times there than the
persistent form. Down's output slices are concatenated, not summed.

## Compilation Granularity

Under `CompilationMode.STOCK_TORCH_COMPILE`, `compile_for_spyre` compiles each entry of
the model's block `ModuleList` in place via `block.compile(backend="inductor",
fullgraph=True, dynamic=False)`. In place matters: rebinding the list entry to the
`OptimizedModule` that `torch.compile` returns would re-parent the block under an
`_orig_mod` child and rename every parameter, breaking weight save/reload.

Every graph is compiled `dynamic=False` because torch-spyre's Inductor backend rejects
`SymInt` shapes: a compiled graph is specialized to one concrete input shape. This is the
root reason the plugin buckets shapes everywhere — variable request shapes are padded up
to a small fixed set of compiled shapes (the padding masked out), and warmup pre-compiles
every reachable bucket so no request pays an Inductor compile mid-serving. Two shape axes
are bucketed independently: the packed `num_tokens` for the block graph (below) and
`(num_blocks, query_len)` for attention (see [Attention Backend](#attention-backend)).

Blocks are found structurally — a `ModuleList` whose non-`PPMissingLayer` entries own an
`Attention` somewhere, and are not themselves `Attention` layers — so decoder stacks
(`model.layers`) and encoder stacks (`bert.encoder.layer`) are both covered, as are
hybrid Mamba+attention stacks that mix layer classes in one list. A `ModuleList` of bare
`Attention` layers (Zamba2's shared `dpa_list`) is skipped: it is not a block stack. So is any list under a vision tower
(`vision_encoder`, `vision_tower`, `vision_model`, `visual`), which stays eager unless
compiled per encoder budget (see [Vision encoders](#vision-encoders)). Models whose
attention is not a vLLM `Attention` — MLA (DeepSeek, Kimi) — match nothing and fall back to a
whole-model graph.

A vision tower is never compiled as a block stack. A block cannot assemble a constant on
the host: a CPU-resident buffer has no device layout, and layout propagation rejects the
graph. A tower compiles only on the vision encoder mixin below, per token budget, which
builds its per-image constants once per encoder call and hands them to the blocks as
graph inputs. CLIP's tower (`models/clip.py`) runs there, and so does Gemma 4's:
`SpyreGemma4ForConditionalGeneration` (`models/gemma4_mm.py`) rejects video. Upstream's doubling covers the engine's `max_soft_tokens`. Larger
per-request sizes get budgets only when listed in `encoder_cudagraph_token_budgets` (see
[per-request image sizes](../user_guide/configuration.md#gemma-4-per-request-image-sizes));
`TorchSpyrePlatform.validate_request` rejects an image above the largest budget at the
frontend, and the platform raises the encoder cache and compute budget to hold one. Several
images pack into one call only up to the budget covering the engine's own largest image,
since attention spans the whole packed sequence; a larger image runs alone at its own budget.

Blocks of one class share one `forward` code object, so Dynamo traces the first and the
rest reuse that entry; whatever it re-traces hits the Inductor FX graph cache. The
backend compile count is independent of depth, but it is not 1: layer 0 specializes
separately because `residual is None` there, so a Llama-shaped stack yields two
artifacts, and stacks that vary per layer yield more — Gemma 3 alternates sliding-window
and full attention, giving four. A fresh `num_tokens` bucket then costs one block recompile
rather than a whole-model one. For decoder attention, `num_tokens` is the block graph's
only shape dependence: kv-cache length and its block-count buckets live inside
`unified_attention_with_output`, which is opaque to this graph and compiles its own
kernels (see [Kineto profiling](../user_guide/kineto_profiling.md)). Inline rectangular
encoder attention also specializes the block graph by rectangle.

Depth independence relies on vLLM hoisting the per-layer attention name out of the graph,
which needs torch >= 2.11 and `VLLM_USE_LAYERNAME=1`. Without it each block bakes in its
own layer name and compiles separately, which is worse than the whole-model graph; the
runner logs a warning when it detects this. Inductor freezing (enabled by `max_autotune`)
defeats sharing the same way, by folding each block's weights into its own graph.

Embeddings and the final norm sit outside the block list, so no enclosing block graph
covers them. Both stay eager when compilation is off. `lm_head` is never in a block graph either — `compute_logits` is a separate call
on the wrapper — so its projection compiles its own graph, over row widths warmup pads onto (see [Decoder compile buckets](../user_guide/configuration.md#decoder-compile-buckets)).

`SPYRE_COMPILE_GRANULARITY=model` restores the whole-model fullgraph, whose compile cost
grows with layer count.

## Vision encoders

A multimodal architecture gets a compiled, bucketed vision encoder by subclassing its upstream
class with `SpyreVisionEncoderMixin` (`models/_vision_encoder.py`) ahead of it. The mixin implements
upstream's `SupportsEncoderCudaGraph` protocol, so the bucketing is upstream's:
`EncoderCudaGraphManager` picks power-of-two token budgets (or takes
`encoder_cudagraph_token_budgets`), packs a step's images into them, pads the inputs and splits
the output per image. The mixin caps the largest budget at `max_model_len`: an image's encoder
tokens are among its prompt's, so a larger one never reaches the encoder (granite vision, whose
padded tiles can outnumber its placeholders, keeps its own range). `SpyreEncoderGraphManager`
(`v1/worker/spyre_encoder_graph.py`) replaces only capture and replay: capturing a budget
compiles the encoder at that static shape during warmup, and replay uploads the padded
inputs and runs those graphs. Warmup compiles every budget, largest first, after the attention
kernels, so the compile guard covers the vision graphs. Upstream's
`GPUModelRunner._execute_mm_encoder` already sends encoder work through the manager, and
the embedding merge, encoder cache and decoder are unchanged.

![Vision encoder](multimodal-vision-encoder.svg)

Its source is `multimodal-vision-encoder.d2`; regenerate it from `docs/architecture/` with `d2 --layout elk --pad 40 multimodal-vision-encoder.d2 multimodal-vision-encoder.svg`.

Adding a model means one file in `models/` (plus its `_ADAPTED_ARCHS` entry): the subclass
implements the hooks below and nothing in the runner or manager changes. The units follow
upstream: an *image token* is one position of `vision_project`'s output, counted by upstream's token
budgets and `EncoderItemSpec.output_tokens`, and host inputs hold one entry per *patch*,
`patches_per_token` per image token.

| Hook | Required | Purpose | Native Pixtral (`models/pixtral.py`) | Gemma 4 (`models/gemma4_mm.py`) | CLIP (`models/clip.py`) |
|---|---|---|---|---|---|
| `vision_buffers`, `patches_per_token`, `out_hidden_size` | yes | host inputs (fp16, or integer indices) and their padding values; patches per image token; output width | patches, key-padding row, positions; `M²`; text hidden size | patches, one-hot segments, x and y positions; `k²` (pooling kernel); text hidden size | patches (zero class row), positions, one-hot segments (`full` only); the slot (`class`) or 1 (`full`); `projection_dim` |
| `vision_item_tokens(mm_kwargs)` | yes | image tokens per item, for packing into budgets | patches / `M²` per image | valid patches / `k²` per image | 1 (`class`) or `grid² + 1` (`full`) per image |
| `vision_inputs(mm_kwargs)` | yes | host buffers, unpadded; validated against `vision_buffers` | one image's offset-major patches, a zero key-padding row, RoPE positions | valid patches only, offset-major by position; segments; x and y | per image: class row, raster patches, slot padding (`class` only); positions; segments (`full` only) |
| `vision_embed(values)` | yes | graph 1: patches -> block input embeddings and shared block inputs | patch linear, `ln_pre`, `[1, 1, 1, P]` key-padding mask | patch linear plus position embeddings and RoPE, gathered per axis; image mask | patch linear plus class and position embeddings, gathered; `pre_layrnorm` with fp32 statistics; `class`: slots batched `[images, slot, D]` under one key-padding row, `full`: packed under the image mask |
| `vision_blocks()` | yes | graph 2: blocks sharing one artifact | `TransformerBlock`s with `SpyrePixtralAttention` | stock encoder layers, their attention and norm instances switched to Spyre subclasses | `SpyreCLIPEncoderLayer`s with `SpyreCLIPAttention` |
| `vision_project(x, taps)` | yes | graph 3: merge or pool, then project into the text space | projector norm, patch merge, adapter | the `k×k` pool only; the tail runs in `postprocess_encoder_output` | each slot's class row by a one-hot weight (`class` only); `post_layernorm` with fp32 statistics; `visual_projection` |
| `vision_call_block` | no | block call convention (default `block(x, **kw)`) | default | default | default |
| `vision_taps` | no | intermediate hidden states passed to `vision_project` | none | none | none |
| `vision_pad_groups`, `vision_patch_multiple` | no | padding layout and alignment (default: one group per merge offset, 64-wide sticks) | default | default (576 patches at `k = 3`) | 1; the slot (`class`) or 64 (`full`) |
| `vision_max_items_per_call` | no | layout bound on items per encoder call | 1 (so the mask only hides padding) | 63 (one-hot width) | 63: one-hot width (`full`), bound on the largest budget (`class`) |
| `vision_items_limited_by_tokens` | no | limit items per call by budget tokens and `vision_max_items_per_call` (then required) instead of upstream's smallest budget | `False` | `True` | `True` |
| `vision_pack_tokens` | no | packing stops at the budget covering this; larger items run alone (default `None`: up to the largest budget) | default | the engine's largest image | default |
| `vision_modalities` | no | modalities run through the graphs; others go to upstream's `embed_multimodal` | `("image",)` | `("image",)`; video is rejected | `("image",)` |

Two upstream protocol methods are also the extension points for model-specific shapes, used
as upstream models use them: override `postprocess_encoder_output` when placeholder embeddings
differ from the encoder's image tokens (unpadding, newline tokens; its input is already on the
host), and `get_encoder_cudagraph_budget_range` when the processor's largest item is not counted
in the encoder's image tokens. The mixin owns the other protocol methods tied to the layout (replay buffers, item specs,
capture inputs, forward), so an upstream class's own versions of those are always shadowed. `select_encoder_cudagraph_items` and `get_input_modality` come from the
upstream class when it implements the protocol (Gemma 3/4, Qwen-VL), else from the model;
upstream Pixtral and CLIP do not, so their Spyre subclasses write them. Gemma 4
overrides `postprocess_encoder_output` to run its tail on the host in fp32, as upstream does:
the pooler's `sqrt(hidden_size)` scale can leave the fp16 range, so the scale, standardize and
`embed_vision` never run on the card, and its graphs end at the pooled vision hidden size. It
also overrides `get_encoder_cudagraph_budget_range` to compile one budget, the largest image's
(320 at `max_soft_tokens=280`): its processor scales every image to fill `max_soft_tokens`
(235–276 tokens at 280), so a smaller budget would only spare some images their padding, at
the cost of another encoder compile at warmup. Pixtral overrides it to start the doubling at
2048 tokens (`[2048, 3040]` at 1540 px), so smaller images pad up to 2048. The eager
(`enforce_eager`) path runs the same hooks uncompiled. Upstream's processor, weight mapper,
placeholders and `embed_input_ids` are inherited unchanged.

Constraints the layout follows:

- The doubling's largest budget is the largest item the model's upstream processor can produce
  (`MultiModalBudget.mm_max_toks_per_item`, the same number the scheduler's encoder budget
  uses, or the model's `get_encoder_cudagraph_budget_range`), so no item needs a shape
  warmup skipped; user budgets may go above it, and the platform rejects a request image
  above the largest. Each budget's patch count is a whole multiple of `vision_patch_multiple`.
- Patches are **offset-major**: one group per offset inside a merge group, each padded at
  its own tail. The patch merge is then a free view to `[M², tokens, D]`, a batched matmul
  and a sum. Upstream's `unfold` regroup has no lowering, and a `[L, D] → [L/M², M²·D]`
  reshape feeding a matmul cannot be laid out.
- Pixtral encodes one image per call, so its mask is a `[P]` key-padding row (0 for real
  patches, `finfo.min / 2` for padding slots) broadcast over queries. Gemma 4 packs images,
  and its image mask is `segments @ segmentsᵀ` over a one-hot `[L, 64]` segment matrix (the
  last column reserved for padding slots), not a column-minus-row broadcast, which
  torch-spyre cannot lay out.
- RoPE positions are uploaded as integers and cos/sin are gathered on the card from a
  `GatherTable` (placed rows-outermost, as the decoder's RoPE cache is), so the host uploads
  one index per patch. The rotation is a matmul against a constant pair-swap matrix, since a
  64-wide head's 32-wide halves cannot be sliced.
- The encoder output comes back to the host in one copy and is sliced there: device views
  at offsets off the stick read as offset 0 (torch-spyre#3770), and the embedding merge
  runs on the host anyway.
- Tensor parallelism only; `mm_encoder_tp_mode="data"` is rejected.

## Attention Backend

`SpyreAttentionBackend` is the decoder attention backend. It implements paged attention
using pure PyTorch operations (no custom CUDA kernels). The KV cache holds two dense
tensors per layer on Spyre, one each for K and V, both shaped
`[num_blocks, num_kv_heads, block_size, head_size]` — the shape
`SpyreAttentionBackend.get_kv_cache_shape` advertises. It runs a FlashAttention-style
online softmax that iterates over pages without any compact-gather step, reading each
page by indexing the dense tensor with an int32 device tensor (an indirect access, so the
compiled bundle carries a real index rather than a constant slice). A page arrives in the
shape the matmuls want, so no per-page permute runs before them. The transpose moves to
the write instead: a token's KV heads are `block_size` rows apart, so the store is one
`index_copy_` per KV head (`kv_write_index` publishes one index per head) over a source
materialized contiguously first.

| Step | Device | Operation |
|---|---|---|
| 1. Build metadata & masks | CPU → Spyre | The metadata builder reads `query_start_loc`/`seq_lens`, pads each `query_len` and KV block count onto their buckets (the per-sequence kernels usually keep each sequence's own block count instead, see the configuration guide), builds the per-sequence query-row index tables and the additive mask on CPU, then copies them to the device |
| 2. Write new K/V to cache | Spyre | Compiled `index_copy_` scatter, one per KV head, through a row view of the paged cache (fused into one kernel); only the row-index vectors are computed host-side and copied over |
| 3. Page attention | Spyre | Eligible decode rows take a batched kernel, even for one sequence; prefill and ineligible decode rows use the host-driven per-sequence loop. Query rows are gathered on-device: `Q @ Kᵀ · scale` → optional soft-cap → `+ tile_mask` → online softmax → `@ V` |
| 4. Write-back | Spyre | Results are written into the output buffer in-kernel when possible, otherwise by a device-to-device copy |

The compiled kernels themselves — the per-sequence page attention, the batched decode
path, the KV store, and the cache's device layout — live under
`spyre_inference/v1/attention/ops/`; the backend module holds the metadata builder and
the host-side orchestration that calls them. The worker allocates each layer's cache
through its impl (`allocate_pages`), so the shape, the layout and the kernels cannot
disagree.

### Cross-layer KV sharing

A layer with a `kv_sharing_target_layer_name` (gemma-4 E2B / E4B) allocates no cache: the
runner aliases its target's pages in `initialize_kv_cache_tensors`. vLLM adds such a layer to
its target's KV cache group but not to that group's `UniformTypeKVCacheSpecs`, so the
per-layer spec lookup in `initialize_attn_backend` would `KeyError`; the runner hands the
attention backend a copy (`with_kv_sharing_layer_specs`) that maps it to the target's spec,
leaving the retained config's specs, and so its `page_size_bytes`, physical. YOCO fast prefill
(`kv_sharing_fast_prefill`) swaps in an attention backend Spyre does not provide and is rejected.

Because attention kernels are `dynamic=False` too, they are pre-compiled during warmup
rather than lazily on first use: warmup records per-sequence variants from
`SpyreAttnBucketer.variants()`: one per query bucket, at the page count of
`max_model_len`; variants exceeding the allocated page count are skipped.
When the per-sequence page count is dynamic (copied to the device with
`tensor.to(dynamic=...)`), that kernel runs every page count up to it; otherwise every
sequence pads to it. A sliding-window layer records at the pages its window touches instead,
fewer for decode than for the widest query bucket. When prefill gets its own range of
multiples of 8 pages, a prefill variant is traced at that page count rounded up to a
multiple of 8. Failed recordings are logged and compile on first use instead.
For the batched-decode kernel, warmup enumerates its variants, one per num-sequences bucket at the page count of `max_model_len`, or
at the pages a one-token window touches for a sliding-window layer; variants that reach
or exceed the allocated page count are skipped and declined at dispatch. When the chunk count is dynamic too, a num-sequences bucket records
one dynamic variant, at the chunk count of `max_model_len`, that runs every batch, a
single chunk included.

With the shared-slot kernels, the num-sequences buckets up to `S = min(E, max_num_seqs)`
record nothing of their own. A shared-slot chunk has `E` *block slots*, one page each, and each
block slot keeps its own running softmax across chunks. `E` is 64, two pages per core, unless
the layer group's per-card KV heads times head size is too wide for two (`shared_block_slots`),
then 32; each layer group's builder has its own. The per-bucket kernels give every sequence
`32 / bucket` block slots. The shared-slot kernels let the host share them out by length at
every step instead: it picks the fewest chunks `C` that fit the batch and gives each sequence
at least `ceil(blocks / C)` consecutive block slots; the slots left over are dealt evenly to the
sequences that take all `C` chunks, at most one per block. At chunk `c`, a sequence's block slot `k` reads
its block `c * slots + k`. After the last chunk, an `[E, S]` one-hot sums each sequence's
block slots into its output row, as the per-bucket kernel sums a sequence's block slots.
Output rows past the batch copy row 0, so they stay finite.

One dynamic variant serves every batch of up to `S` sequences. Its chunk count runs from one
chunk up to what `S` sequences at `max_model_len` need, or at the pages a one-token window
touches for a sliding-window layer, so one call serves every such batch.
`SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS` (32 by default; `0` or below for none) caps that range, at
no less than one `max_model_len` sequence needs; a batch past it splits into grouped calls
by trips: first fit, longest first, against every call count up to one past it with each
sequence, longest first, joining the call with the fewest pages that still fits it, at the
fewest chunks plus a dispatch's worth per call. Jagged grouping takes that split too when it
runs fewer chunks than grouping by power-of-two block count.

A single step can carry a mix of prefill and decode sequences; each sequence is padded to its
own query bucket (decodes use the length-1 bucket) before dispatch.
Only `--enforce-eager` skips the recording; each attention variant then compiles on first
use.

Under `dynamic=False` the Python loop over a sequence's KV pages is unrolled at trace
time, so a graph holds one copy of the attention body per page and compile time grows
with KV length. The kernels therefore walk that axis with torch-spyre's `for_each_tile`,
leaving one body plus a tile spec, and the same applies to the batched-decode kernel's
walk over block chunks. The kernels carry the online softmax as a
`(tile_max, tile_sum, tile_output)` triple.

### LX-resident pages

Decode rows run the batched decode kernel, even for one sequence. It gathers whole pages,
which stay in the LX scratchpad from the gather to their last use instead of round-tripping
through HBM. The per-sequence loop runs `page_attn_prefill`: batched GQA over the cache, one
whole page per gather, the page transfer amortised over every query row. It also serves the
decode rows batched decode does not take, at query width 1: a cache too small for the
gather, or a one-token row behind spec-decode verify rows, which MRV2 sorts first.

Batched decode's page gather is an `[entries, 1]` subscript, which lowers to `aten.index`;
eager `aten.index` takes only a 1-D index on Spyre (torch-spyre#4334, tracked by
`test_spyre_indirect_page_gather_2d_index`), so attention is always compiled on Spyre,
even under `--enforce-eager` — attention compiles in its own domain, so the rest of the
model still runs eager. Because a narrow query's bmm output axes
(`num_kv_heads * padded_query_len`) cannot fill 32 cores, and filling them would mean
K-splitting a reduction a gather cannot mirror, such an attention compile alone is capped
at 8 cores; `SPYRE_ATTN_MAX_CORES` overrides that. The batched decode kernel's page index is
uploaded one entry per stick, which is what the tiled walk needs.

Residency is a property of the layout plan, not of a result, so it is measured off the
planner's own verdicts. Read those from the allocation — `LifetimeBoundBuffer.address`, where
`None` means HBM — and not from the allocator's `lx_pinning:` debug log, whose `→ lx` is the
default for any buffer the spill-reason dict does not mention, and which never reports a
graph-input clone at all. K's residency needs torch-spyre#4153: `q @ Kᵀ` lowers the
transpose to a restickify, whose cross-frame barrier bars an LX-resident input without
that PR's local-read proof. V is read directly by `probs @ V` and stays resident either
way.

Folding the cache on `(page, kv_head)` would buy batched decode nothing: it divides
`blocks_per_chunk` by `num_kv_heads` and multiplies the chunk trips, which measured roughly
1.5–2x more kernel time across the decode batches and contexts tried.

### FP8 KV cache

`--kv-cache-dtype fp8` (or `fp8_e4m3`) stores the pages as `float8_e4m3fn`, halving KV
memory and the bytes each page read moves. An FP8 model gets it by default:
`TorchSpyrePlatform._resolve_kv_cache_dtype` turns `auto` into `fp8` when the checkpoint's
linears are FP8 (`_has_fp8_weights`) and the head size fills a float8 stick (128). An
explicit `float16` is kept, and `bfloat16` becomes `float16`: upstream accepts the
checkpoint's own 16-bit dtype before the platform forces float16, and the impl only takes
the model dtype. vLLM runs `check_and_update_config` again after the EngineCore handshake,
so each result is a fixed point; rewriting `float16` to `auto` would turn into `fp8` on
that second pass.
Upstream sizes the cache as `uint8` bytes and `allocate_pages` maps that back to e4m3.
The store writes `K / k_scale` and `V / v_scale`, clamped to e4m3's range first because
the float8 cast maps an overflow to NaN, and converts with `spyre.qfp8ch`: a plain `.to`
has no device lowering and falls back to CPU, which writes bytes in sequential order
while the fp8 -> fp16 read expects qfp8ch's order — so the pages are tagged `QFP8CH` in
`head_major_kv_layout`. The two read kernels cast a gathered page back to the model
dtype and apply `v_scale` to the output; `k_scale` is folded into the softmax scale the
impl passes them. The attention math itself stays fp16.

The scales are per-tensor and per-layer, read from the layer's `_k_scale_float` /
`_v_scale_float` (1.0 for a checkpoint without a `kv_cache_scheme`) at model load and
again after `reload_weights`, which re-warms when they change, and passed to the kernels
as Python floats, skipped entirely at 1.0. A KV-sharing layer takes its target's scales. A `[1]` scale tensor would let layers
with different scales share one compiled block, but its broadcast fails torch-spyre's
pointwise layout pass. Baking them in costs one attention variant set per distinct scale
pair at warmup, and one block compile per distinct pair in the model graph: free for a
checkpoint without KV scales, where every layer is 1.0, and up to one per layer for a
calibrated one.

Key constraints:

- **KV length**: not bucketed. Each sequence keeps its own block count within a page range
  up to `max_model_len`, or pads to that count where there is no range (see the
  configuration guide). A sliding-window layer's range ends at the pages its window touches.
- **Query length bucketing**: `[1] + multiples of min(512, max_num_batched_tokens)`
  (consistent tensor shapes for compilation)
- **Num-sequences bucketing** (batched-decode kernel only): powers of two from 1 to
  `max_num_seqs`, not configurable; eligible `(num_blocks, num_seqs)` combinations
  are recorded during warmup. With the shared-slot kernels, only the buckets above `E` (64, or
  32 for a wide KV row) sequences are, since those kernels serve every batch of up to `E`
- **Head size**: Must be a multiple of 64 (128-byte Spyre stick ÷ 2-byte float16)
  — of 128 with an FP8 KV cache (1-byte elements)
- **Block size**: Must be a power of two and a multiple of 64. The default is 128; a
  user-supplied `block_size` is rounded up to the next multiple of 64, and one that is then
  not a power of two is rejected
- **Head configurations**: GQA, MHA (`num_queries_per_kv = 1`) and MQA (`num_kv_heads = 1`)
  are all exercised (`tests/attention/test_spyre_attn.py`)
- **Supported**: sliding-window masking (per layer, so a hybrid stack's full-attention
  layers stay unwindowed) and logits soft-capping
- **Not supported**: ALiBi

### Encoder-only attention

Encoder-only (embedding) models take a separate path. For `ENCODER`/`ENCODER_ONLY`
layers, `TorchSpyrePlatform.get_attn_backend_cls` selects `SpyreEncoderAttentionBackend`
→ `SpyreEncoderAttentionImpl` (both subclass the decoder backend/impl in
`spyre_encoder_attn.py`). This path has **no KV cache** — attention is bidirectional over
the full sequence — so it skips the paged-cache machinery. There is no online-softmax
loop either: a sequence's whole K/V fits one tensor, so nothing forces the block-wise walk
the decoder needs.

Everything hangs off one number, `R = encoder_budget_rows(...)`: the token budget, capped
at 2048, floored at `max_model_len` rounded up to a power-of-two multiple of 64, capped at
what `max_num_seqs` sequences of that length could carry, and finally floored to a whole
multiple of that longest length — which is what makes every declared length divide `R`. **The pooling body is always `R` rows.** Fixing it
is what reduces the attention kernels' cache keys to the sequence shapes alone — both
kernels take the body buffer as an argument, so a varying buffer size would multiply every
attention graph.

On top of that one buffer sit two paths over a single power-of-two length ladder
(`ENCODER_LEN_ALIGNMENT = 64` doubling up to `max_model_len`, rounded up to a power-of-two
multiple of 64 — the same rounding a request's own extent gets, so the ladder declares
exactly the extents a request can be assigned):

1. **Rectangular path** — one rectangle per length, `B = R / L`, so a rectangle is exactly the
   body buffer. The runner pads each sequence to `L` and the batch to `B` in `_preprocess`
   (host-side integer tensors for `input_ids`; a multimodal pooling model's `inputs_embeds`,
   CLIP's, are gathered onto the grid on the device with a host-built index, in MRV2's
   `prepare_inputs_embeds`), so Q/K/V *are* the grid: `_encoder_rect_kernel`
   reshapes, runs one `F.scaled_dot_product_attention`, and stores — no data movement
   inside the layer. For packed-order pooling, `unpad_encoder_grid` compacts the grid
   at a fixed row count so the gather does not specialise per token total. Homogeneous
   CLS pooling instead reads each sequence's first grid row and skips the gather.
2. **Ragged path** — for a batch too wide for any rectangle. Q/K/V stay packed and requests
   are grouped by their own padded extent; `_encoder_fused_kernel` does gather, attend and
   scatter for one group in a single graph, keyed on `(width, extent)`. Request boundaries
   ride in int32 row-index tables, so a card never does offset arithmetic on *shapes* —
   offsets are data. A group wider than the widest declared width is chunked into
   descending powers of two, so every dispatch lands on a warmed pair.

The runner picks between them once per step in `_build_attention_metadata`, through
`plan_encoder_step`, and records the choice as the *type* of `attn_metadata.encoder_plan`
(`EncoderRectPlan` versus a list of `EncoderGroupPlan`). It has to run there rather than
in `forward`: the builder does a D2H read and H2D conversions, which inside a traced
region become graph nodes.

The ragged path always stays behind the opaque `unified_attention_with_output`: it
dispatches once per group, so tracing it in would make the block graph's structure depend on
the step's group multiset. The rectangular path is traced *into* the block graph instead
whenever every encoder layer qualifies — attention compiled, and a head size that fills whole
sticks (`install_encoder` is the only gate). The runner publishes the rectangle's mask
(`publish_encoder_grid`), and the layer's forward reads `(width, extent)` off that mask's
shape, so inductor fuses attention with the projections and the FFN. The rectangle then is
part of the block graph's shape: one block graph per declared rectangle, plus the
opaque-attention one the ragged path runs. An unpadded 32-wide encoder layer and any eager
run keep both paths opaque; pooling models such as granite-30m and MiniLM pad their original
32-wide heads to 64 before construction. Either way path selection is never a branch inside a
compiled region: it is decided before the forward, and the traced graph only sees the shape
it was handed.

Three torch-spyre constraints shape the rest: a compile input's `storage_offset` is a
Dynamo guard (torch-spyre#4449, which closed #3770) and for int32 is still dropped
outright, so rows are gathered with `index_select` rather than sliced — a slice would
either recompile per offset or read the wrong rows; there is no on-device `arange` or `full`, so every index and mask
tensor is host-built and converted separately (one mask for a rectangle, a row table and
a mask per ragged group); and SDPA's
decomposition does `amax` then `exp(scores - max)`, which NaNs a fully masked row — hence
the `finfo.min / 2` mask fill and the single attendable key a batch-pad lane gets.

### Indexed attention

A sparse attention whose indexer keeps a top-k of the cached tokens per query runs as the
dense paged walk under an additive mask ("masked MHA"): no page is skipped, but the
head-major kernels, buckets and recorder serve it unchanged
(`v1/attention/indexed.py`).

- The block graph writes the indexer's per-token inputs to constant-shaped
  `IndexStaging` buffers; `attn_layer` hands them to the opaque attention as
  `extra_inputs` (op `spyre_attention_with_extra_inputs`), which orders those writes
  before the read. A per-token row to store beside the KV pages goes in as `extra_kv`,
  written at the slot itself (`SlotMapping.rows`, published for an impl that sets
  `uses_slot_rows`).
- `SpyreIndexedAttentionImpl` builds each sequence's mask stack (`index_mask`) in
  `_run_page_attn`. A walk no longer than `dense_up_to` tokens keeps every token and skips
  it; batched decode, which builds its mask on the host, runs only while every decode is
  that short. Warmup traces the mask kernel too.
- `ops/topk_threshold.py` finds the k-th score per query row by bisection: `torch.topk`
  takes k <= 128 on Spyre (torch-spyre#5854). Every reduction over the walk is a
  `for_each_tile` loop, so a declared page count serves every walk length. The count is
  carried in fp16 as a multiple of 512 plus a remainder: the device's DLFloat16 holds
  integers exactly only up to 1024, and an fp32 carry sums wrongly.

Qwen4's QSA (`v1/attention/qsa.py`, `ops/qsa_mask.py`) is Qwen3-Next's gated GQA plus an
indexer that keeps the 512 best groups of 4 tokens and the open group's visible tokens.
`SpyreQsaAttention` keeps upstream's weight names. Each token's raw 128-wide index key goes
to a per-layer sidecar `[num_pages, block_size, 128]` addressed by the main attention's
block table; the impl allocates it beside its pages (`allocate_extra_pages`) and the
worker budgets it (`extra_page_bytes`). The mask kernel pools a page's keys with a matmul,
RMS-norms them, ropes them at each group's first position and scores them against the
staged index queries. Up to 2051 tokens QSA is exactly dense attention. Its q/k and
indexer norms run in the activation dtype (`rms_norms_in_activation_dtype`): through the
fp32 IR op, a per-head norm's output reaches the RoPE after it wrong. Text only: a group
is roped at its first token's index, which M-RoPE positions equal without images.

## Encoder / embedding models: compile shape axes

The body always runs at `R` rows. Attention adds one rectangle per declared length on the
rectangular path and one `(width, extent)` pair per group on the ragged one (a *group* being
the requests that share one padded extent, attended together in one call). With
`max_model_len=512`, `max_num_seqs=32` and a 2048-token budget that is four rectangles and
18 group pairs; at `max_num_seqs=4` the group family is empty, since no batch that narrow can
miss the rectangular path.

Where those shapes are compiled depends on whether the rectangular path is traced in (see
above). Opaque, the body compiles once and each rectangle and group pair is its own attention
kernel — 23 shapes in the example above. Traced in, each rectangle is instead its own block
graph, warmed by one dummy run per rectangle (`_warm_encoder_inline_paths`), plus the
opaque-attention block graph whenever a group is reachable; the 18 group pairs remain
attention kernels.

<figure markdown="span">
  ![Encoder target state](encoder-ideal-state.svg){: style="width: 140%; max-width: 1400px; margin-left: -20%" }
  <figcaption>
    Encoder / embedding models under <code>STOCK_TORCH_COMPILE</code>, <strong>ragged path
    only</strong>: attention over the packed list, grouped by each request's padded
    extent. Predates the rectangular path and the single <code>R</code>-row body, so read the
    body bucketing and the warmup sweep as historical; the grouping and the row-index
    tables are still current. Regenerating it needs the <code>d2</code> toolchain.
  </figcaption>
</figure>

## Device Placement Strategy

`SpyreModelRunnerV2` (`v1/worker/spyre/model_runner.py`) subclasses Model Runner V2's
`GPUModelRunner` (`vllm/v1/worker/gpu/model_runner.py`) on `device=cpu`: every MRV2 buffer,
the input batch, block tables and sampling state live on the host, and the runner keeps
the real device as `spyre_device`. MRV2's `torch.cuda` streams and events are replaced by
host placeholders (`device_shims.py`), and every `@triton.jit` kernel MRV2 launches
(batch prep, slot mapping, sampling, rejection) is bound to a csrc/ host op in its place
(`kernels.py`, `csrc/cpu/mrv2_kernels.cpp`), so no Triton and no `vllm._C` is needed.

At load time, `load_model` moves every module except `Attention` scale buffers onto Spyre.
The weight transposes happen before that, in each layer's
`process_weights_after_loading`, while the weights are still on CPU.

`_SpyreModelWrapper` (`v1/worker/spyre/model_wrapper.py`) sits between the model runner and
the model and converts at the call boundary:

- **Input**: CPU `int32`/`int64` tensors → Spyre `int64` (for embedding lookup)
- **Output**: a generative model's hidden states stay on Spyre. Upstream's
  `hidden_states[logits_indices]` is routed through `select_rows`, which gathers the
  sampled rows on Spyre onto a warmed row bucket (the padded sampled-row counts the lm_head
  compiles for, see [Decoder compile buckets](../user_guide/configuration.md#decoder-compile-buckets));
  a decode step whose indices are the
  identity reuses the padded body output with no gather. A pooling model whose pooler
  runs on Spyre keeps its hidden states there too, and the pooler copies back only the
  pooled vectors. Every other output, including the eager decoder's, which has no shape
  bucketer, is converted to CPU
- **`compute_logits`**: projects a gathered row bucket on Spyre directly. Any other
  input, such as a prompt-logprob slice, is padded onto a row bucket on the host and moved
  onto Spyre for the `SpyreParallelLMHead` matmul. Only the logits cross back to the host

`SpyreVocabParallelEmbedding` inherits weight loading and shard arithmetic from upstream
and overrides `forward`. The weight moves to Spyre with the rest of the model, and the
embedding gather runs on-device now that `aten.embedding` has a Spyre kernel
([torch-spyre#420](https://github.com/torch-spyre/torch-spyre/issues/420)) — this
replaces the earlier silent D2H/H2D CPU fallback that copied the full `[vocab, hidden]`
weight on every decode step. When TP>1 the shard mask is applied **on-device**:
`get_masked_input_and_mask` runs once at load to build per-vocab reindex/keep lookup
tables (its int32 subtraction still cannot lower on Spyre), registered
as device buffers; `forward` then gathers through them with `index_select`/`F.embedding`,
applies the keep mask, and `all_reduce`s — all on Spyre, no per-step CPU round-trip.

Hidden states flow on Spyre between decoder layers, with CPU round-trips only for
work that stays host-side: logits indexing for sampling, and the attention metadata the
builder prepares on CPU (slot mapping, the per-sequence index tables and additive mask).
Eligible decode prefixes use batched attention, even at one sequence; otherwise the
per-sequence loop is host-driven control flow, but its query-row gather and kernels run
on Spyre. KV-cache writes and any separate write-back copy stay on-device. RoPE's
rotation-cache gather and the embedding gather also run on-device.

## Host-side sampling

`SpyreLogitsProcessor` hands the sampler CPU logits, so every sampling step runs on the
host, serially between device forwards, through MRV2's own sampler. Its Triton kernels
(temperature, min-p, penalties, logit bias, the Gumbel draw, logprobs, rejection) run as
the csrc/ host ops `kernels.bind()` installs; they match triton-cpu bit for bit
(`tests/mrv2/kernels/`), so a seeded request draws the same tokens either way.

Top-k / top-p is the one sampling step `kernels.bind()` replaces with something other than
a port: MRV2's `apply_top_k_top_p` sorts the full `[batch, vocab]` logits, which at a 262k
vocabulary is a large share of each decode step. `spyre_apply_top_k_top_p` takes its place
at both call sites. With the filter ops loaded, `apply_top_k_top_p_kernels` masks in place.
Top-k keeps every tie with the k-th value and does not sort. Top-k together with top-p
sorts those survivors and cuts top-p exactly on them, so a k near the vocabulary size is
close to a full sort. Top-p alone, including a row whose k is disabled in a mixed batch,
uses vLLM's approximate CPU kernel: the kept set can differ from a full sort by a few
boundary tokens, and it does not drop below the requested probability mass. Without those
ops, top-k uses `topk`, top-k with top-p uses `apply_top_k_top_p_sort_free`, and top-p
alone sorts.

The filters live in `csrc/cpu/topk_topp_sampler.cpp`, with the vector exp in
`csrc/cpu/cpu_fast_exp.hpp`. They are built with CMake from `setup.py`, together with the
MRV2 host ops, over the `cpu_types_{x86,vsx,vxe}.hpp` SIMD headers copied unchanged from
vLLM, so x86, POWER and s390x all get vector code. x86 ships an AVX512 build (`_C`) and an
AVX2 fallback (`_C_AVX2`). `v1/sample/sampling_kernels.py` loads `_C` when
`torch.cpu.get_capabilities()` reports `avx512_f`, `avx512_vl`, `avx512_bw` and
`avx512_dq`, and `_C_AVX2` when it reports `avx2` and `fma3` but not that set.
AVX512F alone is not enough: the build also uses VL, BW and DQ. The check ignores
`ATEN_CPU_CAPABILITY`, so pinning ATen's dispatch level keeps the extension.
The ops register under the fixed `_spyre_C`
namespace rather than `TORCH_EXTENSION_NAME`, so the two builds share one op name and
cannot collide with a vLLM `_C` in the same environment. If the extension is missing or
fails to import, the import logs a warning and the worker refuses to start: the MRV2 host
ops have no Python fallback.

## Transformers backend

When `model_impl="transformers"`, `register_ops` swaps vLLM's `TransformersForCausalLM`
for `SpyreTransformersForCausalLM` (`spyre_inference/transformers_backend.py`). vLLM's
stock Transformers backend still handles model creation, weight loading, attention
routing, the KV cache, and scheduling, and its fusers replace HF's linear/norm/GLU
modules with vLLM layers — which the OOT registrations above then pick up automatically.

The subclass covers what upstream leaves to HF's module code. There is no RoPE fuser, so
HF's `rotary_emb` survives and would derive cos/sin inside the forward from int64
`position_ids`, a cast torch-spyre cannot lower. It is replaced with a precomputed
`[max_model_len, 2, 2, head_dim/2]` rotation cache — built on the host and moved to the
device before compile, leaving only an `index_select` in the graph — plus an
`apply_rotary_pos_emb` that applies the 2×2 rotation by multiply-and-reduce rather than
HF's `rotate_half` slicing. That rotation still views a head as two halves, so here the
platform widens `head_dim` to the next 128-multiple, not the native path's 64-multiple. The
weight passes in `head_pad.py` are shared with the native path and pad Q/K interleaved, so
this backend only has to rebuild the rotation cache at the pre-pad frequencies.

`RMSNorm` and `GemmaRMSNorm` run upstream `forward_native`, or `F.rms_norm` in the
activation dtype where the model file opts in, compiled as their own graph wherever no
block graph encloses them, which is the final norm after the last block; eagerly that norm
launches one Spyre program per op. Because the fusers key on class names, the OOT registry covers the fused norms
(`SpyreTPAwareRMSNorm`, `SpyreTPAwareGemmaRMSNorm`) too.

## Distributed (TP)

`TorchSpyrePlatform.get_device_communicator_cls` returns `SpyreCommunicator`, a
`DeviceCommunicatorBase` override in
`spyre_inference/distributed/spyre_communicator.py`. The installed `libspyre_comms.so`
now implements `barrier`, `broadcast`, `send`/`recv`, list-form `allgather`, `gather`,
and `allreduce`; only `reduce` remains a throw-stub, and torch-spyre's spyreccl
backend still stubs `_allgather_base` (so `dist.all_gather_into_tensor` doesn't work).

`SpyreCommunicator` therefore overrides:

- **`all_reduce`** — uses the functional `_c10d_functional.all_reduce`, which torch-spyre
  lowers to `spyre::all_reduce_async` inside a compiled graph and which runs eagerly via
  `libspyre_comms` outside one, so one code path serves both modes.
- **`all_gather`** — inside a compiled graph the functional collective lowers to
  `spyre::all_gather_async` and stays on device; eager keeps native list-form
  `dist.all_gather`, because the functional entry point (`allgather_into_tensor_coalesced`)
  is rejected outside a graph. CPU tensors route through the gloo half of the multi-backend
  `cpu:gloo,spyre:spyreccl` group.
- **`reduce_scatter`** — raises; it is not on the TP forward path.

`gather` is not overridden — it works natively via `libspyre_comms`. The
`tests/probes/test_spyre_comms_native_probes.py` xfail-strict suite is the canonical
signal: when a probe flips green, delete the corresponding override or workaround.

The worker (`SpyreWorkerV2`) inherits directly from vLLM's `Worker` (gpu_worker), not
`CPUWorker` — Spyre needs none of the CPU-specific init (NUMA binding, host-RAM
profiling). Data and pipeline parallelism (`data_parallel_size > 1` or
`pipeline_parallel_size > 1`) are rejected in `check_and_update_config`.

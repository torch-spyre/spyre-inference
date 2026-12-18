# RFC: FP8 routed experts on Spyre (Gemma 4 26B-A4B FP8)

| Field | Value |
|---|---|
| Status | Draft |
| Authors | Rehan Khan ([@R3hankhan123](https://github.com/R3hankhan123)), Dilip B ([@dilipgb](https://github.com/dilipgb)), Rishika Kedia ([@rishikakedia](https://github.com/rishikakedia)) |
| Created | 2026-11-23 |
| Updated | 2026-12-07 |
| Discussion | [#1803 — docs(rfc): FP8 routed experts on Spyre (Gemma 4 26B-A4B FP8)](https://github.com/torch-spyre/spyre-inference/pull/1803) |
| Upstream | [vllm-project/vllm#68968 — \[MoE\]\[FP8\] Let out-of-tree platforms register FP8 MoE experts](https://github.com/vllm-project/vllm/pull/68968) (merged); [vllm-project/vllm#70295 — \[MoE oracle\]\[1/N\] Move weight conversion onto the experts classes for the FP8 oracle](https://github.com/vllm-project/vllm/pull/70295) (merged). Upstream work with Michael Goin and Felix Marty (vLLM) |
| Related | `SpyreFp8LinearKernel`; FP8 KV cache default ([#1804](https://github.com/torch-spyre/spyre-inference/pull/1804)); FP8 paged attention ([#1858](https://github.com/torch-spyre/spyre-inference/pull/1858)); [torch-spyre#5178](https://github.com/torch-spyre/torch-spyre/issues/5178) (batched QFP8WT copies) |

## 1. Motivation

The unquantized Gemma 4 26B-A4B runs on Spyre at TP=4, and dense FP8 layers run too:
`SpyreFp8LinearKernel` loads checkpoint FP8 directly into QFP8WT and runs `spyre.scaled_mm`. An FP8
checkpoint of the MoE model still cannot load:

1. vLLM v0.34.0's FP8 MoE oracle has no out-of-tree path. Off CUDA and ROCm,
   `select_fp8_moe_backend` returns `Fp8MoeBackend.NONE` with no experts class, and
   `_init_moe_kernel` asserts on the missing class.
2. spyre-inference's MoE backend implements only the unquantized method;
   `configure_spyre_moe_layer` rejects quantized experts.

The routed experts hold most of the model's parameters. Dequantizing them to fp16 at load would run,
but gives up what FP8 buys this model: half the expert weight memory and half the expert weight
bytes read per decode step.

This RFC describes running the routed experts in FP8:

1. **Register Spyre's experts with vLLM's FP8 oracle.** vLLM now lets an out-of-tree platform name
   its own MoE experts (vllm#68968) and prepare their weights at load (vllm#70295). Both are merged
   and ship in v0.35.
2. **Store each expert stack as a QFP8WT pool,** the layout `batchmatmulfp8` reads its weight in,
   copied straight from the checkpoint's FP8 bytes.
3. **Run both Spyre MoE forward forms on `scaled_bmm` / `scaled_mm`,** with the activation
   quantized per token in the graph, as vLLM's reference math does.

The design is model-agnostic. Gemma 4 supplies only its `SpyreMoERecipe`, as it does for fp16.

## 2. Goals and non-goals

### Goals

- Load and serve
  [`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic)
  at TP=4 on `SpyreModelRunnerV2`, with routed experts stored and multiplied in FP8.
- Keep vLLM's FP8 MoE flow upstream: its quant methods load and normalize the checkpoint as on GPU.
  Spyre supplies only an experts class, selected by the oracle.
- No Spyre-specific code in vLLM and no vLLM patch in spyre-inference.
- Match vLLM's reference quantization numerics (`QuantFP8.forward_native`).
- No model-runner change, no new warmup buckets and no environment switch. Selection is by the
  oracle, overridable with vLLM's `--moe-backend`.
- Name each torch-spyre change the design depends on, with a repro.

### Non-goals

[Out of scope and follow-ups](#10-out-of-scope-and-follow-ups) lists the follow-ups these become.

- Block-scaled FP8 experts (`weight_block_size`), online `--quantization fp8`, an FP8 router, and
  bf16 models.
- Expert parallelism, DP>1 and EPLB; Spyre rejects them for every MoE.
- Half-filled FP8 sticks. The intermediate dim is padded to a whole 128-wide FP8 stick (§3.2).
- Moving the unquantized Spyre MoE onto an experts class.

## 3. Background: the pinned upstream contracts

**Version basis.** spyre-inference main
[`98a75ac2`](https://github.com/torch-spyre/spyre-inference/tree/98a75ac24e475f682ad6f4590b12607fbd225ea5)
pins `vllm[grpc]>=0.34.0,<0.35`, locked to tag `v0.34.0`
([`62d4bc3c7e`](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)),
and torch-spyre
[`7460c2f6`](https://github.com/torch-spyre/torch-spyre/tree/7460c2f66f9439ad89a1b042433e6faeb11bc43a).
The upstream hooks are checked at vLLM `v0.35.0rc2` (`c165201797`). These are source checks, not
hardware qualification.

Notation: `E` is the number of experts, `H` the hidden size, `I` the expert intermediate size per
rank, `T` the token count of a step, padded to its bucket.

### 3.1 Target checkpoint

Google publishes no FP8 release of this model. The target was produced by LLM Compressor
`model_free_ptq` with the `FP8_DYNAMIC` scheme:

| Property | Value |
|---|---|
| Format | compressed-tensors, `float-quantized` |
| Weights | FP8 e4m3, static, symmetric, **per output channel** (`kFp8StaticChannelSym`) |
| Activations | FP8 e4m3, **dynamic per token** (`kFp8DynamicTokenSym`) |
| Quantized | every text-decoder `Linear`; the experts are 30 layers × 128 experts × 3 × 2816 × 704 ≈ 22.8B parameters |
| Kept bf16 | `router.proj`, embeddings, `lm_head`, the vision tower |
| vLLM method | `CompressedTensorsW8A8Fp8MoEMethod` (experts), `CompressedTensorsW8A8Fp8` (dense linears) |

The dense FP8 linears already run through `SpyreFp8LinearKernel`. This RFC covers only the routed
experts.

### 3.2 MoE shapes

| Dim | Value | Per rank at TP=4 | Stick fit |
|---|---|---|---|
| hidden `H` | 2816 | 2816 | 22 FP8 sticks of 128; even, so QFP8WT K-pairs fit |
| experts `E` | 128 | 128 (TP shards I, not E) | leading dim, outside the stick |
| top-k | 8 | 8 | |
| expert intermediate `I` | 704 | 176 | padded to 256, two whole FP8 sticks |
| layers | 30 | 30 | |

Per rank, `w13` is `[128, 352, 2816]` and `w2` is `[128, 2816, 176]`, with fp32 scales
`[128, 352, 1]` and `[128, 2816, 1]`. The `w13` scale shards with I; the `w2` scale is per output
channel of H and is not sharded.

The pad from 176 to 256 leaves 31% of each expert's intermediate lanes zero at TP=4. The design keeps
whole sticks rather than asking torch-spyre to fill half of one: a 64-wide FP8 strip would fight the
128-byte stick every FP8 op is built around. At TP=2, `I` = 352 pads to 384, 8%.

### 3.3 Load path in vLLM v0.34.0

For a per-channel checkpoint, `CompressedTensorsW8A8Fp8MoEMethod.process_weights_after_loading`
does no math on the weights:

1. `normalize_e4m3fn_to_e4m3fnuz`: ROCm only.
2. `process_fp8_input_tensor_strategy_moe`: static input scales only; skipped for dynamic.
3. `process_fp8_weight_tensor_strategy_moe`: per-tensor weights only; skipped for channel.
4. `convert_to_fp8_moe_kernel_format`: per-backend layout conversion. The results replace the
   layer's parameters through `replace_parameter`, which re-registers on a shape or type change.
5. `_init_moe_kernel` → `make_fp8_moe_kernel`, then `fused_experts.keep_constants(layer)` (new in
   v0.34; a no-op for experts that keep no derived tensors).

At v0.34.0, step 5 asserts on Spyre: the oracle selected no experts class.

spyre-inference builds vLLM with `VLLM_TARGET_DEVICE=empty`, so no `torch.ops._C` or
`torch.ops._moe_C` op exists. A format that reaches a C op at load fails before any Spyre code runs:

| Checkpoint format | Load-time op | Loads on Spyre's vLLM build |
|---|---|---|
| compressed-tensors channel × dynamic token (**target**) | none | **Yes** |
| compressed-tensors per-tensor, static or dynamic | step 3 requantizes w1/w3 to their max scale via `ops.scaled_fp8_quant` → `_C.static_scaled_fp8_quant` | No; needs U2 |
| `quant_method: fp8` (`Fp8MoEMethod`), not block-scaled | same requantization | No; needs U2 |
| block-scaled 128×128 | none, but `SpyreFp8Experts` rejects it | No; out of scope |
| online `--quantization fp8` | `ops.scaled_fp8_quant` per expert | No; out of scope |

`SpyreFp8Config` (`spyre_inference/quantization/fp8.py`) already avoids the requantization for
dense `quant_method: fp8` linears; it leaves `RoutedExperts` to upstream's `Fp8MoEMethod`.

### 3.4 vLLM's FP8 MoE forward, and the Spyre replacement

On CUDA the oracle picks a modular experts class such as `TritonExperts`. Each step, next to what
`SpyreFp8Experts` runs instead:

| # | Step | vLLM op (CUDA) | Math | Spyre | torch-spyre |
|---|---|---|---|---|---|
| 1 | Router logits | `GateLinear` | `proj(rmsnorm(x) · H^-½ · scale)` | unchanged fp16 path | supported |
| 2 | Routing | `gemma4_fused_routing_kernel_triton` | softmax over 128, top-8, renormalize, × `per_expert_scale[e]` | recipe routing on device; `per_expert_scale` folded into the `w2` scale (§6.2) | supported |
| 3 | Input quant | `_C.dynamic_per_token_scaled_fp8_quant` | `s_x = max(amax(x_t)/448, 1/(448·512))`, `x8 = sat_e4m3(x/s_x)` | `quantscalepertokenfp8` + `qfp8ch`, once per layer | supported |
| 4 | Token sort | `_moe_C.moe_align_block_size` | sort (token, expert) pairs, pad to block M | none: gathered reads by index, persistent loops over experts | not needed |
| 5 | GEMM1 | `invoke_fused_moe_triton_kernel` | `(x8 · w13_e) · s_x[t] · s_w13[e, n]` | `scaled_bmm` (gathered) / `scaled_mm` in `for_each_tile` (persistent); fp16 epilogue | T2, T3 |
| 6 | Activation | `_C.gelu_tanh_and_mul` | `gelu_tanh(gate) · up` | fp16 elementwise | supported |
| 7 | Intermediate quant | `_C.dynamic_per_token_scaled_fp8_quant` | as step 3, on `[T·8, I]` | per-token quant in the graph | supported |
| 8 | GEMM2 + route weight | same kernel, `MUL_ROUTED_WEIGHT` | `(a8 · w2_e) · s_a[t] · s_w2[e, h] · w_route[t, e]` | `scaled_bmm` / `scaled_mm`; epilogue × route | T2, T3 |
| 9 | Top-k reduce | `_moe_C.moe_sum` | sum over 8 experts | weighted sum / loop accumulator | supported |

Consequences:

- **Every forward op is replaced; none is ported.** Steps 3–9 are Triton or vLLM C kernels, so
  `SpyreFp8Experts` is monolithic, sets `expects_unquantized_inputs`, and owns steps 2–9. v0.34's
  pre-quantized MoE input (`accepts_quantized_input`, `x_scale`) applies only to block-scaled
  experts that accept quantized input, so it never reaches Spyre.
- **Quantization numerics follow `QuantFP8.forward_native`**: per-token amax / 448, minimum scale
  1/(448·512), saturating cast. The minimum matters on Spyre: zero-padded token rows in a
  stick-aligned bucket would otherwise get scale 0 and quantize to NaN.
- **Scales are fp32 on GPU and fp16 on Spyre.** Channel weight scales sit well inside fp16's range.
  The activation-scale floor is subnormal in fp16, which affects only rows that are all near zero.

### 3.5 Model runner

spyre-inference has one model runner, `SpyreModelRunnerV2`, its port of vLLM's MRV2; the V1 runner
was removed in #1725. MRV2's MoE-specific hooks cover DP, EP all-to-all, EPLB and microbatching,
which Spyre rejects, so FP8 experts change no runner code (§6.4).

## 4. FP8 matmul contract and current torch-spyre

### 4.1 QFP8WT expert pools

QFP8WT packs a `[K, N]` weight in `[2, 64]` sticks: K in pairs, N in strips of 64, two strips per
128-element FP8 stick. Its batched device order is
`[outer batch] [N-strip] [last batch] [K/2] [stick]`. For an expert pool `[E, K, N]` that is
`[N-strip] [E] [K/2] [stick]`: one expert's matrix is not contiguous, its strips are `E·K/2` sticks
apart.

| Ask | Status at `7460c2f6` | Needed by |
|---|---|---|
| T1. Load a 3-D expert stack into one QFP8WT pool | Copy **supported** (#5178, §4.2). Missing: a `model_utils` helper, and a test that a host-copied rank-3 pool is a correct `scaled_bmm` weight | §6.2 |
| T2. Views of a gathered QFP8WT pool | `index_select` along E **supported**. A chunk view `[T, K, N] → [T·c, K/c, N]` that splits K (`K/c` even) is **untested**; an N-block view (gate/up out of one w13 pool) is optional | gathered form, §6.3 |
| T3. Tile a stored QFP8WT pool in `for_each_tile` | **Untested.** Loop-invariant FP8 operands and operands quantized in the body work; no loop has tiled a stored QFP8WT tensor. Request: tile size 1 (or `Gather`) along E, keeping the arrangement | persistent form, §6.3 |

Fallbacks, if an ask cannot be met: for T2, gather an fp16 copy and run `qfp8wt` per step; for T3,
run prefill through the gathered form. Both are correct and cost bandwidth; neither is silent. The
experts class picks the form by bucket, and an unsupported combination fails at warmup.

### 4.2 T1: how torch-spyre#5178 loads 3-D expert stacks

[torch-spyre#5178](https://github.com/torch-spyre/torch-spyre/issues/5178) was written for the FP8
KV cache, but it changed the general QFP8WT host↔device conversion in
`torch_spyre/csrc/spyre_mem.cpp`. An expert stack `[E, K, N]` has the same shape as a paged cache
`[num_blocks, K, N]`, so the expert load inherits it:

1. **Leading batch dims.** Rank 2–4 tensors are accepted. The copy emits one
   `DataConversionStrideInfo` per `[K, N]` matrix, so one call copies all E matrices.
2. **Per-matrix device offsets.** Each matrix's offset comes from the allocation's batch geometry,
   so a whole-stack copy places every expert in the interleaved order of §4.1.
3. **Views honored.** The destination view's storage offset and strides are used, so
   `pool[e].copy_(host_e)` lands on expert e. A view that does not start on a whole `[K, N]` matrix
   is rejected instead of written to the wrong place.
4. **Non-contiguous host tensors.** Host elements are read through the host tensor's strides. The
   checkpoint stores `[E, N, K]`; a `.transpose(-2, -1)` view goes straight into the copy.

What #5178 does not settle:

- **Copy vs compiled order at rank 3.** A compiled `spyre.qfp8wt` defaults to
  `qfp8wt_dim_order(3)`, `[E] [N-tile] [K] [stick]`, and layout propagation may reorder it when a
  matmul reads the tensor. No test yet feeds a host-copied 3-D pool to `scaled_bmm`.
- **Python helper.** `_dma_to_spyre_fp8_kernel` asserts `weight.ndim == 2`, and
  `dma_moe_expert_weight_to_spyre` is fp16 only. Until torch-spyre adds an FP8 counterpart,
  spyre-inference allocates the pool with `spyre_empty_with_layout` and copies into it.
- **Coverage.** #5178's tests use KV-cache shapes; expert shapes such as `[128, 2816, 256]` have not
  run on hardware.

## 5. Proposed architecture

![Spyre FP8 MoE architecture](figures/spyre-fp8-moe-arch.svg)

Diagram sources: [D2](figures/spyre-fp8-moe-arch.d2), [Mermaid](figures/spyre-fp8-moe-arch.mmd).

vLLM owns checkpoint loading, scale normalization, backend selection and the modular-kernel
plumbing. spyre-inference owns one experts class, its weight layout and its two forward forms, all
inside the existing MRV2 load, KV sizing and warmup steps. torch-spyre owns the QFP8WT layout,
copies and FP8 matmul lowering.

Per layer:

1. **Load** (once): vLLM loads and normalizes the checkpoint; the oracle selects `SpyreFp8Experts`;
   its `prepare_fp8_weights` copies each FP8 stack into a QFP8WT pool and returns fp16 scale stacks.
2. **Forward** (each step): route on the device; quantize the activation once per token; run gate/up,
   the activation, a per-token requantize and down, in the gathered form for decode and the
   persistent form for prefill; reduce over the top-8.

## 6. Component design

### 6.1 Upstream: out-of-tree MoE experts in the FP8 oracle

Two merged vLLM PRs, both first released in v0.35.0rc0, give an out-of-tree platform what this
design needs. The work was done with Michael Goin and Felix Marty; it is platform-neutral, mentions
no Spyre code, and resolves the FP8 oracle's TODO asking for plugin registration, which the TPU
plugin can use too.

[vllm#68968](https://github.com/vllm-project/vllm/pull/68968) (merged 2026-11-27) adds named
out-of-tree backends:

```python
# vllm/platforms/interface.py
@classmethod
def get_moe_backends(cls) -> dict[str, type["FusedMoEExperts"]]:
    """Out-of-tree MoE backends by `--moe-backend` name, in the priority
    order used by `auto`. Names are lowercase with underscores and must not
    reuse an in-tree backend's."""
    return {}
```

- `MoEKernelOracle` gains `oot_backend`, `get_oot_backends()` and `select_oot_backend()`. The FP8
  oracle sets `oot_backend = Fp8MoeBackend.OOT` and consults it before in-tree selection.
- `--moe-backend auto` tries each registered class through `is_supported_config`; the first that
  accepts wins. If all reject, one warning lists each name and reason, and selection falls through
  to the in-tree path, which still returns `NONE` off CUDA and ROCm.
- An explicit `--moe-backend <name>` must support the layer or raise. `MoEBackend` becomes
  `InTreeMoEBackend | str`, validated against both sets.

[vllm#70295](https://github.com/vllm-project/vllm/pull/70295) (merged 2026-12-01) moves FP8 weight
conversion onto the experts classes. `convert_to_fp8_moe_kernel_format(experts_cls, layer, ...)` now
calls the selected class's optional static `prepare_fp8_weights`:

```python
# vllm/model_executor/layers/fused_moe/oracle/fp8.py (v0.35)
prepare = getattr(experts_cls, "prepare_fp8_weights", None)
if prepare is None:
    return w13, w2, w13_scale, w2_scale
return prepare(layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale)
```

Every FP8 MoE method (`Fp8MoEMethod`, compressed-tensors W8A8, ModelOpt, online, Quark) passes its
selected class and replaces its parameters with what comes back. Spyre registers one backend:

```python
@classmethod
def get_moe_backends(cls):
    return {"spyre": SpyreFp8Experts}
```

Neither PR is in v0.34.0, the current pin. The implementation lands with the v0.35 bump; no
backport patch is carried on v0.34.

**U2 (optional).** `process_fp8_weight_tensor_strategy_moe` requantizes w1 and w3 to their shared
max scale through `ops.scaled_fp8_quant`, which has no fallback without `_C`. Quantizing through
`QuantFP8(static=True, group_shape=GroupShape.PER_TENSOR)`, whose `forward_native` is exact torch
math, would remove it. U2 is not on the target's path and is raised only when a per-tensor FP8 MoE
checkpoint becomes a target.

### 6.2 `SpyreFp8Experts` and weight preparation

A `FusedMoEExpertsMonolithic` subclass: it takes router logits and routes on the device, like the
existing Spyre MoE. It sets `expects_unquantized_inputs = True`, so the no-DP/EP prepare step passes
fp16 activations through.

| `is_supported_config` piece | Accepts |
|---|---|
| device | Spyre |
| quant scheme | FP8 e4m3 per-channel weights × dynamic per-token activations (target). Per-tensor weights with per-tensor activations are accepted, but load only after U2. Never block-scaled |
| activation | the activations Spyre recipes implement (`gelu_tanh`, `swigluoai`) |
| parallel config | TP only: no EP, DP, PCP, SP or EPLB |
| routing | custom (recipe) routing, top-k softmax, fp16 logits |

**Weight preparation runs in `prepare_fp8_weights`**, after vLLM's own normalization (§3.3, step
4):

1. Split w13 into gate and up, transpose each to `[E, K, N]` as views, and zero-pad the TP-sharded
   I to a whole FP8 stick (176 → 256). Padding stays inert: padded gate/up columns are zero and meet
   zero rows of the down stack.
2. Copy each FP8 stack directly into a QFP8WT device pool (T1). No fp16 copy is made.
3. Convert scales to fp16 `[E, 1, N]` stacks. Fold the recipe's per-expert down scale into the `w2`
   scale through a new recipe hook, `prepare_down_scale`. It is exact because Gemma's
   `per_expert_scale` multiplies the down projection's output per expert. An FP8 layer whose recipe
   only defines `prepare_down_weight` is rejected.
4. Return the pools and scale stacks. Gate and up travel as one w13 pool if an N-block view lowers
   (T2), otherwise as two pools on the layer.

The checkpoint FP8 parameters are released once replaced, so nothing moves twice in
`move_model_to_spyre`, the same contract `SpyreFp8LinearKernel` relies on. The pools are the layer's
parameters, not derived tensors, so `kept_constants` stays empty.

`SpyreMoERunner` calls `quant_method.apply_monolithic`, which reaches `SpyreFp8Experts.apply`
through `FusedMoEKernel`. `configure_spyre_moe_layer` accepts a layer whose FP8 method selected
`SpyreFp8Experts` and still rejects other quantized methods.

### 6.3 Forward forms

![Spyre FP8 expert forward](figures/spyre-fp8-moe-forward.svg)

Diagram sources: [D2](figures/spyre-fp8-moe-forward.d2), [Mermaid](figures/spyre-fp8-moe-forward.mmd).

The activation is quantized once per layer. The forms and their dispatch are the fp16 MoE's:

- **Gathered (decode).** Reads each selected expert by index and runs one batched matmul per
  projection: `scaled_bmm(x8, gate[idx])`, `[T·c, 1, H/c] × [T·c, H/c, I]`. The chunk view splits
  K, which QFP8WT packs in pairs, so `_derive_moe_chunks` gains an even `H / c` constraint for FP8
  (T2). Scale gathers reuse the fp16 `[E, 1, N]` gather already used for biases.
- **Persistent (prefill).** `for_each_tile` over E with tile size 1. Every token meets every expert,
  weighted by its route column. Gate/up on `x8` is a loop-invariant FP8 operand; the down projection
  on `a8`, quantized in the body, is supported since the FP8 attention P·V fix. The weight operands
  are tiles of a stored QFP8WT pool (T3).

`SpyreMoERunner` traces stick-multiple token counts into the block graph, which is the persistent
form. Other counts go through the opaque `moe_forward` op and its compiled regions.

### 6.4 MRV2 integration

No runner code changes:

- **Load.** `_SpyreModelLoaderWrapper.load_model` wraps vLLM's loader in
  `prepare_moe_layers_on_threads()`. `prepare_fp8_weights` runs inside vLLM's
  `process_weights_after_loading`, so FP8 layers get the threaded preparation. Leaving the context
  waits for every layer and re-raises the first failure.
- **KV cache sizing.** The runner sizes the KV cache from free device memory after load. The direct
  copy leaves no transient fp16 copy to shrink it.
- **Warmup.** `warmup.plan` runs MRV2's `_dummy_run` at every token bucket, which routes dummy
  tokens to experts, so every FP8 block graph and gathered region is traced before serving. The FP8
  forms add no buckets, but each traced shape compiles FP8 kernels, so startup time is tracked.
- **Startup checks.** `_reject_unsupported_v2_features` needs nothing new; `is_supported_config`
  already refuses EP, DP and EPLB.

### 6.5 Selection and configuration

Selection is automatic: with `--moe-backend auto`, the default, the oracle tries `spyre` first on
Spyre. `--moe-backend spyre` forces it and fails loudly if the layer is unsupported. No environment
variable or Spyre-specific flag is added.

```bash
vllm serve RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic --tensor-parallel-size 4
```

## 7. Implementation plan

1. Bump vLLM to v0.35 (develop against `v0.35.0rc2` until it is released). This is the first pin
   with vllm#68968 and vllm#70295.
2. `SpyreFp8Experts` registration, selection and rejections; `prepare_fp8_weights` building pools
   through the direct QFP8WT copy; the recipe's `prepare_down_scale`. First card gate: a host-copied
   pool gives correct `scaled_bmm` results (T1).
3. The gathered decode form with the FP8 chunk constraint, or its fallback if T2 fails on the card.
4. The persistent prefill form, or prefill through the gathered form if T3 fails on the card.
5. Gemma 4 FP8 end to end at TP=4, the model config entry, and the serving comparison against the
   unquantized model.

Steps 3 and 4 run on a card as soon as step 2 lands; those runs show whether T2 and T3 need
torch-spyre changes at all. Dependency pins change only in implementation PRs with matching builds
and hardware qualification. This RFC adds no runtime code.

## 8. Compatibility

- **Other FP8 MoE checkpoints** with per-channel weights and dynamic per-token activations need only
  a `SpyreMoERecipe`. Per-tensor checkpoints load after U2. Block-scaled checkpoints fall back to
  `Fp8MoeBackend.NONE` with a logged reason, not a wrong answer.
- **Unquantized MoE** keeps its current path through `UnquantizedMoeBackend.OOT`, unchanged.
- **FP8 KV cache and FP8 attention** are independent of the experts. An FP8 checkpoint gets an FP8
  KV cache by default (#1804), decided by the KV-cache configuration, not here.
- **Padded token rows.** v0.34 routes CUDA-graph padding rows to a skip sentinel in Gemma 4's Triton
  routing. Spyre's recipe routing is separate: padding rows still route to experts, their outputs are
  discarded, and the activation-scale floor keeps them finite.
- **KV offloading** (`upstream-connector-port.md`) is unaffected: experts do not touch KV pages.
  Smaller expert pools leave more device memory for KV blocks.

## 9. Alignment with the working prototype

| Component | State | Remaining |
|---|---|---|
| vLLM hooks | Merged: vllm#68968, vllm#70295 (v0.35.0rc0+), with oracle tests in `tests/kernels/moe/test_moe_kernel_oracle.py` | The v0.35 bump |
| torch-spyre `7460c2f6` | Batched QFP8WT copies, QFP8WT-preserving `index_select`, `scaled_bmm` on gathered pages, FP8 in `for_each_tile` on loop-invariant and in-body operands | T1–T3 (§4.1) |
| spyre-inference | none yet | all of §6.2–§6.4 |

No hardware test has run for this design. The FP8 KV-cache tests exercise the torch-spyre evidence
above, not expert pools.

## 10. Out of scope and follow-ups

torch-spyre asks this design depends on:

| Ask | Issue | What | Needed for |
|---|---|---|---|
| T1 | to be filed | An FP8 `model_utils` loader for `[E, K, N]` stacks, and a test that a host-copied rank-3 QFP8WT pool is a correct `scaled_bmm` weight | Weight preparation, §6.2 |
| T2 | to be filed | A K-split chunk view (and optionally an N-block view) of a gathered QFP8WT pool as a `scaled_bmm` weight | Gathered decode form |
| T3 | to be filed; possibly related to [torch-spyre#6741](https://github.com/torch-spyre/torch-spyre/issues/6741) | `for_each_tile` over a stored QFP8WT pool along E, tile size 1 or `Gather` | Persistent prefill form |

Other follow-ups:

- Block-scaled FP8 experts, online `--quantization fp8`, an FP8 router, bf16 models.
- U2, until a per-tensor FP8 MoE checkpoint becomes a target.
- Moving the unquantized Spyre MoE onto an experts class registered through `get_moe_backends`.
- Documentation: `SpyreFp8Experts` in `docs/architecture/index.md`; the FP8 checkpoint in the
  supported-model table.

## 11. Acceptance criteria

These are implementation gates, not results for this docs-only PR. Hardware tests run one at a time
on a shared card.

### Selection and load

- [ ] On Spyre, the target checkpoint selects `spyre`. Block-scaled, bf16, EP and DP configurations
  fall back to `Fp8MoeBackend.NONE` with a clear reason.
- [ ] A random FP8 `[E, K, N]` stack copied into a QFP8WT pool, whole and per expert, gives
  `scaled_bmm` results matching a CPU reference. A device-to-host round trip returns the same bytes.
- [ ] After load, the experts' device memory equals the FP8 pools plus the fp16 scale stacks, with
  no fp16 weight copy left to shrink the KV cache.
- [ ] Folding `per_expert_scale` into the `w2` scale matches the fp16 recipe's
  `prepare_down_weight` result within FP8 rounding.

### Numerics and forms

- [ ] In-graph activation quantization matches `QuantFP8.forward_native`, including the minimum
  scale on zero-padded rows (no NaN).
- [ ] FP8 variants of the gathered and persistent tests in `tests/models/test_gemma4_moe.py` match a
  CPU reference that dequantizes the FP8 weights and emulates activation quantization, within about
  2% relative, as in the FP8 attention tests.
- [ ] Every warmup bucket compiles. An unsupported form fails at warmup, not in serving.

### Serving

- [ ] `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` at TP=4 passes `tests/e2e/test_model_quality.py`
  under the existing FP8 decoder rules, against the unquantized sibling's references.
- [ ] A serving benchmark against unquantized Gemma 4 26B-A4B at the same config, reported as %
  change: expert weight memory (target about half), decode TPOT, prefill TTFT, and startup time
  split into load and warmup.
- [ ] No failed requests in any leg.
- [ ] The unquantized MoE path and non-MoE FP8 models are unchanged.

## 12. References

**spyre-inference (main `98a75ac2`):**

- `spyre_inference/platform.py`: `TorchSpyrePlatform`, where `get_moe_backends` is added.
- `spyre_inference/v1/worker/spyre/`: `SpyreModelRunnerV2`; `load.py` holds
  `_SpyreModelLoaderWrapper`; `warmup.py` holds `plan`.
- `spyre_inference/moe.py`: `SpyreMoERunner`, `SpyreMoERecipe`, `prepare_moe_layers_on_threads`,
  `_derive_moe_chunks`, `configure_spyre_moe_layer`.
- `spyre_inference/models/gemma4.py`: the Gemma 4 recipe, `prepare_down_weight`.
- `spyre_inference/custom_ops/fp8_linear_kernel.py`: `SpyreFp8LinearKernel`.
- `spyre_inference/quantization/fp8.py`: `SpyreFp8Config`.

**vLLM [v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) (the pin):**

- `vllm/model_executor/layers/fused_moe/oracle/{base,fp8}.py`: `MoEKernelOracle`,
  `select_fp8_moe_backend`, `convert_to_fp8_moe_kernel_format`.
- `vllm/model_executor/layers/fused_moe/modular_kernel.py`: `FusedMoEExperts`,
  `FusedMoEExpertsMonolithic`, `expects_unquantized_inputs`, `keep_constants`.
- `vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w8a8_fp8.py`,
  `vllm/model_executor/layers/quantization/fp8.py`: FP8 MoE methods.
- `vllm/model_executor/layers/quantization/utils/fp8_utils.py`: `process_fp8_weight_tensor_strategy_moe`.
- `vllm/model_executor/layers/quantization/input_quant_fp8.py`: `QuantFP8.forward_native`.
- `vllm/model_executor/models/gemma4.py`: Gemma 4 routing.

**vLLM [v0.35.0rc2](https://github.com/vllm-project/vllm/tree/c165201797):** `Platform.get_moe_backends`
([#68968](https://github.com/vllm-project/vllm/pull/68968)); `prepare_fp8_weights` dispatch in
`convert_to_fp8_moe_kernel_format` ([#70295](https://github.com/vllm-project/vllm/pull/70295));
`docs/design/plugin_system.md`.

**torch-spyre (pinned [`7460c2f6`](https://github.com/torch-spyre/torch-spyre/tree/7460c2f66f9439ad89a1b042433e6faeb11bc43a)):**

- `torch_spyre/csrc/spyre_mem.cpp`: batched QFP8WT data-conversion info.
- `torch_spyre/_inductor/propagate_layouts.py`: `qfp8wt_dim_order`, `_qfp8wt_stl`.
- `torch_spyre/model_utils.py`: `_dma_to_spyre_fp8_kernel`, `zeros_qfp8wt`,
  `dma_moe_expert_weight_to_spyre`.
- `torch_spyre/_inductor/wsr/for_each_tile.py`: `for_each_tile`, `Gather`.
- `tests/inductor/test_fp8_paged_attention.py`: QFP8WT batch transfer, slice copy, gather and
  `scaled_bmm` tests.

**Related designs:** [FP8 paged attention](https://github.com/torch-spyre/spyre-inference/pull/1858)
(#1858); [Port the upstream KV Connector experience](upstream-connector-port.md).

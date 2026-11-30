# RFC: FP8 paged attention on Spyre

| Field | Value |
|---|---|
| Status | Draft |
| Authors | Rehan Khan ([@R3hankhan123](https://github.com/R3hankhan123)), Dilip B, Rishika Kedia |
| Created | 2026-11-25 |
| Updated | 2026-11-30 |
| Discussion | [#1858 — docs(rfc): FP8 paged attention on Spyre](https://github.com/torch-spyre/spyre-inference/pull/1858) |
| Tracking | [#1230 — \[Feature\]\[FP8\]: Implement Paged Attention with FP8 Tensors](https://github.com/torch-spyre/spyre-inference/issues/1230) |
| Related | FP8 KV cache ([#1146](https://github.com/torch-spyre/spyre-inference/pull/1146)); FP8 KV cache default ([#1804](https://github.com/torch-spyre/spyre-inference/pull/1804)); [torch-spyre#5178](https://github.com/torch-spyre/torch-spyre/issues/5178) (QFP8WT K cache primitives); vLLM FP8 attention backends |

## 1. Motivation

An FP8 checkpoint on Spyre runs its linear layers in FP8 (`SpyreFp8LinearKernel`, on
`spyre.scaled_mm`) and, since [#1804](https://github.com/torch-spyre/spyre-inference/pull/1804), stores its KV cache in FP8 by default. Attention still
computes in fp16: each page is gathered from the FP8 cache, cast to fp16 inside the page
loop, and both matmuls run in fp16. The FP8 cache halves KV memory and the bytes each page
read moves, but attention gets no FP8 compute.

This RFC describes running attention's matmuls on `batchmatmulfp8`:

1. **Q·Kᵀ in FP8, with K read as stored.** The K cache moves to QFP8WT, the layout
   `batchmatmulfp8` reads its second operand in, so a gathered K page feeds the matmul with
   no cast or requantize.
2. **P·V in fp16 first, in FP8 later.** P·V stays in fp16 until V can also be read as
   stored; all-FP8 attention follows a QFP8WT V cache.
3. **Per-row Q and P scales, not vLLM's static ones.** Spyre's matmuls accumulate in fp16
   only, and under vLLM's static scales the raw dot products overflow that accumulator.

A local prototype shows that running both matmuls in FP8 over the current QFP8CH cache
is much slower than fp16 attention: every page is cast and requantized to QFP8WT on every
step. Storing K in QFP8WT removes that cost for K. Doing so under vLLM's paged KV cache,
where decode appends one token at a time to a partly filled block, needs a store design
that torch-spyre's own QFP8WT tests do not cover.

> **torch-spyre tests paged FP8 attention at one query row only**
>
> **Every torch-spyre test of FP8 Q·Kᵀ on a paged QFP8WT cache uses one query row (M = 1)
> and one page. No test covers M > 1 against a gathered paged cache: prefill, chunked
> prefill, GQA folded into rows, or batched decode. Every shape this design runs is
> untested upstream.** See [§4.3](#43-torch-spyres-paged-attention-kernels) and ask A5.

## 2. Goals and non-goals

### Goals

- Run Q·Kᵀ on `batchmatmulfp8` with the K page read as stored: no cast, no requantize.
- Keep P·V in fp16 in this phase, with V cast to fp16 as on main.
- Keep the KV cache's memory footprint, block accounting and per-layer scales unchanged, so
  vLLM's KV cache sizing, the hybrid-group page overlay and offload connectors keep working.
- Keep numerics within the existing FP8 attention tests' bar: relative error under 10%
  against the fp16 read of the same cache.
- Name each torch-spyre change the design depends on, with a repro.

### Non-goals

[Out of scope and follow-ups](#11-out-of-scope-and-follow-ups) lists the follow-ups these become.

- vLLM's static FP8 attention scales (`q_scale`, `p_scale = 256`): their raw dot products
  overflow Spyre's fp16 accumulator.
- A QFP8WT V cache.
- FP8 attention output (vLLM's `output_scale` fused into the next linear's input quant).
- Sliding-window layers, encoder attention, and `block_size` values that do not fill an
  FP8 stick. These keep the fp16 path over the FP8 cache, as today.

## 3. Background: the pinned upstream contracts

Notation: `T` is the number of tokens a step writes to the KV cache, prefill and decode,
padded to the step's token bucket. `KV` is the number of KV heads per card, `Q` the query
heads per KV head, `D` the head size and `BS` the block size (`block_size`), in tokens. `NB`
is the number of K blocks a step's store rewrites.

### 3.1 The FP8 KV cache on main

`SpyrePagedKVCache` holds two dense tensors per layer, `k_pages` and `v_pages`
(`spyre_inference/v1/attention/backends/spyre_attn.py`). Both are head-major:

| Tensor | Shape | Device layout (`head_major_kv_layout`) |
|---|---|---|
| `k_pages`, `v_pages` | `[num_blocks, KV, block_size, head_size]` | `[num_blocks·KV, block_size, head_size/128, 128]`, QFP8CH |

QFP8CH and QFP8WT are both `float8_e4m3fn` storage; they differ only in how the device
arranges the bytes. QFP8CH keeps plain rows, 128 FP8 values per stick. QFP8WT is the matmul
weight arrangement, two K rows packed per stick, and is the only layout `batchmatmulfp8`
reads as its second operand. So K and V are both FP8 in the cache on main and in this
design; "V cast to fp16" below means the gathered page is cast inside the kernel, not that
V is stored in fp16.

The store (`reshape_and_cache_kernel`) writes `K / k_scale` and `V / v_scale`, clamped to
±448 and converted with `spyre.qfp8ch`, as one `index_copy_` per KV head into row views of
the pages (`kv_slot_views`, `kv_write_index`). The per-head index is required.
A head-major page puts a token's KV heads `block_size` rows apart, so the store needs one row
id per (token, head). The simplest store would flatten the source `[T, KV, D]` to
`[T · KV, D]` and write every head with one `index_copy_` over a 1-D index, but torch-spyre
cannot merge the token and head axes into one row axis: the flattened source fails with
`UnalignedStickSplit`. So the store runs per head, on the `[T, D]` slice `key[:, h]`, and each
head needs its own `[T]` index. Kept as one tensor, those indices are a 2-D `[KV, T]` table
with one row per head, uploaded once per step. Indexing with a row of that table, `table[h]`,
hits
[torch-spyre#3851](https://github.com/torch-spyre/torch-spyre/issues/3851): a row of a 2-D
index is followed for its first int32 stick only (32 entries), so every head drops the tokens
past the 32nd. A short-token test passes while a long prefill writes the wrong rows. Main
therefore builds one 1-D `[T]` index per head (`kv_write_index`).

A 1-D index is a buffer of its own, starting at offset 0, so it is read whole: the store is
correct at any token count without waiting for a fix to torch-spyre#3851. The cost is `KV` index uploads per step,
shared by every layer (`SlotMapping.publish`), where a working 2-D table would be one, and
`KV` `index_copy_` calls per K and per V in each layer. The flattened store above would make that
one call each, once torch-spyre can merge the two axes. At decode each call scatters a few rows, so
the saving is a few small ops per layer, and in this design it applies to the V store only:
the QFP8WT K store rewrites whole blocks.

The read kernels (`page_attn_prefill_kernel`, `batched_decode_kernel`) gather pages with
`index_select` or a 2-D subscript, cast them to fp16 (`k_page.to(q.dtype)`), and run both
matmuls in fp16 inside a `for_each_tile` page loop. `_read_scales` folds `k_scale` into the
softmax scale, and `v_scale` is applied to the output.

An FP8 cache needs `head_size % 128 == 0`. [#1804](https://github.com/torch-spyre/spyre-inference/pull/1804) makes it the default for an FP8 model
(`TorchSpyrePlatform._resolve_kv_cache_dtype`); `--kv-cache-dtype float16` opts out.

### 3.2 vLLM's FP8 attention math

vLLM keeps per-layer `_q_scale`, `_k_scale`, `_v_scale` and `_prob_scale` on each
`Attention` layer, filled by `BaseKVCacheMethod.process_weights_after_loading`
(`vllm/model_executor/layers/quantization/kv_cache.py`). `q_scale` falls back to
`k_scale`. With `x8 = fp8_e4m3(clamp(x, -448, 448))`:

| Step | vLLM | Where |
|---|---|---|
| KV write | `K8 = fp8(K / k_scale)`, `V8 = fp8(V / v_scale)` | `reshape_and_cache_flash` |
| Q quant | `Q8 = fp8(Q / q_scale)`, once per forward | `Attention.forward`, `QuantFP8(static=True)` |
| Scores | `S = (Q8 · K8ᵀ) · (softmax_scale · q_scale · k_scale)` | Triton `score_scale`; FlashAttention `q_descale`, `k_descale` |
| P·V | `acc += fp8(P · 256) · V8 / 256` (128 for the other FP8 types) | `kernel_unified_attention_2d` |
| Output | `O = acc / L · v_scale` | `value_scale` / `v_descale` |

The GPU accumulates in fp32 and applies every scale before rounding. Spyre accumulates
in fp16 only, FP8 matmuls included, so every partial sum has to stay under 65504. A backend that does
not quantize Q dequantizes K and V and runs both matmuls in fp16 instead;
spyre-inference main is that case today.

## 4. FP8 matmul contract and current torch-spyre

### 4.1 Matmul primitives

| Op | Shapes | Lowering |
|---|---|---|
| `spyre.scaled_mm` | `[M, K] @ [K, N]`, 2-D only | `BATCH_MATMUL_FP8_OP` |
| `spyre.bmm_fp8` | `[*b, M, K] @ [*b, K, N]` (one or two equal batch dims), or `[B, M, K] @ [K, N]` | `BATCH_MATMUL_FP8_OP` |
| `spyre.scaled_bmm` | as `bmm_fp8`, plus per-tensor `scale_a`, `scale_b` | `bmm_fp8`, then the scale multiplies |

Constraints the design has to live with:

- **Both operands must be `float8_e4m3fn`.** The lowerings reject an fp16 operand
  ([torch-spyre#6203](https://github.com/torch-spyre/torch-spyre/issues/6203), [#6221](https://github.com/torch-spyre/torch-spyre/issues/6221)). There is no fp16 × fp8 matmul, so "fp16 P × fp8 V" means
  casting V to fp16 and running an fp16 bmm. `scaled_mm` is the same device op as
  `bmm_fp8`, 2-D only, so it offers nothing for P·V that `bmm_fp8` does not.
- **Operand layouts.** The first operand must be quantized by `quantize_fp8_with_scale`
  (QFP8CH); a bare `qfp8ch` leaves `batchmatmulfp8` no layout it can read. The second
  operand must be QFP8WT (`spyre.qfp8wt` or `quantize_weight_fp8_with_scale`).
- **Accumulation is fp16.** `batchmatmulfp8` has no fp32 accumulator, so the raw dot
  product, and every partial sum on the way to it, must fit fp16's 65504. The scales are
  applied after the fp16 output (`scaled_bmm_decomp`,
  `torch_spyre/_inductor/decompositions.py`), and no scale applied afterwards, as a
  multiply or in an epilogue, can recover a sum that already overflowed.
- **No broadcast of a size-1 batch dim.** A KV head's query groups cannot share a K page by
  broadcasting, so the kernels fold them into the row axis.

### 4.2 QFP8WT K cache primitives (torch-spyre#5178)

[torch-spyre#5178](https://github.com/torch-spyre/torch-spyre/issues/5178) (merged 2026-11-23, in the pinned rev) adds what an FP8 Q·Kᵀ reading the
cache directly needs:

- `torch_spyre.model_utils.zeros_qfp8wt(shape)`: a zero-filled float8 tensor in QFP8WT. For
  a K cache `[num_blocks, KV, D, block_size]` the device layout is
  `[num_blocks, KV, D, 1, block_size]`: leading dims outermost, then the
  `[K = D, N = block_size]` matrix the second matmul operand needs.
- QFP8WT element-arrangement propagation through `index_copy_` (scatter) and
  `index_select` (gather), so a gathered page reaches `scaled_bmm` as QFP8WT.
- QFP8WT sticks are 2-D: 2 K rows × 64 N columns, laid out `[N/64][K/2]`. A copy into a
  QFP8WT buffer "must address whole K-row pairs and whole 64-column groups"
  (`TestFp8Qfp8wtSliceCopy`).

There is no QFP8WT → fp16 conversion: `fp8todl16`, behind `dequantize_fp8_with_scale`,
reads QFP8CH.

### 4.3 torch-spyre's paged attention kernels

torch-spyre has no paged attention kernel in the library, at the pinned rev or at its main
(`c0a0729d`, 2026-11-28). Its paged attention exists as test kernels, which show which
primitives compile but are not serving kernels:

- **SDPA over gathered pages** (`tests/inductor/indirect_access/test_gather_attention.py`):
  fp16 only. K and V are gathered by slot from a `[pool, H, D]` cache
  (`k_cache[slots]`), permuted, and passed to `F.scaled_dot_product_attention`. Batched
  decode (`test_sdpa_batch_decode_b4`) is an expected failure ([torch-spyre#6336](https://github.com/torch-spyre/torch-spyre/issues/6336), [#4760](https://github.com/torch-spyre/torch-spyre/issues/4760)).
- **FP8, dequantize strategy** (`tests/inductor/test_fp8_paged_attention.py`):
  `TestFp8PagedAttentionDecode`, `TestFp8MultiBlockDecodeOnlineSoftmax`,
  `TestFp8PrefillAttentionEndToEnd` and `TestFp8HeadMajorPagedAttention`. Pages are
  gathered, dequantized with `dequantize_fp8_with_scale` (`fp8todl16` × scale), and both
  matmuls run in fp16.
- **FP8, direct-matmul strategy** (same file): `TestFp8KvCacheWriteQFP8WT` and
  `TestFp8KvCacheQFP8WTDecodeEndToEnd`. K is QFP8WT and Q·Kᵀ runs on `scaled_bmm`; V is
  dequantized for an fp16 P·V.

The direct-matmul test is one compiled graph that fills a K block and decodes against it:

```python
k_perm = k.permute(1, 2, 0).contiguous()                  # [KV, D, BS]
sk = torch.amax(torch.ops.spyre.quantscalepertokenfp8(k_perm))
k_fp8 = torch.ops.spyre.quantize_weight_fp8_with_scale(k_perm, sk)
k_cache.index_copy_(0, block, k_fp8.unsqueeze(0))         # whole block, [1] index
...
k_4d = k_cache.index_select(0, block).squeeze(0).unsqueeze(1)    # [KV, 1, D, BS], QFP8WT
scores = torch.ops.spyre.scaled_bmm(q_fp8, k_4d, out_dtype=torch.float16)
scores = scores * sq * sk_block * attn_scale
```

Compared with this design:

| | torch-spyre: dequantize | torch-spyre: direct FP8 | This design |
|---|---|---|---|
| Idea | FP8 is storage only: every page is converted back to fp16 before any math | K is stored in the layout the FP8 matmul reads, so Q·Kᵀ runs in FP8 on the page as stored | Direct FP8, with vLLM's per-tensor scales, a `for_each_tile` page loop, batched decode and appends into partial blocks |
| Kernel | test kernels | test kernel | `page_attn_prefill_kernel`, `batched_decode_kernel` |
| K cache | token-major `[blocks, BS, KV, D]`, QFP8CH | head-major, transposed `[blocks, KV, D, BS]`, QFP8WT | head-major, transposed `[blocks, KV, D, BS]`, QFP8WT |
| V cache | token-major, QFP8CH | token-major, QFP8CH | head-major `[blocks, KV, BS, D]`, QFP8CH |
| Scales | per token and KV head, in scale caches | K per block, V per token | per tensor (`k_scale`, `v_scale`) |
| K write | `quantize_fp8_with_scale`, row `index_copy_` | whole block, `index_copy_(0, [1])` | touched blocks rewritten whole |
| K read | gather, `dequantize_fp8_with_scale` | gather, as stored | gather, as stored |
| Q·Kᵀ | fp16 | `scaled_bmm` | `scaled_bmm` |
| P·V | fp16 | fp16 | fp16; `scaled_bmm` once V is QFP8WT |
| Page loop | Python loop, unrolled | one block | `for_each_tile` |
| GQA | `[KV, gqa, D]` | `gqa = 1` | groups folded into rows |
| Query rows per matmul | 1 at decode; 4 and 16 at prefill | 1 | prefill chunk; at decode, sequences × GQA groups |
| Sequences per call | one | one | prefill one; decode batched |
| Append to a partial block | — | — | yes |

spyre-inference main differs from the last column only in K: a head-major QFP8CH page,
written one token row at a time and cast to fp16 for an fp16 Q·Kᵀ.

> **Coverage gap: one query row, one page**
>
> **Every direct-FP8 test of a gathered QFP8WT page (`TestFp8ScaledBmmQKT`,
> `TestFp8KvCacheWriteQFP8WT`, `TestFp8KvCacheQFP8WTDecodeEndToEnd`) uses one query row, Q
> `[KV, gqa, 1, D]`, against one page of a 4-page cache.** The prefill tests with 4 and 16 rows
> dequantize K first, so their matmul is fp16. `scaled_bmm` itself handles more rows: its
> standalone tests (`tests/inductor/fp8/scaled_bmm_common.py`) include granite FP8 prefill
> Q·Kᵀ at 29 and 41 rows, but on plain tensors, with no cache and no gather. No test runs an
> FP8 P·V over a paged V, and the standalone P·V cases still fail when the contraction is
> below one stick ([torch-spyre#6437](https://github.com/torch-spyre/torch-spyre/issues/6437)) or not a multiple of 128 ([torch-spyre#6079](https://github.com/torch-spyre/torch-spyre/issues/6079)).
>
> This design's matmuls have more than one row in both kernels, since it folds GQA groups
> and decode sequences into the row axis, **so none of its shapes is tested in torch-spyre.**
> The closest test is `test_fill_and_decode_in_separate_graphs`: it fills the cache in one
> graph and reads it as an input of a second, the setup of
> [torch-spyre#6808](https://github.com/torch-spyre/torch-spyre/issues/6808), and passes at one row, `gqa = 1` and one page.

What carries over from the test kernels, and what does not:

- **The direct-FP8 read carries over.** A QFP8WT K page gathered on dim 0 feeds
  `scaled_bmm` as stored. This design uses that read in both serving kernels, at the batch
  shapes they already hold.
- **Their scale scheme does not.** Per-token and per-block scales need fp16 scale caches
  the size of the KV cache's token dimension (the V one padded to 64 elements per token for
  a stick-aligned scatter), a scale gather per page, and a dequantize per page. vLLM's
  scales are per tensor, and main already folds them into the softmax scale and the
  output, which costs nothing per page. A per-block K scale also forces a block to be
  requantized whenever a new token raises its amax, re-rounding every token already in it.
- **Their loop does not.** A Python `for b in range(num_blocks)` is unrolled at trace time
  and compiles one graph per page count; their prefill concatenates every block and runs
  one softmax. The serving kernels use `for_each_tile`, so one compiled body serves every
  length with an online softmax; [torch-spyre#5907](https://github.com/torch-spyre/torch-spyre/issues/5907) made FP8 bmm work inside it.
- **Their writes are not enough for serving.** Every write in those tests either fills a
  whole block or scatters QFP8CH rows. vLLM's decode appends one token to a partly filled
  block, which for QFP8WT needs the K store's read-back or a new torch-spyre op.
- **One detail does carry over.** Scattering a strided per-head column slice loses QFP8CH,
  so a store's source rows must be contiguous. Main's store already materializes its source
  with an elementwise pass, for the fused-QKV view; the QFP8WT K store's source is a
  contiguous token-major view.

## 5. Proposed architecture

FP8 attention lands in two stages. An impl flag per matmul, set at construction and passed
to both read kernels, selects it:

| Stage | `fp8_qk` | `fp8_pv` | Q·Kᵀ | P·V |
|---|---|---|---|---|
| Main today: fp16 math | off | off | fp16 bmm, K page cast to fp16 | fp16 bmm, V page cast to fp16 |
| This RFC: FP8 Q·Kᵀ | on | off | `scaled_bmm`, K page as stored | fp16 bmm, V page cast to fp16 |
| Eventually: all FP8 | on | on | `scaled_bmm`, K page as stored | `scaled_bmm`, V page as stored |

This RFC ships the second row. P·V moves to FP8 only once V is stored in QFP8WT
([torch-spyre#6810](https://github.com/torch-spyre/torch-spyre/issues/6810)): until then an
FP8 P·V has to cast and requantize every V page, plus a row reduction and a quantize of P,
where fp16 P·V adds only the V cast main already does. Both flags follow the cache and the
block size; there is no environment switch.

`fp8_qk` is on for a float8 cache whose `block_size` is a multiple of 128 (the default). A
64-wide page lowered to wrong values in the prototype, so such a cache keeps the fp16 path.
The K cache layout follows the same condition, so the allocator and the kernels cannot
disagree.

Per step, for an FP8 layer:

1. **Store** (traced into the block graph, before attention): V as on main; K by rewriting
   the blocks the step touches, whole, in QFP8WT.
2. **Prefill / batched decode** (`for_each_tile` over pages): Q quantized once before the
   loop; each K page gathered and fed to `scaled_bmm` as stored; online softmax in fp16;
   P·V in fp16, on V cast to fp16 as on main.
3. **Output**: `v_scale` applied once, as on main.

## 6. Component design

### 6.1 QFP8WT K cache

When `fp8_qk` is on, K pages are allocated as QFP8WT
`[num_blocks, KV, head_size, block_size]`, the layout `zeros_qfp8wt` builds. V pages
keep main's head-major QFP8CH layout.

| | K pages | V pages |
|---|---|---|
| Shape | `[num_blocks, KV, D, block_size]` | `[num_blocks, KV, block_size, D]` |
| Device size | `[num_blocks, KV, D, 1, block_size]` | `[num_blocks·KV, block_size, D/128, 128]` |
| Element arrangement | QFP8WT | QFP8CH |
| Layout helper | `qfp8wt_k_layout` (`ops/layout.py`) | `head_major_kv_layout` |
| Allocation | `torch_spyre.model_utils.zeros_qfp8wt` | `torch.empty(..., device_layout=...).zero_()` |

A K page has the same number of bytes in either layout, and the block dimension stays
outermost and dense. `allocate_pages` and `view_pages` take the geometry per tensor
(`_page_geometry(..., key=True)`), so vLLM's KV cache sizing (`uint8` spec, one byte per
element) and the hybrid-group page overlay (`view_pages`, same bytes per block in every
page shape) are unchanged. `_k_pages_qfp8wt(spec)` decides the layout from the spec alone:
`dtype == uint8` and `block_size % 128 == 0`, the impl's `fp8_qk` condition.

### 6.2 K store: whole-block rewrite

A QFP8WT write must cover whole 2 × 64 sticks, and one decode token is one column of
a page, so a token cannot be scattered into its K page. The store rewrites whole blocks, as
[torch-spyre#5178](https://github.com/torch-spyre/torch-spyre/issues/5178)'s fill does, but only the blocks the step writes
(`reshape_and_cache_wt_kernel`, `ops/reshape_and_cache.py`):

```python
v8 = quantize_kv(value, v_scale, v_rows.dtype)            # V: unchanged, per-head rows
for h, idx in enumerate(v_index):
    v_rows.index_copy_(0, idx, v8[:, h])

k = clamp(key / k_scale, -448, 448)                        # [T, KV, D], model dtype
old = read_qfp8wt(k_pages.index_select(0, blocks), eye)    # [NB, KV, D, BS], exact
rows = old.permute(0, 3, 1, 2).reshape(NB * BS, KV * D)    # token-major
rows = rows.index_copy(0, token_rows, k.reshape(T, KV * D))
new = rows.reshape(NB, BS, KV, D).permute(0, 2, 3, 1)      # [NB, KV, D, BS]
k_pages.index_copy_(0, blocks, to_qfp8wt(new))             # whole blocks, dim 0
```

- **Read-back.** With no QFP8WT → fp16 op, `read_qfp8wt` multiplies by an FP8
  identity: `bmm_fp8(I8, page)`, with `I8` the `[D, D]` identity quantized per row (scale
  1.0, so exactly 1.0 in e4m3) and expanded to the page's batch dims. Each output is one
  e4m3 value times 1.0, exact in fp16.
- **Token placement.** Each token's `[KV · D]` row replaces one row of the token-major
  view, the row-scatter pattern the V store already uses. Placing tokens with a one-hot
  built from an outer comparison of two 1-D index vectors does not compile: no stick layout
  serves both vectors.
- **Scale.** Per-tensor `k_scale`, as on main. Values already in the block are exact e4m3
  and are rewritten unchanged.
- **Static shapes.** `NB = min(T, T // block_size + max_num_seqs)`: a block is rewritten
  only if a token lands in it, and a sequence's tokens fill whole blocks plus at most one
  partial block. The bound depends only on the token bucket `T`. `kv_write_index`
  builds, on the host, the `[NB]` block ids (padded with the null block 0, whose contents
  are never read) and each token's row `slot · block_size + offset` among them. The store
  compiles once per token bucket, like main's. The `[D, D]` identity is a per-device
  constant.
- **Cost.** Decode rewrites about one block per sequence per step: one identity `bmm_fp8`
  of `[NB, KV, D, D] @ [NB, KV, D, BS]`, a row scatter and a `qfp8wt`. This replaces a
  requantize of every K page on every step.

The store returns `k_pages` as the attention op's ordering dependency, as the row view did
on main.

### 6.3 Read path

Both kernels gather the K page in its stored shape and call
`fp8_qk_wt_page(q8, q_mult, k_page)`, which is `scaled_bmm(q8, k_page) · q_mult` with no
transpose, cast or `qfp8wt`:

- `batched_decode_kernel`: `k_pages[page_ids].reshape(entries, KV, D, block_size)`, with
  `q8` of shape `[entries, KV, Q, D]`.
- `page_attn_prefill_kernel`: `index_select(0, page)` and the existing group and batch
  reshapes, with `q8` holding a KV head's query groups folded into rows,
  `[(page_group,) KV, Q · L, D]`.

V is cast to fp16 for P·V, as on main. An FP8 P·V over today's QFP8CH V cache would cast
and requantize every V page with `qfp8wt`, which is why it waits for a QFP8WT V cache.

> **Blocked by [torch-spyre#6808](https://github.com/torch-spyre/torch-spyre/issues/6808): a gathered QFP8WT page loses its arrangement before `batchmatmulfp8`**
>
> **Both kernels' Q·Kᵀ and the K store's read-back fail to compile.** The cache comes from
> `zeros_qfp8wt` and is a graph input; after `index_select(0, ...)` the page no longer
> carries QFP8WT when work division runs, and `_cost_model_matmul_planner`
> (`work_division.py`) raises a bare `StopIteration` from a `next()` with no default:
>
> ```python
> k_page = k_pages.index_select(0, page_idx)    # k_pages: zeros_qfp8wt [NB, KV, D, bs]
> scores = torch.ops.spyre.scaled_bmm(q8, k_page, out_dtype=torch.float16)
> ```
>
> All 24 compiled device variants of `test_spyre_attn_fp8_kv_cache` fail this way (both
> P·V modes, unit and per-tensor scales, decode and prefill, single and batched, mixed and
> padded-KV); the 22 CPU variants pass. `decode_single` fails too, so one page is enough.
> `propagate_layouts.py` already passes a gathered QFP8WT page through for the N == 1
> matmul; the batched path needs the same, and a `batchmatmulfp8` with no QFP8WT operand
> should be rejected with a message instead of a `StopIteration`.
>
> torch-spyre's own `test_fill_and_decode_in_separate_graphs` reads a gathered QFP8WT page
> from a cache that is a graph input and passes, at one query row, `gqa = 1` and one page
> (see §4.3). Until #6808 is fixed, FP8 Q·Kᵀ does not run on the card and attention stays
> on the fp16 path.

### 6.4 Scaling

Q, and in the all-FP8 stage P, are scaled per row to their own amax (`quantscalepertokenfp8(x, 1.0)`, then
`quantize_fp8_with_scale`), and the row scale is applied to the fp16 output; Q's is
multiplied into the softmax scale first. With K values up to 448 and Q in `[-1, 1]`, a dot
product at head size 128 stays under `448 · 128 = 57344`, inside the fp16 accumulator. The
bound grows with the head size: at 256 it is 114688, so a 256 head size needs Q scaled to
`[-0.5, 0.5]`. Once P·V is in FP8, P is scaled the same way, so its bound is
`448 · block_size`.

Q is quantized once, before the page loop, and enters it as a loop operand: a row reduction
inside the loop, multiplied into scores the loop then reshapes, fails inductor's
pointwise/reduction split. In the all-FP8 stage P's row scale is taken before its rows are
merged for the bmm, for the same reason. This is not vLLM's static math, which cannot fit fp16 accumulation; [vLLM's FP8
math](#81-vllms-fp8-math) explains why.

## 7. Implementation plan

1. QFP8WT K cache allocation and view, the whole-block K store, and the read
   path in both kernels, behind `fp8_qk`.
2. Confirm the store's read-back compiles on the card; if not, it waits on the matching
   torch-spyre ask.
3. Pass the card tests and run the serving comparison of FP8 Q·Kᵀ against the fp16-math
   baseline. If it does not beat fp16 math, keep fp16 math as the default and park FP8
   attention behind the torch-spyre asks.
4. After a QFP8WT V cache, turn on `fp8_pv` with V read as stored: all-FP8 attention.

## 8. Compatibility

### 8.1 vLLM's FP8 math

The per-row scales used here diverge from vLLM's static math: a checkpoint's
calibrated `q_scale` is ignored, the same model gives different numerics on Spyre and GPU,
and every tile adds row reductions. Following vLLM would need its raw dot products to fit
the fp16 accumulator, and they do not:

- **Q·Kᵀ.** vLLM divides Q by `q_scale`, mapping Q's largest value to 448. The raw dot is
  then bounded by `head_size · 448²`, about 25.7 million at 128.
- **P·V.** With `p_scale = 256` the raw dot is bounded by `256 · 448 · block_size`, about
  14.7 million at a 128-token page.

Both overflow the accumulator itself, so moving the scales into the `batchmatmulfp8`
epilogue would not help: the sum is already lost when the epilogue runs. Per-row scaling is
the FP8 math that fits fp16 accumulation, and it stays the design, not a stopgap. A `p_scale = 1` FP8 P·V would fit (`448 · 128 = 57344`), but it
flushes probabilities below e4m3's smallest subnormal to zero and matches neither vLLM
path, so it is not proposed.

### 8.2 KV cache consumers

The K page keeps its byte count and an outermost, dense block dimension; scales stay
per-layer, not in pages; the null block is still never read. vLLM's cache sizing, the
hybrid-group overlay and prefix caching are unaffected. What changes is the K page's
element order and shape, `[KV, D, block_size]` in QFP8WT. A consumer that copies pages as
bytes, such as an offload connector, carries them unchanged, but the K layout becomes part
of its compatibility key, and `block_size` decides it. A consumer that reads K values, such
as a test or a debugging dump, reads them back through `read_qfp8wt`.

## 9. Alignment with the working prototype

The prototype is local and not yet published. It implements the proposed architecture, the K cache, the store, the read
path and the scaling, apart from the store acceptance test; a PR follows once it passes the card tests.

### 9.1 Numerics on CPU

The CPU paths emulate the same rounding (`fp8_matmul.py`):

- The K store is bit-exact against a per-token reference over a prefill (two sequences, one
  spanning two blocks, plus null-slot padding) and three decode steps that append to partly
  filled blocks, for K and V.
- Both kernels reading a QFP8WT K cache match the dequantized fp16 reference within
  2.4–2.5% relative error with fp16 P·V, and 3.2–3.3% with FP8 P·V, for prefill at page
  groups 1 and 3 and batched decode at 1 and 3 chunks.

## 10. Open questions and resolved review points

### Open

- Does the store's read-back compile once
  [torch-spyre#6808](https://github.com/torch-spyre/torch-spyre/issues/6808) is fixed, or
  does the identity first operand need more?
- Is the gap between `test_fill_and_decode_in_separate_graphs` (passes) and the serving
  kernels (A4) the row count, `gqa`, the page count, or the reshape into `bmm_fp8`? Growing
  that test toward the serving shapes one axis at a time answers it, and is A5.
- With K read as stored, does FP8 Q·Kᵀ beat fp16 math at decode sizes, where the matmuls
  are a few rows? If not, FP8 attention waits for the torch-spyre asks.
- Is the store's per-step cost visible at prefill, where `NB` reaches
  `T // block_size + max_num_seqs`?

### Resolved

- **fp32 accumulation in `batchmatmulfp8`.** There is none: Spyre accumulates in fp16 only.
  An epilogue scale cannot reach vLLM's static math, so per-row Q and P scaling stays.
- **`scaled_mm` for P·V.** Same device op as `bmm_fp8`, 2-D only, FP8 operands only.
  It offers nothing `bmm_fp8` does not.
- **A per-block K scale, as torch-spyre's tests use.** Rejected: it needs a scale cache and
  a block requantize whenever the block's amax rises, and departs from vLLM's per-tensor
  `k_scale`.
- **Placing store tokens with a one-hot matmul.** Does not compile; replaced by a
  row scatter.

## 11. Out of scope and follow-ups

torch-spyre asks this design depends on or would simplify with:

| Ask | Issue | What | Needed for |
|---|---|---|---|
| A1 | [torch-spyre#6809](https://github.com/torch-spyre/torch-spyre/issues/6809) | Apply `scaled_bmm`'s scales in the `batchmatmulfp8` epilogue, before the fp16 write | Folding the row scales into the matmul instead of separate multiplies; it cannot enable vLLM's static math, which overflows the fp16 accumulator |
| A2 | [torch-spyre#6810](https://github.com/torch-spyre/torch-spyre/issues/6810) | A QFP8WT V cache: write and gather support for `[KV, block_size, D]` pages | P·V reading V as stored |
| A3 | [torch-spyre#6811](https://github.com/torch-spyre/torch-spyre/issues/6811) | A QFP8WT → fp16 conversion, or a single-column (single-token) scatter into a QFP8WT buffer | The K store without the identity-bmm read-back |
| **A4** | [torch-spyre#6808](https://github.com/torch-spyre/torch-spyre/issues/6808) | **Bug (blocker):** QFP8WT propagation through `index_select` into a `bmm_fp8` second operand; today it ends in a bare `StopIteration` in `_cost_model_matmul_planner` (see §6.3) | **FP8 Q·Kᵀ in both kernels, and the store's read-back** |
| **A5** | **to file** | **Paged FP8 matmul tests at serving shapes: more than one query row, `gqa > 1`, several pages per step, fill and read in separate graphs; P·V over a QFP8WT V page once A2 lands.** A shape that fails becomes a strict xfail on its issue | **Coverage: the direct-FP8 paged tests use one row and one page** |

A3 would remove the read-back entirely: a single-token column scatter makes the K store as
simple as main's, and a conversion op makes the read-back a pointwise cast.

Follow-ups in spyre-inference: a QFP8WT V cache after A2, and FP8 attention output fused into the next linear's input quantization.

## 12. Acceptance criteria

### Store

- [ ] `reshape_and_cache_wt_kernel` matches a per-token reference on CPU: prefill across
  blocks, decode appends into partial blocks, null-slot padding. CPU `index_copy_` has no
  float8 kernel, so the test moves bytes through a `uint8` view.
- [ ] On the card, `test_spyre_attn_fp8_kv_cache` reads the stored K back through
  `read_qfp8wt` and compares it with the expected e4m3 values before checking the
  attention output, so a bad store and a bad read fail apart.
- [ ] The store compiles once per token bucket, and the compile guard sees no compile after
  warmup.

### Read path

- [ ] `test_fp8_prefill_reads_match_the_dequantized_cache` and
  `test_fp8_decode_batch_reads_match_the_dequantized_cache` pass in the `dequant`,
  `fp8_qk` and `fp8_qk_pv` modes, with K passed as QFP8WT `[.., D, block_size]` when
  `fp8_qk` is on.
- [ ] `test_spyre_attn_fp8_kv_cache` passes on the card with `fp8_qk`, unit and
  calibrated scales, and every sequence mix.
- [ ] `test_fp8_math_needs_a_stick_wide_block`: `fp8_qk` and `fp8_pv` per block size.

### Serving

- [ ] A serving benchmark of FP8 Q·Kᵀ against the fp16-math baseline, reported
  as % change.
- [ ] No failed requests in any leg.
- [ ] Accuracy for an FP8 checkpoint with FP8 attention against fp16 math over the same
  cache, within an agreed bar.

## 13. References

**spyre-inference (main `269552e9`):**

- `spyre_inference/v1/attention/backends/spyre_attn.py`: `SpyrePagedKVCache`,
  `allocate_pages`, `view_pages`, `_page_geometry`, `kv_write_index`,
  `do_kv_cache_update`, `_read_scales`.
- `spyre_inference/v1/attention/ops/reshape_and_cache.py`: `reshape_and_cache_kernel`.
- `spyre_inference/v1/attention/ops/layout.py`: `head_major_kv_layout`.
- `spyre_inference/v1/attention/ops/page_attn_prefill.py`, `ops/batched_decode.py`: the
  read kernels.
- `spyre_inference/platform.py`: `_resolve_kv_cache_dtype`, `_has_fp8_weights` ([#1804](https://github.com/torch-spyre/spyre-inference/pull/1804)).

**Prototype additions:** `fp8_qk` / `fp8_pv` and `_k_pages_qfp8wt` (`spyre_attn.py`),
`reshape_and_cache_wt_kernel`, `qfp8wt_k_layout`, and `custom_ops/fp8_matmul.py`
(`fp8_quantize_q`, `fp8_qk_wt_page`, `fp8_pv`, `read_qfp8wt`, `to_qfp8wt`).

**torch-spyre (pinned [`e8228ed6`](https://github.com/torch-spyre/torch-spyre/tree/e8228ed6f96c3e239f9d0d35c98757653bd04a10)):**

- `torch_spyre/_inductor/customops.py`: `scaled_mm`, `bmm_fp8`, `scaled_bmm`, `qfp8wt`,
  `quantize_weight_fp8_with_scale`, `dequantize_fp8_with_scale`.
- `torch_spyre/_inductor/decompositions.py`: `scaled_bmm_decomp`, `scaled_mm_decomp`.
- `torch_spyre/_inductor/lowering.py`: `lower_scaled_mm`, `lower_bmm_fp8`.
- `torch_spyre/model_utils.py`: `zeros_qfp8wt`.
- `tests/inductor/test_fp8_paged_attention.py` ([#5178](https://github.com/torch-spyre/torch-spyre/issues/5178)): `TestFp8PagedAttentionDecode`,
  `TestFp8MultiBlockDecodeOnlineSoftmax`, `TestFp8PrefillAttentionEndToEnd`,
  `TestFp8HeadMajorPagedAttention`, `TestFp8ScaledBmmQKT`, `TestFp8KvCacheWriteQFP8WT`
  (`test_fill_and_decode_in_separate_graphs`), `TestFp8KvCacheQFP8WTDecodeEndToEnd`,
  `TestFp8Qfp8wtSliceCopy`.
- `tests/inductor/fp8/scaled_bmm_common.py`: standalone `scaled_bmm` shapes and known
  failures ([#6437](https://github.com/torch-spyre/torch-spyre/issues/6437), [#6079](https://github.com/torch-spyre/torch-spyre/issues/6079)).
- `tests/inductor/indirect_access/test_gather_attention.py`: SDPA over gathered paged K/V,
  fp16.
- [#3851](https://github.com/torch-spyre/torch-spyre/issues/3851) (2-D index rows), [#5178](https://github.com/torch-spyre/torch-spyre/issues/5178) (QFP8WT K cache), [#5907](https://github.com/torch-spyre/torch-spyre/issues/5907) (FP8 bmm in `for_each_tile`),
  [#6188](https://github.com/torch-spyre/torch-spyre/issues/6188) (`out_dtype` optional), [#6203](https://github.com/torch-spyre/torch-spyre/issues/6203) / [#6221](https://github.com/torch-spyre/torch-spyre/issues/6221) (fp16 operands rejected).

**vLLM (main [`5a8940b999`](https://github.com/vllm-project/vllm/tree/5a8940b999)):**

- `vllm/model_executor/layers/attention/attention.py`: `_init_kv_cache_quant`, Q quant in
  `forward`.
- `vllm/model_executor/layers/quantization/kv_cache.py`: `BaseKVCacheMethod`.
- `vllm/v1/attention/ops/triton_unified_attention.py`: `score_scale`, `value_scale`, the
  `p_scale` P·V.
- `vllm/v1/attention/backends/flash_attn.py`: `q_descale`, `k_descale`, `v_descale`.

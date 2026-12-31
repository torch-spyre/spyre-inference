# RFC 48 sparse MoE experiment

Set `SPYRE_MOE_IMPL=sparse_prefill` before loading the model to select the new
prefill region above `SPYRE_MOE_GATHERED_MAX_TOKENS`. Set it to `sparse` to also
select the whole-batch expert-union path for buckets of up to 32 tokens.
This is a token-bucket heuristic: a short prefill also takes that whole-batch
path. Both paths compute the same routed-expert function. The default,
`current`, selects the existing implementation.

`spyre_inference/sparse_moe.py` implements the operation order in
[RFC 48](https://github.com/torch-spyre/RFCs/pull/48). Its algorithm matches the
hf-adapters experiment. The bridge in `spyre_inference/moe.py` retains each
model's full-softmax or topk-softmax recipe, activation, and folded expert
scales. Token and expert id constants are prepared outside compilation.
When upstream traces MoE into the transformer block, the sparse path runs inline
and keeps full-softmax routing in the logits' dtype. The experiment supports
bias-free SiLU and GELU experts; upstream's other expert semantics remain
available through `current`.

Prefill processes one chunk supplied by the caller, padding its final token tile
to 512 rows. Prepared token-id capacity is `512 * ceil(E/K)` (8192 at E=128,
K=8); larger inputs must be chunked by the caller. The MoE graph has no chunk loop.
The revised list build scans membership per expert, adds expert bases, and
selects top-k **address values** per token. A17b uses
`destination.index_put((addresses,), token_ids)`: `[Tq,K]` row indices and
`[Tq,1,32]` int32 token ids broadcast over K. Only `Tq*K` sticks are written
into expert-major lists initialized with pad token `Tq`; no expanded scatter
index or repeated source gather is needed. Weights stay in
token-major `[Tq+16,E,64]` df16 sticks and are gathered per tile. Selected ids
from the router preserve K finite keys even when a selected weight underflows
to zero. Padding rows retain unique K-selected ids and zero weights.

A zero input row and sink output row handle unused token slots.
`for_each_tile` implements the expert and token-tile loops. The inner loop
uses `active_count` with the FP32 tile count and static capacity `Tq/512`.
The gather/add/scatter carry is functional to satisfy the no-alias contract.
Decode uses `Gather` tile specifications for indirect expert weights and
routing-weight columns, running the full batch once per selected expert.

The scan/count APIs are called directly, using keyword arguments:
`non_zero_pos_to_idx(x, dim=0, padval=-inf)` and
`count_non_zero_div_ceil(x, divisor=512, dim=0)` for prefill. Decode scans
along experts with `padval=E` and counts with `divisor=1`. This code supplies
no replacement kernels and performs no manual unstaggering or index-to-address conversion.
Dummy fp32 stick dimensions have 32 elements. PyTorch indexing boundaries cast
scan positions to logical int64 indices, which Spyre stores as int32. The
broadcast `index_put` pattern depends on torch-spyre #6830.

The paths are for compiler bring-up and use a development compiler stack
with scan/count, scatter, layout, active-count, and native-transfer fixes. The
earlier single-card development stack passed isolated routing/FFN probes for 512- and
1024-token prefill, partial chunks, and decode batches 1, 8, and 32. Gemma4
model-dimension prefill executes at 8192 tokens, but model-dimension batch-8
decode still rejects an indirect routing-weight restickify. These results do
not establish compatibility with upstream main.

Gemma4 layer comparisons show a performance regression against the existing
path. Accumulator layout and allocation reuse need work. Partial-chunk
padding currently contributes synthetic selected-ID membership and can add
expert tiles despite zero routing weights. Excluding these rows from
membership/counts and token-list entries remains a follow-up. The
cast-before-padding arrangement remains a workaround for compiler
environment-recovery failures.

TP expert sharding and reduction remain owned by vLLM. Gemma4 coalesces its
dense/routed reductions through a stacked all-reduce, then applies their
separate normalizations. A reduction of summed branch partials before those
normalizations would change model semantics. Multi-card execution has not
been validated; CPU partial-sum checks do not establish collective behavior.

The December 9 A17b update removes the expanded packing index and repeated
source gather. With torch-spyre #6830 applied, both helpers produce exact
lists, weight pools, and tile counts at 512 and 8192 tokens, including skewed
routing. These checks include runtime-produced FP32 scan/top-k addresses.
Integrated prefill at 512, 1024, and 8192 tokens (E=128, K=8, H=M=64) still
reports a device compute fault. On the same compiler stack, the previous
packing expression and loops supplied with independently prepared route
pools pass. Explicit clones of the packed output or broadcast source do not
clear the fault. This composition issue needs further compiler/backend work
before rerunning Gemma model-dimension or performance tests.

The December 10 compiler refresh is based on upstream main `6d195e807`,
checked at 17:30 UTC. The HF and SI branches also include their checked
upstream mains `f4cc34428` and `241d18793`, respectively.
The nonzero-count ops (#6815) and padded-upcast origin count reads (#7058)
are now upstream. The experiment includes #6627 and the checked revisions
of #6687, #6872, #6875, #7024, and #6830, plus guarded padded-pair host-copy
changes from #6848. The native extension uses the existing `sentient/`
lower-stack libraries; its stream-factory compatibility wrapper accepts
both Flex signatures and keeps strict ordering with the older API.

On that refreshed stack, 53 active-count/padding tests and 25 subtests pass,
along with 64 selected scan/layout and padded-pair host-copy tests. Both
helpers retain identical runtime ASTs. The CPU reference suites pass 39 HF
cases and 33 shared SI helper cases; the SI check excludes the six HF adapter
configuration cases. HF checks use its upstream Transformers 5.26.0 pin.
A17b and runtime-produced routing pools pass exact comparisons at 512 and
8192 tokens, and packing followed by an expert loop and gather passes at
512 tokens. Full 512-token prefill in both helpers and 8192-token skewed prefill in HF
still report `ComputeHardwareError` `0x9b01`. Batch-8 decode passes in both
helpers at H=M=64. These small-FFN probes do not establish Gemma model-dimension
decode or performance; the prefill composition fault remains unresolved.

The final upstream merge also includes #7057, which waits for staged
nonblocking device-to-host copies and removes `SPYRE_DISABLE_ASYNC_H2D`.
After rebuilding, four targeted copy, padded-input-clone, and changing-count
regressions pass with five passing subtests. A17b remains exact at 8192
tokens, and HF batch-8 decode still passes at H=M=64 with maximum absolute
error `1.706e-5`. HF 512-token prefill still fails with `0x9b01`. The broader
checks above preceded this final copy-fix merge; the representative retests
confirm that it does not clear the prefill fault. The native extension was
built with `USE_SPYRE_CCL=0`, so these runs do not test collectives.

## December 14 dependency reduction

The compiler experiment removes torch-spyre #6872's coordinate-based
page-size lookup and added scatter page-splitting rule. The other integrated
compiler fixes remain in place, including the A17b `index_put` support.

An isolated hardware check at T8192/E128/K8/G512 produces token lists and
active counts bit-exact to the CPU reference with both #6872 changes
removed. Packing then uses 32 cores instead of eight. This removes #6872
from the MoE dependency list; the full prefill and decode checks use the
physically reverted compiler source and fresh compiler caches.

Complete TP1 Gemma 4 26B-A4B layer-0 checks reuse the compiled `sentient/`
lower stack and fresh compiler caches. HF prefill at 8192 tokens and decode
at batches 1 and 8 pass the existing independent FP32 reference gate.
The balanced-routing 512-token HF control also passes. Real-router HF and
SI 512-token runs retain the existing reference discrepancy; their outputs
are bit-exact to the earlier stack containing #6872. The 8192-token HF
output is also bit-exact to that stack. These are routed-layer checks with
real weights and synthetic normalized inputs, not end-to-end or multi-card
validation. Runtime remains dominated by full-accumulator movement and
expert scheduling; removing this dependency does not fix that regression.

## Explicit prefill accumulator layout

The compiler experiment replaces torch-spyre #7227 with #3873, which enables
`torch.full(..., device_layout=SpyreTensorLayout(...))`. Both helpers use this
API for the initial zero accumulator on Spyre. CPU execution retains the
ordinary zero allocation for the reference tests.

For FP16 hidden size 2816, logical `[T+1, 2816]` storage is allocated directly
as physical `[T+1, 44, 64]`, with stride map `[2816, 64, 1]`. The extra token row
is the existing sentinel for unfilled token-list slots. The layout keeps token
rows outermost for the nested loop's row gathers and scatters. No extra clone
or restickify is introduced by the source change. Logical output remains
`[T, 2816]` after dropping the sentinel row.

The unmerged compiler dependencies are #6793, #6830, #3873, and #7228.
Merged loop, scan/count, padding, and host-copy fixes come from upstream main.
PR #7202 replaces #7024, and #6875 is merged. PR #6872 remains excluded.
PR #7228 still removes the bound accumulator carry's identity self-copy.
The explicit layout API uses static allocation dimensions; the inner expert
tile count remains dynamic through `active_count`.

## December 15 validation of the explicit layout API

Both application helpers pass TP1 Gemma 4 26B-A4B layer-0 routed-MoE checks
with cached FP16 weights, E128/K8/H2816/M704, balanced T512 and real-router
T8192. All four outputs are bit-exact to the preceding #7227/#7228 stack.
Each generated schedule has one full-accumulator zero fill before the loops
and no full-accumulator traversals inside either loop.

| Application | Balanced T512 | Real-router T8192 |
| --- | --- | --- |
| hf-adapters | 153.7 ms | 269.2 ms |
| spyre-inference | 145.3 ms | 271.0 ms |

These are medians of ten synchronized samples after three warmups, with
fresh compiler caches. Timing varies between runs. An alternating HF T8192
replay of the saved old and new compiled artifacts, on identical inputs in
one process, gives 243.5 ms and 244.9 ms medians over 30 samples each
(0.6% difference). Both artifacts pass the independent FP32
FFN reference gate and return identical outputs. Their 61 operation
descriptors have the same operations, tiling, layouts and core counts;
descriptor differences are allocation start addresses. The replay verifies
all saved bundle/descriptor bytes and performs no backend recompilation.

Earlier validation also passed 33 layout-API tests, the AOTAutograd cache test,
six staggered-layout tests, 51 carry/scatter tests, 39 HF CPU reference cases and 33 SI CPU reference
cases. The three-case fake-FX reinplace probe confirms that functional
scatter and index_put on a body input remain functional, while index_put
on a private clone is reinplaced.

The previously recorded real-router T512 discrepancy and SI batch-8 decode
restickify assertion were outside this focused retest. This change affects
the prefill allocation. These checks exclude attention, the shared FFN,
end-to-end generation and multi-card execution.

The final checks include updated #3873 `bd0e814304` and #6793
`50efff1c00`, together with #6830 `a47a5000d6` and #7228 `cf6ae58565`,
on compiler main `2b604fbe14`. The application branches also merge HF main
`ea1736cd40` and SI main `58cdc29440`. All four outputs remain bit-exact
to the prior stack; each schedule retains one pre-loop fill and no full
accumulator traversals inside the loops.

The publication also merges compiler main `2b604fbe14` (#7142 package cache keys), PR #3873 `bd0e814304` (test consolidation/comments only) and SI main `58cdc29440` (test timing-budget cleanup). Those changes preserve the MoE math/layout code measured at `11d96ed2f`. The latest API and package-key tests cover the final refresh separately.

The final controlled alternating HF T8192 artifact replay, using the updated #3873/#6793 build and identical inputs in one process, gives 267.3 ms for the previous stack and 264.6 ms for the explicit-layout replacement over 30 samples each (-1.02% median change). Both artifacts pass the independent reference and return identical outputs. Saved bundle/descriptor bytes are verified; no backend recompilation is performed. Both distributions have variable tails, so this does not establish a statistically proven zero regression.

The final consolidated allocation-API and package-key suite passes 40 cases.
Compiler all-file pre-commit and full configuration checks pass again after
the final upstream refresh; configuration retains zero missing/duplicate/
unlabeled tests and the existing 151 dead-pattern warnings.

## December 16 performance changes

These changes keep one resident copy of the expert weights; every per-phase view is
a zero-copy reinterpretation of the same pools.

- **Backend-owned scratch pool for the sparse kernels.** The nested loops' programs
  are re-addressed before every launch. A frontend pool is a runtime input, so the
  host regenerated 121 MB of corrected program data per call. A backend pool has a
  compile-time address. Gemma 4 26B-A4B layer 0 (TP1, real router, 8192 tokens):
  243.8 ms to 210.5 ms, bit-exact; host correction 121 MB to 11.7 MB; compile 446 s
  to 136 s. The kernel keeps its 397 MiB pool while loaded.
- **Sparse prefill only from `SPYRE_MOE_SPARSE_MIN_TOKENS` (default 4608).** Every
  expert visits at least one tile at a fixed cost of about 0.37 ms, so shorter
  chunks are faster on the current path:

  | Tokens | Current | Sparse G=512 | Sparse G=256 | Sparse G=128 |
  | ---: | ---: | ---: | ---: | ---: |
  | 1024 | 39.6 | 139.7 | 97.0 | 70.8 |
  | 2048 | 61.1 | 143.7 | 95.8 | 91.4 |
  | 4096 | 123.6 | 151.0 | 129.0 | 136.5 |
  | 6144 | 267.0 | 155.1 | 166.1 | |
  | 8192 | 368.6 | 210.5 | 201.1 | |

  (ms, same layer; 4096 and 6144 fail the element-wise gate on the same rows for
  both paths, a shared routing-tie effect.)
- **Expert lists padded by capacity, not by rows.** Only real tokens are routed;
  each expert list is padded to whole tiles, so padding no longer joins token 0's
  experts or adds tiles, and the input/score padding copies are gone.
- **Decode reads an expert-major routing-weight table**, laid out once before the
  expert loop. This removes a restickify from every trip and fixes the batch-8
  indirect-restickify assertion.
- **spyre-inference routing matches the current path:** full softmax reduces in
  `spyre_moe_route_dtype` in its own region, and top-k softmax uses the masked
  softmax instead of a scatter, which does not lower.

- **Decode gathers each selected expert as hidden slices.** A one-expert weight
  gather has a single index, so work division cannot split it and the expert
  streams through one core. `SPYRE_MOE_IMPL=sparse` decode instead gathers the
  largest stick-aligned number of slices the cores can split (22 for hidden size
  2816), from zero-copy views of the same pools: batch 8 goes from 29.5 to 9.3 ms
  and batch 1 from 4.9 to 1.7 ms. The current path remains faster (6.9 and 1.0 ms);
  an indirect-access matmul in torch-spyre is expected to replace the gathers.
  hf-adapters enables it where the down pool is in matmul order (Gemma 4); other
  models keep the whole-expert gather.

## December 17 compiler refresh

The compiler experiment now merges upstream main `c5f3be9fb`, which includes
the merged PRs #6793, #6830 and #3873. The remaining unmerged dependencies
are PR #7228 (bound carry self-copy removal) and PR #7286 (follow-ups to
PR #3873). With these application changes on that stack, 8192-token prefill
passes at 214.9 ms (hf-adapters) and 211.8 ms (spyre-inference); batch-8
decode passes in both, including spyre-inference, which no longer hits the
indirect-restickify assertion.

## December 18: torch-spyre main and nested tile-copy elision

All compiler dependencies are merged on torch-spyre main; the pin is now `7820cf6e`.
torch-spyre#7339, still open, elides the nested loop's per-expert weight copies,
so each expert matmul reads its slice of the pool directly. With it, sparse prefill
is faster than the current path at every chunk size measured:

- `SPYRE_MOE_SPARSE_MIN_TOKENS` defaults to 64, the shortest chunk measured.
- The expert tile follows the chunk: the largest power of two at most
  `tokens / 8`, from 64 to 512 rows (`SPYRE_MOE_SPARSE_GRANULARITY` overrides it).

Gemma 4 26B-A4B layer 0 (TP1, real router), torch-spyre main + #7339, LX relayouts
on, ms (sparse at that tile):

| Tokens | Current | Sparse | Tile |
| ---: | ---: | ---: | ---: |
| 64 | 30.9 | 28.5 | 64 |
| 256 | 31.4 | 28.7 | 64 |
| 512 | 32.3 | 29.6 | 64 |
| 1024 | 40.6 | 32.2 | 128 |
| 2048 | 61.6 | 35.6 | 256 |
| 3072 | 91.2 | 38.9 | 256 |
| 4096 | 124.9 | 50.4 | 512 |
| 8192 | 370.7 | 74.8 | 512 |

- **Routing ties.** At 512, 3072 and 4096 tokens both paths fail the element-wise gate on the same rows, a shared routing-tie effect.
- **Decode.**
    - Since torch-spyre#7172, `non_zero_pos_to_idx` with an integral `padval` returns an index that cannot be converted to int64, so decode packs its routes with `index_put`.
    - Sparse decode runs 9.2 ms at batch 8 and 1.8 ms at batch 1, against 6.7 and 1.0 ms on the current path, so `sparse_prefill` keeps the current decode.
- **Gate and up.** The gate|up concat of December 17 failed the FP32 reference at 8192 tokens and is reverted; the separate matmuls pass.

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

The paths are for compiler bring-up and depend on unmerged torch-spyre
scan/count, scatter, layout, active-count, and native-transfer fixes. The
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

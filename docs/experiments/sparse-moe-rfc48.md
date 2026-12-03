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
selects top-k **address values** per token. It scatters only `Tq*K` token sticks
into expert-major lists initialized with pad token `Tq`. Weights stay in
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
Dummy fp32 stick dimensions have 32 elements. The `aten.scatter` boundary casts
scan positions to logical int64 indices, which Spyre stores as int32.

The paths are for compiler bring-up. The rebuilt `sentient/deeptools` accepts
current torch-spyre JSON. With scan/count PRs #6627/#6815 and selected
layout/loop/scatter fixes, independent FP32 scan and both count ops pass at 8192
tokens. The router, device-loaded trip counts, and an isolated FFN tile execute.
An FP16-to-FP32 conversion feeding scan still misplaces expert lanes at 512
tokens, and packing rejects a broadcast stick expression. Nested expert/token
loops lose the outer accumulator's dependency on the inner result during
splicing; dead-code elimination removes the FFN, leaving an empty token loop
that the scheduler rejects. The extra outer chunk loop has been removed.
Decode fails in the packed int32 expert-id scatter before its expert loop runs.
Its selection source includes a dummy stick `[B,E,32]` before batch reduction
and FP32 conversion. Raw FP32 selection readback has a separate native
stick-pair restriction. The rebuilt-stack report and device probes are under
`/mnt/devel/inductor_src/analysis/moe-rfc48-rebuilt-20261203-162937/`;
`analysis/moe-rfc48-20261202/` and `analysis/moe-rfc48/` record historical stacks.

TP expert sharding and reduction remain owned by vLLM. Gemma4 normalizes dense
and routed outputs separately, so its existing separate reductions must remain
before those normalizations. A single reduction of combined branch partials,
as in the RFC's simpler shared-expert example, would change model semantics.
The available workspace has one accelerator; 4-/8-way partial sums were checked
with an explicit CPU tile executor in the hf-adapters experiment, not with
multi-card collectives.

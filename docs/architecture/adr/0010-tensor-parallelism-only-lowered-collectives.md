# 10. Tensor parallelism only, through functional collectives lowered in the graph

Status: Superseded by [0011](0011-tensor-parallelism-with-expert-parallel-moe.md)

## Context

A model too large for one card has to be split across cards, and vLLM offers three ways to do it: tensor, pipeline
and data parallelism. The plugin's choice is bounded by what the card's collectives library and torch-spyre can do.

The library has only ever offered part of the collective set (no reduce-scatter, no coalesced or base all-gather on
the eager path), its all-reduce is fp16-only, and a gather whose shard isn't aligned to the 64-element stick can
fault the card. The first TP bring-up ([#204](https://github.com/torch-spyre/spyre-inference/pull/204)) built
all-reduce by hand out of point-to-point sends, and a later attempt bounced the reduction through the host
([#277](https://github.com/torch-spyre/spyre-inference/pull/277), closed). Either way every reduction ran eagerly,
outside the compiled program, twice per decoder layer.

torch-spyre can instead lower PyTorch's functional collectives into the compiled program, as device collectives the
compiler schedules with the compute around them. vLLM's own collective wrapper is opaque to Inductor and declares no
mutation, so under compile it produced wrong TP=2 output
([#594](https://github.com/torch-spyre/spyre-inference/pull/594)). And the lowered collectives reduce over the whole
communication world, ignoring the process group they are given, so any parallel group smaller than the world gets
the wrong answer.

## Decision

We will support tensor parallelism only. The plugin's device communicator implements all-reduce and all-gather with
PyTorch's functional collectives, which torch-spyre lowers into the compiled graph
([#594](https://github.com/torch-spyre/spyre-inference/pull/594),
[#939](https://github.com/torch-spyre/spyre-inference/pull/939)), and vLLM's custom-op collectives are turned off for
the platform. Because a lowered collective spans the whole world, the TP group must be the world: the platform
rejects data parallelism and pipeline parallelism at startup, and rejects bfloat16 with TP above one, since the
library can't reduce it. Shards that cross a gather are kept stick-aligned by construction (for example the LM
head's vocabulary is padded to a multiple of 64 × TP, [#745](https://github.com/torch-spyre/spyre-inference/pull/745),
rather than replicating the head on every rank, [#625](https://github.com/torch-spyre/spyre-inference/pull/625),
closed).

## Consequences

Separate engines, each on its own cards and its own communication world, are separate deployments and are not
affected; what is ruled out is parallelism inside one engine other than TP.

Collectives run on the card, inside the same program as the matmuls around them, with no host round trip per layer.
A configuration the plugin can't run correctly fails at startup instead of producing wrong tokens.

A model has to fit across the cards of one TP group: there are no data-parallel replicas and no pipeline stages.
Sequence-parallel paths that need reduce-scatter are closed. bfloat16 runs on one card only; the platform serves in
fp16 today, so this matters only once that changes. Correctness rests on torch-spyre's whole-world behaviour: if it
starts honouring process groups, data and pipeline parallelism become possible and this record should be superseded.
Every new collective shape is a hardware risk worth a probe of its own, as the rank-2 gather faults showed ([#1167](https://github.com/torch-spyre/spyre-inference/pull/1167),
[#1448](https://github.com/torch-spyre/spyre-inference/pull/1448)).

See also [0006](0006-compiled-by-default-one-graph-per-block.md): the collectives are on the card only inside a
compiled graph.

# 11. Tensor parallelism, with expert parallelism for MoE layers inside the same world

Status: Accepted

## Context

[ADR 0010](0010-tensor-parallelism-only-lowered-collectives.md) chose tensor parallelism only, with all-reduce and
all-gather built from PyTorch's functional collectives, which torch-spyre lowers into the compiled program. Those
lowered collectives reduce over the whole communication world and ignore the process group they are given, so the
only parallel group that gets the right answer is the world itself. That is why data and pipeline parallelism are
rejected at startup.

Tensor parallelism gives every rank all of a MoE layer's experts at a fraction of their width. A shard that lands
mid-stick is zero-padded to whole sticks, and every expert runs as a thinner matmul than it would whole. Gemma 4's
routed experts, for example, are 704 wide: 176 per rank at TP 4, padded to 192. On the card, one rank's share of such
a layer runs measurably slower as thin slices than as whole experts.

vLLM's expert parallelism inside one engine, without data parallelism, splits the experts among the same ranks as
the tensor-parallel group instead of slicing them. Each rank computes its own experts for every token, and the ranks'
partial sums are combined by the same all-reduce over the same group that tensor parallelism already uses. It needs
no collective the plugin does not already have, and its group is the world.

## Decision

We will support tensor parallelism through functional collectives lowered in the graph, as in 0010, and for MoE
layers we will also accept expert parallelism when it spans the same world. The tensor-parallel group stays the
world. Data and pipeline parallelism stay rejected at startup, and so does bfloat16 with more than one rank, for the
reasons in 0010. Under expert parallelism each rank holds one contiguous block of whole experts and gets the same
routing as every other rank. Placements, expert load balancing and expert biases that the Spyre expert forms cannot
express are refused at startup, so a configuration the plugin can't run correctly still fails before serving.

## Consequences

MoE layers on two or more cards can run whole experts per rank, with no new collective shape and no host round trip.
Dense layers, attention and the LM head are unchanged. Expert parallelism is opt-in through vLLM's own flag, so
the default split of a MoE layer stays tensor parallel.

Every rank still routes every token over all experts and keeps its own block's share, so each rank's expert work
does not depend on where the router sends tokens, and a rank whose block no token selects still takes part in the
all-reduce.

Correctness still rests on torch-spyre's whole-world collectives. Expert parallelism across engines, which needs data
parallelism and an all-to-all dispatch, stays closed; if torch-spyre starts honouring process groups, this record
should be superseded.

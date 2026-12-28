# 6. Compiled by default, one graph per transformer block, attention in its own domain

Status: Accepted

## Context

Eager execution is not cheap on Spyre: torch-spyre runs each eager op as its own small compiled program, with a
device round trip each, so an eager decoder step pays per op what a compiled graph pays once. The card is meant to
run compiled programs.

Compiling the whole model as one graph has the opposite problem. Its compile time grows with the number of layers,
even though every decoder block is structurally the same
([#581](https://github.com/torch-spyre/spyre-inference/pull/581)), and with every shape compiled at warmup
([0004](0004-every-compiled-shape-known-at-startup.md)) that cost is paid once per shape at every startup, against
a budget ([0005](0005-compile-time-is-a-budgeted-cost.md)). Identical
blocks share their code, so a compiler that sees one block can reuse the result for all of them.

Attention doesn't fit in a block graph. Its core walks the pages of each sequence and dispatches on the batch's
makeup, which a full-graph trace can't capture, and it needs its own set of shapes (sequences, pages, query tokens)
that has nothing to do with the block's.

## Decision

We will compile by default, and `--enforce-eager` is the only switch that turns compilation off (with the exception
for attention below). The unit of compilation is
one transformer block: each block compiles in place, identical blocks share one compiled artifact, and the layers
before and after the blocks compile on their own ([#581](https://github.com/torch-spyre/spyre-inference/pull/581),
[#652](https://github.com/torch-spyre/spyre-inference/pull/652)). The attention core, the part that walks each sequence's
pages, compiles in its own domain: inside the block graph it is one opaque call, and behind that call the attention backend runs kernels it compiles and records
itself, over its own shapes. The KV write, and encoder attention whose shape is a fixed rectangle, are traced into the
block graph, because they have no batch-dependent dispatch. A whole-model graph stays available as an opt-in for
those who want the last few percent.

## Consequences

Compile time no longer grows with depth: a new shape costs one block compile, not a whole-model one. That cut warmup
by more than an order of magnitude at the cost of a few percent of step latency, from per-block guard checks, no
fusion across the seam between blocks, and residuals materialized between them
([#581](https://github.com/torch-spyre/spyre-inference/pull/581)).

Sharing one artifact across blocks depends on vLLM keeping layer names out of the traced code; when it can't, compile
time grows with depth again. Models without an attention-bearing block, and vision towers that
assemble constants on the host, fall back to other granularities and need opting in. Attention kernels are compiled
even in an eager run, because some of what they do fails eagerly on Spyre
([0009](0009-one-pytorch-native-paged-attention-backend.md)), so an eager run is never fully eager. A tested
configuration runs either fully compiled or with `--enforce-eager`, and a test that wants eager says so.

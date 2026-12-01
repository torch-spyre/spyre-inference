# 8. One PyTorch-native paged-attention backend, with head-major pages

Status: Accepted

## Context

vLLM's attention backends are device kernels: CUDA, Triton, or C++ for its CPU backend. The plugin has no device
kernels of its own ([0002](0002-out-of-tree-platform-on-cpu-platform.md)); everything that runs on the card is
PyTorch that torch-spyre compiles. vLLM's CPU attention runs on the host, which would put the KV cache there too and
move every layer's keys and values across the bus on each step. PyTorch's fused attention op ran into torch-spyre's
limits on grouped-query and non-square shapes ([s-i #853](https://github.com/torch-spyre/sendnn-inference/pull/853)).

Paged attention reads each sequence's pages out of a shared cache, which on Spyre means an indexed gather that
torch-spyre supports only in narrow forms: the index layout has to suit the 64-element stick, a gather over a 2-D
index fails eagerly, and a row of a multi-row index is followed for its first stick only. The first backend copied
each sequence's pages into a compact tensor before attending, which doubled memory and cost a copy per step, as a
deliberate first step ([#122](https://github.com/torch-spyre/spyre-inference/issues/122)).

The page layout decides where the cost of reordering lands. With token-major pages, every read had to permute each
gathered page into heads before the matmuls
([#539](https://github.com/torch-spyre/spyre-inference/pull/539)). With head-major pages the matmuls read pages as
they are, and the reorder moves into the write of each new token.

## Decision

We will have one decoder attention backend, written in PyTorch and compiled by torch-spyre, with no custom device
kernels. It keeps one dense K and one dense V tensor per layer on the card and walks each sequence's pages in place,
with an online softmax over them, rather than gathering them into a compact copy
([#539](https://github.com/torch-spyre/spyre-inference/pull/539)). Pages are head-major: one page holds all of a
block's tokens for one KV head at a time ([#1038](https://github.com/torch-spyre/spyre-inference/pull/1038)), and the
token-major layout was removed rather than kept as an option
([#1535](https://github.com/torch-spyre/spyre-inference/pull/1535)). Features the backend doesn't implement are
rejected at startup rather than run on another path.

## Consequences

Every decoder model runs through the same attention code, so a fix or a speedup lands everywhere, and the KV cache
never leaves the card. Reads are cheap: no copy, no permute, and the per-stick page index the batched decode kernel
needs comes from the layout itself.

The write pays for it: one token's heads land a block apart, and the store has to work around the gather and index
limits above (one index per KV head, a materialized source), which makes it the most fragile code in the backend. A
store bug can pass short-prompt tests and corrupt long prefills. Attention is always compiled on Spyre, even in an
eager run, because its gather fails eagerly; a probe tracks when that changes
([0010](0010-torch-spyre-gaps-tracked-by-probes.md)). ALiBi, unused by the target models, was removed
([#1461](https://github.com/torch-spyre/spyre-inference/pull/1461)), and each attention feature a new model needs
(sliding windows, shared KV, encoder attention, FP8 KV) has to be built into this one backend.

See also [0004](0004-every-compiled-shape-known-at-startup.md) for the dynamic page counts and
[0005](0005-compiled-by-default-one-graph-per-block.md) for why attention compiles apart from the blocks.

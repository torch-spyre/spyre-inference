# 4. Every compiled shape is known at startup and compiled at warmup

Status: Accepted

## Context

A serving engine sees new shapes on every step: a different number of sequences, of tokens, of pages per sequence.
On Spyre each new shape is a new compile, and the forces around it are hard limits of the stack:

- torch-spyre's Inductor backend rejects general symbolic shapes, so a graph is compiled for one concrete shape. The
  transformer block graphs are still compiled that way, so their token axis (how many tokens a step runs, which
  follows the number of sequences in decode) has to be bucketed.
- A compile is a full Inductor and device-compiler run, which takes seconds to minutes. Compiling lazily, on the
  first request of each shape, put that cost into requests: one report had the attention layer alone take ten
  minutes to compile while serving ([#401](https://github.com/torch-spyre/spyre-inference/issues/401)).
- A graph traced at warmup helps only if serving hits exactly what was traced, guards included
  ([#789](https://github.com/torch-spyre/spyre-inference/pull/789) found every recorded graph missing in server mode).
- Since [#1585](https://github.com/torch-spyre/spyre-inference/pull/1585), torch-spyre can run one compiled program
  over a loop count set at launch, up to a declared maximum. That is a bounded dynamic range on one axis, not general
  dynamic shapes.

This record is about a point in time. The static-shape rule exists because torch-spyre lacks real dynamic shapes,
and is expected to loosen as it gains them.

## Decision

We will never let a shape reach the compiler for the first time while serving. Every shape the engine can schedule
is known at startup and compiled at warmup. An axis that torch-spyre can't bound is bucketed: the live size is padded
up to the next of a small set of sizes, chosen coarse on purpose, because the number of compiled graphs grows with
the product of the axes ([#612](https://github.com/torch-spyre/spyre-inference/pull/612),
[#718](https://github.com/torch-spyre/spyre-inference/pull/718)). An axis that torch-spyre can bound gets a dynamic
range instead: one program whose loop count is set at launch, declared at startup up to the limit the config allows; attention's page and chunk counts are dynamic
this way up to the model's context length ([#1585](https://github.com/torch-spyre/spyre-inference/pull/1585),
[#1707](https://github.com/torch-spyre/spyre-inference/pull/1707),
[#1752](https://github.com/torch-spyre/spyre-inference/pull/1752)). Warmup traces every variant
([#798](https://github.com/torch-spyre/spyre-inference/pull/798)), there is no opt-out that moves those compiles into
serving ([#1839](https://github.com/torch-spyre/spyre-inference/pull/1839)), and a guard armed after warmup reports any
compile that happens anyway ([#943](https://github.com/torch-spyre/spyre-inference/pull/943)). A layer whose shapes
warmup can't enumerate is exempted from that guard explicitly, in code, so the exception is visible.

## Consequences

Serving latency carries no compile stalls, and a missed shape shows up as a guard report rather than as a slow
request. The cost moves to startup: warmup time grows with every bucket and every axis, which is why bucket sets stay
coarse and a new axis needs a reason ([0005](0005-compile-time-is-a-budgeted-cost.md)).

Padding wastes work, up to about half the FLOPs of a step that lands just above a bucket, and padded rows must never
reach live output. The code that builds a shape and the warmup that records it must agree exactly. A dynamic range is
not free either: one program over a launch-time count is slower than an exact-fit one, and pays for host-side setup on
each launch ([#1707](https://github.com/torch-spyre/spyre-inference/pull/1707),
[#1752](https://github.com/torch-spyre/spyre-inference/pull/1752)). Each guard exemption is a place where serving can
still stall on a compile.

Moving another axis from buckets to a bounded, launch-time range is a follow-up under this decision and needs no
record. Compiling a graph with general symbolic shapes is a different decision: once torch-spyre compiles block graphs
that way, a new record should supersede the bucketing of their axes.
What stays either way is the rule that no shape is compiled for the first time while serving: dropping warmup, or
compiling lazily, would need a record that supersedes this one.

See also [0006](0006-compiled-by-default-one-graph-per-block.md), which keeps the number of graphs per shape small, and
[0009](0009-one-pytorch-native-paged-attention-backend.md), whose kernels carry the dynamic page counts.

# Architecture decision records

This folder records the architecturally significant decisions in spyre-inference, one decision per file, in the
format Michael Nygard describes in
[Documenting Architecture Decisions](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions):
**Title, Status, Context, Decision, Consequences.**

A record keeps the *why*: the forces that made a decision, the alternatives that lost, and what the decision costs.
The *how* lives in the [plugin overview](../index.md), which links the record each of its sections rests on.
Forward-looking designs that are still being argued are RFCs in `docs/architecture/rfcs/`, such as
[the KV connector port](../rfcs/upstream-connector-port.md): an RFC proposes, a record says what was decided.

- Files are `NNNN-short-title.md`, numbered in order. Numbers are never reused.
- A record is never deleted or rewritten once accepted. To change a decision, write a new record and mark the old one
  `Superseded by [NNNN](NNNN-....md)`.
- Status is `Proposed`, `Accepted`, `Deprecated` or `Superseded by NNNN`.
- Write in full sentences, as a note to a future developer. About one page at most: the decision and why, not how it
  is implemented.

When a change needs a record is set out in the repo's
[`AGENTS.md`](https://github.com/torch-spyre/spyre-inference/blob/main/AGENTS.md#architecture-decision-records).
Start a new record from [template.md](template.md).

| # | Decision | Status |
|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](0002-out-of-tree-platform-on-cpu-platform.md) | An out-of-tree vLLM platform on torch-spyre, built on vLLM's CPU platform | Accepted |
| [0003](0003-smallest-plug-points.md) | Adapt vLLM through its smallest plug points, never by forking model code | Accepted |
| [0004](0004-every-compiled-shape-known-at-startup.md) | Every compiled shape is known at startup and compiled at warmup | Accepted |
| [0005](0005-compiled-by-default-one-graph-per-block.md) | Compiled by default, one graph per transformer block, attention in its own domain | Accepted |
| [0006](0006-runner-on-host-model-on-spyre.md) | The runner lives on the host; the model and its KV cache live on Spyre | Accepted |
| [0007](0007-host-side-sampling-in-native-kernels.md) | Host-side sampling in plugin-built native kernels that match upstream's draws | Accepted |
| [0008](0008-one-pytorch-native-paged-attention-backend.md) | One PyTorch-native paged-attention backend, with head-major pages | Accepted |
| [0009](0009-tensor-parallelism-only-lowered-collectives.md) | Tensor parallelism only, through functional collectives lowered in the graph | Accepted |
| [0010](0010-torch-spyre-gaps-tracked-by-probes.md) | Work around torch-spyre gaps locally, each tracked by a strict-xfail probe | Accepted |

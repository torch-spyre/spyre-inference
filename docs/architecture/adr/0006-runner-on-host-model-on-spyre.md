# 6. The runner lives on the host; the model and its KV cache live on Spyre

Status: Accepted

## Context

A vLLM model runner does two kinds of work: per-step bookkeeping (the input batch, block tables, positions, sampling
state, speculative decoding) and the model's forward. On a GPU both run on the device, the bookkeeping in small
Triton kernels. The card can't do the bookkeeping: torch-spyre has no Triton, and no sort, top-k or random number
ops, and every small device launch costs a round trip.

The plugin first had its own runner, built on vLLM's original (V1) GPU runner and overriding about 45 of its methods.
vLLM then made its Model Runner V2 (MRV2) the default and deprecated V1. MRV2 is Triton-native, with about twenty
per-step Triton kernels and no PyTorch fallback, and vLLM selects it only when Triton is available
([#906](https://github.com/torch-spyre/spyre-inference/issues/906)). Triton's CPU backend builds only for x86, and the
plugin also ships on POWER and s390x hosts.

## Decision

We will build on vLLM's MRV2 runner, running on the host: the runner, the input batch, block tables and sampling
state live in host memory, and the boundary to Spyre is the model. The model's weights and the KV cache live on Spyre;
each step moves the model's inputs to the card and the logits back
([#1249](https://github.com/torch-spyre/spyre-inference/pull/1249),
[#1277](https://github.com/torch-spyre/spyre-inference/pull/1277)). Every Triton kernel MRV2 launches is replaced by
a native host op the plugin builds, written to give the same results
([#1594](https://github.com/torch-spyre/spyre-inference/pull/1594)), and the plugin gets past vLLM's Triton check
itself until upstream relaxes it. The plugin keeps no runner of its own: once MRV2 was the default
([#1710](https://github.com/torch-spyre/spyre-inference/pull/1710)), the V1 runner was removed
([#1725](https://github.com/torch-spyre/spyre-inference/pull/1725)).

Alternatives the plugin gave up: keeping its own V1-based runner, which vLLM is removing and which would have meant
vendoring it; a standalone runner, which re-implements vLLM's bookkeeping and misses its new features; and running
MRV2's Triton kernels through Triton's CPU backend, which was used during bring-up and dropped because it is x86-only
and another runtime dependency.

## Consequences

The runner is a thin subclass that follows upstream MRV2, so new runner features (speculative decoding, structured
output, pooling) arrive with vLLM rather than being re-implemented. Bookkeeping costs no device launches, and the
host ops run on every host architecture the plugin ships on.

The plugin has to replace every Triton kernel MRV2 launches, and a new one upstream fails a coverage test until it
has a host op; keeping those ops identical to upstream's is tested against Triton's CPU backend, which stays as a
development-only reference. The native extension is required, not optional
([0007](0007-host-side-sampling-in-native-kernels.md)). MRV2's CUDA stream and event calls need host shims. Sampling
and the other host work run serially between forwards, so their cost adds directly to each step. The patch past
vLLM's Triton check is fragile until upstream offers a hook ([0003](0003-smallest-plug-points.md)).

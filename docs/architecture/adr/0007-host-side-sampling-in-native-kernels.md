# 7. Host-side sampling in plugin-built native kernels that match upstream's draws

Status: Accepted

## Context

The card can't sample: torch-spyre has no sort, top-k or random number ops. The logits come to the host
([0006](0006-runner-on-host-model-on-spyre.md)), and sampling runs there, serially between device forwards, so every
microsecond it takes adds to the time per output token.

vLLM's fast samplers aren't available to the plugin. Its fused CPU sampling kernels run only on its in-tree CPU
platform, which an out-of-tree platform is not, and the plugin installs vLLM without its compiled kernels
([0002](0002-out-of-tree-platform-on-cpu-platform.md)). The PyTorch fallback vLLM takes instead fills a fresh noise
tensor the size of the vocabulary for every row, and sorts the whole vocabulary for top-k and top-p. At a 262k
vocabulary and high concurrency that was a large share of each decode step
([#1111](https://github.com/torch-spyre/spyre-inference/pull/1111)). MRV2's sampler is worse off: its draw and its
filters are Triton kernels with no PyTorch path at all.

Any solution has to sample from the distribution upstream's sampler draws from, tail included, keep seeded requests reproducible, run on
x86, POWER and s390x, and add no user-facing flags.

## Decision

We will sample on the host, in native kernels that the plugin builds as its own extension, ported from vLLM's CPU
backend and its MRV2 kernels. Where upstream defines the draw, the kernels match it, so a seeded request draws the same
tokens through the plugin as through upstream's sampler
([#1594](https://github.com/torch-spyre/spyre-inference/pull/1594)). Top-k and top-p are the one place the plugin
departs from MRV2: instead of a full sort it runs vLLM's CPU filters, exact for top-k and top-k with top-p, and
approximate at the boundary for top-p alone, which is what vLLM's own CPU platform accepts for the same reason: a full
sort of a large vocabulary costs more than the few boundary tokens are worth ([#1604](https://github.com/torch-spyre/spyre-inference/pull/1604)).

The extension is required. This reverses the first form of the decision: when the plugin first built it, under its own runner, it was optional: a failed build or
import fell back to PyTorch with the same distribution, as reviewers of
[#1111](https://github.com/torch-spyre/spyre-inference/pull/1111) asked. Under MRV2 the same extension carries the
host ops that replace every Triton kernel the runner launches, which have no PyTorch fallback, so the worker refuses to
start without it ([#1594](https://github.com/torch-spyre/spyre-inference/pull/1594),
[#1725](https://github.com/torch-spyre/spyre-inference/pull/1725)). The draw also changed: the first kernels used
their own hashed noise rather than vLLM's noise table, which biases the tail of a large vocabulary
([vllm#59786](https://github.com/vllm-project/vllm/issues/59786)); MRV2's own draw has no table, and the plugin now
matches it instead of keeping a draw of its own.

Alternatives the plugin gave up: sampling on the device, which needs ops torch-spyre lacks; compiling the sampler with
`torch.compile`, which still generates noise for every token, can't skip tokens that can't win, and recompiles on a
path whose shapes change every step; vLLM's PyTorch sampler, for the cost above; and an optional extension with a
PyTorch fallback, which MRV2 ruled out. This record started as the one proposed in
[#1487](https://github.com/torch-spyre/spyre-inference/pull/1487); the kernels themselves are described in the
[plugin overview](../index.md#host-side-sampling).

## Consequences

Sampling makes one pass over the logits per row, with no vocabulary-sized temporaries, and gives the same tokens as
upstream's sampler for the same seed, so upstream's sampling tests and users' expectations carry over.

Every host needs a C++ compiler at build time, and the wheel is built per architecture and per Python against fixed ISA
baselines. The extension has to match the torch it was built against, so torch is pinned exactly and a torch bump
means a rebuild. A build that fails no longer degrades quietly: the install can succeed and the worker then refuses to
start, so build pipelines must check that the wheel contains the extension. The ported kernels and the vendored SIMD
headers are re-synced by hand on every vLLM bump ([0003](0003-smallest-plug-points.md)). Top-p alone can keep a few
boundary tokens a full sort would drop.

# 2. An out-of-tree vLLM platform on torch-spyre, built on vLLM's CPU platform

Status: Accepted

## Context

The predecessor stack, sendnn-inference, served models through its own model code and runtime, so every model and
every vLLM feature had to be ported to it. The goal of this project was to run vLLM's own model implementations
instead ([#110](https://github.com/torch-spyre/spyre-inference/issues/110)).

Spyre is reached only through PyTorch: torch-spyre registers it as a PyTorch device and compiles PyTorch programs for
it. There is no CUDA, no Triton, and no device C kernel library the plugin could call. vLLM's GPU platforms assume
CUDA-like devices: streams, graphs, Triton kernels and a device runner. Its CPU platform assumes only PyTorch on a
host, which is the closest match: the engine, scheduler and runner stay on the host, and only the model's tensors
need to move to the card. vLLM supports out-of-tree platforms through a plugin entry point, so none of this needs a
fork.

vLLM's prebuilt CPU wheels carry a compiled kernel library built against one torch version, which has to match the
torch torch-spyre is built against. Only one of its kernels turned out to be needed
([#357](https://github.com/torch-spyre/spyre-inference/pull/357)).

## Decision

We will ship spyre-inference as an out-of-tree vLLM platform plugin, registered through vLLM's platform entry point,
whose platform class extends vLLM's CPU platform. Everything the engine runs stays on the host, as on the CPU
platform, and the plugin moves the model and its KV cache to Spyre through torch-spyre
([s-i #694](https://github.com/torch-spyre/sendnn-inference/pull/694)). We will install vLLM built with no device
target, without its compiled kernels, and replace the few kernels the plugin needs with its own host code
([#357](https://github.com/torch-spyre/spyre-inference/pull/357)), rather than depend on a CPU build of vLLM tied to
another torch. Device work is PyTorch that torch-spyre compiles; the plugin writes no device kernels.

## Consequences

The plugin runs vLLM's own models, scheduler and API unchanged, and follows vLLM as a dependency, not a fork. The CPU
platform's host-side assumptions match where the runner lives ([0006](0006-runner-on-host-model-on-spyre.md)), and
moving to vLLM's next runner was a small subclass rather than a rewrite.

Being out of tree costs the fast paths vLLM keeps for its in-tree CPU platform: an out-of-tree platform isn't "the
CPU", so vLLM's CPU-only branches (fused sampling kernels among them) are skipped, and the plugin has to provide
them ([0007](0007-host-side-sampling-in-native-kernels.md)). Without vLLM's compiled kernels, anything vLLM does in
native code the plugin builds itself. vLLM is built from source on every install. Every capability on the card is
bounded by what torch-spyre can compile, which shapes most of the other records here.

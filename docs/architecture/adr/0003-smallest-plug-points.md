# 3. Adapt vLLM through its smallest plug points, never by forking model code

Status: Accepted

## Context

vLLM moves fast, and the plugin follows it closely: it bumps vLLM often, and its value is running vLLM's models and
features as they land. Every line copied from vLLM and edited is a line to re-sync on each bump, and the parts the
plugin needs to change (layers, the model runner, attention) are the ones vLLM changes most
([#906](https://github.com/torch-spyre/spyre-inference/issues/906)). A copied model file also stops receiving
upstream fixes the day it is copied.

vLLM offers seams for out-of-tree platforms: custom ops that an out-of-tree class can replace, a model registry, a
platform interface with hooks, a device communicator. The first Spyre layers bypassed them with their own wrapping
and their own compile, which then kept vLLM's compilation interface and later features out of reach
([s-i #842](https://github.com/torch-spyre/sendnn-inference/pull/842)). Some of what the plugin needs has no seam at
all.

## Decision

We will change vLLM's behaviour through the smallest plug point that holds the change, and never by copying a model
file or a whole class to edit it. In order of preference: replace a custom op with an out-of-tree implementation;
register a model subclass that overrides only what differs; add a mixin that overrides one hook; implement a platform
hook. When vLLM has no hook, we override the smallest method that contains the change and defer the rest to the
parent; where there is no class to subclass either, patching the upstream module at startup is the last resort.
Verbatim copies of upstream code, kept unedited, are allowed only in the plugin's vendored folders (`_vendored/` and
`csrc/`), with the upstream source commit and the reason the pinned vLLM lacks it, and are re-synced on every bump. An upstream pull request that
would add a missing hook is a follow-up, never a reason to wait. The hive's automated pull request review checks this on every pull request
([#1659](https://github.com/torch-spyre/spyre-inference/pull/1659)).

## Consequences

A vLLM bump mostly touches the few places where the plugin overrides something, and upstream model fixes arrive for
free. New models usually need only a subclass or a registry entry.

Where vLLM has no seam, the plugin carries a full copy of a method and a test that catches upstream drift
([#1249](https://github.com/torch-spyre/spyre-inference/pull/1249)), or a patch of an upstream module, both of which
break on bumps in ways a subclass doesn't. Vendored native code has to be re-synced by hand. The rule is enforced by
review, so copies still slip in and have to be caught there. Asking upstream for hooks is slow and outside this
project's control.

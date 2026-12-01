# 10. Work around torch-spyre gaps locally, each tracked by a strict-xfail probe

Status: Accepted

## Context

Most of what fails when a model is brought up on Spyre is not this plugin's code but a gap in the stack under it: an
op torch-spyre doesn't lower, a layout or dtype it doesn't support, a collective the card's library lacks. torch-spyre
often hides the gap by running the op on the host, which is slower and takes another numerical path. The plugin
can't fix these gaps itself, and waiting for each fix would stall every model and feature behind the slowest one.

So the plugin works around them: a host bounce, padding to a stick, a different op sequence, compiling what fails
eagerly. Each workaround costs performance or complexity, and the stack under it moves every few weeks. Nothing in the
code says when a workaround stopped being needed, so it outlives its reason. Before probes, workarounds were silent,
and tests for the underlying primitive were deleted once a workaround landed, which left a later regression of the
same primitive hard to diagnose ([#277](https://github.com/torch-spyre/spyre-inference/pull/277)).

## Decision

We will work around a torch-spyre or card gap in this repo rather than wait for it upstream, and pair each workaround
with a probe: a small test of the primitive itself, marked as an expected failure in strict mode, that names the
upstream issue it waits on ([#204](https://github.com/torch-spyre/spyre-inference/pull/204),
[#387](https://github.com/torch-spyre/spyre-inference/pull/387)). When upstream fixes the gap, the probe passes, strict
mode turns that into a failure, and whoever sees it removes the workaround and keeps the probe as a regression test of
the primitive. Probes run in their own job, apart from the integration tests, so a flip never blocks an unrelated
pull request ([#719](https://github.com/torch-spyre/spyre-inference/pull/719)). A probe whose outcome depends on the
host rather than on torch-spyre, such as a timing probe, is the one case that may be non-strict
([#1123](https://github.com/torch-spyre/spyre-inference/pull/1123)). The same practice applies to gaps in upstream
vLLM that the plugin works around ([#1670](https://github.com/torch-spyre/spyre-inference/pull/1670)).

## Consequences

Bumping torch-spyre tells us which workarounds can go, instead of leaving them to be found by reading code. The probe
suite doubles as a map of what the stack can do today, and an issue to cite when asking upstream for a fix.

Probes need real cards, some need two, so they say nothing on a CPU-only host. A flipped probe still has to be acted
on by someone, and the job it fails in is easy to ignore. The practice is applied unevenly: when this record was
written, many of the torch-spyre issues cited in code comments had no probe, and a probe named in `AGENTS.md` had
already flipped. Code review is where a workaround without a probe gets caught. Because a probe already tracks it, a
new workaround needs no record of its own.

# 5. Compile time is a budgeted cost: fewer graphs over small step-time wins

Status: Accepted

## Context

On Spyre every compiled graph is a full Inductor and device-compiler run, which takes seconds to minutes, and every
shape is compiled at warmup ([0004](0004-every-compiled-shape-known-at-startup.md)). Warmup runs at every engine
start: on a developer's pod after each change, in every CI job, and on every deployment that scales up or restarts.
A compile cache helps a restart, but not the first start after a vLLM, torch-spyre or plugin bump, and CI often runs
cold.

The number of graphs grows multiplicatively. Each bucket on one axis multiplies the graphs on every other axis, and
each specialised variant, each extra encoder shape, and each graph split into more pieces adds its own. Most of these
are tempting one at a time: a graph specialised for one case is usually a little faster per step than a general
one. The history of the plugin is a series of such costs being paid back. A whole-model graph was faster per step, but
its compile time grew with depth until it was unusable
([#581](https://github.com/torch-spyre/spyre-inference/pull/581)). Dense compile sizes made warmup far longer than it
needed to be ([#718](https://github.com/torch-spyre/spyre-inference/pull/718)). Dense attention buckets made warmup
unaffordable at a long context ([#707](https://github.com/torch-spyre/spyre-inference/pull/707)).

## Decision

We will treat compile time as a cost we budget, not a free resource. A change that adds compiled graphs, whether
through a new bucket axis, denser buckets, a specialised variant, another encoder shape or a graph split into more
pieces, has to justify the warmup it adds against the step time it saves. It reports both, and when the trade is
close, fewer graphs win. Where torch-spyre allows it, one graph that covers a range of shapes is preferred over
several that each fit one exactly, even at some cost per step.

Alternatives we gave up: optimising step latency alone and accepting whatever warmup follows, which is how each of
the costs above arose; and relying on a compile cache to make warmup cheap, which leaves cold starts and every bump
paying in full.

## Consequences

Startup and CI time stay bounded as the plugin grows, and a reviewer has a rule to weigh a new graph against. The
hive's performance review flags changes that multiply warmup.

Some step time is left on the table on purpose: per-block compile gives up fusion across blocks
([0006](0006-compiled-by-default-one-graph-per-block.md)), coarse buckets pad more, and a dynamic range is slower than
an exact-fit graph ([0004](0004-every-compiled-shape-known-at-startup.md)). A change that is a clear win per step can
still be turned down, or asked to find a form that needs fewer graphs. Reporting warmup next to step time adds work to
perf pull requests.

# 1. Record architecture decisions

Status: Accepted

## Context

Much of spyre-inference is written by agents, and each session starts without the history of the code it changes.
The plugin's design lives in three places, none of which keeps the *why*. The
[plugin overview](../index.md) is long and current, but it describes how the code works, not which alternatives were
given up or what a choice protects. `AGENTS.md` mixes hardware constraints, decisions and mechanism in the same
paragraphs, so a reader can't tell a limit of the card from a choice the team could revisit. Commit messages and PR
discussions do keep the reasons, but nobody reads them before changing an area.

The readers most likely to undo a decision by accident are the ones who start fresh: they either follow a decision
without knowing what it protects, or reverse it without knowing why it was made. The plugin also sits between two
projects that move fast, vLLM and torch-spyre, so many choices are workarounds for a limit of one of them, and are
right to revisit once the limit is gone. Without a record, no one can tell which limit a choice was waiting on.

## Decision

We will keep architecture decision records in `docs/architecture/adr/`, in the format Michael Nygard describes in
[Documenting Architecture Decisions](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions). Each
record covers one decision, is numbered in order and never renumbered, and is superseded by a new record rather than
edited when the decision changes. A pull request that makes an architecturally significant decision adds or
supersedes a record in the same pull request. The working criteria for what counts, and what never does, are kept in
the "Architecture decision records" section of `AGENTS.md`, so they can be refined without a new record, and every
agent and reviewer that reads `AGENTS.md` applies the same tests. The plugin overview keeps the how and links the
record each of its sections rests on. RFCs in `docs/architecture/rfcs/` stay as they are: they propose designs, and a
record is written once a design is decided.

## Consequences

The reasons behind the design have a home that agents and reviewers are pointed at, and the hive (the repo's
automated pull request reviewers) checks pull requests against it. Writing a record adds a small cost to the few
changes that need one, and someone has to judge what counts; the criteria in `AGENTS.md` are drawn tightly, because most of this repo's pull requests (model
enablement, perf work, bumps) need none, and a log that records them turns into a changelog that nobody reads.

Records 0002 to 0009 were written after the fact, from the code at
[`a7f244d`](https://github.com/torch-spyre/spyre-inference/tree/a7f244d92985052900cf7a1556dcf90071855887) and the
pull requests each one cites, so their context is reconstructed, not remembered. They are marked Accepted because the
team made each decision in the pull requests they cite. Record 0007 started as the host-sampling record proposed in
[#1487](https://github.com/torch-spyre/spyre-inference/pull/1487).

# RFC: Adaptive draft verification on Spyre (DFlash/XPress)

| Field | Value |
|---|---|
| Status | Draft |
| Authors | Avishek Goswami ([@GOavi101](https://github.com/GOavi101)), Dilip B ([@dilipgb](https://github.com/dilipgb)), Rishika Kedia ([@rishikakedia](https://github.com/rishikakedia)) |
| Created | 2026-12-21 |
| Updated | 2026-12-23 |
| Discussion | To be linked when the RFC PR opens |
| Upstream | vLLM [adaptive verification](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/) (`vllm/v1/worker/gpu/spec_decode/{adaptive_verification,acceptance_estimator}.py`, v0.34.0) |
| Related | DFly-style drafting ([#1917](https://github.com/torch-spyre/spyre-inference/pull/1917)); suffix decoding on the V2 runner ([#1983](https://github.com/torch-spyre/spyre-inference/pull/1983), [#1984](https://github.com/torch-spyre/spyre-inference/pull/1984), [#1985](https://github.com/torch-spyre/spyre-inference/pull/1985)); [torch-spyre#5841](https://github.com/torch-spyre/torch-spyre/issues/5841) (topk/sort epic); prototype branch [`GOavi101:feat/spyre-adaptive-verification`](https://github.com/GOavi101/spyre-inference/tree/feat/spyre-adaptive-verification) |

## 1. Motivation

DFlash/XPress on the V2 runner drafts a whole block per step, 15 draft tokens plus the anchor for
the Qwen3 and Gemma 4 XPress checkpoints. The target verifies every draft, including the ones the
drafter itself is unsure of. vLLM v0.34.0 can verify only the drafts worth their cost
(`enable_adaptive_verification`):

- it predicts how likely the target is to accept each draft position;
- it admits the best draft slots up to the budget that maximizes expected accepted tokens per
  millisecond.

Spyre rejects that flag today, for three reasons:

1. **Its kernels are Triton-only.** The acceptance feature, the estimator's accumulate and refit,
   and the budget split across requests are Triton kernels with no host implementation
   (`kernels.UNSUPPORTED_KERNELS`).
2. **Its split runs on the device and hands attention upper bounds.** Upstream assigns the budget
   per request on the GPU, so attention sees only upper bounds of the query lengths. Spyre builds
   its attention metadata on the host and needs exact lengths.
3. **Its cost model replays CUDA graphs.** Spyre has none. It pads every step to a compiled bucket,
   so cost is a step function of the bucket, not of the token count.

This RFC describes a Spyre implementation behind `SPYRE_ADAPTIVE_VERIFICATION=1`:

1. **The decision on the host, before the step.** The budget and the split are fixed before the
   step runs, so every query length the attention metadata sees is exact.
2. **The acceptance feature and prediction on Spyre, in FP32.** They are computed from the draft
   logits already on the card, so two values per draft row return to the host.
3. **Step costs from warmup.** Each compiled bucket is timed at warmup, replacing CUDA-graph replay.

> **On today's buckets, adaptive verification reaches parity, not a gain**
>
> **Spyre's verify cost is nearly flat across the buckets a decode step uses: 117 / 116 / 125 ms at
> 1 / 16 / 64 tokens at batch size 1, and 117–128 ms up to 128 tokens at batch size 4. Dropping
> drafts rarely moves a step into a cheaper bucket, so the best budget is almost always "all
> drafts", and the feature pays only its overhead: −2.0% output throughput at batch size 1, within
> noise at batch size 4.** This RFC proposes the mechanism as opt-in. [§11](#11-out-of-scope-and-follow-ups)
> lists what would turn it into a gain.

## 2. Goals and non-goals

### Goals

- Implement upstream's adaptive verification for DFlash/XPress on the V2 runner, with no upstream
  vLLM patch.
- Keep upstream's estimator, budget rule and slot order, and depart only where Spyre needs it:
    - exact lengths decided on the host;
    - costs from warmup;
    - a tie-break for flat bucket costs.
- Compute the per-row feature and prediction on Spyre, so the drafter's logits do not cross to the
  host for it.
- Add no compiled shapes to the target, and compile every new graph at warmup, under the compile
  guard.
- With the flag unset, change nothing: no behaviour, shapes or startup time.

### Non-goals

[Out of scope and follow-ups](#11-out-of-scope-and-follow-ups) lists the follow-ups these become.

- A throughput gain on the current bucket set (see the callout in [§1](#1-motivation)).
- Upstream's `enable_adaptive_verification` flag. It stays rejected, with a message pointing at the
  Spyre flag.
- Suffix decoding. Its confidences come from its own acceptance counts, not from this estimator,
  and it is stacked on [#1985](https://github.com/torch-spyre/spyre-inference/pull/1985).
- A learned confidence head. The XPress checkpoints ship none.
- Moving XPress's argmax and top-128 shortlist onto Spyre. That is a separate change; this design
  does not depend on it.
- `num_speculative_tokens_per_batch_size`. It has no single verification width.

## 3. Background: the pinned upstream contracts

**Version basis.** Source references were checked against:

- spyre-inference main `a9d50ef1`;
- vLLM `v0.34.0` (`62d4bc3c7e`), as `uv.lock` resolves it;
- torch-spyre `18bcf253`, with RPM bundle `main_snap_2026_12_15_22`.

The prototype was measured on the earlier torch-spyre pin `af3ec04` (RPMs
`main_snap_2026_12_08_04`).

Notation:

- `B` is the number of requests in a step and `k` the drafts per request (15).
- `L = k + 1` is the draft block (16).
- `V` is the vocabulary (151,936 for Qwen3).
- `b` is a step's draft budget: the drafts admitted across the batch.

### 3.1 Upstream's adaptive verification in vLLM v0.34.0

| Part | Upstream implementation | Where it runs |
|---|---|---|
| Feature: `logit(max q)` per draft row | `_local_max_sumexp_kernel` | GPU, Triton |
| Prediction: `sigmoid(w · f + c_pos)` | `_predict_kernel` | GPU, Triton |
| Verdicts: IRLS statistics | `_accumulate_kernel` | GPU, Triton |
| Refit: one damped Newton step every 100 steps | `_refit_kernel` | GPU, Triton |
| Budget: argmax of expected tokens per ms | `AdaptiveVerificationManager.get_num_tokens` | Host |
| Split: best `b` slots by survival | `_assign_draft_token_budget_kernel` | GPU, Triton; attention sees upper bounds |
| Costs | `build_cost_tables_from_curves`, from CUDA-graph replay | Host |

The estimator is a logistic model with one slope shared across positions and one intercept per
position. It starts at slope 0.5 and intercept −0.2, and refits with damping 50 observations and
L2 1e-3. Survival is the running product of a request's predictions. New requests start at
confidence 1.0.

### 3.2 DFlash/XPress on the V2 runner

`SpyreDFlashSpeculator` (`spyre_inference/v1/worker/spyre/spec_decode.py`) runs upstream's DFlash
bookkeeping. For XPress, `propose_block` (`spyre_inference/models/qwen3_dflash.py`) works in three
steps:

1. It computes the drafter's logits `[B, L, V]` on Spyre.
2. It copies them to the host as FP32 and takes the argmax and top-128 there.
3. It refines the shortlist on Spyre.

The copy in step 2 costs 5.5–6.9 ms per step at `B = 1`, and 25–42 ms at `B = 4`.

### 3.3 Step costs on Spyre

A step pads to a compiled token bucket (`compile_sizes`, `SPYRE_ATTN_QUERY_BUCKETS`). Within a
bucket the cost is flat; it jumps only at a bucket edge. These were measured on the prototype,
Qwen3-8B at TP 1:

| Batch | Buckets (tokens) | Verify cost (ms) |
|---|---|---|
| 1 | 1 / 16 / 64 | 117 / 116 / 125 |
| 4 | 1 / 16 / 32 / 64 / 128 | 117–128 |

## 4. Op contract and current torch-spyre

### 4.1 Ops the feature and prediction use

| Op | Use | Status on the pin |
|---|---|---|
| FP16 → FP32 cast | Upcast the logits before `exp` | Works. The upcast copy-back of a stick dim ≤ 32 was fixed by [#6848](https://github.com/torch-spyre/torch-spyre/pull/6848) |
| `amax`, `eq`, `where`, `exp`, `sum` over `V` | Max and the sum of the other tokens | Works |
| `log`, `clamp`, `sigmoid`, `stack` | Feature and prediction | Works |
| Slice of a padded vocab | `V` padded to the stick | Works |

The graph is `torch.compile(fullgraph=True, dynamic=False)`, one per padded draft batch width. It
measured 0.63–0.83 ms per step on the card, with a maximum error of 3.5e-4 against the host
reference.

### 4.2 topk and argmax, for the XPress shortlist follow-up

The shortlist is outside this design (see [§2](#2-goals-and-non-goals)), but its state on
torch-spyre is what decides the gain in [§11](#11-out-of-scope-and-follow-ups):

| Measured on `af3ec04` | Fix | On the pin `18bcf253` |
|---|---|---|
| FP16 topk over more than 1024 elements refused: indices held in FP16 | [#7327](https://github.com/torch-spyre/torch-spyre/pull/7327) (int64 index, `spyre::topk`; [#5847](https://github.com/torch-spyre/torch-spyre/issues/5847)) | No |
| FP32 topk indices 40% set match: staggered input scrambled ([#5856](https://github.com/torch-spyre/torch-spyre/issues/5856)) | [#6793](https://github.com/torch-spyre/torch-spyre/pull/6793) | Yes |
| topk with k > 128 | [#5780](https://github.com/torch-spyre/torch-spyre/pull/5780) (multi-pass) | Yes |
| FP32 top-128 at `B = 1`: 17.9 ms on the card vs 6.55 ms for copy plus host | [#7346](https://github.com/torch-spyre/torch-spyre/pull/7346) (chunked topk, FP32 only: one row of 131,072 at k = 128 goes from 12.1 to 4.5 ms) | No |
| FP32 top-128 over `[60, 151936]`: dbo-opt `Immediate value out of boundary SFP_JCMP src1:1187` | None | To file (A1) |

## 5. Proposed architecture

| Stage | Feature and prediction | Decision | Draft logits copied to host |
|---|---|---|---|
| Main today | Not supported; upstream's flag is rejected | — | Full `[B, L, V]` FP32, for the XPress shortlist |
| Prototype v2 | Host, from the copied logits | Host | Full, as today |
| This RFC | Spyre, FP32 | Host, exact lengths | Full for the shortlist, as today; the feature adds `[2, B·L]` |
| After the shortlist follow-up | Spyre, FP32 | Host, exact lengths | `[B, L, 128]` values and indices |

`SPYRE_ADAPTIVE_VERIFICATION=1` selects it. The default is off.

Per step with drafts:

1. **Draft** (Spyre): the drafter's forward and XPress proposal, unchanged, with the logits kept as
   `last_draft_logits`.
2. **Score** (Spyre): `device_draft_acceptance` returns the feature and prediction per draft row.
   `[2, B·L]` FP32 returns to the host.
3. **Grade** (host, next step): `estimator.step` folds the target's verdicts on the previous drafts
   into the IRLS statistics. Every 100 steps it refits, and the coefficients on Spyre refresh.
4. **Decide** (host, in `prepare_inputs`): `choose_draft_budget` picks `b`;
   `assign_draft_budget` picks the slots; `compact_batch` and `reallocate_drafts` publish exact
   per-request lengths and logits offsets.
5. **Verify** (Spyre): the target runs on the trimmed batch, at the bucket of its token count.

## 6. Component design

The components live in `spyre_inference/v1/spec_decode/adaptive.py` unless noted.

### 6.1 Feature: `device_confidence_features`

For each draft row the feature is:

```text
f = −log Σ_{z ≠ argmax} exp(z/T − max/T)
```

This is the drafter's top-token log-odds, the feature upstream's estimator reads. Temperature-0 rows
are left unscaled, as in upstream, and the result is clamped to ±40.

The top token is excluded by value (`where(is_max, 0, exp(...))`), and any other tied maxima are
added back as `count − 1`. The other order, adding `count` and then subtracting 1, cancels
catastrophically for a confident drafter: the small complement rounds away and the feature
saturates at the clamp. The sum is floored at 1e-30 before the `log`, instead of taking `log(0)`.
`draft_confidence_features` is the host reference used by the tests.

### 6.2 Prediction and estimator: `device_draft_acceptance`, `HostAcceptanceEstimator`

The prediction `sigmoid(row_slope · f + row_intercept)` runs in the same graph as the feature.
`row_coefficients` lays the coefficients out by row, with zeros for each block's anchor row. They
are uploaded only when `(estimator.version, padded width)` changes: `version` is bumped by each
refit.

The estimator mirrors upstream's `OnlineAcceptanceEstimator` on host tensors:

- `predict` stores the features and predictions by request state, and writes the confidences the
  budget reads by batch position. Padded warmup rows, `req_state_idx < 0`, are skipped.
- `step` grades the accepted prefix and the first rejection. It accumulates the arrowhead `XᵀWX`
  and `Xᵀr` per position.
- `_refit` takes one damped Newton step for the shared slope and the per-position intercepts. It
  logs the coefficients at debug level.

Accumulating and refitting touch `[max_num_reqs, k]` floats and cost about 0.03 ms on the host. They
stay there.

### 6.3 Budget and split: `HostAdaptiveVerification`

`HostAdaptiveVerification` implements the interface upstream's runner calls on
`adaptive_verification`: `get_num_tokens`, `compact_batch` and `reallocate_drafts`. So
`prepare_inputs` drives it unchanged.

- **Budget.** `choose_draft_budget` evaluates every budget `b` up to the logits limit:
    - expected tokens are the bonus token of each sampling request, plus the top `b` survival
      scores;
    - cost is `draft_cost[B] + verify_cost[non_draft_tokens + b]`;
    - it returns the `b` with the best ratio of the two.
- **Tie-break.** Flat bucket costs make many budgets tie. Upstream's `argmax` takes the smallest,
  which fails on Spyre: once survival underflows it admits no drafts, the estimator observes
  nothing, and it never recovers. On the prototype this cost −44% throughput at `B = 1`. Spyre
  takes the largest of the tied budgets.
- **Split.** `assign_draft_budget` admits the globally best `b` slots by survival. Ties go to
  earlier requests, as in `_assign_draft_token_budget_kernel`. Survival never increases along a
  request, so each request keeps a prefix of its drafts.
- **Exact lengths.** `compact_batch` returns per-request token counts and `cu_num_logits` for the
  admitted drafts. `reallocate_drafts` publishes them and returns `None` for the device-decided
  lengths, because none exist. If the runner's batch order differs from the one the admission was
  computed for, it raises.

### 6.4 Step costs: `_profile_step_costs` (`warmup.py`)

After the buckets compile, warmup times:

- one forward per compiled token size, without attention, as warmup runs it;
- one draft batch per padded draft width.

Each time is the median of 3 runs, after a discarded first call, fenced with `spyre_fence`.
`build_cost_tables` turns the points into a non-decreasing step function of the padded size, and
extends it linearly past the largest point. Startup logs both curves.

### 6.5 Runner integration

| File | Change |
|---|---|
| `spyre_inference/v1/worker/spyre/model_runner.py` | Installs `HostAdaptiveVerification` as `adaptive_verification` when the flag is set and a speculator exists |
| `spyre_inference/v1/worker/spyre/spec_decode.py` | Estimator, compiled `device_draft_acceptance` under `compile_guard`, `_predict_acceptance` after each draft; `warm_draft_batches` split into `draft_batch_widths` and `run_dummy_draft_batch` for profiling |
| `spyre_inference/models/qwen3_dflash.py` | Keeps `last_draft_logits` on Spyre |
| `spyre_inference/v1/worker/spyre/kernels.py` | Notes the upstream kernels the Spyre path replaces |

### 6.6 Selection and configuration

| Setting | Effect |
|---|---|
| `SPYRE_ADAPTIVE_VERIFICATION=1` | Enables it. With no speculation it does nothing; with a method other than `dflash`, startup fails |
| `speculative_config.enable_adaptive_verification=true` | Rejected, with a message pointing at the flag above |

## 7. Implementation plan

1. **Port.** The host decision, the estimator, cost tables from warmup, the largest-budget
   tie-break, and the feature on the host, behind the flag.
2. **Feature and prediction on Spyre.** One compiled graph per draft width, and upload of the
   coefficients after each refit.
3. **Card tests and benchmark.** Pass the card tests and the serving comparison against the flag
   unset ([§12](#12-acceptance-criteria)). Merge as opt-in once the flag is within noise of
   flag-off.
4. **Budget refinements**, with a benchmark each: the noise margin and the bucket skip
   ([§10](#10-open-questions-and-resolved-review-points)).
5. **After the XPress shortlist moves to Spyre** (A2, A3): re-benchmark, and decide whether the
   feature should read the refined shortlist scores.

## 8. Compatibility

### 8.1 Upstream's adaptive verification

| | Upstream | Spyre |
|---|---|---|
| Feature, estimator, constants, refit | — | Same |
| Budget rule | Smallest of tied budgets | Largest of tied budgets |
| Slot order | — | Same |
| Request lengths | Upper bounds; split on the device | Exact; split on the host |
| Costs | CUDA-graph replay | Timed compiled buckets |
| Feature precision | Triton kernel | FP32 graph on Spyre; within 3.5e-4 of the host reference |

The tie-break is the only departure that changes which drafts are verified for the same
predictions and costs. With strictly increasing costs and no ties, the two pick the same budget.

### 8.2 Other speculative methods

The budget and the manager read only `draft_token_confidence_probs`, so any method that fills it can
reuse them. Upstream's suffix speculator fills it from its own Laplace-smoothed acceptance counts,
per match-length bucket and position. Supporting it on Spyre needs host versions of two things:

- the `ADAPTIVE` branch of `suffix_finalize`;
- `_suffix_observe_kernel`.

The stack under #1985 rejects adaptive verification for every method until those exist.

### 8.3 Compilation

The target gains no shapes. The drafter gains one acceptance graph per padded draft width.
`warm_draft_batches` compiles them all, and `compile_guard` watches them. With the flag unset,
nothing new is compiled or timed.

## 9. Alignment with the working prototype

The prototype is on
[`GOavi101:feat/spyre-adaptive-verification`](https://github.com/GOavi101/spyre-inference/tree/feat/spyre-adaptive-verification).
It implements [§5](#5-proposed-architecture) and [§6](#6-component-design) in full. A PR follows
this RFC.

### 9.1 Numerics on CPU

`tests/spec_decode/test_adaptive_verification.py` has 37 cases:

- The feature matches a float64 reference. The Spyre graph's function matches the host reference
  with and without vocab padding, including a confident row that the `count`-first order would
  saturate.
- The Spyre-path prediction matches the host prediction, and the coefficients refresh after a
  refit.
- `step` grades the accepted prefix and the first rejection. A refit moves the intercepts toward
  the outcomes, and a refit with no observations changes nothing.
- The slot split admits the best slots, with ties in request order, over 20 random seeds.
- Cost tables are step functions of the padded size. With flat costs, every draft that fits the
  bucket is admitted.

### 9.2 On the card

- The feature graph took 0.63–0.83 ms per step, against 6.6–16 ms for the host feature.
- `tests/e2e/test_xpress_v2.py -m model_quality` passes with the flag set and the compile guard on:
    - Qwen3 and Gemma 4 with the host feature;
    - Qwen3 with the Spyre feature.

### 9.3 Serving

Configuration:

- Qwen3-8B with `UIUC-SSAIL/Qwen3-8B-XPress-b16`, 15 speculative tokens, `xpress_topc` 128;
- TP 1, FP16, max model length 512;
- random prompts: 256 input tokens ± 50%, 128 output tokens, 100 prompts;
- warm compile cache, one run per leg.

| Prototype | Change | `B = 1` output throughput vs flag unset | `B = 4` |
|---|---|---:|---|
| v1 | Upstream's tie-break | −44% | — |
| v2 | Largest-budget tie-break | −3.2% | Within noise |
| v3 | Feature on Spyre | −2.0% | Within noise |

v3 cut the per-step overhead from 6.7 ms to 2.6 ms. The rest of the gap is that overhead, plus 35
extra steps (4,210 vs 4,175) where timing noise between nearly flat buckets admitted fewer drafts
than needed. The prediction on Spyre came after v3 and has not been benchmarked.

## 10. Open questions and resolved review points

### Open

- **Noise margin.** Should the budget take the largest `b` within (1 − ε) of the best ratio, with
  ε ≈ 1%? Timing noise between nearly flat buckets admits fewer drafts than needed on some steps.
- **Bucket skip.** When no smaller compiled bucket can be reached from the scheduled token count,
  should the step skip scoring and admit everything? That would make the common path free.
- **Feature source for XPress.** The feature reads the drafter's initial logits, not the refined
  shortlist scores that choose the proposed token. Should it move to the refined scores once the
  shortlist runs on Spyre?
- **Profiling without attention.** Verification is timed without attention. Is that accurate enough
  beyond 512 tokens of context, or should profiling include a representative attention call?
- **Gain on other configurations.** Does adaptive verification gain anything at batch sizes above
  4, at longer contexts, or on Gemma 4 26B-A4B, where the verify curve may be steeper?

### Resolved

- **Upstream's split on the device.** Not used: Spyre's attention metadata is built on the host and
  needs exact lengths. The host split matches the kernel's slot order.
- **Upstream's smallest-budget tie-break.** Replaced: under flat costs it reaches zero drafts and
  never recovers (−44% at `B = 1`).
- **The feature on the host.** Replaced by the Spyre graph: 6.6–16 ms to 0.63–0.83 ms per step.
- **Copying the logits as FP16 and widening on the host.** Rejected: 7.17 vs 5.80 ms at `B = 1`,
  and 89.95 vs 25.09 ms at `B = 4`.
- **A learned confidence head.** None to load: the XPress checkpoints ship none.
- **Suffix or n-gram statistics for DFlash.** Upstream's estimator does not use them. They are the
  suffix speculator's own mechanism ([§8.2](#82-other-speculative-methods)).

## 11. Out of scope and follow-ups

torch-spyre asks this design's follow-ups depend on:

| Ask | Issue | What | Needed for |
|---|---|---|---|
| A1 | **to file** | **Bug:** FP32 topk, k = 128 over `[60, 151936]`, fails in dbo-opt with `Immediate value out of boundary SFP_JCMP src1:1187` (`B = 4` × `L` rows minus the anchors) | The XPress shortlist on Spyre at `B ≥ 4` |
| A2 | [#7327](https://github.com/torch-spyre/torch-spyre/pull/7327), [#7346](https://github.com/torch-spyre/torch-spyre/pull/7346), [#7277](https://github.com/torch-spyre/torch-spyre/pull/7277) (merged) | Int64 topk index; chunked topk for a few long rows; the topk index laid out STANDARD before a gather | A spyre-inference pin that includes them |
| A3 | to file, if needed | Chunked topk for upcast FP16/BF16 inputs (#7346 splits FP32 only) | A shortlist that avoids the FP32 upcast |

Follow-ups in spyre-inference:

- **The XPress shortlist on Spyre.** Argmax and top-128 on the card, removing the full-logits copy
  (5.5–6.9 ms at `B = 1`, 25–42 ms at `B = 4`). It is the largest available per-step saving, and it
  lets the feature read the refined scores.
- **Suffix decoding with adaptive verification**, stacked on #1985: host `ADAPTIVE` finalize and
  `observe` kernels with triton-cpu parity cases. With no draft forward, and verification buckets
  at `B × (1 + k)` (#1984), suffix is where trimming is most likely to pay.
- **The budget refinements** in [§10](#10-open-questions-and-resolved-review-points).

## 12. Acceptance criteria

### Decision

- [ ] With the flag unset, no change in behaviour, compiled shapes or startup time.
- [ ] Upstream's `enable_adaptive_verification` is rejected with a pointer to the Spyre flag. The
  Spyre flag is rejected with any method other than `dflash`.
- [ ] `compact_batch` lengths are exact, and `reallocate_drafts` returns no device-decided lengths.
- [ ] Startup logs the profiled draft and verify costs.

### Numerics

- [ ] `tests/spec_decode/test_adaptive_verification.py` passes on CPU.
- [ ] On the card, the feature and prediction match the host reference within 1e-3, with and
  without vocab padding.
- [ ] `tests/e2e/test_xpress_v2.py -m model_quality` passes with the flag set for Qwen3 and Gemma 4,
  and the compile guard sees no compile after warmup.

### Serving

- [ ] A serving benchmark at `B = 1` and `B = 4` against the flag unset, reported as % change, with
  output throughput within run-to-run noise.
- [ ] No failed requests in any leg.

## 13. References

**spyre-inference (main `a9d50ef1`; prototype branch `feat/spyre-adaptive-verification`):**

- `spyre_inference/v1/spec_decode/adaptive.py` (prototype): `draft_confidence_features`,
  `device_confidence_features`, `device_draft_acceptance`, `inverse_temperature`,
  `HostAcceptanceEstimator`, `assign_draft_budget`, `build_cost_tables`, `time_ms`,
  `HostAdaptiveVerification`.
- `spyre_inference/v1/worker/spyre/spec_decode.py`: `SpyreDFlashSpeculator`,
  `_predict_acceptance`, `warm_draft_batches`.
- `spyre_inference/v1/worker/spyre/warmup.py`: `_profile_step_costs`.
- `spyre_inference/models/qwen3_dflash.py`: `propose_block`, `_copy_logits_to_cpu`.
- `spyre_inference/v1/worker/spyre/kernels.py`: `UNSUPPORTED_KERNELS`.
- `spyre_inference/platform.py`: `_reject_unsupported_v2_features`.
- [ADR 0004](../adr/0004-every-compiled-shape-known-at-startup.md),
  [ADR 0007](../adr/0007-runner-on-host-model-on-spyre.md),
  [ADR 0008](../adr/0008-host-side-sampling-in-native-kernels.md).

**torch-spyre (pinned [`18bcf253`](https://github.com/torch-spyre/torch-spyre/tree/18bcf25365e971b38c48802700f1f3f3218723c4)):**

- [#6848](https://github.com/torch-spyre/torch-spyre/pull/6848) (DL16 → FP32 stick pair;
  [#6685](https://github.com/torch-spyre/torch-spyre/issues/6685)),
  [#6793](https://github.com/torch-spyre/torch-spyre/pull/6793) (staggered topk, sort, argmax;
  [#5856](https://github.com/torch-spyre/torch-spyre/issues/5856)),
  [#5780](https://github.com/torch-spyre/torch-spyre/pull/5780) (multi-pass topk).
- On main, not the pin: [#7327](https://github.com/torch-spyre/torch-spyre/pull/7327)
  ([#5847](https://github.com/torch-spyre/torch-spyre/issues/5847)),
  [#7346](https://github.com/torch-spyre/torch-spyre/pull/7346),
  [#7277](https://github.com/torch-spyre/torch-spyre/pull/7277).
- [#5841](https://github.com/torch-spyre/torch-spyre/issues/5841): topk/sort epic.

**vLLM (`v0.34.0`, [`62d4bc3c7e`](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)):**

- `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`: `AdaptiveVerificationManager`,
  `_assign_draft_token_budget_kernel`, `build_cost_tables_from_curves`.
- `vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py`: `OnlineAcceptanceEstimator`,
  `_local_max_sumexp_kernel`, `_predict_kernel`, `_accumulate_kernel`, `_refit_kernel`.
- `vllm/v1/worker/gpu/spec_decode/speculator.py`: `draft_token_confidence_probs`,
  `use_acceptance_estimator`.
- `vllm/v1/worker/gpu/spec_decode/suffix/speculator.py`: `_suffix_observe_kernel`, the `ADAPTIVE`
  branch of `_suffix_finalize_kernel`.

# The Integration Tier

The `integration` tier is the check a torch-spyre (or Spyre RPM) PR pays for on every push.
It answers one question: does this change break a Spyre-specific path in spyre-inference?
It is not where correctness, accuracy or model coverage is proven; `trunk` and the quality
gate do that, and `trunk` keeps running every e2e test.

## What runs

| Job | Selection | Runner |
|-----|-----------|--------|
| Unit-level shards (`test-smoke-unit-shard-*`) | `unit_smoke` (`SMOKE_UNIT_EXPR`), `--ignore=tests/e2e` | 1 card |
| e2e smoke shards (`test-e2e-smoke-shard-*`) | `e2e_smoke and not distributed` | 1 card |
| e2e smoke TP=2 shards (`test-e2e-smoke-dist-shard-*`) | `e2e_smoke and distributed` | 2 cards |
| Attention smoke (`test-attention-smoke`) | `attention_smoke` | 1 card |

Selection is opt-in throughout: `tests/e2e/` reaches the tier only through the `e2e_smoke`
marker, the rest of `tests/` only through `unit_smoke`, and decoder attention only through
`attention_smoke`. A new test stays out unless someone tags it. The tagged cases keep their other
markers, so they also run in the full smoke and distributed shards under the other tiers;
the opt-in set is a copy, not a move.

To see exactly what a torch-spyre PR pays for:

```bash
pytest -m e2e_smoke --collect-only -q
pytest -m unit_smoke --ignore=tests/e2e --collect-only -q
make tests TEST_TYPE=integration   # the whole tier, unsharded
```

## Admission criteria

Tag a row with `marks=pytest.mark.e2e_smoke` (or a whole function with
`@pytest.mark.e2e_smoke`) only if all of these hold:

- **Names a distinct path.** The entry covers a Spyre-specific path: a kernel, lowering,
  layout, cache, padding pass or parallel mode. No current `e2e_smoke` entry covers the same
  path. "Another model" is not a path; "the `head_size=32` opaque encoder-attention
  fallback" is.
- **Not already covered more cheaply.** If a unit-level or model-level test already in the
  tier (`tests/custom_ops/`, `tests/models/`, `tests/attention/` via `attention_smoke`)
  reaches that path on card, don't admit it. For example, the compiled Pixtral graphs are
  covered by `tests/models/test_pixtral_vision.py`, so no compiled Ministral e2e case is
  needed for them.
- **Cheapest representative.** Use the smallest model that reaches the path
  (micro-g3.3, granite-embedding-30m, or a truncated or dummy-weight config where one exists).
  Pick one mode (compiled, unless the path is eager-only) and one parametrize row, not the
  whole function. Keep `max_model_len` and the prompts short.
- **Small.** About 10 minutes or less in a cold CI run (a compile-cache miss, which is what
  a torch-spyre PR sees), not a warm local rerun. State the figure in the PR and where it
  came from (a CI run's JUnit, or `test-durations.json`).
- **Stable.** Not xfail, no open flake issue, and green on the last 10 `trunk` runs. The tier
  gates other repos' PRs, so a flaky entry costs their authors, not just us.
- **Fits the budget.** The `e2e_smoke` total stays around 90 minutes, cold. Check it with
  `pytest -m e2e_smoke --collect-only -q` against the latest `test-durations.json`. If the
  case would go over, the same PR removes or shrinks another entry (see below).

There is deliberately no CI guard: test timings swing widely with compile-cache warmth, so a
hard limit would either flake or need slack wide enough to be useless. Reviewers enforce the
policy. The same policy covers `attention_smoke`.

The compiled gemma-4 MoE case runs `joerunde/gemma-4-moe-nano`, the 26B-A4B layout at 6
layers, so the suite's only end-to-end MoE model fits the size limit.

These device paths ran in the integration tier before `e2e_smoke` and were left out on
purpose when the set was first audited. The set was already at its budget, so a torch-spyre
regression on them is caught in `trunk`, not here:

- whole-model compile granularity (`test_whole_model_granularity`); block discovery and
  the granularity switch are covered on host by `tests/runtime/test_compile_granularity.py`
- FP8 KV cache at TP1 (`test_fp8_kv_cache_tracks_the_fp16_cache`); the TP2 run is in, as the
  last leg of `test_tp2_compiled_llm_generate_matches_tp1[micro-g3.3]`
- logprobs independent of KV-bucket padding (`test_logprobs_do_not_depend_on_the_padded_blocks`)
- the compiled gemma-3-1b decoder (sliding-window attention); its slot went to the gemma-4 MoE case

A later audit removed these duplicates. Each still runs in `trunk`:

- eager TP2 (`test_tp2_llm_generate_matches_tp1`); compiled is the serving default, and
  `test_tp2_compiled_llm_generate_matches_tp1[micro-g3.3]` checks the same TP1-vs-TP2 match
- the TP2 kernel cache (`test_kernel_cache[tp2-shared]`); `[tp1-shared]` checks the same
  cache, and TP2 only adds the per-rank key
- the compiled micro-g3.3 decoder (`test_basic_llm_inference[micro-g3.3]`); the TP1 leg of
  `test_tp2_compiled_llm_generate_matches_tp1[micro-g3.3]` checks its greedy output, and the
  `[micro-g3.3-fp8]` row compiles the same model

Admitting one of these follows the swap rule below.

## Unit-level selection

`unit_smoke` holds one cheap on-card row per torch-spyre path: a lowering, layout, kernel or
runtime path (matmul, FP8 `_scaled_mm`, norms, rotary, conv, the MoE regions, compiled vision
graphs, pooling, host-to-device upload). Host-only tests stay out: they run in every other
tier. On a parametrized function, `@pytest.mark.unit_smoke(rows=["<id>", ...])` tags only the
named rows; a run selecting `unit_smoke` fails collection if a name matches no row.
`SMOKE_UNIT_EXPR` excludes the markers of rows that need other hardware or run in jobs of
their own (`distributed`, `upstream`, `probe`, ...), but not `attention`: a tagged row always
runs, and overlap with `attention_smoke` is for review to catch.

The admission criteria above apply, scaled down: a distinct path, the cheapest row that reaches
it, and stable. Keep the set within about 15 minutes cold over the unit-level shards. When a
torch-spyre regression slips through to `trunk`, tag the cheapest row that would have caught it.

## The swap rule

The budget is fixed, so admitting over it means removing something. The PR author proposes
the swap, comparing the two entries' paths, cost and failure history, and the reviewer
decides. Raising the budget is a separate, explicit decision by the CI owners, never a side
effect of an admission PR.

The PR that adds the marker is the admission. Its description names the path covered, the
cold-run cost and any swap.

## Removal and review

Remove an entry when another entry or a cheaper unit-level test comes to cover its path,
when it has grown well past the size limit and can't be brought back down, or when it goes
xfail or flaky. Removing an entry only drops the marker; the test keeps running in `trunk`.

Review the whole set quarterly. Re-check that each entry's path is still distinct, and look
at which entries actually caught a torch-spyre regression. A path that has never failed is
not removed for that alone; it is still the cheap guard on its path.

## The regression tier

`regression` is the broader tier other repos' tooling can request. It is the integration
tier plus one more opt-in marker, `regression_extra`: the product-model quality cases and the
one heavy compiled vision path that integration leaves out. This repo's own PRs, merge queue
and pushes always run `trunk`, which is every test, so a case outside both sets keeps its
coverage there.

```bash
pytest -m regression_extra --collect-only -q   # what regression adds on top of integration
make tests TEST_TYPE=regression                # the whole tier, unsharded
```

Admission to `regression_extra` follows the policy above with relaxed numbers:

- The case names a shipped model family, a serving config, or a distinct path that
  integration doesn't cover.
- It takes about 20 minutes or less cold.
- The `regression_extra` total stays around 60 minutes, with the same swap rule.
- It is stable, and the PR that adds the marker is the admission. There is no CI guard.

The compiled `test_single_image_prompt_produces_output` case is over the per-case limit. It
is admitted as the named exception for compiled vision, and it is the first entry to drop
once a cheaper compiled vision case exists.

## Shard counts

`SMOKE_UNIT_SHARDS`, `E2E_SMOKE_SHARDS`, `E2E_SMOKE_DIST_SHARDS` and
`REGRESSION_EXTRA_SHARDS` in the `Makefile` set
the counts, and CI plans one job per shard from each suite's entry in
`.github/test-matrix.yaml`. Resize them with the `rebalance-test-shards` skill;
`tests/test_sharding.py` checks that every shard gets a job.

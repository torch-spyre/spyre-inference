---
name: rebalance-test-shards
description: Recompute the CI shard count per test suite from recorded durations and apply it to the Makefile, which the CI planner reads. Use when a test suite has grown or shrunk and a shard job now runs too long (or wastefully short), when someone asks to rebalance/resize the test shards, or after a large batch of tests is added or removed. The Makefile *_SHARDS counts are the only copy (guarded by tests/test_sharding.py).
---

# Rebalance test shards

CI fans each suite out across `*_SHARDS` parallel jobs and balances them by measured
runtime; this skill resizes the shard **count** so the busiest shard's test time stays
under the wall-clock budget (default 10 min) without over-sharding. It touches CI config
only — no production code.

The count lives in **one** place, the Makefile `*_SHARDS` default. CI's planner
(`.github/scripts/plan_test_matrix.py`) reads it through `make print-shards` and creates one
leg per shard from the suite's single entry in `.github/test-matrix.yaml`, so the CI matrix
needs no edit.

## 1. Get the recommendation

```bash
python3 .github/scripts/rebalance_test_shards.py            # pulls newest passing main durations
# or, offline / to reuse a file:
python3 .github/scripts/rebalance_test_shards.py --durations test-durations.json
python3 .github/scripts/rebalance_test_shards.py --max-minutes 8   # tighter budget
```

The script runs `pytest --collect-only` per suite, so run it where collection imports
succeed — the CI image or a full local checkout. If it exits complaining collection
failed, the environment isn't ready; don't guess the numbers by hand.

Read the `REC` column. Suites where `REC` equals the current count need no change. A
`<- single test over budget` flag means one test alone exceeds the budget — sharding
can't fix that; leave the suite and tell the maintainer to split or speed up that test.
The `new` column is collected tests with no recorded duration yet (excluded from the
estimate); a large `new` count means the recommendation is provisional until they run
once.

## 2. Apply each changed suite to the Makefile

For every suite whose `REC` differs from its current count, set its default to REC:

| suite | Makefile var |
|-------|--------------|
| smoke | `SMOKE_SHARDS` |
| smoke-unit | `SMOKE_UNIT_SHARDS` |
| e2e-smoke | `E2E_SMOKE_SHARDS` |
| e2e-smoke-dist | `E2E_SMOKE_DIST_SHARDS` |
| regression-extra | `REGRESSION_EXTRA_SHARDS` |
| attn | `ATTN_SHARDS` |
| upstream | `UPSTREAM_SHARDS` |
| dist | `DIST_SHARDS` |
| probe | `PROBE_SHARDS` |
| quality | `QUALITY_SHARDS` |

Do **not** touch `.github/test-matrix.yaml` or `_test_leg.yaml`: the planner numbers the
shard legs and their `(shard k/N)` labels, and every leg carries its own pod-level retry. A
new sharded suite also needs its `*_SHARDS` variable in the Makefile's `print-shards` target.

The e2e-smoke and regression-extra suites are sized by their admission budgets
(`docs/contributing/integration-tier.md`), not just the per-shard ceiling: if a total has
grown past its budget (~90 min / ~60 min), flag it to the maintainer instead of only adding
shards.

## 3. Verify the plan

```bash
uv run pytest tests/test_sharding.py -m "not upstream" -q
```

`test_matrix_shard_entries_match_makefile_counts` must pass before you open the PR: the
planned shard ids are exactly `0..N-1` for the Makefile's N. A mismatch means a shard's tests
never run in CI. `pytest .github/scripts/test_plan_test_matrix.py` checks the planner itself.

## 4. Open the PR

Hand off to the `prepare-pull-request` skill. In the body, state the old→new counts per
suite and the durations run the numbers came from.

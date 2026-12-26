SHELL := /bin/bash
.DEFAULT_GOAL := help

# TEST_TYPE selects which subset of tests to run (uniform knob across the
# product repos: torch-spyre, hf-adapters, spyre-inference). These tier names
# are literal, first-class values -- there is no alias-resolution layer:
#   unit        — all spyre-native tests (per-op + attention + distributed);
#                 excludes the heavy upstream-vLLM suites
#   integration — the opt-in unit_smoke tests (tests/e2e excluded) plus the
#                 opt-in e2e_smoke and attention_smoke subsets (TEST_TYPE=smoke
#                 by itself is rejected below)
#   regression  — integration plus the opt-in regression_extra set
#                 (cross-repo dispatches)
#   trunk       — everything; this repo's own PR, merge-queue and push CI
#   perf        — vLLM benchmark suite (perf-tests target), not a pytest
#                 marker subset
# Empty / unset defaults to "regression". This Makefile is the single source
# of truth for the valid TEST_TYPE set and its validation -- _test_matrix.yaml
# resolves TEST_TYPE via `make -s print-test-type TEST_TYPE=...` instead of
# duplicating this logic in YAML.
TEST_TYPE ?= regression

empty :=
space := $(empty) $(empty)
VALID_TEST_TYPES := unit integration regression trunk perf
VALID_TEST_TYPES_DISPLAY := $(subst $(space), | ,$(VALID_TEST_TYPES))

# "smoke" is the internal marker-combo this Makefile maps "integration" to
# (see MARK_EXPR below) -- not itself a valid top-level tier, so a caller
# reaching for the old name gets pointed at the replacement instead of the
# generic "Invalid TEST_TYPE" error below.
ifeq ($(strip $(TEST_TYPE)),smoke)
$(info ::error::TEST_TYPE=smoke is not a valid tier -- use TEST_TYPE=integration to run that suite. Valid: $(VALID_TEST_TYPES_DISPLAY))
$(error TEST_TYPE=smoke rejected)
endif

ifeq ($(filter $(TEST_TYPE),$(VALID_TEST_TYPES)),)
$(info ::error::Invalid test_type '$(TEST_TYPE)'. Valid: $(VALID_TEST_TYPES_DISPLAY))
$(error Invalid TEST_TYPE '$(TEST_TYPE)')
endif

# Flags passed verbatim to pytest. Mirrors the CI invocation so `make test`
# reproduces CI verbosity; override e.g. `make test PYTEST_ARGS="-x -q"`.
PYTEST_ARGS ?= -s -vvv

# Set before the interpreter, not in configure_threading: torch sizes its OpenMP pool
# at import, and vLLM's per-test fork then segfaults in gomp_team_start.
OMP_THREADS ?=
OMP_ENV := $(if $(OMP_THREADS),OMP_NUM_THREADS=$(OMP_THREADS))

# When set, write JUnit XML here (CI callers set this to collect results
# for artifact upload / result ingestion). Unset = no JUnit file.
JUNIT_XML ?=
# testtype__ tag for runs outside GHA, whose run-matrix-config action exports the declared set itself.
export SPYRE_TEST_TIER ?= $(TEST_TYPE)
ifneq ($(JUNIT_XML),)
JUNIT_ARGS := --junitxml=$(JUNIT_XML)
else
JUNIT_ARGS :=
endif

# --- Coverage ---------------------------------------------------------------
# Opt-in via COVERAGE=1: run-one exports COVERAGE_PROCESS_START so every
# interpreter it spawns (pytest + vLLM workers) starts coverage. coverage's
# shipped a1_coverage.pth startup hook fires on that env var, so no PYTHONPATH
# bootstrap is needed. As a command-line var, COVERAGE propagates to the
# fan-out sub-makes automatically.
COVERAGE ?=
COVERAGE_RC := $(CURDIR)/.coveragerc
# `coverage` tool for the coverage target. Standalone hosts without the venv
# (e.g. GHA's fan-in) override COVERAGE_TOOL=coverage.
COVERAGE_TOOL ?= uv run --no-sync coverage
# Dir of .coverage.* files to combine. Empty = current dir.
COVERAGE_DATA ?=

ifneq ($(COVERAGE),)
COVERAGE_ENV := COVERAGE_PROCESS_START="$(COVERAGE_RC)"
else
COVERAGE_ENV :=
endif

# Map TEST_TYPE to a pytest -m marker expression. trunk -> no filter (all
# tests) plus --upstream, since upstream tests are opt-in and an empty
# marker expression no longer selects them; regression -> only the
# regression_extra subset (the tests-regression target adds the integration combos).
# MARK_OVERRIDE bypasses TEST_TYPE entirely for callers that
# need a marker expression finer than the 3 coarse tiers (e.g. CI splitting
# the "regression"-only upstream suites into separate parallel jobs) -- set
# MARK_OVERRIDE and the TEST_TYPE mapping below is skipped.
# perf is NOT a pytest marker subset: it is a benchmark mode of `make tests`
# that shells out to the vLLM benchmark suite (perf-tests target) instead of
# pytest, so it has no MARK_EXPR. It is accepted here (not rejected) and the
# `tests` target routes it to perf-tests. This keeps perf on the SAME
# `make tests TEST_TYPE=...` entry point as the sibling repos (torch-spyre,
# hf-adapters), so CI drives every suite through one knob.
# The integration tier's unit-level selection: opt-in, like e2e_smoke (docs/contributing/integration-tier.md).
SMOKE_UNIT_EXPR := unit_smoke and not (distributed or distributed_tp4 or upstream or probe or model_quality)

ifneq ($(MARK_OVERRIDE),)
MARK_EXPR := -m "$(MARK_OVERRIDE)"
else ifeq ($(TEST_TYPE),regression)
# Only the regression_extra part; `make tests` adds the integration combos (tests-regression).
MARK_EXPR := -m "regression_extra and not (distributed or upstream)"
else ifeq ($(TEST_TYPE),trunk)
MARK_EXPR :=
UPSTREAM_ARG := --upstream
else ifeq ($(TEST_TYPE),perf)
MARK_EXPR :=
else ifeq ($(TEST_TYPE),integration)
# Unit-level part only: tests/e2e enters integration via e2e_smoke (see tests-integration).
MARK_EXPR := -m "$(SMOKE_UNIT_EXPR)"
E2E_IGNORE_ARG := --ignore=tests/e2e
else ifeq ($(TEST_TYPE),unit)
# model_quality is scheduled trunk only (_test_matrix.yaml), so it stays
# out of the unit tier as well. distributed_tp4 has its own 4-card job.
MARK_EXPR := -m "not (upstream or model_quality or distributed_tp4)"
else
# The validation above already rejected any type outside VALID_TEST_TYPES, so
# a value that reaches here IS valid but has no marker mapping above -- i.e. a
# new type was added to VALID_TEST_TYPES without a case here. Point at the fix.
$(error TEST_TYPE '$(TEST_TYPE)' has no pytest marker mapping in this Makefile; add a case above)
endif

# Root all-suite JUnit output under one directory so a caller can glob it in
# one shot (ingest_xml.py globs `${RESULTS_DIR}/*.xml` non-recursively).
RESULTS_DIR ?= .

.PHONY: help test tests run-one aiu-setup perf-tests perf-legs coverage print-test-type print-shards \
        test-smoke test-smoke-shard test-smoke-unit-shard test-quality test-quality-shard \
        test-e2e-smoke test-e2e-smoke-shard test-e2e-smoke-dist-shard tests-integration \
        test-regression-extra test-regression-extra-shard tests-regression \
        test-probes test-probes-shard \
        test-attention test-attention-shard test-attention-smoke test-triton-cpu \
        test-distributed test-distributed-shard test-distributed-tp4 \
        test-upstream test-upstream-shard \
        test-upstream-distributed \
        tests-single-card tests-multi-card tests-parallel print-test-targets

help: ## Show this help message
	@awk 'BEGIN {FS = ":.*?## "} /^[0-9a-zA-Z_-]+:.*?## / {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""
	@echo "Variables: TEST_TYPE=unit|integration|regression|trunk|perf (default regression), MARK_OVERRIDE (raw -m expr, bypasses TEST_TYPE),"
	@echo "  PYTEST_ARGS (default '$(PYTEST_ARGS)'), JUNIT_XML (single-run path; unset = no JUnit file),"
	@echo "  RESULTS_DIR (aggregate JUnit output dir for TEST_TYPE=regression/trunk, default '$(RESULTS_DIR)'),"
	@echo "  PARALLEL=auto|N (trunk: run the CI shards at once, one card set each),"
	@echo "  COVERAGE=1 (measure coverage during test runs), then \`make coverage\` to aggregate"
	@echo "  (COVERAGE_DATA=dir of data files, COVERAGE_TOOL=coverage for a standalone runner)"

print-test-type: ## Internal: print the resolved/validated TEST_TYPE. Lets CI (_test_matrix.yaml) resolve TEST_TYPE via `make -s print-test-type TEST_TYPE=...` without duplicating this Makefile's validation logic.
	@echo "$(TEST_TYPE)"

# Marker set for GHA's _test_matrix.yaml is intentionally NOT duplicated in
# YAML: each matrix.cfg's "Run tests" step calls one of the test-<name>
# targets below by name, so this Makefile is the sole owner of the marker
# strings. Add/change a combo here only.

# The env sourcing itself must happen in every recipe shell (env vars can't
# persist across separate make/shell processes), but ibm-aiu-setup.sh's
# one-time host-level side effect (topo.json reset) only needs to happen once
# per `make test` invocation even though `test` fans out into 6 separate
# run-one sub-makes -- gated on a stamp file so repeat sub-makes skip it.
# define (not a target body) so run-one/perf-tests can inline the exact same
# setup commands via $(AIU_SETUP_CMD) without re-declaring them.
# A from-source build leaves a project .venv; prefer it so `uv run --active` targets
# it, not the image's baked venv that ibm-aiu-setup.sh re-activates in-shell. Prebaked
# images have no project .venv and fall through to $VIRTUAL_ENV.
AIU_SETUP_STAMP := /tmp/.spyre-inference-aiu-setup-done
# A PARALLEL=... shard (SPYRE_PARALLEL_WORKER set) skips the setup: it inherits the parent's
# env, and a re-run would race on aiu_env.sh and reset AIU_WORLD_SIZE to every card.
define AIU_SETUP_CMD
if [ -z "$${SPYRE_PARALLEL_WORKER:-}" ]; then \
if [ ! -f "$(AIU_SETUP_STAMP)" ]; then rm -f /tmp/etc/ibm/spyre/topo.json; touch "$(AIU_SETUP_STAMP)"; fi; \
unset _IBM_AIU_SETUP; \
set +e; \
source "$$HOME/.bashrc"; \
source /etc/profile.d/ibm-aiu-setup.sh; \
set -e; \
fi; \
if [ -d "$(CURDIR)/.venv" ]; then export VIRTUAL_ENV="$(CURDIR)/.venv"; export PATH="$(CURDIR)/.venv/bin:$$PATH"; fi
endef

aiu-setup: ## Internal: source ibm-aiu-setup.sh and run its one-time side effects (memoized via a stamp file for this run).
	$(AIU_SETUP_CMD)

# uv invocations below pass --active --no-sync: they must use the active venv
# ($VIRTUAL_ENV, repointed above to the project .venv when one is present) and skip
# re-resolution, since the lockfile pins wheels (torch +cpu, bitsandbytes) that have
# no ppc64le build even though the venv is already complete.
run-one: ## Internal: one pytest invocation for the resolved MARK_EXPR/JUNIT_ARGS.
	# ibm-aiu-setup.sh ends with a chmod of root-owned /tmp/etc that fails on
	# the Spyre image; env vars are already exported by then, so tolerate
	# that failure (handled by AIU_SETUP_CMD's set +e/-e wrap).
	$(AIU_SETUP_CMD); \
	echo "Running tests for TEST_TYPE=$(TEST_TYPE) MARK_OVERRIDE=$(MARK_OVERRIDE)..."; \
	$(OMP_ENV) $(COVERAGE_ENV) uv run --active --no-sync pytest $(PYTEST_ARGS) $(MARK_EXPR) $(UPSTREAM_ARG) $(E2E_IGNORE_ARG) $(JUNIT_ARGS)

test-smoke: ## Run the smoke marker combo (non-distributed, non-upstream, non-attention, non-probe, non-model-quality). Carries the compiled e2e cases.
	$(MAKE) run-one MARK_OVERRIDE='not (distributed or distributed_tp4 or upstream or attention or probe or model_quality)' JUNIT_XML=$(JUNIT_XML)

# The smoke suite is dominated by a handful of e2e model tests (including the
# compiled enforce_eager=False cases in tests/e2e/test_compile.py), so CI fans it
# out across parallel shard jobs the same way as attention. The plugin owns the
# weighted partition (--smoke-shards); it balances by recorded per-test runtime
# when a durations file is present (SPYRE_TEST_DURATIONS), else by e2e-path weight.
# SMOKE_SHARDS is the single source of truth for the count.
SMOKE_SHARDS ?= 11
SMOKE_SHARD_ID ?= 0
test-smoke-shard: ## Run one smoke shard (SMOKE_SHARDS=N SMOKE_SHARD_ID=i).
	$(MAKE) run-one MARK_OVERRIDE='not (distributed or distributed_tp4 or upstream or attention or probe or model_quality)' \
	  PYTEST_ARGS='$(PYTEST_ARGS) --smoke-shards=$(SMOKE_SHARDS) --smoke-shard-id=$(SMOKE_SHARD_ID)' \
	  JUNIT_XML=$(JUNIT_XML)

# CI runs one matrix job per shard as `test-smoke-shard-<i>` so each JUnit
# artifact name is unique; the pattern maps <i> to SMOKE_SHARD_ID.
test-smoke-shard-%:
	$(MAKE) test-smoke-shard SMOKE_SHARD_ID=$* JUNIT_XML=$(JUNIT_XML)

# The integration tier's unit-level jobs: SMOKE_UNIT_EXPR, tests/e2e excluded.
SMOKE_UNIT_SHARDS ?= 3
SMOKE_UNIT_SHARD_ID ?= 0
test-smoke-unit-shard: ## Run one unit-level smoke shard, tests/e2e excluded (SMOKE_UNIT_SHARDS=N SMOKE_UNIT_SHARD_ID=i).
	$(MAKE) run-one MARK_OVERRIDE='$(SMOKE_UNIT_EXPR)' \
	  PYTEST_ARGS='$(PYTEST_ARGS) --ignore=tests/e2e --smoke-unit-shards=$(SMOKE_UNIT_SHARDS) --smoke-unit-shard-id=$(SMOKE_UNIT_SHARD_ID)' \
	  JUNIT_XML=$(JUNIT_XML)

test-smoke-unit-shard-%:
	$(MAKE) test-smoke-unit-shard SMOKE_UNIT_SHARD_ID=$* JUNIT_XML=$(JUNIT_XML)

# Opt-in e2e subset for the integration tier (docs/contributing/integration-tier.md),
# split by card count so the 1-card cases don't hold a second card.
test-e2e-smoke: ## Run the whole e2e_smoke subset in one process (TP=2 cases skip on a 1-card host).
	$(MAKE) run-one MARK_OVERRIDE='e2e_smoke and not distributed_tp4' JUNIT_XML=$(JUNIT_XML)

E2E_SMOKE_SHARDS ?= 4
E2E_SMOKE_SHARD_ID ?= 0
test-e2e-smoke-shard: ## Run one 1-card e2e_smoke shard (E2E_SMOKE_SHARDS=N E2E_SMOKE_SHARD_ID=i).
	$(MAKE) run-one MARK_OVERRIDE='e2e_smoke and not (distributed or distributed_tp4)' \
	  PYTEST_ARGS='$(PYTEST_ARGS) --e2e-smoke-shards=$(E2E_SMOKE_SHARDS) --e2e-smoke-shard-id=$(E2E_SMOKE_SHARD_ID)' \
	  JUNIT_XML=$(JUNIT_XML)

test-e2e-smoke-shard-%:
	$(MAKE) test-e2e-smoke-shard E2E_SMOKE_SHARD_ID=$* JUNIT_XML=$(JUNIT_XML)

E2E_SMOKE_DIST_SHARDS ?= 1
E2E_SMOKE_DIST_SHARD_ID ?= 0
test-e2e-smoke-dist-shard: ## Run one 2-card e2e_smoke shard (E2E_SMOKE_DIST_SHARDS=N E2E_SMOKE_DIST_SHARD_ID=i). Needs 2 cards.
	$(MAKE) run-one MARK_OVERRIDE='e2e_smoke and distributed and not distributed_tp4' \
	  PYTEST_ARGS='$(PYTEST_ARGS) --e2e-smoke-dist-shards=$(E2E_SMOKE_DIST_SHARDS) --e2e-smoke-dist-shard-id=$(E2E_SMOKE_DIST_SHARD_ID)' \
	  JUNIT_XML=$(JUNIT_XML)

test-e2e-smoke-dist-shard-%:
	$(MAKE) test-e2e-smoke-dist-shard E2E_SMOKE_DIST_SHARD_ID=$* JUNIT_XML=$(JUNIT_XML)

# What the regression tier adds on top of integration (admission:
# docs/contributing/integration-tier.md). Trunk runs these cases in the full suites.
test-regression-extra: ## Run the regression_extra subset in one process. Needs 1 card.
	$(MAKE) run-one MARK_OVERRIDE='regression_extra and not (distributed or upstream)' JUNIT_XML=$(JUNIT_XML)

REGRESSION_EXTRA_SHARDS ?= 3
REGRESSION_EXTRA_SHARD_ID ?= 0
test-regression-extra-shard: ## Run one regression_extra shard (REGRESSION_EXTRA_SHARDS=N REGRESSION_EXTRA_SHARD_ID=i). Needs 1 card.
	$(MAKE) run-one MARK_OVERRIDE='regression_extra and not (distributed or upstream)' \
	  PYTEST_ARGS='$(PYTEST_ARGS) --regression-extra-shards=$(REGRESSION_EXTRA_SHARDS) --regression-extra-shard-id=$(REGRESSION_EXTRA_SHARD_ID)' \
	  JUNIT_XML=$(JUNIT_XML)

test-regression-extra-shard-%:
	$(MAKE) test-regression-extra-shard REGRESSION_EXTRA_SHARD_ID=$* JUNIT_XML=$(JUNIT_XML)

# The model-output quality gate. Two kinds of heavy case share it: the product-model output
# checks (`model_quality`; local, every case compiles a product model, up to the 31B decoders)
# and the GSM8K accuracy evals (`gsm8k`; each starts a vLLM server and runs a batched eval).
# The gsm8k evals live in the upstream vLLM tree and carry the `upstream` marker, so the combo
# names `upstream` on that branch: the gate detects it and clones the cached vLLM checkout (as
# test-upstream does), no --upstream flag needed. `not (distributed or upstream)` on the
# model_quality branch keeps those local and on one card.
test-quality: ## Run the model-output quality gate (product-model output checks + GSM8K accuracy evals). Unsharded (local full run). Needs 1 card.
	$(MAKE) run-one MARK_OVERRIDE='(model_quality and not (distributed or upstream)) or (gsm8k and upstream)' JUNIT_XML=$(JUNIT_XML)

# CI fans the gate out across parallel 1-card shard jobs like smoke/attention; the plugin's
# weighted partition (--quality-shards) balances by recorded runtime when a durations file
# is present, else by the decoder/eval-vs-encoder path weight. No partition beats the slowest
# single case, so that bounds the useful count. QUALITY_SHARDS is the single source of truth.
QUALITY_SHARDS ?= 5
QUALITY_SHARD_ID ?= 0
test-quality-shard: ## Run one quality shard (QUALITY_SHARDS=N QUALITY_SHARD_ID=i). Needs 1 card.
	$(MAKE) run-one MARK_OVERRIDE='(model_quality and not (distributed or upstream)) or (gsm8k and upstream)' \
	  PYTEST_ARGS='$(PYTEST_ARGS) --quality-shards=$(QUALITY_SHARDS) --quality-shard-id=$(QUALITY_SHARD_ID)' \
	  JUNIT_XML=$(JUNIT_XML)

# CI runs one matrix job per shard as `test-quality-shard-<i>` so each JUnit
# artifact name is unique; the pattern maps <i> to QUALITY_SHARD_ID.
test-quality-shard-%:
	$(MAKE) test-quality-shard QUALITY_SHARD_ID=$* JUNIT_XML=$(JUNIT_XML)

test-probes: ## Run the torch-spyre backend probes (excluded from integration), unsharded (local full run).
	$(MAKE) run-one MARK_OVERRIDE='probe and not upstream' JUNIT_XML=$(JUNIT_XML)

# The 2-card probe suite is sharded across parallel 2-card CI jobs, like the
# distributed suite; the weighted partition (--probe-shards) balances by recorded
# runtime when a durations file is present, else evenly. PROBE_SHARDS is the count.
PROBE_SHARDS ?= 1
PROBE_SHARD_ID ?= 0
test-probes-shard: ## Run one probe shard (PROBE_SHARDS=N PROBE_SHARD_ID=i). Needs 2 cards.
	$(MAKE) run-one MARK_OVERRIDE='probe and not upstream' \
	  PYTEST_ARGS='$(PYTEST_ARGS) --probe-shards=$(PROBE_SHARDS) --probe-shard-id=$(PROBE_SHARD_ID)' \
	  JUNIT_XML=$(JUNIT_XML)

# CI runs one matrix job per shard as `test-probes-shard-<i>` so each JUnit
# artifact name is unique; the pattern maps <i> to PROBE_SHARD_ID.
test-probes-shard-%:
	$(MAKE) test-probes-shard PROBE_SHARD_ID=$* JUNIT_XML=$(JUNIT_XML)

test-attention: ## Run the decoder-attention marker combo (attention minus the encoder split), one process.
	$(MAKE) run-one MARK_OVERRIDE='attention and not encoder_attention and not (distributed or upstream)' JUNIT_XML=$(JUNIT_XML)

# Decoder attention is sharded across parallel CI jobs: the compiled
# (STOCK on device) cases dominate runtime and grow HBM within a process, so
# each shard runs as its own process (own card in CI, sequential locally) to
# bound per-process growth and cut wall-clock to the slowest shard. The plugin
# owns the partition (--attn-shards), balancing by recorded per-test runtime when
# a durations file is present else by compiled-case weight; this only threads the
# knobs through. ATTN_SHARDS is the single source of truth for the count.
ATTN_SHARDS ?= 8
ATTN_SHARD_ID ?= 0
test-attention-shard: ## Run one decoder-attention shard (ATTN_SHARDS=N ATTN_SHARD_ID=i).
	$(MAKE) run-one \
	  MARK_OVERRIDE='attention and not encoder_attention and not (distributed or upstream)' \
	  PYTEST_ARGS='$(PYTEST_ARGS) --attn-shards=$(ATTN_SHARDS) --attn-shard-id=$(ATTN_SHARD_ID)' \
	  JUNIT_XML=$(JUNIT_XML)

# CI runs one matrix job per shard as `test-attention-shard-<i>`, so each job's
# JUnit artifact name (junit-<target>.xml) is unique; the pattern maps <i> to
# ATTN_SHARD_ID. ATTN_SHARDS (the total) comes from its default above.
test-attention-shard-%:
	$(MAKE) test-attention-shard ATTN_SHARD_ID=$* JUNIT_XML=$(JUNIT_XML)

test-encoder-attention: ## Run the encoder-attention marker combo (its own job).
	$(MAKE) run-one MARK_OVERRIDE='encoder_attention and not (distributed or upstream)' JUNIT_XML=$(JUNIT_XML)

# Small decoder-attention subset; the full attention suite is excluded from the integration
# tier, so this is the only attention the upstream dispatch exercises. Also marked `attention`,
# so the same cases still run inside the full shards under the other tiers.
test-attention-smoke: ## Run the small attention smoke subset (integration-tier attention coverage). Needs 1 card.
	$(MAKE) run-one MARK_OVERRIDE='attention_smoke and not (distributed or upstream)' JUNIT_XML=$(JUNIT_XML)

# The only suite that needs triton (the triton-cpu group). CPU-only, x86-only.
test-triton-cpu: ## Run the MRV2 host-kernel parity tests against triton-cpu. Needs `uv sync --group dev --group triton-cpu`.
	$(MAKE) run-one MARK_OVERRIDE='triton_cpu' JUNIT_XML=$(JUNIT_XML)

test-distributed: ## Run the distributed marker combo (excludes probes; they run in test-probes), unsharded.
	$(MAKE) run-one MARK_OVERRIDE='distributed and not (upstream or probe)' JUNIT_XML=$(JUNIT_XML)

# The distributed (TP=2) suite is sharded across parallel 2-card CI jobs. Each
# case spawns a TP=2 subprocess pair, so the model-run cases dominate; the
# weighted partition (--dist-shards) balances by recorded runtime when a
# durations file is present, else evenly. DIST_SHARDS is the source of the count.
DIST_SHARDS ?= 3
DIST_SHARD_ID ?= 0
test-distributed-shard: ## Run one distributed shard (DIST_SHARDS=N DIST_SHARD_ID=i). Needs 2 cards.
	$(MAKE) run-one MARK_OVERRIDE='distributed and not (upstream or probe)' \
	  PYTEST_ARGS='$(PYTEST_ARGS) --dist-shards=$(DIST_SHARDS) --dist-shard-id=$(DIST_SHARD_ID)' \
	  JUNIT_XML=$(JUNIT_XML)

# CI runs one matrix job per shard as `test-distributed-shard-<i>` so each JUnit
# artifact name is unique; the pattern maps <i> to DIST_SHARD_ID.
test-distributed-shard-%:
	$(MAKE) test-distributed-shard DIST_SHARD_ID=$* JUNIT_XML=$(JUNIT_XML)

test-distributed-tp4: ## Run the TP=4 distributed marker combo (distributed_tp4). Needs 4 cards.
	$(MAKE) run-one MARK_OVERRIDE='distributed_tp4 and not upstream' JUNIT_XML=$(JUNIT_XML)

# `not gsm8k` carves the GSM8K accuracy gate out of the upstream suite: the gsm8k evals
# carry the `upstream` marker but belong to the quality suite (test-quality above).
test-upstream: ## Run the upstream (non-distributed) marker combo, unsharded (local full run).
	$(MAKE) run-one MARK_OVERRIDE='upstream and not distributed and not gsm8k' JUNIT_XML=$(JUNIT_XML)

# Non-distributed upstream tests are sharded across parallel CI jobs. The heavy
# model tests (under a models/ path) used to be a separate test-upstream-model
# job; the weighted partition (--upstream-shards) balances them automatically,
# by recorded per-test runtime when a durations file is present else by models/
# path weight. UPSTREAM_SHARDS is the single source of the count.
UPSTREAM_SHARDS ?= 5
UPSTREAM_SHARD_ID ?= 0
test-upstream-shard: ## Run one non-distributed upstream shard (UPSTREAM_SHARDS=N UPSTREAM_SHARD_ID=i).
	$(MAKE) run-one MARK_OVERRIDE='upstream and not distributed and not gsm8k' \
	  PYTEST_ARGS='$(PYTEST_ARGS) --upstream-shards=$(UPSTREAM_SHARDS) --upstream-shard-id=$(UPSTREAM_SHARD_ID)' \
	  JUNIT_XML=$(JUNIT_XML)

# CI runs one matrix job per shard as `test-upstream-shard-<i>` so each JUnit
# artifact name is unique; the pattern maps <i> to UPSTREAM_SHARD_ID.
test-upstream-shard-%:
	$(MAKE) test-upstream-shard UPSTREAM_SHARD_ID=$* JUNIT_XML=$(JUNIT_XML)

# The only combo that forks per test (fork_new_process_for_each_test).
test-upstream-distributed: ## Run the upstream+distributed marker combo.
	$(MAKE) run-one MARK_OVERRIDE='upstream and distributed' OMP_THREADS=1 JUNIT_XML=$(JUNIT_XML)

# Single-card / multi-card split, grouping the marker combos above by how many cards they need.
# Each suite gets its own junit-<target>/junit-<target>.xml subdir, matching GHA's artifact-name/file-name layout (_test_matrix.yaml) so a Jenkins run's JUnit paths line up 1:1 with a GHA run's.
# The shard targets per card count, as GHA's _test_matrix.yaml runs them. The serial targets
# and PARALLEL=... both walk these lists.
_shards = $(foreach i,$(shell seq 0 $$(( $(2) - 1 ))),$(1)-$(i))
SINGLE_CARD_TARGETS = $(call _shards,test-smoke-shard,$(SMOKE_SHARDS)) \
  $(call _shards,test-quality-shard,$(QUALITY_SHARDS)) \
  $(call _shards,test-attention-shard,$(ATTN_SHARDS)) \
  test-encoder-attention \
  $(call _shards,test-upstream-shard,$(UPSTREAM_SHARDS))
MULTI_CARD_TARGETS = $(call _shards,test-distributed-shard,$(DIST_SHARDS)) \
  test-upstream-distributed \
  $(call _shards,test-probes-shard,$(PROBE_SHARDS)) \
  test-distributed-tp4

define RUN_TARGETS_SERIALLY
mkdir -p "$(RESULTS_DIR)"; \
rc=0; \
for t in $(1); do \
  mkdir -p "$(RESULTS_DIR)/junit-$$t" && $(MAKE) $$t JUNIT_XML="$(RESULTS_DIR)/junit-$$t/junit-$$t.xml" || rc=1; \
done; \
exit $$rc
endef

print-shards: ## Internal: print `<shard target> <count>` per sharded suite, which GHA's plan_test_matrix.py reads.
	@printf '%s %s\n' test-smoke-shard $(SMOKE_SHARDS) test-smoke-unit-shard $(SMOKE_UNIT_SHARDS) \
	  test-e2e-smoke-shard $(E2E_SMOKE_SHARDS) test-e2e-smoke-dist-shard $(E2E_SMOKE_DIST_SHARDS) \
	  test-regression-extra-shard $(REGRESSION_EXTRA_SHARDS) test-quality-shard $(QUALITY_SHARDS) \
	  test-attention-shard $(ATTN_SHARDS) test-distributed-shard $(DIST_SHARDS) \
	  test-probes-shard $(PROBE_SHARDS) test-upstream-shard $(UPSTREAM_SHARDS)

print-test-targets: ## Internal: print SINGLE_CARD_TARGETS then MULTI_CARD_TARGETS, one per line.
	@printf '%s\n' $(SINGLE_CARD_TARGETS) $(MULTI_CARD_TARGETS)

tests-single-card: ## Run the 1-card marker combos (smoke shards / quality shards / attention shards / encoder-attention / upstream shards). Needs 1 card.
	+$(call RUN_TARGETS_SERIALLY,$(SINGLE_CARD_TARGETS))

tests-integration: ## Run the integration tier: unit-level smoke, e2e_smoke, attention_smoke, one JUnit file each under RESULTS_DIR. TP=2 e2e_smoke cases need 2 cards.
	$(if $(JUNIT_XML),@echo "warning: JUNIT_XML is ignored here; JUnit goes to $(RESULTS_DIR)/junit-test-*/" >&2;) \
	mkdir -p "$(RESULTS_DIR)"; \
	rc=0; \
	mkdir -p "$(RESULTS_DIR)/junit-test-smoke-unit" && $(MAKE) run-one TEST_TYPE=integration JUNIT_XML="$(RESULTS_DIR)/junit-test-smoke-unit/junit-test-smoke-unit.xml" || rc=1; \
	mkdir -p "$(RESULTS_DIR)/junit-test-e2e-smoke" && $(MAKE) test-e2e-smoke JUNIT_XML="$(RESULTS_DIR)/junit-test-e2e-smoke/junit-test-e2e-smoke.xml" || rc=1; \
	mkdir -p "$(RESULTS_DIR)/junit-test-attention-smoke" && $(MAKE) test-attention-smoke JUNIT_XML="$(RESULTS_DIR)/junit-test-attention-smoke/junit-test-attention-smoke.xml" || rc=1; \
	exit $$rc

tests-regression: ## Run the regression tier: the integration tier plus regression_extra.
	rc=0; \
	$(MAKE) tests-integration RESULTS_DIR="$(RESULTS_DIR)" || rc=1; \
	mkdir -p "$(RESULTS_DIR)/junit-test-regression-extra" && $(MAKE) test-regression-extra JUNIT_XML="$(RESULTS_DIR)/junit-test-regression-extra/junit-test-regression-extra.xml" || rc=1; \
	exit $$rc

tests-multi-card: ## Run the multi-card marker combos (distributed shards/upstream-distributed/probes/tp4). Needs 2 cards minimum; TP=4 tests skip gracefully on hosts with fewer than 4 cards.
	+$(call RUN_TARGETS_SERIALLY,$(MULTI_CARD_TARGETS))

# PARALLEL=auto|N runs the same targets at once, each on its own cards, with the card count
# CI gives it (spyre_testing_plugin/parallel.py). It checks collection parity first.
# `python -m`, not the spyre-run-tests-parallel script, so a venv synced before it existed works.
PARALLEL ?=
tests-parallel: export SPYRE_PARALLEL_PYTEST_ARGS = $(PYTEST_ARGS)
tests-parallel: ##Run SINGLE_CARD_TARGETS + MULTI_CARD_TARGETS at once across this host's cards (PARALLEL=auto|N).
	$(AIU_SETUP_CMD); \
	uv run --active --no-sync python -m spyre_testing_plugin.parallel \
	  --cards "$(or $(PARALLEL),auto)" --results-dir "$(RESULTS_DIR)" \
	  $(SINGLE_CARD_TARGETS) $(MULTI_CARD_TARGETS)

# When MARK_OVERRIDE is unset and TEST_TYPE=trunk, GHA's _test_matrix.yaml runs this as 6 separate marker-combo
# jobs, not one unfiltered run -- mirror that here so
# `make test TEST_TYPE=trunk` is GHA-parity, one flat JUnit file per
# combo in RESULTS_DIR, same convention hf-adapters' Makefile uses.
tests: ## Run tests. TEST_TYPE=unit|integration|regression|trunk|perf (default regression) or set MARK_OVERRIDE directly. PARALLEL=auto|N spreads trunk across cards.
	if [ -n "$(PARALLEL)" ] && { [ -n "$(MARK_OVERRIDE)" ] || [ "$(TEST_TYPE)" != "trunk" ]; }; then \
	  echo "ERROR: PARALLEL needs TEST_TYPE=trunk and no MARK_OVERRIDE" >&2; exit 2; \
	elif [ "$(TEST_TYPE)" = "perf" ]; then \
	  $(MAKE) perf-tests RESULTS_DIR="$(RESULTS_DIR)"; \
	elif [ -z "$(MARK_OVERRIDE)" ] && [ "$(TEST_TYPE)" = "integration" ]; then \
	  $(MAKE) tests-integration RESULTS_DIR="$(RESULTS_DIR)"; \
	elif [ -z "$(MARK_OVERRIDE)" ] && [ "$(TEST_TYPE)" = "regression" ]; then \
	  $(MAKE) tests-regression RESULTS_DIR="$(RESULTS_DIR)"; \
	elif [ -n "$(MARK_OVERRIDE)" ] || [ "$(TEST_TYPE)" != "trunk" ]; then \
	  $(MAKE) run-one JUNIT_XML=$(JUNIT_XML); \
	elif [ -n "$(PARALLEL)" ]; then \
	  $(MAKE) tests-parallel RESULTS_DIR="$(RESULTS_DIR)"; \
	else \
	  mkdir -p "$(RESULTS_DIR)"; \
	  rc=0; \
	  $(MAKE) tests-single-card RESULTS_DIR="$(RESULTS_DIR)" || rc=1; \
	  $(MAKE) tests-multi-card RESULTS_DIR="$(RESULTS_DIR)" || rc=1; \
	  exit $$rc; \
	fi

test: tests  ## Alias for `tests`, matching torch-spyre's Makefile target name.

# Combine COVERAGE=1 data into one dataset ([paths] maps across runners) and
# emit a log table, coverage.xml, htmlcov/, and coverage.md.
coverage: ## Combine COVERAGE=1 data (COVERAGE_DATA=dir) into report + coverage.xml + htmlcov/ + coverage.md.
	$(COVERAGE_TOOL) combine --keep --rcfile=$(COVERAGE_RC) $(COVERAGE_DATA)
	$(COVERAGE_TOOL) report --rcfile=$(COVERAGE_RC) --show-missing
	$(COVERAGE_TOOL) xml --rcfile=$(COVERAGE_RC)
	$(COVERAGE_TOOL) html --rcfile=$(COVERAGE_RC)
	$(COVERAGE_TOOL) report --rcfile=$(COVERAGE_RC) --format=markdown > coverage.md

# On some arches (notably s390x) `uv run` refuses to reuse the prebaked image
# venv: it re-resolves the project, cannot find an s390x torch/vllm wheel
# (torch==2.11.0 publishes no s390x wheel), and builds a fresh workspace .venv
# WITHOUT torch, so every benchmark then dies with "No module named 'torch'".
# No combination of --active/--no-sync/--frozen/--inexact/--no-project avoids
# this. Set SKIP_UV_FOR_BENCHMARKING=1 to bypass uv entirely and invoke the
# active venv's python3 directly (AIU_SETUP_CMD prefers the project .venv when
# present, otherwise keeping the profile-selected venv). Empty/unset keeps
# the uv path, correct on arches with a resolvable lockfile (amd64, ppc64le).
SKIP_UV_FOR_BENCHMARKING ?=
ifeq ($(strip $(SKIP_UV_FOR_BENCHMARKING)),)
BENCH_PY := uv run --active --no-sync python3
else
BENCH_PY := python3
endif

# Optional benchmark filters (empty = run everything). MODELS narrows to a
# comma-separated set of model names -- CI passes the per-model matrix entry
# here so each job benches a single model. TPS narrows to a comma-separated set
# of tensor-parallel sizes, e.g. TPS=1,4. BENCH_TYPES narrows to a subset of
# latency,throughput,serve for quick local iteration. BENCH_SUITE=dev runs the
# *-tests-dev.yaml configs, which are too long for CI.
MODELS ?=
TPS ?=
BENCH_TYPES ?=
# Directory holding the {latency,throughput,serve}-tests.yaml files to run.
BENCH_CONFIGS_DIR ?= vllm-benchmarks/benchmarks/spyre
BENCH_SUITE ?=

# The serve configs replay trace files that are not in the repo, so the fetch is
# what makes a serve config runnable at all and is on by default. Set
# FETCH_BENCH_DATA=0 on a host that already has the traces mounted. A named
# BENCH_SUITE skips the fetch by default, since no suite has a serve config yet;
# a suite that adds a serve-tests-<suite>.yaml must set FETCH_BENCH_DATA=1.
#
# The script writes `export SPYRE_*_DATASET=...` lines to stdout and its
# diagnostics to stderr, so capture stdout to a file and source that rather than
# eval'ing a pipeline, which would hide the exit status. An artifact the script
# cannot fetch is a warning and not an error, so it still exits 0 and simply
# exports nothing for that artifact; run_vllm_benchmarks.py then fails by name
# for the configs that actually need it and runs the rest. The `&&` still matters
# for the case the script really does fail, e.g. a corrupt cache under `verify`.
FETCH_BENCH_DATA ?= $(if $(strip $(BENCH_SUITE)),0,1)
ifeq ($(strip $(FETCH_BENCH_DATA)),0)
BENCH_DATA_CMD := true
else
BENCH_DATA_CMD := python3 .github/scripts/fetch_bench_datasets.py > "$$_bench_env" && . "$$_bench_env"
endif

perf-tests: ## Run vLLM benchmark suite, writing JSON results under RESULTS_DIR. Filter with MODELS=<csv>, TPS=<csv of tensor-parallel sizes> and/or BENCH_TYPES=latency,throughput,serve. Set BENCH_CONFIGS_DIR=<dir> to run custom config files. Set BENCH_SUITE=dev to run the long-context *-tests-dev.yaml configs instead of the CI ones. Set SKIP_UV_FOR_BENCHMARKING=1 to bypass uv and use the active venv's python3 directly (needed on s390x). Set FETCH_BENCH_DATA=0 to use pre-mounted traces instead of fetching them. Set JUNIT_XML=<file> to write one JUnit testcase per benchmark.
	mkdir -p "$(RESULTS_DIR)"
	_bench_env="$$(mktemp)"; trap 'rm -f "$$_bench_env"' EXIT; \
	$(AIU_SETUP_CMD); \
	$(BENCH_DATA_CMD) && \
	$(BENCH_PY) .github/scripts/run_vllm_benchmarks.py \
		--configs-dir "$(BENCH_CONFIGS_DIR)" \
		--results-dir "$(RESULTS_DIR)" \
		--models "$(MODELS)" \
		--tps "$(TPS)" \
		--bench-types "$(BENCH_TYPES)" \
		--suite "$(BENCH_SUITE)" \
		--junit-xml "$(JUNIT_XML)"

perf-legs: ## Print the CI perf legs (one per selected model and TP, with the cards it needs) as JSON. Same filters as perf-tests.
	@python3 .github/scripts/run_vllm_benchmarks.py --list-legs \
		--configs-dir "$(BENCH_CONFIGS_DIR)" \
		--models "$(MODELS)" \
		--tps "$(TPS)" \
		--bench-types "$(BENCH_TYPES)" \
		--suite "$(BENCH_SUITE)"

# bench-* runs the same benchmarks as perf-tests; the catalog picks which cases.
include mk/bench.mk

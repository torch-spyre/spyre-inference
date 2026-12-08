# This repository's half of the bench-* targets; the generic ones and the
# BENCH_* plumbing ship with the engine. See `spyre-bench mk`.
# The Benchmarks ship with it too: benchmarks/ adopts the llm-serving bundle.
# vllm-benchmarks/ stays the source of truth for HOW to run one, via bench-case.
#   make bench-validate | bench-list | bench-explain CASE=... | bench-check-ids
#        bench-plan | bench-run | bench-collect | bench-verdict | bench-smoke
#        bench-report | bench-case CASE=...

BENCH_MK ?= spyre-bench
_bench_fragment := $(shell $(BENCH_MK) mk --path 2>/dev/null)
-include $(_bench_fragment)

# BENCH_MK, not BENCH: a target may swap BENCH for a stub with no `mk` verb.
# Without the engine the fragment is absent, so the generic targets would not
# exist and `make bench-validate` would die. Keep the graceful skip.
ifeq ($(_bench_fragment),)
bench-validate bench-list bench-explain bench-plan bench-run bench-verdict bench-smoke:
	@echo "bench: '$@' needs spyre-bench, which is not installed." >&2; \
	if [ -n "$(BENCH_REQUIRED)" ] || [ -z "$(BENCH_OPTIONAL)" ]; then \
		echo "bench: set BENCH_OPTIONAL=1 to skip instead of failing" >&2; exit 2; \
	else echo "bench: skipped (BENCH_OPTIONAL=1)" >&2; fi
endif

# Derived from BENCH_RESULTS_DIR, so they follow the include that defaults it.
BENCH_NATIVE_DIR ?= $(BENCH_RESULTS_DIR)/native
BENCH_REPORT ?= $(BENCH_RESULTS_DIR)/report.html
BENCH_LEGS ?=
BENCH_BASELINE ?=
BENCH_STATISTIC ?= median

.PHONY: bench-check-ids bench-collect bench-case bench-report

bench-check-ids: ## Check every case's identity block against the ingest's own derivation. Hardware-free.
	@$(BENCH_PY) $(BENCH_DIR)/tools/check_identity_ids.py --bench '$(BENCH)' \
		--catalog '$(BENCH_DIR)' --configs-dir '$(BENCH_CONFIGS_DIR)'


# The repeat-NNN level is kept: a repeat writes its own `<test_name>.json`.
# the ingest reads the repeat from that directory name.
bench-collect: ## Gather the run's per-case result files into BENCH_NATIVE_DIR for the ClickHouse ingest.
	@mkdir -p '$(BENCH_NATIVE_DIR)'
	@found=0; \
	for f in $(BENCH_RESULTS_DIR)/cases/*/raw/*.json $(BENCH_RESULTS_DIR)/cases/*/raw/repeat-*/*.json; do \
		[ -e "$$f" ] || continue; \
		rep=$$(basename "$$(dirname "$$f")"); \
		case "$$rep" in repeat-*) dest='$(BENCH_NATIVE_DIR)'/"$$rep";; *) dest='$(BENCH_NATIVE_DIR)';; esac; \
		mkdir -p "$$dest"; \
		cp "$$f" "$$dest/"; \
		found=$$((found+1)); \
	done; \
	echo "bench-collect: $$found result file(s) in $(BENCH_NATIVE_DIR)"; \
	test "$$found" -gt 0 || echo "bench-collect: nothing to ingest" >&2


# edit to twenty files.
# Same device setup and dataset resolution as perf-tests.
bench-case: ## Run one benchmark by name through the benchmark runner (used by a case's run.command).
	@test -n "$(CASE)" || { echo "usage: make bench-case CASE=<test_name>" >&2; exit 2; }
	_bench_env="$$(mktemp)"; trap 'rm -f "$$_bench_env"' EXIT; \
	$(AIU_SETUP_CMD); \
	$(BENCH_DATA_CMD) && \
	$(BENCH_PY) .github/scripts/run_vllm_benchmarks.py \
		--configs-dir "$(BENCH_CONFIGS_DIR)" \
		--bench-types "$(BENCH_TYPES)" \
		--tests "$(CASE)" \
		--results-dir "$(RESULTS_DIR)"


bench-report: ## Render one HTML comparison of several legs: make bench-report BENCH_LEGS='main=<dir> pr=<dir>' BENCH_BASELINE=main. Hardware-free.
	@test -n "$(strip $(BENCH_LEGS))" || { \
		echo "usage: make bench-report BENCH_LEGS='main=<dir> pr=<dir>' BENCH_BASELINE=main" >&2; \
		exit 2; }
	@python3 $(BENCH_DIR)/tools/report.py \
		$(foreach leg,$(BENCH_LEGS),--leg '$(leg)') \
		--baseline '$(or $(BENCH_BASELINE),$(firstword $(subst =, ,$(firstword $(BENCH_LEGS)))))' \
		--statistic '$(BENCH_STATISTIC)' --catalog '$(BENCH_DIR)' --out '$(BENCH_REPORT)'

# The only place the runner's path is written; the bundle's command calls this.
# edit to twenty files.


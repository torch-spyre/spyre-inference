# Thin wrappers over the spyre-bench CLI; BENCH_* are the settings. Advisory only.
# The Benchmarks ship with the engine (`spyre-bench suites`); benchmarks/ adopts them.
# vllm-benchmarks/ stays the source of truth for HOW to run one, via `bench-case`.
#   make bench-validate | bench-list | bench-explain CASE=... | bench-check-ids
#        bench-run | bench-collect | bench-verdict | bench-smoke | bench-report
#        bench-case CASE=...

BENCH ?= spyre-bench
BENCH_DIR ?= benchmarks
BENCH_CENTRAL ?=
BENCH_REQUIRED ?=
BENCH_OPTIONAL ?=
BENCH_PURPOSE ?= on-demand
BENCH_REUSE ?= never
BENCH_INGEST ?= 0
BENCH_SELECTION ?=
BENCH_CASES ?=
BENCH_TIER ?=
BENCH_SUITES ?=
BENCH_SUBJECT_ID ?=
BENCH_PLAN ?=
BENCH_SET ?=
BENCH_RUN_ID ?=
BENCH_PREFIX ?=
BENCH_QUIET ?= $(if $(CI),1,0)
BENCH_ENVIRONMENT ?=
BENCH_RESULTS_DIR ?= bench-results
BENCH_NATIVE_DIR ?= $(BENCH_RESULTS_DIR)/native
BENCH_PLAN_FILE ?= $(BENCH_RESULTS_DIR)/plan/plan.json
BENCH_REPORT ?= $(BENCH_RESULTS_DIR)/report.html
BENCH_LEGS ?=
BENCH_BASELINE ?=
BENCH_STATISTIC ?= median
CASE ?=

export BENCH_PURPOSE BENCH_ENVIRONMENT BENCH_SELECTION BENCH_CASES BENCH_TIER BENCH_SUITES \
	BENCH_SUBJECT_ID BENCH_REUSE BENCH_PLAN BENCH_SET BENCH_INGEST BENCH_RUN_ID BENCH_QUIET

_bench_install = uv pip install 'spyre-bench @ git+https://github.com/torch-spyre/torch-spyre@main\#subdirectory=extensions/spyre-bench'

# The shared catalog and a leg's BENCH_CENTRAL compose; dropping either dangles refs.
BENCH_SHARED_CATALOG ?= $(shell $(BENCH) catalogs --path llm 2>/dev/null)
_bench_central = $(if $(BENCH_SHARED_CATALOG),--central '$(BENCH_SHARED_CATALOG)') \
	$(if $(BENCH_CENTRAL),--central '$(BENCH_CENTRAL)')

# Say the real cause once, instead of one dangling-reference error per case.
_bench_need_central = \
	if [ -z "$(strip $(BENCH_SHARED_CATALOG))" ] && [ -z "$(strip $(BENCH_CENTRAL))" ]; then \
		echo "bench: no shared catalog, so every Model/Dataset/Environment reference would dangle." >&2; \
		echo "       '$(BENCH) catalogs --path llm' returned nothing: the installed engine predates" >&2; \
		echo "       spyre_bench/catalogs/. Install an engine that ships it:" >&2; \
		echo "         $(_bench_install)" >&2; \
		echo "       or pass BENCH_CENTRAL=<dir> holding the shared resources." >&2; \
		exit 2; \
	fi

_bench_soft = $(if $(BENCH_REQUIRED),,$(BENCH_OPTIONAL))
# $(call _bench_if,VERB,CMD): run CMD if the engine has VERB, else explain and exit 2.
_bench_if = if command -v $(firstword $(BENCH)) >/dev/null 2>&1 && $(BENCH) --help 2>&1 | grep -q '^  $(1) '; then \
		$(2); \
	else \
		echo "bench: '$(1)' skipped: '$(BENCH)' is not installed or has no such verb. Install spyre-bench: $(_bench_install)" >&2; \
		test -n "$(_bench_soft)" || { echo "bench: set BENCH_OPTIONAL=1 to skip silently when the engine is absent" >&2; exit 2; }; \
	fi
_bench_plan_cmd = $(BENCH) plan --catalog '$(BENCH_DIR)' $(_bench_central) --out '$(BENCH_PLAN_FILE)'

.PHONY: bench-validate bench-list bench-explain bench-check-ids bench-plan bench-run bench-collect bench-case \
	bench-verdict bench-smoke bench-report

bench-validate: ## Validate benchmarks/ against the schemas, packs and cross-resource rules. Hardware-free.
	@$(_bench_need_central)
	@$(call _bench_if,validate,$(BENCH) validate '$(BENCH_DIR)' $(_bench_central))

bench-list: ## List the cases and Selections of benchmarks/. Hardware-free.
	@$(_bench_need_central)
	@$(call _bench_if,ids,$(BENCH) ids --catalog '$(BENCH_DIR)' $(_bench_central))

bench-explain: ## Show one case with every reference resolved: make bench-explain CASE=<name>.
	@test -n "$(CASE)" || { echo "usage: make bench-explain CASE=<case name>" >&2; exit 2; }
	@$(_bench_need_central)
	@$(call _bench_if,explain,$(BENCH) explain '$(CASE)' --catalog '$(BENCH_DIR)' $(_bench_central))

bench-check-ids: ## Check every case's identity block against the ingest's own derivation. Hardware-free.
	@python3 $(BENCH_DIR)/tools/check_identity_ids.py --bench '$(BENCH)' \
		--catalog '$(BENCH_DIR)' --configs-dir '$(BENCH_CONFIGS_DIR)'

bench-report: ## Render one HTML comparison of several legs: make bench-report BENCH_LEGS='main=<dir> pr=<dir>' BENCH_BASELINE=main. Hardware-free.
	@test -n "$(strip $(BENCH_LEGS))" || { \
		echo "usage: make bench-report BENCH_LEGS='main=<dir> pr=<dir>' BENCH_BASELINE=main" >&2; \
		exit 2; }
	@python3 $(BENCH_DIR)/tools/report.py \
		$(foreach leg,$(BENCH_LEGS),--leg '$(leg)') \
		--baseline '$(or $(BENCH_BASELINE),$(firstword $(subst =, ,$(firstword $(BENCH_LEGS)))))' \
		--statistic '$(BENCH_STATISTIC)' --catalog '$(BENCH_DIR)' --out '$(BENCH_REPORT)'

# The single place the benchmark runner's location is written down: the adopted bundle's
# The adopted bundle's command calls this target, so the script path is written once.
# edit to twenty files.
bench-case: ## Run one benchmark by name through the benchmark runner (used by a case's run.command).
	@test -n "$(CASE)" || { echo "usage: make bench-case CASE=<test_name>" >&2; exit 2; }
	$(BENCH_PY) .github/scripts/run_vllm_benchmarks.py \
		--configs-dir "$(BENCH_CONFIGS_DIR)" \
		--bench-types "$(BENCH_TYPES)" \
		--tests "$(CASE)" \
		--results-dir "$(RESULTS_DIR)"

bench-plan: ## Write the plan for the BENCH_* request to BENCH_PLAN_FILE. Hardware-free.
	@$(_bench_need_central)
	@$(call _bench_if,plan,mkdir -p '$(dir $(BENCH_PLAN_FILE))' && $(_bench_plan_cmd))

# The serve traces are fetched by .github/scripts/fetch_bench_datasets.py.
bench-run: ## Plan (unless BENCH_PLAN=plan.json), fetch the traces, then run on the devices the job holds.
	@$(_bench_need_central)
	@$(call _bench_if,run,\
		_bench_env="$$(mktemp)"; trap 'rm -f "$$_bench_env"' EXIT; \
		$(AIU_SETUP_CMD); \
		$(BENCH_DATA_CMD) && \
		$(if $(BENCH_PLAN),:,mkdir -p '$(dir $(BENCH_PLAN_FILE))' && $(_bench_plan_cmd)) && \
		mkdir -p '$(BENCH_RESULTS_DIR)' && \
		$(BENCH_PREFIX) $(BENCH) run --catalog '$(BENCH_DIR)' $(_bench_central) \
			--plan '$(or $(BENCH_PLAN),$(BENCH_PLAN_FILE))' --out '$(BENCH_RESULTS_DIR)')

# The repeat-NNN level is kept: a repeat writes one `<test_name>.json` of its own.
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

bench-verdict: ## Print the stored verdict of the run (BENCH_RUN_ID, else the ids the run recorded).
	@$(call _bench_if,verdict,id='$(BENCH_RUN_ID)'; \
		[ -n "$$id" ] || id=$$(python3 -c "import json,sys;print((json.load(open('$(BENCH_RESULTS_DIR)/run.json')).get('stored_run_ids') or [''])[0])" 2>/dev/null); \
		test -n "$$id" || { echo "bench-verdict: no run id; pass BENCH_RUN_ID" >&2; exit 2; }; \
		$(BENCH) verdict --run-id "$$id")

bench-smoke: ## Selection 'smoke': one short case, one repeat, never ingested.
	@$(MAKE) --no-print-directory bench-run BENCH_SELECTION=smoke BENCH_CASES= BENCH_TIER= \
		BENCH_PURPOSE=on-demand BENCH_REUSE=never BENCH_INGEST=0

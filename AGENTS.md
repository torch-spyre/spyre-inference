# CLAUDE.md

## Project Overview

`spyre-inference` is a vLLM platform plugin that integrates with `torch-spyre` to leverage IBM's Spyre AI accelerator hardware. It provides PyTorch-native attention implementations and custom operations optimized for Spyre devices.

## Architecture

- Registers as the `spyre_inference` vLLM platform plugin via entry points (`spyre_inference:register`).
- `TorchSpyrePlatform` extends `CpuPlatform`, forcing `torch.float16`. `--enforce-eager` is the only compile switch: set → `CompilationMode.NONE`; default → `STOCK_TORCH_COMPILE` (one graph per transformer block, attention compiled in its own domain).

**Key modules:**

- `spyre_inference/platform.py` — platform registration and config
- `spyre_inference/v1/worker/spyre/` — Model Runner V2 (MRV2), the only model runner (the V1 runner was removed, #1245): `worker.py` (device execution), `model_runner.py`, `model_wrapper.py` (the model behind `torch.device("spyre")`), `kernels.py` (host ops in place of MRV2's Triton kernels)
- `spyre_inference/v1/worker/` — helpers the runner shares with models, layers and the platform (compile guard, shape bucketer, model load, KV cache setup)
- `spyre_inference/v1/attention/backends/spyre_attn.py` — PyTorch-native paged-KV attention
- `spyre_inference/custom_ops/` — device-specific layer implementations (linear, gemma_rms_norm, rotary_embedding, vocab_parallel_embedding, parallel_lm_head, logits_processor, …)

**Attention notes:** FlashAttention-style online softmax walking the pages of dense per-layer K and V tensors (indirect page gather, no compact copy), KV length not bucketed: each sequence walks its own page count under a declared page range, which a sliding-window layer ends at the pages its window touches, so one compiled kernel per query bucket serves every length, query bucketed to `[1] + multiples of min(512, max_num_batched_tokens)`, a batched decode kernel eligible even for one sequence when its other dispatch conditions hold.

## Architecture decision records

The plugin's major architectural decisions are recorded in [`docs/architecture/adr/`](docs/architecture/adr/README.md), in Michael Nygard's format (Title, Status, Context, Decision, Consequences). There are few of them on purpose: a record is for a decision that shapes the plugin for a long time, not a log of what changed. `docs/architecture/index.md` keeps the how; commit messages and PR descriptions keep everything else.

- **Before changing an area, read the ADRs that cover it.** Don't reverse a recorded decision silently. If a change needs to go against one, say so and supersede it (below).
- **The default is no ADR.** Most changes don't need one, large features included. Write one only when the change makes a decision that passes both tests:
  1. **It is architectural.** It changes how the plugin meets vLLM (which plug points we use, the runner we build on, what we vendor), how it meets torch-spyre and the card (what runs on Spyre and what on the host, what is compiled and at which granularity, the dtypes and layouts we commit to, which shapes reach the compiler), what it supports or refuses (parallelism, dtypes, features rejected at startup), or what it depends on and ships (a new runtime dependency, the native extension the plugin builds).
  2. **It is a real choice that will be revisited.** There were real alternatives, or it works around a torch-spyre, vLLM or hardware limit in a way the code doesn't explain, and someone reading only the code would be tempted to undo it.
- **It never needs one** for model enablement (a new model, or one model's adaptation), perf work and kernel tuning, bucket or ladder defaults, a new env var with an obvious default, a torch-spyre workaround that a probe already tracks, vLLM or torch-spyre bumps, how versions are pinned, CI plumbing, bug fixes (including fixes to how an existing decision is implemented), refactors that keep the decisions, or removing a path whose replacement already has a record. These are most of this repo's PRs.
- **One record per decision, and at most one per PR.** If the work a PR follows up already added a record, update that record while its decision stands instead of adding one. Supersede a record only when the decision itself changes.
- **Record the decision, not the implementation.** Context is forces (what vLLM, torch-spyre or the card can and can't do), not code paths. The Decision says what was chosen and why, in a few sentences, with no file, class or function names unless they are the contract. Alternatives and the costs in Consequences are the payload: nothing else in the repo keeps them. Leave out follow-ups, test inventories and version numbers, which go stale first. Test each sentence: would a rewrite of the code under it (such as the move from the V1 runner to MRV2) make it false? If so, it belongs in `docs/architecture/index.md` or a code comment.
- **When unsure, don't write it.** Say in the PR body that the change might deserve an ADR, and let the reviewers decide.
- **How:** copy `docs/architecture/adr/template.md` to `docs/architecture/adr/NNNN-short-title.md` with the next number, write it in full sentences, and add it to the index in its `README.md`. Put it in the same PR as the change, with status `Accepted`: the PR is the proposal, and merging it accepts the record. To change a decision, write a new ADR and set the old one's status to `Superseded by [NNNN](NNNN-....md)`; never edit an accepted record's decision or reuse its number. When a section of `docs/architecture/index.md` rests on a record, link it at the top of that section.

## Development Commands

**Before running any code, tests, benchmarks, `uv sync` or `uv run` in a checkout, worktree or sandbox, set up the environment with the `setup-development-environment` skill** (`.claude/skills/setup-development-environment/SKILL.md`; follow it by hand if your tool has no skills). A plain `uv sync` builds torch-spyre against the image's Spyre RPMs instead of `spyre-rpms.lock`: it fails to build, or `import torch` fails with `undefined symbol`. Every later `uv`, `python` or `pytest` command must start with `source "${SPYRE_LIBS:-$HOME/spyre-libs}/env.sh" &&`, as below.

```bash
source "${SPYRE_LIBS:-$HOME/spyre-libs}/env.sh"   # first, in every shell
uv sync --frozen --group dev   # dev install with test deps
uv run pytest                  # local tests only
uv run pytest -m upstream      # upstream vLLM compat tests (cached in ~/.cache/vllm-upstream-tests)
uv run pytest --upstream       # local + upstream
uv sync --frozen --group dev --group triton-cpu  # x86 only: add triton-cpu, the MRV2 parity reference
uv run --group triton-cpu pytest -m triton_cpu  # MRV2 host kernels vs triton-cpu (opt-in, like upstream)
uv sync --frozen --group dev                     # drop triton again before the rest of the suite
bash format.sh                 # format (prek via uvx)
uv run ty                      # type check
```

triton is test-only and x86-only: only the `triton-cpu` group installs it, and only the CI parity job asks for it, so every other job runs triton-free like Power and Z. A later plain `uv sync` removes it again (a plain `uv run` doesn't), and `test_triton_is_not_installed` fails while it's installed.

Runs are slow (~3 min) due to vLLM startup — prefer single-test invocations while iterating. Parametrize IDs contain `()`, `=`, `,`, which break `pytest -k`; list node IDs first, then quote the full ID:

```bash
uv run pytest 'tests/attention/test_spyre_attn.py::test_spyre_attn[<id>]' -m "not upstream"
```

New tests stay out of the `integration` tier by default (opt-in via `e2e_smoke`, `unit_smoke` and `attention_smoke`). Don't add `@pytest.mark.e2e_smoke`, `unit_smoke`, `attention_smoke` or `regression_extra` unless the task is specifically to add integration- or regression-tier coverage; then follow `docs/contributing/integration-tier.md` (distinct path, ~10 min or less in a cold CI run, fits the ~90-min budget or swaps an entry out) and say in the PR which path it covers.

Upstream vLLM tests are opt-in: they are only cloned and collected when the `-m` expression names the `upstream` marker (a negative mention like `-m "not upstream"` doesn't count) or `--upstream` is passed, so a bare `pytest` won't pull them into a broad selector. Tests needing real hardware guard themselves with `spyre_available()` and skip on CPU-only hosts, so "all green" on a non-Spyre machine does **not** mean the change works.

Upstream test config lives in `spyre-testing-plugin` (`tests/plugin/`), which is loaded by the `addopts` entry in `pyproject.toml` — not a global `pytest11` entry point — so it stays inert in sibling repos sharing the venv (e.g. a local `torch-spyre` checkout). Env vars: `SKIP_UPSTREAM_TESTS=1` (hard off-switch, overrides `--upstream`), `VLLM_COMMIT=<sha>`; the upstream test paths come from the `rel_path` entries in `upstream_tests.yaml` (`UPSTREAM_TESTS_PATHS` is not read). After a vLLM bump, resync deps with `uv run sync-upstream-test-deps`.

## Spyre-Specific Constraints

- **Head size** must be a multiple of 64 (128-byte stick / 2 bytes for fp16).
- **dtype**: float16 — `apply_config_platform_defaults` sets it for every model, gemma-4's vision tower included, and it overwrites an explicit `--dtype bfloat16` too. bfloat16 is declared supported by the attention backend and accepted by `check_and_update_config`, and is the same 2 bytes on device, but no engine run reaches it, so `all_reduce` and the FP8 kernel being fp16-only costs nothing today.
- **Tensor parallelism**: TP≥1 supported. `SpyreCommunicator` overrides `all_reduce` and `all_gather` with torch's functional collectives, which torch-spyre lowers to device collectives inside a compiled graph (`all_gather` keeps a list-form eager path). **DP>1 and PP>1 are rejected** in `TorchSpyrePlatform.check_and_update_config`: lowered collectives use the whole comms world, so TP must span it. **bfloat16 + TP>1 is rejected there too**: torch-spyre's `all_reduce` is fp16-only on both paths (eager `SpyreCCLBackend` refuses bf16; the compiled `spyre.allreduce_plan` lowering has no bf16 `add`), so a bf16 model runs at TP1 only. The dtype override above means no engine run reaches this check today; it guards a config whose dtype is set after construction.
- **Compilation**: default is compiled (`STOCK_TORCH_COMPILE`), not eager. Attention compiles in its own domain. Tests force `enforce_eager=True` where they want eager — don't assume "eager in tests." `STOCK_TORCH_COMPILE` compiles one transformer block at a time; `SPYRE_COMPILE_GRANULARITY=model` restores the whole-model graph. Per-block compile skips vision towers, because a block that assembles a constant on the host has no device layout to lower; a tower compiles only by running on `SpyreVisionEncoderMixin`, per token budget, as CLIP's (`models/clip.py`) and gemma 4's (`models/gemma4_mm.py`) do. A gemma 4 request whose own `max_soft_tokens` exceeds the engine's gets a 400 unless `compilation_config.encoder_cudagraph_token_budgets` holds it (`docs/user_guide/configuration.md`). For a text-only run of a vision repo, vLLM's `--language-model-only` skips building and warming the tower; tests instead pin the bare decoder with `hf_overrides=GEMMA4_TEXT_BACKBONE_OVERRIDE` (`models/gemma4.py`). Attention kernels are recorded during warmup rather than compiled lazily in the serving path: warmup walks `SpyreAttnBucketer.variants()` and traces each one. Only `--enforce-eager` skips that, compiling each variant on first use. `SPYRE_ATTN_QUERY_BUCKETS` overrides the default query buckets (an override is clamped to `max_num_batched_tokens`: entries above it are dropped as unreachable, and it is appended when missing, so every schedulable length always has a bucket); batched decode's num_seqs buckets are fixed powers of two up to `max_num_seqs` — the KV length has no buckets (a declared page range), and the query buckets are coarse, evenly-spaced ones because each adds a recorded kernel. Encoder attention on the rectangular path is traced *into* the block graph rather than run behind the opaque `unified_attention_with_output`, so inductor fuses it with the projections and the FFN. That costs one block compile per declared rectangle at warmup and needs a stick-aligned head size; an unpadded `head_size=32` layer and any eager run use the opaque path — `install_encoder`'s predicate is the only gate, there is no switch. Pooling models such as granite-30m and MiniLM pad their original 32-wide heads to 64 before construction. The **ragged path is never traced in**: it dispatches once per group, so the block graph's structure would depend on the step's group multiset, which cannot be enumerated at startup.
- **KV cache layout**: one decoder backend, `SpyreAttentionBackend`, with a head-major page (`[num_blocks, num_kv_heads, block_size, head_size]`), which drops the per-page permute before the matmuls and pays for it in the KV write. On Spyre it always compiles attention, even under `--enforce-eager`: its 2-D page gather fails eager (torch-spyre#4334, tracked by the strict-xfail probe `test_spyre_indirect_page_gather_subscript_needs_compile[eager]`). It does not support ALiBi; `check_and_update_config` rejects a model whose `uses_alibi` is set, and the impl constructor rejects ALiBi slopes as a backstop. The store is fragile in a specific way: it needs one index tensor per KV head (a row of a `[KV, T]` tensor is followed for its first int32 stick only, torch-spyre#3851, so every head silently drops the tokens past it, sometimes escalating to a device fault, and a short-token test passes while long prefill is wrong) and a materialized source (a single-token fused-QKV view already reports contiguous at a nonzero storage offset, so an in-graph `contiguous()` is a no-op; `clone()` does copy to offset zero but did not fix it either, so the store uses an elementwise pass).
- **Single accelerator**: the device is contested by one process at a time. Never run two Spyre-backed commands concurrently — no `pytest -n`/xdist, no parallel `uv run pytest`, no backgrounding one Spyre test while starting another. Parallel runs hang, corrupt device state, or corrupt the compile cache. The one exception is `make tests PARALLEL=auto|N` on a multi-card host: it gives each shard its own cards, compile caches and reaper scope.

## Iterating on a Local `torch-spyre` Checkout

`uv run` re-syncs deps from `pyproject.toml` (which pins `torch-spyre` to a git rev) on every invocation, silently reverting a hand-installed local build. **Always use `uv run --no-sync …`** when iterating on a locally installed dependency. Symptom of forgetting: `Uninstalled 1 package … Installed 1 package …` near the top of pytest output, and your changes appear to have no effect. The wheel build takes ~50s, so batch source edits before each rebuild.

To run `uv sync` itself (e.g. to pick up other dependency changes) without touching an already-installed local `torch-spyre`, add `--no-install-package torch-spyre --inexact`: the first flag skips resolving/rebuilding the pinned git rev, the second stops uv from uninstalling the now-unreferenced local package.

## Debugging

Invoke the `debug-spyre` skill for numerical mismatches, `spyre` compile errors, or silent CPU fallbacks.

The single most important signal is `FallbackWarning`: torch-spyre silently routes unsupported ops to CPU, which changes the numerical path (fp16 accumulation order differs) and can mask the real bug. Turn it into an error to get a traceback: `-W "error::torch_spyre.ops.fallbacks.FallbackWarning"`. Most "Spyre is broken" bugs are torch-spyre op gaps or dtype/layout limits, not local bugs — read `site-packages/torch_spyre/ops/{eager,fallbacks}.py` before assuming otherwise. When exploring a new feature area, search torch-spyre issues/PRs (short and long forms, e.g. `FP8`/`float8`/`_scaled_mm`) before starting.

## Spyre Knowledgebase

For questions about Spyre architecture, the PyTorch/vLLM stack, or hardware interfaces, query the `spyre-knowledgebase` MCP server before searching code — treat it as the authoritative map, then verify against live code. Skip it for local code bugs and questions about this repo's own tests or implementation.

## Code Style

- **Minimize comments** — add them only for global context or non-obvious reasoning.
- **Avoid trivial helpers** — don't wrap 1-2 LOC used once.
- **Prefer simplicity** and match existing patterns/architecture when uncertain.
- Assume general vLLM familiarity in the reader.

## Opening a PR

Always use the `prepare-pull-request` skill to clean up the current branch and open a pull request.

## DCO and Signed Commits

Every commit needs a DCO `Signed-off-by` line (`-s`) and a GPG or SSH signature (`-S`). `main`'s ruleset requires signed commits, so an unsigned commit blocks the PR even with a valid sign-off.

```bash
git commit -s -S -m "Your commit message"

# Fix the last commit
git commit --amend -s -S --no-edit
```

The sign-off email must match your GitHub email, and the signing key must be registered on your GitHub account. Before pushing, `git log --format='%h %G? %s' origin/main..` must not print `N` (unsigned) for any commit. `U` or `E` can still be valid, because `%G?` verifies locally; GitHub's `gh api repos/torch-spyre/spyre-inference/commits/<sha> --jq .commit.verification.verified` is authoritative. For help configuring git identity and signing, invoke the `github-commit` skill.

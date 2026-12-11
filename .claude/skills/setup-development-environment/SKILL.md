---
name: setup-development-environment
description: Build or check the spyre-inference Python environment so torch-spyre links against the Spyre RPMs pinned in spyre-rpms.lock. Invoke it BEFORE running any spyre-inference code, tests, benchmarks, `uv sync`, `uv run` or `pytest` in a checkout, worktree or sandbox you have not already set up in this session, and again whenever `import torch` or `import torch_spyre` fails with `undefined symbol` (`flex::`, `senlib::`) or "Failed to load the backend extension: torch_spyre". A plain `uv sync` builds torch-spyre against the image's RPMs instead: it either fails to build or exits 0 and fails at import.
---

# Set up the development environment

`uv sync` builds torch-spyre's `_C.so` against whatever Spyre libraries the shell sees. Pods and sandboxes ship an image-baked `/opt/ibm/spyre` that usually differs from `spyre-rpms.lock`, so a plain `uv sync` either fails to build torch-spyre or succeeds and `import torch` then fails with `undefined symbol: _ZN4flex...`. The fix is always the same order: install the locked RPMs, build against them, and load them in every shell.

Run everything from the repository root.

## 1. Install the pinned RPMs

```bash
bash scripts/install-pinned-rpms.sh
```

It unpacks the locked set into `${SPYRE_LIBS:-~/spyre-libs}` without root and is a no-op when that tree already matches the lock. It needs `ARTIFACTORY_TOKEN`, `ARTIFACTORY_BASE_URL` (or `ARTIFACTORY_URL`) and `ARTIFACTORY_RPM_PATH` (or `ARTIFACTORY_RPM_REPO`). If they are unset, **stop and report that** to the user: do not fall back to a plain `uv sync`, it produces the broken build above.

## 2. Check the environment

```bash
source ~/spyre-libs/env.sh && uv run --no-sync python -c 'import torch, torch_spyre, spyre_inference; print(spyre_inference.__version__)'
```

If it prints a version, you are done. If it fails (no `.venv`, `No module named 'torch_spyre'`, `ImportError`, `undefined symbol`, `Failed to load the backend extension`), go to step 3.

## 3. Build against the pinned RPMs

```bash
bash scripts/install-pinned-rpms.sh --rebuild
```

`--rebuild` clears uv's cached torch-spyre wheel, which is keyed by git revision only and so survives an RPM change, and recompiles it against the pinned libraries. Then repeat step 2; if it still fails, report its full output. The rebuild's `uv sync` is not `--frozen`: if it changed `uv.lock`, the lock was out of date with `pyproject.toml`, so commit that change only when your task is a dependency change.

## Every later command

Each new shell must load the pinned libraries first, and that includes every separate tool call or sandbox command, since `source` does not carry over between them:

```bash
source ~/spyre-libs/env.sh && uv run pytest ...
source ~/spyre-libs/env.sh && uv run --no-sync vllm serve ...
```

Never run `uv sync` or `uv run` without `env.sh` sourced: if uv rebuilds torch-spyre, it builds against the image's libraries again.

## Notes

- `$SPYRE_LIBS` moves the install directory; use the same path in every `source`.
- A checkout whose `spyre-rpms.lock` changed (after a pull, a rebase, or on another branch) needs steps 1–3 again.
- A shared or cached `.venv` (`UV_PROJECT_ENVIRONMENT`) may have been built against another RPM set: step 2 catches it.
- On a host with no Spyre runtime at all, report it rather than working around it; tests that need the card skip themselves there.

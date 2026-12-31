# Installation

This guide covers the installation of `spyre-inference` using `uv`, a fast Python package installer and resolver.

## Prerequisites

- Python >= 3.11
- [`uv`](https://docs.astral.sh/uv/) package manager
- Access to IBM Spyre hardware with the Spyre Runtime Stack (required for torch-spyre compilation)
- A toolchain for the `csrc/` host kernels, which the install builds with CMake and which are
  required (a failed kernel build fails the install): GCC/G++ >= 11.3 with OpenMP, `make`, and
  the Python development headers. CMake >= 3.26 comes from the build requirements; a
  `--no-build-isolation` build needs it on `PATH`.

CI provisions the RPM versions in `spyre-rpms.lock` before building the Python environment.
On a development pod whose image-baked runtime does not match that lock, install and
activate the pinned RPMs first (requires access to the configured RPM repository):

```bash
bash scripts/install-pinned-rpms.sh --rebuild
source ~/spyre-libs/env.sh
```

The `--rebuild` option rebuilds torch-spyre against those libraries, clearing uv's
revision-keyed wheel cache first. After an RPM-only update, `uv sync` by itself can
reuse a wheel built against the old libraries. The installer leaves the system
`/opt/ibm/spyre` tree unchanged and points the unpacked binaries' hardcoded paths at a
`/tmp/<tag>/spyre` symlink to itself. Source its `env.sh` in each new shell.
`--rebuild` installs from `uv.lock` as it stands (`uv sync --frozen`), so after editing
dependencies in `pyproject.toml`, run `uv lock` first.

## Install

From the repository root, run:

```bash
uv sync --frozen
```

This command will:

1. Install all project dependencies
2. Build vLLM from source with the empty backend (`VLLM_TARGET_DEVICE=empty`, no device-specific C kernels)
3. Install or reuse the torch-spyre wheel for the pinned source revision (RPMs are provisioned separately)
4. Install PyTorch 2.14.1 from the CPU-specific index
5. Build the `csrc/` host kernels (`spyre_inference._C`, plus `_C_AVX2` on x86)

### libsndfile on Power and Z

`uv sync` installs `soundfile`, which decodes audio requests. On x86 its wheel bundles
libsndfile, but PyPI has no Power/Z wheel that does. Install the system library on Power/Z
before `uv sync`. Without it, `import soundfile` raises an `OSError` that stops vLLM from
starting for every model, not only audio ones:

```bash
sudo dnf install -y libsndfile
```

## MRV2 kernel parity tests (x86 only)

The Model Runner V2 host kernels are checked against upstream's Triton kernels on
triton-cpu. triton is never a runtime dependency; it lives in the opt-in `triton-cpu`
dependency group, which installs nothing off x86:

```bash
uv sync --frozen --group dev --group triton-cpu
uv run --group triton-cpu pytest -m triton_cpu
uv sync --frozen --group dev   # drop triton again before running the rest of the suite
```

The `triton_cpu` tests are collected only when `-m` names the marker. A later plain
`uv sync` removes triton again (a plain `uv run` leaves it). Every other test expects a
triton-free environment, as on Power and Z: `test_triton_is_not_installed` fails while
the group is installed.

## Verification

After installation, verify the plugin is correctly installed:

```bash
uv run --no-sync python -c "import spyre_inference; print(spyre_inference.__version__)"
```

## Troubleshooting

### Build Failures

If you encounter build failures:

1. **torch-spyre compilation**: Ensure the Spyre Runtime Stack is available on your system. See internal development documentation for environment setup.
2. **Host kernels (`csrc/`)**: Check the toolchain in [Prerequisites](#prerequisites); the CMake output above the error names what is missing.
3. **vLLM build**: Check that you have sufficient memory and CPU resources for compilation
4. **Dependency conflicts**: Review the `override-dependencies` section in `pyproject.toml`

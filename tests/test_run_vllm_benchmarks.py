# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU-only tests for the benchmark runner's config layer (no hardware needed).

What the benchmarks depend on and a typo would silently break: tests merge over
`defaults` per section rather than replacing it, TP drives
SPYRE_DEVICES/AIU_WORLD_SIZE and server_health_timeout drives
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS, the bench side inherits the server's model,
`dataset-path` expands from the environment, and a selected test whose dataset is
absent aborts the run instead of being skipped. A run whose log shows a CPU
fallback carries that beside its result, and fails only when asked to.

All checked-in configs are loaded as-is at the end, so a config edit that
breaks these invariants fails here.
"""

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / ".github" / "scripts" / "run_vllm_benchmarks.py"
# The runner imports its sibling resource_sampler, which loading by path does not resolve.
sys.path.insert(0, str(_SCRIPT.parent))
resource_sampler = importlib.import_module("resource_sampler")
_spec = importlib.util.spec_from_file_location("run_vllm_benchmarks", _SCRIPT)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

_MATRIX_SCRIPT = _REPO / ".github" / "scripts" / "generate_vllm_benchmark_matrix.py"
_matrix_spec = importlib.util.spec_from_file_location(
    "generate_vllm_benchmark_matrix", _MATRIX_SCRIPT
)
matrix = importlib.util.module_from_spec(_matrix_spec)
_matrix_spec.loader.exec_module(matrix)

_CONFIGS = _REPO / "vllm-benchmarks" / "benchmarks" / "spyre"
SERVE_TESTS = _CONFIGS / "serve-tests.yaml"
SERVE_DEV_TESTS = _CONFIGS / "serve-tests-dev.yaml"
LATENCY_TESTS = _CONFIGS / "latency-tests.yaml"
THROUGHPUT_TESTS = _CONFIGS / "throughput-tests.yaml"
LATENCY_DEV_TESTS = _CONFIGS / "latency-tests-dev.yaml"
THROUGHPUT_DEV_TESTS = _CONFIGS / "throughput-tests-dev.yaml"


def _write(tmp_path, raw) -> Path:
    path = tmp_path / "serve-tests.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _serve_config(dataset: str, **overrides) -> dict:
    config = {
        "test_name": "t",
        "server_parameters": {"model": "m", "tensor-parallel-size": 1},
        "parameters": {"dataset-path": dataset},
    }
    config.update(overrides)
    return config


# ── defaults merging ──


def test_defaults_merge_per_section(tmp_path):
    """A test overrides individual keys; the other defaults in that section stay."""
    path = _write(
        tmp_path,
        {
            "defaults": {
                "server_parameters": {"max-num-seqs": 4, "enable-prefix-caching": True},
                "parameters": {"num-prompts": 100, "dataset-name": "custom"},
                "environment_variables": {"DTLOG_LEVEL": "error"},
            },
            "tests": [
                {
                    "test_name": "t",
                    "server_parameters": {
                        "model": "m",
                        "tensor-parallel-size": 1,
                        "max-num-seqs": 8,
                    },
                    "parameters": {"num-prompts": 50},
                }
            ],
        },
    )
    (config,) = runner._load_configs(path)

    assert config["server_parameters"]["max-num-seqs"] == 8
    assert config["server_parameters"]["enable-prefix-caching"] is True
    assert config["parameters"]["num-prompts"] == 50
    assert config["parameters"]["dataset-name"] == "custom"
    assert config["environment_variables"]["DTLOG_LEVEL"] == "error"


def test_defaults_are_not_shared_between_tests(tmp_path):
    """Each test gets its own sections, so deriving into one does not leak."""
    path = _write(
        tmp_path,
        {
            "defaults": {"parameters": {"num-prompts": 100}},
            "tests": [
                {
                    "test_name": "a",
                    "server_parameters": {"model": "m", "tensor-parallel-size": 1},
                },
                {
                    "test_name": "b",
                    "server_parameters": {"model": "m", "tensor-parallel-size": 4},
                },
            ],
        },
    )
    a, b = runner._load_configs(path)

    assert a["environment_variables"]["AIU_WORLD_SIZE"] == "1"
    assert b["environment_variables"]["AIU_WORLD_SIZE"] == "4"
    assert a["parameters"] is not b["parameters"]


def test_bare_list_still_loads(tmp_path):
    """A bare list with no `defaults` mapping still loads."""
    path = _write(
        tmp_path, [{"test_name": "t", "parameters": {"model": "m", "tensor_parallel_size": 2}}]
    )
    (config,) = runner._load_configs(path)

    assert config["environment_variables"]["SPYRE_DEVICES"] == "0,1"


@pytest.mark.parametrize("raw", [{"defaults": {}}, {"tests": {}}, "scalar"])
def test_malformed_file_returns_none(tmp_path, raw):
    assert runner._load_configs(_write(tmp_path, raw)) is None


@pytest.mark.parametrize(
    "name",
    ["../escape", "a/b", "a\\b", "..", ".", ".hidden", "", None],
)
def test_unsafe_test_name_fails_to_load(tmp_path, name):
    """test_name is joined into the results dir for .json/.cmd/.log files, so
    anything but a single path-safe segment must fail the whole file."""
    config = {"test_name": name, "parameters": {"model": "m", "tensor_parallel_size": 1}}
    assert runner._load_configs(_write(tmp_path, [config])) is None


def test_safe_test_name_still_loads(tmp_path):
    (config,) = runner._load_configs(
        _write(
            tmp_path,
            [{"test_name": "serve_granite41-8b_tp1", "parameters": {"model": "m"}}],
        )
    )
    assert config["test_name"] == "serve_granite41-8b_tp1"


# ── derived values ──


@pytest.mark.parametrize("tp,devices", [(1, "0"), (2, "0,1"), (4, "0,1,2,3")])
def test_tp_drives_devices_and_world_size(tmp_path, tp, devices):
    path = _write(
        tmp_path,
        {
            "tests": [
                {"test_name": "t", "server_parameters": {"model": "m", "tensor-parallel-size": tp}}
            ]
        },
    )
    (config,) = runner._load_configs(path)

    assert config["environment_variables"]["SPYRE_DEVICES"] == devices
    assert config["environment_variables"]["AIU_WORLD_SIZE"] == str(tp)


def test_explicit_env_wins_over_derived(tmp_path):
    path = _write(
        tmp_path,
        {
            "tests": [
                {
                    "test_name": "t",
                    "server_parameters": {"model": "m", "tensor-parallel-size": 2},
                    "environment_variables": {"SPYRE_DEVICES": "2,3"},
                }
            ]
        },
    )
    (config,) = runner._load_configs(path)

    assert config["environment_variables"]["SPYRE_DEVICES"] == "2,3"
    assert config["environment_variables"]["AIU_WORLD_SIZE"] == "2"


def test_health_timeout_drives_execute_model_timeout(tmp_path):
    path = _write(
        tmp_path,
        {
            "tests": [
                {
                    "test_name": "t",
                    "server_health_timeout": 3600,
                    "server_parameters": {"model": "m", "tensor-parallel-size": 1},
                }
            ]
        },
    )
    (config,) = runner._load_configs(path)

    assert config["environment_variables"]["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] == "3600"


def test_bench_model_inherits_from_server(tmp_path):
    path = _write(
        tmp_path,
        {
            "tests": [
                {
                    "test_name": "t",
                    "server_parameters": {"model": "ibm-granite/x", "tensor-parallel-size": 1},
                    "parameters": {"num-prompts": 10},
                }
            ]
        },
    )
    (config,) = runner._load_configs(path)

    assert config["parameters"]["model"] == "ibm-granite/x"


# ── dataset resolution ──


def test_dataset_path_expands_from_env(monkeypatch, tmp_path):
    trace = tmp_path / "cics.jsonl"
    trace.touch()
    monkeypatch.setenv("SPYRE_CICS_DATASET", str(trace))
    config = _serve_config("${SPYRE_CICS_DATASET}")
    runner._derive_config(config)

    (selected,) = runner._select_configs([config], set(), set())

    assert selected["parameters"]["dataset-path"] == str(trace)


def test_unset_dataset_var_falls_back_to_fetch_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("SPYRE_AIOPS_DATASET", raising=False)
    monkeypatch.setenv("SPYRE_BENCH_DATA_DIR", str(tmp_path))
    config = _serve_config("${SPYRE_AIOPS_DATASET}")
    runner._resolve_dataset_path(config)

    expected = tmp_path / runner.fetch_bench_datasets.ARTIFACTS["SPYRE_AIOPS_DATASET"]["path"]
    assert config["parameters"]["dataset-path"] == str(expected)


def test_missing_dataset_aborts_the_run(monkeypatch, tmp_path):
    """A skip here would let a serve-only model job go green measuring nothing."""
    monkeypatch.setenv("SPYRE_CICS_DATASET", str(tmp_path / "absent.jsonl"))
    config = _serve_config("${SPYRE_CICS_DATASET}")
    runner._derive_config(config)

    with pytest.raises(SystemExit) as excinfo:
        runner._select_configs([config], set(), set())

    assert excinfo.value.code == 2


def test_unset_dataset_var_falls_back_to_the_archive(monkeypatch, tmp_path):
    """The vision var has a fetch-cache default now, so unset resolves and an
    absent file is fatal like any other trace, not a skip."""
    monkeypatch.delenv("SPYRE_VISION_DATASET", raising=False)
    monkeypatch.setenv("SPYRE_BENCH_DATA_DIR", str(tmp_path))
    config = _serve_config("${SPYRE_VISION_DATASET}")
    runner._resolve_dataset_path(config)

    expected = tmp_path / "spyre-inference/datasets/vision/oracle_invoices_2026.11.10/dataset.jsonl"
    assert config["parameters"]["dataset-path"] == str(expected)

    with pytest.raises(SystemExit) as excinfo:
        runner._select_configs([config], set(), set())

    assert excinfo.value.code == 2


def test_missing_dataset_of_a_deselected_test_is_not_fatal(monkeypatch, tmp_path):
    """Filtering runs first, so an absent trace only matters for a selected test."""
    monkeypatch.setenv("SPYRE_CICS_DATASET", str(tmp_path / "absent.jsonl"))
    config = _serve_config("${SPYRE_CICS_DATASET}")
    runner._derive_config(config)

    assert runner._select_configs([config], {"other-model"}, set()) == []
    assert runner._select_configs([config], set(), {4}) == []


# ── --tests: selecting one case by name, for a caller that runs them one at a time ──


def _named(test_name: str) -> dict:
    config = {
        "test_name": test_name,
        "parameters": {"model": "ibm-granite/x", "tensor_parallel_size": 1},
    }
    runner._derive_config(config)
    return config


def test_tests_filter_selects_only_the_named_case():
    configs = [_named("latency_a_tp1_in64_out64"), _named("latency_b_tp1_in64_out64")]

    selected = runner._select_configs(configs, set(), set(), {"latency_b_tp1_in64_out64"})

    assert [c["test_name"] for c in selected] == ["latency_b_tp1_in64_out64"]


def test_tests_filter_matches_case_insensitively():
    """A stored benchmark name hashes case-insensitively, so a caller may spell a case in lower
    case while the config spells the model `granite8B`."""
    configs = [_named("latency_granite8B_tp1_in64_out64")]

    selected = runner._select_configs(configs, set(), set(), {"latency_granite8b_tp1_in64_out64"})

    assert [c["test_name"] for c in selected] == ["latency_granite8B_tp1_in64_out64"]


@pytest.mark.parametrize("tests", [None, set()])
def test_no_tests_filter_keeps_every_config(tests):
    configs = [_named("latency_a_tp1_in64_out64"), _named("latency_b_tp1_in64_out64")]

    assert len(runner._select_configs(configs, set(), set(), tests)) == 2


# ── vision dataset: server_parameters expansion and archive defaults ──


def test_server_parameters_expand_env(monkeypatch, tmp_path):
    """allowed-local-media-path must not reach vllm serve as a literal ${VAR}."""
    media = tmp_path / "media"
    media.mkdir()
    trace = tmp_path / "trace.jsonl"
    trace.touch()
    monkeypatch.setenv("SPYRE_VISION_IMAGES_DATASET", str(media))
    monkeypatch.setenv("SPYRE_CICS_DATASET", str(trace))
    config = _serve_config("${SPYRE_CICS_DATASET}")
    config["server_parameters"]["allowed-local-media-path"] = "${SPYRE_VISION_IMAGES_DATASET}"
    runner._derive_config(config)

    (selected,) = runner._select_configs([config], set(), set())

    assert selected["server_parameters"]["allowed-local-media-path"] == str(media)


def test_missing_media_dir_aborts_the_run(monkeypatch, tmp_path):
    """A dataset whose image dir is absent cannot run, like an absent trace."""
    trace = tmp_path / "trace.jsonl"
    trace.touch()
    config = _serve_config(str(trace))
    config["server_parameters"]["allowed-local-media-path"] = str(tmp_path / "absent")
    runner._derive_config(config)

    with pytest.raises(SystemExit) as excinfo:
        runner._select_configs([config], set(), set())

    assert excinfo.value.code == 2


def test_archive_defaults_point_into_the_cache(tmp_path):
    """Unset vision vars fall back to the extracted archive's cache location."""
    monkeypatch = pytest.MonkeyPatch()
    with monkeypatch.context() as mp:
        mp.setenv("SPYRE_BENCH_DATA_DIR", str(tmp_path))
        mp.delenv("SPYRE_VISION_DATASET", raising=False)
        mp.delenv("SPYRE_VISION_IMAGES_DATASET", raising=False)
        env = runner._dataset_path_defaults()

    out = tmp_path / "spyre-inference/datasets/vision/oracle_invoices_2026.11.10"
    assert env["SPYRE_VISION_DATASET"] == str(out / "dataset.jsonl")
    assert env["SPYRE_VISION_IMAGES_DATASET"] == str(out)


def test_materialize_rewrites_image_paths_absolute(tmp_path, monkeypatch):
    """The archive ships relative image paths; the cache copy must be absolute."""
    import tarfile

    images = tmp_path / "img"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"not-really-a-jpeg")
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt": "p", "image_files": ["img/a.jpg"]}\n')
    archive = tmp_path / "ds.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(prompts, arcname="prompts.jsonl")
        tar.add(images, arcname="img")

    spec = {"path": "ds.tar.gz", "sha256": "0" * 64, "media_var": "SPYRE_VISION_IMAGES_DATASET"}
    monkeypatch.setenv("SPYRE_BENCH_DATA_DIR", str(tmp_path / "cache"))
    out = tmp_path / "cache" / "ds"
    # The archive sits where the fetch step would have put it.
    (tmp_path / "cache").mkdir()
    archive.rename(tmp_path / "cache" / "ds.tar.gz")

    dataset, media = runner.fetch_bench_datasets.materialize(tmp_path / "cache" / "ds.tar.gz", spec)

    assert media == out
    assert dataset == out / "dataset.jsonl"
    row = json.loads(dataset.read_text().splitlines()[0])
    assert row["image_files"] == [str(out / "img" / "a.jpg")]
    assert Path(row["image_files"][0]).is_file()


def test_config_without_tp_aborts_the_run():
    with pytest.raises(SystemExit) as excinfo:
        runner._select_configs([{"test_name": "t", "parameters": {"model": "m"}}], set(), set())

    assert excinfo.value.code == 2


# ── filters ──


def test_model_filter_is_case_insensitive(tmp_path):
    trace = tmp_path / "t.jsonl"
    trace.touch()
    configs = [_serve_config(str(trace))]
    configs[0]["server_parameters"]["model"] = "IBM-Granite/X"
    runner._derive_config(configs[0])

    assert len(runner._select_configs(configs, {"ibm-granite/x"}, set())) == 1


@pytest.mark.parametrize(
    ("suite", "expected"),
    [("", "latency-tests.yaml"), ("dev", "latency-tests-dev.yaml")],
)
def test_suite_selects_config_file(tmp_path, suite, expected):
    files = runner._suite_config_files(tmp_path, suite, {"latency"})

    assert files == {"latency": tmp_path / expected}


def test_config_tree_types_a_file_by_its_name_or_its_directory(tmp_path):
    (tmp_path / "serve-tests.yaml").write_text("[]")
    (tmp_path / "serve_tests" / "decoder").mkdir(parents=True)
    (tmp_path / "serve_tests" / "decoder" / "granite.yaml").write_text("[]")
    (tmp_path / "latency-tests-dev.yaml").write_text("[]")

    tree = runner.config_tree(tmp_path, {"serve"})

    assert sorted(p.name for _, p in tree) == ["granite.yaml", "serve-tests.yaml"]
    assert {b for b, _ in tree} == {"serve"}


def test_named_test_in_a_nested_config_is_found(tmp_path):
    """A catalog case's config may live in a subdirectory: bench-case passes only --tests."""
    nested = tmp_path / "serve_tests" / "decoder"
    nested.mkdir(parents=True)
    (nested / "serve-tests-rag.yaml").write_text(
        yaml.safe_dump({"tests": [{"test_name": "serve_x_tp4_c5_rag"}]})
    )

    extra, found = runner._named_test_files(tmp_path, {"serve"}, {"serve_x_tp4_c5_rag"})

    assert [p.name for _, p in extra] == ["serve-tests-rag.yaml"]
    assert found == {"serve_x_tp4_c5_rag"}


def test_named_test_is_taken_from_one_file_only(tmp_path):
    """serve-tests-dev.yaml repeats serve-tests.yaml, so both would run the case twice."""
    entry = yaml.safe_dump({"tests": [{"test_name": "serve_x_tp1_cics"}]})
    (tmp_path / "serve-tests.yaml").write_text(entry)
    (tmp_path / "serve-tests-dev.yaml").write_text(entry)

    extra, found = runner._named_test_files(tmp_path, {"serve"}, {"serve_x_tp1_cics"})

    assert len(extra) == 1
    assert found == {"serve_x_tp1_cics"}


def test_unnamed_run_reads_the_suite_files_alone(tmp_path, monkeypatch):
    """Widening the lookup must not widen what a scheduled run selects."""
    (tmp_path / "serve-tests.yaml").write_text("[]")
    (tmp_path / "ppc64le_tests").mkdir()
    (tmp_path / "ppc64le_tests" / "serve-tests-rag.yaml").write_text(
        yaml.safe_dump({"tests": [{"test_name": "serve_x_tp4_c5_rag"}]})
    )
    seen = []
    monkeypatch.setattr(runner, "run_benchmarks_from_file", lambda **kw: seen.append(kw) or [])
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_vllm_benchmarks.py",
            "--configs-dir",
            str(tmp_path),
            "--results-dir",
            str(tmp_path / "results"),
            "--bench-types",
            "serve",
        ],
    )

    runner.main()

    assert [kw["config_file"].name for kw in seen] == [
        "serve-tests.yaml",
        "multimodal-serve-tests.yaml",
    ]


def _make_dry_run(*goals: str) -> str:
    done = subprocess.run(["make", "-n", *goals], cwd=_REPO, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_catalog_case_resolves_its_dataset_like_perf_tests():
    """bench-case is what a catalog case runs, so it has to provision its own trace.
    FETCH_BENCH_DATA=0 still skips it, for a host whose traces are pre-mounted."""
    assert "fetch_bench_datasets.py" in _make_dry_run("bench-case", "CASE=x")
    assert "fetch_bench_datasets.py" not in _make_dry_run(
        "bench-case", "CASE=x", "FETCH_BENCH_DATA=0"
    )


def test_catalog_case_runs_the_same_device_setup_as_perf_tests():
    """A case that skipped it would keep a stale topo.json and could run against the
    image's baked venv rather than the project one."""
    recipe = _make_dry_run("bench-case", "CASE=x")
    assert "ibm-aiu-setup.sh" in recipe
    assert "topo.json" in recipe
    assert 'export VIRTUAL_ENV="' in recipe


def test_every_registered_dataset_resolves_to_a_cache_path(tmp_path):
    """The registry is the only source of these variables, so one it names and the
    resolver skips would leave a config pointing at an unexpanded `${...}`."""
    env = {k: v for k, v in os.environ.items() if not k.endswith("_DATASET")}
    env["SPYRE_BENCH_DATA_DIR"] = str(tmp_path)
    done = subprocess.run(
        [sys.executable, str(_REPO / ".github/scripts/fetch_bench_datasets.py"), "env"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert done.returncode == 0, done.stderr

    resolved = {
        line.removeprefix("export ").split("=", 1)[0]
        for line in done.stdout.splitlines()
        if line.startswith("export ")
    }
    registry = yaml.safe_load(
        (_REPO / ".github/cache_config/artifactory_datasets.yaml").read_text()
    )
    named = {f["env"] for g in registry["artifactory_datasets"] for f in g["files"]}
    assert named and named <= resolved, sorted(named - resolved)


def test_unknown_suite_aborts_the_run(monkeypatch, tmp_path):
    (tmp_path / "latency-tests-dev.yaml").write_text("[]")
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_vllm_benchmarks.py",
            "--configs-dir",
            str(tmp_path),
            "--results-dir",
            str(tmp_path / "results"),
            "--suite",
            "devs",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2


def test_matrix_skips_dev_configs(tmp_path):
    spyre = tmp_path / "spyre"
    spyre.mkdir()
    for name, model in [
        ("latency-tests.yaml", "ci-model"),
        ("latency-tests-dev.yaml", "dev-model"),
    ]:
        (spyre / name).write_text(
            yaml.safe_dump([{"test_name": "t", "parameters": {"model": model}}])
        )

    result = matrix.generate_benchmark_matrix(str(tmp_path), [])

    assert result["include"] == [{"models": "ci-model"}]


# ── CI legs ──


def _offline(model: str, tp: int) -> dict:
    return {"test_name": f"t_{tp}", "parameters": {"model": model, "tensor_parallel_size": tp}}


def _legs_files(tmp_path) -> list:
    latency = tmp_path / "latency-tests.yaml"
    latency.write_text(yaml.safe_dump([_offline("Org/A", 1), _offline("org/a", 4)]))
    serve = _write(
        tmp_path,
        {
            "tests": [
                _serve_config("x", server_parameters={"model": "Org/A", "tensor-parallel-size": 1}),
                _serve_config("x", server_parameters={"model": "org/b", "tensor-parallel-size": 2}),
            ]
        },
    )
    return [("latency", latency), ("serve", serve), ("serve", tmp_path / "absent.yaml")]


def test_legs_split_by_model_and_tp_on_enough_cards(tmp_path):
    legs = runner.list_legs(_legs_files(tmp_path), set(), set())

    assert legs == [
        {"model": "Org/A", "tp": 1, "cards": 1, "key": "org-a-tp1"},
        {"model": "org/a", "tp": 4, "cards": 4, "key": "org-a-tp4"},
        {"model": "org/b", "tp": 2, "cards": 2, "key": "org-b-tp2"},
    ]


def test_legs_follow_the_model_and_tp_filters(tmp_path):
    legs = runner.list_legs(_legs_files(tmp_path), {"org/a"}, {4})

    assert [(leg["model"], leg["tp"]) for leg in legs] == [("org/a", 4)]


def test_tp_beyond_the_largest_runner_aborts_the_listing(tmp_path):
    latency = tmp_path / "latency-tests.yaml"
    latency.write_text(yaml.safe_dump([_offline("m", 8)]))

    with pytest.raises(SystemExit) as excinfo:
        runner.list_legs([("latency", latency)], set(), set())
    assert excinfo.value.code == 2


def test_every_ci_config_lands_on_a_leg_with_enough_cards():
    legs = runner.list_legs(
        [("latency", LATENCY_TESTS), ("throughput", THROUGHPUT_TESTS), ("serve", SERVE_TESTS)],
        set(),
        set(),
    )
    cards = {(leg["model"].lower(), leg["tp"]): leg["cards"] for leg in legs}
    assert len({leg["key"] for leg in legs}) == len(legs)

    for config_file in (LATENCY_TESTS, THROUGHPUT_TESTS, SERVE_TESTS):
        for config in runner._load_configs(config_file):
            tp = runner._config_tp(config)
            assert cards[(runner._config_model(config).lower(), tp)] >= tp, config["test_name"]


# ── pinned revisions ──


def test_cache_config_pins_are_read():
    pins = runner._pinned_revisions()

    assert pins["google/gemma-4-26b-a4b"] == "24548b62aa021d562695c04aaf7758a1ea47990b"
    assert "ibm-ai-platform/micro-g3.3-8b-instruct-1b" not in pins


def test_pinned_serve_model_runs_at_its_cached_revision(monkeypatch):
    monkeypatch.setattr(runner, "_local_snapshot", lambda model, rev: f"/snap/{model}/{rev}")
    config = _serve_config("x", server_parameters={"model": "Org/M", "tensor-parallel-size": 1})
    runner._derive_config(config)

    runner._pin_revision(config, {"org/m": "abc"})

    assert config["server_parameters"]["revision"] == "abc"
    # bench serve has no revision flag, so its tokenizer is the local snapshot.
    assert config["parameters"]["tokenizer"] == "/snap/Org/M/abc"


def test_pinned_offline_model_keeps_an_explicit_revision(monkeypatch):
    monkeypatch.setattr(runner, "_local_snapshot", lambda model, rev: f"/snap/{rev}")
    config = _offline("org/m", 1)
    config["parameters"]["revision"] = "mine"

    runner._pin_revision(config, {"org/m": "abc"})

    assert config["parameters"]["revision"] == "mine"
    assert config["parameters"]["tokenizer"] == "/snap/mine"


def test_unpinned_or_uncached_model_is_left_alone(monkeypatch):
    monkeypatch.setattr(runner, "_local_snapshot", lambda model, rev: None)
    unpinned, uncached = _offline("org/x", 1), _offline("org/m", 1)

    runner._pin_revision(unpinned, {"org/m": "abc"})
    runner._pin_revision(uncached, {"org/m": "abc"})

    assert unpinned["parameters"] == _offline("org/x", 1)["parameters"]
    assert uncached["parameters"]["revision"] == "abc"
    assert "tokenizer" not in uncached["parameters"]


# ── JUnit ──


def test_junit_holds_one_case_per_benchmark(tmp_path):
    import xml.etree.ElementTree as ET

    path = tmp_path / "out" / "junit.xml"
    runner.write_junit(
        path,
        [
            runner.BenchResult("latency", "lat_a", "org/a", 1.5),
            runner.BenchResult("serve", "srv_b", "", 2.0, "exit code 1\n\x1b[31mboom\x1b[0m"),
        ],
    )

    suite = ET.parse(path).getroot().find("testsuite")
    assert (suite.get("tests"), suite.get("failures")) == ("2", "1")
    passed, failed = suite.findall("testcase")
    assert (passed.get("classname"), passed.get("name")) == ("vllm_bench.latency", "lat_a")
    assert passed.find("failure") is None
    tags = [p.get("value") for p in passed.iter("property")]
    assert "testtype__perf" in tags and "model__org/a" in tags
    failure = failed.find("failure")
    assert failure.get("message") == "exit code 1"
    assert failure.text == "exit code 1\n[31mboom[0m"


def test_main_writes_junit_and_fails_on_a_failed_benchmark(monkeypatch, tmp_path):
    import xml.etree.ElementTree as ET

    (tmp_path / "latency-tests.yaml").write_text(
        yaml.safe_dump(
            [{**_offline("m", 1), "test_name": "ok"}, {**_offline("m", 1), "test_name": "bad"}]
        )
    )
    monkeypatch.setattr(
        runner, "run_benchmark", lambda **kw: "exit code 1" if kw["test_name"] == "bad" else None
    )
    junit = tmp_path / "junit.xml"
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_vllm_benchmarks.py",
            "--configs-dir",
            str(tmp_path),
            "--results-dir",
            str(tmp_path / "results"),
            "--bench-types",
            "latency",
            "--junit-xml",
            str(junit),
        ],
    )

    with pytest.raises(SystemExit) as exc:
        runner.main()

    assert exc.value.code == 1
    cases = ET.parse(junit).getroot().iter("testcase")
    assert {c.get("name"): c.find("failure") is not None for c in cases} == {
        "ok": False,
        "bad": True,
    }


# ── the checked-in config ──

# Each trace is replayed at the one max-model-len that fits its requests, and is
# reached through its own env var.
DATASET_CONTEXT_LEN = {"aiops": 4096, "cics": 8192, "all": 32768}
DATASET_PATH_VARS = {
    "aiops": "${SPYRE_AIOPS_DATASET}",
    "cics": "${SPYRE_CICS_DATASET}",
    "all": "${SPYRE_ALL_SEQUENCES_DATASET}",
}


@pytest.mark.parametrize("config_file", [SERVE_TESTS, SERVE_DEV_TESTS])
def test_serve_tests_yaml_derives_consistently(config_file):
    configs = runner._load_configs(config_file)
    assert configs

    for config in configs:
        env = config["environment_variables"]
        tp = runner._config_tp(config)
        assert tp is not None, config["test_name"]
        assert env["AIU_WORLD_SIZE"] == str(tp)
        assert env["SPYRE_DEVICES"].split(",") == [str(i) for i in range(tp)]
        # The bench client must target the server's model, not a stale copy.
        assert config["parameters"]["model"] == config["server_parameters"]["model"]

        parameters = config["parameters"]
        if not parameters["dataset-name"].startswith("random"):
            # The name's suffix has to say which trace the entry replays, and
            # each trace needs a max-model-len that fits its requests: longer
            # ones are rejected.
            trace = config["test_name"].rsplit("_", 1)[1]
            assert trace in DATASET_CONTEXT_LEN, config["test_name"]
            # _select_configs expands the env var, so at load time it is still
            # the literal the entry names.
            assert parameters["dataset-path"] == DATASET_PATH_VARS[trace]
            assert config["server_parameters"]["max-model-len"] == DATASET_CONTEXT_LEN[trace]
        else:
            # Generated prompts need no staged file, and a request over the
            # server's context is rejected.
            assert "dataset-path" not in parameters, config["test_name"]
            assert parameters["random-input-len"] <= config["server_parameters"]["max-model-len"], (
                config["test_name"]
            )


def test_serve_dev_tests_yaml_extends_serve_tests_yaml():
    """The dev serve file holds every CI serve entry unchanged, plus only `_all` ones."""
    ci = {c["test_name"]: c for c in runner._load_configs(SERVE_TESTS)}
    dev = {c["test_name"]: c for c in runner._load_configs(SERVE_DEV_TESTS)}

    for name, config in ci.items():
        assert dev.get(name) == config, name
    extra = dev.keys() - ci.keys()
    assert extra
    assert all(name.endswith("_all") for name in extra), sorted(extra)


# The offline files spell input/output length under their own flag names.
OFFLINE_LEN_KEYS = {
    LATENCY_TESTS: ("input-len", "output-len"),
    THROUGHPUT_TESTS: ("random-input-len", "random-output-len"),
    LATENCY_DEV_TESTS: ("input-len", "output-len"),
    THROUGHPUT_DEV_TESTS: ("random-input-len", "random-output-len"),
}


@pytest.mark.parametrize("config_file", list(OFFLINE_LEN_KEYS))
def test_offline_tests_yaml_derives_consistently(config_file):
    """Every offline entry derives its devices, and names the shape it runs."""
    input_key, output_key = OFFLINE_LEN_KEYS[config_file]
    configs = runner._load_configs(config_file)
    assert configs

    for config in configs:
        name = config["test_name"]
        env = config["environment_variables"]
        tp = runner._config_tp(config)
        assert tp is not None, name
        assert env["AIU_WORLD_SIZE"] == str(tp)
        assert env["SPYRE_DEVICES"].split(",") == [str(i) for i in range(tp)]

        parameters = config["parameters"]
        # in<N>_out<N>/tp<N> in the name are the benchmark's identity downstream
        # (ingest_vllm_benchmarks.py::_parse_input_shapes), so a name that
        # disagrees with the flags silently mislabels a trend line.
        assert f"_tp{tp}_" in name, name
        shape = f"_in{parameters[input_key]}_out{parameters[output_key]}"
        assert name.endswith((shape, f"{shape}_smoke")), name

        # A `_smoke` entry is its own short shape; every other splits
        # max-model-len evenly between prompt and output.
        if name.endswith("_smoke"):
            continue
        half = parameters["max-model-len"] // 2
        assert parameters[input_key] == parameters[output_key] == half, name


def _sampler(monkeypatch, cpu=(), mem=()):
    """A ContainerSampler with canned samples, so no cgroup is read."""
    monkeypatch.setattr(resource_sampler, "_read_cgroup_cpu_usec", lambda root: 0)
    sampler = resource_sampler.ContainerSampler(interval=1.0)
    sampler._cpu_samples = list(cpu)
    sampler._mem_samples = list(mem)
    return sampler


def test_runner_imports_the_resource_sampler():
    assert runner.write_resource_metrics is resource_sampler.write_resource_metrics
    assert runner.ContainerSampler is resource_sampler.ContainerSampler


def test_sampler_summary_is_mean_peak_p99(monkeypatch):
    sampler = _sampler(monkeypatch, cpu=[10.0, 20.0, 30.0], mem=[100.0, 200.0, 300.0])
    assert sampler.summary() == {
        "host_cpu_pct_total": {"mean": 20.0, "peak": 30.0, "p99": 30.0},
        "host_mem_mb": {"mean": 200.0, "peak": 300.0, "p99": 300.0},
    }


def test_sampler_summary_prefixes_the_phase(monkeypatch):
    summary = _sampler(monkeypatch, cpu=[1.0], mem=[2.0]).summary(phase="compile")
    assert set(summary) == {"compile_host_cpu_pct_total", "compile_host_mem_mb"}


def test_sampler_summary_is_empty_without_samples(monkeypatch):
    assert _sampler(monkeypatch).summary() == {}


def test_write_resource_metrics_writes_one_flat_record_per_stat(tmp_path):
    summary = {"host_cpu_pct_total": {"mean": 20.0, "peak": 30.0}}
    resource_sampler.write_resource_metrics("serve_m_tp1", tmp_path, summary, model="org/m")
    # Named by test, with the suffix the ingest's host-resource pass reads.
    lines = (tmp_path / "serve_m_tp1.host_resources.json").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [
        {
            "test_name": "serve_m_tp1",
            "metric": "host_cpu_pct_total_mean",
            "value": 20.0,
            "model": "org/m",
        },
        {
            "test_name": "serve_m_tp1",
            "metric": "host_cpu_pct_total_peak",
            "value": 30.0,
            "model": "org/m",
        },
    ]


def test_write_resource_metrics_omits_an_empty_model(tmp_path):
    resource_sampler.write_resource_metrics("t", tmp_path, {"host_mem_mb": {"mean": 1.5}})
    (record,) = [
        json.loads(line) for line in (tmp_path / "t.host_resources.json").read_text().splitlines()
    ]
    assert "model" not in record


def test_write_resource_metrics_writes_nothing_for_an_empty_summary(tmp_path):
    resource_sampler.write_resource_metrics("t", tmp_path, {})
    assert list(tmp_path.iterdir()) == []


_MOUNT = "49 47 0:30 {root} /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw,nsdelegate\n"


@pytest.mark.parametrize(
    "mount_root, own, expected",
    [
        # Host or shared cgroupns: the mount is the whole tree, the process sits below it.
        ("/", "/kubepods/pod1/ctr", "/sys/fs/cgroup/kubepods/pod1/ctr"),
        # Private cgroupns: the process is its namespace's root.
        ("/", "/", "/sys/fs/cgroup"),
        # A bind-mounted subtree: the 0:: path is below the mount root, not under the mountpoint.
        ("/kubepods/pod1/ctr", "/kubepods/pod1/ctr", "/sys/fs/cgroup"),
        ("/kubepods/pod1", "/kubepods/pod1/ctr", "/sys/fs/cgroup/ctr"),
        # A process outside the mounted subtree sees only the mount's top.
        ("/kubepods/pod1/ctr", "/other", "/sys/fs/cgroup"),
    ],
)
def test_resolve_cgroup_finds_the_processes_own_directory(mount_root, own, expected):
    resolved = resource_sampler._resolve_cgroup(f"0::{own}\n", _MOUNT.format(root=mount_root))
    assert resolved == Path(expected)


def test_resolve_cgroup_on_a_spyre_perf_pod():
    """Private cgroupns, as read on a pod: /sys/fs/cgroup is already the pod's cgroup."""
    mountinfo = (
        "1457 1454 0:27 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime"
        " - cgroup2 cgroup2 rw,seclabel,nsdelegate,memory_recursiveprot\n"
    )
    assert resource_sampler._resolve_cgroup("0::/\n", mountinfo) == Path("/sys/fs/cgroup")


def test_resolve_cgroup_ignores_v1_lines_and_other_mounts():
    proc_cgroup = "12:memory:/legacy\n0::/pod/ctr\n"
    mountinfo = "30 25 0:27 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n" + _MOUNT.format(
        root="/"
    )
    assert resource_sampler._resolve_cgroup(proc_cgroup, mountinfo) == Path(
        "/sys/fs/cgroup/pod/ctr"
    )


@pytest.mark.parametrize(
    "proc_cgroup, mountinfo",
    [
        ("12:memory:/legacy\n", _MOUNT.format(root="/")),  # cgroup v1 only: no 0:: line
        ("0::/pod\n", "30 25 0:27 / /sys/fs/cgroup rw - cgroup cgroup rw,memory\n"),  # no cgroup2
        ("", ""),
    ],
)
def test_resolve_cgroup_returns_none_when_it_cannot_tell(proc_cgroup, mountinfo):
    assert resource_sampler._resolve_cgroup(proc_cgroup, mountinfo) is None


def test_cgroup_root_falls_back_to_the_mountpoint_when_unreadable(monkeypatch):
    def unreadable(self, *args, **kwargs):
        raise OSError("no /proc")

    monkeypatch.setattr(Path, "read_text", unreadable)
    assert resource_sampler._cgroup_root() == Path("/sys/fs/cgroup")


def test_cgroup_root_of_this_process_has_the_files_the_sampler_reads():
    root = resource_sampler._cgroup_root()
    if not (root / "cpu.stat").exists():
        pytest.skip("no cgroup v2 accounting on this host")
    assert (root / "memory.current").exists()
    resource_sampler._read_cgroup_cpu_usec(root)
    resource_sampler._read_cgroup_mem_mb(root)


def test_make_sampler_degrades_to_a_noop_without_cgroup_metrics(monkeypatch):
    def unavailable():
        raise OSError("no cgroup")

    monkeypatch.setattr(runner, "ContainerSampler", unavailable)
    sampler = runner._make_sampler()
    sampler.stop()
    assert sampler.summary(phase="compile") == {}


def test_make_sampler_degrades_to_a_noop_on_a_malformed_interval(monkeypatch):
    """A ValueError from the env parse must not escape: the server is already running."""
    monkeypatch.setenv("RESOURCE_SAMPLER_INTERVAL", "1s")
    sampler = runner._make_sampler()
    assert isinstance(sampler, runner._Noop)
    sampler.stop()
    assert sampler.summary() == {}


def test_sampler_thread_survives_an_unparsable_sample(monkeypatch):
    """A ValueError (e.g. an unexpected cpu.stat line) skips one sample, not the thread."""
    monkeypatch.setattr(resource_sampler, "_read_cgroup_cpu_usec", lambda root: 0)
    sampler = resource_sampler.ContainerSampler(interval=0.01)
    calls = []

    def collect():
        calls.append(None)
        if len(calls) == 1:
            raise ValueError("invalid literal for int()")
        return 1.0, 2.0

    monkeypatch.setattr(sampler, "_collect", collect)
    sampler.start()
    deadline = time.monotonic() + 5
    while not sampler._cpu_samples and time.monotonic() < deadline:
        time.sleep(0.01)
    sampler.stop()

    assert sampler._cpu_samples and sampler._mem_samples == [2.0] * len(sampler._cpu_samples)


def test_remote_code_models_are_pinned():
    """trust-remote-code runs the model repo's own Python, so only a pinned
    revision may carry it: an unpinned model whose main moves (or is taken
    over) would run unvetted code on the CI runners."""
    pins = runner._pinned_revisions()
    offenders = []
    for config_file in _CONFIGS.rglob("*.yaml"):
        configs = runner._load_configs(config_file)
        if not configs:
            continue
        for merged in configs:
            engine = merged.get("server_parameters") or {}
            if str(engine.get("trust-remote-code", "")).lower() != "true":
                continue
            model = runner._config_model(merged)
            if model and not pins.get(model.lower()):
                offenders.append(f"{config_file.name}:{merged.get('test_name')} -> {model}")
    assert not offenders, (
        "trust-remote-code on a model with no pinned revision in "
        ".github/cache_config/hf_models_and_datasets.yaml:\n" + "\n".join(offenders)
    )


# ── compile cache modes ──

# A stand-in for `python -m vllm.entrypoints.cli.main`: `serve` compiles into an empty
# private cache (all misses, or one fxgraph hit on its own write with FAKE_SELF_HIT=1) and
# hits on a filled one, or with FAKE_NO_CACHE=1 neither writes nor logs a cache line, then
# answers /health; `bench serve` writes a result JSON.
FAKE_VLLM = r"""
import http.server, json, os, sys
from pathlib import Path

args = sys.argv[1:]
if args[:2] == ["bench", "serve"]:
    out = Path(args[args.index("--result-dir") + 1]) / args[args.index("--result-filename") + 1]
    out.write_text(json.dumps({"completed": 2, "num_prompts": 2, "failed": 0}))
    sys.exit(0)

no_cache = os.environ.get("FAKE_NO_CACHE") == "1"
cache = None if no_cache else os.environ.get("TORCHINDUCTOR_CACHE_DIR")
kernels = Path(cache, "inductor-spyre-cache") if cache else None
if kernels is not None and kernels.is_dir():
    line = "fxgraph 2 hit 0 miss, aotautograd 2 hit 0 miss, spyre kernel 3 hit 0 miss"
else:
    line = "fxgraph 0 hit 2 miss, aotautograd 0 hit 2 miss, spyre kernel 0 hit 3 miss"
    if os.environ.get("FAKE_SELF_HIT") == "1":
        line = line.replace("fxgraph 0 hit", "fxgraph 1 hit")
    if cache:
        for sub, n in [("inductor-spyre-cache", 3), ("fxgraph", 2), ("aotautograd", 2), ("ab", 1)]:
            Path(cache, sub).mkdir(parents=True, exist_ok=True)
            for i in range(n):
                Path(cache, sub, f"f{i}").write_text("")
        Path(os.environ["VLLM_CACHE_ROOT"]).mkdir(parents=True, exist_ok=True)
        Path(os.environ["VLLM_CACHE_ROOT"], "graph.py").write_text("")
for tp in () if no_cache else (0, 1):
    print(f"(Worker_TP{tp}) INFO Compile cache: {line}", flush=True)


class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, *a):
        pass


http.server.HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Health).serve_forever()
"""


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_fake_serve(monkeypatch, tmp_path, mode: str) -> tuple[str | None, dict]:
    fake = tmp_path / "fake_vllm.py"
    fake.write_text(FAKE_VLLM)
    monkeypatch.setattr(runner, "VLLM_CLI", [sys.executable, str(fake)])
    results = tmp_path / "results"
    results.mkdir()
    error = runner.run_serve_benchmark(
        test_name="t",
        server_parameters={"model": "m", "port": _free_port()},
        bench_parameters={},
        env_config={},
        results_dir=results,
        spyre_devices="0",
        aiu_world_size="1",
        health_timeout=30,
        compile_cache=mode,
    )
    return error, json.loads((results / "t_startup.json").read_text())


@pytest.mark.parametrize("self_hit", [0, 1])
def test_cold_warm_records_a_cold_then_a_warm_start(monkeypatch, tmp_path, caplog, self_hit):
    monkeypatch.setenv("FAKE_SELF_HIT", str(self_hit))
    error, startup = _run_fake_serve(monkeypatch, tmp_path, "cold-warm")

    assert error is None
    assert startup["mode"] == "cold-warm"
    cold, warm = startup["starts"]["cold"], startup["starts"]["warm"]
    assert cold["state"] == "cold" and warm["state"] == "warm"
    assert cold["fxgraph_hits"] == self_hit
    assert (cold["spyre_kernel_misses"], warm["spyre_kernel_hits"]) == (3, 3)
    assert cold["spyre_kernel_new_files"] == 3
    assert (cold["output_code_new_files"], cold["vllm_new_files"]) == (1, 1)
    assert all(v == 0 for k, v in warm.items() if k.endswith("_new_files"))
    assert (tmp_path / "results" / "t_cold_server.log").exists()
    assert "TORCHINDUCTOR_CACHE_DIR=" in (tmp_path / "results" / "t_server.cmd").read_text()
    assert not (tmp_path / "results" / "t_compile_cache").exists()
    assert "not a full cache hit" not in caplog.text


def test_warm_start_after_a_cold_start_that_wrote_nothing_is_not_cold(
    monkeypatch, tmp_path, caplog
):
    monkeypatch.setenv("FAKE_NO_CACHE", "1")
    error, startup = _run_fake_serve(monkeypatch, tmp_path, "cold-warm")

    assert error is None
    assert startup["starts"]["cold"]["state"] == "cold"
    assert startup["starts"]["warm"]["state"] == "unknown"
    assert "not a full cache hit" in caplog.text


def test_default_mode_records_one_start_on_the_environments_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    error, startup = _run_fake_serve(monkeypatch, tmp_path, "default")

    assert error is None
    assert list(startup["starts"]) == ["default"]
    start = startup["starts"]["default"]
    assert start["state"] == "cold" and start["fxgraph_misses"] == 2
    assert not any(k.endswith("_new_files") for k in start)
    assert not (tmp_path / "results" / "t_cold_server.log").exists()


def test_cache_counts_are_the_max_across_workers():
    log_text = (
        "Compile cache: fxgraph 5 hit 0 miss, aotautograd 4 hit 0 miss, spyre kernel 3 hit 0 miss\n"
        "Compile cache: fxgraph 5 hit 1 miss, aotautograd 4 hit 0 miss, spyre kernel 2 hit 0 miss\n"
    )
    counts = runner.parse_cache_counts(log_text)
    assert counts is not None
    assert (counts["fxgraph_misses"], counts["spyre_kernel_hits"]) == (1, 3)
    assert runner.cache_state(runner.parse_cache_counts("no line")) == "unknown"
    no_lookup = (
        "Compile cache: fxgraph 0 hit 0 miss, aotautograd 0 hit 0 miss, spyre kernel 0 hit 0 miss"
    )
    assert runner.cache_state(runner.parse_cache_counts(no_lookup)) == "unknown"


def test_fallbacks_are_recorded_beside_the_result(tmp_path):
    (tmp_path / "t.json").write_text(json.dumps({"output_throughput": 1.5}))
    (tmp_path / "t.log").write_text(
        "FallbackWarning: aten.cos.default is falling back to cpu\n"
        "FallbackWarning: conversion from torch.int64 to torch.float32 is falling back\n"
        "FallbackWarning: aten.cos.default is falling back to cpu\n"
    )

    assert runner.add_fallbacks("t", tmp_path, tmp_path / "t.log") is None

    data = json.loads((tmp_path / "t.json").read_text())
    assert data["spyre_fallbacks"]["count"] == 3
    assert data["spyre_fallbacks"]["ops"] == [
        "aten.cos.default",
        "torch.int64->torch.float32",
    ]
    assert data["output_throughput"] == 1.5


def test_a_clean_run_records_no_fallbacks(tmp_path):
    (tmp_path / "t.json").write_text("{}")
    (tmp_path / "t.log").write_text("Application startup complete\n")

    assert runner.add_fallbacks("t", tmp_path, tmp_path / "t.log") is None
    assert json.loads((tmp_path / "t.json").read_text())["spyre_fallbacks"] == {
        "count": 0,
        "ops": [],
    }


def test_fail_on_fallback_makes_a_contaminated_run_fail(monkeypatch, tmp_path):
    monkeypatch.setenv("BENCH_FAIL_ON_FALLBACK", "1")
    (tmp_path / "t.json").write_text("{}")
    (tmp_path / "t.log").write_text("FallbackWarning: aten.cos.default is falling back to cpu\n")

    failure = runner.add_fallbacks("t", tmp_path, tmp_path / "t.log")

    assert failure is not None and "aten.cos.default" in failure


def test_a_missing_log_is_not_a_fallback_failure(tmp_path):
    assert runner.add_fallbacks("t", tmp_path, tmp_path / "absent.log") is None
    assert not (tmp_path / "t.json").exists()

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

"""Pin down the Spyre testing plugin's stale-override guard.

The plugin rewrites an upstream test's `parametrize` marker in place when an
upstream_tests.yaml `params.override` matches it. If upstream renames or
restructures that parametrize, the override matches nothing, and collection
must fail loudly instead of silently running the wrong cases:
`pytest_generate_tests` raises `pytest.UsageError`. Nothing pinned that
`for...else` down, so a refactor dropping it would fail quietly.
"""

import pytest
import spyre_testing_plugin.pytest_plugin as plugin
from spyre_testing_plugin.models import (
    AllowEntry,
    FileConfig,
    ParamOverride,
    UpstreamTestConfig,
)


def _fake_metafunc(tmp_path, monkeypatch, own_markers):
    repo = tmp_path / "repo"

    allow = AllowEntry(
        test="test_distributed",
        mode="mandatory_pass",
        param_overrides=(
            ParamOverride(
                param_name="model,num_fused",
                values=(("meta-llama/Llama-3.2-1B-Instruct", None),),
            ),
        ),
    )
    fake_config = UpstreamTestConfig(
        files=(
            FileConfig(rel_path="tests/models/transformers/test_backend.py", allow_list=(allow,)),
        )
    )
    monkeypatch.setattr(plugin, "_UPSTREAM_CONFIG", fake_config)

    class FakeDefinition:
        fspath = repo / "tests" / "models" / "transformers" / "test_backend.py"
        originalname = "test_distributed"
        name = "test_distributed"

        def __init__(self, own_markers):
            self.own_markers = own_markers

    class FakeConfig:
        _upstream_tests_base = str(repo / "tests")

    metafunc = type("FakeMetafunc", (), {})()
    metafunc.config = FakeConfig()
    metafunc.definition = FakeDefinition(list(own_markers))
    metafunc.fixturenames = ["model", "num_fused"]
    return metafunc


def test_override_with_no_parametrize_marker_raises_usage_error(tmp_path, monkeypatch):
    metafunc = _fake_metafunc(
        tmp_path, monkeypatch, [pytest.mark.parametrize("dtype", ["float16"]).mark]
    )

    with pytest.raises(pytest.UsageError, match="matches no parametrize"):
        plugin.pytest_generate_tests(metafunc)


def test_override_against_upstream_s_new_signature_raises_usage_error(tmp_path, monkeypatch):
    # Upstream restructured the marker (0.35 added parameters), so the YAML
    # key matches no parametrize even though every overridden fixture exists.
    marker = pytest.mark.parametrize("model,model_impl,num_fused,trust_remote_code", []).mark
    metafunc = _fake_metafunc(tmp_path, monkeypatch, [marker])

    with pytest.raises(pytest.UsageError, match="matches no parametrize"):
        plugin.pytest_generate_tests(metafunc)

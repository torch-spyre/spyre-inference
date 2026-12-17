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

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rebalance_test_shards as rts  # noqa: E402

# Mirrors the Makefile as of #2092: smoke-unit writes its marker expression as a
# variable reference; the other suites write a literal.
_FIXTURE = """\
SMOKE_UNIT_EXPR := unit_smoke and not (distributed or upstream)

SMOKE_SHARDS ?= 11
SMOKE_UNIT_SHARDS ?= 3

test-smoke-shard:
\t$(MAKE) run-one MARK_OVERRIDE='not (upstream or model_quality)' \\
\t  PYTEST_ARGS='$(PYTEST_ARGS)'

test-smoke-unit-shard:
\t$(MAKE) run-one MARK_OVERRIDE='$(SMOKE_UNIT_EXPR)' \\
\t  PYTEST_ARGS='$(PYTEST_ARGS) --ignore=tests/e2e --smoke-unit-shards=3'
"""

_OTHER_SUITES = "\n".join(
    [
        "E2E_SMOKE_SHARDS ?= 4",
        "E2E_SMOKE_DIST_SHARDS ?= 1",
        "ATTN_SHARDS ?= 8",
        "UPSTREAM_SHARDS ?= 5",
        "DIST_SHARDS ?= 3",
        "PROBE_SHARDS ?= 1",
        "QUALITY_SHARDS ?= 5",
        "",
        "test-e2e-smoke-shard:",
        "\t$(MAKE) run-one MARK_OVERRIDE='e2e_smoke' \\",
        "test-e2e-smoke-dist-shard:",
        "\t$(MAKE) run-one MARK_OVERRIDE='e2e_smoke and distributed' \\",
        "test-attention-shard:",
        "\t$(MAKE) run-one MARK_OVERRIDE='attention' \\",
        "test-upstream-shard:",
        "\t$(MAKE) run-one MARK_OVERRIDE='upstream' \\",
        "test-distributed-shard:",
        "\t$(MAKE) run-one MARK_OVERRIDE='distributed' \\",
        "test-probes-shard:",
        "\t$(MAKE) run-one MARK_OVERRIDE='probe' \\",
        "test-quality-shard:",
        "\t$(MAKE) run-one MARK_OVERRIDE='model_quality' \\",
    ]
)


def test_resolves_single_make_variable_reference():
    expr = rts._resolve_expr(_FIXTURE, "$(SMOKE_UNIT_EXPR)")
    assert expr == "unit_smoke and not (distributed or upstream)"


def test_literal_expression_is_left_alone():
    literal = "not (upstream or model_quality)"
    assert rts._resolve_expr(_FIXTURE, literal) == literal


def test_undefined_variable_reference_is_an_error():
    with pytest.raises(SystemExit):
        rts._resolve_expr(_FIXTURE, "$(NO_SUCH_VAR)")


def test_expression_with_embedded_reference_is_not_expanded():
    # Only a capture that is exactly one $(VAR) token is resolved; anything more
    # complicated is passed through verbatim so a wrong expansion can't sneak in.
    expr = "unit_smoke and not $(SMOKE_UNIT_EXPR)"
    assert rts._resolve_expr(_FIXTURE, expr) == expr


def test_parse_makefile_resolves_smoke_unit_expr_end_to_end():
    parsed = rts.parse_makefile(_FIXTURE + "\n" + _OTHER_SUITES)
    assert parsed["smoke-unit"]["expr"] == "unit_smoke and not (distributed or upstream)"
    assert parsed["smoke"]["expr"] == "not (upstream or model_quality)"


def test_repo_makefile_smoke_unit_expr_resolves():
    parsed = rts.parse_makefile()
    assert parsed["smoke-unit"]["expr"] == (
        "unit_smoke and not (distributed or distributed_tp4 or upstream or probe or model_quality)"
    )
    assert "$(" not in parsed["smoke-unit"]["expr"]

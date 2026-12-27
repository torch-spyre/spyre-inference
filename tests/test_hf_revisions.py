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

"""CPU-only checks that the CI cache config is the one place a test model is pinned."""

import ast
import json
import re
from pathlib import Path

import pytest
import yaml
from spyre_testing_plugin.hf_revisions import CACHE_CONFIG, hf_revision, unpinned_models

_REFS = sorted((Path(__file__).parent / "data").glob("*_refs.json"))
_GSM8K = sorted(
    (Path(__file__).parent / "plugin/spyre_testing_plugin/gsm8k_configs").glob("*.yaml")
)


def test_every_cached_model_is_pinned():
    raw = yaml.safe_load(CACHE_CONFIG.read_text())
    entries = (raw.get("gated_models") or []) + (raw.get("public_models") or [])
    unpinned = [
        e
        for e in entries
        if not (isinstance(e, dict) and re.fullmatch(r"[0-9a-f]{40}", e.get("revision") or ""))
    ]
    assert not unpinned, f"entries in {CACHE_CONFIG.name} without a 40-hex revision: {unpinned}"


@pytest.mark.parametrize("refs_file", _REFS, ids=[p.name for p in _REFS])
def test_refs_were_generated_at_the_pinned_revision(refs_file: Path):
    refs = json.loads(refs_file.read_text())
    stale = {
        model: ref["revision"]
        for model, ref in refs.items()
        if ref["revision"] != hf_revision(model)
    }
    assert not stale, f"regenerate {refs_file.name}: recorded at another revision: {stale}"


def test_lookup_is_case_insensitive_and_names_the_config():
    assert hf_revision("QWRT/swedish0.1m") == hf_revision("qwrt/Swedish0.1M")
    with pytest.raises(KeyError, match=CACHE_CONFIG.name):
        hf_revision("no-such/model")


@pytest.mark.parametrize("config", _GSM8K, ids=[p.name for p in _GSM8K])
def test_gsm8k_models_are_pinned(config: Path):
    # The upstream gate serves `model_name` with no revision; the prefetch's refs/main
    # makes that resolve to the pin, so the model must have one.
    hf_revision(yaml.safe_load(config.read_text())["model_name"])


def test_unpinned_models_flags_only_unpinned_hub_ids(tmp_path: Path):
    assert unpinned_models({"model": "no-such/model", "dtype": "half"}) == ["no-such/model"]
    assert unpinned_models({"model_id": "facebook/opt-125m"}) == []
    assert unpinned_models({"model_name": str(tmp_path)}) == []


def test_e2e_engines_pass_a_revision():
    # A local checkpoint (`model=str(path)`) has no Hub revision to pin.
    missing = []
    for path in sorted((Path(__file__).parent / "e2e").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            func = getattr(node, "func", None)
            if getattr(func, "id", getattr(func, "attr", None)) != "LLM":
                continue
            kwargs = {k.arg: k.value for k in node.keywords}
            model = kwargs.get("model", node.args[0] if node.args else None)
            local = isinstance(model, ast.Call) and getattr(model.func, "id", None) == "str"
            if "revision" not in kwargs and None not in kwargs and not local:
                missing.append(f"{path.name}:{node.lineno}")
    assert not missing, f"LLM(...) without revision=hf_revision(model): {missing}"

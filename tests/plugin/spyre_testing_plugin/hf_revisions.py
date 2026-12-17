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

"""HF model revisions, read from the CI cache config: the one place a test model is pinned.

CI runs offline against snapshots prefetched at these revisions, so a load without one
cannot resolve there, and anywhere online it would follow a moving `main`.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import yaml

_REL_PATH = Path(".github", "cache_config", "hf_models_and_datasets.yaml")


def _find_cache_config() -> Path:
    # A prebaked image's plugin is not installed from this checkout, so look from the
    # working directory before falling back to the plugin's own location.
    if env := os.getenv("CACHE_CONFIG_FILE_PATH"):
        return Path(env).resolve()
    cwd = Path.cwd().resolve()
    for root in (cwd, *cwd.parents, Path(__file__).resolve().parents[3]):
        if (root / _REL_PATH).is_file():
            return root / _REL_PATH
    raise FileNotFoundError(f"{_REL_PATH} not found above {cwd}; set CACHE_CONFIG_FILE_PATH")


CACHE_CONFIG = _find_cache_config()


@functools.cache
def pinned_revisions() -> dict[str, str]:
    """Lower-cased repo id -> revision, for every pinned model entry."""
    raw = yaml.safe_load(CACHE_CONFIG.read_text()) or {}
    entries = (raw.get("gated_models") or []) + (raw.get("public_models") or [])
    return {
        e["repo"].lower(): e["revision"]
        for e in entries
        if isinstance(e, dict) and e.get("revision")
    }


def hf_revision(model: str) -> str:
    try:
        return pinned_revisions()[model.lower()]
    except KeyError:
        raise KeyError(f"{model} has no pinned revision in {CACHE_CONFIG}") from None


_MODEL_PARAMS = ("model", "model_id", "model_name")


def unpinned_models(params: dict) -> list[str]:
    """Hub ids among a test's model parameters that the cache config does not pin."""
    pins = pinned_revisions()
    return [
        v
        for k in _MODEL_PARAMS
        if isinstance(v := params.get(k), str)
        and v.count("/") == 1
        and not os.path.exists(v)
        and v.lower() not in pins
    ]

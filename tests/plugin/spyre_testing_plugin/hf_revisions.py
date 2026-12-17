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
from pathlib import Path

import yaml

CACHE_CONFIG = (
    Path(__file__).resolve().parents[3] / ".github" / "cache_config" / "hf_models_and_datasets.yaml"
)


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

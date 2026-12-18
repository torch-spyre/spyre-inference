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

"""The lazy SPYRE_* registry and its cache."""

import pytest

from spyre_inference import envs


def test_clear_env_cache_drops_a_materialised_attribute(monkeypatch):
    """monkeypatch restores a real attribute over the lazy one; clearing must drop it."""
    monkeypatch.setattr(envs, "SPYRE_VISION_BLOCKS_PER_STEP", None, raising=False)
    envs.clear_env_cache()
    assert "SPYRE_VISION_BLOCKS_PER_STEP" not in envs.__dict__
    monkeypatch.setenv("SPYRE_VISION_BLOCKS_PER_STEP", "0")
    assert envs.SPYRE_VISION_BLOCKS_PER_STEP == 0

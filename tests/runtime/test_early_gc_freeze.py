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

import gc

import pytest

from spyre_inference import envs, gc_freeze


@pytest.fixture(autouse=True)
def _restore_gc():
    yield
    gc.unfreeze()


def test_off_by_default_freezes_nothing(monkeypatch):
    monkeypatch.setattr(envs, "SPYRE_EARLY_GC_FREEZE", False)
    gc.unfreeze()
    gc_freeze.freeze_early("test")
    assert gc.get_freeze_count() == 0


def test_freeze_early_keeps_live_objects_out_of_later_collections(monkeypatch):
    monkeypatch.setattr(envs, "SPYRE_EARLY_GC_FREEZE", True)
    gc.unfreeze()
    live = [[] for _ in range(1000)]
    gc_freeze.freeze_early("test")
    assert gc.get_freeze_count() >= len(live)


def test_unfreeze_before_final_freeze_gives_the_heap_back(monkeypatch):
    monkeypatch.setattr(envs, "SPYRE_EARLY_GC_FREEZE", True)
    gc_freeze.freeze_early("test")
    gc_freeze.unfreeze_before_final_freeze()
    assert gc.get_freeze_count() == 0

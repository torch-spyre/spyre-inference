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

"""manage_cache.py points each cached repo's refs/main at its pin (loaded by path, as in
test_manage_cache_https.py)."""

from __future__ import annotations

import importlib.util
import pathlib

_MC_PATH = pathlib.Path(__file__).resolve().parent.parent / "cache_config" / "manage_cache.py"
_spec = importlib.util.spec_from_file_location("manage_cache", _MC_PATH)
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)

_PIN = "c1899de289a04d12100db370d81485cdf75e47ca"


def _snapshot(tmp_path: pathlib.Path) -> pathlib.Path:
    snapshot = tmp_path / "models--org--name" / "snapshots" / _PIN
    snapshot.mkdir(parents=True)
    return snapshot


def test_writes_refs_main_when_missing(tmp_path):
    snapshot = _snapshot(tmp_path)
    mc._point_main_at_pin(str(snapshot), _PIN)
    assert (tmp_path / "models--org--name" / "refs" / "main").read_text() == _PIN


def test_replaces_a_stale_refs_main(tmp_path):
    snapshot = _snapshot(tmp_path)
    ref = tmp_path / "models--org--name" / "refs" / "main"
    ref.parent.mkdir()
    ref.write_text("0" * 40)
    mc._point_main_at_pin(str(snapshot), _PIN)
    assert ref.read_text() == _PIN
    assert [p.name for p in ref.parent.iterdir()] == ["main"]


def test_unpinned_entry_leaves_refs_alone(tmp_path):
    snapshot = _snapshot(tmp_path)
    mc._point_main_at_pin(str(snapshot), None)
    assert not (tmp_path / "models--org--name" / "refs").exists()

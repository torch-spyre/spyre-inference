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

import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import nfs_rpm_cache as nrc  # noqa: E402


def _rpms(path, *names):
    path.mkdir(parents=True, exist_ok=True)
    for name in names:
        (path / f"{name}-1.0-1.x86_64.rpm").write_bytes(name.encode())
    return path


def test_publish_then_lookup(tmp_path):
    src = _rpms(tmp_path / "src", "ibm-flex", "ibm-senlib")
    root = tmp_path / "nfs"
    assert nrc.lookup(root, "k1") is None
    assert nrc.publish(src, root, "k1")
    published = nrc.lookup(root, "k1")
    assert sorted(p.name for p in published.iterdir()) == sorted(p.name for p in src.iterdir())
    assert not [p for p in root.iterdir() if p.name.startswith(".")]


def test_first_writer_wins(tmp_path):
    root = tmp_path / "nfs"
    assert nrc.publish(_rpms(tmp_path / "a", "first"), root, "k1")
    assert not nrc.publish(_rpms(tmp_path / "b", "second"), root, "k1")
    assert [p.name for p in (root / "k1").iterdir()] == ["first-1.0-1.x86_64.rpm"]


def test_concurrent_publish_keeps_existing(tmp_path, monkeypatch):
    root = tmp_path / "nfs"
    src = _rpms(tmp_path / "src", "mine")
    real_rename = os.rename

    def racing_rename(a, b):
        _rpms(pathlib.Path(b), "theirs")
        real_rename(a, b)

    monkeypatch.setattr(nrc.os, "rename", racing_rename)
    assert not nrc.publish(src, root, "k1")
    assert [p.name for p in (root / "k1").iterdir()] == ["theirs-1.0-1.x86_64.rpm"]
    assert [p.name for p in root.iterdir()] == ["k1"]


def test_empty_source_is_refused(tmp_path):
    (tmp_path / "src").mkdir()
    with pytest.raises(ValueError):
        nrc.publish(tmp_path / "src", tmp_path / "nfs", "k1")
    assert (
        nrc.main(
            [
                "publish",
                "--root",
                str(tmp_path / "nfs"),
                "--key",
                "k1",
                "--src",
                str(tmp_path / "src"),
            ]
        )
        == 0
    )
    assert nrc.lookup(tmp_path / "nfs", "k1") is None


def test_gc_failure_is_not_a_publish_failure(tmp_path, monkeypatch, capsys):
    def racing_gc(*_, **__):
        raise FileNotFoundError("another job removed it")

    monkeypatch.setattr(nrc, "_gc", racing_gc)
    assert nrc.publish(_rpms(tmp_path / "src", "pkg"), tmp_path / "nfs", "k1")
    assert nrc.lookup(tmp_path / "nfs", "k1")
    assert "GC failed" in capsys.readouterr().out


def test_gc_sweeps_stale_staging_dirs(tmp_path):
    root = tmp_path / "nfs"
    stale = _rpms(root / ".k0.old", "pkg")
    live = _rpms(root / ".k1.new", "pkg")
    os.utime(stale, (1, 1))
    nrc._gc(root, keep=20, protect="k2")
    assert not stale.exists()
    assert live.exists()


def test_gc_keeps_newest_and_current(tmp_path):
    root = tmp_path / "nfs"
    src = _rpms(tmp_path / "src", "pkg")
    for i in range(4):
        nrc.publish(src, root, f"k{i}", keep=10)
        os.utime(root / f"k{i}", (1000 + i, 1000 + i))
    # The current key has the oldest mtime but must survive its own GC.
    nrc.publish(src, root, "cur", keep=10)
    os.utime(root / "cur", (1, 1))
    nrc._gc(root, keep=2, protect="cur")
    assert sorted(p.name for p in root.iterdir()) == ["cur", "k2", "k3"]


def _lock(path, entries, bundle="b", version="2"):
    bundle_json = '"%s"' % bundle
    lines = [f"version = {version}", "[bundle]", f"id = {bundle_json}", "", "[packages]"]
    for name, sha1 in entries.items():
        digest_field = f', sha1 = "{sha1}"' if sha1 is not None else ""
        lines.append(f'{name} = {{ version = "2.1.0-0.main.1+45.a520f3a_250"{digest_field} }}')
    path.write_text("\n".join(lines) + "\n")
    return path


def _sha1(name):
    import hashlib
    return hashlib.sha1(name.encode()).hexdigest()


def _write_rpms(path, *names):
    path.mkdir(parents=True, exist_ok=True)
    for name in names:
        (path / f"{name}-1.0-1.x86_64.rpm").write_bytes(name.encode())
    return path


def _digested_lock(tmp_path, *names):
    return _lock(tmp_path / "spyre-rpms.lock", {n: _sha1(n) for n in names})


def test_lock_sha1s_reads_digests(tmp_path):
    lock = _digested_lock(tmp_path, "ibm-flex", "ibm-senlib")
    assert nrc.lock_sha1s(lock) == {n: _sha1(n) for n in ("ibm-flex", "ibm-senlib")}


def test_lock_sha1s_absent_digests_is_empty(tmp_path):
    lock = _lock(tmp_path / "lock", {"ibm-flex": None})
    assert nrc.lock_sha1s(lock) == {}


def test_lock_sha1s_missing_file_is_empty(tmp_path):
    assert nrc.lock_sha1s(tmp_path / "nope.lock") == {}


def test_lock_sha1s_rejects_malformed_digest(tmp_path):
    lock = _lock(tmp_path / "lock", {"ibm-flex": "nothex"})
    with pytest.raises(ValueError):
        nrc.lock_sha1s(lock)


def test_verify_dir_accepts_matching_bytes(tmp_path):
    src = _write_rpms(tmp_path / "src", "ibm-flex", "ibm-senlib")
    lock = _digested_lock(tmp_path, "ibm-flex", "ibm-senlib")
    assert nrc.verify_dir(src, nrc.lock_sha1s(lock)) is None


def test_verify_dir_rejects_tampered_bytes(tmp_path):
    src = _write_rpms(tmp_path / "src", "ibm-flex")
    lock = _digested_lock(tmp_path, "ibm-flex")
    (src / "ibm-flex-1.0-1.x86_64.rpm").write_bytes(b"evil")
    assert "ibm-flex" in nrc.verify_dir(src, nrc.lock_sha1s(lock))


def test_verify_dir_rejects_missing_package(tmp_path):
    src = _write_rpms(tmp_path / "src", "ibm-flex")
    lock = _digested_lock(tmp_path, "ibm-flex", "ibm-senlib")
    reason = nrc.verify_dir(src, nrc.lock_sha1s(lock))
    assert "ibm-senlib" in reason


def test_verify_dir_rejects_duplicate_builds(tmp_path):
    src = _write_rpms(tmp_path / "src", "ibm-flex")
    (src / "ibm-flex-2.0-1.x86_64.rpm").write_bytes(b"ibm-flex")
    lock = _digested_lock(tmp_path, "ibm-flex")
    reason = nrc.verify_dir(src, nrc.lock_sha1s(lock))
    assert "ibm-flex" in reason


def test_publish_refuses_tampered_source(tmp_path):
    src = _write_rpms(tmp_path / "src", "ibm-flex")
    (src / "ibm-flex-1.0-1.x86_64.rpm").write_bytes(b"evil")
    lock = _digested_lock(tmp_path, "ibm-flex")
    with pytest.raises(ValueError):
        nrc.publish(src, tmp_path / "nfs", "k1", lock=lock)
    assert nrc.lookup(tmp_path / "nfs", "k1", lock=lock) is None


def test_publish_then_lookup_with_digests(tmp_path):
    src = _write_rpms(tmp_path / "src", "ibm-flex")
    lock = _digested_lock(tmp_path, "ibm-flex")
    assert nrc.publish(src, tmp_path / "nfs", "k1", lock=lock)
    assert nrc.lookup(tmp_path / "nfs", "k1", lock=lock) is not None


def test_lookup_ignores_tampered_nfs_dir(tmp_path):
    src = _write_rpms(tmp_path / "src", "ibm-flex")
    nrc.publish(src, tmp_path / "nfs", "k1")
    (tmp_path / "nfs" / "k1" / "ibm-flex-1.0-1.x86_64.rpm").write_bytes(b"evil")
    lock = _digested_lock(tmp_path, "ibm-flex")
    assert nrc.lookup(tmp_path / "nfs", "k1", lock=lock) is None


def test_publish_without_digests_still_works(tmp_path):
    src = _write_rpms(tmp_path / "src", "ibm-flex")
    lock = _lock(tmp_path / "lock", {"ibm-flex": None})
    assert nrc.publish(src, tmp_path / "nfs", "k1", lock=lock)
    assert nrc.lookup(tmp_path / "nfs", "k1", lock=lock) is not None


def test_verify_subcommand_rejects_tampered_dir(tmp_path, capsys):
    src = _write_rpms(tmp_path / "src", "ibm-flex")
    (src / "ibm-flex-1.0-1.x86_64.rpm").write_bytes(b"evil")
    lock = _digested_lock(tmp_path, "ibm-flex")
    assert nrc.main(["verify", "--dir", str(src), "--lock", str(lock)]) == 1


def test_verify_subcommand_accepts_matching_dir(tmp_path):
    src = _write_rpms(tmp_path / "src", "ibm-flex")
    lock = _digested_lock(tmp_path, "ibm-flex")
    assert nrc.main(["verify", "--dir", str(src), "--lock", str(lock)]) == 0


def test_lookup_subcommand_ignores_tampered_nfs(tmp_path, capsys):
    src = _write_rpms(tmp_path / "src", "ibm-flex")
    nrc.publish(src, tmp_path / "nfs", "k1")
    (tmp_path / "nfs" / "k1" / "ibm-flex-1.0-1.x86_64.rpm").write_bytes(b"evil")
    lock = _digested_lock(tmp_path, "ibm-flex")
    rc = nrc.main(["lookup", "--root", str(tmp_path / "nfs"), "--key", "k1", "--lock", str(lock)])
    assert rc == 0
    out = capsys.readouterr().out
    printed = [ln for ln in out.splitlines() if not ln.startswith("::warning::")]
    assert str(tmp_path / "nfs" / "k1") not in printed
    assert "::warning::" in out

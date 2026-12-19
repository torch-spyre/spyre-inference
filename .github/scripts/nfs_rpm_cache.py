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

"""Pull-through cache of the locked Spyre RPMs on the shared NFS mount.

One directory per spyre-rpms.lock hash, <root>/<key>/*.rpm. Readers take the
directory's existence as completeness, so publish stages a sibling and renames
it into place; the first writer wins. Best-effort: a failed publish only warns,
and the job goes on with the RPMs it already has.

When the lock pins an ``actual_sha1`` per ``[packages]`` entry (a lock
regenerated with scripts/lock_spyre_rpms.py after #1522), publish refuses to
ship a directory whose bytes do not match, and lookup / verify refuse to treat
such a directory as usable, so a tampered or truncated RPM never reaches
cpio. A lock that pins no sha1 (one written before digests existed) is read as
before: a warning is printed and the RPMs are used as-is.
"""

import argparse
import hashlib
import os
import re
import shutil
import sys
import tempfile
import time
import tomllib
from pathlib import Path

KEEP = 40
STAGING_TTL_S = 6 * 3600
DEFAULT_LOCK = "spyre-rpms.lock"
_SHA1_RE = re.compile(r"\A[0-9a-f]{40}\Z")


def lock_sha1s(lock_path):
    """{name: sha1} for every [packages] entry that pins one.

    Raises ValueError when the lock cannot be parsed or a pinned digest is
    malformed: a lock we cannot read is not a lock we may skip verification
    against. A missing file or a lock with no sha1 entries yields {} (a
    pre-digest lock), which callers treat as "nothing to verify against".
    """
    if not lock_path:
        return {}
    path = Path(lock_path)
    if not path.exists():
        print(f"::warning::lock {lock_path} not found; RPM digests not verified")
        return {}
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ValueError(f"could not parse {lock_path}: {e}") from e
    out = {}
    for name, spec in (data.get("packages") or {}).items():
        if not isinstance(spec, dict):
            raise ValueError(f"{lock_path}: [packages] entry for {name!r} is not a table")
        sha1 = spec.get("sha1")
        if sha1 is None:
            continue
        if not isinstance(sha1, str) or not _SHA1_RE.match(sha1):
            raise ValueError(f"{lock_path}: {name}: sha1 is not 40 lowercase hex digits")
        out[name] = sha1
    return out


def _sha1_of(path):
    digest = hashlib.sha1()  # noqa: S324 - Artifactory actual_sha1 is sha1, not a security choice we make
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dir(path, sha1s, arch="x86_64"):
    """None when `path` holds a verified RPM per digested lock entry, else a reason."""
    path = Path(path)
    if not path.is_dir():
        return f"{path} is not a directory"
    if not sha1s:
        print(f"::warning::{path}: the lock pins no sha1; RPMs not verified")
        return None
    problems = []
    for name, expected in sorted(sha1s.items()):
        pattern = rf"{re.escape(name)}-[0-9].*\.{re.escape(arch)}\.rpm\Z"
        matches = sorted(p for p in path.iterdir() if re.match(pattern, p.name))
        if not matches:
            problems.append(f"{name}: no {name}-[0-9]*.{arch}.rpm in {path}")
            continue
        if len(matches) > 1:
            problems.append(f"{name}: {len(matches)} builds in {path}: {[m.name for m in matches]}")
            continue
        actual = _sha1_of(matches[0])
        if actual != expected:
            problems.append(f"{name}: sha1 {actual} != pinned {expected} ({matches[0].name})")
    return "; ".join(problems) if problems else None


def lookup(root, key, lock=None, arch="x86_64"):
    path = Path(root) / key
    if not path.is_dir():
        return None
    sha1s = lock_sha1s(lock) if lock else {}
    reason = verify_dir(path, sha1s, arch)
    if reason:
        print(f"::warning::ignoring {path}: {reason}")
        return None
    return path


def _gc(root, keep, protect):
    dirs = []
    for d in root.iterdir():
        if not d.is_dir():
            continue
        if not d.name.startswith("."):
            dirs.append(d)
        # A staging dir left by a killed publisher; a live one is minutes old.
        elif time.time() - d.stat().st_mtime > STAGING_TTL_S:
            shutil.rmtree(d, ignore_errors=True)
    dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    for d in dirs[keep:]:
        if d.name != protect:
            shutil.rmtree(d, ignore_errors=True)


def publish(src, root, key, keep=KEEP, lock=None, arch="x86_64"):
    root = Path(root)
    rpms = sorted(Path(src).glob("*.rpm"))
    if not rpms:
        raise ValueError(f"no RPMs in {src}")
    if lock:
        reason = verify_dir(src, lock_sha1s(lock), arch)
        if reason:
            raise ValueError(f"refusing to publish unverified RPMs: {reason}")
    if lookup(root, key, lock=lock, arch=arch):
        return False
    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=root))
    try:
        for rpm in rpms:
            shutil.copy2(rpm, tmp / rpm.name)
        tmp.chmod(0o755)
        try:
            os.rename(tmp, root / key)
        except OSError:
            if not lookup(root, key, lock=lock, arch=arch):
                raise
            return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    try:
        _gc(root, keep, protect=key)
    except OSError as e:
        print(f"::warning::Published RPMs to NFS, but GC failed: {e}")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_verify_args(p):
        p.add_argument("--lock", default=DEFAULT_LOCK,
                       help="spyre-rpms.lock whose [packages] sha1 pins are enforced "
                            "(default: %(default)s; a lock pinning no sha1 verifies nothing)")
        p.add_argument("--arch", default="x86_64")

    p = sub.add_parser("lookup", help="print the key's directory, if published and verified")
    p.add_argument("--root", required=True)
    p.add_argument("--key", required=True)
    add_verify_args(p)

    p = sub.add_parser("publish", help="copy a directory of RPMs to the key")
    p.add_argument("--root", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--keep", type=int, default=KEEP)
    add_verify_args(p)

    p = sub.add_parser("verify", help="exit nonzero unless DIR holds verified RPMs per the lock")
    p.add_argument("--dir", required=True)
    add_verify_args(p)

    args = parser.parse_args(argv)

    try:
        if args.cmd == "lookup":
            path = lookup(args.root, args.key, lock=args.lock, arch=args.arch)
            if path:
                print(path)
            return 0
        if args.cmd == "verify":
            reason = verify_dir(args.dir, lock_sha1s(args.lock), args.arch)
            if reason:
                print(f"::error::{args.dir}: {reason}")
                return 1
            return 0
        if publish(args.src, args.root, args.key, args.keep,
                   lock=args.lock, arch=args.arch):
            print(f"Published RPMs to {Path(args.root) / args.key}")
        else:
            print(f"{args.key} is already on NFS; keeping that copy")
        return 0
    except (OSError, ValueError) as e:
        if args.cmd == "verify":
            print(f"::error::{args.dir}: {e}")
            return 1
        print(f"::warning::{e}")
        return 0


if __name__ == "__main__":
    sys.exit(main())

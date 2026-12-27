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
"""

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

KEEP = 40
STAGING_TTL_S = 6 * 3600


def lookup(root, key):
    path = Path(root) / key
    return path if path.is_dir() else None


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


def publish(src, root, key, keep=KEEP):
    root = Path(root)
    rpms = sorted(Path(src).glob("*.rpm"))
    if not rpms:
        raise ValueError(f"no RPMs in {src}")
    if lookup(root, key):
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
            if not lookup(root, key):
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
    p = sub.add_parser("lookup", help="print the key's directory, if published")
    p.add_argument("--root", required=True)
    p.add_argument("--key", required=True)
    p = sub.add_parser("publish", help="copy a directory of RPMs to the key")
    p.add_argument("--root", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--keep", type=int, default=KEEP)
    args = parser.parse_args(argv)

    if args.cmd == "lookup":
        path = lookup(args.root, args.key)
        if path:
            print(path)
        return 0
    try:
        if publish(args.src, args.root, args.key, args.keep):
            print(f"Published RPMs to {Path(args.root) / args.key}")
        else:
            print(f"{args.key} is already on NFS; keeping that copy")
    except (OSError, ValueError) as e:
        print(f"::warning::Could not publish RPMs to NFS: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

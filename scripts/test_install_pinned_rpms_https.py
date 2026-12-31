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

"""Credential-transport hardening for install-pinned-rpms.sh.

The Artifactory bearer token must never leave on anything but https: a
non-https ARTIFACTORY_BASE_URL is refused before the token is sent, and the
curl invocation pins every redirect hop to https so a server-returned
redirect to http:// cannot carry the Authorization header in cleartext.
Not run by CI (like scripts/test_lock_spyre_rpms.py); run with:

uv run --no-project --with pytest pytest -o addopts="" scripts/test_install_pinned_rpms_https.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import textwrap

SCRIPT = pathlib.Path(__file__).resolve().parent / "install-pinned-rpms.sh"


def _run(env_extra: dict[str, str], tmp_path: pathlib.Path) -> subprocess.CompletedProcess:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "ARTIFACTORY_TOKEN": "s3cr3t",
        **env_extra,
    }
    return subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--prefix",
            str(tmp_path / "prefix"),
            "--cache",
            str(tmp_path / "cache"),
        ],
        env=env,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )


def test_refuses_non_https_base_url(tmp_path):
    # If the resolver is reached at all it also refuses a non-https base, so
    # stub it out to prove this script's own guard fires first. A stub
    # resolver that exits 0 without printing would otherwise mask it.
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "python3").write_text("#!/usr/bin/env bash\nexit 0\n")
    (stub / "python3").chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{stub}:{os.environ['PATH']}"
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--prefix",
            str(tmp_path / "prefix"),
            "--cache",
            str(tmp_path / "cache"),
        ],
        env={
            "PATH": env["PATH"],
            "HOME": str(tmp_path),
            "ARTIFACTORY_TOKEN": "s3cr3t",
            "ARTIFACTORY_BASE_URL": "http://artifactory.example",
            "ARTIFACTORY_RPM_PATH": "repo",
        },
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode != 0
    assert "https" in result.stderr


def test_curl_argv_pins_https_and_hides_token(tmp_path, monkeypatch):
    """A stub curl records its argv; the proto pins must be present and the token absent.

    The stub fails immediately, so the loop's first invocation exits before any
    network traffic. The resolver is stubbed too, via a stub python3 ahead of
    PATH that answers `resolve` with one fake package.
    """
    stub = tmp_path / "bin"
    stub.mkdir()
    argv_file = tmp_path / "argv"
    (stub / "curl").write_text(
        textwrap.dedent(
            f"""
            #!/usr/bin/env bash
            printf '%s\\n' "$@" > {argv_file}
            exit 1
            """
        )
    )
    (stub / "curl").chmod(0o755)
    (stub / "python3").write_text(
        textwrap.dedent(
            """
            #!/usr/bin/env bash
            if [[ "$*" == *" resolve "* ]]; then
                printf 'some/relpath.rpm\\n'
                exit 0
            fi
            exec /usr/bin/python3 "$@"
            """
        )
    )
    (stub / "python3").chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub}:{os.environ['PATH']}")

    result = _run(
        {
            "ARTIFACTORY_BASE_URL": "https://artifactory.example",
            "ARTIFACTORY_RPM_PATH": "repo",
        },
        tmp_path,
    )
    assert result.returncode != 0
    argv = (tmp_path / "argv").read_text().splitlines()
    assert "--proto" in argv and argv[argv.index("--proto") + 1] == "=https"
    assert "--proto-redir" in argv
    assert argv[argv.index("--proto-redir") + 1] == "=https"
    assert "s3cr3t" not in argv

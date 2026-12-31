#!/usr/bin/env bash
# Install the RPMs pinned in spyre-rpms.lock into user space, mirroring the
# spyre-rpm-install action for a dev pod whose image-baked /opt/ibm/spyre
# differs from the locked set.
#
#   bash scripts/install-pinned-rpms.sh
#   source ~/spyre-libs/env.sh
#
# Needs no root and leaves /opt/ibm/spyre alone: payloads are unpacked with
# rpm2cpio, their hardcoded /opt/ibm/spyre paths are relocated to a /tmp alias,
# and SENTIENT_BASE_INSTALL_DIR points at them, so a shell that has not sourced
# env.sh still sees the system libraries.
set -euo pipefail

usage() {
    cat <<EOF
Usage: $0 [options]

  -l, --lock FILE     lock file to install (default: spyre-rpms.lock at repo root)
  -p, --prefix DIR    unpack destination (default: \$SPYRE_LIBS or ~/spyre-libs)
  -c, --cache DIR     RPM download cache (default: \$RPM_CACHE_DIR or ~/.cache/spyre-rpms)
  -f, --force         re-unpack even if the destination already matches the lock
  -r, --rebuild       rebuild torch-spyre against the unpacked libraries
  -h, --help          show this message

Environment:
  ARTIFACTORY_TOKEN                            required to download (not when --prefix already matches)
  ARTIFACTORY_BASE_URL | ARTIFACTORY_URL       required
  ARTIFACTORY_RPM_PATH | ARTIFACTORY_RPM_REPO  required
  SPYRE_LIBS                                   default for --prefix
  RPM_CACHE_DIR                                default for --cache

--prefix is owned by this script and is wiped when the lock changes, so point it
at a new or previously-installed directory, never at a tree holding anything else.

To install another revision's set, extract its lock file first:

  git show origin/main:spyre-rpms.lock > /tmp/main.lock
  bash $0 --lock /tmp/main.lock
EOF
    return 0
}

# Not `git rev-parse`: --lock has to work from outside any repo.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK="${REPO_ROOT}/spyre-rpms.lock"
PREFIX="${SPYRE_LIBS:-${HOME}/spyre-libs}"
CACHE="${RPM_CACHE_DIR:-${HOME}/.cache/spyre-rpms}"
FORCE=0
REBUILD=0

needs_value() {
    local flag=$1 nargs=$2
    [[ $nargs -ge 2 ]] || { echo "$flag requires a value" >&2; usage >&2; exit 1; }
    return 0
}

# Verify a downloaded RPM against the sha1 the lock pinned. A lock written
# before digests existed carries an empty expectation: warn and continue rather
# than fail, so the installer keeps working against an old lock (regenerating it
# with scripts/lock_spyre_rpms.py restores the check).
verify_sha1() {
    local path=$1 expected=$2 label=$3
    if [[ -z "$expected" ]]; then
        echo "WARNING: ${label} has no pinned sha1 in the lock; download not verified" >&2
        echo "         regenerate spyre-rpms.lock to pin its digest" >&2
        return 0
    fi
    local actual
    actual="$(sha1sum "$path" | cut -d' ' -f1)"
    if [[ "$actual" != "$expected" ]]; then
        echo "ERROR: ${label} sha1 ${actual} does not match pinned ${expected}" >&2
        return 1
    fi
    return 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -l|--lock) needs_value "$1" $#; LOCK="$2"; shift 2 ;;
        -p|--prefix) needs_value "$1" $#; PREFIX="$2"; shift 2 ;;
        -c|--cache) needs_value "$1" $#; CACHE="$2"; shift 2 ;;
        -f|--force) FORCE=1; shift ;;
        -r|--rebuild) REBUILD=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

BASE_URL="${ARTIFACTORY_BASE_URL:-${ARTIFACTORY_URL:-}}"
RPM_PATH="${ARTIFACTORY_RPM_PATH:-${ARTIFACTORY_RPM_REPO:-}}"
: "${BASE_URL:?set ARTIFACTORY_BASE_URL or ARTIFACTORY_URL}"
: "${RPM_PATH:?set ARTIFACTORY_RPM_PATH or ARTIFACTORY_RPM_REPO}"
LOCATION="${BASE_URL%/}/artifactory/${RPM_PATH}"

# Refuse to attach the bearer token to anything but https: a fat-fingered http://
# base URL would otherwise send the token in the clear. The --proto/--proto-redir
# flags on the curl below are the second layer, covering a redirect the server
# returns at request time. Same guard as .github/scripts/download_rpms.sh and
# .github/scripts/resolve_rpms.py.
case "$LOCATION" in
    https:*) ;;
    *)
        echo "ARTIFACTORY_BASE_URL must use https, refusing to send the token: ${LOCATION}" >&2
        exit 1
        ;;
esac
RESOLVER="${REPO_ROOT}/.github/scripts/resolve_rpms.py"

ARCH="$(arch)"
[[ "$ARCH" == "arm64" ]] && ARCH="x86_64"

# Arch and location are in the key too, or switching either silently reuses the
# tree built for the other.
STAMP="${PREFIX}/.lock-sha256"
LOCK_SHA="$({ cat "$LOCK"; echo "$ARCH"; echo "$LOCATION"; } | sha256sum | cut -d' ' -f1)"

BASE_INSTALL_DIR="${PREFIX}/opt/ibm/spyre"
COMPONENTS="${BASE_INSTALL_DIR}/components.txt"

if [[ $FORCE -eq 0 && -f "$STAMP" && "$(cat "$STAMP")" == "$LOCK_SHA" && -f "$COMPONENTS" ]]; then
    echo "${PREFIX} already matches ${LOCK}; pass --force to redo"
    COUNT="$(python3 "$RESOLVER" --lock "$LOCK" names | wc -l)"
else
    # PREFIX is user-supplied and gets wiped below, so refuse anything we did not
    # stamp ourselves.
    if [[ -e "$PREFIX" && ! -f "$STAMP" && -n "$(ls -A "$PREFIX" 2>/dev/null)" ]]; then
        echo "refusing to replace ${PREFIX}: not empty and not installed by this script" >&2
        echo "remove it yourself, or pass --prefix pointing somewhere else" >&2
        exit 1
    fi

: "${ARTIFACTORY_TOKEN:?set ARTIFACTORY_TOKEN (the same secret populate-rpm-cache.yaml uses)}"

    # The lock names commits, not filenames: [overrides.<arch>] wildcards the
    # build number, so resolving needs the same Artifactory query CI uses.
    # --with-digest appends the pinned x86_64 sha1 so each download is verified.
    RESOLVED="$(python3 "$RESOLVER" --lock "$LOCK" resolve --arch "$ARCH" --with-digest)"
    [[ -n "$RESOLVED" ]] || { echo "no packages resolved from $LOCK" >&2; exit 1; }
    RPMS=()
    declare -A RPM_SHA1=()
    while IFS=$'\t' read -r relpath sha1; do
        [[ -n "$relpath" ]] || continue
        RPMS+=("$relpath")
        RPM_SHA1["$(basename "$relpath")"]="$sha1"
    done <<< "$RESOLVED"
    COUNT=${#RPMS[@]}

    mkdir -p "$CACHE"
    for relpath in "${RPMS[@]}"; do
        filename="$(basename "$relpath")"
        expected_sha1="${RPM_SHA1[$filename]}"
        if [[ -s "${CACHE}/${filename}" ]]; then
            echo "cached   ${filename}"
            # A cached file with the wrong digest is the tamper case too; drop
            # it and stop rather than unpack it.
            verify_sha1 "${CACHE}/${filename}" "$expected_sha1" "$filename" \
                || { rm -f "${CACHE}/${filename}"; exit 1; }
            continue
        fi
        echo "download ${filename}"
        # The token goes to curl on stdin as a config file (-K -), never in argv:
        # argv is world-readable through /proc/<pid>/cmdline on a shared host.
        # --proto and --proto-redir pin the initial request and every redirect hop
        # to https, so a redirect to http:// can never carry the Authorization
        # header in cleartext. Matches .github/scripts/download_rpms.sh.
        curl -fsSL \
            --proto '=https' \
            --proto-redir '=https' \
            -o "${CACHE}/${filename}.part" \
            -K - \
            "${LOCATION}/${relpath}" <<CURL_CONFIG
header = "Authorization: Bearer ${ARTIFACTORY_TOKEN}"
CURL_CONFIG
        # Verify before publishing into the cache: a mismatched or tampered
        # build must never reach the unpack step or a later cached run.
        verify_sha1 "${CACHE}/${filename}.part" "$expected_sha1" "$filename" \
            || { rm -f "${CACHE}/${filename}.part"; exit 1; }
        mv "${CACHE}/${filename}.part" "${CACHE}/${filename}"
    done

    # The image's LIB_VERSION_FILE describes /opt/ibm/spyre, so the kernel cache key
    # would ignore the lock. CACHE holds other locks' RPMs too: pass only the resolved
    # ones. Written before the wipe so a failure here leaves PREFIX untouched.
    RESOLVED_DIR="$(mktemp -d)"
    trap 'rm -rf "$RESOLVED_DIR"' EXIT
    for relpath in "${RPMS[@]}"; do
        ln -s "${CACHE}/$(basename "$relpath")" "$RESOLVED_DIR/"
    done
    python3 "${REPO_ROOT}/.github/scripts/write_components_file.py" \
        --lock "$LOCK" --rpm-dir "$RESOLVED_DIR" --arch "$ARCH" \
        --output "${RESOLVED_DIR}/components.txt"

    # Unpack into an empty tree so a previous lock's libraries cannot linger. The
    # stamp goes in first so a failed unpack can be redone; COMPONENTS marks completion.
    rm -rf "$PREFIX"
    mkdir -p "$PREFIX"
    echo "$LOCK_SHA" > "$STAMP"
    for relpath in "${RPMS[@]}"; do
        rpm2cpio "${CACHE}/$(basename "$relpath")" | (cd "$PREFIX" && cpio -idm 2>/dev/null)
    done
    [[ -d "$BASE_INSTALL_DIR" ]] || { echo "unpacked tree has no opt/ibm/spyre: $PREFIX" >&2; exit 1; }
    mv "${RESOLVED_DIR}/components.txt" "$COMPONENTS"
fi

# Idempotent, so it runs every time to also fix trees unpacked before it existed.
# The previous run's env.sh would be rewritten too, and is regenerated below anyway.
rm -f "${PREFIX}/env.sh"
RELOCATE="${REPO_ROOT}/.github/scripts/relocate_spyre_libs.py"
ALIAS="$(python3 -I "$RELOCATE" "$PREFIX")"
ALIAS_LINK="$(dirname "$ALIAS")"
ALIAS_TARGET="$(readlink "$ALIAS_LINK")"

# senlib ships its Python package in /usr/lib64, where aiu-assign-ranks.py does not
# look in a prefix install.
SENLIB_PYTHONPATH=""
for d in "${PREFIX}"/usr/lib64/python3*/site-packages; do
    if [[ -d "$d/senlib" ]]; then
        SENLIB_PYTHONPATH="export PYTHONPATH=\"$d\${PYTHONPATH:+:\$PYTHONPATH}\""
    fi
done

# Clearing _IBM_AIU_SETUP makes ibm-aiu-setup.sh re-derive PATH,
# LD_LIBRARY_PATH and the *_INSTALL_DIR vars from SENTIENT_BASE_INSTALL_DIR
# rather than keeping /opt/ibm/spyre. It reads AIU_SETUP_MULTI_AIU bare, so
# nounset has to come off around it or it aborts any `set -u` caller.
cat > "${PREFIX}/env.sh" <<EOF
# The relocated binaries reach this tree only through the alias, which /tmp may lose.
[[ -e "${ALIAS_LINK}" ]] || ln -s "${ALIAS_TARGET}" "${ALIAS_LINK}"
export SENTIENT_BASE_INSTALL_DIR="${BASE_INSTALL_DIR}"
export _IBM_AIU_SETUP=
export LIB_VERSION_FILE="${COMPONENTS}"
${SENLIB_PYTHONPATH}
_aiu_nounset="\$(shopt -po nounset || true)"
set +u
source /etc/profile.d/ibm-aiu-setup.sh
eval "\$_aiu_nounset"
unset _aiu_nounset
EOF

# A wheel built against a different RPM set aborts at import with an undefined
# ibm-* symbol. uv keys its wheel cache on the git rev alone, so only the cache
# clean forces a real recompile.
if [[ $REBUILD -eq 1 ]]; then
    echo
    echo "rebuilding torch-spyre against ${BASE_INSTALL_DIR}"
    (
        cd "$REPO_ROOT"
        # shellcheck disable=SC1090
        source "${PREFIX}/env.sh"
        export SEN_COMMON_HEADERS="${SENTIENT_BASE_INSTALL_DIR}/runtime/include"
        uv cache clean torch-spyre
        uv sync --frozen --group dev --reinstall-package torch-spyre
    )
fi

cat <<EOF

unpacked ${COUNT} package(s) into ${PREFIX}

  source ${PREFIX}/env.sh

then confirm the pinned libraries are the ones resolved:

  ldd "\$(command -v dxp_standalone)" | grep libdxp
EOF

if [[ $REBUILD -eq 0 ]]; then
    cat <<EOF

torch-spyre must be rebuilt against these libraries or it will fail at import
with an undefined flex::/senlib:: symbol. Re-run with --rebuild, or:

  source ${PREFIX}/env.sh
  export SEN_COMMON_HEADERS="\${SENTIENT_BASE_INSTALL_DIR}/runtime/include"
  uv cache clean torch-spyre
  uv sync --frozen --group dev --reinstall-package torch-spyre
EOF
fi

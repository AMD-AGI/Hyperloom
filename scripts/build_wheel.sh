#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Build the Hyperloom wheel and optionally publish it to a GitHub release.
#
# Build only (default):
#   scripts/build_wheel.sh
# Build and publish to the release matching the package version:
#   scripts/build_wheel.sh --publish
#
# Publishing uses `gh` (which reuses the host's GitHub auth) and uploads the
# built wheel as a release asset with --clobber. The Hyperloom repo is public,
# so the uploaded asset is downloadable without authentication.
#
# The build needs npm (Node 18.19 or later) to build the Inspector page the
# wheel ships; without npm it fails naming npm. A page an earlier build left in
# the tree is removed first, so the wheel never ships an older page.

set -euo pipefail

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_script_dir}/.." && pwd)"

PUBLISH=0
DRY_RUN=0
TAG=""
GH_REPO="AMD-AGI/Hyperloom"
OUT_DIR="${REPO_ROOT}/dist"

usage() {
  cat <<'EOF'
Usage: scripts/build_wheel.sh [options]

Build the Hyperloom wheel into dist/, and optionally publish it to a GitHub release.

Options:
  --publish        Upload the built wheel to a GitHub release (default: build only)
  --tag TAG        Release tag to upload to (default: v<major.minor> from the version)
  --repo OWNER/REPO GitHub repo for the release (default: AMD-AGI/Hyperloom)
  --out DIR        Output directory for the wheel (default: dist/)
  --dry-run        Print actions without building or uploading
  -h, --help       Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --publish) PUBLISH=1 ;;
    --tag) [ "$#" -ge 2 ] || { echo "ERROR: --tag requires a value" >&2; exit 2; }; shift; TAG="$1" ;;
    --repo) [ "$#" -ge 2 ] || { echo "ERROR: --repo requires a value" >&2; exit 2; }; shift; GH_REPO="$1" ;;
    --out) [ "$#" -ge 2 ] || { echo "ERROR: --out requires a value" >&2; exit 2; }; shift; OUT_DIR="$1" ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

log() { echo "[build-wheel] $*"; }
die() { echo "[build-wheel ERROR] $*" >&2; exit 1; }

# Prefer the canonical ROCm venv when present, otherwise python3 on PATH.
if [ -x "/opt/venv/bin/python" ]; then
  PYTHON="/opt/venv/bin/python"
else
  PYTHON="$(command -v python3 || true)"
fi
[ -n "${PYTHON}" ] || die "no python interpreter found (set /opt/venv or python3 on PATH)"

# Read the package version from pyproject.toml for tag derivation / logging.
VERSION="$("${PYTHON}" - "${REPO_ROOT}/pyproject.toml" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
m = re.search(r'^version\s*=\s*["\']([^"\']+)["\']', text, re.M)
print(m.group(1) if m else "")
PY
)"
[ -n "${VERSION}" ] || die "could not read version from pyproject.toml"
log "package version: ${VERSION}"

# Default release tag is v<major.minor>; pass --tag for releases whose tag
# carries a patch/pre-release suffix.
if [ -z "${TAG}" ]; then
  _major_minor="$(printf '%s' "${VERSION}" | cut -d. -f1-2)"
  TAG="v${_major_minor}"
fi

# --- Build ---
# pip builds in-tree, and setuptools re-attaches a directory excluded from
# packages.find as package data of its parent when a stale SOURCES.txt lists it.
# setup.cfg names the folder of the egg-info that holds SOURCES.txt.
# The build backend ships a page left in static/modern/ when npm fails.
STALE_ARTIFACTS=(
  "${REPO_ROOT}/build"
  "${REPO_ROOT}"/hyperloom/*.egg-info
  "${REPO_ROOT}/hyperloom/program/hyperloom/inspector/static/modern"
)
if [ "${DRY_RUN}" -eq 1 ]; then
  log "would clean: ${STALE_ARTIFACTS[*]}"
  log "would build: HYPERLOOM_REQUIRE_UI=1 ${PYTHON} -m pip wheel --no-deps --no-build-isolation -w ${OUT_DIR} ${REPO_ROOT}"
else
  log "cleaning stale build artifacts"
  rm -rf "${STALE_ARTIFACTS[@]}"
  log "building wheel into ${OUT_DIR}"
  HYPERLOOM_REQUIRE_UI=1 "${PYTHON}" -m pip wheel --no-deps --no-build-isolation -w "${OUT_DIR}" "${REPO_ROOT}"
fi

# Resolve the built wheel path for this version.
WHEEL="${OUT_DIR}/hyperloom_inference_optimizer-${VERSION}-py3-none-any.whl"
if [ "${DRY_RUN}" -eq 0 ]; then
  [ -f "${WHEEL}" ] || WHEEL="$(ls -1t "${OUT_DIR}"/hyperloom_inference_optimizer-*.whl 2>/dev/null | head -1 || true)"
  [ -n "${WHEEL}" ] && [ -f "${WHEEL}" ] || die "built wheel not found in ${OUT_DIR}"
  log "built: ${WHEEL}"
fi

# --- Verify ---
# The wheel is the only place a mis-declared or re-attached file is visible, so
# check the artifact rather than trusting the tree to have been clean.
CHECKER="${REPO_ROOT}/scripts/check_wheel_contents.py"
# The wheel carries the engine as files; installed into an empty folder, the copy must find it and start it.
INSTALL_CHECKER="${REPO_ROOT}/scripts/check_wheel_install.py"
if [ "${DRY_RUN}" -eq 1 ]; then
  log "would verify: ${PYTHON} ${CHECKER} <wheel>"
  log "would verify: ${PYTHON} ${INSTALL_CHECKER} <wheel>"
else
  "${PYTHON}" -c 'import sys, importlib; importlib.import_module("tomllib" if sys.version_info >= (3, 11) else "tomli")' 2>/dev/null \
    || die "wheel verification needs tomllib (python>=3.11) or tomli; run: ${PYTHON} -m pip install tomli"
  log "verifying wheel contents"
  "${PYTHON}" "${CHECKER}" "${WHEEL}" || die "wheel contents check failed for ${WHEEL##*/}"
  log "verifying that an installed copy finds its engine"
  # Exit code 3: the copy found its engine, and ${PYTHON} lacks a requirement of the wheel, so the engine was not
  # started. That says nothing against the wheel: the check names the requirement and the build goes on.
  _install_check=0
  "${PYTHON}" "${INSTALL_CHECKER}" "${WHEEL}" || _install_check=$?
  case "${_install_check}" in
    0) ;;
    3) log "the engine's start was not verified with ${PYTHON}; install what the wheel requires there to verify it" ;;
    *) die "installed wheel check failed for ${WHEEL##*/}" ;;
  esac
fi

# --- Publish (opt-in) ---
if [ "${PUBLISH}" -eq 0 ]; then
  log "build complete (pass --publish to upload to a GitHub release)"
  exit 0
fi

if [ "${DRY_RUN}" -eq 1 ]; then
  log "would publish: gh release upload ${TAG} ${WHEEL:-<wheel>} --clobber -R ${GH_REPO}"
  exit 0
fi

command -v gh >/dev/null 2>&1 || die "gh CLI not found; needed to publish. Install gh + 'gh auth login'."
gh auth status >/dev/null 2>&1 || die "gh is not authenticated; run 'gh auth login' (needs write access to ${GH_REPO})."
gh release view "${TAG}" -R "${GH_REPO}" >/dev/null 2>&1 \
  || die "release ${TAG} not found in ${GH_REPO}; create it first or pass --tag."

log "uploading ${WHEEL##*/} to ${GH_REPO}@${TAG} (--clobber)"
gh release upload "${TAG}" "${WHEEL}" --clobber -R "${GH_REPO}"
log "published: $(gh release view "${TAG}" -R "${GH_REPO}" --json assets \
  --jq ".assets[] | select(.name==\"${WHEEL##*/}\") | .url" 2>/dev/null || echo "${TAG}/${WHEEL##*/}")"

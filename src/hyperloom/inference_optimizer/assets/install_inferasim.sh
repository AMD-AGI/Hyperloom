#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Stage InferaSim (Infera) for the explore projection and PRELUDE's calibration. Opt-in:
#
#   REPO_ROOT=<workspace> INFERASIM_REPO=<git URL or local Infera checkout> [INFERASIM_REF=<ref>] \
#       bash install_inferasim.sh
#
# 1. Infera at INFERASIM_REF (default: main for a URL, HEAD for a checkout) is staged at its commit as
#    $HYPERLOOM_CACHE_DIR/inferasim@<sha> (default cache: $REPO_ROOT/.cache).
# 2. Origami's Python bindings, which InferaSim prices GEMMs with, are built against the image's ROCm into the
#    staged tree's .deps/python. The image may carry an older liborigami.so.1 (hipBLASLt's), which a process that
#    imports torch has already loaded and which LD_LIBRARY_PATH would pick first; so the freshly built library ships
#    beside the bindings under its own soname, found through an RPATH, and links the HIP runtime torch uses.
# 3. .env points HYPERLOOM_INFERASIM_ROOT at the staged tree and turns the projection and the calibration on.
#
# install.sh runs this when INFERASIM_REPO is set; it can also be run on its own in an installed workspace.
set -euo pipefail

log() { echo "[inferasim] $*"; }
die() { echo "[inferasim ERROR] $*" >&2; exit 1; }

REPO_ROOT="${REPO_ROOT:?REPO_ROOT names the Hyperloom workspace}"
INFERASIM_REPO="${INFERASIM_REPO:?INFERASIM_REPO names a git URL or a local Infera checkout}"
ORIGAMI_REPO="${ORIGAMI_REPO:-https://github.com/ROCm/rocm-libraries.git}"
ORIGAMI_REF="${ORIGAMI_REF:-develop}"
# A local shared/origami directory to build instead of fetching ORIGAMI_REPO.
ORIGAMI_SOURCE="${ORIGAMI_SOURCE:-}"
PYTHON="${PYTHON:-python3}"
CACHE="${HYPERLOOM_CACHE_DIR:-${REPO_ROOT}/.cache}"
DOTENV="${DOTENV:-${REPO_ROOT}/.env}"

work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT

# --- 1. Infera at its commit ---
if [ -d "$INFERASIM_REPO" ]; then
  src="$INFERASIM_REPO"
  ref="${INFERASIM_REF:-HEAD}"
else
  src="$work/infera"
  ref="${INFERASIM_REF:-main}"
  git clone --quiet --filter=blob:none --no-checkout "$INFERASIM_REPO" "$src" || die "cannot clone $INFERASIM_REPO"
fi
sha="$(git -C "$src" rev-parse --verify --quiet "${ref}^{commit}" || git -C "$src" rev-parse --verify --quiet "origin/${ref}^{commit}")" \
  || die "no commit $ref in $INFERASIM_REPO"
root="${CACHE}/inferasim@${sha}"
if [ -f "$root/.staged" ]; then
  log "Infera ${sha} already staged at ${root}"
else
  rm -rf -- "$root"
  mkdir -p "$root"
  git -C "$src" archive "$sha" | tar -x -C "$root"
  touch "$root/.staged"
  log "staged Infera ${sha} (${ref}) at ${root}"
fi

# --- 2. Origami's bindings against the image's ROCm ---
deps="$root/.deps/python"
if (cd / && PYTHONPATH="$deps" "$PYTHON" -c 'import origami') 2>/dev/null; then
  log "Origami bindings already built in ${deps}"
else
  if [ -n "$ORIGAMI_SOURCE" ]; then
    osrc="$ORIGAMI_SOURCE"
  else
    git clone --quiet --depth 1 --filter=blob:none --sparse --branch "$ORIGAMI_REF" "$ORIGAMI_REPO" "$work/rl" \
      || die "cannot fetch Origami from $ORIGAMI_REPO ($ORIGAMI_REF); set ORIGAMI_SOURCE to a shared/origami checkout"
    git -C "$work/rl" sparse-checkout set shared/origami
    osrc="$work/rl/shared/origami"
  fi
  [ -f "$osrc/python/pyproject.toml" ] || die "$osrc is not Origami's source (no python/pyproject.toml)"
  command -v patchelf >/dev/null 2>&1 || "$PYTHON" -m pip install --quiet patchelf || die "patchelf is needed"
  rm -rf -- "$root/.deps"
  mkdir -p "$deps"
  log "building Origami's bindings from ${osrc}"
  CMAKE_PREFIX_PATH="${ROCM_PATH:-/opt/rocm}" CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}" \
    "$PYTHON" -m pip install --quiet --no-deps --no-cache-dir --target "$deps" \
    --config-settings=build-dir="$work/obuild" "$osrc/python" || die "Origami's build failed"
  lib="$(find "$work/obuild" -name 'liborigami.so.*' -type f | head -n 1)"
  [ -n "$lib" ] || die "the Origami build left no liborigami"
  # The HIP runtime a torch process maps; a second HIP (and its comgr) in one process aborts LLVM's option registry.
  hip_dir="$(cd / && "$PYTHON" - <<'EOF'
import re
try:
    import torch  # noqa: F401
except Exception:
    import ctypes
    ctypes.CDLL("libamdhip64.so.7")
maps = re.findall(r"(/\S+)/libamdhip64\.so\S*", open("/proc/self/maps").read())
print(maps[0] if maps else "")
EOF
)"
  [ -n "$hip_dir" ] || die "cannot find the HIP runtime this Python loads"
  pkg="$deps/origami"
  ext="$(ls "$pkg"/origami.cpython-*.so)"
  cp -L "$lib" "$pkg/liborigami_infera.so.1"
  patchelf --set-soname liborigami_infera.so.1 "$pkg/liborigami_infera.so.1"
  patchelf --remove-rpath "$pkg/liborigami_infera.so.1"
  patchelf --force-rpath --set-rpath "$hip_dir" "$pkg/liborigami_infera.so.1"
  patchelf --replace-needed liborigami.so.1 liborigami_infera.so.1 "$ext"
  patchelf --force-rpath --set-rpath "\$ORIGIN:${hip_dir}" "$ext"
  (cd / && PYTHONPATH="$deps" "$PYTHON" -c 'import origami') || die "the built Origami bindings do not import"
  log "built Origami's bindings into ${deps} (HIP from ${hip_dir})"
fi

status=0
(cd "$root" && PYTHONPATH="$root:$deps" "$PYTHON" -m infera.projection.calibration >/dev/null) || status=$?
[ "$status" -eq 2 ] || die "infera.projection.calibration does not run from ${root} (exit ${status})"

# --- 3. .env ---
upsert() {
  local key="$1" value="$2" tmp line stripped found=0
  tmp="$(mktemp)"
  if [ -f "$DOTENV" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
      stripped="${line#"${line%%[![:space:]]*}"}"
      case "${stripped#export }" in
        "${key}="*) printf '%s=%s\n' "$key" "$value" >> "$tmp"; found=1 ;;
        *) printf '%s\n' "$line" >> "$tmp" ;;
      esac
    done < "$DOTENV"
  fi
  [ "$found" -eq 1 ] || printf '%s=%s\n' "$key" "$value" >> "$tmp"
  mv "$tmp" "$DOTENV"
  chmod 600 "$DOTENV"
}
upsert HYPERLOOM_INFERASIM_ROOT "$root"
upsert HYPERLOOM_EXPLORE_PROJECTION 1
upsert HYPERLOOM_INFERASIM_CALIBRATE 1
log "${DOTENV}: HYPERLOOM_INFERASIM_ROOT=${root}, the explore projection and PRELUDE's calibration on"

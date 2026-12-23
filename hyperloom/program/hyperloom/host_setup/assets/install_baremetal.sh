#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Install Hyperloom for bare-metal hosts (no Docker: the session runs on the host itself).
#
# Runs Hyperloom directly on a host that already provides the ROCm framework
# base (ROCm runtime + a ROCm-built torch + a serving framework). For bare-metal
# installs, the script can optionally install SGLang, vLLM or ATOM ROCm framework layers.
#
# Phase 1  base preflight  — ROCm / GPU arch / ROCm torch / serving framework
# Phase 2  framework       — optional bare-metal SGLang/vLLM/ATOM install
# Phase 3  credentials     — resolve Anthropic/DeepSeek LLM creds into .env
# Phase 4  runtime env     — persist bare-metal runtime vars into .env
#
# Scope: bare-metal base setup only. Open-source deps and the session runtime
# (io pkg, InferenceX, fa) are installed
# by install.sh, not here. It STOPS before launching.

set -euo pipefail

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=runtime_env.sh
. "${_script_dir}/runtime_env.sh"
REPO_ROOT="$(runtime_env_repo_root)"

ENV_TEMPLATE="${REPO_ROOT}/.env.template"
DOTENV="${REPO_ROOT}/.env"
# Set in main, before .env is first read or written: why another account can write .env
# (runtime_env_dotenv_not_private), why it keeps no credentials (that, or the marker install_agent_tools.sh
# write_env_file leaves), and the kernel-agent env file that keeps them instead.
DOTENV_NOT_PRIVATE=""
DOTENV_CREDENTIALS_ELSEWHERE=""
KERNEL_AGENT_ENV_FILE=""

DEFAULT_OPENAI_BASE_URL="${DEFAULT_OPENAI_BASE_URL:-https://your-openai-compatible-gateway.example.com/v1}"
OPENAI_API_KEY_PLACEHOLDER="ak-your-api-key-here"

# Phase 1 probes every serving framework Hyperloom can benchmark, not just the
# two it can install. An atom image ships neither sglang nor vllm, so gating the
# preflight on those alone made every `--framework atom` host fail setup.
FRAMEWORKS="${FRAMEWORKS:-sglang,vllm,atom}"
INSTALL_FRAMEWORK="none"
# Track whether the operator explicitly picked a framework env (via $FRAMEWORK_ENV
# or --framework-env). When unset, vLLM defaults to isolated (its wheel pins a
# torch that would clash with the host stack); others default to shared.
_FRAMEWORK_ENV_WAS_SET="${FRAMEWORK_ENV+x}"
FRAMEWORK_ENV="${FRAMEWORK_ENV:-shared}"
SGLANG_REPO="${SGLANG_REPO:-https://github.com/sgl-project/sglang.git}"
# Framework versions track docs/compatibility.rst (SGLang 1.0.0, ROCm 10 docker).
# SGLANG_REF is the v1.0.0 release commit (peeled from the tag, not the tag
# object) aligned with lmsysorg/sglang-rocm:v1.0.0-rocm10-* images. Through
# 0.5.18 the HIP extra pinned compressed-tensors to 0.15.0, which caps torch
# below 2.11 and so cannot resolve against a ROCm 10 stack at all; 0.5.19 moved
# that dependency into runtime_common unpinned, which leaves the installer's
# ROCm torch constraint as the version pip solves for.
# vLLM 0.35.0 is built from source on a ROCm 10 host. wheels.vllm.ai publishes
# 0.35.0 for ROCm 10.1 only (rocm101), so the ROCm 7.2.x wheel route has nothing to
# install and stops before any change; 0.33.0 still has a rocm72 wheel. The docker
# route uses the ROCm 10.1 vllm/vllm-openai-rocm image. AITER_REF
# can pin ROCm/aiter to a released tag; when unset, the installer selects the
# newest tag compatible with the already-installed ROCm torch/triton stack.
SGLANG_REF="${SGLANG_REF:-168f85b3a1d85935da845cef2dd7fdd777329db1}"
# The pin is a commit SHA (not the annotated tag object), so setuptools_scm and
# shallow git fetch behave predictably. Declare the point release for source installs.
SGLANG_PRETEND_VERSION="${SGLANG_PRETEND_VERSION:-1.0.0}"
_SGLANG_ROCM_PYPI_VERSION_WAS_SET="${SGLANG_ROCM_PYPI_VERSION+x}"
_AITER_REF_WAS_SET="${AITER_REF+x}"
# Left unset so the wheel target is derived from the ROCm stack that is
# actually installed; an explicitly exported value still wins.
SGLANG_ROCM_EXTRA="${SGLANG_ROCM_EXTRA:-}"
SGLANG_ROCM_PYPI_VERSION="${SGLANG_ROCM_PYPI_VERSION:-}"
AITER_REPO="${AITER_REPO:-https://github.com/ROCm/aiter.git}"
AITER_REF="${AITER_REF:-}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"
VLLM_ROCM_VARIANT="${VLLM_ROCM_VARIANT:-rocm72}"
VLLM_ROCM_INDEX="${VLLM_ROCM_INDEX:-https://wheels.vllm.ai/rocm/${VLLM_VERSION}/${VLLM_ROCM_VARIANT}}"
VLLM_INSTALL_METHOD="${VLLM_INSTALL_METHOD:-auto}"
VLLM_REPO="${VLLM_REPO:-https://github.com/vllm-project/vllm.git}"
VLLM_SOURCE_REF="${VLLM_SOURCE_REF:-4cc0dd4cb95e7cbe783e2532778520cfda95b914}"
# The source checkout is a depth-1 fetch of a commit SHA and carries no tags, so
# setuptools_scm would otherwise stamp the build 0.1.dev1 instead of the release.
VLLM_PRETEND_VERSION="${VLLM_PRETEND_VERSION:-${VLLM_VERSION}}"
# ATOM publishes no release tags. ATOM_REF is the ATOM_COMMIT build argument of
# rocm/atom-dev:v0.1.7-rc0, the only ATOM stack docs/compatibility.rst records.
ATOM_REPO="${ATOM_REPO:-https://github.com/ROCm/ATOM.git}"
ATOM_REF="${ATOM_REF:-fe1099b15ddc52e6873e1932935f722864cdeee0}"
VLLM_ROOT="${VLLM_ROOT:-/opt/hyperloom/vllm}"
# Source builds sit beside VLLM_ROOT, inside the image: a multi-branch session lays its patches over a framework
# only where the image holds it (IMAGE_SOURCE_ROOTS in hyperloom/measure/compile.py), never over the workspace cache.
SGLANG_ROOT="${SGLANG_ROOT:-/opt/hyperloom/sglang}"
AITER_ROOT="${AITER_ROOT:-/opt/hyperloom/aiter}"
ATOM_ROOT="${ATOM_ROOT:-/opt/hyperloom/atom}"
# Index publishing the TheRock ROCm SDK wheels these images are built from;
# rocm-sdk-devel is pulled from here to supply source-build headers.
ROCM_SDK_INDEX_URL="${ROCM_SDK_INDEX_URL:-https://stable.repo.amd.com/rocm/whl-next}"
_VLLM_VENV_ROOT_WAS_SET="${VLLM_VENV_ROOT+x}"
VLLM_VENV_ROOT="${VLLM_VENV_ROOT:-/opt/hyperloom/vllm-venv}"
REQUIRE_FRAMEWORKS=0
SKIP_BASE_CHECK=0
DRY_RUN=0
CHECK_ONLY=0
ASSUME_YES=0
USER_DATA_PATH_ARG=""

usage() {
  cat <<'EOF'
Usage: hyperloom/program/hyperloom/host_setup/assets/install_baremetal.sh [options]

Set up a bare-metal host with ROCm + ROCm torch for Hyperloom. Verifies the base,
optionally installs SGLang/vLLM/ATOM, resolves credentials, and writes the
combined runtime env. Stops BEFORE launching.

Options:
  --user-data-path PATH  Writable artifact root (default: /workspace/hyperloom)
  --frameworks LIST      Comma list to verify in Phase 1 (default:
                         sglang,vllm,atom). Phase 1 passes when at least one
                         entry imports.
  --install-framework FW Install a missing bare-metal framework layer.
                         Supported: none, sglang, vllm, atom. Default: none.
  --framework-env MODE   Install target for framework packages: shared or
                         isolated. Default: shared, except vLLM which defaults
                         to isolated so it never replaces the shared ROCm
                         torch stack.
  --vllm-venv-root PATH  Isolated vLLM venv path (default:
                         /opt/hyperloom/vllm-venv).
  --require-frameworks   Treat a missing requested framework as fatal
  --skip-base-check      Skip Phase 1 base preflight
  --check-only           Verify only; do not clone/install/mutate
  --dry-run              Print planned actions without cloning/installing/writing
  --yes, -y              Non-interactive; fail fast on missing credentials
  -h, --help             Show this help

Credential resolution (highest precedence first): env > .env > interactive
prompt (TTY + not --yes). Configure Anthropic
(ANTHROPIC_BASE_URL+ANTHROPIC_API_KEY/ANTHROPIC_AUTH_TOKEN) or a Claude
subscription token (CLAUDE_CODE_OAUTH_TOKEN, from "claude setup-token"),
matching runtime credential rules. A dual-protocol gateway such as DeepSeek
additionally sets OPENAI_BASE_URL+OPENAI_API_KEY on the same host.
Env overrides honored: REPO_ROOT,
USER_DATA_PATH,
PYTHON, HYPERLOOM_FORCE_PYTHON,
SGLANG_REPO, SGLANG_REF, SGLANG_ROOT, SGLANG_ROCM_PYPI_VERSION,
SGLANG_ROCM_EXTRA, SGLANG_BUILD_RUST_EXTS, AITER_REPO, AITER_REF, AITER_ROOT, ROCM_PATH, HIP_PATH,
LD_LIBRARY_PATH, ROCM_SDK_INDEX_URL, VLLM_VERSION, VLLM_ROCM_VARIANT, VLLM_ROCM_INDEX,
VLLM_INSTALL_METHOD, VLLM_REPO, VLLM_SOURCE_REF, VLLM_ROOT, VLLM_VENV_ROOT,
ATOM_REPO, ATOM_REF, ATOM_ROOT.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --user-data-path)   [ "$#" -ge 2 ] || { echo "[install-baremetal] ERROR: --user-data-path requires a value" >&2; exit 2; }; shift; USER_DATA_PATH_ARG="${1:-}" ;;
    --frameworks)       [ "$#" -ge 2 ] || { echo "[install-baremetal] ERROR: --frameworks requires a value" >&2; exit 2; }; shift; FRAMEWORKS="${1:-}" ;;
    --install-framework)
      [ "$#" -ge 2 ] || { echo "[install-baremetal] ERROR: --install-framework requires a value" >&2; exit 2; }
      shift
      INSTALL_FRAMEWORK="${1:-}"
      case "$INSTALL_FRAMEWORK" in
        none|sglang|vllm|atom) ;;
        *) echo "[install-baremetal] ERROR: --install-framework must be one of: none, sglang, vllm, atom" >&2; exit 2 ;;
      esac
      ;;
    --framework-env)
      [ "$#" -ge 2 ] || { echo "[install-baremetal] ERROR: --framework-env requires a value" >&2; exit 2; }
      shift
      FRAMEWORK_ENV="${1:-}"
      _FRAMEWORK_ENV_WAS_SET="x"
      case "$FRAMEWORK_ENV" in
        shared|isolated) ;;
        *) echo "[install-baremetal] ERROR: --framework-env must be one of: shared, isolated" >&2; exit 2 ;;
      esac
      ;;
    --vllm-venv-root)
      [ "$#" -ge 2 ] || { echo "[install-baremetal] ERROR: --vllm-venv-root requires a value" >&2; exit 2; }
      shift
      VLLM_VENV_ROOT="${1:-}"
      _VLLM_VENV_ROOT_WAS_SET="x"
      ;;
    --require-frameworks) REQUIRE_FRAMEWORKS=1 ;;
    --skip-base-check)  SKIP_BASE_CHECK=1 ;;
    --check-only)       CHECK_ONLY=1 ;;
    --dry-run)          DRY_RUN=1 ;;
    --yes|-y)           ASSUME_YES=1 ;;
    -h|--help)          usage; exit 0 ;;
    *) echo "[install-baremetal] ERROR: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

log() { echo "[install-baremetal] $*"; }
warn() { echo "[install-baremetal WARN] $*" >&2; }
die() { echo "[install-baremetal ERROR] $*" >&2; exit 1; }

IMAGE_HINT="Provision the ROCm framework base first (SGLang: lmsysorg/sglang-rocm:v1.0.0-rocm10-mi30x|mi35x-*; \
vLLM bare-metal: Ubuntu 24.04+ host with ROCm torch, or use docker mode with \
vllm/vllm-openai-rocm:v0.35.0-rocm101), then re-run."

is_interactive() { [ "$ASSUME_YES" -eq 0 ] && [ -t 0 ] && [ -t 1 ]; }

# Resolve a Python interpreter, mirroring install.sh: prefer the canonical ROCm
# venv (/opt/venv) unless HYPERLOOM_FORCE_PYTHON=1 pins $PYTHON.
resolve_python() {
  if [ -x "/opt/venv/bin/python" ] && [ "${HYPERLOOM_FORCE_PYTHON:-0}" != "1" ]; then
    echo "/opt/venv/bin/python"; return 0
  fi
  if [ -n "${PYTHON:-}" ] && [ -x "${PYTHON}" ]; then echo "$PYTHON"; return 0; fi
  if [ -x "/venv/bin/python" ]; then echo "/venv/bin/python"; return 0; fi
  command -v python3 2>/dev/null && return 0
  return 1
}

# Import-probe a module. `import importlib.util` (not `import importlib`): a bare
# interpreter does not auto-load the util submodule.
_py_has() { "$1" -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$2') else 1)" 2>/dev/null; }

# The interpreter that owns a given framework. vLLM lives in its own venv under
# FRAMEWORK_ENV=isolated; every other engine uses the shared interpreter. Every
# framework probe goes through here so preflight and framework resolution can
# never disagree about where an engine is installed.
framework_probe_python() {
  local fw="$1" default_py="$2"
  if [ "$fw" = "vllm" ] && [ "$FRAMEWORK_ENV" = "isolated" ] && [ -x "${VLLM_VENV_ROOT}/bin/python" ]; then
    printf '%s' "${VLLM_VENV_ROOT}/bin/python"
  else
    printf '%s' "$default_py"
  fi
}

# ATOM registers vllm.platform_plugins, vllm.general_plugins and sglang.srt.plugins
# entry points, and both engines load every registered plugin unless told
# otherwise, so a vLLM or SGLang that can import ATOM serves through ATOM's
# platform, model classes and loader patches. Die before `incoming` would put
# ATOM and either engine into the interpreter `py`.
refuse_atom_beside_vllm_or_sglang() {
  local py="$1" incoming="$2" engines="" fw
  for fw in sglang vllm; do
    if [ "$incoming" = "$fw" ] || _py_has "$py" "$fw"; then engines="${engines:+${engines}, }${fw}"; fi
  done
  [ -n "$engines" ] || return 0
  [ "$incoming" = atom ] || _py_has "$py" atom || return 0
  die "ATOM cannot share ${py} with ${engines}: those engines load ATOM's plugins by default, which replace their platform, model classes and loader code. Install ATOM in a separate container, or in a Python that imports neither vLLM nor SGLang (pin it with PYTHON and HYPERLOOM_FORCE_PYTHON=1)."
}

# Print the serving framework to record for downstream skills, or nothing when
# none is importable. Walks $FRAMEWORKS in order — the same list Phase 1 probes
# — so an engine that passes preflight is always the one written to .env.
resolve_installed_framework() {
  case "$INSTALL_FRAMEWORK" in
    sglang|vllm|atom) printf '%s' "$INSTALL_FRAMEWORK"; return 0 ;;
  esac
  local py fw probe_py _rif_arr
  py="$(resolve_python)" || return 0
  IFS=',' read -r -a _rif_arr <<< "$FRAMEWORKS"
  for fw in "${_rif_arr[@]}"; do
    fw="$(echo "$fw" | tr -d '[:space:]')"; [ -z "$fw" ] && continue
    probe_py="$(framework_probe_python "$fw" "$py")"
    if _py_has "$probe_py" "$fw"; then printf '%s' "$fw"; return 0; fi
  done
  return 0
}

python_venv_root() {
  local py="$1" bin_dir venv_dir
  bin_dir="$(cd "$(dirname "$py")" 2>/dev/null && pwd)" || return 1
  venv_dir="$(cd "${bin_dir}/.." 2>/dev/null && pwd)" || return 1
  [ -f "${venv_dir}/pyvenv.cfg" ] || return 1
  printf '%s\n' "$venv_dir"
}

export_virtualenv_for_python() {
  local py="$1" venv_dir
  if venv_dir="$(python_venv_root "$py")"; then
    export VIRTUAL_ENV="$venv_dir"
    case ":$PATH:" in
      *":${venv_dir}/bin:"*) ;;
      *) export PATH="${venv_dir}/bin:$PATH" ;;
    esac
    log "VIRTUAL_ENV=${VIRTUAL_ENV}"
  fi
}

# TheRock's pip-packaged ROCm splits libraries across up to three namespace
# packages (_rocm_sdk_core, _rocm_sdk_libraries, _rocm_sdk_devel; which ones
# are installed depends on the wheel's build profile), with some libraries
# nested under subdirs the dynamic loader does not search by default. Searched
# here so this check does not false-negative on such a stack. No-ops (prints nothing) on a
# standard /opt/rocm image, where none of these packages exist.
rocm_sdk_wheel_lib_dirs() {
  local py="$1"
  "$py" - <<'PY' 2>/dev/null
import importlib.util
from pathlib import Path
for pkg in ("_rocm_sdk_core", "_rocm_sdk_libraries", "_rocm_sdk_devel"):
    spec = importlib.util.find_spec(pkg)
    if not spec or not spec.origin:
        continue
    root = Path(spec.origin).resolve().parent
    for subdir in ("lib", "lib/host-math/lib", "lib/rocm_sysdeps/lib"):
        candidate = root / subdir
        if candidate.is_dir():
            print(candidate)
PY
}

# hipcc from a TheRock wheel is a console-script shim under <venv>/bin; its
# headers live nested in the _rocm_sdk_core/_rocm_sdk_devel package, not at
# <venv>/include. Falls back to that package root so toolchain-alignment
# checks do not false-negative on this layout. Prints nothing if neither
# package is importable or has headers.
rocm_sdk_wheel_include_dir() {
  local py="$1"
  "$py" - <<'PY' 2>/dev/null
import importlib.util
from pathlib import Path
for pkg in ("_rocm_sdk_core", "_rocm_sdk_devel"):
    spec = importlib.util.find_spec(pkg)
    if not spec or not spec.origin:
        continue
    root = Path(spec.origin).resolve().parent
    if (root / "include" / "hip").is_dir():
        print(root)
        break
PY
}

# True when the headers a framework source build compiles against are on disk,
# either from a standard /opt/rocm tree or an expanded TheRock devel wheel.
rocm_devel_headers_present() {
  local py="$1"
  "$py" - <<'PY' >/dev/null 2>&1
import importlib.util, os, sys
roots = [os.environ.get("ROCM_PATH") or "/opt/rocm"]
for pkg in ("_rocm_sdk_devel", "_rocm_sdk_core", "_rocm_sdk_libraries"):
    spec = importlib.util.find_spec(pkg)
    if spec and spec.origin:
        roots.append(os.path.dirname(os.path.realpath(spec.origin)))
sys.exit(0 if any(
    os.path.exists(os.path.join(r, "include", "hipblas", "hipblas.h")) for r in roots
) else 1)
PY
}

# torch's cpp_extension defaults ROCM_HOME to _rocm_sdk_core, whose include tree
# carries no hipBLAS/hipSPARSE/thrust; pin it to the authoritative devel root.
export_rocm_sdk_toolchain_root() {
  local py="$1" root
  root="$("$py" -m rocm_sdk path --root 2>/dev/null)" || return 0
  [ -n "$root" ] && [ -d "${root}/include" ] || return 0
  export ROCM_PATH="$root" ROCM_HOME="$root" HIP_PATH="$root"
  case ":${PATH}:" in
    *":${root}/bin:"*) ;;
    *) export PATH="${root}/bin:${PATH}" ;;
  esac
  log "ROCm toolchain root: ${root}"
}

# TheRock's wheel-packaged ROCm ships hipBLAS/hipSPARSE/thrust headers only in
# rocm-sdk-devel, archived until `rocm-sdk init` expands them. Best-effort:
# no-ops when headers are already present or ROCm is not wheel-based, and warns
# instead of failing so the build itself reports the real error.
ensure_rocm_devel_headers() {
  local py="$1" core_ver
  if ! rocm_devel_headers_present "$py"; then
    core_ver="$("$py" - <<'PY' 2>/dev/null
try:
    import importlib.metadata as meta
    print(meta.version("rocm-sdk-core"))
except Exception:
    pass
PY
)"
    if [ -z "$core_ver" ]; then
      warn "hipBLAS headers not found and ROCm is not wheel-based; source builds need a ROCm devel package."
      return 0
    fi
    log "installing rocm-sdk-devel==${core_ver} from ${ROCM_SDK_INDEX_URL} for source-build headers"
    if ! "$py" -m pip install "rocm-sdk-devel==${core_ver}" --index-url "$ROCM_SDK_INDEX_URL"; then
      warn "could not install rocm-sdk-devel==${core_ver}; source builds may fail on missing headers"
      return 0
    fi
    if ! "$py" -m rocm_sdk init; then
      warn "rocm-sdk init failed; devel headers stay archived"
      return 0
    fi
    if ! rocm_devel_headers_present "$py"; then
      warn "rocm-sdk-devel installed but hipBLAS headers still not found"
      return 0
    fi
    log "ROCm devel headers ready"
  fi
  export_rocm_sdk_toolchain_root "$py"
}

check_torch_rocm_shared_libs() {
  local py="$1" lib missing extra_dir
  command -v ldd >/dev/null 2>&1 || return 0
  lib="$("$py" - <<'PY' 2>/dev/null || true
from pathlib import Path
try:
    import torch
    root = Path(torch.__file__).resolve().parent / "lib"
    for name in ("libtorch_hip.so", "libc10_hip.so"):
        candidate = root / name
        if candidate.exists():
            print(candidate)
            break
except Exception:
    pass
PY
)"
  [ -n "$lib" ] || return 0
  while IFS= read -r extra_dir; do
    [ -n "$extra_dir" ] || continue
    case ":${LD_LIBRARY_PATH:-}:" in
      *":${extra_dir}:"*) ;;
      *)
        export LD_LIBRARY_PATH="${extra_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        log "extended LD_LIBRARY_PATH for TheRock ROCm SDK wheel: ${extra_dir}"
        ;;
    esac
  done < <(rocm_sdk_wheel_lib_dirs "$py")
  missing="$(ldd "$lib" 2>/dev/null | grep 'not found' || true)"
  if [ -n "$missing" ]; then
    warn "ROCm torch shared libraries are missing for ${lib}:"
    echo "$missing" >&2
    warn "Set ROCM_PATH/HIP_PATH and LD_LIBRARY_PATH to a matching ROCm user-space stack."
    return 1
  fi
  return 0
}

check_rocm_toolchain_alignment() {
  local hip_version="$1" py="$2" hip_major hipcc_path hipcc_root header wheel_include
  hip_major="${hip_version%%.*}"
  [ -n "$hip_major" ] || return 0
  hipcc_path="$(command -v hipcc 2>/dev/null || true)"
  if [ -z "$hipcc_path" ]; then
    warn "hipcc not found; AITER/source builds need a ROCm compiler toolchain."
    return 0
  fi
  hipcc_root="$(cd "$(dirname "$hipcc_path")/.." 2>/dev/null && pwd)" || return 0
  log "hipcc: ${hipcc_path}"
  if [ -n "${ROCM_PATH:-}" ] && [ "$hipcc_root" != "$(cd "$ROCM_PATH" 2>/dev/null && pwd)" ]; then
    warn "hipcc root ${hipcc_root} differs from ROCM_PATH=${ROCM_PATH}; JIT builds may use the wrong ROCm headers."
  fi
  if [ "$hip_major" -ge 7 ] 2>/dev/null; then
    header="${hipcc_root}/include/hip/hip_runtime_api.h"
    if [ ! -f "$header" ]; then
      # hipcc from a TheRock wheel is a <venv>/bin shim; its headers live
      # nested under the _rocm_sdk_core/_rocm_sdk_devel package, not <venv>/include.
      wheel_include="$(rocm_sdk_wheel_include_dir "$py")"
      [ -n "$wheel_include" ] && header="${wheel_include}/include/hip/hip_runtime_api.h"
    fi
    if [ ! -f "$header" ] || ! grep -q 'hipDeviceAttributePciChipId' "$header" 2>/dev/null; then
      warn "hipcc headers at ${hipcc_root} do not look compatible with torch hip=${hip_version}."
      warn "Set ROCM_PATH/HIP_PATH/PATH to a ROCm ${hip_major}.x toolchain before installing AITER."
      return 1
    fi
  fi
  return 0
}

# The first GPU as amd-smi names it, e.g. "AMD Instinct MI325X (gfx942)"; "unknown" when amd-smi names none.
detect_gpu_label() {
  local asic="" name="" gfx=""
  command -v amd-smi >/dev/null 2>&1 && asic="$(amd-smi static --asic 2>/dev/null)"
  name="$(printf '%s\n' "$asic" | sed -n 's/^[[:space:]]*MARKET_NAME:[[:space:]]*//p' | head -1)"
  gfx="$(printf '%s\n' "$asic" | sed -n 's/^[[:space:]]*TARGET_GRAPHICS_VERSION:[[:space:]]*//p' | head -1)"
  [ "$name" = "N/A" ] && name=""
  [ "$gfx" = "N/A" ] && gfx=""
  if [ -z "${name}${gfx}" ]; then echo "unknown"; return 0; fi
  echo "${name:-unnamed GPU}${gfx:+ (${gfx})}"
}

base_preflight() {
  local rc=0
  log "Phase 1: base preflight"

  local os_name=""
  [ -r /etc/os-release ] && os_name="$(. /etc/os-release 2>/dev/null; echo "${NAME:-} ${VERSION_ID:-}")"
  log "OS: ${os_name:-unknown}"

  if command -v rocm-smi >/dev/null 2>&1 || command -v amd-smi >/dev/null 2>&1; then
    local rocm_ver=""
    [ -r /opt/rocm/.info/version ] && rocm_ver="$(cat /opt/rocm/.info/version 2>/dev/null)"
    log "ROCm: present${rocm_ver:+ (version ${rocm_ver})}"
  else
    warn "ROCm: neither rocm-smi nor amd-smi found. ${IMAGE_HINT}"; rc=1
  fi

  local gpu
  gpu="$(detect_gpu_label)"
  if [ "$gpu" = "unknown" ]; then
    warn "GPU: not described by amd-smi"
  else
    log "GPU: ${gpu}"
  fi

  local py
  if ! py="$(resolve_python)"; then die "no usable Python found (set PYTHON or provide /opt/venv). ${IMAGE_HINT}"; fi
  log "Python: ${py} ($("${py}" --version 2>&1))"

  local torch_report tv thip
  torch_report="$("${py}" - <<'PY' 2>/dev/null || true
try:
    import torch
    print(f"{torch.__version__}|{getattr(torch.version,'hip',None) or ''}")
except Exception as exc:
    print(f"ERR|{type(exc).__name__}: {str(exc)[:120]}")
PY
)"
  tv="${torch_report%%|*}"; thip="${torch_report#*|}"
  if [ "$tv" = "ERR" ] || [ -z "$torch_report" ]; then
    warn "torch: NOT importable (${thip:-unknown}). ${IMAGE_HINT}"; rc=1
  elif [ -z "$thip" ]; then
    warn "torch: ${tv} is NOT a ROCm build (hip=None); will crash on GPU. ${IMAGE_HINT}"; rc=1
  else
    log "torch: ${tv} (hip=${thip}) ROCm OK"
    check_torch_rocm_shared_libs "$py" || rc=1
    check_rocm_toolchain_alignment "$thip" "$py" || rc=1
    # The torch/triton pin only has to hold when this run is about to build a
    # framework layer against it. An image that already ships a working engine
    # (atom, or a prebuilt sglang/vllm) is allowed to carry its own triton.
    if [ "$INSTALL_FRAMEWORK" = "none" ]; then
      check_torch_triton_alignment "$py" || true
    else
      check_torch_triton_alignment "$py" || rc=1
    fi
  fi

  local any_fw=0 sglang_ok=0 fw
  IFS=',' read -r -a _fw_arr <<< "$FRAMEWORKS"
  for fw in "${_fw_arr[@]}"; do
    fw="$(echo "$fw" | tr -d '[:space:]')"; [ -z "$fw" ] && continue
    local probe_py; probe_py="$(framework_probe_python "$fw" "$py")"
    if _py_has "$probe_py" "$fw"; then
      if [ "$fw" = "atom" ] && [ "$REQUIRE_FRAMEWORKS" -eq 1 ]; then
        if ! "$probe_py" -B -c 'import atom'; then
          warn "framework atom: import failed (required)"; rc=1; continue
        fi
        # Build the server's own parser instead of running --help: argparse
        # renders help through %-formatting, so a release whose help text
        # carries a literal % fails there while the engine itself runs.
        if ! "$probe_py" -B -c 'import argparse
try:
    from atom.utils.arg_parser import FlexibleArgumentParser as parser_cls
except ModuleNotFoundError as exc:
    if exc.name not in ("atom.utils", "atom.utils.arg_parser"):
        raise
    parser_cls = argparse.ArgumentParser
from atom.model_engine.arg_utils import EngineArgs
parser = parser_cls()
EngineArgs.add_cli_args(parser)
parser.parse_args([])'; then
          warn "framework atom: server argument parser failed (required)"; rc=1; continue
        fi
      fi
      if [ "$probe_py" != "$py" ]; then
        log "framework ${fw}: OK (isolated: ${probe_py})"
      else
        log "framework ${fw}: OK"
      fi
      any_fw=1
      [ "$fw" = "sglang" ] && sglang_ok=1
    elif [ "$REQUIRE_FRAMEWORKS" -eq 1 ]; then
      warn "framework ${fw}: MISSING (required). ${IMAGE_HINT}"; rc=1
    else
      warn "framework ${fw}: missing (skip if unused)"
    fi
  done
  if [ "$any_fw" -eq 0 ]; then
    if [ "$INSTALL_FRAMEWORK" = "none" ]; then
      warn "no serving framework importable from '${FRAMEWORKS}'. ${IMAGE_HINT}"
      rc=1
    else
      warn "no serving framework importable from '${FRAMEWORKS}'; will attempt --install-framework ${INSTALL_FRAMEWORK}"
    fi
  fi

  # vLLM's ROCm stack owns triton/aiter in isolated mode; SGLang owns sgl_kernel,
  # so only look for it once SGLang is the engine actually in play — an atom or
  # vLLM host has no use for it and should not be told a dependency is missing.
  local m dep_py deps="triton aiter"
  if [ "$sglang_ok" -eq 1 ] || [ "$INSTALL_FRAMEWORK" = "sglang" ]; then
    deps="$deps sgl_kernel"
  fi
  for m in $deps; do
    dep_py="$py"
    if [ "$m" != "sgl_kernel" ] && [ "$FRAMEWORK_ENV" = "isolated" ] \
       && [ -x "${VLLM_VENV_ROOT}/bin/python" ] \
       && printf '%s' ",${FRAMEWORKS}," | grep -q ",vllm,"; then
      dep_py="${VLLM_VENV_ROOT}/bin/python"
    fi
    _py_has "$dep_py" "$m" && log "runtime dep ${m}: OK" || warn "runtime dep ${m}: missing (some phases may degrade)"
  done

  [ "$rc" -ne 0 ] && die "base preflight failed. Fix the items above, or pass --skip-base-check to override."
  log "Phase 1: base preflight OK"
}

# Return the first visible AMD GPU arch, e.g. gfx942.
detect_rocm_gfx_arch() {
  command -v rocminfo >/dev/null 2>&1 && rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-f]+' | head -1
}

# Print the installed distribution version for pip constraints.
installed_dist_version() {
  local py="$1" dist="$2"
  "$py" - "$dist" <<'PY'
import importlib.metadata as metadata
import sys
try:
    print(metadata.version(sys.argv[1]))
except metadata.PackageNotFoundError:
    sys.exit(1)
PY
}

torch_required_triton_version() {
  local py="$1"
  "$py" <<'PY'
import importlib.metadata as metadata
import re

try:
    requirements = metadata.requires("torch") or []
except metadata.PackageNotFoundError:
    raise SystemExit(0)

for requirement in requirements:
    if not requirement.lower().startswith("triton"):
        continue
    match = re.search(r"==\s*([^;\s]+)", requirement)
    if match:
        print(match.group(1))
        break
PY
}

check_torch_triton_alignment() {
  local py="$1" required current
  required="$(torch_required_triton_version "$py" 2>/dev/null || true)"
  [ -n "$required" ] || return 0
  current="$(installed_dist_version "$py" triton 2>/dev/null || true)"
  if [ "$current" != "$required" ]; then
    warn "triton ${current:-missing} does not match torch requirement ${required}; reinstall the torch-pinned ROCm Triton before installing a framework layer"
    return 1
  fi
}

# Create a temporary constraint file that prevents pip from swapping ROCm torch
# for PyPI CUDA torch while installing framework Python extras.
write_rocm_torch_constraints() {
  local py="$1" file="$2" torch_version
  torch_version="$(installed_dist_version "$py" torch 2>/dev/null || true)"
  if [ -z "$torch_version" ]; then
    die "torch is not installed; install ROCm torch before installing a framework"
  fi
  "$py" - <<'PY' || die "installed torch is not a ROCm build; refusing to install framework"
import torch
raise SystemExit(0 if getattr(torch.version, "hip", None) else 1)
PY
  check_torch_triton_alignment "$py" || die "installed triton does not match torch; refusing to install framework with inconsistent ROCm dependencies"
  printf 'torch==%s\n' "$torch_version" > "$file"
  if installed_dist_version "$py" triton >/dev/null 2>&1; then
    printf 'triton==%s\n' "$(installed_dist_version "$py" triton)" >> "$file"
  fi
}

# Resolve the in-tree ROCm kernel build directory for a SGLang checkout.
# Legacy tags (<= v0.5.16): sgl-kernel/setup_rocm.py
# v0.5.17+ tags: python/sglang/kernels/aot/setup_rocm.py
sglang_kernel_rocm_build_dir() {
  local sglang_root="$1"
  if [ -f "${sglang_root}/sgl-kernel/setup_rocm.py" ]; then
    printf '%s' "${sglang_root}/sgl-kernel"
    return 0
  fi
  if [ -f "${sglang_root}/python/sglang/kernels/aot/setup_rocm.py" ]; then
    printf '%s' "${sglang_root}/python/sglang/kernels/aot"
    return 0
  fi
  return 1
}

install_sglang_kernel_rocm() {
  local py="$1" sglang_root="$2" arch="$3" kernel_dir=""
  kernel_dir="$(sglang_kernel_rocm_build_dir "$sglang_root")" \
    || die "no in-tree ROCm sglang-kernel build path under ${sglang_root} (checked sgl-kernel/ and python/sglang/kernels/aot/)"
  log "building in-tree ROCm kernel from ${kernel_dir} (arch=${arch})"
  (cd "$kernel_dir" && AMDGPU_TARGET="$arch" "$py" setup_rocm.py install)
}

# Install SGLang from source for Python versions not supported by AMD wheels.
install_sglang_from_source() {
  local py="$1" sglang_root arch constraint_file
  sglang_root="$SGLANG_ROOT"
  arch="${PYTORCH_ROCM_ARCH:-$(detect_rocm_gfx_arch)}"
  [ -n "$arch" ] || arch="gfx942"

  log "installing SGLang from source at ${sglang_root} (ref=${SGLANG_REF}, arch=${arch})"
  if [ ! -d "${sglang_root}/.git" ]; then
    # Fetch the ref rather than `clone --branch`: --branch takes a branch or tag
    # only, and SGLANG_REF is a commit. GitHub serves an arbitrary commit only
    # for a full 40-char SHA.
    mkdir -p "$sglang_root"
    git init -q "$sglang_root"
    git -C "$sglang_root" remote add origin "$SGLANG_REPO"
    git -C "$sglang_root" fetch --depth 1 origin "$SGLANG_REF"
    git -C "$sglang_root" checkout -q FETCH_HEAD
    git -C "$sglang_root" submodule update --init --recursive --depth 1
  else
    git -C "$sglang_root" fetch --depth 1 origin "$SGLANG_REF" \
      || git -C "$sglang_root" fetch --all --tags --prune
    git -C "$sglang_root" checkout -q FETCH_HEAD 2>/dev/null \
      || git -C "$sglang_root" checkout "$SGLANG_REF"
    git -C "$sglang_root" submodule sync
    git -C "$sglang_root" submodule update --init --recursive
  fi

  "$py" -m pip install --upgrade pip wheel setuptools
  install_sglang_kernel_rocm "$py" "$sglang_root" "$arch"
  if [ -f "${sglang_root}/python/pyproject_other.toml" ]; then
    cp "${sglang_root}/python/pyproject_other.toml" "${sglang_root}/python/pyproject.toml"
  fi
  constraint_file="$(mktemp)"
  write_rocm_torch_constraints "$py" "$constraint_file"
  # ROCm editable installs only need multimodal Rust crates for VLM serving.
  export SGLANG_BUILD_RUST_EXTS="${SGLANG_BUILD_RUST_EXTS:-none}"
  log "SGLANG_BUILD_RUST_EXTS=${SGLANG_BUILD_RUST_EXTS}"
  export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="$SGLANG_PRETEND_VERSION"
  log "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=${SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG}"
  "$py" -m pip install --constraint "$constraint_file" -e "${sglang_root}/python[srt_hip]"
  rm -f "$constraint_file"
}

checkout_aiter_ref() {
  local aiter_root="$1" ref="$2"
  git -C "$aiter_root" checkout "$ref"
  git -C "$aiter_root" submodule sync
  git -C "$aiter_root" submodule update --init --recursive
}

ensure_aiter_checkout() {
  local aiter_root="$1"
  mkdir -p "$(dirname "$aiter_root")"
  if [ ! -d "${aiter_root}/.git" ]; then
    git clone "$AITER_REPO" "$aiter_root"
  fi
  git -C "$aiter_root" fetch --all --tags --prune
}

list_aiter_tags_newest_first() {
  local aiter_root="$1"
  git -C "$aiter_root" tag -l 'v*' | sort -V -r
}

install_aiter_ref_with_constraints() {
  local py="$1" aiter_root="$2" ref="$3" constraint_file="$4" aiter_use_system_triton
  checkout_aiter_ref "$aiter_root" "$ref"
  aiter_use_system_triton="${AITER_USE_SYSTEM_TRITON:-1}"
  case "$aiter_use_system_triton" in
    0|1) ;;
    *) warn "AITER_USE_SYSTEM_TRITON must be 0 or 1"; return 1 ;;
  esac
  AITER_USE_SYSTEM_TRITON="$aiter_use_system_triton" "$py" -m pip install --constraint "$constraint_file" \
    --config-settings editable_mode=compat -e "$aiter_root" || return 1
  "$py" -c "import aiter" >/dev/null || return 1
  check_torch_triton_alignment "$py" || return 1
}

# Both engines need AITER: SGLang routes GEMM through it, and kernelforge's
# fusion validation runs vLLM with VLLM_ROCM_USE_AITER=1.
ensure_aiter_for_python() {
  local py="$1" aiter_root="$2"
  if "$py" -c "import aiter" >/dev/null 2>&1; then
    log "aiter already importable; skipping AITER source install"
    return 0
  fi
  ensure_rocm_devel_headers "$py"
  install_compatible_aiter "$py" "$aiter_root"
}

install_compatible_aiter() {
  local py="$1" aiter_root="$2" constraint_file ref tried=0
  constraint_file="$(mktemp)"
  write_rocm_torch_constraints "$py" "$constraint_file"

  ensure_aiter_checkout "$aiter_root"
  if [ -n "$AITER_REF" ]; then
    log "installing AITER ${AITER_REF} with existing torch/triton constraints"
    install_aiter_ref_with_constraints "$py" "$aiter_root" "$AITER_REF" "$constraint_file" \
      || { rm -f "$constraint_file"; die "AITER ${AITER_REF} installed or imported unsuccessfully with the current torch/triton constraints"; }
    rm -f "$constraint_file"
    return 0
  fi

  while IFS= read -r ref; do
    [ -n "$ref" ] || continue
    tried=$((tried + 1))
    log "trying AITER ${ref} with existing torch/triton constraints"
    if install_aiter_ref_with_constraints "$py" "$aiter_root" "$ref" "$constraint_file"; then
      AITER_REF="$ref"
      export AITER_REF
      rm -f "$constraint_file"
      log "selected AITER_REF=${AITER_REF}"
      return 0
    fi
    warn "AITER ${ref} did not install/import with current torch/triton; trying older tag"
  done < <(list_aiter_tags_newest_first "$aiter_root")

  rm -f "$constraint_file"
  [ "$tried" -gt 0 ] || die "no AITER tags found in ${AITER_REPO}"
  die "no AITER tag installed and imported successfully with the current torch/triton constraints"
}

# Index version paired with each published amd-sglang wheel extra.
sglang_pypi_version_for_extra() {
  case "$1" in
    rocm700) echo "7.0.0" ;;
    rocm724) echo "7.2.4" ;;
    *)       echo "7.2.0" ;;
  esac
}

# amd-sglang wheel extra matching the installed ROCm torch. Prints nothing when
# no published extra targets it, as with TheRock ROCm 10 (HIP 7.15) wheels.
sglang_rocm_extra_for_torch() {
  local py="$1" hip
  hip="$("$py" - <<'PY' 2>/dev/null
try:
    import torch
    print(getattr(torch.version, "hip", None) or "")
except Exception:
    pass
PY
)"
  case "$hip" in
    7.0*) echo "rocm700" ;;
    7.2*) echo "rocm724" ;;
  esac
}

# Install the AMD SGLang wheel only when its dependency set matches this Python.
# ROCm target is overridable so hosts pinned to an older driver (e.g. amdgpu
# 6.3.x, which supports up to ROCm 7.0 user space) can select a matching wheel.
install_sglang_from_wheel() {
  local py="$1"
  log "installing amd-sglang ROCm ${SGLANG_ROCM_PYPI_VERSION} wheel (extra=${SGLANG_ROCM_EXTRA})"
  "$py" -m pip uninstall -y sglang-kernel sgl-kernel sglang amd-sglang || true
    "$py" -m pip install \
      "amd-sglang[all-hip,${SGLANG_ROCM_EXTRA}]" \
      -i "https://pypi.amd.com/rocm-${SGLANG_ROCM_PYPI_VERSION}/simple" \
      --extra-index-url https://pypi.org/simple
}

# Install the AMD SGLang ROCm wheel and its source-only AITER dependency.
install_sglang_framework() {
  local py aiter_root py_mm
  py="$(resolve_python)" || die "no usable Python found for SGLang install"
  refuse_atom_beside_vllm_or_sglang "$py" sglang
  aiter_root="$AITER_ROOT"
  py_mm="$("$py" - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}")
PY
)"

  log "Phase 2: installing SGLang ROCm framework layer"
  log "framework python: ${py}"
  log "AITER_ROOT=${aiter_root}"
  if [ -n "$AITER_REF" ]; then
    log "AITER_REF=${AITER_REF}"
  else
    log "AITER_REF=auto (newest tag compatible with installed torch/triton)"
  fi
  if [ -z "$SGLANG_ROCM_EXTRA" ]; then
    SGLANG_ROCM_EXTRA="$(sglang_rocm_extra_for_torch "$py")"
  fi
  if [ -z "${_SGLANG_ROCM_PYPI_VERSION_WAS_SET:-}" ] && [ -n "$SGLANG_ROCM_EXTRA" ]; then
    SGLANG_ROCM_PYPI_VERSION="$(sglang_pypi_version_for_extra "$SGLANG_ROCM_EXTRA")"
  fi
  if [ -n "$SGLANG_ROCM_EXTRA" ]; then
    log "SGLANG_ROCM_EXTRA=${SGLANG_ROCM_EXTRA}"
    log "SGLANG_ROCM_PYPI_VERSION=${SGLANG_ROCM_PYPI_VERSION}"
  else
    log "SGLANG_ROCM_EXTRA=none (no published amd-sglang wheel for the installed ROCm stack)"
  fi

  if [ "$SGLANG_ROCM_EXTRA" = "rocm700" ] && [ "$py_mm" != "3.10" ]; then
    die "SGLANG_ROCM_EXTRA=rocm700 currently supports Python 3.10 AMD wheels only; Python ${py_mm} would use source install and can pull mismatched ROCm 7.2 Triton."
  fi

  if [ "$CHECK_ONLY" -eq 1 ]; then
    _py_has "$py" sglang && log "sglang import OK" \
      || warn "sglang missing (check-only; would install ${SGLANG_ROCM_EXTRA:+amd-sglang[all-hip,${SGLANG_ROCM_EXTRA}]}${SGLANG_ROCM_EXTRA:-from source})"
    if _py_has "$py" aiter; then
      log "aiter import OK"
    elif [ -n "$AITER_REF" ]; then
      warn "aiter missing (check-only; would clone/install ${AITER_REPO}@${AITER_REF})"
    else
      warn "aiter missing (check-only; would auto-select newest compatible tag from ${AITER_REPO})"
    fi
    _py_has "$py" sgl_kernel && log "sgl_kernel import OK" || warn "sgl_kernel missing (check-only; installed by amd-sglang)"
    return 0
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    if [ "$py_mm" = "3.10" ] && [ -n "$SGLANG_ROCM_EXTRA" ]; then
      log "would run: ${py} -m pip install 'amd-sglang[all-hip,${SGLANG_ROCM_EXTRA}]' -i https://pypi.amd.com/rocm-${SGLANG_ROCM_PYPI_VERSION}/simple --extra-index-url https://pypi.org/simple"
    else
      local sglang_root="$SGLANG_ROOT" kernel_dir=""
      rocm_devel_headers_present "$py" \
        || log "would install rocm-sdk-devel from ${ROCM_SDK_INDEX_URL} and run rocm-sdk init for source-build headers"
      log "would clone/build SGLang source ${SGLANG_REPO}@${SGLANG_REF} under ${sglang_root}"
      if kernel_dir="$(sglang_kernel_rocm_build_dir "$sglang_root" 2>/dev/null)"; then
        log "would build in-tree ROCm kernel via ${kernel_dir}/setup_rocm.py"
      else
        log "would build in-tree ROCm kernel via setup_rocm.py after clone (sgl-kernel/ legacy or python/sglang/kernels/aot/ for v0.5.17+)"
      fi
      log "would install SGLang source with [srt_hip] runtime dependencies under current torch/triton constraints"
      log "would set SGLANG_BUILD_RUST_EXTS=${SGLANG_BUILD_RUST_EXTS:-none} (editable install; override to build multimodal Rust crates)"
    fi
    if [ -n "$AITER_REF" ]; then
      log "would clone/update ${AITER_REPO}@${AITER_REF} at ${aiter_root} and install it with current torch/triton constraints"
    else
      log "would auto-select the newest compatible AITER tag from ${AITER_REPO} and install it with current torch/triton constraints"
    fi
    return 0
  fi

  if ! _py_has "$py" sglang || ! _py_has "$py" sgl_kernel; then
    if [ "$py_mm" = "3.10" ] && [ -n "$SGLANG_ROCM_EXTRA" ]; then
      install_sglang_from_wheel "$py"
    else
      if [ -z "$SGLANG_ROCM_EXTRA" ]; then
        warn "no published amd-sglang wheel targets the installed ROCm stack; using source install"
      else
        warn "amd-sglang ROCm wheels currently pull cp310 torch; Python ${py_mm} uses source install instead"
      fi
      ensure_rocm_devel_headers "$py"
      install_sglang_from_source "$py"
    fi
  else
    log "sglang + sgl_kernel already importable; skipping amd-sglang install"
  fi

  ensure_aiter_for_python "$py" "$aiter_root"

  "$py" -c "import sglang" >/dev/null || die "sglang not importable after install"
  "$py" -c "import sgl_kernel" >/dev/null || die "sgl_kernel not importable after install"
  "$py" -c "import aiter" >/dev/null || die "aiter not importable after install"
  export SGLANG_USE_AITER="${SGLANG_USE_AITER:-1}"
  log "SGLang framework install complete (SGLANG_USE_AITER=${SGLANG_USE_AITER})"
}

# Editable, as in the rocm/atom-dev image, so framework-agent patches land in
# the tree the server imports. The Rust atomesh build stays off (ATOM_MESH_BUILD
# unset): a session launches atom.entrypoints.openai_server, not atomesh.
install_atom_from_source() {
  local py="$1" atom_root constraint_file
  atom_root="$ATOM_ROOT"

  log "installing ATOM from source at ${atom_root} (ref=${ATOM_REF})"
  if [ ! -d "${atom_root}/.git" ]; then
    mkdir -p "$atom_root"
    git init -q "$atom_root"
    git -C "$atom_root" remote add origin "$ATOM_REPO"
  fi
  # Fetch the ref rather than `clone --branch`: ATOM_REF is a commit, which
  # GitHub serves directly only as a full 40-char SHA.
  git -C "$atom_root" fetch --depth 1 origin "$ATOM_REF"
  git -C "$atom_root" checkout -q FETCH_HEAD

  constraint_file="$(mktemp)"
  write_rocm_torch_constraints "$py" "$constraint_file"
  "$py" -m pip install --constraint "$constraint_file" -e "$atom_root" \
    || { rm -f "$constraint_file"; die "ATOM ${ATOM_REF} install failed under the current torch/triton constraints"; }
  rm -f "$constraint_file"
}

# ATOM runs its kernels through AITER, so AITER goes in first, selected the same
# way as for SGLang: the newest tag compatible with the installed torch/triton.
install_atom_framework() {
  local py aiter_root
  py="$(resolve_python)" || die "no usable Python found for ATOM install"
  aiter_root="$AITER_ROOT"
  refuse_atom_beside_vllm_or_sglang "$py" atom
  if vllm_overlay_is_valid "$VLLM_VENV_ROOT"; then
    refuse_atom_beside_vllm_or_sglang "${VLLM_VENV_ROOT}/bin/python" atom
  fi

  log "Phase 2: installing ATOM framework layer"
  log "framework python: ${py}"
  log "ATOM source: ${ATOM_REPO}@${ATOM_REF}"
  log "AITER_ROOT=${aiter_root}"
  if [ -n "$AITER_REF" ]; then
    log "AITER_REF=${AITER_REF}"
  else
    log "AITER_REF=auto (newest tag compatible with installed torch/triton)"
  fi

  if [ "$CHECK_ONLY" -eq 1 ]; then
    _py_has "$py" atom && log "atom import OK" \
      || warn "atom missing (check-only; would install ${ATOM_REPO}@${ATOM_REF})"
    _py_has "$py" aiter && log "aiter import OK" \
      || warn "aiter missing (check-only; would install ${AITER_REF:-the newest compatible tag} from ${AITER_REPO})"
    return 0
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    log "would install AITER ${AITER_REF:-(newest compatible tag)} from ${AITER_REPO} at ${aiter_root} with current torch/triton constraints"
    log "would clone ${ATOM_REPO}@${ATOM_REF} at ${ATOM_ROOT} and install it editable with current torch/triton constraints"
    return 0
  fi

  ensure_aiter_for_python "$py" "$aiter_root"
  if _py_has "$py" atom; then
    log "atom already importable; skipping ATOM source install"
  else
    install_atom_from_source "$py"
  fi

  "$py" -c "import aiter" >/dev/null || die "aiter not importable after install"
  "$py" -c "import atom" >/dev/null || die "atom not importable after install"
  # Import the server module rather than run `--help`: ATOM's argparse help
  # text carries unescaped "%" (e.g. at fe1099b15), so rendering help raises
  # even though the server itself starts and serves.
  "$py" -c "import atom.entrypoints.openai.api_server" >/dev/null \
    || die "atom.entrypoints.openai.api_server not importable after install"
  log "ATOM framework install complete"
}

# Verify that the installed vLLM package resolves to a ROCm runtime.
verify_vllm_rocm() {
  local py="$1"
  "$py" - <<'PY'
import sys

import torch

if not getattr(torch.version, "hip", None):
    print("torch is not a ROCm build", file=sys.stderr)
    raise SystemExit(1)

import vllm  # noqa: F401

try:
    from vllm.platforms import current_platform
except Exception as exc:
    print(f"could not import vllm platform detector: {type(exc).__name__}: {exc}", file=sys.stderr)
    raise SystemExit(1)

is_rocm = False
checker = getattr(current_platform, "is_rocm", None)
if callable(checker):
    try:
        is_rocm = bool(checker())
    except Exception:
        is_rocm = False
platform_text = f"{current_platform!r} {current_platform.__class__.__name__}".lower()
if "rocm" in platform_text:
    is_rocm = True

print(f"vllm platform: {current_platform!r}")
if not is_rocm:
    print("vLLM is importable but did not report a ROCm platform", file=sys.stderr)
    raise SystemExit(1)
PY
}

# Symlink the isolated-venv `vllm` console script into the shared venv's bin
# dir. A bare `vllm serve` under a PATH that only lists the shared bin must
# find it; the symlink's target shebang still pins the isolated python, so the
# shared env stays uncontaminated. Idempotent; non-fatal on failure.
link_vllm_into_shared_bin() {
  local base_py="$1" iso_py="$2" shared_bin iso_vllm
  shared_bin="$(cd "$(dirname "$base_py")" 2>/dev/null && pwd)" || { warn "cannot resolve shared venv bin dir; skipping vllm symlink"; return 0; }
  iso_vllm="${VLLM_VENV_ROOT}/bin/vllm"
  [ -x "$iso_vllm" ] || { warn "isolated vllm not found at ${iso_vllm}; skipping symlink"; return 0; }
  if [ "$shared_bin" = "$(cd "$(dirname "$iso_py")" 2>/dev/null && pwd)" ]; then
    return 0
  fi
  if ln -sfnT "$iso_vllm" "${shared_bin}/vllm" 2>/dev/null || ln -sfn "$iso_vllm" "${shared_bin}/vllm" 2>/dev/null; then
    log "linked isolated vllm into shared bin: ${shared_bin}/vllm -> ${iso_vllm}"
  else
    warn "failed to symlink ${iso_vllm} into ${shared_bin}; a bare 'vllm serve' may not find it"
  fi
}

host_glibc_version() {
  getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}'
}

_version_ge() {
  [ "$(printf '%s\n' "$2" "$1" | sort -V | tail -n1)" = "$1" ]
}

_vllm_semver_base() {
  local ver="${VLLM_VERSION%%+*}"
  ver="${ver%%-*}"
  printf '%s' "$ver"
}

vllm_version_requires_glibc_239() {
  _version_ge "$(_vllm_semver_base)" "0.28.0"
}

assert_vllm_glibc_compatible() {
  vllm_version_requires_glibc_239 || return 0
  local glibc="${1:-$(host_glibc_version)}"
  if [ -z "$glibc" ]; then
    die "cannot detect host glibc; vLLM ${VLLM_VERSION} requires glibc >= 2.39. Use docker mode or set VLLM_VERSION=0.27.1 and VLLM_ROCM_VARIANT=rocm723 on older hosts."
  fi
  if ! _version_ge "$glibc" "2.39"; then
    die "vLLM ${VLLM_VERSION} requires glibc >= 2.39 (host has ${glibc}). Use docker mode or set VLLM_VERSION=0.27.1 and VLLM_ROCM_VARIANT=rocm723 before running setup."
  fi
}

# The wheel route installs vllm==${VLLM_VERSION}+${VLLM_ROCM_VARIANT} from the
# index below, and an index that carries no such release is a 404. Stop on it
# before any venv or pip change; check-only and dry-run run this too.
assert_vllm_wheel_published() {
  local url="${VLLM_ROCM_INDEX%/}/vllm/" status
  status="$("$1" - "$url" <<'PY'
import sys
import urllib.error
import urllib.request

try:
    urllib.request.urlopen(sys.argv[1], timeout=30)
    print(200)
except urllib.error.HTTPError as e:
    print(e.code)
except Exception:
    print(0)
PY
)"
  case "$status" in
    200) ;;
    404)
      die "no vLLM ROCm wheel at ${url}: vllm==${VLLM_VERSION}+${VLLM_ROCM_VARIANT} is not published (this ROCm 7.2.x host takes the wheel route, and upstream ships vLLM 0.35.0 for ROCm 10.1 only). Use docker mode, a ROCm 10 host (vLLM is built from source there), or set VLLM_VERSION=0.33.0 and VLLM_ROCM_VARIANT=rocm72 before running setup."
      ;;
    *) warn "could not check ${url} (status ${status}); the install reports a missing wheel itself" ;;
  esac
}

# Install vLLM from the official ROCm wheel index without replacing ROCm torch.
# vLLM's ROCm torch build links against system OpenMPI (libmpi.so.40 /
# libmpi_cxx.so.40), which most container base images do not ship. Debian
# and Ubuntu <24.04 package this as libopenmpi3; Ubuntu 24.04's 64-bit
# time_t transition renamed it to libopenmpi3t64 with the same SONAMEs, so
# both names are tried for compatibility across base images. Best-effort:
# skips silently if apt is unavailable, if not running as root, or if the
# library is already resolvable; a failed install here just falls through
# to the existing verify_vllm_rocm gate.
ensure_openmpi_runtime() {
  command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q 'libmpi\.so\.40' && return 0
  command -v apt-get >/dev/null 2>&1 || return 0
  [ "$(id -u)" = "0" ] || { warn "libmpi.so.40 not found and not running as root; cannot apt-get install openmpi runtime"; return 0; }
  apt-get update -qq >/dev/null 2>&1 || true
  local pkg
  for pkg in libopenmpi3t64 libopenmpi3; do
    if DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$pkg" >/dev/null 2>&1; then
      log "installed ${pkg} for vLLM's OpenMPI-linked torch build"
      return 0
    fi
  done
  warn "could not install an OpenMPI runtime package (tried libopenmpi3t64, libopenmpi3); vLLM's torch import may fail on libmpi.so.40"
}

vllm_install_method_for_stack() {
  local release="$1" hip="$2" detected=""
  case "${release}:${hip}" in
    10:7.15|10:7.15.*|10.*:7.15|10.*:7.15.*) detected=source ;;
    7.2:7.2|7.2:7.2.*|7.2.*:7.2|7.2.*:7.2.*) detected=wheel ;;
    :7.2|:7.2.*) detected=wheel ;;
  esac
  if [ -z "$detected" ]; then
    echo "unsupported or conflicting ROCm stack (release=${release:-unknown}, torch HIP=${hip:-unknown})" >&2
    return 1
  fi
  case "$VLLM_INSTALL_METHOD" in
    auto) ;;
    source|wheel)
      if [ "$VLLM_INSTALL_METHOD" != "$detected" ]; then
        echo "VLLM_INSTALL_METHOD=${VLLM_INSTALL_METHOD} conflicts with detected ${detected} route" >&2
        return 1
      fi
      ;;
    *) echo "VLLM_INSTALL_METHOD must be one of: auto, source, wheel" >&2; return 1 ;;
  esac
  printf '%s\n' "$detected"
}

detect_vllm_stack() {
  local py="$1"
  "$py" - <<'PY'
import glob, os, re, sys
from importlib import metadata

releases = set()
try:
    value = metadata.version("rocm-sdk-core")
    match = re.search(r"(\d+)(?:\.(\d+))?", value)
    if match:
        releases.add(match.group(1) + (f".{match.group(2)}" if match.group(2) else ""))
except metadata.PackageNotFoundError:
    pass
for root in filter(None, (os.environ.get("ROCM_PATH"), os.environ.get("ROCM_HOME"))):
    for path in glob.glob(os.path.join(root, ".info", "version*")):
        try:
            match = re.search(r"(\d+)(?:\.(\d+))?", open(path).read())
            if match:
                releases.add(match.group(1) + (f".{match.group(2)}" if match.group(2) else ""))
        except OSError:
            pass
if len(releases) > 1:
    print(f"conflicting ROCm release evidence: {sorted(releases)}", file=sys.stderr)
    raise SystemExit(1)
try:
    import torch
    hip = getattr(torch.version, "hip", None) or ""
except Exception:
    hip = ""
print(f"{next(iter(releases), '')}|{hip}")
PY
}

route_vllm_install_method() {
  local stack release hip selected
  stack="$(detect_vllm_stack "$1")" || die "failed to detect a consistent ROCm stack for vLLM"
  release="${stack%%|*}"; hip="${stack#*|}"
  selected="$(vllm_install_method_for_stack "$release" "$hip")" || die "cannot route vLLM install safely"
  VLLM_INSTALL_METHOD="$selected"
  export VLLM_INSTALL_METHOD
  log "vLLM install route: ${selected} (release=${release:-none}, torch HIP=${hip:-unknown})"
}

check_vllm_source_python() {
  "$1" - <<'PY' || die "vLLM source install requires Python >=3.10,<3.15"
import sys
raise SystemExit(0 if (3, 10) <= sys.version_info < (3, 15) else 1)
PY
}

check_vllm_source_prereqs() {
  local tool current required arch
  for tool in git gcc g++ cmake ninja hipcc; do
    command -v "$tool" >/dev/null 2>&1 || die "${tool} is required for vLLM source install"
  done
  for tool in gcc g++ cmake; do
    required=11.3
    [ "$tool" = cmake ] && required=3.26.1
    current="$("$tool" --version | grep -oE '[0-9]+(\.[0-9]+)+' | head -1)"
    _version_ge "$current" "$required" || die "${tool} >=${required} is required (found ${current:-unknown})"
  done
  arch="${PYTORCH_ROCM_ARCH:-$(detect_rocm_gfx_arch)}"
  [ -n "$arch" ] || die "cannot detect a gfx architecture for vLLM source install"
}

vllm_overlay_is_valid() {
  [ -x "$1/bin/python" ] &&
    grep -Eqi '^[[:space:]]*include-system-site-packages[[:space:]]*=[[:space:]]*true' "$1/pyvenv.cfg"
}

inherit_vllm_base_site_packages() {
  local base_py="$1" py="$2" base_site overlay_site amdsmi_site
  base_site="$("$base_py" - <<'PY'
from pathlib import Path
import torch
print(Path(torch.__file__).resolve().parent.parent)
PY
)" || die "cannot resolve the base ROCm torch site-packages"
  overlay_site="$("$py" - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)" || die "cannot resolve the vLLM overlay site-packages"
  [ -d "$base_site" ] && [ -d "$overlay_site" ] ||
    die "base or overlay site-packages directory is missing"
  amdsmi_site="${base_site}/_rocm_sdk_core/share/amd_smi"
  {
    printf '%s\n' "$base_site"
    [ ! -d "$amdsmi_site" ] || printf '%s\n' "$amdsmi_site"
  } > "${overlay_site}/hyperloom-base-venv.pth"
}

vllm_checkout_state() {
  local root="$1" origin head
  [ -e "$root" ] || { echo new; return 0; }
  [ -d "$root/.git" ] || die "vLLM source root is an existing non-git directory: ${root}"
  origin="$(git -C "$root" remote get-url origin 2>/dev/null || true)"
  [ "$origin" = "$VLLM_REPO" ] || die "vLLM checkout origin mismatch: ${origin:-missing}"
  git -C "$root" diff --quiet && git -C "$root" diff --cached --quiet ||
    die "vLLM checkout has dirty tracked or index changes: ${root}"
  head="$(git -C "$root" rev-parse HEAD 2>/dev/null || true)"
  [ "$head" = "$VLLM_SOURCE_REF" ] && echo exact || echo update
}

ensure_vllm_checkout() {
  local root="$1" state
  state="$(vllm_checkout_state "$root")" || return $?
  [ "$state" = exact ] && { echo exact; return 0; }
  check_vllm_source_prereqs
  if [ "$state" = new ]; then
    mkdir -p "$(dirname "$root")"
    git init -q "$root"
    git -C "$root" remote add origin "$VLLM_REPO"
  fi
  git -C "$root" fetch --quiet --depth 1 origin "$VLLM_SOURCE_REF" ||
    die "failed to fetch vLLM source ref ${VLLM_SOURCE_REF}"
  git -C "$root" checkout --quiet --detach FETCH_HEAD
  [ "$(git -C "$root" rev-parse HEAD)" = "$VLLM_SOURCE_REF" ] ||
    die "vLLM checkout did not reach ${VLLM_SOURCE_REF}"
  echo updated
}

verify_vllm_source() {
  local base_py="$1" py="$2" base_info
  base_info="$("$base_py" - <<'PY'
import os, torch
print("|".join((os.path.realpath(torch.__file__), torch.__version__, torch.version.hip or "")))
PY
)" || return 1
  "$py" - "$base_info" <<'PY' || return 1
import os, sys, torch
actual = "|".join((os.path.realpath(torch.__file__), torch.__version__, torch.version.hip or ""))
if actual != sys.argv[1]:
    raise SystemExit(f"overlay torch differs from host torch: {actual} != {sys.argv[1]}")
import vllm._rocm_C  # noqa: F401
# The overlay inherits host site-packages, so `pip check` reports the host image's own conflicts; importing
# what `vllm serve` imports is the check that matters.
import vllm.entrypoints.openai.api_server  # noqa: F401
from vllm.platforms import current_platform
checker = getattr(current_platform, "is_rocm", None)
if not ((callable(checker) and checker()) or "rocm" in repr(current_platform).lower()):
    raise SystemExit("vLLM source overlay did not select ROCm")
torch.empty(1, device="cuda")
PY
}

install_vllm_from_source() {
  local base_py="$1" py="${VLLM_VENV_ROOT}/bin/python" state arch constraint_file aiter_root
  export VLLM_TARGET_DEVICE=rocm
  [[ "$VLLM_SOURCE_REF" =~ ^[0-9a-fA-F]{40}$ ]] || die "VLLM_SOURCE_REF must be a full 40-character commit SHA"
  check_vllm_source_python "$base_py"
  if [ "$CHECK_ONLY" -eq 1 ]; then
    if [ -x "$py" ] && "$py" -c "import vllm" >/dev/null 2>&1; then
      verify_vllm_source "$base_py" "$py" || die "installed vLLM source overlay failed runtime verification"
    else
      warn "vLLM source overlay is not installed (check-only)"
    fi
    return 0
  fi
  if [ "$DRY_RUN" -eq 1 ]; then
    rocm_devel_headers_present "$base_py" ||
      log "would ensure ROCm devel headers before the vLLM source build"
    log "would prepare ${VLLM_ROOT} at ${VLLM_SOURCE_REF} and build into ${VLLM_VENV_ROOT}"
    return 0
  fi
  if [ -e "$VLLM_VENV_ROOT" ] && ! vllm_overlay_is_valid "$VLLM_VENV_ROOT"; then
    die "existing VLLM_VENV_ROOT is not a system-site-packages venv: ${VLLM_VENV_ROOT}"
  fi
  aiter_root="$AITER_ROOT"
  state="$(ensure_vllm_checkout "$VLLM_ROOT")" || return $?
  if vllm_overlay_is_valid "$VLLM_VENV_ROOT"; then
    inherit_vllm_base_site_packages "$base_py" "$py"
  fi
  if [ "$state" = exact ] && vllm_overlay_is_valid "$VLLM_VENV_ROOT" &&
     verify_vllm_source "$base_py" "$py"; then
    export VLLM_ROOT FRAMEWORK_REPO_PATH="$VLLM_ROOT"
    ensure_aiter_for_python "$py" "$aiter_root"
    link_vllm_into_shared_bin "$base_py" "$py"
    log "reusing verified vLLM source overlay"
    return 0
  fi
  [ "$state" != exact ] || check_vllm_source_prereqs
  ensure_rocm_devel_headers "$base_py"
  rocm_devel_headers_present "$base_py" || die "ROCm devel headers are required for vLLM source install"
  arch="${PYTORCH_ROCM_ARCH:-$(detect_rocm_gfx_arch)}"
  [ -n "$arch" ] || die "cannot detect a gfx architecture for vLLM source install"
  if [ ! -e "$VLLM_VENV_ROOT" ]; then
    "$base_py" -m venv --system-site-packages "$VLLM_VENV_ROOT"
  fi
  inherit_vllm_base_site_packages "$base_py" "$py"
  [ -f "$VLLM_ROOT/requirements/rocm.txt" ] || die "vLLM requirements/rocm.txt is missing"
  constraint_file="$(mktemp)"
  write_rocm_torch_constraints "$base_py" "$constraint_file"
  "$py" -m pip install --no-build-isolation --constraint "$constraint_file" \
    --extra-index-url "$ROCM_SDK_INDEX_URL" \
    -r "$VLLM_ROOT/requirements/rocm.txt" ||
    { rm -f "$constraint_file"; die "failed to install vLLM ROCm source requirements"; }
  # setup.py develop leaves the dist name unknown, and vcs-versioning only consults the
  # per-distribution variable when it knows that name, so the generic one is the one that lands.
  (cd "$VLLM_ROOT" && VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH="$arch" \
    SETUPTOOLS_SCM_PRETEND_VERSION="$VLLM_PRETEND_VERSION" \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM="$VLLM_PRETEND_VERSION" \
    PIP_CONSTRAINT="$constraint_file" "$py" setup.py develop --no-deps) ||
    { rm -f "$constraint_file"; die "vLLM source build failed"; }
  rm -f "$constraint_file"
  verify_vllm_source "$base_py" "$py" || die "vLLM source install failed runtime verification"
  export VLLM_ROOT FRAMEWORK_REPO_PATH="$VLLM_ROOT"
  ensure_aiter_for_python "$py" "$aiter_root"
  link_vllm_into_shared_bin "$base_py" "$py"
  log "vLLM source install complete (${VLLM_ROOT})"
}

install_vllm_framework() {
  local py base_py py_mm constraint_file package_spec rocm_torch_ver
  base_py="$(resolve_python)" || die "no usable Python found for vLLM install"
  # Keep a vLLM the image already ships, as an importable SGLang or ATOM is kept;
  # its ROCm stack need not be one the routes below install for. It serves from
  # the base Python, so no isolated venv is made. One that also imports ATOM is
  # left to the routes below, which keep vLLM away from ATOM's plugins.
  if _py_has "$base_py" vllm && ! _py_has "$base_py" atom; then
    log "vllm already importable; skipping vLLM install"
    if [ "$FRAMEWORK_ENV" = isolated ]; then
      log "framework env: shared (vLLM is already installed in ${base_py}; the requested isolated venv is not used)"
      FRAMEWORK_ENV=shared
    fi
    if [ "$CHECK_ONLY" -eq 1 ]; then
      verify_vllm_rocm "$base_py" && log "vllm import OK (ROCm platform)"
    elif [ "$DRY_RUN" -eq 0 ]; then
      verify_vllm_rocm "$base_py" || die "vLLM in ${base_py} did not verify as a ROCm build"
    fi
    return 0
  fi
  route_vllm_install_method "$base_py" || return $?
  # The source overlay imports the base site-packages; only the wheel venv is self-contained.
  if [ "$FRAMEWORK_ENV" = shared ] || [ "$VLLM_INSTALL_METHOD" = source ]; then
    refuse_atom_beside_vllm_or_sglang "$base_py" vllm
  fi
  if [ "$VLLM_INSTALL_METHOD" = source ]; then
    if [ "$FRAMEWORK_ENV" != isolated ]; then
      die "vLLM source install requires --framework-env isolated"
      return 1
    fi
    install_vllm_from_source "$base_py"
    return $?
  fi
  assert_vllm_wheel_published "$base_py"
  if [ "$CHECK_ONLY" -eq 0 ] && [ "$DRY_RUN" -eq 0 ]; then
    ensure_openmpi_runtime
  fi
  py="$base_py"
  if [ "$FRAMEWORK_ENV" = "isolated" ]; then
    py="${VLLM_VENV_ROOT}/bin/python"
  fi
  if [ "$FRAMEWORK_ENV" = "shared" ]; then
    py_mm="$("$py" - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}")
PY
)"
  else
    py_mm="$("$base_py" - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}")
PY
)"
  fi
  case "$VLLM_VERSION" in
    *+*) package_spec="vllm==${VLLM_VERSION}" ;;
    *) package_spec="vllm==${VLLM_VERSION}+${VLLM_ROCM_VARIANT}" ;;
  esac

  log "Phase 2: installing vLLM ROCm framework layer"
  log "framework env: ${FRAMEWORK_ENV}"
  log "framework python: ${py}"
  [ "$FRAMEWORK_ENV" = "isolated" ] && log "VLLM_VENV_ROOT=${VLLM_VENV_ROOT}"
  log "VLLM_VERSION=${VLLM_VERSION}"
  log "VLLM_ROCM_VARIANT=${VLLM_ROCM_VARIANT}"
  log "VLLM_ROCM_INDEX=${VLLM_ROCM_INDEX}"

  assert_vllm_glibc_compatible

  if [ "$CHECK_ONLY" -eq 1 ]; then
    if [ "$FRAMEWORK_ENV" = "isolated" ] && [ ! -x "$py" ]; then
      warn "vllm isolated env missing (check-only; would create ${VLLM_VENV_ROOT} and install ${package_spec})"
    elif _py_has "$py" vllm; then
      verify_vllm_rocm "$py" && log "vllm import OK (ROCm platform)"
    else
      warn "vllm missing (check-only; would install ${package_spec} from ${VLLM_ROCM_INDEX})"
    fi
    return 0
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    if [ "$py_mm" != "3.12" ]; then
      warn "vLLM ROCm wheels require Python 3.12; current Python is ${py_mm}"
    fi
    if [ "$FRAMEWORK_ENV" = "isolated" ]; then
      log "would create/update isolated vLLM venv at ${VLLM_VENV_ROOT}"
      log "would pin ROCm torch from ${VLLM_ROCM_INDEX}/torch/ before installing vLLM"
      log "would run: ${py} -m pip install --upgrade --extra-index-url ${VLLM_ROCM_INDEX} ${package_spec}"
    else
      log "would write ROCm torch/triton constraints"
      log "would run: ${py} -m pip install --upgrade --constraint <rocm-constraints> --extra-index-url ${VLLM_ROCM_INDEX} ${package_spec}"
    fi
    log "would verify vLLM reports a ROCm platform after install"
    return 0
  fi

  [ "$py_mm" = "3.12" ] || die "vLLM ROCm wheels require Python 3.12; current Python is ${py_mm}"
  if [ "$FRAMEWORK_ENV" = "isolated" ]; then
    mkdir -p "$(dirname "$VLLM_VENV_ROOT")"
    if [ ! -x "$py" ]; then
      "$base_py" -m venv "$VLLM_VENV_ROOT"
    fi
    "$py" -m pip install --upgrade pip wheel setuptools
    # Pin the ROCm torch first so the vLLM install below cannot fall back to a
    # CUDA torch from PyPI. The snapshot torch carries a local version tag (e.g.
    # +git<sha>) that PyPI lacks, so an exact pin forces the ROCm build; vLLM then
    # reuses the already-satisfied torch.
    rocm_torch_ver="$("$py" - "$VLLM_ROCM_INDEX" <<'PY'
import re, sys, urllib.request, urllib.error

base = sys.argv[1].rstrip("/") + "/torch/"
try:
    html = urllib.request.urlopen(base, timeout=30).read().decode()
except urllib.error.HTTPError as e:
    print("index unreachable: HTTP %s at %s" % (e.code, base), file=sys.stderr)
    raise SystemExit(0)
except Exception as e:
    print("index unreachable: %s at %s" % (e, base), file=sys.stderr)
    raise SystemExit(0)
# Match the plain "+local" form (e.g. 2.10.0+git8514f05); URL-encoded %2B
# anchors are skipped so the pinned spec stays pip-usable.
matches = re.findall(r"torch-([0-9][0-9A-Za-z.]*\+[0-9A-Za-z.]+)-cp", html)
if not matches:
    print("index reachable but no torch wheel matched at %s" % base, file=sys.stderr)
print(matches[-1] if matches else "")
PY
)"
    if [ -n "$rocm_torch_ver" ]; then
      log "pinning isolated ROCm torch==${rocm_torch_ver}"
      "$py" -m pip install --upgrade --extra-index-url "$VLLM_ROCM_INDEX" "torch==${rocm_torch_ver}" \
        || die "failed to install ROCm torch==${rocm_torch_ver} into ${VLLM_VENV_ROOT}"
    else
      die "could not resolve a ROCm torch version from ${VLLM_ROCM_INDEX}/torch/"
    fi
    if ! "$py" -m pip install --upgrade \
      --extra-index-url "$VLLM_ROCM_INDEX" \
      "$package_spec"; then
      die "vLLM isolated install failed. Try a VLLM_VERSION/VLLM_ROCM_VARIANT available from ${VLLM_ROCM_INDEX}."
    fi
    verify_vllm_rocm "$py" || die "vLLM isolated install completed but did not verify as a ROCm build"
    # Isolated venv holds `vllm` only under $VLLM_VENV_ROOT/bin, but a bare
    # `vllm serve` under a PATH that lists the shared venv bin only must find it. Symlink the isolated vllm into the shared
    # bin so `which vllm` resolves; its shebang keeps using the isolated python.
    link_vllm_into_shared_bin "$base_py" "$py"
    log "vLLM framework install complete (isolated: ${VLLM_VENV_ROOT})"
    return 0
  fi

  constraint_file="$(mktemp)"
  write_rocm_torch_constraints "$py" "$constraint_file"
  if ! "$py" -m pip install --upgrade \
    --constraint "$constraint_file" \
    --extra-index-url "$VLLM_ROCM_INDEX" \
    "$package_spec"; then
    rm -f "$constraint_file"
    die "vLLM install failed; ROCm torch/triton constraints prevented an unsafe dependency change. Try a VLLM_VERSION/VLLM_ROCM_VARIANT matching the installed ROCm torch, or install vLLM in a separate environment."
  fi
  rm -f "$constraint_file"
  if ! verify_vllm_rocm "$py"; then
    "$py" -m pip uninstall -y vllm >/dev/null 2>&1 || true
    die "vLLM installed but did not verify as a ROCm build; removed vllm package"
  fi
  log "vLLM framework install complete"
}

# Dispatch the optional bare-metal framework installer.
install_requested_framework() {
  case "$INSTALL_FRAMEWORK" in
    none) log "Phase 2: framework install skipped (--install-framework none)" ;;
    sglang) install_sglang_framework ;;
    vllm) install_vllm_framework ;;
    atom) install_atom_framework ;;
  esac
}

# Re-read framework env persisted by a prior setup run so re-runs with
# --install-framework none probe and persist the same interpreter/venv.
restore_persisted_framework_env() {
  if [ -z "$_FRAMEWORK_ENV_WAS_SET" ]; then
    local saved_fw
    saved_fw="$(read_dotenv_var HYPERLOOM_FRAMEWORK_ENV)"
    if [ -n "$saved_fw" ]; then
      FRAMEWORK_ENV="$saved_fw"
      log "restored framework env from .env (${FRAMEWORK_ENV})"
    elif [ "$INSTALL_FRAMEWORK" = "vllm" ]; then
      FRAMEWORK_ENV="isolated"
      log "vLLM selected; defaulting to isolated framework env"
    fi
  fi
  if [ -z "${_VLLM_VENV_ROOT_WAS_SET:-}" ]; then
    local saved_root
    saved_root="$(read_dotenv_var VLLM_VENV_ROOT)"
    if [ -n "$saved_root" ]; then
      VLLM_VENV_ROOT="$saved_root"
    fi
  fi
  return 0
}

read_dotenv_var() {
  local name="$1" value
  [ -f "$DOTENV" ] || return 0
  # A .env that keeps no credentials lends none, and one another account can write lends only what install.sh's
  # loader takes from it (runtime_env_dotenv_lent): that account would otherwise choose the gateway this account's
  # key goes to, the interpreter it runs or the repository and index it installs from.
  if [ -n "${DOTENV_CREDENTIALS_ELSEWHERE:-}" ] &&
     [[ " $RUNTIME_ENV_DOTENV_CREDENTIAL_KEYS $RUNTIME_ENV_DOTENV_RETIRED_CREDENTIAL_KEYS " == *" $name "* ]]; then
    return 0
  fi
  # `|| true` keeps a no-match grep from tripping pipefail/set -e when this is
  # used inside a ${VAR:-$(read_dotenv_var ...)} default expansion.
  value="$({ grep -E "^[[:space:]]*(export[[:space:]]+)?${name}=" "$DOTENV" 2>/dev/null || true; } | tail -n 1 \
    | sed -E "s/^[[:space:]]*(export[[:space:]]+)?${name}=//; s/^[\"']//; s/[\"']$//")"
  if [ -n "${DOTENV_NOT_PRIVATE:-}" ] && [ -n "$value" ] && ! runtime_env_dotenv_lent "$name" "$value"; then
    return 0
  fi
  [ -z "$value" ] || printf '%s\n' "$value"
}

# Before each write of a .env another account can write (DOTENV_NOT_PRIVATE): remove what it would not lend
# (runtime_env_keep_lent_dotenv_lines), so the write, which leaves a file of this account's that a later reader may
# find private, never keeps a line another account planted, nor one it appends before the write: the file it leaves
# is 0600.
keep_lent_dotenv_lines() {
  [ -n "${DOTENV_NOT_PRIVATE:-}" ] || return 0
  runtime_env_keep_lent_dotenv_lines "$DOTENV" ||
    die "${DOTENV}, which another account can write (${DOTENV_NOT_PRIVATE}), could not be rid of what it does not lend; remove those lines by hand"
}

# Upsert KEY=VALUE into .env, matching an optional leading-whitespace / export
# prefix so a pre-existing line is replaced (never duplicated). Pure-bash.
upsert_dotenv_var() {
  local key="$1" value="$2" tmp found=0 line stripped
  # A .env another account can write lends only what runtime_env_dotenv_lent allows, so nothing else is written there.
  if [ -n "${DOTENV_NOT_PRIVATE:-}" ] && ! runtime_env_dotenv_lent "$key" "$value"; then
    warn "${key} is not written to ${DOTENV}, which another account can write (${DOTENV_NOT_PRIVATE}); export it in the shell that runs hyperloom"
    return 0
  fi
  keep_lent_dotenv_lines
  tmp="$(mktemp)"
  if [ -f "$DOTENV" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
      stripped="${line#"${line%%[![:space:]]*}"}"
      stripped="${stripped#export }"
      case "$stripped" in
        "${key}="*) printf '%s=%s\n' "$key" "$value" >> "$tmp"; found=1 ;;
        *) printf '%s\n' "$line" >> "$tmp" ;;
      esac
    done < "$DOTENV"
  fi
  [ "$found" -eq 0 ] && printf '%s=%s\n' "$key" "$value" >> "$tmp"
  mv "$tmp" "$DOTENV"
  chmod 600 "$DOTENV" 2>/dev/null || true
}

remove_dotenv_var() {
  local key="$1" tmp line stripped
  [ -f "$DOTENV" ] || return 0
  keep_lent_dotenv_lines
  [ -f "$DOTENV" ] || return 0
  tmp="$(mktemp)"
  while IFS= read -r line || [ -n "$line" ]; do
    stripped="${line#"${line%%[![:space:]]*}"}"
    stripped="${stripped#export }"
    case "$stripped" in
      "${key}="*) ;;
      *) printf '%s\n' "$line" >> "$tmp" ;;
    esac
  done < "$DOTENV"
  mv "$tmp" "$DOTENV"
  chmod 600 "$DOTENV" 2>/dev/null || true
}

# 1 when the Anthropic and OpenAI sides are two protocols of ONE gateway, so
# the OpenAI side must survive the otherwise "Anthropic-only" .env cleanup.
# Decided in resolve_credentials from the resolved URLs.
DUAL_PROTOCOL_GATEWAY=0

# Return the authority (host[:port]) of a URL, or the empty string.
url_authority() {
  local rest="${1#*://}"
  printf '%s' "${rest%%/*}"
}

# Resolve the Anthropic entrypoint (plus the OpenAI side of a dual-protocol
# gateway). Mirrors runtime credential validation.
resolve_credentials() {
  log "Phase 3: credentials"
  local anthropic_key anthropic_token anthropic_url
  local oauth_token dv_oauth_token
  local dv_anthropic_key dv_anthropic_token dv_anthropic_url dv_codex_secret dv_codex_url
  local setup_env_authoritative=0 anthropic_only=0

  if [ ! -f "$DOTENV" ] && [ "$CHECK_ONLY" -eq 0 ] && [ "$DRY_RUN" -eq 0 ]; then
    if [ -f "$ENV_TEMPLATE" ]; then
      cp "$ENV_TEMPLATE" "$DOTENV"; chmod 600 "$DOTENV" 2>/dev/null || true
      log "created ${DOTENV} from .env.template"
    else
      warn "no .env and no .env.template at ${ENV_TEMPLATE}; expecting LLM credentials from shell env"
    fi
  fi

  # A .env that keeps no credentials: they come from the shell or this container's kernel-agent env file, as
  # install.sh's preflight_load_dotenv takes them.
  if [ -n "${DOTENV_CREDENTIALS_ELSEWHERE:-}" ] && [ -n "${KERNEL_AGENT_ENV_FILE:-}" ]; then
    if ! runtime_env_load_kernel_agent_credentials "$KERNEL_AGENT_ENV_FILE"; then
      warn "credentials not taken from ${KERNEL_AGENT_ENV_FILE}; export them in this shell"
    elif [ "$RUNTIME_ENV_CREDENTIALS_LOADED" -gt 0 ]; then
      log "loaded ${RUNTIME_ENV_CREDENTIALS_LOADED} missing credential(s) from ${KERNEL_AGENT_ENV_FILE} (env wins): ${DOTENV} keeps none, as ${DOTENV_CREDENTIALS_ELSEWHERE}"
    fi
  fi

  # .env fallbacks (used only for values missing from process env).
  dv_anthropic_key="$(read_dotenv_var ANTHROPIC_API_KEY || true)"
  dv_anthropic_token="$(read_dotenv_var ANTHROPIC_AUTH_TOKEN || true)"
  dv_oauth_token="$(read_dotenv_var CLAUDE_CODE_OAUTH_TOKEN || true)"
  dv_anthropic_url="$(read_dotenv_var ANTHROPIC_BASE_URL || true)"
  dv_codex_secret="$(read_dotenv_var OPENAI_API_KEY || true)"
  dv_codex_url="$(read_dotenv_var OPENAI_BASE_URL || true)"
  if [ "${HYPERLOOM_SETUP_ENV_AUTHORITATIVE:-}" = "1" ]; then
    setup_env_authoritative=1
  fi
  if [ "$setup_env_authoritative" -eq 1 ]; then
    if [ -n "$dv_anthropic_key" ] || [ -n "$dv_anthropic_token" ] || [ -n "$dv_oauth_token" ] || [ -n "$dv_anthropic_url" ]; then
      # A complete, distinct OpenAI route is intentional even when it lives on
      # another host. Only infer Anthropic-only mode for a stale/absent route.
      if [ -z "$dv_codex_url" ] || [ -z "$dv_codex_secret" ] || [ "$dv_codex_url" = "$dv_anthropic_url" ]; then
        anthropic_only=1
      fi
    fi
  fi

  # Precedence: process env > .env.
  anthropic_key="${ANTHROPIC_API_KEY:-$dv_anthropic_key}"
  anthropic_token="${ANTHROPIC_AUTH_TOKEN:-$dv_anthropic_token}"
  oauth_token="${CLAUDE_CODE_OAUTH_TOKEN:-$dv_oauth_token}"
  anthropic_url="${ANTHROPIC_BASE_URL:-$dv_anthropic_url}"

  # A gateway with two routes can share a host, while two providers can use
  # separate hosts. Either complete OpenAI route survives the write-back.
  local dual_url dual_secret
  if [ "$setup_env_authoritative" -eq 0 ]; then
    dual_url="${OPENAI_BASE_URL:-$(read_dotenv_var OPENAI_BASE_URL || true)}"
    dual_secret="${OPENAI_API_KEY:-$(read_dotenv_var OPENAI_API_KEY || true)}"
  else
    # .env is the source of truth the operator just confirmed, so an ambient
    # shell value is not allowed to keep a stale OpenAI side alive.
    dual_url="$dv_codex_url"
    dual_secret="$dv_codex_secret"
  fi
  # Same host but a DIFFERENT path: two protocol routes of one gateway. An
  # identical URL on both sides is a stale copy, not a second protocol -- the
  # OpenAI SDK would append /chat/completions to an Anthropic base.
  DUAL_PROTOCOL_GATEWAY=0
  if [ -n "$anthropic_url" ] && [ -n "$dual_url" ] && [ "$dual_url" != "$anthropic_url" ] \
     && [ "$(url_authority "$anthropic_url")" = "$(url_authority "$dual_url")" ]; then
    DUAL_PROTOCOL_GATEWAY=1
    export OPENAI_BASE_URL="$dual_url"
    [ -n "$dual_secret" ] && export OPENAI_API_KEY="$dual_secret"
  fi

  # In the interactive setup flow, .env is the source of truth the user just
  # confirmed. Clear stale OpenAI credentials only for Anthropic-only mode;
  # complete OpenAI routes on either the same or a different host must survive.
  if [ "$anthropic_only" -eq 1 ]; then
    unset LLM_GATEWAY_KEY
    if [ "$DUAL_PROTOCOL_GATEWAY" -eq 0 ]; then
      unset OPENAI_API_KEY OPENAI_BASE_URL OPENAI_CUSTOM_HEADERS
      # Clear the resolved copies too, so the codex acceptance below reads the scrubbed state and not a stale local.
      dual_url=""; dual_secret=""
    fi
  fi

  if [ -z "$anthropic_key" ] && [ -z "$anthropic_token" ] && [ -z "$oauth_token" ] && is_interactive; then
    read -rsp "[install-baremetal] Enter Anthropic API key (or leave blank if already configured): " anthropic_key; echo >&2
  fi

  # The CLI preflight's rules, on the values resolved above.
  local _x_conflict _x_usable
  _x_conflict="$(ANTHROPIC_API_KEY="$anthropic_key" ANTHROPIC_AUTH_TOKEN="$anthropic_token" \
    CLAUDE_CODE_OAUTH_TOKEN="$oauth_token" ANTHROPIC_BASE_URL="$anthropic_url" \
    runtime_env_llm_config credential_shape_conflict)" || die "credential check failed under PYTHON=${PYTHON:-python3}"
  if [ -n "$_x_conflict" ]; then
    if [ "$CHECK_ONLY" -eq 1 ] || [ "$DRY_RUN" -eq 1 ]; then
      warn "conflicting LLM credentials: ${_x_conflict} (continuing: --check-only / --dry-run)"
    else
      die "Conflicting LLM credentials: ${_x_conflict}. Give each side its own base URL and key, or drop the other provider's key."
    fi
  fi

  # The codex backend drives the OpenAI side on its own, which ``llm_config.has_openai_side`` and the CLI's
  # ``provider_only_mode`` both already accept, so that pair is a complete credential here and not only a rider.
  local has_openai_side=0
  if [ -n "$dual_url" ] && [ -n "$dual_secret" ]; then
    has_openai_side=1
    export OPENAI_BASE_URL="$dual_url"
    export OPENAI_API_KEY="$dual_secret"
  fi
  _x_usable="$(ANTHROPIC_API_KEY="$anthropic_key" ANTHROPIC_AUTH_TOKEN="$anthropic_token" \
    CLAUDE_CODE_OAUTH_TOKEN="$oauth_token" ANTHROPIC_BASE_URL="$anthropic_url" OPENAI_API_KEY="$dual_secret" \
    runtime_env_llm_config has_usable_provider_side)" || die "credential check failed under PYTHON=${PYTHON:-python3}"
  if [ "$_x_usable" != True ]; then
    if [ "$CHECK_ONLY" -eq 1 ] || [ "$DRY_RUN" -eq 1 ]; then
      warn "LLM credentials not fully resolved (continuing: --check-only / --dry-run)"
    else
      die "no usable LLM endpoint: for the claude backend configure ANTHROPIC_API_KEY/ANTHROPIC_AUTH_TOKEN (with ANTHROPIC_BASE_URL unless it is Anthropic's own), a Claude subscription token (CLAUDE_CODE_OAUTH_TOKEN) or CLAUDE_CODE_USE_BEDROCK; for the codex backend configure OPENAI_API_KEY (with OPENAI_BASE_URL unless it is OpenAI's own). A dual-protocol gateway serves both sides from one host and sets all four."
    fi
  fi

  # Export resolved credentials and persist them to .env for the downstream
  # install.sh and the session's preflight.
  [ -n "$anthropic_key" ] && export ANTHROPIC_API_KEY="$anthropic_key"
  [ -n "$anthropic_token" ] && export ANTHROPIC_AUTH_TOKEN="$anthropic_token"
  # Subscription token stays in its own variable; mirroring it into an API-key
  # slot would move the run onto API billing.
  [ -n "$oauth_token" ] && export CLAUDE_CODE_OAUTH_TOKEN="$oauth_token"
  [ -n "$anthropic_url" ] && export ANTHROPIC_BASE_URL="$anthropic_url"

  # Persist resolved values to .env (skip on check-only / dry-run).
  if [ "$CHECK_ONLY" -eq 0 ] && [ "$DRY_RUN" -eq 0 ] && [ -n "${DOTENV_CREDENTIALS_ELSEWHERE:-}" ]; then
    persist_credentials_elsewhere "${anthropic_key:-$anthropic_token}" "$anthropic_url" "$oauth_token" \
      "$DUAL_PROTOCOL_GATEWAY" "$has_openai_side"
  elif [ "$CHECK_ONLY" -eq 0 ] && [ "$DRY_RUN" -eq 0 ]; then
    local persist_anthropic_key="${anthropic_key:-$anthropic_token}"
    if [ -n "$persist_anthropic_key" ]; then
      upsert_dotenv_var ANTHROPIC_API_KEY "$persist_anthropic_key"
    else
      remove_dotenv_var ANTHROPIC_API_KEY
    fi
    if [ -n "$anthropic_url" ]; then
      upsert_dotenv_var ANTHROPIC_BASE_URL "$anthropic_url"
    else
      remove_dotenv_var ANTHROPIC_BASE_URL
    fi
    # Persisted under its own key, never folded into an API-key slot.
    if [ -n "$oauth_token" ]; then
      upsert_dotenv_var CLAUDE_CODE_OAUTH_TOKEN "$oauth_token"
    else
      remove_dotenv_var CLAUDE_CODE_OAUTH_TOKEN
    fi
    if [ "$DUAL_PROTOCOL_GATEWAY" -eq 1 ] || [ "$has_openai_side" -eq 1 ]; then
      [ -n "${OPENAI_BASE_URL:-}" ] && upsert_dotenv_var OPENAI_BASE_URL "$OPENAI_BASE_URL"
      [ -n "${OPENAI_API_KEY:-}" ] && upsert_dotenv_var OPENAI_API_KEY "$OPENAI_API_KEY"
      [ -n "${CLAUDE_MODEL:-}" ] && upsert_dotenv_var CLAUDE_MODEL "$CLAUDE_MODEL"
      [ -n "${CODEX_MODEL:-}" ] && upsert_dotenv_var CODEX_MODEL "$CODEX_MODEL"
    elif [ "$anthropic_only" -eq 1 ]; then
      # Anthropic-only deployment: scrub the other provider's entries. The
      # custom header belongs to that side, so it leaves with its URL and key --
      # a complete second route takes the branch above and keeps all three.
      remove_dotenv_var OPENAI_API_KEY
      remove_dotenv_var OPENAI_BASE_URL
      remove_dotenv_var OPENAI_CUSTOM_HEADERS
    fi
    remove_dotenv_var LLM_GATEWAY_KEY
    remove_dotenv_var ANTHROPIC_AUTH_TOKEN
    # Legacy gateway key: not read, purged if present.
    remove_dotenv_var SAFE_API_KEY
    log "credentials written to ${DOTENV}"
  fi
}

# resolve_credentials' write for a checkout whose .env keeps no credentials (DOTENV_CREDENTIALS_ELSEWHERE), as
# install_agent_tools.sh write_env_file keeps them: the Anthropic key ($1), URL ($2) and subscription token ($3) go to
# this container's kernel-agent env file alone, those an earlier install or the operator left in .env (with their
# retired spellings) are removed, and .env says where they are (HYPERLOOM_DOTENV_CREDENTIALS). The OpenAI key, which
# the kernel-agent env file does not carry, is not written anywhere: the shell keeps it. $4 and $5 are
# DUAL_PROTOCOL_GATEWAY and has_openai_side.
persist_credentials_elsewhere() {
  [ -n "$KERNEL_AGENT_ENV_FILE" ] || die "no kernel-agent env file to keep the credentials in; set USER_DATA_PATH"
  keep_lent_dotenv_lines
  runtime_env_remove_dotenv_credentials "$DOTENV" ||
    die "the credentials in ${DOTENV} could not be removed, and it keeps none (${DOTENV_CREDENTIALS_ELSEWHERE}); remove them by hand"
  runtime_env_write_kernel_agent_credentials "$KERNEL_AGENT_ENV_FILE" "ANTHROPIC_API_KEY=$1" "ANTHROPIC_BASE_URL=$2" \
    "CLAUDE_CODE_OAUTH_TOKEN=$3" || die "the credentials could not be written to ${KERNEL_AGENT_ENV_FILE}"
  upsert_dotenv_var HYPERLOOM_DOTENV_CREDENTIALS kernel-agent-env
  if [ "$4" -eq 1 ] || [ "$5" -eq 1 ]; then
    [ -n "${OPENAI_BASE_URL:-}" ] && upsert_dotenv_var OPENAI_BASE_URL "$OPENAI_BASE_URL"
    [ -n "${CLAUDE_MODEL:-}" ] && upsert_dotenv_var CLAUDE_MODEL "$CLAUDE_MODEL"
    [ -n "${CODEX_MODEL:-}" ] && upsert_dotenv_var CODEX_MODEL "$CODEX_MODEL"
    [ -z "${OPENAI_API_KEY:-}" ] ||
      warn "OPENAI_API_KEY is not written to ${DOTENV}, which keeps no credentials; keep it exported in the shell that runs hyperloom"
  fi
  remove_dotenv_var LLM_GATEWAY_KEY
  log "credentials kept out of ${DOTENV}, which keeps none (${DOTENV_CREDENTIALS_ELSEWHERE}): they are in ${KERNEL_AGENT_ENV_FILE} alone"
}

# vLLM gates every aiter kernel behind VLLM_ROCM_USE_AITER and defaults it off,
# unlike the SGLang images that ship SGLANG_USE_AITER pre-set.
enable_vllm_aiter_when_available() {
  local framework="$1" py
  [ "$framework" = vllm ] || return 0
  if [ "$FRAMEWORK_ENV" = "isolated" ] && [ -x "${VLLM_VENV_ROOT}/bin/python" ]; then
    py="${VLLM_VENV_ROOT}/bin/python"
  else
    py="$(resolve_python 2>/dev/null)" || return 0
  fi
  # Turning the gate on without a matching aiter fails at serve time, so a
  # missing module leaves vLLM on its built-in kernels instead.
  if [ -z "$py" ] || ! "$py" -c "import aiter" >/dev/null 2>&1; then
    warn "aiter is not importable for vLLM; leaving VLLM_ROCM_USE_AITER unset"
    return 0
  fi
  upsert_dotenv_var VLLM_ROCM_USE_AITER "${VLLM_ROCM_USE_AITER:-1}"
}

# Persist bare-metal runtime env to .env (single source of truth). PATH-class
# values are NOT written here.
write_runtime_dotenv() {
  if [ "$DRY_RUN" -eq 1 ] || [ "$CHECK_ONLY" -eq 1 ]; then log "would update runtime env: ${DOTENV}"; return 0; fi
  # FRAMEWORK for downstream demo skills; empty when none is importable. A stale
  # value from an earlier install on a re-imaged host would point the skills at
  # an engine that is no longer there, so drop it rather than leave it behind.
  local detected_framework; detected_framework="$(resolve_installed_framework)"
  if [ -n "$detected_framework" ]; then
    log "detected serving framework: ${detected_framework}"
    upsert_dotenv_var FRAMEWORK "$detected_framework"
  else
    warn "no serving framework detected; clearing FRAMEWORK in ${DOTENV}"
    remove_dotenv_var FRAMEWORK
  fi

  upsert_dotenv_var USER_DATA_PATH "$USER_DATA_PATH"
  [ -n "${PYTHON:-}" ] && upsert_dotenv_var PYTHON "$PYTHON"
  [ -n "${HYPERLOOM_FORCE_PYTHON:-}" ] && upsert_dotenv_var HYPERLOOM_FORCE_PYTHON "$HYPERLOOM_FORCE_PYTHON"
  [ -n "${VIRTUAL_ENV:-}" ] && upsert_dotenv_var VIRTUAL_ENV "$VIRTUAL_ENV"
  [ -n "${ROCM_PATH:-}" ] && upsert_dotenv_var ROCM_PATH "$ROCM_PATH"
  [ -n "${HIP_PATH:-}" ] && upsert_dotenv_var HIP_PATH "$HIP_PATH"
  [ -n "${SGLANG_ROCM_EXTRA:-}" ] && upsert_dotenv_var SGLANG_ROCM_EXTRA "$SGLANG_ROCM_EXTRA"
  [ -n "${SGLANG_ROCM_PYPI_VERSION:-}" ] && upsert_dotenv_var SGLANG_ROCM_PYPI_VERSION "$SGLANG_ROCM_PYPI_VERSION"
  [ -n "${AITER_REF:-}" ] && upsert_dotenv_var AITER_REF "$AITER_REF"
  [ -n "${SGLANG_USE_AITER:-}" ] && upsert_dotenv_var SGLANG_USE_AITER "$SGLANG_USE_AITER"
  enable_vllm_aiter_when_available "$detected_framework"
  upsert_dotenv_var HYPERLOOM_FRAMEWORK_ENV "$FRAMEWORK_ENV"
  if [ "$FRAMEWORK_ENV" = "isolated" ] && [ "$INSTALL_FRAMEWORK" = "vllm" ]; then
    upsert_dotenv_var VLLM_VENV_ROOT "$VLLM_VENV_ROOT"
    upsert_dotenv_var VLLM_PYTHON "${VLLM_VENV_ROOT}/bin/python"
    if [ "$VLLM_INSTALL_METHOD" = "source" ]; then
      upsert_dotenv_var VLLM_ROOT "$VLLM_ROOT"
      upsert_dotenv_var FRAMEWORK_REPO_PATH "$FRAMEWORK_REPO_PATH"
      upsert_dotenv_var VLLM_TARGET_DEVICE "$VLLM_TARGET_DEVICE"
    fi
  fi
  log "updated ${DOTENV} with bare-metal runtime env"
}

main() {
  # Asked before any write below, which replaces .env with a file of this account's.
  DOTENV_NOT_PRIVATE="$(runtime_env_dotenv_not_private "$DOTENV")"
  if [ -n "$DOTENV_NOT_PRIVATE" ]; then
    DOTENV_CREDENTIALS_ELSEWHERE="another account can write it (${DOTENV_NOT_PRIVATE})"
  elif [ "${HYPERLOOM_DOTENV_CREDENTIALS:-$(read_dotenv_var HYPERLOOM_DOTENV_CREDENTIALS)}" = kernel-agent-env ]; then
    DOTENV_CREDENTIALS_ELSEWHERE="it carries HYPERLOOM_DOTENV_CREDENTIALS=kernel-agent-env"
  fi
  restore_persisted_framework_env
  case "$FRAMEWORK_ENV" in
    shared|isolated) ;;
    *) die "FRAMEWORK_ENV must be one of: shared, isolated" ;;
  esac
  if [ "$FRAMEWORK_ENV" = "isolated" ] && { [ "$INSTALL_FRAMEWORK" = "sglang" ] || [ "$INSTALL_FRAMEWORK" = "atom" ]; }; then
    die "--framework-env isolated is currently supported for vLLM only"
  fi

  local user_data dotenv_user_data root_declaration readonly_root=0
  # Precedence: --user-data-path > process env > .env > default. A readonly
  # platform root must also agree with the selected CLI/dotenv workspace.
  dotenv_user_data="$(read_dotenv_var USER_DATA_PATH)"
  root_declaration="$(declare -p USER_DATA_PATH 2>/dev/null || true)"
  if [[ "$root_declaration" =~ ^declare\ -[^[:space:]]*r[^[:space:]]*\  ]]; then
    readonly_root=1
    user_data="${USER_DATA_PATH_ARG:-${dotenv_user_data:-${USER_DATA_PATH:-}}}"
    [ "${USER_DATA_PATH:-}" = "$user_data" ] || die "readonly USER_DATA_PATH conflicts with the selected workspace root"
  else
    user_data="${USER_DATA_PATH_ARG:-${USER_DATA_PATH:-$dotenv_user_data}}"
  fi
  user_data="${user_data:-$(runtime_env_default_workspace_root)}"
  if [ "${USER_DATA_PATH:-}" != "$user_data" ]; then
    [ "$readonly_root" -eq 0 ] || die "readonly USER_DATA_PATH conflicts with the selected workspace root"
    USER_DATA_PATH="$user_data"
  fi
  export USER_DATA_PATH
  if [ -n "$DOTENV_CREDENTIALS_ELSEWHERE" ]; then
    # The file install.sh writes for this workspace (runtime_env_derive_runtime_paths), derived in a subshell so
    # nothing else here changes.
    KERNEL_AGENT_ENV_FILE="$(runtime_env_derive_runtime_paths && printf '%s' "$KERNEL_AGENT_ENV")"
  fi

  log "REPO_ROOT=${REPO_ROOT}"
  log "USER_DATA_PATH=${USER_DATA_PATH}"
  [ "$DRY_RUN" -eq 1 ] && log "mode: dry-run"
  [ "$CHECK_ONLY" -eq 1 ] && log "mode: check-only"

  local py_for_env
  if py_for_env="$(resolve_python 2>/dev/null)"; then
    export_virtualenv_for_python "$py_for_env"
    export_rocm_sdk_toolchain_root "$py_for_env"
  fi

  if [ "$SKIP_BASE_CHECK" -eq 1 ]; then
    warn "skipping Phase 1 base preflight (--skip-base-check)"
  else
    base_preflight
  fi

  install_requested_framework
  if [ "$INSTALL_FRAMEWORK" != "none" ] && [ "$SKIP_BASE_CHECK" -eq 0 ]; then
    base_preflight
  fi

  resolve_credentials

  write_runtime_dotenv

  if [ "$DRY_RUN" -eq 1 ]; then log "done (dry-run: no changes made)"; return 0; fi
  if [ "$CHECK_ONLY" -eq 1 ]; then log "done (check-only: verification pass complete)"; return 0; fi

  log "install complete"
}

main "$@"

#!/bin/bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# Build the runtime (tool library, marker library) and the probe program.
#   RUPPELL_BUILD     output directory (default runtime/build)
#   RUPPELL_PLATFORM  rocm (the default)
#   ROCM_PATH         ROCm install (default /opt/rocm)
#   RUPPELL_ARCH      GPU arch (default: the first gfx target on this node)
#   RUPPELL_BUILD_PROBES  0: skip the test programs (graph_probe), which a host's build does not need
#   RUPPELL_BUILD_CPU_OPS 0: skip the CPU op library (built when PYTHON, default python3, has torch)
#   RUPPELL_BUILD_STRICT  1: more compiler warnings (-Wextra)
# `python -m ruppell build` finds the toolchain, calls this script, and writes build.json beside what it built.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ROCM=${ROCM_PATH:-/opt/rocm}
B=${RUPPELL_BUILD:-$ROOT/runtime/build}
PROBES=${RUPPELL_BUILD_PROBES:-1}
WARN="-Wall -Wno-unused-function"
[ "${RUPPELL_BUILD_STRICT:-0}" = 1 ] && WARN="$WARN -Wextra"
RUPPELL_PLATFORM=${RUPPELL_PLATFORM:-rocm}
if [ "$RUPPELL_PLATFORM" != rocm ]; then
    echo "ruppell build: RUPPELL_PLATFORM=$RUPPELL_PLATFORM: want rocm" >&2
    exit 2
fi
mkdir -p "$B"
# A manifest in the output directory (build.json, which `python -m ruppell build` writes) names the files of the
# build that made it, and `ruppell run` holds the libraries to it. This script is about to replace them, so the
# manifest goes first: left there, the next launch would refuse the new libraries as changed since the build.
# `ruppell build` writes a new manifest when this script is done; this script alone leaves none.
rm -f "$B/build.json" "$B/DIGESTS"

# The commit: from git when ROOT is a checkout of its own (not a copy inside another repository's),
# else from .commit, which `git archive` fills in (export-subst) and a hand copy writes; else unknown.
if [ "$(git -C "$ROOT" rev-parse --show-toplevel 2>/dev/null)" = "$(cd "$ROOT" && pwd -P)" ]; then
    git -C "$ROOT" rev-parse HEAD > "$B/COMMIT"
elif grep -qE '^[0-9a-f]{40}$' "$ROOT/.commit" 2>/dev/null; then
    head -1 "$ROOT/.commit" > "$B/COMMIT"
else
    echo unknown > "$B/COMMIT"
    echo "ruppell build: no commit known (no git checkout of its own, no filled .commit)" >&2
fi
# What the tool library says it is (runtime/src/build_info.h): the package's version and this commit, which
# `ruppell run` holds against its own before it starts a command.
VERSION=$(sed -n 's/^__version__ = "\([0-9A-Za-z.+-]*\)".*/\1/p' "$ROOT/python/ruppell/__init__.py" | head -1)
BUILD_INFO="-DRUPPELL_TOOL_VERSION=\"${VERSION:-unknown}\" -DRUPPELL_TOOL_COMMIT=\"$(cat "$B/COMMIT")\""

# The CPU op library, for the CPU op tree (on by default), against the torch of PYTHON (default python3) when
# it has one: so build in the traced program's environment. Without the library the tree is off in every
# process, with a line that says why. RUPPELL_BUILD_CPU_OPS=0 skips it; a failure here leaves the rest built.
# It takes about as long as everything else, so it is built beside it.
cpu_ops() {
    if "${PYTHON:-python3}" -c 'import torch' >/dev/null 2>&1; then
        RUPPELL_BUILD="$B" bash "$ROOT/runtime/build_cpu_ops.sh" ||
            echo "ruppell build: the CPU op library failed to build; the CPU op tree will be off" >&2
    else
        echo "ruppell build: no torch in ${PYTHON:-python3}: the CPU op library is not built" \
            "(runtime/build_cpu_ops.sh with the traced program's python)" >&2
    fi
}
[ "${RUPPELL_BUILD_CPU_OPS:-1}" = 0 ] || cpu_ops &

if [ "$RUPPELL_PLATFORM" = rocm ]; then
    ARCH=${RUPPELL_ARCH:-$("$ROCM/bin/rocm_agent_enumerator" 2>/dev/null | grep -m1 '^gfx' || echo gfx950)}
    echo "ruppell build: rocm=$(cat "$ROCM/.info/version" 2>/dev/null) arch=$ARCH out=$B"
    CXXFLAGS="-std=c++17 -O2 -g -fPIC $WARN -D__HIP_PLATFORM_AMD__ -I$ROCM/include -I$ROOT/runtime/src"
    # ROCm's Python packages hold its libraries twice: one copy to run with, which torch loads by path, and one to
    # build with (ROCM_PATH). Both profiler SDKs in one process abort it, so the tool takes torch's, by an RPATH,
    # which goes before LD_LIBRARY_PATH.
    SDK_LIB=$("${PYTHON:-python3}" -c 'import rocm_sdk
print(rocm_sdk.find_libraries("rocprofiler-sdk")[0].parent)' 2>/dev/null || echo "$ROCM/lib")
    # gray_parrot.cpp: hardware counters (gray-parrot), inert unless RUPPELL_COUNTERS or
    # RUPPELL_DEVICE_COUNTERS is set
    g++ $CXXFLAGS $BUILD_INFO -shared "$ROOT/runtime/src/tool.cpp" "$ROOT/runtime/src/gray_parrot.cpp" \
        -L"$ROCM/lib" -Wl,--disable-new-dtags,-rpath,"$SDK_LIB" -lrocprofiler-sdk -lpthread -ldl \
        -o "$B/libruppell_tool.so"
    # RCCL's profiler plugin interface v4 (RUPPELL_NCCL=0 off)
    g++ -std=c++17 -O2 -g -fPIC -Wall -shared "$ROOT/runtime/src/nccl_profiler.cpp" -lpthread -ldl \
        -o "$B/libruppell_nccl_profiler.so"

    "$ROCM/bin/hipcc" -O2 -fPIC -shared --offload-arch="$ARCH" "$ROOT/runtime/src/marker.hip" \
        -o "$B/libruppell_marker.so"

    [ "$PROBES" = 0 ] || "$ROCM/bin/hipcc" -O2 --offload-arch="$ARCH" "$ROOT/tests/probes/graph_probe.hip" \
        -L"$B" -Wl,-rpath,"$B" -lruppell_marker -ldl -o "$B/graph_probe"
fi
echo "$RUPPELL_PLATFORM" > "$B/PLATFORM"
echo "$ARCH" > "$B/ARCH"

BUILT=("$B/libruppell_tool.so" "$B/libruppell_marker.so")
[ "$PROBES" = 0 ] || BUILT+=("$B/graph_probe")
sha256sum "${BUILT[@]}" | tee -a "$B/DIGESTS"
wait # for the CPU op library
echo "ruppell build: done in ${SECONDS}s"

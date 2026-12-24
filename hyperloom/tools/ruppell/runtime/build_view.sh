#!/bin/bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# Build the viewer's native library (no GPU toolchain needed).
#   RUPPELL_BUILD  output directory (default runtime/build)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
B=${RUPPELL_BUILD:-$ROOT/runtime/build}
mkdir -p "$B"
g++ -std=c++17 -O3 -fPIC -shared -Wall "$ROOT/runtime/src/view_tiles.cpp" -o "$B/libruppell_view.so"
sha256sum "$B/libruppell_view.so"

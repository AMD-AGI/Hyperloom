#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# install.sh <tool-cache-dir>: stage the tools an inference_suite round runs into <tool-cache-dir> and print the
# manifest's sha256 (python -m inference_suite stage). Re-running on a staged cache verifies it and stages nothing.
# PYTHON (python3) must be the interpreter rounds run under: lm-eval is installed into it from the runner hash lock
# the inference_suite beside this script ships. That package is the one that stages, so the pins it ships are the
# ones staged.
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "usage: install.sh <tool-cache-dir>" >&2
    exit 2
fi
package_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
import_path="$package_root"

# The directories the checkout $1 may keep a package in, in the order they are asked: its root, src/,
# examples/multi-run/, each directory of hyperloom/, then each directory of those. examples/multi-run/ is asked by its
# name: no other directory of examples/ holds a package. A directory that is a package itself is none, and nothing
# inside a package is one.
places() {
    local below deeper
    printf '%s\n' "$1"
    printf '%s\n' "$1/src"
    printf '%s\n' "$1/examples/multi-run"
    [ ! -f "$1/hyperloom/__init__.py" ] || return 0
    for below in "$1"/hyperloom/*; do
        [ -d "$below" ] && [ ! -f "$below/__init__.py" ] || continue
        printf '%s\n' "$below"
    done
    for deeper in "$1"/hyperloom/*/*; do
        [ -d "$deeper" ] && [ ! -f "$deeper/__init__.py" ] && [ ! -f "$(dirname "$deeper")/__init__.py" ] || continue
        printf '%s\n' "$deeper"
    done
}

# The suite imports hyperloom_common. That package is beside the suite in an installed copy and in a checkout that
# keeps its packages in one directory. Else it is elsewhere in the checkout this suite is in (the nearest directory,
# the suite's own first, that has a pyproject.toml and holds this very suite in one of the places above), and it is
# looked for in the same places there.
if [ ! -f "$package_root/hyperloom_common/__init__.py" ]; then
    checkout="$package_root"
    while :; do
        if [ -f "$checkout/pyproject.toml" ]; then
            kept="$(places "$checkout")"
            while IFS= read -r place; do
                [ "$place/inference_suite" -ef "$package_root/inference_suite" ] || continue
                while IFS= read -r packages; do
                    if [ -f "$packages/hyperloom_common/__init__.py" ]; then
                        import_path="$package_root:$packages"
                        break 3
                    fi
                done <<< "$kept"
            done <<< "$kept"
        fi
        [ "$checkout" != "/" ] || break
        checkout="$(dirname "$checkout")"
    done
fi
PYTHONPATH="${import_path}${PYTHONPATH:+:${PYTHONPATH}}" exec "${PYTHON:-python3}" -m inference_suite stage --tool-cache "$1"

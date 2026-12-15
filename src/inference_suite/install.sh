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
# The suite imports hyperloom_common. That package is beside the suite in an installed copy and in a checkout that
# keeps its packages in one directory. Else it is elsewhere in the checkout this suite is in (the directory with a
# pyproject.toml that holds this very suite in src/ or one directory below hyperloom/), and it is looked for in the
# same two places there: src/, then each directory below hyperloom/.
if [ ! -f "$package_root/hyperloom_common/__init__.py" ]; then
    checkout="$package_root"
    while [ "$checkout" != "/" ]; do
        checkout="$(dirname "$checkout")"
        [ -f "$checkout/pyproject.toml" ] || continue
        for suite in "$checkout/src/inference_suite" "$checkout"/hyperloom/*/inference_suite; do
            [ "$suite" -ef "$package_root/inference_suite" ] || continue
            for packages in "$checkout/src" "$checkout"/hyperloom/*; do
                if [ -f "$packages/hyperloom_common/__init__.py" ]; then
                    import_path="$package_root:$packages"
                    break 3
                fi
            done
        done
    done
fi
PYTHONPATH="${import_path}${PYTHONPATH:+:${PYTHONPATH}}" exec "${PYTHON:-python3}" -m inference_suite stage --tool-cache "$1"

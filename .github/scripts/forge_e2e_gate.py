# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Return success when changed paths require the Forge loop end-to-end check."""

from __future__ import annotations

import fnmatch
import sys
from collections.abc import Iterable


# This smoke exercises ``kernelforge forge-loop``.
FORGE_E2E_PATHS = (
    "hyperloom/libs/kernelforge/**",
    "hyperloom/libs/hyperloom_common/**",
    "pyproject.toml",
    "examples/triton-softmax-forge-loop/**",
    ".github/workflows/forge-e2e.yml",
    ".github/scripts/forge-ci-e2e-dispatch.sh",
    ".github/scripts/forge_e2e_gate.py",
    ".github/scripts/forge_e2e_report.py",
)

FORGE_E2E_EXCLUDED_PATHS = (
    "hyperloom/libs/kernelforge/workflows/forge_fusion/**",
    "hyperloom/libs/kernelforge/workflows/gemm_tune/**",
    "hyperloom/libs/kernelforge/tests/workflows/forge_fusion/**",
    "hyperloom/libs/kernelforge/tests/workflows/gemm_tune/**",
)


def requires_forge_e2e(paths: Iterable[str]) -> bool:
    """Whether any normalized repository path affects the Forge loop smoke."""

    for path in paths:
        normalized = path.strip().replace("\\", "/")
        if not normalized:
            continue
        if any(fnmatch.fnmatchcase(normalized, pattern) for pattern in FORGE_E2E_EXCLUDED_PATHS):
            continue
        if any(fnmatch.fnmatchcase(normalized, pattern) for pattern in FORGE_E2E_PATHS):
            return True
    return False


def main() -> int:
    # Consume all input before exiting: this runs after jq with pipefail enabled, and an early exit could SIGPIPE jq
    # and turn a positive match into failure.
    return 0 if requires_forge_e2e(sys.stdin.read().splitlines()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

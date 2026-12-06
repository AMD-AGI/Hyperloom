#!/usr/bin/env python3
"""Primus's training entry point (``primus/cli/main.py``) with hipBLASLt's runtime tuning on rank 0, for the gemm_tune
mode of ``bench.sh`` (``primus-cli direct --script``).

Rank 0 runs with ``HIPBLASLT_TUNING_MODE=tune``: the first time it meets a GEMM shape, hipBLASLt benchmarks the kernels
that can run it and appends the fastest to the table ``$HL_GEMM_TABLE``, skipping the shapes the table already holds.
Only one process may write a table, and every rank of this recipe runs the same GEMM shapes, so the other ranks run
untuned and wait for rank 0 at their next collective. A run replays the table with ``HIPBLASLT_TUNING_MODE=cache`` and
``HIPBLASLT_TUNING_CACHE_PATH`` naming it.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def main() -> None:
    if os.environ.get("RANK", "0") == "0":
        os.environ["HIPBLASLT_TUNING_MODE"] = "tune"
        os.environ["HIPBLASLT_TUNING_CACHE_PATH"] = os.environ["HL_GEMM_TABLE"]
    entry = Path(__file__).resolve().parent.parent / "primus" / "cli" / "main.py"
    sys.argv[0] = str(entry)
    sys.path[0] = str(entry.parent)
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()

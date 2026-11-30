# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CUDA-graph capture folders a multi-node server leaves in the round's torch profiler dir."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from inference_suite.contracts.layout import CAPTURE_TRACE_DIRS

PROFILE_TRACE_DIR_ENV = "HYPERLOOM_MN_PROFILE_TRACE_DIR"


def drop_graph_captures() -> None:
    """Remove the CUDA-graph capture folders under ``$HYPERLOOM_MN_PROFILE_TRACE_DIR`` before servers are launched.

    A relaunched server rewrites only the batch sizes it captures; a capture of the previous server left beside them
    is matched against replays it never ran. Unset or empty, nothing is removed.
    """
    root = Path(os.environ.get(PROFILE_TRACE_DIR_ENV, "").strip())
    if not str(root) or str(root) == ".":
        return
    for name in CAPTURE_TRACE_DIRS:
        for folder in (root / name, *root.glob(f"*/{name}"), *root.glob(f"*/*/{name}")):
            if folder.is_dir():
                shutil.rmtree(folder)

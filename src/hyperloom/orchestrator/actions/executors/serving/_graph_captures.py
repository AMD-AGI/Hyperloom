# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CUDA-graph capture folders a multi-node server leaves in its torch profiler dir."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from inference_suite.contracts.layout import CAPTURE_TRACE_DIRS

log = logging.getLogger(__name__)


def drop_graph_captures(torch_profiler_dir: str) -> None:
    """Remove the CUDA-graph capture folders under ``torch_profiler_dir``, so they hold only the next server's captures.

    A relaunched server rewrites only the batch sizes it captures; a capture of the previous server left beside them
    is matched against replays it never ran.
    """
    root = Path(torch_profiler_dir)
    for name in CAPTURE_TRACE_DIRS:
        for folder in (root / name, *root.glob(f"*/{name}"), *root.glob(f"*/*/{name}")):
            if not folder.is_dir():
                continue
            try:
                shutil.rmtree(folder)
            except OSError as exc:
                log.warning("restart_server_for_round: cannot remove stale graph captures %s: %s", folder, exc)

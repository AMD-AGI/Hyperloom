# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Name the fault in the host that no patch to the model could repair."""

from __future__ import annotations

import os


def missing_checkpoint(model: str) -> str:
    """Why the host lacks the checkpoint ``model`` names, or ``""`` when nothing about this host refutes it.

    Only a filesystem path is judged: a repository id names no local path.
    """
    raw = model.strip()
    expanded = os.path.expanduser(raw)
    if not raw or not (os.path.isabs(expanded) or raw.startswith(("." + os.sep, ".." + os.sep, "~"))):
        return ""
    if os.path.exists(expanded):
        return ""
    return f"the checkpoint path {expanded} does not exist on this host"


__all__ = ["missing_checkpoint"]

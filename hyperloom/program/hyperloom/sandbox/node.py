# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The node this machine is, and the import path a command of the session needs on another one."""

from __future__ import annotations

import os
import socket

from hyperloom.sandbox.socket import NODE_NAME_ENV

__all__ = ["import_path", "node_name"]

_PYTHONPATH = "PYTHONPATH"


def node_name() -> str:
    """The node this process runs on.

    Returns:
        str: ``NODE_NAME`` from the environment when set and non-empty (the
        scheduler's node name), otherwise the machine's hostname. Isolation lists,
        same-node checks and dispersion priors compare this value, so every
        reader must use this function.
    """
    return os.environ.get(NODE_NAME_ENV) or socket.gethostname()


def import_path() -> dict[str, str]:
    """The ``PYTHONPATH`` this process was started with, each entry absolute since a node's shell starts in another
    directory; empty without one, when the interpreter finds the package by itself, there as here."""

    given = os.environ.get(_PYTHONPATH, "")
    return {_PYTHONPATH: os.pathsep.join(map(os.path.abspath, given.split(os.pathsep)))} if given else {}

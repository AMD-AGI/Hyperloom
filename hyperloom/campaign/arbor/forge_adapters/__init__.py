# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The forge lane's adapters, and which of them a tree runs by default.

An adapter is one file here, run as a script where the campaign's work runs (arbor/forge.py copies it there). It
states its own facts as names of its module: ``PROGRAM`` and ``PROGRAM_NAME`` (what the lane probes for, and calls
it), ``LEAST_MINUTES``, ``OPTIONAL`` (what a call may switch on), ``EXPERIMENTS`` and ``MARK`` (where it marks a
finished campaign), ``FLAGS`` and ``fills`` (what its report can hold), and ``PROFILE_OVER_HOURS`` where its
program profiles only a call over that length.

The default adapter of a tree is the first of ``NAMES`` whose file the tree holds. In a tree with both, that is
the one for the published KernelForge; a tree cut without it runs the second by default, and no setting changes.
"""

from __future__ import annotations

import importlib
from pathlib import Path

NAMES = ("kernelforge", "kernel_agents")
HERE = Path(__file__).resolve().parent


def default_name(directory: Path = HERE) -> str:
    """The default adapter of a tree: the first of ``NAMES`` whose file is in ``directory``. With none there, the
    first, whose module is then missing: the lane reads the default adapter's facts when it is imported
    (arbor/forge.py), so in such a tree that import fails and names the module. A tree is cut with one adapter
    at least."""
    return next((name for name in NAMES if (Path(directory) / f"{name}.py").is_file()), NAMES[0])


def facts(name: str | None = None):
    """An adapter's own module, for what it states of itself; the default adapter's when no name is given."""
    return importlib.import_module(f"{__name__}.{name or default_name()}")


def flag_of(option) -> str:
    """The flag a call names an adapter's option by: ``kb_warmstart`` is ``--kb-warmstart``."""
    return "--" + str(option[0] if isinstance(option, tuple) else option).replace("_", "-")

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What setup found on this host, as defaults of a run's environment.

``hyperloom setup`` keeps what it found and chose in the host file of the workspace
(``hyperloom.host_setup.hostfile``). A run takes the settings below from it for every name its own environment does
not set: a user runs setup and then a campaign, with nothing to export between. The environment wins, an empty
value there included. The file holds no credential, and none is ever read from it.

Only what describes the host for a run is taken. The names by which setup chooses a Python are not: a run is under
the Python that started it, and is refused when setup installed the framework into another (``other_python``).

The framework's source tree has a default of the same kind: ``$FRAMEWORK_REPO_PATH``, which Hyperloom 1.x's
``--framework-path`` set, else the checkout the host file names for the framework setup built from source.

A host file another account can write lends nothing (``hostfile.not_private``): it names a tree a campaign commits
in and a Python a run is told to use. A run then goes on as one with no host file, and ``unused`` is the line that
says why.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

from hyperloom.frontdoor import session
from hyperloom.host_setup import hostfile

#: The host file's settings a run takes as defaults: the framework setup installed, where ROCm is, the framework's
#: switch for its AMD kernels, and the kernel agents setup made ready.
RUN_SETTINGS = (
    "FRAMEWORK",
    "ROCM_PATH",
    "HIP_PATH",
    "SGLANG_USE_AITER",
    "VLLM_ROCM_USE_AITER",
    "KERNEL_OPT_BACKEND_ORDER",
)


#: The framework's source tree, when no ``--framework-path`` names one.
ENV_FRAMEWORK_PATH = "FRAMEWORK_REPO_PATH"


def file(environ: Mapping[str, str]) -> Path:
    """The host file of the workspace ``environ`` names."""
    return hostfile.path(session.workspace_root(environ))


def under(environ: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """``environ`` with the host file's settings under it, and the settings that were taken from the file: those
    ``environ`` does not set. Nothing is taken when the workspace has no host file, or one that lends nothing."""
    found = _lent(environ, RUN_SETTINGS)
    taken = {name: value for name, value in found.items() if value and name not in environ}
    return {**taken, **environ}, taken


def _lent(environ: Mapping[str, str], only: tuple[str, ...]) -> dict[str, str]:
    """What the host file of the workspace ``environ`` names lends of ``only``."""
    return hostfile.lent(session.workspace_root(environ), only)


def unused(environ: Mapping[str, str]) -> str:
    """The line that says why the host file lends this run nothing; "" when it lends, or when there is none."""
    why = hostfile.not_private(session.workspace_root(environ))
    return f"what setup found on this host is not used: {why}" if why else ""


def said(taken: Mapping[str, str], environ: Mapping[str, str]) -> str:
    """The line that says what a run took from the host file."""
    pairs = ", ".join(f"{name}={value}" for name, value in taken.items())
    return f"from what setup found on this host ({file(environ)}): {pairs}"


def framework_path(environ: Mapping[str, str], framework: str) -> str | None:
    """The default of ``--framework-path`` for ``framework``: what the environment names, else the checkout the
    host file names when the framework setup installed is this one; ``None`` when neither does."""
    given = environ.get(ENV_FRAMEWORK_PATH, "").strip()
    if given:
        return given
    found = _lent(environ, ("FRAMEWORK", ENV_FRAMEWORK_PATH))
    checkout = found.get(ENV_FRAMEWORK_PATH, "").strip()
    return checkout if checkout and found.get("FRAMEWORK", "").strip().lower() == framework else None


def other_python(environ: Mapping[str, str], framework: str, running: str | None = None) -> str:
    """The Python setup installed ``framework`` into, when it is an environment of its own and not the one this
    process runs under (``running``: its executable); "" when a run here is under the right one."""
    found = _lent(environ, ("FRAMEWORK",))
    if found.get("FRAMEWORK", "").strip().lower() != framework:
        return ""
    serving = hostfile.serving_python(session.workspace_root(environ))
    if not serving:
        return ""
    running = os.path.abspath(running or sys.executable)
    serving_at = os.path.abspath(serving)
    # An environment's Python is often a link to the one it was made from: the path decides, not what it resolves to.
    same = running == serving_at or (
        running == os.path.abspath(sys.executable)
        and os.path.abspath(sys.prefix) == os.path.dirname(os.path.dirname(serving_at))
    )
    return "" if same else serving


__all__ = ["ENV_FRAMEWORK_PATH", "RUN_SETTINGS", "file", "framework_path", "other_python", "said", "under", "unused"]

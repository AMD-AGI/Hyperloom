# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What setup found on this host, as defaults of a run's environment.

``hyperloom setup`` keeps what it found and chose in the host file of the workspace
(``hyperloom.host_setup.hostfile``). A run takes the settings below from it for every name its own environment does
not set: a user runs setup and then a campaign, with nothing to export between. The environment wins, an empty
value there included. The file holds no credential, and none is ever read from it.

Only what describes the host for a run is taken. The names by which setup chooses a Python are not: a run is under
the Python that started it.
"""

from __future__ import annotations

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


def file(environ: Mapping[str, str]) -> Path:
    """The host file of the workspace ``environ`` names."""
    return hostfile.path(session.workspace_root(environ))


def under(environ: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """``environ`` with the host file's settings under it, and the settings that were taken from the file: those
    ``environ`` does not set. Nothing is taken when the workspace has no host file."""
    found = hostfile.read(file(environ), only=RUN_SETTINGS)
    taken = {name: value for name, value in found.items() if value and name not in environ}
    return {**taken, **environ}, taken


def said(taken: Mapping[str, str], environ: Mapping[str, str]) -> str:
    """The line that says what a run took from the host file."""
    pairs = ", ".join(f"{name}={value}" for name, value in taken.items())
    return f"from what setup found on this host ({file(environ)}): {pairs}"


__all__ = ["RUN_SETTINGS", "file", "said", "under"]

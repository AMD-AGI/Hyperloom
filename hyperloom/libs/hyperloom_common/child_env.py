# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a child process started from this one's environment inherits: never a start-up hook, and credentials only as
far as the child is trusted with them."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from hyperloom_common.credential_names import (
    CONTROL_PLANE_CREDENTIAL_ENV_NAMES,
    LENT_CREDENTIAL_ENV_NAMES,
    is_credential_env_name,
)

__all__ = [
    "BLOCKED_CHILD_ENV_NAMES",
    "LAUNCH_ENVIRON",
    "OPERATOR_EXTRA_ENV_VAR",
    "launch_environ",
    "without_control_plane_credentials",
    "without_credentials",
]

#: Variables a shell, the dynamic loader or Python runs code from at start-up. ``PATH``, ``PYTHONPATH`` and
#: ``LD_LIBRARY_PATH`` are not among them: the operator's own environment needs them.
BLOCKED_CHILD_ENV_NAMES: frozenset[str] = frozenset(
    {
        "BASH_ENV",
        "ENV",
        "GCONV_PATH",
        "LD_AUDIT",
        "LD_PRELOAD",
        "PYTHONINSPECT",
        "PYTHONSTARTUP",
        "SHELLOPTS",
    }
)

#: The operator's ``--extra-env`` pins as the one blob a session hands its children: it repeats every pin's value,
#: credentials included.
OPERATOR_EXTRA_ENV_VAR = "HYPERLOOM_EXTRA_ENV"

#: The environment block ``exec`` gave this process: what Hyperloom sets or removes in ``os.environ`` later never
#: shows here.
LAUNCH_ENVIRON = Path("/proc/self/environ")


def _is_withheld(name: str) -> bool:
    return name in BLOCKED_CHILD_ENV_NAMES or name == OPERATOR_EXTRA_ENV_VAR


def without_control_plane_credentials(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` for a child that runs generated code with the operator's own environment: without start-up hooks and
    without Hyperloom's own credentials (:data:`~hyperloom_common.credential_names.CONTROL_PLANE_CREDENTIAL_ENV_NAMES`)."""
    return {
        name: value
        for name, value in env.items()
        if not _is_withheld(name) and name not in CONTROL_PLANE_CREDENTIAL_ENV_NAMES
    }


def without_credentials(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` for a benchmark, a measured server or a build: without start-up hooks and without any credential but
    ``HF_TOKEN``."""
    return {
        name: value
        for name, value in env.items()
        if not _is_withheld(name) and (name in LENT_CREDENTIAL_ENV_NAMES or not is_credential_env_name(name))
    }


def launch_environ(environ: Path | None = None) -> dict[str, str]:
    """Every variable of the environment this process was launched with, read from ``environ``
    (:data:`LAUNCH_ENVIRON` by default), as a child started from that environment rather than from ``os.environ``
    inherits it."""
    block = LAUNCH_ENVIRON if environ is None else environ
    pairs = (entry.partition("=") for entry in os.fsdecode(block.read_bytes()).split("\0") if "=" in entry)
    return {name: value for name, _, value in pairs}

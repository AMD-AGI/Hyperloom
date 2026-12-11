# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a child process started from this one's environment inherits: never a start-up hook, and credentials only as
far as the child is trusted with them."""

from __future__ import annotations

from collections.abc import Mapping

from hyperloom_common.credential_names import CONTROL_PLANE_CREDENTIAL_ENV_NAMES, is_credential_env_name

__all__ = [
    "BLOCKED_CHILD_ENV_NAMES",
    "LENT_CREDENTIAL_ENV_NAMES",
    "OPERATOR_EXTRA_ENV_VAR",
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

#: The optimizer's ``--extra-env`` handoff blob: it repeats every pin's value, credentials included.
OPERATOR_EXTRA_ENV_VAR = "INFERENCE_OPTIMIZER_EXTRA_ENV"

#: The one credential a measured child is lent: a gated model's download needs it. A launch env of one of these names
#: is recorded as its sha256 and filled from the runner host, so the names frozen are exactly the names a runner holds.
LENT_CREDENTIAL_ENV_NAMES: frozenset[str] = frozenset({"HF_TOKEN"})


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

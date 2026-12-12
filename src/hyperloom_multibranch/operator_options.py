# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The options of ``hyperloom-multibranch run --framework custom`` that name the operator's own script: its checkout
(``--framework-path``), its directory (``--benchmark-scripts-dir``) and its pins (``--extra-env``), checked as the
command line takes them (:func:`operator_script`)."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from hyperloom.common.launch_credentials import CREDENTIAL_PLACE
from hyperloom.common.workspace import ENV_USER_DATA_PATH, workspace_root
from hyperloom.frameworks.framework_paths import (
    OPERATOR_SCRIPTS_DIR_ENV,
    benchmark_script_in,
    framework_root_env_names,
)
from hyperloom_common.credential_names import is_declared_credential
from hyperloom_common.fs_utils import lies_within
from hyperloom_multibranch.scheduling.settings import OperatorScript
from inference_suite.contracts import ConfigError, ScriptableWorkload

__all__ = ["OPERATOR_OPTIONS", "operator_script"]

#: The options that name the operator's own script, which a scriptable workload of ``custom`` runs, by argparse name.
OPERATOR_OPTIONS = ("framework_path", "benchmark_scripts_dir", "extra_env")


def operator_script(args: argparse.Namespace) -> OperatorScript | None:
    """The operator's script a scriptable workload of ``custom`` runs, ``None`` for any other workload; raises
    ValueError when a directory is none, the scripts directory, the session's workspace or the Python environment
    lies in the checkout (a test reads the scripts directory, and writes its copy of the checkout below the workspace,
    where the checkout itself is unreadable and the copy holds no environment), the scripts directory holds no script
    for the GPU type, or a pin is refused (:func:`_extra_env`)."""

    if args.framework_path is None:
        return None
    framework_path = _directory("--framework-path", args.framework_path)
    scripts_dir = _directory("--benchmark-scripts-dir", args.benchmark_scripts_dir)
    if scripts_dir.is_relative_to(framework_path):
        raise ValueError(
            f"--benchmark-scripts-dir {scripts_dir} lies in the --framework-path checkout {framework_path}: keep the"
            " benchmark scripts outside the framework checkout"
        )
    if (workspace := workspace_root().resolve()).is_relative_to(framework_path):
        raise ValueError(
            f"the sessions' workspace {workspace} ({ENV_USER_DATA_PATH}) lies in the --framework-path checkout"
            f" {framework_path}: keep the session directory outside the framework checkout"
        )
    if python := _python_in(framework_path):
        raise ValueError(
            f"the Python environment {python} lies in the --framework-path checkout {framework_path}: a test runs a"
            " copy of the checkout, which holds no environment; keep the environment outside the framework checkout"
        )
    if benchmark_script_in(scripts_dir, args.framework, args.gpu_type) is None:
        raise ValueError(
            f"--benchmark-scripts-dir {scripts_dir} holds no {args.framework}_{args.gpu_type}.sh and not exactly one .sh"
        )
    return OperatorScript(str(framework_path), str(scripts_dir), _extra_env(args.extra_env or [], args.framework))


def _python_in(checkout: Path) -> str | None:
    """The Python this session runs in or its script finds first on ``PATH`` when it lies in ``checkout``, by either
    of its names: a virtual environment in the checkout activated by ``PATH``."""

    found = (sys.prefix, shutil.which("python3"), shutil.which("python"))
    return next((python for python in found if python and lies_within(python, checkout)), None)


def _directory(option: str, path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise ValueError(f"{option} {path} is no directory")
    return resolved


def _extra_env(items: list[str], framework: str) -> tuple[tuple[str, str], ...]:
    """The ``NAME=VALUE`` pins, in order, each value as given: a link's name may matter to the script (a hub snapshot's
    file), so a path is resolved only to decide where it lies. Raises ValueError for one that is no such pair, or that
    names what its script may not be given
    (:class:`~inference_suite.contracts.ScriptableWorkload`: a name the round sets, or one that reads as an acceptance
    threshold), what the measurement fixes, what the options name, or a credential."""

    from hyperloom.measure.surface import measurement_envs

    pins: dict[str, str] = {}
    for item in items:
        name, separator, value = item.partition("=")
        if not separator or name in pins:
            raise ValueError(f"--extra-env {item!r} is not NAME=VALUE with a NAME of its own")
        pins[name] = value
    try:
        ScriptableWorkload(params=pins)
    except ConfigError as exc:
        raise ValueError(f"--extra-env: {exc}") from exc
    owned = {*framework_root_env_names(framework), OPERATOR_SCRIPTS_DIR_ENV}
    if refused := [*measurement_envs(pins), *sorted(owned & set(pins))]:
        raise ValueError(f"--extra-env sets {', '.join(refused)}, which the measurement or the options own")
    if credentials := [name for name, value in pins.items() if is_declared_credential(name, value)]:
        raise ValueError(f"--extra-env sets {', '.join(credentials)}, a credential; {CREDENTIAL_PLACE}")
    return tuple(pins.items())

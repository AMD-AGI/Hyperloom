# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a single-branch specialist reads besides its workspace in its session: its task's model and what the
session's frozen base launch names of the model files
(:func:`hyperloom.agent_runtime.model_dirs.launch_model_reads`).

A session that keeps the option list of the server it built keeps it in its directory, which no sandbox shows, so
:func:`session_reads` names that one file with the models.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hyperloom.frameworks.framework_registry import native_component
from hyperloom.frameworks.native_builds import server_options
from hyperloom.launch.session_base import frozen_base, server_base

from hyperloom.agent_runtime.model_dirs import launch_model_reads

__all__ = ["session_reads"]


def session_reads(session: Path | None, params: Mapping[str, Any] | None) -> tuple[Path, ...]:
    """What a specialist whose task has ``params`` reads besides its workspace in the session at ``session``: the
    model the task names and, for a framework built from its checkout, what the session's frozen base launch names
    (:func:`launch_model_reads`; nothing without a session or a frozen base) and the option list the session keeps of
    the server it built. For any other framework the base launch is not read.

    Raises:
        BaseLaunchMismatch: As :func:`~hyperloom.launch.session_base.frozen_base`.
    """
    task = params or {}
    framework, model_path = str(task.get("framework") or ""), str(task.get("model_path") or "")
    if native_component(framework) is None:
        return (Path(model_path),)
    kept = server_options(session, framework)
    frozen = None if session is None else frozen_base(session)
    args = "" if frozen is None else server_base(frozen.launch).args
    models = launch_model_reads(framework, model_path, args, session)
    return (Path(model_path), *models, *(() if kept is None else (kept.file,)))

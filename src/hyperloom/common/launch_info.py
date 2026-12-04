# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The launch line a session's process prints for the launcher that started it detached.

A launcher that starts a session with ``setsid nohup ... &`` is not its parent, so the process says which pid it is
and which session it serves: one ``HYPERLOOM_LAUNCH key=value ...`` stdout line, shell-quoted so ``eval`` restores
each value, and the same keys as a JSON file when asked. ``hyperloom optimize`` and ``hyperloom-multibranch`` emit
the same keys in the same order; only the paths they name differ.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: What the stdout line starts with.
LAUNCH_SENTINEL = "HYPERLOOM_LAUNCH"


@dataclass(frozen=True)
class LaunchInfo:
    """The process a launcher started and the session it serves, as harvested from the launch line."""

    pid: int
    session_dir: Path
    session_id: str
    run_log: str
    manifest: Path
    gpu_type: str
    framework: str
    model: str


def emit_launch_info(info: LaunchInfo, *, launch_info_file: str | Path | None) -> None:
    """Print the machine-readable launch line on stdout; also write its keys as JSON to ``launch_info_file``."""
    launch_info: dict[str, Any] = {
        "event": "launch",
        "pid": info.pid,
        "session_dir": str(info.session_dir),
        "session_id": info.session_id,
        "run_log": info.run_log,
        "manifest": str(info.manifest),
        "gpu_type": info.gpu_type,
        "framework": info.framework,
        "model": info.model,
    }
    kv_body = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in launch_info.items())
    print(f"{LAUNCH_SENTINEL} {kv_body}", flush=True)
    if launch_info_file:
        path = Path(launch_info_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(launch_info, indent=2))
        print(f"Launch info file: {path}", flush=True)


__all__ = ["LAUNCH_SENTINEL", "LaunchInfo", "emit_launch_info"]

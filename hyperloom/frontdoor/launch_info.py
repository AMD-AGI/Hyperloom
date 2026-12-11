# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The launch line a session's process prints for the launcher that started it detached.

A launcher that starts a session with ``setsid nohup ... &`` is not its parent, so the process says which pid it is
and which session it serves: one ``HYPERLOOM_LAUNCH key=value ...`` stdout line, shell-quoted so ``eval`` restores
each value, and the same keys as a JSON file when asked. The keys and their order are Hyperloom 1.x's.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LaunchInfo:
    """The process a launcher started and the session it serves."""

    pid: int
    session_dir: Path
    session_id: str
    run_log: str
    manifest: Path
    gpu_type: str
    framework: str
    model: str

    def document(self) -> dict[str, Any]:
        return {
            "event": "launch",
            "pid": self.pid,
            "session_dir": str(self.session_dir),
            "session_id": self.session_id,
            "run_log": self.run_log,
            "manifest": str(self.manifest),
            "gpu_type": self.gpu_type,
            "framework": self.framework,
            "model": self.model,
        }

    def line(self) -> str:
        body = " ".join(f"{key}={shlex.quote(str(value))}" for key, value in self.document().items())
        return f"HYPERLOOM_LAUNCH {body}"


def emit(info: LaunchInfo, *, launch_info_file: str | Path | None) -> None:
    """Print the launch line on stdout; also write its keys as JSON to ``launch_info_file``."""
    print(info.line(), flush=True)
    if launch_info_file:
        path = Path(launch_info_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(info.document(), indent=2), encoding="utf-8")
        print(f"Launch info file: {path}", flush=True)


__all__ = ["LaunchInfo", "emit"]

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The local forge-loop pause protocol. Never infer a restart command from a shell script."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import stat
import time
from dataclasses import dataclass
from pathlib import Path

from hyperloom.hosted.mcp_server import InvalidParamsError

_CLI = ("python", "-m", "kernelforge.cli", "forge-loop")
_WORKSPACE = "--workspace"
_DEADLINE = "--deadline-unix"
_HOURS = "--max-hours"
_RESUME = "--resume"
_STOP = ".stop"
_EXPERIMENTS = "forge_experiments"
_STATE = "run_state.json"
_CONFIG = "campaign_config.json"
# Forge restores these from its immutable campaign config and refuses them on --resume.
_FRESH = frozenset({"--kernel", "--driver", "--source-files", "--program-md-file", "--operator-name"})
_DIR_FLAGS = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY


def _options(args: list[str]) -> list[tuple[str, str | None]]:
    """Parse long options only. Keep repeated options and quote their values as single arguments."""
    if not isinstance(args, list) or not all(isinstance(s, str) and "\0" not in s for s in args):
        raise InvalidParamsError("forge_loop_args must be a list of strings")
    parsed = []
    i = 0
    while i < len(args):
        key, sep, value = args[i].partition("=")
        i += 1
        if not key.startswith("--") or key in {"--", _RESUME}:
            raise InvalidParamsError("pass only fresh forge-loop options; the runtime supplies --resume")
        if not sep and i < len(args) and not args[i].startswith("--"):
            value, sep = args[i], "="
            i += 1
        parsed.append((key, value if sep else None))
    return parsed


def _one(options: list[tuple[str, str | None]], key: str, default: str = "") -> str:
    values = [value for name, value in options if name == key]
    if not values and default:
        return default
    if len(values) != 1 or not values[0]:
        raise InvalidParamsError(f"provide exactly one {key} value")
    return values[0]


def _identity(path: Path) -> tuple[int, int]:
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("not a directory")
    return info.st_dev, info.st_ino


@dataclass(frozen=True)
class _Checkpoint:
    campaign: str
    segment: int
    state_digest: bytes
    config_digest: bytes

    @classmethod
    def read(cls, folder: Path) -> _Checkpoint | None:
        if folder.is_symlink():
            return None
        for path in (folder / _STATE, folder / _CONFIG):
            if not stat.S_ISREG(path.lstat().st_mode):
                return None
        raw = (folder / _STATE).read_bytes()
        config = (folder / _CONFIG).read_bytes()
        state = json.loads(raw)
        if not isinstance(state, dict) or not isinstance(json.loads(config), dict):
            return None
        if state.get("session_status") != "paused" or state.get("termination_reason") != "force_stop":
            return None
        campaign, segment = state.get("campaign_id"), state.get("session_index")
        if not isinstance(campaign, str) or not campaign or type(segment) is not int:
            return None
        return cls(campaign, segment, hashlib.sha256(raw).digest(), hashlib.sha256(config).digest())


@dataclass
class ForgeJob:
    """One logical process across several physical leases. Only our own stop marker may be removed."""

    number: int
    workspace: Path
    identity: tuple[int, int]
    options: list[tuple[str, str | None]]
    deadline: float
    marker: int | None = None
    paused: _Checkpoint | None = None

    @classmethod
    def fresh(cls, number: int, root: Path, args: list[str], remaining: float) -> ForgeJob:
        options = _options(args)
        now = time.time()
        try:
            path = Path(_one(options, _WORKSPACE))
            workspace = path.resolve(strict=True)
            if not path.is_absolute() or root.resolve() not in workspace.parents:
                raise ValueError("use an absolute workspace below the lease root")
            identity = _identity(workspace)
            _one(options, "--kernel")
            _one(options, "--driver")
            hours = float(_one(options, _HOURS, "1"))
            end = float(_one(options, _DEADLINE, "0"))
            if not math.isfinite(hours) or hours <= 0 or not math.isfinite(end) or (end and end <= now):
                raise ValueError("invalid or expired forge-loop budget")
            if os.path.lexists(workspace / _STOP) or os.path.lexists(workspace / _EXPERIMENTS / _STATE):
                raise ValueError("use a fresh workspace without an existing stop request or campaign")
        except (OSError, ValueError, RuntimeError) as error:
            raise InvalidParamsError(f"invalid forge-loop request: {error}") from error
        deadline = min(now + remaining, now + hours * 3600, end or math.inf)
        return cls(number, workspace, identity, options, deadline)

    def command(self) -> str:
        """Only session options follow the campaign into a new segment, with its original absolute deadline."""
        argv = [*_CLI, _WORKSPACE, str(self.workspace), _DEADLINE, str(self.deadline)]
        if self.paused:
            argv.append(_RESUME)
        for key, value in self.options:
            if key in {_WORKSPACE, _DEADLINE} or (self.paused and key in _FRESH):
                continue
            argv.append(key if value is None else f"{key}={value}")
        return shlex.join(argv)

    def _directory(self) -> int:
        """Pin the verified directory for marker operations even if the running sandbox renames it."""
        directory = os.open(self.workspace, _DIR_FLAGS)
        info = os.fstat(directory)
        if (info.st_dev, info.st_ino) != self.identity:
            os.close(directory)
            raise OSError("Forge workspace changed")
        return directory

    def request_stop(self) -> bool:
        try:
            directory = self._directory()
            try:
                self.marker = os.open(_STOP, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
            finally:
                os.close(directory)
        except OSError:
            return False
        return True

    def clear_stop(self) -> bool:
        """Called only after sandbox shutdown. An operator stop or a replaced marker vetoes resume."""
        marker, self.marker = self.marker, None
        if marker is None:
            return False
        try:
            directory = self._directory()
            try:
                if not os.path.samestat(os.fstat(marker), os.stat(_STOP, dir_fd=directory, follow_symlinks=False)):
                    return False
                os.unlink(_STOP, dir_fd=directory)
                return True
            finally:
                os.close(directory)
        except OSError:
            return False
        finally:
            os.close(marker)

    def checkpoint(self) -> bool:
        """Accept only a new, durably paused segment. Forge itself validates Git and the scoring anchor on resume."""
        if not self.clear_stop():
            return False
        saved = self._state()
        if saved is None or saved.segment != (self.paused.segment + 1 if self.paused else 1):
            return False
        if self.paused and (saved.campaign != self.paused.campaign or saved.config_digest != self.paused.config_digest):
            return False
        self.paused = saved
        return True

    def ready(self) -> bool:
        return self.paused is not None and self._state() == self.paused and not os.path.lexists(self.workspace / _STOP)

    def _state(self) -> _Checkpoint | None:
        try:
            if self.workspace.resolve(strict=True) != self.workspace or _identity(self.workspace) != self.identity:
                return None
            return _Checkpoint.read(self.workspace / _EXPERIMENTS)
        except (OSError, ValueError, RuntimeError):
            return None

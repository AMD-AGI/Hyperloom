# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pytest hooks and shared helpers for the inference_optimizer tests package."""

from __future__ import annotations

import json
import os
import stat
import sys
import time
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import yaml

from hyperloom.orchestrator.tests._helpers import git_commit_all, init_git_repo  # noqa: F401
from hyperloom.orchestrator.tests._fixtures import (  # noqa: F401
    NoLaunchBackendInstalled,
    _isolate_session_layout_env,
    launch_backend,
    virtual_clock,
)


@pytest.fixture(autouse=True)
def _kfd_nodes_in_pci_order(monkeypatch):
    """No test reaches a real ``amd-smi list``: ROCm card N is amd-smi card N, so a mask number is its amd-smi index.

    A test of the mapping itself patches ``gpus_in_rocm_order`` again with a board where the two orders differ.
    """
    from hyperloom.common import gpu_power_settings

    monkeypatch.setattr(gpu_power_settings, "gpus_in_rocm_order", lambda: list(range(16)))


@pytest.fixture(autouse=True)
def _no_readable_cards(monkeypatch):
    """No test reaches a real ``amd-smi static``: the machine reads as one whose cards cannot be read.

    A test of a session that has a card patches ``gpu_card.read_cards`` again, or publishes one with ``publish_card``.
    """
    from hyperloom_common import gpu_card
    from hyperloom_common.amd_smi import AmdSmiError

    def _unreadable():
        raise AmdSmiError("amd-smi static could not run (test)")

    monkeypatch.setattr(gpu_card, "read_cards", _unreadable)


@pytest.fixture(autouse=True)
def _no_node_power_management(monkeypatch):
    """No test reaches a real ``amd-smi node``: the node reads as an amd-smi without the command, which records nothing.

    A test of the node settings patches ``read_node_power_settings`` again with the reading it needs.
    """
    from hyperloom.common import gpu_power_settings

    def _absent():
        raise gpu_power_settings.GpuPowerSettingsError("amd-smi node --power-management: no node command (test)")

    monkeypatch.setattr(gpu_power_settings, "read_node_power_settings", _absent)


@pytest.fixture
def process_environ():
    """Restore ``os.environ`` after a test that drives the optimize CLI.

    The CLI hands the launch shape (TP, EP, CONC, ...) to its subprocesses through ``os.environ``, so a test reaching
    that export leaves it for every later test on the worker.
    """
    with mock.patch.dict(os.environ):
        yield






class SdkOptions:
    """Stand-in for ``ClaudeAgentOptions`` that keeps the keyword arguments it was built with."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


async def _no_sdk_messages(*, prompt: Any, options: Any):
    for message in ():
        yield message


def _sdk_tool(name: str, description: str, input_schema: dict[str, Any]):
    return lambda handler: SimpleNamespace(
        name=name, description=description, input_schema=input_schema, handler=handler
    )


@pytest.fixture
def claude_sdk(monkeypatch) -> ModuleType:
    """A stand-in ``claude_agent_sdk`` that the Claude backend imports in place of the installed SDK.

    ``query`` streams no messages and ``ClaudeAgentOptions`` keeps its keyword arguments; a test assigns its own to
    either before it builds or runs the backend. ``tool`` and ``create_sdk_mcp_server`` hand back what they were
    given, so the tools a server was built with can be read off its config under ``"tools"``.
    """
    sdk = ModuleType("claude_agent_sdk")
    sdk.__spec__ = ModuleSpec("claude_agent_sdk", loader=None)
    sdk.__version__ = "0.0.0+stand-in"
    sdk.query = _no_sdk_messages
    sdk.ClaudeAgentOptions = SdkOptions
    sdk.tool = _sdk_tool
    sdk.create_sdk_mcp_server = lambda name, version, tools: {"name": name, "version": version, "tools": tools}
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    return sdk


@pytest.fixture
def session_dir(tmp_path) -> Path:
    """A fresh, empty session dir."""
    session = tmp_path / "session"
    session.mkdir()
    return session




# Progress cadence: how long a long-running path may go unreported


# Production seconds per real test second.
PROGRESS_TIME_SCALE: float = 600.0


class ProgressCadence:
    """Records when a path reported progress, on a simulated production clock."""

    def __init__(self, scale: float = PROGRESS_TIME_SCALE, clock=None) -> None:
        """Start the clock at zero.

        Args:
            scale (float): Production seconds per real second.
            clock: A ``VirtualClock`` to charge the simulated work to instead of
                a private counter, for a test that also drives a scripted round
                and needs both to agree about when things happened.
        """
        self.scale = scale
        self.notes: list[dict] = []
        self.reported_at: list[float] = []
        self._clock = clock
        self._elapsed = 0.0

    def now(self) -> float:
        """Production seconds of simulated work done so far."""
        return self._clock.elapsed if self._clock is not None else self._elapsed

    def sleep(self, simulated_s: float) -> None:
        """Charge ``simulated_s`` production seconds, blocking the real time they map to.

        The real block is what gives the heartbeat driver — ticking on the same
        compressed timescale — its chance to notice the output and report.

        Args:
            simulated_s (float): Production seconds the simulated child spent.
        """
        if self._clock is not None:
            self._clock.advance(simulated_s)
        else:
            self._elapsed += simulated_s
        time.sleep(simulated_s / self.scale)

    def sink(self):
        """Return the ambient progress sink to pass to ``progress_scope``."""

        async def _sink(**note) -> None:
            self.notes.append(note)
            self.reported_at.append(self.now())

        return _sink

    def widest_silence(self) -> float:
        """Longest unreported stretch, in production seconds."""
        marks = [0.0, *self.reported_at, self.now()]
        return max(later - earlier for earlier, later in zip(marks, marks[1:]))




def chatty_child(cadence: ProgressCadence, inner, *, blocks_for_s: float, line_every_s: float):
    """Wrap a fake ``run_with_session_kill`` so its child talks while it blocks."""

    def _run(cmd, *args, on_output=None, **kwargs):
        for _ in range(int(blocks_for_s / line_every_s)):
            cadence.sleep(line_every_s)
            if on_output is not None:
                on_output()
        return inner(cmd, *args, **kwargs)

    return _run


def write_benchmark_yaml(
    path: Path,
    *,
    model: str = "/path/models/Qwen-Qwen3-8B",
    framework: str = "sglang",
    precision: str = "bf16",
    benchmark_script: str | None = "sglang_mi300x.sh",
) -> None:
    """Write a single-GPU local benchmark config with profiling off; a ``None`` script leaves the key unset."""
    benchmark: dict[str, Any] = {
        "framework": framework,
        "model": model,
        "precision": precision,
        "run_mode": "local",
        "envs": {"TP": 1, "CONC": 8, "ISL": 256, "OSL": 256},
        "timeout_seconds": 600,
        "profiler": {
            "torch_profiler": {"enabled": False},
            "system_profiler": {"enabled": False},
        },
        "gpu_selection": {"auto": False},
    }
    if benchmark_script is not None:
        benchmark["benchmark_script"] = benchmark_script
    with path.open("w") as f:
        yaml.safe_dump({"benchmark": benchmark}, f)

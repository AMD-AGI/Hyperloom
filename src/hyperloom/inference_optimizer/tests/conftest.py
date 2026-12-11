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

from hyperloom.inference_optimizer.session.paths import make_session_dir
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


def launches_by_round_slot(recorded: list[dict]) -> dict[str, dict]:
    """Index recorded benchmark launches by the output slot each round ran in."""
    return {launch["round_slot"]: launch for launch in recorded}


def seed_integrate_verdict(
    state,
    kernel_id: str,
    *,
    decision: str = "REVERT",
    source_file: str = "",
    task_group_key: str = "",
) -> dict[str, Any] | None:
    """Settle one end-to-end integrate verdict on ``kernel_id`` through the real ledger writer."""
    return state.record_kernel_integrate_result(
        {
            "kernel_id": kernel_id,
            "patch_path": f"/tmp/{kernel_id}.patch",
            "target_file": source_file,
            "task_group_key": task_group_key,
            "decision": decision,
            "status": "ok",
        }
    )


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
def session_dir(tmp_path, monkeypatch) -> Path:
    """A fresh session dir under an isolated ``USER_DATA_PATH``."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    return make_session_dir()


def make_fake_claude(
    bin_dir: Path,
    *,
    behavior: str,
    payload: dict[str, Any] | None = None,
) -> Path:
    """Write a fake ``claude`` executable simulating one of: done_only / done_with_patch / done_with_env / crash / no_done."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script_path = bin_dir / "claude"
    payload_json = json.dumps(
        payload
        or {
            "gap_canonical_id": "gap.test.example",
            "domain": "serving_specialist",
            "proposal_set": [
                {
                    "name": "fake_variant",
                    "extra_args": "--fake",
                    "extra_envs": {},
                    "reason": "fake",
                }
            ],
            "patches_written": [],
            "summary": "fake claude subprocess output",
            "confidence": 0.5,
        }
    )
    body = """#!/usr/bin/env bash
set -e
# Parse --add-dir paths (first is worktree, second is workspace).
ADD_DIRS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --add-dir) ADD_DIRS+=("$2"); shift 2 ;;
    *) shift ;;
  esac
done
WORKTREE="${ADD_DIRS[0]:-}"
WORKSPACE="${ADD_DIRS[1]:-}"
if [[ -n "$WORKTREE" && -f "$WORKTREE/prompt.md" ]]; then
  WORKSPACE="$WORKTREE"
fi
"""
    if behavior == "done_only":
        body += f"""
cat > "$WORKSPACE/specialist_done.json" <<'EOF'
{payload_json}
EOF
exit 0
"""
    elif behavior == "done_with_patch":
        patch_payload = json.dumps(
            {
                **(payload or {}),
                "gap_canonical_id": "gap.test.example",
                "domain": "serving_specialist",
                "proposal_set": [
                    {
                        "name": "patched_variant",
                        "extra_args": "",
                        "extra_envs": {},
                        "reason": "see patch",
                    }
                ],
                "patches_written": ["patches/001_test.patch"],
                "summary": "fake patch-authoring specialist",
                "confidence": 0.7,
            }
        )
        body += f"""
mkdir -p "$WORKTREE/patches"
cat > "$WORKTREE/patches/001_test.patch" <<'EOF'
diff --git a/dummy.txt b/dummy.txt
new file mode 100644
--- /dev/null
+++ b/dummy.txt
@@ -0,0 +1 @@
+pr-a2 patch
EOF
cat > "$WORKSPACE/specialist_done.json" <<'EOF'
{patch_payload}
EOF
exit 0
"""
    elif behavior == "done_with_env":
        body += """
cat > "$WORKSPACE/specialist_done.json" <<EOF
{
  "gap_canonical_id": "gap.test.example",
  "domain": "serving_specialist",
  "proposal_set": [],
  "patches_written": [],
  "summary": "env echo",
  "confidence": 0.0,
  "hip_visible": "$HIP_VISIBLE_DEVICES",
  "cuda_visible": "$CUDA_VISIBLE_DEVICES",
  "rocr_visible": "$ROCR_VISIBLE_DEVICES"
}
EOF
exit 0
"""
    elif behavior == "done_with_llm_env":
        # Echo the LLM-transport stability env for the dispatcher assertion.
        body += """
cat > "$WORKSPACE/specialist_done.json" <<EOF
{
  "gap_canonical_id": "gap.test.example",
  "domain": "serving_specialist",
  "proposal_set": [],
  "patches_written": [],
  "summary": "llm env echo",
  "confidence": 0.0,
  "api_timeout_ms": "$API_TIMEOUT_MS",
  "disable_autoupdater": "$DISABLE_AUTOUPDATER",
  "disable_nonessential": "$CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"
}
EOF
exit 0
"""
    elif behavior == "done_with_stream_json":
        # Zeroed per-message usage with the real counts only on the result row, as a GLM gateway streams it.
        zeroed = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
        stream = [
            {"type": "system", "subtype": "init", "model": "glm-5-3"},
            {
                "type": "assistant",
                "message": {
                    "id": "m1",
                    "model": "glm-5-3",
                    "usage": zeroed,
                    "content": [{"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"command": "ls"}}],
                },
            },
            {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "ok"}]}},
            {"type": "assistant", "message": {"id": "m2", "model": "glm-5-3", "usage": zeroed, "content": []}},
            {
                "type": "result",
                "usage": {
                    "input_tokens": 50632,
                    "cache_read_input_tokens": 291392,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 7542,
                },
            },
        ]
        stream_lines = "\n".join(json.dumps(row) for row in stream)
        body += f"""
cat <<'EOF'
{stream_lines}
EOF
cat > "$WORKSPACE/specialist_done.json" <<'EOF'
{payload_json}
EOF
exit 0
"""
    elif behavior == "crash":
        body += "exit 3\n"
    elif behavior == "no_done":
        body += "exit 0\n"
    elif behavior == "partial_then_crash":
        # Write only the partial checkpoint, then die before the final done.json.
        body += f"""
cat > "$WORKSPACE/specialist_done.partial.json" <<'EOF'
{payload_json}
EOF
exit 3
"""
    elif behavior == "partial_then_done":
        # Checkpoint first, wait for the reaper to see it, then exit normally.
        body += f"""
cat > "$WORKSPACE/specialist_done.partial.json" <<'EOF'
{payload_json}
EOF
sleep 1
cat > "$WORKSPACE/specialist_done.json" <<'EOF'
{payload_json}
EOF
exit 0
"""
    elif behavior == "hang":
        # Sleep past any wall budget without writing done.json.
        body += "sleep 600\n"
    else:
        raise ValueError(f"unknown behavior {behavior!r}")
    script_path.write_text(body, encoding="utf-8")
    script_path.chmod(script_path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return script_path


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


@pytest.fixture
def progress_cadence(monkeypatch) -> "ProgressCadence":
    """A :class:`ProgressCadence` with the heartbeat tick on the same timescale."""
    from hyperloom.rounds import task_progress

    monkeypatch.setattr(
        task_progress,
        "_OUTPUT_HEARTBEAT_INTERVAL_S",
        task_progress._OUTPUT_HEARTBEAT_INTERVAL_S / PROGRESS_TIME_SCALE,
    )
    return ProgressCadence()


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

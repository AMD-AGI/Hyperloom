# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Covers the LLM-transport stability env helper and the process-group kill in ``_run_subprocess`` that reaps a hung grandchild instead of orphaning it."""

from __future__ import annotations

import io
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from hyperloom_common.llm.llm_stability_env import apply_llm_stability_env
from hyperloom.orchestrator.actions.executors._kernel_agent_tool import _run_subprocess, _tool_label
from hyperloom.rounds.task_progress import progress_scope

from .conftest import chatty_child


def test_apply_llm_stability_env_sets_defaults():
    env: dict[str, str] = {}
    apply_llm_stability_env(env)
    # API_TIMEOUT_MS is opt-in: some clients treat it as a total request timeout that can kill a legitimate long
    # streaming response.
    assert "API_TIMEOUT_MS" not in env
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert env["DISABLE_AUTOUPDATER"] == "1"


def test_apply_llm_stability_env_respects_operator_override():
    env = {"API_TIMEOUT_MS": "60000"}
    apply_llm_stability_env(env)
    # Must not clobber an operator-set value.
    assert env["API_TIMEOUT_MS"] == "60000"
    assert env["DISABLE_AUTOUPDATER"] == "1"












@pytest.mark.parametrize("stream_name", ["stdout", "stderr"])
def test_stream_capture_tees_partial_output_before_child_exit(monkeypatch, stream_name):
    """A partial UTF-8 codepoint counts as activity without blocking the visible prefix."""
    from hyperloom.rounds.subprocess_kill import _StreamCapture

    mirrored = threading.Event()
    activity = threading.Event()

    class Sink(io.StringIO):
        def write(self, data):
            written = super().write(data)
            mirrored.set()
            return written

    sink = Sink()
    monkeypatch.setattr(sys, stream_name, sink)
    descriptor = 1 if stream_name == "stdout" else 2
    script = (
        f"import os,sys; os.write({descriptor}, b'A\\xe2'); "
        "sys.stdin.buffer.read(1); "
        f"os.write({descriptor}, b'\\x82\\xacB')"
    )
    with subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        capture = _StreamCapture(proc, on_output=activity.set)
        capture.start()
        try:
            assert activity.wait(5), "partial bytes never registered as output activity"
            assert mirrored.wait(5), "output without a newline was not mirrored before EOF"
            assert proc.poll() is None, "the child must still be waiting for the parent"
            assert sink.getvalue() == "A"
            proc.stdin.write(b"x")
            proc.stdin.flush()
            assert proc.wait(timeout=5) == 0
            stdout, stderr = capture.finish()
            expected = "A€B"
            assert (stdout if stream_name == "stdout" else stderr) == expected
            assert (stderr if stream_name == "stdout" else stdout) == ""
            assert sink.getvalue() == expected
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            capture.finish()







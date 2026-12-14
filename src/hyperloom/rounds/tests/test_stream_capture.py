# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The round's stream capture tees a partial line before the child exits."""

from __future__ import annotations

import io
import subprocess
import sys
import threading

import pytest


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

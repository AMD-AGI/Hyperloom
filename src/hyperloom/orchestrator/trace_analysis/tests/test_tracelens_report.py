# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The optional TraceLens report: off by default, run in the background beside the digest when switched on, and its
outcome, including a timeout, recorded in ``status.json`` without touching the digest's own analysis."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from hyperloom.orchestrator.trace_analysis import tracelens_report as tl
from hyperloom.orchestrator.trace_analysis.digest import DigestFiles, TraceDigest, analyse, write_digest
from hyperloom.orchestrator.trace_analysis.tests import final_probe as probe


@pytest.fixture
def digested(tmp_path: Path) -> tuple[TraceDigest, DigestFiles]:
    digest = analyse(probe.write_profile(tmp_path / "profile"), workload=None, card=None)
    return digest, write_digest(digest, tmp_path / "digest")


def _fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cli = bin_dir / tl.TRACELENS_CLI
    cli.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")


def _settled(out_dir: Path, deadline_sec: float = 30.0) -> dict:
    stop = time.monotonic() + deadline_sec
    while time.monotonic() < stop:
        status = json.loads((out_dir / tl.STATUS_FILE).read_text())
        if status["state"] != tl.RUNNING:
            return status
        time.sleep(0.2)
    raise AssertionError("the TraceLens report never settled")


def test_the_report_is_off_by_default_and_leaves_the_digest_alone(digested, monkeypatch) -> None:
    monkeypatch.delenv(tl.TRACELENS_REPORT_ENV, raising=False)
    digest, files = digested
    before = files.markdown.read_text()

    assert tl.start_report(digest, files) is None
    assert files.markdown.read_text() == before and not (files.markdown.parent / tl.REPORT_DIR).exists()


def test_a_switched_on_report_runs_on_the_digests_trace_and_the_digest_points_at_it(
    digested, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv(tl.TRACELENS_REPORT_ENV, "1")
    _fake_cli(tmp_path, monkeypatch, 'echo "$@" > "$(dirname "$0")/args"')
    digest, files = digested

    out_dir = tl.start_report(digest, files)

    assert out_dir == files.markdown.parent / tl.REPORT_DIR
    assert _settled(out_dir)["state"] == tl.SUCCEEDED
    args = (tmp_path / "bin" / "args").read_text()
    assert f"--profile_json_path {digest.trace}" in args and f"--capture_folder {digest.capture}" in args
    assert f"`{out_dir}`" in files.markdown.read_text()


def test_a_report_past_its_budget_is_recorded_as_timed_out(digested, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(tl.TRACELENS_REPORT_ENV, "1")
    monkeypatch.setenv(tl.TRACELENS_REPORT_TIMEOUT_ENV, "1")
    _fake_cli(tmp_path, monkeypatch, "sleep 30")
    digest, files = digested

    status = _settled(tl.start_report(digest, files))

    assert (status["state"], status["timeout_sec"]) == (tl.TIMED_OUT, 1)

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A local run that cannot isolate its agents says so: one WARNING when the optimize command starts, before any agent
runs, and a line in the session's final report (the full one and the safety net), with the launches that ran
unconfined."""

from __future__ import annotations

import logging

import pytest

from hyperloom.common import agent_isolation
from hyperloom.common.agent_isolation import NoIsolation, unconfined_launch

_ABSENT = "bubblewrap: not found on PATH"


def test_a_local_run_without_bubblewrap_warns_once_at_start_up(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=agent_isolation.__name__):
        report = agent_isolation.announce_agent_isolation()
        unconfined_launch(NoIsolation(report.reasons[:2]))

    assert [record.getMessage().split(":")[0] for record in caplog.records] == [
        "agents run unconfined on this host, as before"
    ]
    assert _ABSENT in caplog.records[0].getMessage()


def _said(count: int) -> tuple[str, ...]:
    report = agent_isolation.announce_agent_isolation()
    for _ in range(count):
        unconfined_launch(NoIsolation(report.reasons[:2]))
    lines = agent_isolation.session_isolation_lines()
    assert lines[0] == report.line() and len(lines) == (2 if count else 1)
    return lines

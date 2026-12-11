# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A local run that cannot isolate its agents says so: one WARNING when it starts, before any agent runs."""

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

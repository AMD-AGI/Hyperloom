# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixtures for the agent launch tests."""

from __future__ import annotations

import pytest

from hyperloom_common.gpu_card import SESSION_CARD_ENV
from hyperloom.specialist.launch.tests._isolation import isolate_agent_isolation
from hyperloom.common.workspace import ENV_CURRENT_SESSION_DIR


@pytest.fixture(autouse=True)
def _isolate_agent_launch_env(monkeypatch):
    """Isolate a test from the host: no session-dir pin, no session card, no live GPU power sampling, and every agent
    launched as on a host without bubblewrap unless the test picks a tier itself."""
    monkeypatch.delenv(ENV_CURRENT_SESSION_DIR, raising=False)
    monkeypatch.delenv(SESSION_CARD_ENV, raising=False)
    monkeypatch.setenv("HYPERLOOM_GPU_POWER_SAMPLING", "0")
    isolate_agent_isolation(monkeypatch)

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from hyperloom.common.workload_signature import workload_signature

_WORKLOAD = {"conc": 8, "isl": 1024, "osl": 1024, "precision": "bf16", "tp": 8}


def test_the_digest_keys_on_the_sessions_benchmark_mode_and_never_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Breakdowns and the explore ledger persist the digest and readers compare it across sessions, so its value is
    fixed. An AgentX and a synthetic session at one shape never share it; the shell's AgentX switch is not read."""
    monkeypatch.setenv("HYPERLOOM_AGENTX", "1")

    assert workload_signature(_WORKLOAD, "synthetic") == workload_signature(_WORKLOAD, "") == "99c9f98e06e9"
    assert workload_signature(_WORKLOAD, "agentx") == "e103c75327e1"


def test_a_workload_left_at_its_unrecorded_defaults_has_no_signature() -> None:
    assert workload_signature({"conc": 0, "isl": 0, "osl": 0, "precision": "", "tp": 0}, "synthetic") == ""

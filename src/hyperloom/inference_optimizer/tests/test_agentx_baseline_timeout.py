# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixed benchmark caps remain independent of AgentX client warmup settings."""

from __future__ import annotations


from hyperloom.rounds.workload.agentx_switch import apply_agentx_switch


def _clear(monkeypatch):
    for key in (
        "HYPERLOOM_AGENTX",
        "AGENTX_WARMUP_GRACE_PERIOD",
        "AGENTX_WARMUP_GRACE_CONC",
        "CONC",
        "INFERENCE_OPTIMIZER_BENCHMARK_TIMEOUT_SEC",
    ):
        monkeypatch.delenv(key, raising=False)


def test_agentx_switch_keeps_profile_yaml_cap(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("AGENTX_DURATION", "50000")
    bench = {"framework": "sglang", "timeout_seconds": 14400}
    apply_agentx_switch(bench, active=True)
    assert bench["timeout_seconds"] == 14400


# --- the grace declares which concurrency it was measured at -------------------

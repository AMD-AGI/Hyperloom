# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""AgentX default-budget note, search-scope collapse, and the session-level guards."""

from __future__ import annotations

import pytest


# --- resume staleness ---------------------------------------------------------


def test_agentic_backend_names_inferencex_unless_mlperf_is_asked_for():
    from hyperloom.common.agentx_workload import agentic_backend

    assert agentic_backend({}) == "inferencex"
    assert agentic_backend({"HYPERLOOM_AGENTIC_BACKEND": "inferencex"}) == "inferencex"
    assert agentic_backend({"HYPERLOOM_AGENTIC_BACKEND": "MLPerf"}) == "mlperf"


def test_agentic_backend_refuses_a_value_that_names_no_backend():
    from hyperloom.common.agentx_workload import agentic_backend
    from hyperloom_common.env import EnvValueError

    with pytest.raises(EnvValueError, match="HYPERLOOM_AGENTIC_BACKEND"):
        agentic_backend({"HYPERLOOM_AGENTIC_BACKEND": "MLPerf-v6"})

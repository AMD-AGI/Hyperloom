# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A bridge patch reaches the benchmark only behind a default-off switch."""

from __future__ import annotations


from hyperloom.rounds.runtime_findings import RESTORED_PATH_RULES, restores_disabled_path

GATE_FINDING = "feature_disabled:HIP shared experts fusion"


def test_restored_path_rules_are_the_perf_path_fix_rules():
    assert RESTORED_PATH_RULES == {
        "feature_disabled",
        "capability_disabled",
        "comm.custom_ar_disabled",
        "comm.multimem_allgather_disabled",
    }
    assert restores_disabled_path(GATE_FINDING)
    assert not restores_disabled_path("vllm.unknown_env:VLLM_FOO")
    assert not restores_disabled_path("")

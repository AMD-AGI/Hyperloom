# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A server argv the installed parser refuses costs a probe, not a launch, and is recorded at the parse rung."""

from __future__ import annotations

from pathlib import Path

from hyperloom.common.bringup import LadderStage
from hyperloom.orchestrator.actions.executors.tests.test_baseline_suite_round import _play, suite  # noqa: F401
from hyperloom.bringup import ARGV_INVALID, load_boot_observation
from hyperloom.inference_optimizer.session.session_paths import bringup_dir
from hyperloom.orchestrator.rehearsal import STAGE_FAILED, LaunchAttempt

_REFUSAL = "argument --attention-backend: invalid choice: 'fa4'"


def test_a_refused_argv_is_recorded_at_the_parse_rung(monkeypatch, suite):
    result, rounds = _play(
        monkeypatch,
        suite,
        LaunchAttempt(outcome=STAGE_FAILED, stage="argv_parse", message=_REFUSAL),
        baseline_double_run=False,
    )

    assert result["status"] == "failed"
    assert result["error_class"] == ARGV_INVALID
    assert _REFUSAL in result["error"]
    assert len(rounds.calls) == 1
    assert not Path(result["workspace"], "server.log").exists()

    assert Path(result["boot_observation_path"]).parent == bringup_dir(suite.session)
    loaded = load_boot_observation(result["boot_observation_path"])
    assert loaded.observation is not None, loaded.degraded
    assert loaded.observation.stage_failed == LadderStage.ARGV_PARSE
    assert _REFUSAL in loaded.observation.failure_text


def test_a_state_recorded_with_argv_repairs_still_loads():
    """Sessions written before the drop repair was removed carry its ledger; it is ignored."""
    from hyperloom.orchestrator.state._shared_state.enablement_round import EnablementRound

    loaded = EnablementRound.from_dict({"argv_repairs": ["0" * 64], "launch_log": "boot failed"})
    assert loaded.launch_log == "boot failed"
    assert not hasattr(loaded, "argv_repairs")

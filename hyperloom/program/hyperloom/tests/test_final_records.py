# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session's FINAL keeps the steps of its validation in the session's own directory, and ends its attempt when it
has chosen; which node a kept step must be of is read from what the session's toolbox knows."""

from __future__ import annotations

import json
from pathlib import Path

from hyperloom.scheduling.final import FinalSelector
from hyperloom.scheduling.final_steps import CHECKS_DIR, CHOSEN_FILE, REGRESSION, REPRODUCTION, SWEEP
from hyperloom.scheduling.tests.peer_fakes import BASE_IMAGE_DIGEST
from hyperloom.session.layout import SessionLayout
from hyperloom.session.requests import SessionChecks
from hyperloom.tests.test_skeleton import (  # noqa: F401
    SCRIPTS,
    SETTINGS,
    _stage,
    framework,
    no_branch_grace,
    no_knowledge_targets,
)
from hyperloom.toolbox.resume_guard import MeasuredOn


async def test_a_session_s_final_keeps_each_step_and_ends_its_attempt_when_it_has_chosen(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    stage.scripts = SCRIPTS

    outcome = await stage.run()

    assert outcome.final is not None and outcome.final.chosen is not None
    [attempt] = (stage.layout.final / CHECKS_DIR).iterdir()
    assert json.loads((attempt / CHOSEN_FILE).read_text()) == {"chosen": outcome.final.chosen.commit}
    validated = [check for check in outcome.final.checks if not check.error]
    assert validated, "a candidate was validated"
    for check in validated:
        kept = {path.stem for path in (attempt / check.candidate.commit).glob("*.json")}
        assert kept == {REPRODUCTION, SWEEP, REGRESSION}


def _node_of(layout: SessionLayout, measured_on: MeasuredOn | None) -> str | None:
    """The node the session's selector holds a kept step to."""

    checks = SessionChecks(None, None, None)  # type: ignore[arg-type]
    selector = FinalSelector.of_session(checks, SETTINGS, layout, measured_on)
    return selector._records._node  # type: ignore[union-attr]


def test_a_kept_step_is_held_to_the_node_of_a_session_on_this_machine_s_cards_alone(tmp_path: Path) -> None:
    layout = SessionLayout(tmp_path / "MB-session")
    here = MeasuredOn(layout.toolbox, "node-a", BASE_IMAGE_DIGEST, 8)

    assert _node_of(layout, here) == "node-a"
    assert _node_of(layout, None) is None, "a toolbox that says nothing of where its tests run"
    layout.runner_source.mkdir(parents=True)
    assert _node_of(layout, here) is None, "a session measured in a grant's sandboxes"

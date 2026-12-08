# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``rebuild-reports``: a session's breakdown and report rebuilt from its directory, with no GPU.

The rebuild builds the breakdown CLOSE builds, reads the directory without changing it, and writes a report that
leaves the session as unclosed as it was: what ``final-only``, a resume and a hosted restart make of the directory is
the same before and after.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from hyperloom.contracts.recipe import Recipe, RecipeError
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.orchestrator.conc_sweep.report import SUMMARY_FILE
from hyperloom_common.io import atomic_write_json
from hyperloom_multibranch import cli, offline_reports
from hyperloom_multibranch.blackboard.knowledge.breakdown import FILENAME, SESSION_VARIABLES
from hyperloom_multibranch.blackboard.knowledge.recipe_writeback import SKIPPED, FinalRecipe
from hyperloom_multibranch.blackboard.knowledge.tests.test_recipe_writeback import final
from hyperloom_multibranch.blackboard.rsi.archive import ARCHIVE_ENV
from hyperloom_multibranch.blackboard.tests.factories import FakeClock
from hyperloom_multibranch.blackboard.tests.sessions import METRIC, scripted_session
from hyperloom_multibranch.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom_multibranch.contracts.build import code_version
from hyperloom_multibranch.contracts.toolbox import QueueState
from hyperloom_multibranch.offline_reports import NOT_MADE, REBUILT, rebuild
from hyperloom_multibranch.repo.git_repo import GitExperimentRepo
from hyperloom_multibranch.scheduling import hosted_run
from hyperloom_multibranch.scheduling.close import (
    CLOSE_PHASE,
    CloseReport,
    ended_before_final,
    report_document,
)
from hyperloom_multibranch.scheduling.clock import Clock
from hyperloom_multibranch.scheduling.decisions import Decision, DecisionKind, DecisionLog
from hyperloom_multibranch.scheduling.final import FinalCandidate, FinalChoice
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.resumption import persisted_run
from hyperloom_multibranch.scheduling.stops import SessionStopReason, StopReport
from hyperloom_multibranch.scheduling.tests.test_close import (
    CHOICE,
    CHOSEN,
    HARD_STOP,
    ISOLATION,
    NOW,
    RAN_ON,
    REASON,
    ChosenRepo,
    _clean,
    _closer,
    _recorded,
    _this_process,
    layout,
)
from hyperloom_multibranch.tests.test_cli import _ended_before_final, eight_cards

__all__ = ["eight_cards", "final", "layout"]

SIGNALLED = "stopped by signal 15"
#: When the scheduler of these sessions recorded its decisions.
DECIDED_AT = NOW - 30.0
OUTPUTS = ("MB-reports/session_breakdown.json", "MB-reports/MB-report.json", "MB-reports/MB-report.md")


@pytest.fixture(autouse=True)
def unhosted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A machine that is given no framework image, node, Experience KB or RSI archive."""

    for name in (*SESSION_VARIABLES.values(), "HYPERLOOM_KB_URL", ARCHIVE_ENV):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
async def measured(layout: SessionLayout) -> SessionLayout:
    """A session with a baseline and judged tests on its blackboard, and no report: killed before CLOSE."""

    await scripted_session(layout.blackboard, FakeClock())
    return layout


class UnreadableRecipeRepo:
    """An experiment repository whose chosen commit holds a recipe that breaks the contract; a failure double."""

    async def read_recipe(self, commit: str) -> Recipe:
        raise RecipeError("the recipe names no components")


def _decide(layout: SessionLayout, *decisions: Decision) -> None:
    log = DecisionLog(layout.decisions, Clock(now=lambda: DECIDED_AT))
    for decision in decisions:
        log.record(decision)


def _close_began(reason: SessionStopReason, error: str = "") -> Decision:
    return Decision(DecisionKind.PHASE, CLOSE_PHASE, detail={"stop_reason": reason.value, "error": error})


def _files(root: Path) -> dict[str, str]:
    """Every file below ``root`` by its relative path, with the digest of what it holds."""

    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _rebuild_into(root: Path) -> int:
    return cli.main(["rebuild-reports", "--session-dir", str(root)])


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


async def _closed(layout: SessionLayout, recipe: FinalRecipe) -> dict[str, Any]:
    """Run CLOSE over ``layout`` with :data:`CHOICE` as the final choice; the breakdown it wrote."""

    blackboard = await scripted_session(layout.blackboard, FakeClock())
    await _closer(layout, blackboard, _clean(), recipe, None).close(REASON, CHOICE, "", HARD_STOP)
    return _read(layout.reports / FILENAME)


async def test_close_and_the_rebuild_build_the_same_breakdown_but_for_the_exports_the_rebuild_does_not_make(
    layout: SessionLayout, final: FinalRecipe, monkeypatch: pytest.MonkeyPatch
) -> None:
    by_close = await _closed(layout, final)
    monkeypatch.setattr(offline_reports, "GitExperimentRepo", lambda *_: ChosenRepo(final))

    rebuilt = (await asyncio.to_thread(rebuild, layout.root, NOW)).breakdown

    exported, exported_by_close = rebuilt.pop("exported_at_utc"), by_close.pop("exported_at_utc")
    assert exported and exported_by_close
    close, closed = rebuilt.pop("close"), by_close.pop("close")
    assert json.loads(json.dumps(rebuilt)) == by_close
    write_back, written_back = close.pop("kb_write_back"), closed.pop("kb_write_back")
    assert write_back == {**written_back, "status": SKIPPED, "reason": NOT_MADE}
    steps, made = close.pop("knowledge"), closed.pop("knowledge")
    assert steps.keys() == made.keys()
    assert {(step["status"], step["reason"]) for step in steps.values()} == {(SKIPPED, NOT_MADE)}
    assert json.loads(json.dumps(close)) == closed and close["final"]["commit_id"] == CHOSEN


def test_a_session_killed_before_close_is_rebuilt_as_killed_and_nothing_else_in_its_directory_changes(
    measured: SessionLayout, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _files(measured.root)
    assert ended_before_final(measured) is SessionStopReason.KILLED

    assert _rebuild_into(measured.root) == 0

    after = _files(measured.root)
    assert set(after) - set(before) == set(OUTPUTS)
    assert {path: digest for path, digest in after.items() if path not in OUTPUTS} == before
    report = _read(measured.report)
    assert (report["stop_reason"], report["error"], report["final"]) == ("killed", "", None)
    assert (report["exports_status"], report["exports"]) == ("pending", None)
    assert report[REBUILT]["breakdown"] == str(measured.reports / FILENAME)
    breakdown = _read(measured.reports / FILENAME)
    assert breakdown["baseline"] is not None and len(breakdown["tests"]) > 1
    assert breakdown["close"]["final"] is None and breakdown["close"]["kb_write_back"]["reason"] == NOT_MADE
    assert "## Rebuilt offline" in measured.report_markdown.read_text(encoding="utf-8")
    assert f"Wrote {measured.reports / FILENAME}" in capsys.readouterr().out
    assert ended_before_final(measured) is SessionStopReason.KILLED


def test_a_rebuild_names_no_image_or_node_of_the_machine_it_runs_on_and_the_build_that_wrote_the_session(
    measured: SessionLayout, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the process that ran the session knew its image and node; the session another tree wrote is read all the
    same, and the report names both builds."""

    monkeypatch.setenv("HYPERLOOM_IMAGE", "rocm/another:image")
    monkeypatch.setenv("NODE_NAME", "the-rebuilding-node")

    rebuilt = rebuild(measured.root, NOW)

    session = rebuilt.breakdown["metadata"]["session"]  # type: ignore[index]
    assert (session["image"], session["node_name"], session["code_revision"]) == (None, None, RAN_ON)
    assert rebuilt.report is not None
    note = rebuilt.report[REBUILT]
    assert note["session_written_by"] == {"package": "0.0", "git_sha": RAN_ON}  # type: ignore[index]
    assert note["by"] == {"package": code_version().package, "git_sha": code_version().git_sha}  # type: ignore[index]
    assert note["at"] == NOW  # type: ignore[index]


def test_the_stop_a_killed_session_had_begun_is_kept_beside_the_report_and_not_as_its_stop_reason(
    measured: SessionLayout,
) -> None:
    """A report that said ``signal`` would make a hosted restart take a session with no baseline for a closed one."""

    _decide(measured, _close_began(SessionStopReason.SIGNAL, SIGNALLED))

    report = rebuild(measured.root, NOW).report

    assert report is not None and (report["stop_reason"], report["closed_at"]) == ("killed", DECIDED_AT)
    note = report[REBUILT]
    assert (note["ending_source"], note["recorded"]) == ("close_phase", {"stop_reason": "signal", "error": SIGNALLED})  # type: ignore[index]


def test_rebuilding_a_session_that_left_no_report_twice_keeps_what_its_decision_log_holds(
    measured: SessionLayout,
) -> None:
    """The report the first rebuild wrote is not one the session left, so the second does not take its word. The
    choice FINAL made is not rebuilt as ``final``: the sweep reads a choice with its checks, which a report holds."""

    chosen = {"label": "integration", "branch": INTEGRATION_BRANCH, "commit": CHOSEN, "value": 1041.0}
    final_ran = Decision(DecisionKind.FINAL, "the higher value", detail={"chosen": chosen})
    _decide(measured, final_ran, _close_began(SessionStopReason.SIGNAL, SIGNALLED))

    assert _rebuild_into(measured.root) == 0
    first = _files(measured.root), _read(measured.report)
    assert _rebuild_into(measured.root) == 0

    report = _read(measured.report)
    assert (report["stop_reason"], report["final"], report["exports_status"]) == ("killed", None, "pending")
    assert report[REBUILT]["recorded"] == {"stop_reason": "signal", "error": SIGNALLED}
    assert report[REBUILT]["unreported_final_choice"] == chosen
    close = _read(measured.reports / FILENAME)["close"]
    assert (close["final"], close["selection"]) == (None, {})
    assert {**report, REBUILT: {**report[REBUILT], "at": 0}} == {**first[1], REBUILT: {**first[1][REBUILT], "at": 0}}
    assert set(_files(measured.root)) == set(first[0])


async def _killed_while_exporting(layout: SessionLayout, recipe: FinalRecipe) -> tuple[str, dict[str, object]]:
    """Leave ``layout`` as a session a signal stopped and its host killed while CLOSE exported: the commit FINAL
    chose, holding ``recipe``, and the report CLOSE wrote before its exports."""

    root = await GitExperimentRepo(layout.repo, LocalBlobStore(layout.blobs)).init_root(recipe.recipe)
    choice = FinalChoice(FinalCandidate("integration", INTEGRATION_BRANCH, root, 1041.0), (), "it held", METRIC, 64)
    stop = StopReport((), QueueState(), ("the toolbox did not close in time",))
    pending = CloseReport(SessionStopReason.SIGNAL, choice, None, stop, SIGNALLED, exports_pending=True)
    left = report_document(pending, layout.session_id, NOW - 5.0, None)
    atomic_write_json(layout.report, left)
    return root, left


async def test_the_report_close_wrote_before_its_exports_keeps_its_ending_and_gains_the_breakdown(
    measured: SessionLayout, final: FinalRecipe
) -> None:
    root, left = await _killed_while_exporting(measured, final)

    assert await asyncio.to_thread(_rebuild_into, measured.root) == 0

    report = _read(measured.report)
    note = report.pop(REBUILT)
    assert report == json.loads(json.dumps(left)) and report["exports_status"] == "pending"
    assert (note["ending_source"], note["recorded"], note["unreported_final_choice"]) == ("report", None, None)
    close = _read(measured.reports / FILENAME)["close"]
    assert close["final"]["commit_id"] == root and close["final"]["recipe"] == final.recipe.to_document()
    assert close["selection"] == left["final"]
    assert {step["reason"] for step in close["knowledge"].values()} == {NOT_MADE}
    markdown = measured.report_markdown.read_text(encoding="utf-8")
    assert "Stop reason: signal" in markdown and f"Chosen: integration `{root}`" in markdown
    assert ended_before_final(measured) is SessionStopReason.SIGNAL
    assert await asyncio.to_thread(_rebuild_into, measured.root) == 0
    assert {**_read(measured.report), REBUILT: None} == {**report, REBUILT: None}


async def test_a_rebuild_writes_no_launch_script_and_keeps_the_one_close_left(
    measured: SessionLayout, final: FinalRecipe
) -> None:
    await _killed_while_exporting(measured, final)

    assert await asyncio.to_thread(_rebuild_into, measured.root) == 0
    assert not measured.launch_script.exists()

    measured.launch_script.parent.mkdir(parents=True, exist_ok=True)
    measured.launch_script.write_text("# the launch CLOSE wrote before it was killed\n", encoding="utf-8")
    assert await asyncio.to_thread(_rebuild_into, measured.root) == 0

    assert measured.launch_script.read_text(encoding="utf-8") == "# the launch CLOSE wrote before it was killed\n"
    assert _read(measured.report)["exports"] is None
    assert "Launch script" not in measured.report_markdown.read_text(encoding="utf-8")


@pytest.mark.parametrize("baseline", [True, False], ids=["with a baseline", "before its baseline"])
def test_a_rebuild_leaves_what_final_only_and_a_hosted_restart_make_of_the_session(
    tmp_path: Path, baseline: bool
) -> None:
    """The session began its stop for a signal and was killed before the stop ended."""

    layout = _ended_before_final(tmp_path / "MB-earlier-session", baseline=baseline)
    layout.report.unlink()
    _decide(layout, _close_began(SessionStopReason.SIGNAL, SIGNALLED))
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")

    def taken() -> tuple[object, ...]:
        earlier = hosted_run.take_over_earlier_session(state_dir)
        return (persisted_run(layout.root).ended, earlier.finish, earlier.left, earlier.closed, earlier.sweep)

    before = taken()
    assert before[0] is SessionStopReason.KILLED and (before[1] if baseline else before[2]) is not None

    assert _rebuild_into(layout.root) == 0

    assert taken() == before and not layout.final_only_lock.exists()
    assert _read(layout.report)[REBUILT]["recorded"]["stop_reason"] == "signal"


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda layout: layout.manifest.unlink(), "is no multi-branch session that ran"),
        (lambda layout: layout.manifest.write_text("{", encoding="utf-8"), "is no multi-branch session that ran"),
        (lambda layout: layout.report.write_text("{}", encoding="utf-8"), "does not say how the session ended"),
        (lambda layout: _recorded(layout, _this_process("b01")), "is still running as"),
        (lambda layout: layout.final_only_lock.write_text("1\n", encoding="utf-8"), "is held"),
    ],
    ids=["no manifest", "an unreadable manifest", "an unreadable report", "a live process", "a held lock"],
)
def test_a_directory_the_rebuild_cannot_take_is_refused_and_nothing_is_written(
    measured: SessionLayout, damage: Any, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    damage(measured)
    before = _files(measured.root)

    assert _rebuild_into(measured.root) == cli.EXIT_USAGE

    assert message in capsys.readouterr().err and _files(measured.root) == before


def test_a_breakdown_that_cannot_be_written_fails_the_rebuild(
    measured: SessionLayout, capsys: pytest.CaptureFixture[str]
) -> None:
    below_a_file = measured.manifest / "breakdown.json"

    done = cli.main(["rebuild-reports", "--session-dir", str(measured.root), "--output", str(below_a_file)])

    assert done == cli.EXIT_FAILED and "rebuild-reports: " in capsys.readouterr().err
    assert not measured.report.exists()


async def test_a_chosen_recipe_that_cannot_be_read_fails_the_rebuild(
    layout: SessionLayout,
    final: FinalRecipe,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    await _closed(layout, final)
    monkeypatch.setattr(offline_reports, "GitExperimentRepo", lambda *_: UnreadableRecipeRepo())
    elsewhere = tmp_path / "rebuilt.json"

    done = await asyncio.to_thread(
        cli.main, ["rebuild-reports", "--session-dir", str(layout.root), "--output", str(elsewhere)]
    )

    assert done == cli.EXIT_FAILED and "RecipeError: the recipe names no components" in capsys.readouterr().err
    assert not elsewhere.exists()


async def test_a_closed_session_keeps_the_breakdown_close_wrote_and_is_rebuilt_only_elsewhere(
    layout: SessionLayout, final: FinalRecipe, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its breakdown records the write-back and the knowledge steps CLOSE made, which a rebuild would lose."""

    await _closed(layout, final)
    monkeypatch.setattr(offline_reports, "GitExperimentRepo", lambda *_: ChosenRepo(final))
    sweep = {"status": "succeeded", "summary": {"points": 3}}
    atomic_write_json(layout.reports / SUMMARY_FILE, sweep)
    before = _files(layout.root)
    elsewhere = tmp_path / "rebuilt.json"

    assert await asyncio.to_thread(_rebuild_into, layout.root) == cli.EXIT_USAGE
    written = await asyncio.to_thread(
        cli.main, ["rebuild-reports", "--session-dir", str(layout.root), "--output", str(elsewhere)]
    )

    assert written == 0 and _files(layout.root) == before
    rebuilt = _read(elsewhere)
    assert rebuilt["close"]["kb_write_back"]["reason"] == NOT_MADE and rebuilt["conc_sweep_summary"] == sweep


async def test_a_closed_session_whose_exports_failed_gains_the_breakdown_and_keeps_its_report(
    measured: SessionLayout,
) -> None:
    failed = CloseReport(REASON, None, None, StopReport((), QueueState()), "")
    atomic_write_json(measured.report, report_document(failed, measured.session_id, NOW, ISOLATION))
    report = measured.report.read_bytes()

    assert await asyncio.to_thread(_rebuild_into, measured.root) == 0

    assert measured.report.read_bytes() == report and not measured.report_markdown.exists()
    assert _read(measured.reports / FILENAME)["close"]["kb_write_back"]["reason"] == NOT_MADE


def test_a_dry_run_writes_nothing_and_prints_the_breakdown_when_asked(
    measured: SessionLayout, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _files(measured.root)

    done = cli.main(["rebuild-reports", "--session-dir", str(measured.root), "--dry-run", "--print"])

    summary, _, printed = capsys.readouterr().out.partition("\n")
    assert done == 0 and _files(measured.root) == before
    assert f"session_id={measured.session_id}  stop_reason=killed  stop_reason_source=none" in summary
    assert json.loads(printed)["close"]["kb_write_back"]["reason"] == NOT_MADE

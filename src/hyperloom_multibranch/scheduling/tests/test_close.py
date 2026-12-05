# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLOSE: everything is stopped first, then the exports land in the MB- directories and the KB gets the final recipe.

Both are bounded by the hard stop, and the report is written whatever became of the exports. The report is also read
back: it says how a session ended and whether FINAL may still be run over its directory, together with the processes
the session recorded, which say whether anything of it is still running. A session that was killed left no report at
all, and only those records.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import time
from collections.abc import Collection
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from hyperloom_common.io import append_jsonl, atomic_write_json
from hyperloom.common.owner_scope import local_owner_scope
from hyperloom.common.outside_facts.rule_pack import rule_pack_identity
from hyperloom.contracts.recipe import LaunchConfig, Recipe
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.orchestrator.knowledge.remote_recipe import KBStoreError
from hyperloom.orchestrator.knowledge.remote_recipe.client import RemoteRecipeClient
from hyperloom.contracts.recipe import PatchRef
from hyperloom_multibranch.contracts.blackboard import INTEGRATION_BRANCH, Role, Writer
from hyperloom_multibranch.contracts.blackboard.records import BlackboardSnapshot
from hyperloom_multibranch.contracts.blackboard.vocab import MergeOutcome, UsageSource
from hyperloom_multibranch.contracts.repo import RebasedPatch, ReplacedPatch, ResolvedPatch
from hyperloom_multibranch.contracts.toolbox import QueueState
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.blackboard.knowledge.recipe_writeback import FinalRecipe
from hyperloom.inference_optimizer.session.base_launch import write_base_launch
from hyperloom.orchestrator.state.base_launch import freeze_base
from hyperloom_multibranch.blackboard.knowledge.tests.fakes import FakeRecipeStore
from hyperloom_multibranch.blackboard.knowledge.tests.test_breakdown import frozen_base_launch
from hyperloom_multibranch.blackboard.knowledge.tests.test_recipe_writeback import final
from hyperloom_multibranch.blackboard.rsi.archive import ARCHIVE_ENV, ARCHIVED, SKIPPED
from hyperloom_multibranch.blackboard.rsi.authoring import PLAYBOOK_SYSTEM_PROMPT
from hyperloom_multibranch.blackboard.rsi.lesson_curation import NO_LESSONS
from hyperloom_multibranch.blackboard.knowledge.warm_start import PreparedReplay, WarmLead
from hyperloom_multibranch.blackboard.rsi.session import (
    DISABLED,
    NO_KB,
    WRITTEN,
    CloseStep,
    CloseTargets,
    KnowledgeClose,
    close_knowledge,
)
from hyperloom_multibranch.scheduling import exports
from hyperloom_multibranch.blackboard.tests.factories import FakeClock
from hyperloom_multibranch.blackboard.tests.sessions import METRIC, scripted_session
from hyperloom_multibranch.scheduling.close import (
    CLOSE_PHASE,
    CloseReport,
    Closer,
    EndingSource,
    SessionBusy,
    ended_before_final,
    report_document,
    report_markdown,
    session_ending,
)
from hyperloom_multibranch.scheduling.clock import Clock
from hyperloom_multibranch.scheduling.decisions import Decision, DecisionKind, DecisionLog
from hyperloom_multibranch.scheduling.exports import (
    CloseAuthoring,
    ExportServices,
    ExportSources,
    SessionExports,
    step_lines,
)
from hyperloom_multibranch.scheduling.llm import recorded
from hyperloom_multibranch.scheduling.tests.peer_fakes import ScriptedCompletion
from hyperloom_multibranch.scheduling.final import CandidateCheck, FinalCandidate, FinalChoice
from hyperloom_multibranch.scheduling.integrator import (
    ADOPTING_LEAD,
    SUPERSEDED,
    ConflictLoss,
    MergeReport,
    _decision,
)
from hyperloom_multibranch.scheduling.launch_isolation import LaunchIsolation
from hyperloom_multibranch.scheduling.layout import SessionLayout, create_session
from hyperloom_multibranch.scheduling.manifest import CodeVersion, SessionManifest
from hyperloom_multibranch.scheduling.roster import RosterCaps
from hyperloom_multibranch.scheduling.settings import InferenceXShape, KernelOptimizer, RunSettings, Workload
from hyperloom_multibranch.scheduling.processes import SCHEDULER_BRANCH, ProcessRecord
from hyperloom_multibranch.scheduling.stops import SessionStopReason, StopReport

__all__ = ["final"]

NOW = 1_800_000_000.0
CLOCK = Clock(now=lambda: NOW)
#: Why the agent sandboxes ran unconfined, as the record says it.
UNCONFINED = "bubblewrap: not found"
#: How the session's agents were isolated, as its manifest recorded.
ISOLATION = LaunchIsolation("account", "none", "bwrap", True, (UNCONFINED,))
HARD_STOP = NOW + 60.0
#: Real seconds the clock in these tests lets the exports run before the hard stop passes.
SHORT_GRACE = 0.3
#: The commit the scripted session's integration head is at.
CHOSEN = "i1"
#: The reason the sessions these tests read back ended for.
REASON = SessionStopReason.TIME_EXHAUSTED
#: An ownership scope of a pod that is gone: another boot, so none of its pids is a process of this environment.
ANOTHER_POD = "0" * 32 + ":1:1"
#: A session that started long before this test process, so a pid it recorded is another process's by now.
LONG_AGO = 1_700_000_000.0
AGENT_ARGV = ("claude", "-p")
CHOICE = FinalChoice(
    FinalCandidate("integration", INTEGRATION_BRANCH, CHOSEN, 1041.0), (), "the higher value", METRIC, 64
)
LEFTOVER = ProcessRecord(4242, 4242, 0.0, "b01", ("sleep", "600"), "scope")
BUDGET_SECONDS = 2 * 3600.0
KB_URL = "HYPERLOOM_KB_URL"
#: The source revision the manifest of these sessions records, which the breakdown reports the session as having run on.
RAN_ON = "7c1d9a204"
SETTINGS = RunSettings(
    Workload("org/model", "vllm", 8, 16, "fp8", "mi355x", KernelOptimizer.FORGE, InferenceXShape(1024, 1024)),
    max_hours=BUDGET_SECONDS / 3600.0,
    max_gpu_hours=0.0,
    max_llm_usd=0.0,
    caps=RosterCaps(3, 2, 8),
    judge_interval_seconds=600.0,
)


class RecordingStopper:
    """A session stopper that records the stop and reports ``report``; a test double, not a placeholder."""

    def __init__(self, report: StopReport, events: list[str] | None = None) -> None:
        self.report = report
        self.reasons: list[SessionStopReason] = []
        self.events = [] if events is None else events

    async def stop_everything(self, reason: SessionStopReason, hard_stop_at: float) -> StopReport:
        self.reasons.append(reason)
        self.events.append(f"stop by {hard_stop_at}")
        return self.report


class BrokenBlackboard:
    """A blackboard whose disk fails while CLOSE reads it; a failure double, not a placeholder."""

    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def snapshot(self) -> BlackboardSnapshot:
        self.events.append("snapshot")
        raise OSError("disk gone")


class ReadAsTheExportsStart:
    """A blackboard whose first read keeps the report CLOSE had left by then, which is what a session killed while it
    exports leaves, and then fails as a lost disk does; a failure double, not a placeholder."""

    def __init__(self, layout: SessionLayout, events: list[str]) -> None:
        self.layout = layout
        self.events = events
        self.report: dict[str, Any] = {}
        self.markdown = ""

    async def snapshot(self) -> BlackboardSnapshot:
        self.events.append("snapshot")
        self.report = json.loads(self.layout.report.read_text())
        self.markdown = self.layout.report_markdown.read_text()
        raise OSError("disk gone")


class StuckBlackboard:
    """A blackboard whose disk hangs while CLOSE reads it; a failure double, not a placeholder."""

    async def snapshot(self) -> BlackboardSnapshot:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class BeforeBaseline:
    """The blackboard of a session stopped before PRELUDE recorded its baseline; a test double, not a placeholder."""

    def __init__(self, blackboard: LocalBlackboard) -> None:
        self.blackboard = blackboard

    async def snapshot(self) -> BlackboardSnapshot:
        return dataclasses.replace(await self.blackboard.snapshot(), baselines=())

    def __getattr__(self, name: str) -> Any:
        return getattr(self.blackboard, name)


class ChosenRepo:
    """The experiment repository as CLOSE reads it: the chosen commit's recipe only; a test double, not a
    placeholder."""

    def __init__(self, final: FinalRecipe) -> None:
        self.final = final

    async def read_recipe(self, commit: str) -> Recipe:
        assert commit == CHOSEN
        return self.final.recipe


class UnreachableStore(FakeRecipeStore):
    """A Recipe KB store that cannot be reached; a failure double, not a placeholder."""

    def get_rollup(self, *args: object, **kwargs: object) -> dict[str, object]:
        raise KBStoreError("connection refused")


@pytest.fixture(autouse=True)
def no_knowledge_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLOSE's knowledge steps find no archive unless a test names one, and no Experience KB in the environment."""

    monkeypatch.delenv(KB_URL, raising=False)
    monkeypatch.delenv(ARCHIVE_ENV, raising=False)


@pytest.fixture
async def blackboard(tmp_path: Path) -> LocalBlackboard:
    return await scripted_session(tmp_path / "blackboard", FakeClock())


@pytest.fixture
def layout(tmp_path: Path) -> SessionLayout:
    """A session directory as the run that reached CLOSE left it, the manifest its first act wrote included."""

    layout = create_session(tmp_path / "workspace", "model", CLOCK)
    SessionManifest(
        code_version=CodeVersion("0.0", RAN_ON),
        rule_pack=dict(rule_pack_identity()),
        session_id=layout.session_id,
        started_at=NOW,
        deadline=NOW + BUDGET_SECONDS,
        settings=SETTINGS,
        metric=METRIC,
        policy_versions={},
    ).write(layout.manifest)
    return layout


AUTHOR_MODEL = "author-model"


def _closer(
    layout: SessionLayout,
    blackboard: object,
    stopper: RecordingStopper,
    recipe: FinalRecipe,
    kb_client: RemoteRecipeClient | None,
    author: ScriptedCompletion | None = None,
    curator: ScriptedCompletion | None = None,
    warm_leads: tuple[WarmLead, ...] = (),
) -> Closer:
    """CLOSE with ``recipe`` committed as :data:`CHOSEN`, its files in the session's blob store and not in the
    repository; ``curator`` curates the lesson pool, and ``warm_leads`` are PRELUDE's leads."""

    author = author or ScriptedCompletion()
    curator = curator or ScriptedCompletion()
    blobs = LocalBlobStore(layout.blobs)
    for path in (
        *(patch.path for component in recipe.recipe.components for patch in component.patches),
        *(kernel.ref for kernel in recipe.recipe.kernels),
    ):
        blobs.put((recipe.files_root / path).read_bytes())
    sources = ExportSources(blackboard, ChosenRepo(recipe), blobs, warm_leads)
    services = ExportServices(kb_client, CloseAuthoring(author, AUTHOR_MODEL), CloseAuthoring(curator, AUTHOR_MODEL))
    exports = SessionExports(layout, sources, METRIC, BUDGET_SECONDS, services)  # type: ignore[arg-type]
    return Closer(layout, stopper, exports, CLOCK, ISOLATION)  # type: ignore[arg-type]


def _clean() -> RecordingStopper:
    return RecordingStopper(StopReport((), QueueState()))


async def test_close_publishes_the_final_recipe_exports_and_stops_everything(
    layout: SessionLayout,
    blackboard: LocalBlackboard,
    final: FinalRecipe,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ARCHIVE_ENV, str(tmp_path / "archive"))
    store = FakeRecipeStore(champion={"metric": "optimized_throughput", "session_id": "older", "value": 1000.0})
    stopper = _clean()
    author, curator = ScriptedCompletion(), ScriptedCompletion()
    reading = {"kind": "container_resources", "memory_peak_bytes": 2048, "oom_kill": 0}
    (layout.logs / "agents").mkdir(parents=True, exist_ok=True)
    (layout.logs / "agents" / "resources.jsonl").write_text(json.dumps(reading) + "\n", "utf-8")

    closer = _closer(layout, blackboard, stopper, final, RemoteRecipeClient(store), author, curator)
    report = await closer.close(SessionStopReason.TIME_EXHAUSTED, CHOICE, "", HARD_STOP)

    assert report.exports is not None and report.exports.kb_write_back.status == "written"
    assert store.promoted is not None and store.promoted[2] == 1041.0
    assert store.knowledge is not None
    assert store.knowledge["provenance"]["rule_pack"] == dict(rule_pack_identity())
    recipe_files = sorted(path.read_bytes() for path in final.files_root.rglob("*") if path.is_file())
    assert sorted(store.uploads.values()) == recipe_files and not any(layout.final.iterdir())
    assert (stopper.reasons, stopper.events) == ([SessionStopReason.TIME_EXHAUSTED], [f"stop by {HARD_STOP}"])
    assert report.exports.breakdown == layout.reports / "session_breakdown.json"
    breakdown = json.loads(report.exports.breakdown.read_text())
    assert breakdown["close"]["kb_write_back"]["status"] == "written"
    knowledge = breakdown["close"]["knowledge"]
    for step in ("experiences", "learnings"):
        assert (knowledge[step]["status"], knowledge[step]["reason"]) == (DISABLED, NO_KB)
    assert knowledge["archive"]["status"] == ARCHIVED and any((tmp_path / "archive").iterdir())
    assert [system for system, _user in author.calls] == [PLAYBOOK_SYSTEM_PROMPT]
    assert knowledge["playbook"]["status"] in (WRITTEN, SKIPPED)
    # The session wrote no learning, so the pool holds none to curate and the curator is not asked.
    assert (knowledge["lesson_curation"]["status"], knowledge["lesson_curation"]["reason"]) == (SKIPPED, NO_LESSONS)
    assert curator.calls == [] and knowledge["lessons"]["status"] == SKIPPED
    assert breakdown["metadata"]["session"]["code_revision"] == RAN_ON
    assert breakdown["metadata"]["container_resources"] == reading
    assert breakdown["close"]["final"]["commit_id"] == CHOSEN
    assert breakdown["close"]["selection"]["chosen"]["commit"] == CHOSEN
    assert (breakdown["close"]["selection"]["metric"], breakdown["close"]["selection"]["primary_conc"]) == (METRIC, 64)
    written = json.loads(layout.report.read_text())
    assert (written["stop_reason"], written["stop"]["clean"]) == ("time_exhausted", True)
    assert written["final"]["chosen"]["commit"] == CHOSEN and written["exports"]["knowledge"] == knowledge
    assert written["exports_status"] == "finished"
    assert written["agent_isolation"] == {
        "specialists": "account",
        "sandboxes": "none",
        "tests": "bwrap",
        "required": True,
        "reasons": [UNCONFINED],
    }
    assert all(check["regression_cases"] == 0 for check in breakdown["close"]["selection"]["checks"])
    markdown = layout.report_markdown.read_text()
    assert (
        markdown.splitlines()[4] == f"Agent isolation: specialists account, sandboxes none, tests bwrap: {UNCONFINED}"
    )
    assert "Chosen: integration `i1`" in markdown
    header = (
        f"| candidate | commit | eligible | {METRIC} at conc 64 | gain over baseline % | reproduced | vs its record % "
        "| refused by | waived for the root | regression cases | degraded concs | error |"
    )
    assert header in markdown
    assert f"Experiences: {DISABLED} {NO_KB}" in markdown
    assert f"Playbook: {knowledge['playbook']['status']}" in markdown
    assert f"Lesson curation: {SKIPPED} {NO_LESSONS}" in markdown
    assert f"Lesson standings: {knowledge['lesson_standings']['status']}" in markdown
    assert all(line in markdown.splitlines() for line in step_lines(report.exports.knowledge_steps()))
    assert len(step_lines(report.exports.knowledge_steps())) == len(knowledge)


async def test_the_breakdown_spend_includes_the_close_llm_calls(
    layout: SessionLayout,
    blackboard: LocalBlackboard,
    final: FinalRecipe,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``spend.llm_usd`` counts the playbook author's call, which CLOSE records after its first snapshot."""

    monkeypatch.setenv(ARCHIVE_ENV, str(tmp_path / "archive"))
    before = (await blackboard.snapshot()).llm_usd
    author = ScriptedCompletion(cost_usd=0.11)
    # The fixture's handle is an observer; CLOSE records the author's spend as the scheduler.
    scheduler = LocalBlackboard(blackboard.root, Writer(Role.SCHEDULER, "scheduler"), clock=blackboard._clock)
    closer = _closer(
        layout,
        blackboard,
        _clean(),
        final,
        None,
        author=recorded(author, scheduler, UsageSource.AUTHOR),  # type: ignore[arg-type]
    )

    report = await closer.close(SessionStopReason.TIME_EXHAUSTED, CHOICE, "", HARD_STOP)

    assert author.calls and report.exports is not None
    spend = json.loads(report.exports.breakdown.read_text())["spend"]
    assert spend["llm_usd"] == pytest.approx(before + 0.11)


async def test_a_later_close_rebuilds_the_breakdown_without_a_skipped_sweep(
    layout: SessionLayout,
    blackboard: LocalBlackboard,
    final: FinalRecipe,
) -> None:
    """A first FINAL that chose nothing leaves a ``skipped`` sweep in the report and the breakdown; a later CLOSE (a
    resume, a ``final-only``) rebuilds the breakdown without it, and the sweep that follows writes it again."""

    skipped = {
        "status": "skipped",
        "skip_reason": "no_optimization",
        "baseline": {"points": []},
        "optimized": {"points": []},
    }
    (layout.reports / "conc_sweep_summary.json").write_text(json.dumps(skipped))
    (layout.reports / "session_breakdown.json").write_text(json.dumps({"conc_sweep_summary": skipped}))

    closed = await _closer(layout, blackboard, _clean(), final, None).close(
        SessionStopReason.TIME_EXHAUSTED, CHOICE, "", HARD_STOP
    )

    assert closed.exports is not None
    assert "conc_sweep_summary" not in json.loads(closed.exports.breakdown.read_text())


async def test_the_close_breakdown_reports_the_base_frozen_in_the_toolbox(
    layout: SessionLayout,
    blackboard: LocalBlackboard,
    final: FinalRecipe,
) -> None:
    layout.toolbox.mkdir(parents=True, exist_ok=True)
    base = frozen_base_launch()
    write_base_launch(layout.toolbox, base)

    closed = await _closer(layout, blackboard, _clean(), final, None).close(
        SessionStopReason.TIME_EXHAUSTED, CHOICE, "", HARD_STOP
    )

    assert closed.exports is not None
    metadata = json.loads(closed.exports.breakdown.read_text())["metadata"]
    assert metadata["base_launch"]["source"] == base.to_document()["source"]
    assert metadata["base_launch"]["topology"] == base.to_document()["topology"]


async def test_a_session_stopped_before_its_baseline_asks_no_llm_and_leaves_the_archive_empty(
    layout: SessionLayout,
    blackboard: LocalBlackboard,
    final: FinalRecipe,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = tmp_path / "archive"
    monkeypatch.setenv(ARCHIVE_ENV, str(archive))
    author, curator = ScriptedCompletion(), ScriptedCompletion()
    closer = _closer(layout, BeforeBaseline(blackboard), _clean(), final, None, author, curator)

    report = await closer.close(SessionStopReason.SIGNAL, None, "", HARD_STOP)

    assert report.exports is not None and author.calls == curator.calls == []
    unarchived = CloseStep(SKIPPED, "no_profile_or_baseline")
    assert (report.exports.knowledge.archive, report.exports.playbook, report.exports.curation) == (unarchived,) * 3
    assert not [path for path in archive.rglob("*") if path.is_file()]


async def test_close_leaves_the_launch_script_of_the_final_choice_and_a_close_without_one_removes_it(
    layout: SessionLayout, blackboard: LocalBlackboard, final: FinalRecipe
) -> None:
    freeze_base(layout.toolbox, frozen_base_launch())

    await _closer(layout, blackboard, _clean(), final, None).close(SessionStopReason.SIGNAL, CHOICE, "", HARD_STOP)

    script = layout.launch_script
    assert json.loads(layout.report.read_text())["exports"]["launch_script"] == {
        "status": "finished",
        "reason": "",
        "path": str(script),
        "reference_caveat": "",
    }
    assert f"Launch script: {script}" in layout.report_markdown.read_text().splitlines()
    assert f"commit {CHOSEN}" in script.read_text() and "python3 -m sglang.launch_server" in script.read_text()

    no_choice = FinalChoice(None, (), "no candidate passed the final validation", METRIC, 64)
    await _closer(layout, blackboard, _clean(), final, None).close(SessionStopReason.SIGNAL, no_choice, "", HARD_STOP)

    report = json.loads(layout.report.read_text())
    assert (report["exports"]["launch_script"]["status"], report["exports"]["launch_script"]["path"]) == (
        "skipped",
        None,
    )
    assert "Launch script: skipped no final choice" in layout.report_markdown.read_text().splitlines()
    assert not script.exists()


async def test_a_launch_script_that_cannot_be_written_is_reported_and_close_carries_on(
    layout: SessionLayout, blackboard: LocalBlackboard, final: FinalRecipe
) -> None:
    """The base in the toolbox is not the one the session recorded; the script an earlier CLOSE left goes."""
    layout.toolbox.mkdir(parents=True, exist_ok=True)
    write_base_launch(layout.toolbox, frozen_base_launch())
    layout.launch_script.write_text("stale\n")

    await _closer(layout, blackboard, _clean(), final, None).close(SessionStopReason.SIGNAL, CHOICE, "", HARD_STOP)

    report = json.loads(layout.report.read_text())
    written = report["exports"]["launch_script"]
    assert (report["exports_status"], written["status"], written["path"]) == ("finished", "failed", None)
    assert written["reason"].startswith("BaseLaunchMismatch: ") and not layout.launch_script.exists()
    assert f"Launch script: failed {written['reason']}" in layout.report_markdown.read_text().splitlines()


async def test_without_a_kb_client_or_a_final_choice_the_write_back_is_recorded_as_not_made(
    layout: SessionLayout, blackboard: LocalBlackboard, final: FinalRecipe
) -> None:
    disabled = await _closer(layout, blackboard, _clean(), final, None).close(
        SessionStopReason.SIGNAL, CHOICE, "", HARD_STOP
    )
    assert disabled.exports is not None
    assert json.loads(disabled.exports.breakdown.read_text())["close"]["final"]["commit_id"] == CHOSEN
    no_choice = FinalChoice(None, (), "no candidate passed the final validation", METRIC, 64)
    skipped = await _closer(layout, blackboard, _clean(), final, RemoteRecipeClient(FakeRecipeStore())).close(
        SessionStopReason.PRELUDE_FAILED, no_choice, "prelude failed", HARD_STOP
    )

    assert disabled.exports.kb_write_back.status == "disabled"
    assert skipped.exports is not None
    assert (skipped.exports.kb_write_back.status, skipped.exports.kb_write_back.reason) == (
        "skipped",
        "no final choice",
    )
    close = json.loads(skipped.exports.breakdown.read_text())["close"]
    assert close["final"] is None and close["selection"]["chosen"] is None
    assert close["merges"] == NO_MERGES
    assert json.loads(layout.report.read_text())["error"] == "prelude failed"


#: ``close.merges`` of a session that merged nothing: no merge log, and no patch a model wrote.
NO_MERGES = {
    "attempts": {"merged": 0, "not_stackable": 0, "conflict_skipped": 0, "already_on_head": 0, "pending": 0},
    "conflicts": {
        "seen": 0,
        "rebased": 0,
        "replaced": 0,
        "resolved": 0,
        "lost": {"unresolved": 0, "truncated": 0, "resolver_unreached": 0},
    },
}


def _model_patch(replaces: str) -> ResolvedPatch:
    return ResolvedPatch("vllm", replaces, PatchRef(f"{replaces}.resolved.patch", "e" * 64), "resolver", "p1", 1)


def _rebased(path: str) -> RebasedPatch:
    return RebasedPatch("vllm", path, PatchRef(f"{path}.rebased.patch", "f" * 64))


async def test_close_counts_how_the_merges_went_and_met_conflicting_patches_from_the_merge_log(
    layout: SessionLayout, blackboard: LocalBlackboard, final: FinalRecipe
) -> None:
    swap = ReplacedPatch("vllm", ("patch/vllm/0001-old.patch",), PatchRef("patch/vllm/0002-new.patch", "a" * 64))
    written = (_model_patch("patch/vllm/0003-x.patch"), _model_patch("patch/vllm/0004-y.patch"))
    adopting = ADOPTING_LEAD.format("s3")
    merges = DecisionLog(layout.merges, CLOCK)
    for report in (
        MergeReport(
            "c1",
            "c0",
            MergeOutcome.MERGED,
            "gain +4.1%",
            replaced_patches=(swap,),
            rebased_patches=(_rebased("patch/vllm/0005-z.patch"),),
            resolved_patches=written,
        ),
        MergeReport(
            "c2",
            "i1",
            MergeOutcome.CONFLICT_SKIPPED,
            "patch/vllm/a.patch: no rewrite",
            rebased_patches=(_rebased("patch/vllm/0006-w.patch"),),
            lost_to=ConflictLoss.UNRESOLVED,
        ),
        MergeReport(
            "c3", "i1", MergeOutcome.CONFLICT_SKIPPED, "patch/vllm/b.patch: cut off", lost_to=ConflictLoss.TRUNCATED
        ),
        MergeReport(
            "c4",
            "i1",
            MergeOutcome.CONFLICT_SKIPPED,
            "patch/vllm/c.patch: timeout",
            lost_to=ConflictLoss.RESOLVER_UNREACHED,
        ),
        MergeReport("c5", "i1", MergeOutcome.CONFLICT_SKIPPED, "the merge does not combine: two kernels in one slot"),
        MergeReport("c6", "i1", MergeOutcome.PENDING, SUPERSEDED, resolved_patches=written[:1]),
        MergeReport(
            "c7",
            "i1",
            MergeOutcome.CONFLICT_SKIPPED,
            f"{adopting}: patch/vllm/d.patch: no rewrite",
            adopts="s3",
            lost_to=ConflictLoss.UNRESOLVED,
        ),
        MergeReport("c8", "i1", MergeOutcome.MERGED, "gain +2.0%"),
    ):
        merges.record(_decision(report))
    champion = {"champion": "kb-1", "onto": "c0", "request_id": "", "merged_commit": ""}
    merges.record(Decision(DecisionKind.MERGE, "its change is already on the integration head", "", champion))

    closed = await _closer(layout, blackboard, _clean(), final, None).close(REASON, CHOICE, "", HARD_STOP)

    assert closed.exports is not None
    assert json.loads(closed.exports.breakdown.read_text())["close"]["merges"] == {
        "attempts": {"merged": 2, "not_stackable": 0, "conflict_skipped": 5, "already_on_head": 0, "pending": 1},
        "conflicts": {
            "seen": 6,
            "rebased": 2,
            "replaced": 1,
            "resolved": 2,
            "lost": {"unresolved": 2, "truncated": 1, "resolver_unreached": 1},
        },
    }


def _lead(canonical_id: str, source_image: str | None) -> WarmLead:
    """A warm lead whose launch-only replay was built on ``source_image``; none prepared when ``None``."""

    replay = (
        None if source_image is None else PreparedReplay(canonical_id, None, LaunchConfig(), source_image=source_image)
    )
    return WarmLead(canonical_id, "earlier", {}, 5.0, None, "", {}, True, replay=replay)


async def test_close_marks_the_replays_of_the_champions_prelude_prepared_from_another_image(
    layout: SessionLayout, blackboard: LocalBlackboard, final: FinalRecipe, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[Collection[str]] = []
    targeted: list[CloseTargets] = []

    def spied(*args: Any, cross_image: Collection[str], targets: CloseTargets, **kwargs: Any) -> KnowledgeClose:
        closed.append(cross_image)
        targeted.append(targets)
        return close_knowledge(*args, cross_image=cross_image, targets=targets, **kwargs)

    monkeypatch.setattr(exports, "close_knowledge", spied)
    leads = (_lead("inference:other", "sha256:" + "b" * 64), _lead("inference:same", ""), _lead("inference:none", None))

    await _closer(layout, blackboard, _clean(), final, None, warm_leads=leads).close(REASON, CHOICE, "", HARD_STOP)

    assert closed == [frozenset({"inference:other"})]
    # The Experiences and the learnings go to the Experience KB the environment names.
    assert targeted == [CloseTargets(receipts=layout.reports, judge_transcript=layout.judge, blobs=layout.blobs)]


async def test_an_unreachable_kb_is_recorded_and_close_carries_on(
    layout: SessionLayout, blackboard: LocalBlackboard, final: FinalRecipe
) -> None:
    stopper = _clean()
    closer = _closer(layout, blackboard, stopper, final, RemoteRecipeClient(UnreachableStore()))

    report = await closer.close(SessionStopReason.TIME_EXHAUSTED, CHOICE, "", HARD_STOP)

    assert report.exports is not None and report.exports.kb_write_back.status == "failed"
    assert "connection refused" in report.exports.kb_write_back.reason
    assert stopper.reasons == [SessionStopReason.TIME_EXHAUSTED]


async def test_everything_is_stopped_before_the_exports_and_a_failed_export_is_reported(
    layout: SessionLayout, final: FinalRecipe
) -> None:
    events: list[str] = []
    stopper = RecordingStopper(StopReport((), QueueState()), events)

    report = await _closer(layout, BrokenBlackboard(events), stopper, final, None).close(
        SessionStopReason.SIGNAL, None, "", HARD_STOP
    )

    assert events == [f"stop by {HARD_STOP}", "snapshot"]
    assert report.exports is None and report.stop.clean
    written = json.loads(layout.report.read_text())
    assert (written["stop_reason"], written["exports"], written["stop"]["clean"]) == ("signal", None, True)
    assert written["exports_status"] == "failed"


async def test_the_report_is_written_once_the_stop_ended_and_before_the_first_export(
    layout: SessionLayout, final: FinalRecipe
) -> None:
    """A session killed while it exports leaves the report its readers take the stop reason and the choice from."""

    events: list[str] = []
    killed_here = ReadAsTheExportsStart(layout, events)
    stopper = RecordingStopper(StopReport((LEFTOVER,), QueueState(running_by_branch={"b01": 1})), events)

    await _closer(layout, killed_here, stopper, final, None).close(
        SessionStopReason.SIGNAL, CHOICE, "stopped by signal 15", HARD_STOP
    )

    assert events == [f"stop by {HARD_STOP}", "snapshot"]
    left = killed_here.report
    assert (left["stop_reason"], left["error"]) == ("signal", "stopped by signal 15")
    assert (left["exports_status"], left["exports"]) == ("pending", None)
    assert left["final"]["chosen"]["commit"] == CHOSEN
    assert left["stop"]["clean"] is False and [row["pid"] for row in left["stop"]["leftovers"]] == [4242]
    assert left["stop"]["queue"]["running_by_branch"] == {"b01": 1}
    assert (left["session_id"], left["closed_at"]) == (layout.session_id, NOW)
    assert "Exports: pending" in killed_here.markdown and "Stop reason: signal" in killed_here.markdown


async def test_exports_that_overrun_the_hard_stop_are_cut_and_the_report_still_written(
    layout: SessionLayout, final: FinalRecipe
) -> None:
    report = await _closer(layout, StuckBlackboard(), _clean(), final, None).close(
        SessionStopReason.TIME_EXHAUSTED, CHOICE, "", NOW + SHORT_GRACE
    )

    assert report.exports is None and report.stop.clean
    written = json.loads(layout.report.read_text())
    assert (written["exports"], written["exports_status"]) == (None, "failed")
    assert "Exports: not finished" in layout.report_markdown.read_text()


async def test_processes_and_tests_that_outlive_the_stop_are_reported(
    layout: SessionLayout, blackboard: LocalBlackboard, final: FinalRecipe
) -> None:
    stopper = RecordingStopper(StopReport((LEFTOVER,), QueueState(running_by_branch={"b01": 1})))

    report = await _closer(layout, blackboard, stopper, final, None).close(
        SessionStopReason.SIGNAL, None, "", HARD_STOP
    )

    assert not report.stop.clean
    written = json.loads(layout.report.read_text())
    assert written["stop"]["clean"] is False
    assert [row["pid"] for row in written["stop"]["leftovers"]] == [4242]
    assert written["stop"]["queue"]["running_by_branch"] == {"b01": 1}
    assert "processes left: [4242]" in layout.report_markdown.read_text()


def _written(
    layout: SessionLayout, stop_reason: SessionStopReason, final: FinalChoice | None, *, exporting: bool = False
) -> SessionLayout:
    """``MB-report.json`` as CLOSE writes it for a session that ended for ``stop_reason`` with ``final``: once its
    exports ended, or, when ``exporting``, before them, which is what a session killed while it exported left."""

    report = CloseReport(stop_reason, final, None, StopReport((), QueueState()), "", exports_pending=exporting)
    atomic_write_json(layout.report, report_document(report, layout.session_id, NOW, ISOLATION))
    return layout


def _recorded(layout: SessionLayout, record: ProcessRecord) -> SessionLayout:
    """``MB-pids.jsonl`` as a session leaves it, holding ``record`` alone."""

    append_jsonl(layout.pids, asdict(record))
    return layout


def _this_process(branch: str) -> ProcessRecord:
    """This test process as a running session recorded it: it started before the record was written, so the pid is
    the one the record names."""

    return ProcessRecord(os.getpid(), os.getpgid(0), time.time(), branch, AGENT_ARGV, local_owner_scope())


def test_a_report_of_a_session_that_closed_before_final_carries_its_stop_reason(layout: SessionLayout) -> None:
    assert ended_before_final(_written(layout, SessionStopReason.TIME_EXHAUSTED, None)) is REASON


def test_a_session_killed_before_it_could_close_ended_killed(layout: SessionLayout) -> None:
    dead = ProcessRecord(os.getpid(), os.getpgid(0), NOW, "b01", AGENT_ARGV, ANOTHER_POD)

    assert ended_before_final(_recorded(layout, dead)) is SessionStopReason.KILLED


def test_a_session_whose_processes_still_run_here_is_refused(layout: SessionLayout) -> None:
    with pytest.raises(SessionBusy, match=f"still running as .{os.getpid()}."):
        ended_before_final(_recorded(layout, _this_process(SCHEDULER_BRANCH)))


def test_a_closed_session_a_process_of_outlived_its_report_is_refused(layout: SessionLayout) -> None:
    """A CLOSE that could not kill everything reports leftovers, and FINAL may not run beside one of them."""

    closed = _written(layout, SessionStopReason.TIME_EXHAUSTED, None)

    with pytest.raises(SessionBusy, match=f"still running as .{os.getpid()}."):
        ended_before_final(_recorded(closed, _this_process("b01")))


def test_a_pid_of_a_killed_session_another_process_reuses_is_not_the_session_running(layout: SessionLayout) -> None:
    reused = ProcessRecord(os.getpid(), os.getpgid(0), LONG_AGO, SCHEDULER_BRANCH, AGENT_ARGV, local_owner_scope())

    assert ended_before_final(_recorded(layout, reused)) is SessionStopReason.KILLED


def test_a_report_that_records_a_final_choice_refuses_a_second_final(layout: SessionLayout) -> None:
    with pytest.raises(ValueError, match=f"already chose {CHOSEN}"):
        ended_before_final(_written(layout, SessionStopReason.TIME_EXHAUSTED, CHOICE))


def test_a_session_killed_while_it_exported_ended_for_the_reason_it_reported_and_may_run_final(
    layout: SessionLayout,
) -> None:
    """The choice was never exported, so it does not keep FINAL from running again as a closed session's does."""

    killed = _written(layout, SessionStopReason.SIGNAL, CHOICE, exporting=True)

    assert ended_before_final(killed) is SessionStopReason.SIGNAL


def _decided(layout: SessionLayout, *decisions: Decision) -> SessionLayout:
    log = DecisionLog(layout.decisions, CLOCK)
    for decision in decisions:
        log.record(decision)
    return layout


CLOSE_BEGAN = Decision(DecisionKind.PHASE, CLOSE_PHASE, detail={"stop_reason": "aborted", "error": "the judge raised"})
STOPPED = Decision(DecisionKind.SESSION_STOP, "signal", detail={"leftover_pids": [], "failures": [], "clean": True})


@pytest.mark.parametrize(
    ("decisions", "reported", "ended"),
    [
        ((), False, (SessionStopReason.KILLED, "", EndingSource.NONE)),
        ((STOPPED,), False, (SessionStopReason.SIGNAL, "", EndingSource.SESSION_STOP)),
        ((CLOSE_BEGAN,), False, (SessionStopReason.ABORTED, "the judge raised", EndingSource.CLOSE_PHASE)),
        ((CLOSE_BEGAN, STOPPED), False, (SessionStopReason.ABORTED, "the judge raised", EndingSource.CLOSE_PHASE)),
        ((CLOSE_BEGAN, STOPPED), True, (SessionStopReason.TIME_EXHAUSTED, "", EndingSource.REPORT)),
    ],
    ids=["nothing recorded", "only the session stop", "only the close phase", "both decisions", "a report"],
)
def test_how_a_session_ended_is_read_from_its_report_then_its_close_phase_then_its_session_stop(
    layout: SessionLayout,
    decisions: tuple[Decision, ...],
    reported: bool,
    ended: tuple[SessionStopReason, str, EndingSource],
) -> None:
    """The report CLOSE wrote before its exports says it too, with the choice FINAL made; a decision carries none."""

    _decided(layout, Decision(DecisionKind.PHASE, "explore"), *decisions)
    if reported:
        _written(layout, SessionStopReason.TIME_EXHAUSTED, CHOICE, exporting=True)

    ending = session_ending(layout)

    assert (ending.stop_reason, ending.error, ending.source) == ended
    assert (ending.chosen, ending.exports_pending) == ((CHOSEN, True) if reported else (None, False))


def test_a_decision_that_names_no_stop_reason_does_not_say_how_the_session_ended(layout: SessionLayout) -> None:
    _decided(layout, Decision(DecisionKind.SESSION_STOP, "stopped by a later build's reason"))

    with pytest.raises(ValueError, match="MB-decisions.jsonl does not say how the session ended"):
        session_ending(layout)


def test_the_report_says_each_candidate_s_ranked_value_gain_how_it_reproduced_and_its_regression_cases() -> None:
    chosen = FinalCandidate("integration", INTEGRATION_BRANCH, CHOSEN, 1041.0, root=True)
    checks = (
        CandidateCheck(
            chosen,
            {64: 1041.0},
            True,
            True,
            True,
            regression_cases=2,
            gain_pct=4.9,
            reproduction_pct=-0.5,
            waived=("p90_regressed",),
        ),
        CandidateCheck(
            FinalCandidate("best branch", "b01", "c7", 1030.0),
            {64: 1030.0},
            True,
            False,
            True,
            gain_pct=-1.2,
            reproduction_pct=-6.4,
            refused_by=("below_reproduction_tolerance", "extra_failed_requests"),
        ),
        CandidateCheck(FinalCandidate("other", "b02", "c8", 1020.0), error="a validation test was withdrawn"),
    )
    final = FinalChoice(chosen, checks, "the higher value", METRIC, 64)
    report = CloseReport(SessionStopReason.TIME_EXHAUSTED, final, None, StopReport((), QueueState()), "")

    lines = report_markdown(report, "s", ISOLATION).splitlines()

    assert "| integration | `i1` | True | 1041.00 | +4.9 | True | -0.5 |  | p90_regressed | 2 |  |  |" in lines
    assert (
        "| best branch | `c7` | False | 1030.00 | -1.2 | False | -6.4 | below_reproduction_tolerance, "
        "extra_failed_requests |  | 0 |  |  |" in lines
    )
    assert "| other | `c8` | False |  |  | False |  |  |  | 0 |  | a validation test was withdrawn |" in lines


def test_the_report_of_a_session_whose_manifest_recorded_no_isolation_says_so() -> None:
    report = CloseReport(SessionStopReason.TIME_EXHAUSTED, None, None, StopReport((), QueueState()), "")

    assert report_document(report, "s", NOW, None)["agent_isolation"] is None
    assert "Agent isolation: not recorded" in report_markdown(report, "s", None).splitlines()


def test_a_final_that_chose_nothing_may_be_run_again(layout: SessionLayout) -> None:
    nothing = FinalChoice(None, (), "no candidate passed the final validation", METRIC, 64)

    assert ended_before_final(_written(layout, SessionStopReason.TIME_EXHAUSTED, nothing)) is REASON


def test_a_failed_prelude_leaves_no_root_to_validate(layout: SessionLayout) -> None:
    with pytest.raises(ValueError, match="PRELUDE failed"):
        ended_before_final(_written(layout, SessionStopReason.PRELUDE_FAILED, None))

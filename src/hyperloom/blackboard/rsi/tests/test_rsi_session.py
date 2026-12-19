# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The scheduling rules end to end: sessions run through the run entry on the fake toolbox and peers, as
:mod:`~hyperloom.tests.test_skeleton` runs them, with a judge that follows the rules as written.

The judge reads the scheduling rules, the open areas and each branch's stall evidence; a branch that stalls past the
bar is a stop candidate the judge stops, one drawn for probation runs its probation tests through a stop the envelope
refuses, and CLOSE writes the stop audit. A session without an archive plays the same rules. Where the rules meet the
judge's own, the grace holds a stalled branch, a branch behind integration whose commits merge is no stop candidate,
and a branch the judge stopped is scored no more while its tests run on. With too little of EXPLORE left for a new
branch's first commit, every refill the judge asks for is cut. A refill the judge names no focus for takes the open
areas in turn, and is cut while they leave no op open; one it names a focus for opens on the profile op its text names.
The rule's numbers are set per test (:func:`_rule`) so that a short session reaches them.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom.contracts.measurement import Purpose, TestKind, TestRequest
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.contracts.llm import CompletionReply
from hyperloom.contracts.blackboard import Role
from hyperloom.contracts.blackboard.records import BlackboardSnapshot, ToolResultPointer
from hyperloom.blackboard.rsi.archive import (
    ARCHIVE_ENV,
    NO_ARCHIVE,
    SKIPPED,
    TreeArchive,
)
from hyperloom.blackboard.rsi import frontier
from hyperloom.blackboard.rsi.frontier import (
    CANDIDATE_COMPONENT,
    MERGED_COMPONENT,
    MERGED_GAIN_COMPONENT,
    PROBATION_COMPONENT,
    SETTLED_TESTS,
    STALL_BAR_COMPONENT,
    STALLED_COMPONENT,
    PROBATION_SHARE,
    STRANDED_COMPONENT,
)
from hyperloom.blackboard.rsi.knowledge_close import STOP_AUDIT_REPORT, WRITTEN
from hyperloom.blackboard.rsi.open_areas import OpenAreas, open_areas
from hyperloom.blackboard.tools import CODE_TITLE, MAP_TITLE, SETTINGS_TITLE
from hyperloom.scheduling import explore, lifecycle
from hyperloom.scheduling.agent_map import JUDGE_RULE
from hyperloom.scheduling.events import PROFILE_NOT_ANALYSED
from hyperloom.scheduling.explore import RULES_OPEN_CUT_REASON
from hyperloom.scheduling.judge import GRACE_KEY, HoldReason
from hyperloom.scheduling.judge_prompt import JUDGE_PROMPT_VERSION, JUDGE_SYSTEM_PROMPT
from hyperloom.scheduling.lifecycle import JUDGE_PROMPT_KEY
from hyperloom.session.settings import RosterCaps
from hyperloom.scheduling.tests.peer_fakes import (
    MAIN_POINT,
    VIRTUAL_POLL_SECONDS,
    ScriptedCompletion,
    SessionStep,
    tagged,
)
from hyperloom.tests.test_skeleton import (
    CONC,
    CURVES,
    EXPLORED,
    SETTINGS,
    WORKLOAD,
    ProfilingToolbox,
    Stage,
    _decisions,
    _judge_prompts,
    _judge_state,
    _stage,
    framework,
)

#: ``framework`` is test_skeleton's autouse fixture, imported so that it applies here too: each session roots on the
#: framework checkout it makes.
__all__ = ["framework"]

#: Changes that measure the root's value, so a branch testing them commits nothing.
FLAT = tuple(tagged(f"flat{n}") for n in range(9))
#: :data:`~hyperloom.tests.test_skeleton.WORKLOAD` as the command line spells it.
WORKLOAD_ARGS = [
    "--model", WORKLOAD.model, "--framework", "sglang", "--tp", "1", "--isl", "1024", "--osl", "1024",
    "--conc", "16", "--precision", "bf16", "--workload", "inferencex", "--gpu-type", "mi355x",
]  # fmt: skip
#: The settings :data:`~hyperloom.tests.test_skeleton.SETTINGS` holds, as the command line spells them.
SESSION_ARGS = [
    "--max-hours", "0.5", "--max-branches", "3", "--max-k-per-branch", "2", "--max-parallel-tests", "2",
    "--judge-interval-sec", "600",
]  # fmt: skip
STALLED = "stalled past the bar"
INSISTED = "stop it whatever holds it"
STALL_EVIDENCE = frozenset(
    {
        STALLED_COMPONENT,
        STALL_BAR_COMPONENT,
        MERGED_COMPONENT,
        MERGED_GAIN_COMPONENT,
        STRANDED_COMPONENT,
        CANDIDATE_COMPONENT,
        PROBATION_COMPONENT,
    }
)


@pytest.fixture(autouse=True)
def no_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    """No archive unless a test names one."""

    monkeypatch.delenv(ARCHIVE_ENV, raising=False)


@dataclass
class RulesJudge(ScriptedCompletion):
    """A judge that follows the scheduling rules as written: the opening call opens ``opening`` branches at K 2, and every call
    after it asks for ``refill`` more on ``focus``, stops each live specialist branch its stall evidence makes a stop candidate,
    and asks to stop each one of ``insist`` whatever holds it; a test double, not a placeholder."""

    opening: int = 2
    refill: int = 0
    insist: frozenset[str] = frozenset()
    focus: tuple[str, ...] = ()

    async def __call__(self, system: str, user: str) -> CompletionReply:
        self.calls.append((system, user))
        state = _judge_state(user)
        if state["opening"]:
            return self._answer({"open": self.opening, "branches": [], "stop": []})
        stops = [
            {"branch": row["branch"], "reason": STALLED if _candidate(row) else INSISTED}
            for row in state["branches"]
            if row["kind"] == "specialist"
            and "stopped" not in row
            and (_candidate(row) or row["branch"] in self.insist)
        ]
        refill = {"open": self.refill, "focus": list(self.focus), "branches": [], "stop": stops}
        return self._answer(refill)

    def _answer(self, document: dict[str, object]) -> CompletionReply:
        return CompletionReply(json.dumps(document), self.tokens, self.cost_usd)


def _candidate(row: dict[str, Any]) -> bool:
    return bool(row.get("components", {}).get(CANDIDATE_COMPONENT))


def _rounds(stage: Stage) -> list[dict[str, dict[str, Any]]]:
    """Each steering judge call's branch rows, by branch."""

    states = [_judge_state(prompt) for prompt in _judge_prompts(stage)]
    return [{row["branch"]: row for row in state["branches"]} for state in states if not state["opening"]]


def _archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TreeArchive:
    root = tmp_path / "rsi"
    monkeypatch.setenv(ARCHIVE_ENV, str(root))
    return TreeArchive(root)


def _rule(monkeypatch: pytest.MonkeyPatch, bar: int, share: float = PROBATION_SHARE) -> None:
    """The stall odds' bar held at ``bar`` and a ``share`` of the stop candidates drawn for probation."""

    odds = frontier.stall_odds
    monkeypatch.setattr(frontier, "stall_odds", lambda *args, **kwargs: replace(odds(*args, **kwargs), stall_tests=bar))
    monkeypatch.setattr(frontier, "PROBATION_SHARE", share)


def _knowledge(stage: Stage) -> dict[str, dict[str, Any]]:
    return json.loads((stage.layout.reports / "session_breakdown.json").read_text())["close"]["knowledge"]


async def _stops(stage: Stage) -> dict[str, str]:
    return {node.branch: node.stop_reason for node in (await stage.handle(Role.OBSERVER).snapshot()).lineage.branches}


def _once_on_probation(stage: Stage, changes: Sequence[RecipeDelta]) -> SessionStep:
    """A step that waits until the branch is on probation, then tests ``changes`` on its head, as a specialist goes on
    exploring through its probation."""

    async def step(branch: str) -> None:
        stage.watchers.append(asyncio.ensure_future(_after_probation(stage, branch, changes)))

    return step


async def _after_probation(stage: Stage, branch: str, changes: Sequence[RecipeDelta]) -> None:
    observer = stage.handle(Role.OBSERVER)
    while not any(node.branch == branch and node.probations for node in (await observer.snapshot()).lineage.branches):
        await stage.time.sleep(VIRTUAL_POLL_SECONDS)
    head = await stage.repo.head(branch)
    for change in changes:
        await stage.toolbox.submit_test(TestRequest(TestKind.TEST, Purpose.EXPLORE, branch, head, change))


def _then_test(stage: Stage, changes: Sequence[RecipeDelta]) -> SessionStep:
    """A step that, once the branch committed, tests ``changes`` on its new head."""

    async def test(branch: str, head: str) -> None:
        for change in changes:
            await stage.toolbox.submit_test(TestRequest(TestKind.TEST, Purpose.EXPLORE, branch, head, change))

    return stage.once_committed(test)


async def test_a_session_stops_a_stalled_branch_on_its_stall_evidence_and_close_audits_the_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _archive(tmp_path, monkeypatch)
    _rule(monkeypatch, 4, 0.0)
    stage = _stage(tmp_path)
    stage.judge = RulesJudge()
    stage.scripts = {"b01": (tagged("c1"),), "b02": FLAT[:6]}

    outcome = await stage.run()

    assert outcome.exit_code == 0
    [fingerprint] = (await stage.handle(Role.OBSERVER).snapshot()).fingerprints
    versions = fingerprint.policy_versions
    assert (versions[JUDGE_PROMPT_KEY], versions[GRACE_KEY]) == (JUDGE_PROMPT_VERSION, str(SETTLED_TESTS))
    assert {system for system, _ in stage.judge.calls} == {JUDGE_SYSTEM_PROMPT}
    prompts = _judge_prompts(stage)
    assert all("Open areas for a new branch" in prompt for prompt in prompts)
    rounds = _rounds(stage)
    [stopping] = [index for index, rows in enumerate(rounds) if _candidate(rows.get("b02", {}))]
    evidence = rounds[stopping]["b02"]["components"]
    assert evidence[STALL_BAR_COMPONENT] == 4.0 and evidence[STALLED_COMPONENT] >= 4.0
    assert not any(_candidate(rows["b01"]) for rows in rounds if "b01" in rows)
    assert (await _stops(stage))["b02"] == f"judge: {STALLED}"
    assert all("components" not in rows["b02"] for rows in rounds[stopping + 1 :])
    assert _knowledge(stage)["stop_audit"]["status"] == WRITTEN
    assert (stage.layout.reports / STOP_AUDIT_REPORT).is_file()


async def test_a_branch_drawn_for_probation_runs_its_probation_tests_through_a_stop_the_envelope_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _archive(tmp_path, monkeypatch)
    _rule(monkeypatch, 4, 1.0)
    stage = _stage(tmp_path)
    stage.settings = replace(SETTINGS, judge_interval_seconds=300.0)
    stage.judge = RulesJudge(insist=frozenset({"b02"}))
    stage.scripts = {"b01": (tagged("c1"),), "b02": FLAT[:5]}
    stage.steps = {"b02": _once_on_probation(stage, FLAT[5:9])}

    outcome = await stage.run()

    assert outcome.exit_code == 0
    [b02] = [node for node in (await stage.handle(Role.OBSERVER).snapshot()).lineage.branches if node.branch == "b02"]
    assert [(item.tests, item.since_commit) for item in b02.probations] == [(4, "")]
    rounds = [rows["b02"] for rows in _rounds(stage) if "b02" in rows and "components" in rows["b02"]]
    drawn = [row for row in rounds if row["components"].get(PROBATION_COMPONENT)]
    assert drawn and all(row["held"] == HoldReason.PROBATION.value and not _candidate(row) for row in drawn)
    judged = [row["detail"] for row in _decisions(stage) if row["kind"] == "judge"]
    assert any(detail["held"].get("b02") == HoldReason.PROBATION.value for detail in judged)
    [stopped] = [row for row in rounds if _candidate(row)]
    assert stopped["components"][STALLED_COMPONENT] >= 8.0
    assert b02.stop_reason == f"judge: {STALLED}"


async def test_a_session_without_an_archive_plays_the_same_rules_and_archives_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _rule(monkeypatch, 4, 0.0)
    stage = _stage(tmp_path)
    stage.judge = RulesJudge()
    stage.scripts = {"b01": (tagged("c1"),), "b02": FLAT[:6]}

    outcome = await stage.run()

    assert outcome.exit_code == 0
    assert {system for system, _ in stage.judge.calls} == {JUDGE_SYSTEM_PROMPT}
    for prompt in _judge_prompts(stage):
        assert "Open areas for a new branch" in prompt and "How similar past sessions went" not in prompt
    rows = [row for rows in _rounds(stage) for row in rows.values()]
    assert any(STALL_EVIDENCE & set(row.get("components", {})) for row in rows)
    assert (await _stops(stage))["b02"] == f"judge: {STALLED}"
    briefs = stage.sessions.briefs.values()
    assert briefs and not any(title in brief for brief in briefs for title in (SETTINGS_TITLE, CODE_TITLE))
    knowledge = _knowledge(stage)
    assert (knowledge["archive"]["status"], knowledge["archive"]["reason"]) == (SKIPPED, NO_ARCHIVE)


async def test_the_grace_holds_a_stalled_branch_against_the_judge_s_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _archive(tmp_path, monkeypatch)
    _rule(monkeypatch, 2, 0.0)
    stage = _stage(tmp_path)
    stage.judge = RulesJudge(insist=frozenset({"b02"}))
    stage.scripts = {"b01": (tagged("c1"),), "b02": FLAT[: SETTLED_TESTS - 1]}

    outcome = await stage.run()

    assert outcome.exit_code == 0
    stalled = [rows["b02"] for rows in _rounds(stage) if "components" in rows.get("b02", {})]
    assert stalled and all(row["held"] == HoldReason.GRACE.value and not _candidate(row) for row in stalled)
    assert max(row["components"][STALLED_COMPONENT] for row in stalled) == SETTLED_TESTS - 1
    judged = [row["detail"] for row in _decisions(stage) if row["kind"] == "judge"]
    assert any(detail["held"].get("b02") == HoldReason.GRACE.value for detail in judged)
    assert (await _stops(stage))["b02"].startswith("session_end")


def _point(value: float) -> dict[int, float]:
    return {MAIN_POINT: value, CONC: value}


async def test_a_branch_behind_integration_is_no_stop_candidate_while_its_commits_merge_and_one_once_they_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The judge's rule that a branch behind integration still committing is not stalling meets the stall rule
    here: the stall evidence decides, and a commit counts as progress once it merged, not once it was made."""

    _archive(tmp_path, monkeypatch)
    _rule(monkeypatch, 5, 0.0)
    stage = _stage(tmp_path)
    # d1 merges onto the root and onto c1; e1 gains on its branch and stacks on nothing. A merge test's confirm reads
    # the explored curves, so the merged recipes are in both.
    merges = {frozenset({"d1"}): _point(1010.0), frozenset({"c1", "d1"}): _point(1050.0)}
    stage.explored = {**EXPLORED, **merges, frozenset({"e1"}): _point(1010.0)}
    stage.measured = {**CURVES, **merges}
    stage.judge = RulesJudge(opening=3)
    stage.scripts = {"b01": (tagged("c1"),), "b02": (tagged("d1"),), "b03": (tagged("e1"),)}
    stage.steps = {"b02": _then_test(stage, FLAT[:4]), "b03": _then_test(stage, FLAT[4:8])}

    outcome = await stage.run()

    assert outcome.exit_code == 0
    committed = {item.branch: item for item in await stage.handle(Role.OBSERVER).committed()}
    assert committed["b02"].merged_into is not None and committed["b03"].merged_into is None
    rounds = [rows for rows in _rounds(stage) if "components" in rows.get("b02", {})]
    merged = [rows["b02"] for rows in rounds if rows["b02"].get("behind_integration_pct", 0.0) > 0]
    settled = [row for row in merged if not row.get("held")]
    assert merged and not any(_candidate(row) for row in merged)
    assert settled and max(row["components"][STALLED_COMPONENT] for row in settled) == 4.0
    [failed] = [rows["b03"] for rows in rounds if _candidate(rows.get("b03", {}))]
    assert failed.get("behind_integration_pct", 0.0) > 0
    stops = await _stops(stage)
    assert stops["b02"].startswith("session_end") and stops["b03"] == f"judge: {STALLED}"


async def test_with_too_little_of_explore_left_for_a_first_commit_every_refill_the_judge_asks_for_is_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _archive(tmp_path, monkeypatch)

    def slow_to_commit(snapshot: BlackboardSnapshot, *_history: object, seconds_left: float) -> OpenAreas:
        return open_areas(snapshot, seconds_left=seconds_left, first_commit_minutes=240.0)

    monkeypatch.setattr(explore, "judge_open_areas", slow_to_commit)
    stage = _stage(tmp_path)
    stage.judge = RulesJudge(refill=1)
    stage.scripts = {"b01": (tagged("c1"),), "b02": FLAT[:2]}

    outcome = await stage.run()

    assert outcome.exit_code == 0
    for prompt in _judge_prompts(stage):
        left = _judge_state(prompt)["explore_remaining_seconds"] / 60
        assert f"Time left: {left:.0f} min, short of the 240 min a new branch takes to its first commit" in prompt
    cuts = [row["detail"] for row in _decisions(stage) if row["reason"] == RULES_OPEN_CUT_REASON]
    assert cuts and all(detail["too_late"] and (detail["requested"], detail["opened"]) == (1, 0) for detail in cuts)
    assert "b03" not in await _stops(stage)


def _focused_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, judge: RulesJudge) -> Stage:
    """A session on the root's profile of ``moe_gemm`` and ``attention`` with room for four branches and one test at a
    time, so its judge may open one branch alone, whose branches test on without a commit, under a
    stall bar no branch reaches."""

    _archive(tmp_path, monkeypatch)
    _rule(monkeypatch, 20)
    stage = _stage(tmp_path)
    stage.settings = replace(SETTINGS, caps=RosterCaps(4, 2, 1), judge_interval_seconds=200.0)
    stage.toolbox_type = ProfilingToolbox
    stage.judge = judge
    stage.scripts = dict.fromkeys(("b01", "b02", "b03", "b04"), FLAT)
    return stage


async def _lineage_focus(stage: Stage) -> dict[str, str]:
    return {node.branch: node.focus for node in (await stage.handle(Role.OBSERVER).snapshot()).lineage.branches}


async def test_refills_the_judge_names_no_focus_for_take_the_open_areas_in_turn_then_are_cut_once_none_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _focused_stage(tmp_path, monkeypatch, RulesJudge(opening=1, refill=1))

    outcome = await stage.run()

    assert outcome.exit_code == 0
    focus = await _lineage_focus(stage)
    assert (focus["b01"], focus["b02"], focus["b03"]) == ("", "moe_gemm", "attention")
    assert "b04" not in focus
    assert any("- none: every large op is worked on or spent" in prompt for prompt in _judge_prompts(stage))
    cuts = [row["detail"] for row in _decisions(stage) if row["reason"] == RULES_OPEN_CUT_REASON]
    assert cuts and all(detail["no_open_area"] and (detail["requested"], detail["opened"]) == (1, 0) for detail in cuts)
    rows = _rounds(stage)[-1]
    assert (rows["b02"]["focus"], rows["b03"]["focus"]) == ("moe_gemm", "attention")


class UnanalysedToolbox(ProfilingToolbox):
    """The profiling toolbox whose trace digest ends at once and leaves no op shares, as a degraded report does."""

    async def submit_analysis(
        self, branch: str, tool: str, params: Mapping[str, Any], profile_request_id: str = ""
    ) -> str:
        commit = self.requests[profile_request_id].parent_commit
        pointer = ToolResultPointer(branch, "trace-1", "/a", "trace analysed, no op shares", commit, profile_request_id)
        await self.blackboard.notify_tool_result(pointer)
        return pointer.job_id

    def tool_result(self, job_id: str) -> Mapping[str, Any]:
        return {}


async def test_refills_open_unfocused_and_uncut_when_the_root_is_profiled_but_its_trace_left_no_op_shares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _focused_stage(tmp_path, monkeypatch, RulesJudge(opening=1, refill=1))
    stage.toolbox_type = UnanalysedToolbox

    outcome = await stage.run()

    assert outcome.exit_code == 0
    root = await stage.root()
    assert [row["reason"] for row in _decisions(stage) if row["kind"] == "profile"] == [PROFILE_NOT_ANALYSED]
    focus = await _lineage_focus(stage)
    assert set(focus) >= {"b02", "b03", "b04"} and not any(focus.values())
    assert not [row for row in _decisions(stage) if row["reason"] == RULES_OPEN_CUT_REASON]
    unknown = (
        f"Open areas for a new branch: unknown. The integration head {root} is profiled, its trace not analysed: "
        "it left no op shares, so no op is known."
    )
    steering = [prompt for prompt in _judge_prompts(stage) if not _judge_state(prompt)["opening"]]
    assert steering and all(unknown in prompt.splitlines() for prompt in steering)


async def test_a_refill_leaves_the_op_a_running_agent_branch_holds_and_its_brief_and_the_judge_read_the_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moe = {"id": "m-moe", "kind": "increment", "title": "MoE: expert GEMMs", "status": "open", "why": "moe_gemm 41.5 %"}
    fp8 = {"id": "m-fp8", "kind": "increment", "title": "FP8 weights", "status": "killed", "why": "root is BF16"}
    map_file, share = tmp_path / "directions.json", tmp_path / "share-1.json"
    map_file.write_text(json.dumps({"directions": [moe, fp8]}))
    share.write_text(json.dumps({"directions": [moe]}))

    async def split(agents: tuple[str, ...], map_file: str, work_dir: Path, *_given: object) -> tuple[str, ...]:
        return (str(share),)

    monkeypatch.setattr(lifecycle, "agent_plans", split)
    stage = _focused_stage(tmp_path, monkeypatch, RulesJudge(opening=1, refill=1))
    stage.settings = replace(
        stage.settings, agents=("/agents/component",), agent_directions=str(map_file), review_gate=False
    )
    briefs: dict[str, str] = {}

    async def briefed(branch: str) -> None:
        if branch not in briefs:
            briefs[branch] = await stage.briefs.text(branch, stage.sessions.started[branch])

    stage.steps = {"b03": briefed}

    outcome = await stage.run()

    assert outcome.exit_code == 0
    focus = await _lineage_focus(stage)
    assert (focus["b01"], focus["b02"], focus["b03"]) == ("", "", "attention")
    assert "moe_gemm" not in focus.values()
    entries = [
        "- m-moe (held by b01): MoE: expert GEMMs",
        "- m-fp8 (set aside, killed): FP8 weights",
        "  why: root is BF16",
    ]
    assert MAP_TITLE in briefs["b03"] and all(line in briefs["b03"].splitlines() for line in entries)
    steering = [prompt for prompt in _judge_prompts(stage) if not _judge_state(prompt)["opening"]]
    assert steering and all(JUDGE_RULE in prompt for prompt in steering)
    assert all(line in prompt.splitlines() for prompt in steering for line in entries)
    assert all("moe_gemm, worked on by b01 (agent map, m-moe)" in prompt for prompt in steering)


async def test_with_no_op_left_open_only_the_refill_the_judge_names_opens_on_the_profile_op_its_text_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = RulesJudge(opening=1, refill=2, focus=("", "attention (fused softmax)"))
    stage = _focused_stage(tmp_path, monkeypatch, judge)

    outcome = await stage.run()

    assert outcome.exit_code == 0
    focus = await _lineage_focus(stage)
    assert (focus["b02"], focus["b03"], focus["b04"]) == ("moe_gemm", "attention", "attention")
    cuts = [row["detail"] for row in _decisions(stage) if row["reason"] == RULES_OPEN_CUT_REASON]
    assert cuts and all(detail["no_open_area"] and (detail["requested"], detail["opened"]) == (2, 1) for detail in cuts)

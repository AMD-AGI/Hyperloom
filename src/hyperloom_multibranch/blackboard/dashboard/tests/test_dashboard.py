# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The dashboard's data and its self-contained page, built from one blackboard snapshot."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from hyperloom_multibranch.contracts.llm_prices import TokenCounts
from hyperloom_multibranch.contracts.blackboard import INTEGRATION_BRANCH, ClaimKey, Role, Writer
from hyperloom_multibranch.contracts.blackboard.peers import BranchLogEntry, BranchLogType
from hyperloom_multibranch.contracts.blackboard.records import (
    BranchLogRecord,
    BranchNode,
    BranchProgress,
    CardHold,
    Claim,
    CommittedCommit,
    FrontierScore,
    LeaseStart,
    LlmUsage,
    LlmUsageRecord,
    MergeState,
    BlackboardSnapshot,
    QuarantineEvent,
    TestRecord,
)
from hyperloom_multibranch.contracts.blackboard.vocab import (
    ClaimStatus,
    LeaseKind,
    LineageKind,
    MergeOutcome,
    QuarantineAction,
    UsageSource,
)
from hyperloom_multibranch.contracts.toolbox import QueueState
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.blackboard.codec import encode
from hyperloom_multibranch.blackboard.dashboard import build_dashboard, render_html, write_dashboard
from hyperloom_multibranch.blackboard.rsi.frontier import (
    CANDIDATE_COMPONENT,
    MERGED_GAIN_COMPONENT,
    STALL_BAR_COMPONENT,
    STALLED_COMPONENT,
    STRANDED_COMPONENT,
    STRANDED_HOLD,
    TREND_COMPONENT,
    FrontierPolicy,
    score_progress,
)
from hyperloom_multibranch.blackboard.rsi.playbook import FALLBACK_KEY, PLAYBOOK_KEY
from hyperloom_multibranch.blackboard.tests.factories import request, result
from hyperloom_multibranch.blackboard.tests.sessions import FP8_KV, GEMM_AGAIN, METRIC

HOSTILE = "<script>alert('x')</script>"


@pytest.fixture
def busy(snapshot: BlackboardSnapshot) -> BlackboardSnapshot:
    """The scripted session plus a waiting test, a withdrawn one, a held claim, a split branch, and a broken node
    whose reason is markup."""

    waiting = TestRecord(request("r9", GEMM_AGAIN), requested_at=snapshot.taken_at - 30)
    at = snapshot.taken_at
    withdrawn = TestRecord(
        request("r10", GEMM_AGAIN), requested_at=at - 60, withdrawn_at=at - 10, withdrawal_reason="x"
    )
    held = Claim(ClaimKey("c1", FP8_KV.fingerprint), "s1", FP8_KV, "a", 60.0, at, at, at + 45, ClaimStatus.HELD)
    split = BranchNode("s1-fix", LineageKind.SPLIT, "c1", "c1", from_branch="s1")
    lineage = dataclasses.replace(snapshot.lineage, branches=(*snapshot.lineage.branches, split))
    broken = QuarantineEvent("node-3", QuarantineAction.QUARANTINE, HOSTILE, (0, 1))
    return dataclasses.replace(
        snapshot,
        records=(*snapshot.records, waiting, withdrawn),
        claims=(held,),
        lineage=lineage,
        quarantined=(broken,),
    )


def test_the_dashboard_holds_branches_in_flight_work_lineage_and_infrastructure(busy: BlackboardSnapshot) -> None:
    rows = score_progress(busy, (), FrontierPolicy(METRIC))

    queue = QueueState({0: 1, 1: 0, 2: 2, 3: 0, 4: 0}, {"s1": 1}, {"s1": 3}, cold_start_seconds=812.0)
    dashboard = build_dashboard(busy, rows, metric=METRIC, queue=queue)

    branches = {row["branch"]: row for row in dashboard["branches"]}
    assert branches["s1"]["gain_pct"] == pytest.approx(4.0)
    assert branches["s1"]["frontier"]["expected_gain_pct"] == pytest.approx(4.0)
    assert branches[INTEGRATION_BRANCH]["gain_pct"] == pytest.approx(4.1)
    assert branches["s2"]["running"] is False and branches["s2"]["frontier"] is None
    assert [(branches[name]["llm_usd"], branches[name]["judged_since_commit"]) for name in ("s1", "s2")] == [
        (1.25, 1),
        (0.5, 2),
    ]
    assert dashboard["spend"] == {
        "gpu_hours": 1.0,
        "held_card_hours": 0.0,
        "llm_usd": 2.0,
        "llm_unpriced_tokens": encode(TokenCounts()),
    }
    (waiting,) = dashboard["in_flight"]["tests"]
    assert (waiting["request_id"], waiting["waiting_s"]) == ("r9", pytest.approx(30.0))
    assert [(claim["branch"], claim["expires_in_s"]) for claim in dashboard["in_flight"]["claims"]] == [("s1", 45.0)]
    assert dashboard["splits"] == [{"branch": "s1-fix", "from_branch": "s1", "start_commit": "c1"}]
    assert [(row["node"], row["tests"]) for row in dashboard["sandboxes"]] == [("node-1", 5), ("node-2", 1)]
    assert dashboard["environment_changes"] == []
    assert dashboard["quarantined"][0]["node"] == "node-3"
    assert dashboard["queue"] == {
        "queued": 3,
        "running": 1,
        "queued_by_priority": {"0": 1, "1": 0, "2": 2, "3": 0, "4": 0},
        "queued_by_branch": {"s1": 3},
        "running_by_branch": {"s1": 1},
        "cold_start_seconds": 812.0,
        "housekeeping_failure": "",
    }
    assert json.loads(json.dumps(dashboard)) == dashboard


def test_a_scored_branch_shows_its_stall_against_the_bar_what_holds_it_and_the_playbook_played(
    snapshot: BlackboardSnapshot,
) -> None:
    stranded = {
        TREND_COMPONENT: 2.5,
        STALLED_COMPONENT: 7.0,
        STALL_BAR_COMPONENT: 6.0,
        MERGED_GAIN_COMPONENT: 4.0,
        STRANDED_COMPONENT: 2.0,
    }
    held = BranchProgress("s1", True, "c0", "c1", 6, 1, 3600.0, {METRIC: 1040.0}, FrontierScore(0.4, stranded))
    stalled = {STALLED_COMPONENT: 8.0, STALL_BAR_COMPONENT: 6.0, CANDIDATE_COMPONENT: 1.0}
    candidate = BranchProgress("s2", True, "c0", "c0", 8, 0, 3600.0, {}, FrontierScore(0.0, stalled))
    unplayed = BranchProgress("s3", True, "c0", "c0", 2, 0, 600.0, {}, FrontierScore(0.5, {TREND_COMPONENT: 0.5}))
    breach = "stop of s1 refused for probation"
    played = dataclasses.replace(
        snapshot.fingerprints[-1], policy_versions={PLAYBOOK_KEY: "patient", FALLBACK_KEY: breach}
    )

    rows = (held, candidate, unplayed)
    dashboard = build_dashboard(dataclasses.replace(snapshot, fingerprints=(played,)), rows, metric=METRIC)
    page = render_html(dashboard)

    evidence = {row["branch"]: row["evidence"] for row in dashboard["branches"]}
    assert evidence["s1"] == {
        "stalled_tests": 7.0,
        "stall_bar": 6.0,
        "merged_gain_pct": 4.0,
        "trend_pct": 2.5,
        "held_by": [STRANDED_HOLD],
        "stop_candidate": False,
    }
    assert evidence["s2"]["stop_candidate"] and evidence["s2"]["held_by"] == []
    assert evidence["s3"] is None
    assert dashboard["playbook"] == {"label": "patient", "fallback": breach}
    assert "<td>7 of 6</td>" in page and f"<td>held: {STRANDED_HOLD}</td>" in page and "<td>stop candidate</td>" in page
    assert f"playbook patient, fell back to the champion on {breach}" in page
    assert build_dashboard(snapshot)["playbook"] is None


def test_a_branch_ahead_of_integration_whose_merges_fail_is_listed_with_why(snapshot: BlackboardSnapshot) -> None:
    rows = (
        BranchProgress(INTEGRATION_BRANCH, True, "c0", "i1", 2, 1, 0.0, {METRIC: 1000.0}),
        BranchProgress("b01", True, "c0", "c5", 6, 3, 900.0, {METRIC: 1100.0}),
    )
    last = MergeState(MergeOutcome.CONFLICT_SKIPPED, "i1", reason="unresolved patch conflict")
    commit = CommittedCommit("c5", "b01", "c4", "r5", 4.0, False, False, last_merge=last, merge_attempts=2)
    stuck = dataclasses.replace(snapshot, progress=rows, committed=(commit,))

    dashboard = build_dashboard(stuck, metric=METRIC)

    assert [(row["branch"], round(row["lead_pct"], 1)) for row in dashboard["stranded"]] == [("b01", 10.0)]
    page = render_html(dashboard)
    assert "<h2>Ahead of integration, merges failing</h2>" in page
    assert "<td>c5: unresolved patch conflict</td>" in page


def test_the_page_is_self_contained_and_escapes_every_value(busy: BlackboardSnapshot) -> None:
    page = render_html(build_dashboard(busy, score_progress(busy, (), FrontierPolicy(METRIC)), metric=METRIC))

    assert page.startswith("<!DOCTYPE html>") and "<h1>Session sess-1</h1>" in page
    assert HOSTILE not in page and "&lt;script&gt;" in page
    assert not any(marker in page for marker in ("http://", "https://", "<link", "<script", " src="))
    assert "<td>+4.00%</td>" in page and "Toolbox queue" not in page
    assert "spent 1.00 GPU hours and $2.00 of LLM calls;" in page
    assert "<td>stopped</td>" in page and "<td>node-3</td>" in page


def test_the_tokens_of_unpriced_llm_calls_show_beside_the_dollars_they_are_not_in(snapshot: BlackboardSnapshot) -> None:
    tokens = TokenCounts(input=1_000, output=500, cache_read=20_000)
    unpriced = LlmUsageRecord("u1", snapshot.taken_at, LlmUsage("s1", UsageSource.SPECIALIST, None, tokens))
    spent = dataclasses.replace(snapshot, llm_usage=(*snapshot.llm_usage, unpriced, unpriced))

    dashboard = build_dashboard(spent, metric=METRIC)

    assert (dashboard["spend"]["llm_usd"], dashboard["spend"]["llm_unpriced_tokens"]) == (2.0, encode(tokens + tokens))
    page = render_html(dashboard)
    assert "and $2.00 of LLM calls, plus unpriced calls of 2,000 input, 1,000 output, 40,000 cache read tokens;" in page


def test_the_spend_line_names_the_card_hours_leases_held_when_there_are_any(snapshot: BlackboardSnapshot) -> None:
    lease = LeaseStart("lease-1", "s1", "s1", LeaseKind.AUTONOMOUS, 1, snapshot.taken_at - 1800.0, gpu_ids=(4,))
    rows = tuple(
        dataclasses.replace(row, held_card_seconds=1800.0) if row.branch == "s1" else row for row in snapshot.progress
    )
    held = dataclasses.replace(snapshot, card_holds=(CardHold(lease),), progress=rows)

    dashboard = build_dashboard(held, metric=METRIC)

    assert dashboard["spend"]["held_card_hours"] == pytest.approx(0.5)
    assert {row["branch"]: row["held_card_hours"] for row in dashboard["branches"]}["s1"] == pytest.approx(0.5)
    assert "spent 1.00 GPU hours, 0.50 card hours held by leases and $2.00 of LLM calls" in render_html(dashboard)


def test_the_dashboard_shows_who_covers_each_direction_and_every_hypothesis(busy: BlackboardSnapshot) -> None:
    dashboard = build_dashboard(busy, metric=METRIC)

    directions = {f"{row['target']} / {row['mechanism']}": row for row in dashboard["directions"]}
    gemm = directions["moe gemm / tuned kernel"]
    assert (gemm["layer"], gemm["tried_on"], gemm["best_gain_pct"]) == ("kernel", ["c0", "c1"], 4.0)
    assert gemm["committed_on"] == [INTEGRATION_BRANCH, "s1"]
    assert [(row["branch"], row["status"]) for row in dashboard["hypotheses"]] == [
        ("s1", "confirmed"),
        ("s2", "falsified"),
    ]
    assert json.loads(json.dumps(dashboard)) == dashboard
    page = render_html(dashboard)
    assert "<h2>Directions</h2>" in page and "<h2>Hypotheses</h2>" in page and "<td>falsified</td>" in page


def _on_image(request_id: str, digest: str, at: float) -> TestRecord:
    measured = result(request_id, node="node-9")
    on_image = dataclasses.replace(measured, sandbox=dataclasses.replace(measured.sandbox, image_digest=digest))
    return TestRecord(request(request_id, GEMM_AGAIN), result=on_image, requested_at=at, measured_at=at)


def test_the_dashboard_lists_where_a_nodes_environment_moved(snapshot: BlackboardSnapshot) -> None:
    at = snapshot.taken_at
    moved = dataclasses.replace(
        snapshot,
        records=(*snapshot.records, _on_image("e1", "sha256:aa", at - 20), _on_image("e2", "sha256:bb", at - 10)),
    )

    dashboard = build_dashboard(moved, metric=METRIC)

    (change,) = dashboard["environment_changes"]
    assert (change["node"], change["request_id"], change["changed"]) == (
        "node-9",
        "e2",
        {"image_digest": ["sha256:aa", "sha256:bb"]},
    )
    assert json.loads(json.dumps(dashboard)) == dashboard
    assert "image_digest sha256:aa → sha256:bb" in render_html(dashboard)


def test_the_dashboard_is_written_as_json_and_html(busy: BlackboardSnapshot, tmp_path: Path) -> None:
    dashboard = build_dashboard(busy, metric=METRIC, queue=QueueState(running_by_branch={"s1": 1}))

    files = write_dashboard(tmp_path / "out", dashboard)

    assert json.loads(files.json.read_text(encoding="utf-8")) == dashboard
    assert files.html.read_text(encoding="utf-8") == render_html(dashboard)
    assert "Toolbox queue" in files.html.read_text(encoding="utf-8")


def test_a_lone_surrogate_in_agent_text_is_a_character_reference_on_the_page_and_both_files_are_written(
    snapshot: BlackboardSnapshot, tmp_path: Path
) -> None:
    cut = BranchLogEntry("s1", BranchLogType.HYPOTHESIS, "the MoE GEMM wants larger tiles \ud83d", ("r4",))
    logs = {**snapshot.branch_logs, "s1": (*snapshot.branch_logs["s1"], BranchLogRecord("e9", 0.0, cut))}
    dashboard = build_dashboard(dataclasses.replace(snapshot, branch_logs=logs), metric=METRIC)

    files = write_dashboard(tmp_path / "out", dashboard)

    assert json.loads(files.json.read_text(encoding="utf-8")) == dashboard
    assert "<td>the MoE GEMM wants larger tiles &#55357;</td>" in files.html.read_text(encoding="utf-8")


async def test_an_empty_blackboard_has_an_empty_page(tmp_path: Path) -> None:
    empty = await LocalBlackboard(tmp_path / "empty", Writer(Role.OBSERVER, "observer")).snapshot()

    page = render_html(build_dashboard(empty))

    assert "<h1>Session without a profile</h1>" in page
    assert page.count('<p class="empty">none</p>') == 11

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.blackboard.local.blackboard import SEGMENTS_DIR
from hyperloom.blackboard.tests.factories import START, FakeClock, delta, intent, request, result
from hyperloom.blackboard.tests.sessions import METRIC, Writers, scripted_session
from hyperloom.contracts.blackboard import Role
from hyperloom.contracts.blackboard.records import LlmUsage
from hyperloom.contracts.blackboard.vocab import UsageSource
from hyperloom.contracts.llm_prices import TokenCounts
from hyperloom.contracts.measurement import FailureClass, RoundValue, Validity
from hyperloom.inspector.session import GradedGain, JsonlTail, RunSession, TestHealth
from hyperloom.inspector.watcher import NO_CLAIMS_IN_REPLAY, Watcher, WatchOptions
from hyperloom.session.layout import SessionLayout
from hyperloom.specialist.backends.dsh import dsh_home
from hyperloom.specialist.launch.reap_watch import PROCESS_LOG_NAME
from hyperloom.specialist.model_sessions import SESSION_DIR


def _blackboard_only(tmp_path: Path) -> Path:
    """A session directory that holds the scripted session's blackboard and nothing else yet."""
    session = tmp_path / "MB-session"
    asyncio.run(scripted_session(SessionLayout(session).blackboard, FakeClock()))
    return session


def _polled(session: Path, replay: bool = False) -> Watcher:
    watcher = Watcher(session, WatchOptions(replay=replay))
    watcher.poll()
    return watcher


def test_each_test_is_listed_with_its_state_beside_the_session_s_baseline_commits_and_spend(tmp_path):
    snap = _polled(_blackboard_only(tmp_path)).snapshot()

    states = {t["request_id"]: (t["branch"], t["state"], t["conclusion"]) for t in snap["tests"]}
    assert states == {
        "r1": ("s1", "judged", "committed"),
        "r2": ("s2", "judged", "recorded_only"),
        "r3": ("s2", "measured", None),
        "r5": ("s2", "judged", "accuracy_failed"),
        "r4": ("s1", "judged", "recorded_only"),
        "m1": ("integration", "judged", "merged"),
    }
    summary = snap["summary"]
    assert summary["baseline"]["values"] == {METRIC: 1000.0}
    assert [(c["commit_id"], c["merged_into"]) for c in summary["commits"]] == [("c1", "i1")]
    assert summary["llm_usd"] == 2.0 and summary["phase"] == ""
    assert isinstance(snap["claims"], list) and NO_CLAIMS_IN_REPLAY not in str(snap["badges"])


def test_a_segment_the_inspector_cannot_open_is_an_error_badge_naming_it_until_the_inspector_restarts(tmp_path):
    session = _blackboard_only(tmp_path)
    # A directory in a segment's place: no account, root included, can open it as a file.
    blocked = SessionLayout(session).blackboard / SEGMENTS_DIR / "toolbox.blocked.jsonl"
    blocked.mkdir()
    watcher = _polled(session)

    [badge] = [b for b in watcher.snapshot()["badges"] if b["level"] == "error" and str(blocked) in b["text"]]
    assert "Is a directory" in badge["text"] and "restart the Inspector" in badge["text"]
    shutil.rmtree(blocked)
    watcher.poll()
    assert badge in watcher.snapshot()["badges"]


def test_rows_the_session_holds_that_cannot_be_read_are_counted_in_a_badge(tmp_path):
    session = _blackboard_only(tmp_path)
    [segment, *_] = sorted((SessionLayout(session).blackboard / SEGMENTS_DIR).iterdir())
    with segment.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
    SessionLayout(session).decisions.parent.mkdir()
    SessionLayout(session).decisions.write_text("[1]\n", encoding="utf-8")

    badges = _polled(session).snapshot()["badges"]

    assert {"level": "warning", "text": "2 rows of the session could not be read and are not shown."} in badges


def test_jsonl_tail_holds_a_torn_line_until_it_completes(tmp_path):
    path = tmp_path / "x.jsonl"
    tail = JsonlTail(path)
    assert tail.read_new() == []
    path.write_bytes(b'{"n": 1}\n{"n": ')
    assert tail.read_new() == [{"n": 1}]
    with path.open("ab") as fh:
        fh.write(b"2}\nnot json\n[1]\n")
    assert tail.read_new() == [{"n": 2}] and tail.skipped == 2, "invalid lines and non-objects are skipped and counted"
    assert tail.read_new() == []


def test_jsonl_tail_restarts_when_the_file_shrinks(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"n": 1}\n{"n": 2}\n', encoding="utf-8")
    tail = JsonlTail(path)
    assert len(tail.read_new()) == 2
    path.write_text('{"n": 3}\n', encoding="utf-8")
    assert tail.read_new() == [{"n": 3}]


def test_the_branch_graph_draws_every_fork_and_merge_and_each_test_as_a_bar_on_its_branch(tmp_path):
    snap = _polled(_blackboard_only(tmp_path)).snapshot()

    graph = snap["graph"]
    assert graph["writers"] == ["scheduler", "gate", "integrator", "toolbox"]
    branches = [(b["branch"], b["origin"], b["stop_reason"]) for b in graph["branches"]]
    assert branches == [("integration", "root", None), ("s1", "open", None), ("s2", "open", "no progress")]
    edges = [(e["source"], e["target"], e["kind"], e["commit"]) for e in graph["edges"]]
    assert edges == [
        ("integration", "s1", "fork", "c0"),
        ("integration", "s2", "fork", "c0"),
        ("s1", "integration", "merge", "c1"),
    ]
    tests = {t["request_id"]: t for t in snap["tests"]}
    bars = {
        r["request_id"]: (r["branch"], r["queued"], r["start"], r["end"], r["health"]) for r in snap["timeline"]["bars"]
    }
    requested_to_measured = {
        rid: (t["branch"], t["requested_at"], t["requested_at"], t["measured_at"], t["health"])
        for rid, t in tests.items()
    }
    assert bars == requested_to_measured, "a result that does not say when it ran is drawn from its request"
    assert (tests["r3"]["health"], tests["m1"]["health"]) == ("candidate_failed", "ok")


@pytest.mark.parametrize(
    ("withdrawn_at", "validity", "failure_class", "health"),
    [
        (1.0, Validity.SUCCEEDED, None, TestHealth.WITHDRAWN),
        (None, None, None, TestHealth.IN_FLIGHT),
        (None, Validity.SUCCEEDED, None, TestHealth.OK),
        (None, Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE, TestHealth.CANDIDATE_FAILED),
        (None, Validity.MEASUREMENT_FAILED, FailureClass.INFRA, TestHealth.INFRA_FAILED),
        (None, Validity.MEASUREMENT_FAILED, FailureClass.UNCLEAR, TestHealth.UNCLEAR),
        (None, Validity.MEASUREMENT_FAILED, None, TestHealth.UNCLEAR),
    ],
)
def test_a_test_s_health_says_whose_failure_it_was(withdrawn_at, validity, failure_class, health):
    result = None if validity is None else SimpleNamespace(validity=validity, failure_class=failure_class)

    assert TestHealth.of(SimpleNamespace(withdrawn_at=withdrawn_at, result=result)) is health


def test_a_measured_test_s_bar_runs_when_its_measurement_ran_after_its_queue(tmp_path):
    session, clock = tmp_path / "MB-session", FakeClock()
    root = SessionLayout(session).blackboard
    asyncio.run(scripted_session(root, clock))
    ran = dataclasses.replace(result("r6"), started_at=START + 300.0, finished_at=START + 900.0)
    asyncio.run(Writers(root, clock).measure("s1", "r6", intent("s1", "c1", "sampler", "top-k"), delta("--a"), ran))

    snap = _polled(session).snapshot()

    [test] = [t for t in snap["tests"] if t["request_id"] == "r6"]
    [bar] = [b for b in snap["timeline"]["bars"] if b["request_id"] == "r6"]
    assert (bar["queued"], bar["start"], bar["end"]) == (test["requested_at"], START + 300.0, START + 900.0)


def _in_flight(tmp_path: Path, ran_session: Path) -> Path:
    """The scripted session with the run's manifest, graded in the scripted metric, and one test, ``r9``, requested and
    never measured."""
    session, clock = tmp_path / "MB-session", FakeClock()
    root = SessionLayout(session).blackboard
    asyncio.run(scripted_session(root, clock))
    asyncio.run(Writers(root, clock).as_role(Role.TOOLBOX).write_request(request("r9", intent("s1", "c1"))))
    manifest = json.loads(SessionLayout(ran_session).manifest.read_text(encoding="utf-8"))
    SessionLayout(session).manifest.write_text(json.dumps({**manifest, "metric": METRIC}), encoding="utf-8")
    return session


def _r9(snap: dict) -> tuple[str, float]:
    [test] = [t for t in snap["tests"] if t["request_id"] == "r9"]
    [bar] = [b for b in snap["timeline"]["bars"] if b["request_id"] == "r9"]
    assert bar["queued"] == bar["start"] == test["requested_at"] and bar["health"] == test["health"]
    return test["health"], bar["end"]


def test_a_test_without_a_result_is_in_flight_until_the_run_ends_then_unfinished_at_its_end(tmp_path, ran_session):
    session = _in_flight(tmp_path, ran_session)
    watcher = _polled(session)
    before = time.time()
    health, end = _r9(watcher.snapshot())
    assert health == "in_flight" and before <= end <= time.time(), "live, an unmeasured test runs to the clock"

    closed_at = START + 100.0
    SessionLayout(session).reports.mkdir()
    SessionLayout(session).report.write_text(json.dumps({"closed_at": closed_at}), encoding="utf-8")
    watcher.poll()
    assert _r9(watcher.snapshot()) == ("unfinished", closed_at), "the run ended without measuring it"

    replay = _polled(session, replay=True)
    for at, shown in ((START + 50.0, ("in_flight", START + 50.0)), (closed_at, ("unfinished", closed_at))):
        replay.clock.seek(at, paused=True)
        replay.poll()
        assert _r9(replay.snapshot()) == shown, f"a replay at {at - START:.0f} s ends the run at the report's close"


def test_an_open_branch_says_when_its_specialist_last_wrote_its_process_log_or_dsh_session_log(tmp_path):
    session = _blackboard_only(tmp_path)
    now = float(round(time.time()))
    for branch in ("s1", "s2"):
        workspace = SessionLayout(session).branch_dir(branch) / SESSION_DIR
        for path, at in (
            (workspace / PROCESS_LOG_NAME, now - 900),
            (dsh_home(workspace) / "sessions/a.jsonl", now - 60),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("turn\n", encoding="utf-8")
            os.utime(path, (at, at))

    def last_output(watcher):
        return {b["branch"]: b["last_output_at"] for b in watcher.snapshot()["graph"]["branches"]}

    assert last_output(_polled(session)) == {"integration": None, "s1": now - 60, "s2": None}, "s2 stopped"
    assert not any(last_output(_polled(session, replay=True)).values())


def test_each_measured_round_of_a_test_that_succeeded_is_a_point_on_its_branch(tmp_path):
    session, clock = tmp_path / "MB-session", FakeClock()
    root = SessionLayout(session).blackboard
    asyncio.run(scripted_session(root, clock))
    rounds = (
        RoundValue("warmup", 8, {"output_throughput": 1.0}),
        RoundValue("measure", 8, {"output_throughput": 900.0, "ttft_p50": 40.0}),
        RoundValue("measure", 16, {"output_throughput": 1500.0, "ttft_p50": 75.0}),
    )
    failed = dataclasses.replace(result("r7", validity=Validity.CANDIDATE_FAILED), rounds=rounds)
    asyncio.run(
        Writers(root, clock).measure(
            "s1",
            "r6",
            intent("s1", "c1", "sampler", "top-k"),
            delta("--a"),
            dataclasses.replace(result("r6"), rounds=rounds),
        )
    )
    asyncio.run(Writers(root, clock).measure("s1", "r7", intent("s1", "c1", "sampler", "top-p"), delta("--b"), failed))

    points = _polled(session).snapshot()["points"]

    assert points == [
        {
            "request_id": "r6",
            "branch": "s1",
            "concurrency": 8,
            "metrics": {"output_throughput": 900.0, "ttft_p50": 40.0},
        },
        {
            "request_id": "r6",
            "branch": "s1",
            "concurrency": 16,
            "metrics": {"output_throughput": 1500.0, "ttft_p50": 75.0},
        },
    ]


def test_the_gain_is_graded_in_the_session_s_metric_beside_the_root_s_baseline_in_it(tmp_path):
    gain = GradedGain.of(RunSession(_blackboard_only(tmp_path)).board_now(), METRIC)

    assert (gain.metric, gain.baseline) == (METRIC, 1000.0)


def test_the_run_s_gain_is_named_by_its_manifest_s_metric(ran_session):
    snap = _polled(ran_session).snapshot()

    assert snap["gain"]["metric"] == snap["run"]["manifest"]["metric"]


def test_llm_spend_is_the_usage_rows_by_branch_and_source_and_an_unpriced_row_adds_tokens_only(tmp_path):
    session = _blackboard_only(tmp_path)
    unpriced = LlmUsage("s1", UsageSource.SPECIALIST, None, TokenCounts(input=10, output=5))
    writer = Writers(SessionLayout(session).blackboard, FakeClock())
    asyncio.run(writer.as_role(Role.SPECIALIST_RUNTIME, "s1").record_llm_usage(unpriced))

    snap = _polled(session).snapshot()

    spend = {(u["branch"], u["source"]): (u["rows"], u["unpriced_rows"], u["cost_usd"]) for u in snap["usage"]}
    assert spend == {
        ("", "judge"): (1, 0, 0.125),
        ("", "resolver"): (1, 0, 0.125),
        ("s1", "specialist"): (2, 1, 1.25),
        ("s2", "specialist"): (1, 0, 0.5),
    }
    [s1] = [u for u in snap["usage"] if u["branch"] == "s1"]
    assert (s1["tokens"]["input"], s1["tokens"]["output"]) == (10, 5)
    assert sum(u["cost_usd"] for u in snap["usage"]) == snap["summary"]["llm_usd"]


def test_a_view_of_the_past_counts_only_the_spend_written_by_its_time(tmp_path):
    session = tmp_path / "MB-session"
    observer = asyncio.run(scripted_session(SessionLayout(session).blackboard, FakeClock()))
    rows = asyncio.run(observer.snapshot()).llm_usage
    [s1_row] = [row for row in rows if row.usage.branch == "s1"]

    usage = RunSession(session).board_at(s1_row.at).usage

    assert [(u.branch, u.source, u.cost_usd) for u in usage] == [("s1", UsageSource.SPECIALIST, 1.25)]

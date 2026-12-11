# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.agent_runtime.reap_watch import PROCESS_LOG_NAME
from hyperloom.contracts.measurement import FailureClass, Validity
from hyperloom_multibranch.blackboard.local.blackboard import SEGMENTS_DIR
from hyperloom_multibranch.blackboard.tests.factories import FakeClock
from hyperloom_multibranch.blackboard.tests.sessions import METRIC, scripted_session
from hyperloom_multibranch.inspector.session import JsonlTail, TestHealth
from hyperloom_multibranch.inspector.watcher import NO_CLAIMS_IN_REPLAY, Watcher, WatchOptions
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.specialist.agent_session import SPECIALIST_LOST_AFTER_S
from hyperloom_multibranch.specialist.model_sessions import SESSION_DIR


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
    bars = {b["request_id"]: (b["branch"], b["start"], b["end"], b["health"]) for b in snap["timeline"]["bars"]}
    assert bars == {rid: (t["branch"], t["requested_at"], t["measured_at"], t["health"]) for rid, t in tests.items()}
    assert (tests["r3"]["health"], tests["m1"]["health"]) == ("candidate_failed", "ok")


@pytest.mark.parametrize(
    ("withdrawn_at", "validity", "failure_class", "health"),
    [
        (1.0, Validity.SUCCEEDED, None, TestHealth.WITHDRAWN),
        (None, None, None, TestHealth.RUNNING),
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


def test_an_open_branch_whose_specialist_log_stays_still_past_the_runtime_s_patience_is_silent(tmp_path):
    session = _blackboard_only(tmp_path)
    logs = {}
    for branch in ("s1", "s2"):
        logs[branch] = SessionLayout(session).branch_dir(branch) / SESSION_DIR / PROCESS_LOG_NAME
        logs[branch].parent.mkdir(parents=True)
        logs[branch].write_text("turn\n", encoding="utf-8")
        quiet = time.time() - SPECIALIST_LOST_AFTER_S - 30
        os.utime(logs[branch], (quiet, quiet))

    def silent(watcher):
        return {b["branch"]: b["silent"] for b in watcher.snapshot()["graph"]["branches"]}

    watcher = _polled(session)
    assert silent(watcher) == {"integration": False, "s1": True, "s2": False}, "s2 stopped: it is not waited on"
    assert not any(silent(_polled(session, replay=True)).values())
    almost = time.time() - SPECIALIST_LOST_AFTER_S + 30
    os.utime(logs["s1"], (almost, almost))
    watcher.poll()
    assert not any(silent(watcher).values())

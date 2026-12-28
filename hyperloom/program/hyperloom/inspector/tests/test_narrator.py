# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import subprocess
import threading
import time

import pytest

from hyperloom.contracts.llm import CompletionFailed, CompletionReply
from hyperloom.contracts.llm_prices import TokenCounts
from hyperloom.inspector import digest
from hyperloom.inspector import narrator as narrator_mod
from hyperloom.inspector.explain import ItemKind, ItemRef
from hyperloom.inspector.narrator import (
    MAX_QUESTION,
    SYSTEM_EXPLAIN,
    SYSTEM_NARRATE,
    EntryKind,
    Narrator,
    NarratorBusy,
    NarratorReply,
    Operation,
)
from hyperloom.inspector.redact import MASK
from hyperloom.inspector.server import NARRATOR_OFF, InspectorServer
from hyperloom.inspector.tests.conftest import FAKE_KEY, copy_of
from hyperloom.inspector.tests.test_server import _stop
from hyperloom.inspector.tests.test_watcher import _live, _replay_at, record_scheduler
from hyperloom.inspector.watcher import Watcher, WatchOptions
from hyperloom.specialist.backends import SingleCall

MODEL = "a-model"


class FakeModel:
    """What :func:`~hyperloom.session.llm.completion` would build, answering without a network."""

    def __init__(self) -> None:
        self.asked: list[tuple[Operation, str, str]] = []
        self.failure: CompletionFailed | None = None
        self.answering = threading.Event()
        self.answer = threading.Event()
        self.answer.set()

    def completion(self, call: SingleCall, *, component: str, operation: str):
        async def complete(system: str, user: str) -> CompletionReply:
            self.asked.append((Operation(operation), system, user))
            self.answering.set()
            self.answer.wait(timeout=5)
            if self.failure is not None:
                raise self.failure
            return CompletionReply(f"- {operation} reply, key {FAKE_KEY}", TokenCounts(), None, None)

        assert (call.model, component) == (MODEL, "inspector")
        return complete


@pytest.fixture
def model(monkeypatch) -> FakeModel:
    fake = FakeModel()
    monkeypatch.setattr(narrator_mod, "completion", fake.completion)
    return fake


def _later_than(snap: dict, clock: float) -> list[str]:
    """What the live session holds that happened after *clock*: tests, commits and branches by id, decisions by reason."""
    tests = [t for t in snap["tests"] if t["requested_at"] > clock]
    judged = {t["request_id"] for t in snap["tests"] if (t["judged_at"] or 0) > clock}
    commits = [c["commit_id"][:12] for c in snap["summary"]["commits"] if c["request_id"] in judged]
    branches = [b["branch"] for b in snap["graph"]["branches"] if b["opened_at"] > clock]
    before = {d["reason"] for d in snap["streams"]["decision"] if d["at"] <= clock}
    reasons = [d["reason"] for d in snap["streams"]["decision"] if d["at"] > clock and d["reason"] not in before]
    return [t["request_id"][:12] for t in tests] + commits + [f"branch {b} " for b in branches] + reasons


def test_the_digest_at_a_replay_clock_names_nothing_that_happened_after_it(ran_session):
    live = _live(ran_session).snapshot()
    first_commit = min(t["judged_at"] for t in live["tests"] if t["commit_id"])
    clock = first_commit - 1.0
    later = _later_than(live, clock)

    text = digest.build(_replay_at(ran_session, clock).snapshot())

    assert len(later) > 5 and [x for x in later if x in text] == []
    assert "In flight" in text or "Ended" in text
    assert all(f"branch {b['branch']} " in text for b in live["graph"]["branches"] if b["opened_at"] <= clock)


def test_the_digest_dates_the_clock_the_replay_range_and_a_deadline_two_days_ahead(ran_session):
    view = _live(ran_session).snapshot()
    now = 1_700_000_000.0  # 2023-11-14 22:13:20 UTC
    ahead = now + 2 * 86_400
    view["clock"] = {**view["clock"], "mode": "replay", "now": now, "start": now - 3600, "end": ahead}
    view["run"] = {**view["run"], "manifest": {**view["run"]["manifest"], "deadline": ahead}}

    text = digest.build(view)

    assert "; clock 2023-11-14 22:13:20 UTC, replayed from 2023-11-14 21:13:20 to 2023-11-16 22:13:20\n" in text
    assert ", deadline 2023-11-16 22:13:20 UTC; " in text


def test_the_digest_says_a_run_whose_scheduler_exited_without_a_stop_ended_at_no_recorded_time(ran_session, tmp_path):
    session = copy_of(ran_session, tmp_path)
    exited = subprocess.Popen(["true"])
    exited.wait()
    record_scheduler(session, exited.pid, time.time())

    text = digest.build(_live(session).snapshot())

    assert "The run ended at a time not recorded; its last activity was " in text


def test_the_digest_says_a_test_in_flight_may_be_queued_and_one_the_run_left_is_unfinished():
    test = {"request_id": "r9", "branch": "b01", "kind": "test", "purpose": "explore", "state": "in_flight"}
    test |= {"health": "in_flight", "requested_at": 1000.0, "measured_at": None, "withdrawn_at": None}
    test |= {"conclusion": None, "commit_id": None, "failure_reason": None, "withdrawal_reason": ""}
    test |= {"judgement": None, "retest_of": None, "action": None, "change": "add args --x, for attention / fuse"}

    assert digest.test_line(test, 1600.0) == (
        "test r9 on b01 (test, explore): in_flight, queued or running (the session does not record which), "
        "requested 10m ago; its change: add args --x, for attention / fuse"
    )
    assert ", unfinished: the run ended before it was measured," in digest.test_line(
        {**test, "health": "unfinished"}, 1600.0
    )


def test_the_digest_says_when_an_open_branch_s_specialist_last_wrote_its_log():
    branch = {"branch": "b01", "origin": "open", "opened_at": 0.0, "head_commit": "c1", "stopped_at": None}
    branch |= {"stop_reason": None, "crashed_out": False, "probations": 0, "last_output_at": 1000.0}

    assert digest.branch_line(branch, 1420.0).endswith(
        ", its specialist last wrote its process or dsh session log 7m ago"
    )
    assert "last wrote" not in digest.branch_line({**branch, "last_output_at": None}, 1420.0)


def test_a_narration_is_asked_of_the_runs_model_masked_and_handed_back_until_the_view_changes(ran_session, model):
    narrator = Narrator(_live(ran_session), SingleCall(MODEL))

    first = narrator.narrate(force=False, focus="")
    again = narrator.narrate(force=False, focus="")

    [(operation, system, user)] = model.asked
    assert (operation, system) == (Operation.NARRATE, SYSTEM_NARRATE) and "## Branches" in user
    assert not first.reused and again == NarratorReply(first.entry, reused=True)
    assert FAKE_KEY not in first.entry.text and first.entry.model == MODEL


def test_an_explanation_carries_the_items_facts_and_a_narration_in_flight_refuses_another(ran_session, model):
    watcher = _live(ran_session)
    narrator = Narrator(watcher, SingleCall(MODEL))
    branch = watcher.snapshot()["graph"]["branches"][-1]["branch"]

    reply = narrator.ask("why?", "", ItemRef(ItemKind.BRANCH, branch))
    narrator.narrate(force=True, focus="")

    [(operation, system, user), _] = model.asked
    assert (operation, system) == (Operation.EXPLAIN, SYSTEM_EXPLAIN)
    assert f"## The item to explain\nbranch {branch} " in user and reply.entry.label == f"branch {branch}"
    with pytest.raises(NarratorBusy, match="minimum gap") as refused:
        narrator.narrate(force=True, focus="")
    assert 0 < refused.value.retry_after_sec <= narrator_mod.MIN_NARRATION_GAP_SEC


def test_a_failed_narration_does_not_start_the_minimum_gap(ran_session, model):
    narrator = Narrator(_live(ran_session), SingleCall(MODEL))
    model.failure = CompletionFailed("narrate call failed: HTTPError: 503")
    with pytest.raises(CompletionFailed):
        narrator.narrate(force=True, focus="")
    model.failure = None

    assert not narrator.narrate(force=True, focus="").reused


def test_a_replay_shows_only_the_entries_written_at_or_before_its_clock(ran_session, model):
    watcher = _replay_at(ran_session, float("inf"))
    narrator = Narrator(watcher, SingleCall(MODEL))
    written = narrator.narrate(force=False, focus="").entry

    watcher.clock.seek(watcher.clock.start, paused=True)

    assert narrator.status().entries == ()
    watcher.clock.seek(written.clock, paused=True)
    assert narrator.status().entries == (written,)


def test_a_replay_lists_its_entries_by_session_time_and_hands_back_the_one_at_the_clock(
    ran_session, model, monkeypatch
):
    monkeypatch.setattr(narrator_mod, "MIN_NARRATION_GAP_SEC", 0.0)
    later = max(c["at"] for c in _live(ran_session).snapshot()["judge_calls"]) + 60.0
    watcher = _replay_at(ran_session, later)
    narrator = Narrator(watcher, SingleCall(MODEL))
    at_later = narrator.narrate(force=False, focus="").entry
    watcher.seek(watcher.clock.start + 40.0, paused=True)
    watcher.poll()
    at_earlier = narrator.narrate(force=False, focus="").entry
    watcher.seek(later, paused=True)
    watcher.poll()

    assert narrator.status().entries == (at_earlier, at_later)
    assert narrator.narrate(force=False, focus="") == NarratorReply(at_later, reused=True)
    assert len(model.asked) == 2


def test_an_item_explained_again_at_a_paused_clock_gets_a_new_answer_the_status_lists(ran_session, model):
    narrator = Narrator(_replay_at(ran_session, float("inf")), SingleCall(MODEL))

    for number in (0, 1, 2, 3, 4, 5, 6, 0):
        reply = narrator.ask("why?", "", ItemRef(ItemKind.DECISION, str(number)))

    assert len(model.asked) == 8 and not reply.reused
    assert reply.entry in [e for e in narrator.status().entries if e.kind is EntryKind.ANSWER][-6:]


def test_a_narration_the_status_no_longer_lists_is_written_anew(ran_session, model, monkeypatch):
    monkeypatch.setattr(narrator_mod, "MIN_NARRATION_GAP_SEC", 0.0)
    narrator = Narrator(_live(ran_session), SingleCall(MODEL))
    narrator.narrate(force=False, focus="")
    for _ in range(narrator_mod._SHOWN_ENTRIES + 1):
        narrator.ask("why?", "", None)

    again = narrator.narrate(force=False, focus="")

    assert not again.reused and again.entry in narrator.status().entries


def _post(httpd, path: str, body: object, headers: dict | None = None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
    head = {"Host": f"127.0.0.1:{httpd.server_address[1]}", "Content-Type": "application/json", **(headers or {})}
    conn.request("POST", path, body=json.dumps(body), headers=head)
    resp = conn.getresponse()
    status, data = resp.status, json.loads(resp.read())
    conn.close()
    return status, data


def _get(httpd, path: str) -> str:
    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
    conn.request("GET", path, headers={"Host": "127.0.0.1"})
    body = conn.getresponse().read().decode()
    conn.close()
    return body


def _serve(watcher, narrator):
    httpd = InspectorServer(("127.0.0.1", 0), watcher, narrator)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    return httpd


def _tests_line(text: str) -> str:
    return next(line for line in text.splitlines() if line.startswith("Tests: "))


@pytest.mark.parametrize(("route", "body"), [("/api/narrate", {}), ("/api/ask", {"question": "what runs?"})])
def test_a_narration_or_question_right_after_a_replay_seek_describes_the_blackboard_at_the_sought_clock(
    ran_session, model, route, body
):
    sought = max(t["requested_at"] for t in _live(ran_session).snapshot()["tests"]) + 1.0
    expected = _tests_line(digest.build(_replay_at(ran_session, sought).snapshot()))
    watcher = Watcher(ran_session, WatchOptions(replay=True, poll_sec=1.0))
    watcher.start()
    httpd = _serve(watcher, Narrator(watcher, SingleCall(MODEL)))
    try:
        assert _post(httpd, f"/api/replay?t={sought}&paused=1", {})[0] == 200
        status, _ = _post(httpd, route, body)
    finally:
        watcher.stop()
        _stop(httpd)

    [(_, _, user)] = model.asked
    assert status == 200 and _tests_line(user) == expected != "Tests: none"


def test_a_replay_narration_is_refused_while_no_poll_has_read_the_sought_clock_naming_a_poll_period(ran_session, model):
    watcher = _replay_at(ran_session, float("inf"))
    watcher.poll_sec = 0.25
    watcher.seek(watcher.clock.start, paused=True)
    httpd = _serve(watcher, Narrator(watcher, SingleCall(MODEL)))
    try:
        refused = _post(httpd, "/api/narrate?force=1", {})
    finally:
        _stop(httpd)

    assert refused == (429, {"error": "the replay is still loading this moment; try again", "retry_after_sec": 0.3})
    assert model.asked == []


def test_a_narration_in_a_running_replay_describes_the_clock_it_was_asked_at(ran_session, model):
    explore = next(d["at"] for d in _live(ran_session).snapshot()["streams"]["decision"] if d["reason"] == "explore")
    watcher = _replay_at(ran_session, explore - 0.5)
    watcher.seek(paused=False)
    watcher.poll()
    time.sleep(0.6)
    threading.Timer(0.5, watcher.poll).start()

    Narrator(watcher, SingleCall(MODEL)).narrate(force=True, focus="")

    [(_, _, user)] = model.asked
    assert "\nPhase explore\n" in user


@pytest.fixture
def served(ran_session, model):
    watcher = _live(ran_session)
    httpd = _serve(watcher, Narrator(watcher, SingleCall(MODEL)))
    yield httpd
    _stop(httpd)


@pytest.mark.parametrize(
    ("body", "headers", "status"),
    [
        ({"question": "why?", "item": {"kind": "test", "id": "no-such-test"}}, None, 404),
        ({"question": "why?", "item": {"kind": "task", "id": "t1"}}, None, 400),
        ({"question": "why?", "item": {"kind": "decision", "id": "first"}}, None, 400),
        ({"question": " "}, None, 400),
        ({"question": "why?"}, {"Content-Type": "text/plain"}, 415),
        ({"question": "why?"}, {"Origin": "http://evil.example"}, 403),
    ],
)
def test_a_question_the_server_cannot_take_is_refused_with_its_reason(served, model, body, headers, status):
    assert _post(served, "/api/ask", body, headers)[0] == status
    assert model.asked == []


def test_a_request_hidden_in_the_body_of_a_refused_one_is_never_answered(served, model):
    host = f"127.0.0.1:{served.server_address[1]}"
    ask = json.dumps({"question": "why?"})
    hidden = f"POST /api/ask HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
    hidden += f"Content-Length: {len(ask)}\r\n\r\n{ask}"
    form = f"POST /api/ask HTTP/1.1\r\nHost: {host}\r\nOrigin: http://evil.example\r\nContent-Type: text/plain\r\n"
    received = b""
    with socket.create_connection(served.server_address, timeout=3) as conn:
        conn.sendall(f"{form}Content-Length: {len(hidden)}\r\n\r\n{hidden}".encode())
        with contextlib.suppress(TimeoutError, ConnectionResetError):
            while data := conn.recv(65536):
                received += data

    assert received.startswith(b"HTTP/1.1 403 ") and received.count(b"HTTP/1.1 ") == 1
    assert model.asked == []


def test_an_explanation_is_served_and_a_failed_call_is_a_masked_bad_gateway(served, model, ran_session):
    request_id = _live(ran_session).snapshot()["tests"][0]["request_id"]

    status, reply = _post(served, "/api/ask", {"question": "why?", "item": {"kind": "test", "id": request_id}})
    model.failure = CompletionFailed(f"explain call failed: HTTPError: 401 for key {FAKE_KEY}")
    failed, error = _post(served, "/api/narrate?force=1", {})

    assert status == 200 and reply["entry"]["item"] == {"kind": "test", "id": request_id}
    assert (failed, FAKE_KEY in error["error"], "401" in error["error"]) == (502, False, True)


def test_a_secret_typed_into_a_question_or_a_focus_is_masked_before_it_is_sent_or_served(served, model):
    typed = {"question": f"is key {FAKE_KEY} valid?", "focus": f"the key {FAKE_KEY}"}

    assert _post(served, "/api/ask", typed)[0] == 200
    assert _post(served, "/api/narrate?force=1", {"focus": typed["focus"]})[0] == 200
    status = _get(served, "/api/narrator")

    assert len(model.asked) == 2 and [user for _, _, user in model.asked if FAKE_KEY in user] == []
    assert FAKE_KEY not in status and "is key " in status


@pytest.mark.parametrize(
    "reason",
    [
        "judge: regressed time to first token",
        "judge: the gateway refused the credentials",
        "judge: waiting on auth",
        "judge: spent its budget on the wrong secret",
    ],
)
def test_the_pages_explain_question_for_a_decision_is_asked_and_stored_as_the_page_wrote_it(ran_session, model, reason):
    question = f"Explain the scheduler's decision stop: {reason}. What did it decide, and why?"

    entry = Narrator(_live(ran_session), SingleCall(MODEL)).ask(question, "", ItemRef(ItemKind.DECISION, "0")).entry

    [(_, _, user)] = model.asked
    assert entry.question == question and user.endswith(f"## Question\n{question}")


def test_a_secret_the_cut_of_a_question_runs_through_is_still_masked(ran_session, model):
    # Cut before the mask, the question would keep the key's first 12 characters, too few for the key's pattern.
    filler = "why " * ((MAX_QUESTION - 12) // 4)

    entry = Narrator(_live(ran_session), SingleCall(MODEL)).ask(filler + FAKE_KEY, "", None).entry

    [(_, _, user)] = model.asked
    assert entry.question == filler + MASK and "sk-ant" not in user


def test_an_unforced_narration_is_handed_back_until_its_focus_changes_and_a_forced_one_is_always_new(
    served, model, monkeypatch
):
    monkeypatch.setattr(narrator_mod, "MIN_NARRATION_GAP_SEC", 0.0)
    asks = [("/api/narrate", ""), ("/api/narrate", ""), ("/api/narrate", "memory"), ("/api/narrate?force=1", "memory")]

    reused = [_post(served, path, {"focus": focus})[1]["reused"] for path, focus in asks]

    assert reused == [False, True, False, False] and len(model.asked) == 3


def test_a_call_while_another_is_in_flight_is_a_429_naming_the_wait_rounded_up(served, model, monkeypatch):
    monkeypatch.setattr(narrator_mod, "MIN_NARRATION_GAP_SEC", 0.01)
    model.answer.clear()
    asking = threading.Thread(target=_post, args=(served, "/api/ask", {"question": "why?"}))
    asking.start()
    assert model.answering.wait(timeout=5)

    refused = _post(served, "/api/narrate?force=1", {})
    model.answer.set()
    asking.join()

    assert refused == (429, {"error": "the narrator is already writing; try again in a moment", "retry_after_sec": 0.1})
    assert [operation for operation, _, _ in model.asked] == [Operation.ASK]


def test_without_narrate_the_narrator_is_off_and_calls_nothing(ran_session, model):
    httpd = _serve(_live(ran_session), None)
    try:
        status, reply = _post(httpd, "/api/ask", {"question": "why?"})
        off = json.loads(_get(httpd, "/api/narrator"))
    finally:
        _stop(httpd)
    assert (status, off["available"], off["reason"]) == (503, False, NARRATOR_OFF)
    assert model.asked == []

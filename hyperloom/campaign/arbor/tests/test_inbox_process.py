# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The inbox's processing (arbor/records/inbox.py ``process``), on its own: order, a message that waits for its moment, a
handler that raises, and a message delivered twice. test_inbox.py holds the message and the run's boundaries; this
file holds what ``process`` promises a host: each message answered once, oldest first, never a crash."""

from __future__ import annotations

import json

from arbor import checkpoints, lifecycle
from arbor.records import inbox

T0 = 1_800_000_000.0


def _answers(session) -> list[tuple]:
    path = session / lifecycle.JOURNAL
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [(e["id"], e["status"]) for e in rows if e.get("name") == inbox.EVENT]


def _left(session) -> list[str]:
    return sorted(json.loads(p.read_text())["id"] for p in (session / inbox.INBOX).glob("*.json"))


def test_messages_are_acted_on_oldest_first_whatever_order_their_files_were_written(tmp_path):
    for n, msg_id in [(3, "c"), (1, "a"), (2, "b")]:
        inbox.send(tmp_path, inbox.NOTE, {"text": msg_id}, envelope=inbox.Envelope(msg_id=msg_id, now=T0 + n))
    acted: list = []
    inbox.process(tmp_path, {inbox.NOTE: lambda m: acted.append(m["id"]) or (inbox.APPLIED, "")}, now=T0 + 10)
    assert acted == ["a", "b", "c"] and _left(tmp_path) == []


def test_a_kind_with_no_handler_yet_waits_and_is_said_pending_once(tmp_path):
    inbox.send(tmp_path, inbox.PAUSE, envelope=inbox.Envelope(msg_id="p1", now=T0))
    for _ in range(3):
        inbox.process(tmp_path, {}, now=T0 + 1)
    assert _answers(tmp_path) == [("p1", "pending")] and _left(tmp_path) == ["p1"], "it waits, said once"

    inbox.process(tmp_path, {inbox.PAUSE: lambda m: (inbox.APPLIED, "")}, now=T0 + 2)
    assert _answers(tmp_path) == [("p1", "pending"), ("p1", "applied")] and _left(tmp_path) == []
    assert inbox.done(tmp_path, "p1")["answer"]["status"] == "applied"


def test_a_handler_that_raises_refuses_its_message_and_the_rest_still_run(tmp_path):
    inbox.send(tmp_path, inbox.NOTE, {"text": "x"}, envelope=inbox.Envelope(msg_id="bad", now=T0))
    inbox.send(tmp_path, inbox.PAUSE, envelope=inbox.Envelope(msg_id="good", now=T0 + 1))

    def broken(msg):
        raise KeyError("body")

    out = inbox.process(tmp_path, {inbox.NOTE: broken, inbox.PAUSE: lambda m: (inbox.APPLIED, "")}, now=T0 + 2)
    assert [(m["id"], status) for m, status, _why in out] == [("bad", "refused"), ("good", "applied")]
    assert inbox.done(tmp_path, "bad")["answer"]["why"] == "KeyError: 'body'"
    assert _left(tmp_path) == []


def test_an_errors_words_that_hold_a_credential_are_hidden_where_the_inbox_says_them(tmp_path, capsys):
    """A handler's error, or an event that cannot be fired, may quote what the agent's client was given. The refused
    message's ``why`` (in the journal and in its answer) and the line on stderr carry the redaction's mark, never
    the value."""
    key = "sk-ant-" + "k" * 24
    inbox.send(tmp_path, inbox.NOTE, {"text": "x"}, envelope=inbox.Envelope(msg_id="n1", now=T0))

    def broken(msg):
        raise RuntimeError(f"the client refused the header x-api-key: {key}")

    out = inbox.process(tmp_path, {inbox.NOTE: broken}, now=T0 + 1)
    why = out[0][2]
    assert why == f"RuntimeError: the client refused the header x-api-key: {checkpoints.REDACTED}"
    journal = (tmp_path / lifecycle.JOURNAL).read_text()
    assert key not in journal and checkpoints.REDACTED in journal
    assert inbox.done(tmp_path, "n1")["answer"]["why"] == why

    def fire(event, at=None, **fields):
        raise RuntimeError(f"a skill's turn failed: {key}")

    inbox.send(tmp_path, inbox.PAUSE, envelope=inbox.Envelope(msg_id="p1", now=T0 + 2))
    inbox.process(tmp_path, {inbox.PAUSE: lambda m: (inbox.APPLIED, "")}, fire=fire, now=T0 + 3)
    said = capsys.readouterr().err
    assert "could not journal the answer to p1" in said and key not in said and checkpoints.REDACTED in said


def test_a_message_answered_already_is_refused_as_a_duplicate_and_not_acted_on(tmp_path):
    acted: list = []
    handlers = {inbox.STOP: lambda m: acted.append(m["id"]) or (inbox.APPLIED, "")}
    inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id="s1", now=T0))
    inbox.process(tmp_path, handlers, now=T0 + 1)
    inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id="s1", now=T0 + 2))
    out = inbox.process(tmp_path, handlers, now=T0 + 3)
    assert acted == ["s1"] and out[0][1] == "refused" and "a duplicate" in out[0][2]
    assert len(list((tmp_path / inbox.INBOX / inbox.DONE).glob("s1.duplicate-*.json"))) == 1, "kept beside it"


def test_a_message_delivered_twice_in_one_batch_is_acted_on_once(tmp_path):
    """At-least-once delivery: a host that sends again before the first copy was read leaves two files of one id
    (each named by its own timestamp). The contract says idempotent by id (inbox.py, the module's text)."""
    acted: list = []
    inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id="s1", now=T0))
    inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id="s1", now=T0 + 1))
    out = inbox.process(tmp_path, {inbox.STOP: lambda m: acted.append(m["id"]) or (inbox.APPLIED, "")}, now=T0 + 2)
    assert acted == ["s1"]
    assert sorted(status for _m, status, _why in out) == ["applied", "refused"]


def test_an_expired_message_is_never_acted_on(tmp_path):
    inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id="s1", expires="2027-01-15T08:00:00Z", now=T0))
    acted: list = []
    handlers = {inbox.STOP: lambda m: acted.append(m["id"]) or (inbox.APPLIED, "")}
    inbox.process(tmp_path, handlers, now=inbox._epoch("2027-01-15T08:00:01Z"))
    assert acted == [] and _answers(tmp_path) == [("s1", "expired")]


def test_a_note_delivered_twice_in_one_batch_reaches_the_prompt_once(tmp_path):
    """Delivery is at least once and idempotent by id (inbox.contract): two files of one note's id are one note."""
    inbox.send(tmp_path, inbox.NOTE, {"text": "try the fp8 kv cache"}, envelope=inbox.Envelope(msg_id="n1", now=T0))
    inbox.send(tmp_path, inbox.NOTE, {"text": "try the fp8 kv cache"}, envelope=inbox.Envelope(msg_id="n1", now=T0 + 1))
    block = inbox.note_block(inbox.notes(tmp_path))
    assert block.count("try the fp8 kv cache") == 1


def test_two_different_ids_are_two_messages_even_when_their_file_names_would_be_the_same(tmp_path):
    inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id="run/7:stop", now=T0))
    handlers = {inbox.STOP: lambda m: (inbox.APPLIED, "")}
    inbox.process(tmp_path, handlers, now=T0 + 1)
    inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id="run_7_stop", now=T0 + 2))
    out = inbox.process(tmp_path, handlers, now=T0 + 3)
    assert [(m["id"], status) for m, status, _why in out] == [("run_7_stop", "applied")]


def test_each_of_two_ids_with_one_file_name_keeps_its_own_answer_and_a_second_copy_of_each_is_refused(tmp_path):
    """The second id's answer takes another name in done/ (the first id holds the cleaned one): each id finds its own
    record, and delivery stays idempotent by id for both."""
    handlers = {inbox.STOP: lambda m: (inbox.APPLIED, m["id"])}
    for n, msg_id in enumerate(("run/7:stop", "run_7_stop")):
        inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id=msg_id, now=T0 + 2 * n))
        inbox.process(tmp_path, handlers, now=T0 + 2 * n + 1)
    assert [inbox.done(tmp_path, i)["answer"]["why"] for i in ("run/7:stop", "run_7_stop")] == ["run/7:stop",
                                                                                               "run_7_stop"]
    for n, msg_id in enumerate(("run_7_stop", "run/7:stop")):
        inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id=msg_id, now=T0 + 10 + n))
    out = inbox.process(tmp_path, handlers, now=T0 + 20)
    assert [(m["id"], status) for m, status, _why in out] == [("run_7_stop", "refused"), ("run/7:stop", "refused")]
    assert len(list((tmp_path / inbox.INBOX / inbox.DONE).glob("*.json"))) == 4

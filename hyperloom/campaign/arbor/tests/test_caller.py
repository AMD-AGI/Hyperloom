# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Who ran a command (arbor/cli/caller.py), on every invocation record, and a steering command's own record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from arbor import interface
from arbor.cli import caller
from arbor.lifecycle import makeup
from arbor.cli import payload


def _proc(tmp_path: Path, chain: list[tuple[int, str, int]]) -> str:
    """A /proc with ``(pid, command's name, parent pid)`` for each process."""
    for pid, name, ppid in chain:
        d = tmp_path / "proc" / str(pid)
        d.mkdir(parents=True)
        (d / "comm").write_text(name + "\n")
        (d / "stat").write_text(f"{pid} ({name}) S {ppid} {pid} {pid} 0 -1 4194560 100 0 0 0\n")
    return str(tmp_path / "proc")


def test_the_processes_above_are_named_nearest_first_and_by_name_alone(tmp_path):
    proc = _proc(
        tmp_path, [(40, "bash", 30), (30, "claude", 20), (20, "node (x) y", 10), (10, "sshd", 1), (1, "systemd", 0)]
    )
    assert caller.parents(40, proc=proc) == ["bash", "claude", "node (x) y", "sshd", "systemd"], (
        "a name with brackets and spaces is read whole, and the walk ends at the first process"
    )
    assert caller.parents(40, limit=2, proc=proc) == ["bash", caller.CUT, "systemd"]
    long_ = [(100 - i, f"p{i}", 99 - i) for i in range(12)]
    long_[-1] = (long_[-1][0], "init", 0)
    assert caller.parents(100, proc=_proc(tmp_path / "long", long_)) == [
        "p0",
        "p1",
        "p2",
        "p3",
        "p4",
        caller.CUT,
        "p9",
        "p10",
        "init",
    ], "a long chain keeps what typed the command and what the session hangs from"
    assert caller.parents(40, proc=str(tmp_path / "none")) is None, "no /proc: not said, not guessed"
    assert caller.parents(30, proc=_proc(tmp_path / "cut", [(30, "claude", 20)])) == ["claude"], (
        "a parent that cannot be read ends the list with what was read"
    )


def test_who_says_the_agent_the_job_and_what_the_caller_says_of_itself(monkeypatch):
    for name in (
        "CLAUDECODE",
        "CLAUDE_CODE_ENTRYPOINT",
        "CURSOR_AGENT",
        "CURSOR_TRACE_ID",
        "SLURM_JOB_ID",
        "PBS_JOBID",
        "LSB_JOBID",
        caller.NAMED_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    plain = caller.who()
    assert set(plain) == set(caller.FIELDS)
    assert (plain["agent"], plain["job"], plain["named"]) == (None, None, None)
    assert plain["user"] and plain["host"] and plain["cwd"] and plain["tty"] in (True, False)
    monkeypatch.setenv("LOGNAME", "someone-the-environment-names")
    monkeypatch.setenv("USER", "someone-the-environment-names")
    assert caller.who()["user"] == plain["user"], "the account's name for the user id, not the environment's"

    said = caller.who(
        {
            "CLAUDECODE": "1",
            "SLURM_JOB_ID": "4242",
            caller.NAMED_ENV: "  my agent's session " + "x" * 400,
            "ANTHROPIC_API_KEY": "not for any record",
        }
    )
    assert (said["agent"], said["job"]) == ("claude-code", "4242")
    assert said["named"].startswith("my agent's session") and len(said["named"]) == caller.NAMED_MAX
    assert "not for any record" not in json.dumps(said), "no environment value but a job's id and `named`"
    assert caller.who({"CURSOR_TRACE_ID": "t"})["agent"] == "cursor"
    assert makeup.launcher(None, {"CLAUDECODE": "1"})["agent"] == "claude-code", "the launch reads the same variables"


def _args(**kw) -> argparse.Namespace:
    return argparse.Namespace(**kw)


def test_every_record_says_who_ran_it_and_a_steering_command_s_leaves_the_copy_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(payload, "INVOKED", None)
    monkeypatch.setenv(caller.NAMED_ENV, "a person's agent")
    session = tmp_path / "s"
    session.mkdir()

    started = payload.record(session, _args(config="c.json"), "run")
    assert started["caller"]["named"] == "a person's agent" and set(started["caller"]) == set(caller.FIELDS)
    assert Path(started["path"]).name == "0001-run.json"
    copy = json.loads((session / payload.RECORD).read_text())
    assert copy["command"] == "run" and copy["caller"] == started["caller"]

    path = payload.steered(session, _args(kind="stop", session=str(session)), "send")
    assert Path(path).name == "0002-send.json"
    sent = json.loads(Path(path).read_text())
    assert sent["schema"] == payload.RECORD_SCHEMA and sent["command"] == "send"
    assert sent["caller"]["named"] == "a person's agent" and sent["params"]["kind"] == "stop"
    assert json.loads((session / payload.RECORD).read_text())["command"] == "run", (
        "invocation.json stays the last starting command's"
    )
    assert payload.steered(tmp_path / "no-session", _args(), "pause") is None, "no session: nothing to write in"
    assert not (tmp_path / "no-session").exists()

    (session / payload.RECORDS_DIR / "0003-master.json").write_text("{}")  # a run's command took the next number
    assert Path(payload.steered(session, _args(), "pause")).name == "0004-pause.json", "a number is never shared"


def test_a_record_s_number_is_reserved_by_itself_whatever_the_command(tmp_path, monkeypatch):
    """The exclusive create was on ``NNNN-<command>.json``: two different commands released together both took
    0001. The number is reserved apart from the name."""
    import threading

    monkeypatch.setattr(payload, "INVOKED", None)
    session = tmp_path / "s"
    session.mkdir()
    records = session / payload.RECORDS_DIR
    start, errors = threading.Barrier(12), []

    def one(command: str) -> None:
        try:
            start.wait()
            payload.record(session, _args(), command, copy=False)
        except Exception as exc:  # noqa: BLE001 - the test's own thread: said below
            errors.append(exc)

    threads = [threading.Thread(target=one, args=(name,)) for name in ("pause", "master", "send", "worker") * 3]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    numbers = sorted(int(p.name.split("-")[0]) for p in records.glob("*-*.json"))
    assert numbers == list(range(1, 13)), "twelve commands at once, of four names: twelve numbers"
    assert sorted(p.name for p in records.glob(".[0-9]*")) == [f".{n:04d}" for n in range(1, 13)], (
        "each number's reservation stays beside its record: it is what holds the number"
    )

    (records / ".0013").write_text("")  # a command that died after reserving
    assert Path(payload.steered(session, _args(), "send")).name == "0014-send.json", "its number stays unused"


def test_a_steering_record_counts_its_own_payload_and_a_cancel_of_nothing_records_none(tmp_path, monkeypatch, capsys):
    from arbor import checkpoints

    monkeypatch.setattr(payload, "INVOKED", None)
    session = tmp_path / "s"
    session.mkdir()
    run = session / payload.RECORDS_DIR / "0001-run.json"
    run.parent.mkdir()
    run.write_text(
        json.dumps(
            {
                "schema": payload.RECORD_SCHEMA,
                "command": "run",
                "payload": {"path": "/p.json", "sha256": "x", "keys": ["session", "kind"]},
            }
        )
    )
    monkeypatch.setenv(payload.BY_ENV, str(run))  # typed in the run's callback, or its agent

    sent = json.loads(Path(payload.steered(session, _args(session=str(session), kind="note"), "send")).read_text())
    assert sent["by"]["command"] == "run", "what started it is still said"
    assert (sent["from_payload"], sent["payload"]) == ([], None), "its parameters were typed, not the run's"
    started = payload.record(session, _args(session=str(session), kind="note"), "worker")
    assert started["from_payload"] == ["kind", "session"], "a command a run starts takes the run's payload keys"

    before = len(list((session / payload.RECORDS_DIR).glob("*.json")))
    assert checkpoints.main_pause(["--session", str(session), "--cancel"]) == 0
    assert len(list((session / payload.RECORDS_DIR).glob("*.json"))) == before, "no pause was waiting: nothing done"
    assert checkpoints.main_pause(["--session", str(session), "--reason", "look"]) == 0
    assert checkpoints.main_pause(["--session", str(session), "--cancel"]) == 0
    assert len(list((session / payload.RECORDS_DIR).glob("*.json"))) == before + 2, "the pause, and its cancel"
    capsys.readouterr()


def test_a_message_sent_and_a_review_decided_leave_their_own_records(tmp_path, monkeypatch, capsys):
    from arbor.cli import review
    from arbor.records import inbox

    monkeypatch.setattr(payload, "INVOKED", None)
    session = tmp_path / "s"
    session.mkdir()
    assert inbox.main(["--session", str(session), "--kind", "stop"]) == 0
    capsys.readouterr()
    [record] = sorted((session / payload.RECORDS_DIR).glob("*.json"))
    doc = json.loads(record.read_text())
    assert record.name == "0001-send.json" and doc["params"]["kind"] == "stop" and "caller" in doc
    assert not (session / payload.RECORD).exists(), "a session nothing started has no copy"
    assert inbox.main(["--session", str(session), "--kind", "note", "--body", "{not json"]) == 2
    assert len(list((session / payload.RECORDS_DIR).glob("*.json"))) == 1, "a command that did nothing records none"

    assert review.main(["show", "--session", str(session)]) == 1
    assert len(list((session / payload.RECORDS_DIR).glob("*.json"))) == 1, "a command that only reads records none"


def test_a_record_that_cannot_be_written_never_fails_the_steering_command(tmp_path, monkeypatch, capsys):
    """A person steers another person's session on shared storage and may not create a file in its ``invocations``:
    the pause and the message must still go through, and the command says that its record was not written."""
    from arbor import checkpoints
    from arbor.records import inbox

    monkeypatch.setattr(payload, "INVOKED", None)
    session = tmp_path / "s"
    session.mkdir()
    (session / payload.RECORDS_DIR).write_text("in the way: no directory can be made here\n")

    assert inbox.main(["--session", str(session), "--kind", "stop"]) == 0
    assert len(list((session / "inbox").glob("*.json"))) == 1, "the message is sent"
    assert "could not write the invocation record" in capsys.readouterr().err
    assert checkpoints.main_pause(["--session", str(session), "--reason", "look at it"]) == 0
    assert (session / checkpoints.PAUSE).exists(), "the pause is asked"
    assert "could not write the invocation record" in capsys.readouterr().err
    assert (session / payload.RECORDS_DIR).is_file() and not (session / payload.RECORD).exists()


def test_every_steering_command_has_its_call_and_none_else_has_one():
    """Seven commands write a steering record and two of them are run by a test here: this holds the other five's
    call sites, so that one dropped in a refactor is seen. A call names its command as a word, or by a name that
    its own module sets to a word at its top level; a name the module does not set that way fails here."""
    import re

    root = Path(payload.__file__).resolve().parent.parent
    called = set()
    for path in root.rglob("*.py"):
        if "tests" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        named = dict(re.findall(r"""^(_[A-Z_]+) = ["'](\w+)["']$""", text, re.MULTILINE))
        for word, name in re.findall(r"""steered\([^()]*,\s*(?:["'](\w+)["']|(_[A-Z_]+))\)""", text):
            assert word or name in named, f"{path}: steered(..., {name}) names no word that the module sets"
            called.add(word or named[name])
    assert called == set(payload.STEERING), f"called {sorted(called)}, declared {sorted(payload.STEERING)}"


def test_the_contract_says_the_caller_s_keys_and_the_steering_commands():
    doc = interface.contract()["caller"]
    assert doc["key"] == "caller" and set(doc["fields"]) == set(caller.FIELDS)
    assert doc["steering"] == list(payload.STEERING) and doc["named_env"] == "ARBOR_CALLER"


def test_a_host_with_no_password_database_has_no_user_and_any_other_error_is_raised(monkeypatch):
    """Where ``pwd`` does not import, the environment's word is asked for (``getpass``), which raises one of three
    errors when it has none; those mean "no user". Anything else is not this function's to hide."""
    import getpass
    import sys

    import pytest

    monkeypatch.setitem(sys.modules, "pwd", None)  # as on a host that has no such module

    def none_of(kind):
        def raises():
            raise kind("no name")

        return raises

    for kind in (ImportError, KeyError, OSError):
        monkeypatch.setattr(getpass, "getuser", none_of(kind))
        assert caller._user() is None
    monkeypatch.setattr(getpass, "getuser", lambda: "someone")
    assert caller._user() == "someone"
    monkeypatch.setattr(getpass, "getuser", none_of(RuntimeError))
    with pytest.raises(RuntimeError):
        caller._user()

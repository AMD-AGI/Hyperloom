# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The account (arbor/records/account.py): what an agent said in a turn, one line a turn in the session."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as Msg

import pytest

from arbor import interface, metrics
from arbor.records import account, turn_metrics
from arbor.policy import claude_loop


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(turn_metrics, "_TO", None)
    monkeypatch.setattr(turn_metrics, "_SAID", {})
    monkeypatch.setattr(metrics, "_FAILED", {"count": 0, "said": False})
    monkeypatch.setattr(account, "_FAILED", {"said": False})
    monkeypatch.setattr(turn_metrics, "_HARNESS_ENDS", None)


def _text(text: str) -> Msg:
    return Msg(text=text)


def _call(name: str = "Bash") -> Msg:
    return Msg(name=name, input={"command": "ls"}, id="t1")


def _assistant(*blocks, model: str = "main-model", parent=None) -> Msg:
    return Msg(content=list(blocks), model=model, parent_tool_use_id=parent, message_id="m", usage={})


def test_a_turn_s_account_is_every_text_block_in_order_and_nothing_of_its_tools():
    said = account.Said("agent")
    for message in (
            Msg(subtype="init", data={"session_id": "sess-1", "claude_code_version": "9.9.9"}),
            _assistant(_text("I take m-admission now: the lane's item waits on a node."), _call()),
            Msg(content=[Msg(tool_use_id="t1", content="a long listing " * 50)], parent_tool_use_id=None),  # a result
            _assistant(_text("a reader's report"), model="small-model", parent="tool-7"),              # a sub-agent
            _assistant(_text("   ")),                                                             # nothing said
            Msg(content=[_text("API Error: could not connect")], model=account.SYNTHETIC_MODEL,
                parent_tool_use_id=None),                                              # the CLI's word, not the agent's
            _assistant(_call("Read"), _text("The gate cleared the bar.\nDONE: m-admission, --max-num-seqs 32"))):
        said.saw(message)

    # The CLI's own words arrive as a user's message with a text block, and name no model: not the agent's.
    said.saw(Msg(content=[_text("Your response above was cut off mid-stream. Resume directly from where it stops.")],
                 parent_tool_use_id=None))
    rec = said.record(iteration=29, starts=1, end=account.End(account.DONE), now=said.began + 61.25)
    assert [b["text"] for b in rec["blocks"]] == [
        "I take m-admission now: the lane's item waits on a node.", "a reader's report",
        "The gate cleared the bar.\nDONE: m-admission, --max-num-seqs 32"]
    assert [b.get("sub", False) for b in rec["blocks"]] == [False, True, False]
    assert rec["tool_calls"] == 2 and rec["model"] == "main-model" and rec["sessions"] == ["sess-1"]
    assert rec["turn"] == "agent" and rec["iteration"] == 29 and rec["ended"] == "done" and rec["seconds"] == 61.2
    assert rec["chars"] == sum(len(b["text"]) for b in rec["blocks"]) and "error" not in rec
    assert "a long listing" not in json.dumps(rec) and "ls" not in json.dumps(rec["blocks"])
    assert "cut off mid-stream" not in json.dumps(rec), "what the CLI put into the stream is not what the agent said"
    assert interface.check_record("account", rec) == []
    assert set(rec) <= set(account.RECORD), "the record's keys are the declared ones"


def test_a_credential_shaped_value_is_taken_out_and_a_turn_over_the_limit_keeps_its_ends(monkeypatch):
    said = account.Said("server")
    said.saw(_assistant(_text("the launch has HF_TOKEN=hf_" + "a" * 34 + " in its environment")))
    rec = said.record(None, 1, account.End(account.DONE))
    assert "hf_aaaa" not in rec["blocks"][0]["text"] and rec["redacted"], "a record is no place for a credential"
    assert interface.check_record("account", rec) == []

    monkeypatch.setattr(account, "MAX_CHARS", 100)
    long_ = account.Said("agent")
    for text in ("what I set out to do", "x" * 80, "y" * 80, "what I report"):
        long_.saw(_assistant(_text(text)))
    rec = long_.record(3, 1, account.End(account.DONE))
    assert [b.get("text") for b in rec["blocks"]] == ["what I set out to do", None, None, "what I report"]
    assert [b.get("chars") for b in rec["blocks"]] == [None, 80, 80, None] and rec["left_out"] == 160
    assert interface.check_record("account", rec) == []


def test_how_a_turn_ended_is_read_from_what_ended_it():
    assert account.how_it_ended(None) == ("done", None)
    assert account.how_it_ended(asyncio.CancelledError()) == ("cut", None)
    for told_to_end in (KeyboardInterrupt(), GeneratorExit(), SystemExit(1)):
        assert account.how_it_ended(told_to_end) == ("cut", None), "no Exception: the turn was ended, it did not fail"
    assert account.how_it_ended(RuntimeError("the turn broke\nmore")) == ("error", "RuntimeError: the turn broke\nmore")
    end = account.End(*account.how_it_ended(RuntimeError("the turn broke\nmore")))
    rec = account.Said("critic").record(4, 2, end)
    assert rec["ended"] == "error" and rec["error"] == "RuntimeError: the turn broke" and rec["starts"] == 2
    assert interface.check_record("account", rec) == []


def test_the_turn_loop_writes_a_line_a_turn_however_the_turn_ends(tmp_path, monkeypatch):
    turn_metrics.into(tmp_path, 7)

    async def once(prompt, cwd, allowed_tools, label, asks):
        meter = turn_metrics.current()
        meter.start()
        meter.saw(_assistant(_text(f"{label}: I look at the diff first."), _call()))
        if prompt == "fail":
            raise RuntimeError("the turn broke")
        if prompt == "cut":
            raise asyncio.CancelledError
        meter.saw(_assistant(_text("DECISION: UPHOLD\nREASON: the diff changes one setting, as the claim says")))
        return "done"

    monkeypatch.setattr(claude_loop.turn, "_run_claude_once", once)
    assert asyncio.run(claude_loop._run_claude("go", str(tmp_path), [], label="critic")) == "done"
    with pytest.raises(RuntimeError, match="the turn broke"):
        asyncio.run(claude_loop._run_claude("fail", str(tmp_path), [], label="agent"))

    async def cut():
        with pytest.raises(asyncio.CancelledError):
            await claude_loop._run_claude("cut", str(tmp_path), [], label="bench")
    asyncio.run(cut())
    with turn_metrics.metered(tmp_path):                       # a turn outside an iteration: a trigger skill's
        assert asyncio.run(claude_loop._run_claude("go", str(tmp_path), [], label="trigger:worker-summary")) == "done"

    lines = account.read(tmp_path)
    assert [(r["turn"], r["iteration"], r["ended"]) for r in lines] == [
        ("critic", 7, "done"), ("agent", 7, "error"), ("bench", 7, "cut"), ("trigger:worker-summary", None, "done")]
    assert lines[0]["blocks"][-1]["text"].endswith("as the claim says"), "an uphold's reason is in the session"
    assert lines[1]["error"] == "RuntimeError: the turn broke" and len(lines[1]["blocks"]) == 1
    assert all(interface.check_record("account", r) == [] for r in lines)
    assert account.read(tmp_path, iteration=7, turn="critic") == lines[:1]
    assert metrics.read(tmp_path), "the turn's metrics are written as before"


def test_a_thinking_block_is_passed_over_and_is_no_tool_call():
    """The SDK shows the model's reasoning as a block with ``thinking`` and no ``text``: the account is what the
    agent said, so the block is not kept, and it is not counted as a call."""
    said = account.Said("agent")
    thought = Msg(thinking="First I should look at the profile.", signature="s")
    said.saw(_assistant(thought, _text("I read the profile.")))
    rec = said.record(1, 1, account.End(account.DONE))
    assert [b["text"] for b in rec["blocks"]] == ["I read the profile."] and rec["tool_calls"] == 0
    assert "look at the profile" not in json.dumps(rec)


def test_a_character_that_cannot_be_encoded_costs_the_turn_one_escape_and_not_its_line(tmp_path, capsys):
    """A stream cut inside a character outside the BMP leaves half of a surrogate pair in a block. Written
    strictly, the encoding refused the whole line, and the turn had no account at all."""
    said = account.Said("critic")
    said.saw(_assistant(_text("the reading stands \ud83d and the gate holds")))
    assert account.write(tmp_path, said.record(3, 1, account.End(account.DONE))) is True
    assert capsys.readouterr().err == ""
    raw = (tmp_path / account.FILE).read_bytes().decode("utf-8")              # the file is valid UTF-8
    (rec,) = account.read(tmp_path)
    assert rec["turn"] == "critic" and "the gate holds" in rec["blocks"][0]["text"] and "\\ud83d" in raw


def test_a_line_that_cannot_be_written_is_said_once_and_fails_nothing(tmp_path, capsys):
    blocked = tmp_path / "a-file"
    blocked.write_text("not a directory")
    rec = account.Said("agent").record(1, 1, account.End(account.DONE))
    assert account.write(blocked, rec) is False and account.write(blocked, rec) is False
    assert capsys.readouterr().err.count("account.jsonl could not be written") == 1
    assert account.write(None, rec) is False and account.read(tmp_path / "no-session") == []
    (tmp_path / account.FILE).write_text("not json\n" + json.dumps({"schema": "another/1"}) + "\n")
    assert account.read(tmp_path) == []


def test_a_bench_turn_the_harness_ends_with_its_work_done_is_done_by_the_harness_and_no_cut(tmp_path, monkeypatch):
    turn_metrics.into(tmp_path, 9)
    done = tmp_path / "bench_output.json"

    async def once(prompt, cwd, allowed_tools, label, asks):
        meter = turn_metrics.current()
        meter.start()
        meter.saw(_assistant(_text("The bench runs; I wait for its output.")))
        done.write_text("{}")
        await asyncio.sleep(60)                               # an agent whose wait never ends
        return "never"

    monkeypatch.setattr(claude_loop.turn, "_run_claude_once", once)
    monkeypatch.setattr(claude_loop.bounds, "DONE_POLL_S", 0.01)

    async def bench():
        watch = claude_loop._Watch(done=done, floor_minutes=None, bench_dir=None, company=None)
        return await claude_loop._until_done(claude_loop._run_claude("go", str(tmp_path), [], label="bench"),
                                             watch, since=0.0, grace=0.05)
    assert "the harness ended this turn" in asyncio.run(bench())

    async def capped():
        await asyncio.wait_for(claude_loop._run_claude("go", str(tmp_path), [], label="agent"), timeout=0.05)
    done.unlink()
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(capped())

    lines = account.read(tmp_path)
    assert [(r["turn"], r["ended"], r.get("by")) for r in lines] == [("bench", "done", "harness"),
                                                                     ("agent", "cut", None)]
    assert all(interface.check_record("account", r) == [] for r in lines)
    assert turn_metrics._HARNESS_ENDS is None, "the note is the turn's, and is gone with it"


def test_an_exception_a_caller_was_handling_when_the_turn_began_is_not_the_turn_s(tmp_path, monkeypatch):
    turn_metrics.into(tmp_path, 2)

    async def once(prompt, cwd, allowed_tools, label, asks):
        turn_metrics.current().start()
        return "done"

    monkeypatch.setattr(claude_loop.turn, "_run_claude_once", once)
    try:
        raise ValueError("someone else's")
    except ValueError:
        assert asyncio.run(claude_loop._run_claude("go", str(tmp_path), [], label="agent")) == "done"
    assert [(r["ended"], r.get("error")) for r in account.read(tmp_path)] == [("done", None)]


def test_the_account_is_a_log_a_checkpoint_keeps_the_length_of_and_a_fork_cuts_back(tmp_path):
    from arbor import checkpoints

    assert account.FILE in checkpoints.LOGS, "a fork must not carry what was said after its checkpoint"


def test_an_error_s_text_is_cleaned_as_a_block_s_is():
    """The error's first line was written as the exception gave it: only the blocks were cleaned."""
    key = "ghp_" + "b" * 36
    failed = account.End(account.ERROR, f"RuntimeError: auth failed with {key}\nmore")
    rec = account.Said("agent").record(1, 1, failed)
    assert key not in json.dumps(rec) and rec["error"].startswith("RuntimeError: auth failed with ")
    assert rec["redacted"], "and the line says a value was taken out"
    plain = account.Said("agent").record(1, 1, account.End(account.ERROR, "RuntimeError: the turn broke"))
    assert plain["error"] == "RuntimeError: the turn broke" and "redacted" not in plain


def test_a_credential_across_the_cut_of_an_error_s_line_is_taken_out_whole():
    """The error's line is cleaned whole and cut after. Cut first, a credential that began before the 300th
    character was left too short for its pattern, and its head stayed in the record."""
    key = "made-up-key-" + "k3y" * 6
    plain = "w" * 285
    rec = account.Said("agent").record(1, 1, account.End(account.ERROR, f"{plain} api_key={key}\nmore"))
    assert rec["error"] == f"{plain} <redacted>" and "made-u" not in json.dumps(rec)
    assert rec["redacted"] == ["a key assigned to an API-key name"]
    beyond = account.Said("agent").record(1, 1, account.End(account.ERROR, "w" * 310 + f" api_key={key}"))
    assert beyond["error"] == "w" * 300 and "redacted" not in beyond, "a value past the cut is cut away, not named"


def test_a_file_that_ends_in_half_a_line_does_not_cost_the_next_turn_its_line(tmp_path):
    """A write that was killed, or met a full disk, leaves half a line. The next line was appended to it, and the
    two together were no record: the turn after the fault lost its account."""
    first = account.Said("agent").record(1, 1, account.End(account.DONE))
    assert account.write(tmp_path, first)
    path = tmp_path / account.FILE
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"schema": "arbor.account/1", "turn": "agent", "blocks": [{"text": "cut in the mid')
    assert account.torn(path) and not account.torn(tmp_path / "no-such-file")
    second = account.Said("critic").record(1, 1, account.End(account.DONE))
    assert account.write(tmp_path, second) and not account.torn(path)
    assert [r["turn"] for r in account.read(tmp_path)] == ["agent", "critic"], "the fragment is passed over alone"
    assert account.write(tmp_path, second) and len(account.read(tmp_path)) == 3
    assert path.read_text().count("\n\n") == 0, "no newline is added to a file that ends in one"


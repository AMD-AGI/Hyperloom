# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Decisions (arbor/records/decisions.py): the choices an agent declares, one line each, beside what then happened."""

from __future__ import annotations

import json

import pytest

from arbor import interface
from arbor.records import account, decisions


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(decisions, "_FAILED", {"said": False})
    monkeypatch.setattr(account, "_FAILED", {"said": False})


def _turn(label: str, *texts, iteration: int = 5, sub: tuple = (), **more) -> dict:
    blocks = [
        {"at": "2026-01-02T10:00:00Z", "text": text, **({"sub": True} if i in sub else {})}
        for i, text in enumerate(texts)
    ]
    return {
        "schema": account.SCHEMA,
        "turn": label,
        "iteration": iteration,
        "blocks": blocks,
        "epoch": 1000.0,
        "ended": "done",
        **more,
    }


def test_a_choice_is_a_line_of_its_own_with_a_kind_and_what_was_chosen():
    text = (
        "The traceback is printed at every start.\n"
        'CHOICE: {"kind": "workaround", "subject": "server", "chose": "my wait ignores the plugin traceback", '
        '"because": "it is no crash"}\n'
        "SERVER_READY\n"
        'CHOICE: {"kind": "pick", "subject": "m-admission", "chose": "raise max-num-seqs", '
        '"over": [{"option": "m-moe-prefill.b.s5", "why_not": "held for a quiet node"}], '
        '"expects": {"metric": "tok_s_gpu", "gain_pct": 20}, "evidence": ["F-queue"]}\n'
    )
    found = decisions.parse(text)
    assert [c["kind"] for c in found] == ["workaround", "pick"]
    assert found[0] == {
        "kind": "workaround",
        "chose": "my wait ignores the plugin traceback",
        "subject": "server",
        "because": "it is no crash",
    }
    assert found[1]["over"] == [{"option": "m-moe-prefill.b.s5", "why_not": "held for a quiet node"}]
    assert found[1]["expects"] == {"metric": "tok_s_gpu", "gain_pct": 20} and found[1]["evidence"] == ["F-queue"]


@pytest.mark.parametrize(
    "line",
    [
        'CHOICE: {"kind": "workaround", "chose": "none"',  # not JSON
        'CHOICE: ["workaround", "none"]',  # no object
        'CHOICE: {"kind": "hunch", "chose": "something"}',  # a kind this version lacks
        'CHOICE: {"kind": "workaround"}',  # nothing chosen
        'CHOICE: {"kind": "workaround", "chose": "   "}',
        'CHOICE: {"kind": "verdict", "chose": "UPHOLD"}',  # the critic's decision is the row's
        'I would write CHOICE: {"kind": "workaround", "chose": "none"} here',  # not a line of its own
        'CHOICE: {"kind": ["workaround"], "chose": "x"}',  # a kind that is no word
        'CHOICE: {"kind": {"workaround": 1}, "chose": "x"}',
        "CHOICE: " + "[" * 100_000 + "]" * 100_000,  # nested past what Python reads
    ],
)
def test_a_line_that_is_no_choice_declares_nothing(line):
    assert decisions.parse(line) == []


def test_a_line_written_badly_costs_the_row_none_of_its_other_lines(tmp_path, capsys):
    """A kind that was a list raised inside the parser, and JSON nested too deep raised under it. The booking
    caught that and wrote nothing for the whole row: the other turns' declarations, the line a turn owed and the
    critic's pointer went with it, again at every pass, and nothing said so."""
    deep = '{"a": ' * 100_000 + "1" + "}" * 100_000
    account.write(
        tmp_path,
        _turn(
            "server",
            'CHOICE: {"kind": ["workaround"], "chose": "x"}',
            f'CHOICE: {{"kind": "workaround", "chose": "y", "over": {deep}}}',
            'CHOICE: {"kind": "workaround", "chose": "my wait is longer"}',
        ),
    )
    account.write(tmp_path, _turn("bench", "nothing declared"))
    row = {"iteration": 5, "decision": "KEEP", "started": 900.0, "ts": 1100.0, "critic": {"decision": "UPHOLD"}}
    assert decisions.book(tmp_path, row) == 3
    assert capsys.readouterr().err == ""
    assert [(r["turn"], r["kind"], r["chose"], r["declared"]) for r in decisions.read(tmp_path)] == [
        ("server", "workaround", "my wait is longer", True),
        ("bench", "workaround", "none given", False),
        ("critic", "verdict", "UPHOLD", False),
    ]


def test_a_choice_set_in_bold_or_in_a_code_span_is_read_as_a_verdict_s_line_is():
    for line in (
        '**CHOICE:** {"kind": "workaround", "chose": "none"}',
        '**CHOICE: {"kind": "workaround", "chose": "none"}**',
        '`CHOICE: {"kind": "workaround", "chose": "none"}`',
        '  CHOICE: {"kind": "workaround", "chose": "none"}  ',
    ):
        assert decisions.parse(line) == [{"kind": "workaround", "chose": "none"}], line


def test_a_character_that_cannot_be_encoded_costs_a_row_one_escape_and_not_its_lines(tmp_path, capsys):
    """Half of a surrogate pair in a declared value (a stream cut inside a character) refused the whole write."""
    account.write(tmp_path, _turn("server", 'CHOICE: {"kind": "workaround", "chose": "waited \ud83d longer"}'))
    assert decisions.book(tmp_path, {"iteration": 5, "decision": "KEEP", "ts": 1100.0}) == 1
    assert capsys.readouterr().err == ""
    (tmp_path / decisions.FILE).read_bytes().decode("utf-8")  # the file is valid UTF-8
    assert decisions.read(tmp_path)[0]["chose"].startswith("waited ")


def test_a_declared_value_is_kept_small():
    long_ = decisions.parse(
        "CHOICE: "
        + json.dumps(
            {"kind": "deviate", "chose": "x" * 5000, "because": "y" * 5000, "evidence": [f"F-{i}" for i in range(40)]}
        )
    )[0]
    assert len(long_["chose"]) == len(long_["because"]) == decisions.TEXT_CHARS
    assert len(long_["evidence"]) == decisions.LIST_ITEMS
    # And shallow: what the line's own keys ask for is kept, what lies deeper is said to be there.
    nested = {"option": "a", "why_not": {"detail": {"more": {"still": ["x"]}}}}
    kept = decisions.parse("CHOICE: " + json.dumps({"kind": "pick", "chose": "b", "over": [nested]}))[0]
    assert kept["over"][0]["option"] == "a"
    assert kept["over"][0]["why_not"] == {"detail": {"more": decisions.DEEPER}}


def test_an_iteration_s_lines_are_what_was_declared_what_was_owed_and_the_critic_s_pointer():
    row = {
        "iteration": 5,
        "verdict": "KEEP",
        "cause": None,
        "metric": 421.0,
        "critic": {"decision": "UPHOLD", "reason": "the diff changes one setting, as the claim says"},
    }
    turns = [
        _turn(
            "agent",
            "I look at the queue first.",
            'DONE: m-admission\nCHOICE: {"kind": "deviate", "chose": "went ahead without the ruling"}',
        ),
        _turn("server", "Starting.", 'CHOICE: {"kind": "workaround", "chose": "none"}', "SERVER_READY"),
        _turn("bench", "The bench runs.", 'CHOICE: {"kind": "workaround", "chose": "a reader said so"}', sub=(1,)),
        _turn("critic", "DECISION: UPHOLD\nREASON: the diff changes one setting, as the claim says"),
    ]
    found = decisions.lines(row, turns, now=0)
    assert [(r["turn"], r["kind"], r["chose"], r["declared"]) for r in found] == [
        ("agent", "deviate", "went ahead without the ruling", True),
        ("server", "workaround", "none", True),
        ("bench", "workaround", "none given", False),  # a sub-agent's line is not the turn's declaration
        ("critic", "verdict", "UPHOLD", False),
    ]
    assert found[2]["why"] == "none given" and found[2]["subject"] == "bench"
    assert found[3]["row"] == "critic" and "reason" not in json.dumps(found[3]), "the reason has one source: the row"
    assert all(r["outcome"] == {"verdict": "KEEP", "metric": 421.0} and r["iteration"] == 5 for r in found)
    assert all(set(r) <= set(decisions.RECORD) for r in found), "the lines' keys are the declared ones"

    plain = decisions.lines({"iteration": 6, "verdict": "REVERT", "cause": "no_change"}, [_turn("agent", "nothing")])
    assert plain == [], "an agent's turn owes nothing in this version, and no critic ran"


def test_an_iteration_is_booked_once_from_its_account_and_a_failure_fails_nothing(tmp_path, capsys):
    for turn in (
        _turn("server", 'CHOICE: {"kind": "workaround", "chose": "none"}'),
        _turn("bench", "done"),
        _turn("server", "another iteration's", iteration=6),
    ):
        account.write(tmp_path, turn)
    row = {"iteration": 5, "decision": "KEEP", "verdict": "KEEP", "metric": 300.0, "started": 900.0, "ts": 1100.0}
    assert decisions.book(tmp_path, row) == 2
    assert decisions.book(tmp_path, row) == 0, "written once: a pass that runs again adds nothing"
    assert [(r["turn"], r["declared"], r["row_ts"]) for r in decisions.read(tmp_path)] == [
        ("server", True, 1100.0),
        ("bench", False, 1100.0),
    ]
    assert decisions.read(tmp_path, kind="workaround", iteration=5) == decisions.read(tmp_path)
    assert decisions.book(tmp_path, {"iteration": 6, "decision": "REVERT", "ts": 1200.0}) == 1
    assert decisions.booked(tmp_path) == {(5, 1100.0), (6, 1200.0)}

    assert decisions.book(None, row) == 0 and decisions.book(tmp_path, {"verdict": "KEEP"}) == 0
    blocked = tmp_path / "a-file"
    blocked.write_text("not a directory")
    assert decisions.book(blocked, row) == 0 and decisions.read(blocked) == []
    assert "could not be written" not in capsys.readouterr().err, "no account there: nothing to write, nothing said"


def test_a_pass_books_every_saved_row_once_and_the_lines_are_the_contract_s(tmp_path):
    for turn in (
        _turn("server", 'CHOICE: {"kind": "workaround", "chose": "none"}'),
        _turn(
            "bench",
            'CHOICE: {"kind": "workaround", "subject": "bench", "chose": "ran it twice", '
            '"because": "the first was cut"}',
        ),
        _turn("server", "nothing declared", iteration=6),
    ):
        account.write(tmp_path, turn)
    (tmp_path / "session.json").write_text(
        json.dumps(
            {
                "lessons": [
                    {"iteration": 0, "decision": "BASELINE"},
                    {"note": "a map round's note"},
                    {"iteration": 5, "decision": "NOTE", "ts": 950.0},  # a note carries the running iteration's number
                    {
                        "iteration": 5,
                        "decision": "KEEP",
                        "verdict": "KEEP",
                        "metric": 300.0,
                        "started": 900.0,
                        "ts": 1100.0,
                        "critic": {"decision": "UPHOLD", "reason": "it holds"},
                    },
                    {
                        "iteration": 6,
                        "decision": "INVALID",
                        "verdict": "NOT MEASURED",
                        "cause": "server_failed",
                        "started": 900.0,
                        "ts": 1150.0,
                    },
                ]
            }
        )
    )

    assert decisions.book_saved(tmp_path) == 4
    assert decisions.book_saved(tmp_path) == 0, "a pass that runs again writes nothing twice"
    found = decisions.read(tmp_path)
    assert [(r["iteration"], r["turn"], r["kind"], r["declared"]) for r in found] == [
        (5, "server", "workaround", True),
        (5, "bench", "workaround", True),
        (5, "critic", "verdict", False),
        (6, "server", "workaround", False),
    ]
    assert found[3]["outcome"] == {"verdict": "NOT MEASURED", "cause": "server_failed"}
    assert all(interface.check_record("decision", r) == [] for r in found)
    assert decisions.book_saved(tmp_path / "no-session") == 0
    (tmp_path / "session.json").write_text("not json")
    assert decisions.book_saved(tmp_path) == 0


def test_a_measuring_turn_s_prompt_asks_for_its_workaround_in_a_line_the_parser_reads():
    for label in ("server", "bench"):
        said = decisions.asks(label)
        assert said.count(decisions.TAG) == 2 and f'"subject": "{label}"' in said and "changes no verdict" in said
        example = [line for line in said.splitlines() if line.startswith(decisions.TAG)]
        # The form with its place to fill declares nothing when a turn echoes it; the line that says none does.
        assert [c["chose"] for line in example for c in decisions.parse(line)] == ["none"]
        echoed = _turn(label, "As asked:\n" + said)
        assert [c["chose"] for c in decisions.declared(echoed)] == ["none"]
    assert decisions.asks("critic") == decisions.asks("run:dossier:measure") == ""
    assert set(decisions.OWED) == {"server", "bench"} and set(decisions.OWED.values()) <= set(decisions.KINDS)


def test_an_iteration_run_again_after_a_restore_is_another_row_with_its_own_turns(tmp_path):
    first = _turn("server", 'CHOICE: {"kind": "workaround", "chose": "the first runs"}', epoch=1000.0)
    again = _turn("server", 'CHOICE: {"kind": "workaround", "chose": "the second runs"}', epoch=5000.0)
    for turn in (first, again):
        account.write(tmp_path, turn)
    rows = [{"iteration": 5, "decision": "REVERT", "started": 900.0, "ts": 1100.0}]
    (tmp_path / "session.json").write_text(json.dumps({"lessons": rows}))
    assert decisions.book_saved(tmp_path) == 1
    rows = [{"iteration": 5, "decision": "KEEP", "started": 4900.0, "ts": 5100.0}]  # restored, and run again
    (tmp_path / "session.json").write_text(json.dumps({"lessons": rows}))
    assert decisions.book_saved(tmp_path) == 1
    found = decisions.read(tmp_path)
    assert [(r["chose"], r["outcome"]["verdict"], r["row_ts"]) for r in found] == [
        ("the first runs", "REVERT", 1100.0),
        ("the second runs", "KEEP", 5100.0),
    ]

    untimed = tmp_path / "untimed"
    untimed.mkdir()
    account.write(untimed, _turn("bench", "nothing declared"))
    (untimed / "session.json").write_text(
        json.dumps({"lessons": [{"iteration": 5, "decision": "PROBE"}, {"iteration": 5, "decision": "KEEP"}]})
    )
    assert decisions.book_saved(untimed) == 1 and decisions.book_saved(untimed) == 0
    assert decisions.read(untimed)[0]["outcome"] == {"verdict": "KEEP"}, "of two rows with no time, the last"


def test_a_turn_that_had_no_chance_to_say_its_line_is_not_said_to_have_given_none():
    row = {"iteration": 5, "decision": "KEEP", "ts": 1100.0}
    ended = decisions.lines(row, [_turn("bench", "The bench runs.", by="harness")], now=0)
    cut = decisions.lines(row, [_turn("server", "Starting.", ended="cut")], now=0)
    silent = decisions.lines(row, [_turn("server", "SERVER_READY")], now=0)
    assert [r[0]["why"] for r in (ended, cut, silent)] == [
        "the harness ended the turn",
        "the turn was cut",
        "none given",
    ]
    assert all(r[0]["declared"] is False and r[0]["chose"] == "none given" for r in (ended, cut, silent))


def test_a_checkpoint_keeps_the_decisions_length_and_an_exit_record_books_what_no_pass_followed(tmp_path):
    from arbor import checkpoints, component

    assert decisions.FILE in checkpoints.LOGS
    account.write(tmp_path, _turn("bench", "nothing declared"))
    (tmp_path / "session.json").write_text(
        json.dumps({"iteration": 5, "lessons": [{"iteration": 5, "decision": "KEEP", "started": 900.0, "ts": 1100.0}]})
    )
    component._book_decisions(tmp_path)
    assert [r["turn"] for r in decisions.read(tmp_path)] == ["bench"]
    component._book_decisions(tmp_path / "no-session")  # never raises


def test_an_exit_record_books_the_decisions_once_its_record_is_written(tmp_path, monkeypatch):
    """Through the exit record itself: a verdict row no pass followed has its lines when the command ends, and the
    record a host waits for is on disk before the booking begins (a run being stopped has little time)."""
    from arbor import component

    account.write(tmp_path, _turn("bench", "nothing declared"))
    (tmp_path / "session.json").write_text(
        json.dumps({"iteration": 5, "lessons": [{"iteration": 5, "decision": "KEEP", "started": 900.0, "ts": 1100.0}]})
    )
    written_first, real = [], decisions.book_saved

    def book_saved(session):
        written_first.append((tmp_path / component.EXIT_RECORD).is_file())
        return real(session)

    monkeypatch.setattr(decisions, "book_saved", book_saved)
    rec = component.exit_record(tmp_path, "done", component.Ended(iteration=5, hosted=False, say=lambda _msg: None))
    assert rec["reason"] == "done" and written_first == [True]
    assert [(r["turn"], r["declared"]) for r in decisions.read(tmp_path)] == [("bench", False)]


def test_a_run_asks_its_measuring_turns_for_the_line_and_books_each_pass(tmp_path, monkeypatch):
    """The two ends in a run: the server's and the bench's prompts end with what `asks` says, and the driver books
    the session's decisions where a pass's rows are saved."""
    from pathlib import Path

    from arbor.policy import claude_loop
    from arbor.tests.test_iteration_safety import Turn, run, stub, world

    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit="x = 2")])
    inner, prompts = claude_loop._run_claude, {}

    async def record(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        prompts.setdefault(label, prompt)
        return await inner(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", record)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", record)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", record)
    booked, real = [], decisions.book_saved

    def book_saved(session_dir):
        booked.append(Path(session_dir).resolve())
        return real(session_dir)

    monkeypatch.setattr(decisions, "book_saved", book_saved)
    assert run(cfg, 1) == 0
    for label in ("server", "bench"):
        assert prompts[label].endswith(decisions.asks(label)) and decisions.asks(label), label
    assert booked and set(booked) == {session.resolve()}, "the pass's rows are booked where they are saved"


def test_whatever_fails_inside_a_booking_fails_nothing_and_is_said_once(tmp_path, monkeypatch, capsys):
    """Not only a file that cannot be written: a fault of the booking's own is caught the same way."""
    account.write(tmp_path, _turn("bench", "nothing declared"))
    row = {"iteration": 5, "decision": "KEEP", "ts": 1100.0}

    def broken(*_a, **_k):
        raise RuntimeError("a fault of ours")

    monkeypatch.setattr(decisions, "lines", broken)
    assert decisions.book(tmp_path, row) == 0 and decisions.book(tmp_path, row) == 0
    assert capsys.readouterr().err.count("could not be written") == 1


def test_a_choice_a_turn_states_twice_is_one_decision():
    line = 'CHOICE: {"kind": "workaround", "subject": "bench", "chose": "waited on the output file"}'
    other = 'CHOICE: {"kind": "workaround", "subject": "bench", "chose": "ran it once more"}'
    turn = _turn("bench", "The bench ran.\n" + line, "METRIC: 303.5\n" + line + "\n" + other)
    assert [c["chose"] for c in decisions.declared(turn)] == ["waited on the output file", "ran it once more"]
    found = decisions.lines({"iteration": 5, "decision": "KEEP", "ts": 1100.0}, [turn], now=0)
    assert [r["chose"] for r in found] == ["waited on the output file", "ran it once more"]


def test_a_turn_owes_what_its_prompt_asked_and_the_prompt_says_so_by_the_line_s_form():
    form = decisions.asks("agent")
    assert form.count(decisions.TAG) == 1 and '"kind": "pick"' in form, "the line's form alone: the loop words it"
    assert decisions.asked_in("Do the work.\n" + form) == ["pick"]
    assert decisions.asked_in("Start it." + decisions.asks("server")) == ["workaround"]
    assert decisions.asked_in(form + decisions.asks("bench") + form) == ["pick", "workaround"]
    quoted = (
        'What the last iteration said:\nCHOICE: {"kind": "pick", "subject": "m-admission", '
        '"chose": "raise max-num-seqs"}\n'
    )
    assert decisions.asked_in(quoted) == [] and decisions.asked_in("") == [] and decisions.asked_in(None) == []
    assert decisions.asked_in('CHOICE: {"kind": "verdict", "chose": "<uphold or not>"}') == [], "never the critic's"

    said = account.Said("agent")
    assert "asked" not in said.record(5, 1, account.End("done"))
    said.asked = decisions.asked_in(form)
    line = said.record(5, 2, account.End("done"))
    assert line["asked"] == ["pick"] and line["starts"] == 2, "the turn's, however often it was started"
    assert interface.check_record("account", line) == []

    assert decisions.owes({"turn": "agent", "asked": ["pick"]}) == ["pick"]
    assert decisions.owes({"turn": "agent"}) == [] and decisions.owes({"turn": "agent", "asked": []}) == []
    assert decisions.owes({"turn": "server"}) == ["workaround"], "a line written before the key: by its label"
    assert decisions.owes({"turn": "server", "asked": []}) == [], "a server turn whose prompt asked nothing"
    assert decisions.owes({"turn": "agent", "asked": ["verdict", "hunch", "pick"]}) == ["pick"]


def test_a_pick_is_noted_when_none_is_given_and_held_against_what_the_change_names():
    ids = ["m-admission", "m-moe", "m-moe-prefill"]
    row = {
        "iteration": 5,
        "decision": "KEEP",
        "cause": "above_bar",
        "metric": 104.0,
        "change": "m-moe-prefill: the prefill's expert kernel takes the batch in one call",
        "findings": ["F-9"],
    }
    pick = (
        'CHOICE: {"kind": "pick", "subject": "%s", "chose": "one call for the batch", "because": "the profile", '
        '"expects": {"metric": "tok_s", "gain_pct": 3}}'
    )

    none = decisions.lines(row, [_turn("agent", "INTENT: WIN\nDONE: done", asked=["pick"])], now=0, ids=ids)
    assert [(d["kind"], d["declared"], d.get("subject"), d["chose"], d["why"]) for d in none] == [
        ("pick", False, "m-moe-prefill", "none given", "none given")
    ], "about what the change then named"
    assert decisions.lines(row, [_turn("agent", "DONE: done")], now=0, ids=ids) == [], "not asked: nothing owed"
    assert (
        "subject"
        not in decisions.lines(
            {**row, "change": "a change that names no id"}, [_turn("agent", "DONE", asked=["pick"])], now=0, ids=ids
        )[0]
    )

    kept = decisions.lines(row, [_turn("agent", pick % "m-moe-prefill", asked=["pick"])], now=0, ids=ids)
    assert [(d["kind"], d["declared"]) for d in kept] == [("pick", True)]
    assert kept[0]["expects"] == {"metric": "tok_s", "gain_pct": 3} and kept[0]["outcome"]["verdict"] == "KEEP"
    for d in none + kept:
        assert interface.check_record("decision", d) == [], d

    left = decisions.lines(row, [_turn("agent", pick % "m-admission", asked=["pick"])], now=0, ids=ids)
    assert [(d["kind"], d["declared"]) for d in left] == [("pick", True), ("deviate", False)]
    assert left[1]["subject"] == "m-moe-prefill" and "m-admission" in left[1]["why"]
    assert interface.check_record("decision", left[1]) == []
    more = {**row, "change": "m-admission and m-moe-prefill: both"}
    assert [
        d["kind"] for d in decisions.lines(more, [_turn("agent", pick % "m-admission", asked=["pick"])], now=0, ids=ids)
    ] == ["pick"], "citing more than was picked is none"
    for subject, change in (("a thing that is no id", row["change"]), ("m-admission", "a change that names no id")):
        assert [
            d["kind"]
            for d in decisions.lines(
                {**row, "change": change}, [_turn("agent", pick % subject, asked=["pick"])], now=0, ids=ids
            )
        ] == ["pick"], "nothing to hold it against"
    assert [d["kind"] for d in decisions.lines(row, [_turn("agent", pick % "m-admission", asked=["pick"])], now=0)] == [
        "pick"
    ], "no map to read"


def test_booking_reads_the_map_s_ids_from_the_session(tmp_path):
    (tmp_path / "directions.json").write_text(json.dumps({"directions": [{"id": "m-admission"}, {"id": "m-moe"}, 7]}))
    assert decisions.map_ids(tmp_path) == ["m-admission", "m-moe"]
    assert decisions.map_ids(tmp_path / "none") == []
    (tmp_path / "directions.json").write_text("not json")
    assert decisions.map_ids(tmp_path) == []


def test_a_run_that_aborts_books_its_rows_before_it_ends(tmp_path, monkeypatch):
    """The driver's other booking: a pass that fails until the run aborts returns at once, past the booking a pass
    ends with, so the rows saved until then are booked there, before the command's end writes its exit record."""
    from pathlib import Path

    from arbor import component
    from arbor.tests.test_component_mode import _run, _world

    cfg, _, session, _ = _world(tmp_path)

    def broken(config_path, arbor_root, session_dir, iteration):
        raise TypeError("a fault of the harness's own")

    monkeypatch.setattr("arbor.driver.run_iteration", broken)
    seen, real = [], decisions.book_saved

    def book_saved(session_dir):
        at = Path(session_dir)
        seen.append(((at / "ABORTED.md").exists(), (at / component.EXIT_RECORD).exists()))
        return real(session_dir)

    monkeypatch.setattr(decisions, "book_saved", book_saved)
    assert _run(cfg) == 0
    assert (session / "ABORTED.md").exists()
    assert (True, False) in seen, f"no booking between the abort and the exit record: {seen}"


def test_a_row_that_takes_back_an_earlier_keep_has_no_lines_of_its_own(tmp_path):
    """A retraction is a second KEEP row under the running iteration's number, with a time of its own and no start.
    It was booked as another row of the iteration: the iteration's lines were written again, beside KEEP, for an
    iteration that reverted."""
    import time

    from arbor.state import CampaignState, Recorded

    state = CampaignState()
    state.iteration_started = time.time() - 60  # the iteration began a minute ago
    state.record("REVERT", Recorded(iteration=7, change="m-x: a change that lost", tier="config", metric=90.0))
    state.record_retraction(7, {"iteration": 4, "keep": 1, "finding": "F-9"}, "took back iteration 4's KEEP")
    rows = [r for r in state.lessons if r.get("iteration") == 7 and r.get("decision") in decisions.VERDICTS]
    assert [(r["decision"], bool(r.get("retracts")), "started" in r) for r in rows] == [
        ("REVERT", False, True),
        ("KEEP", True, False),
    ], "the retraction row has a time of its own and no start"
    account.write(
        tmp_path,
        _turn(
            "server",
            'CHOICE: {"kind": "workaround", "chose": "my wait is longer"}',
            iteration=7,
            epoch=time.time() - 40,
        ),
    )
    account.write(tmp_path, _turn("bench", "nothing declared", iteration=7, epoch=time.time() - 20))
    (tmp_path / "session.json").write_text(json.dumps({"lessons": state.lessons}, default=str))
    assert decisions.book_saved(tmp_path) == 2 and decisions.book_saved(tmp_path) == 0
    assert [(d["turn"], d["declared"], d["outcome"]["verdict"]) for d in decisions.read(tmp_path)] == [
        ("server", True, "REVERT"),
        ("bench", False, "REVERT"),
    ]

    # The general case: of an iteration's rows, one with no start of its own has no lines beside one that has.
    other = tmp_path / "other"
    other.mkdir()
    account.write(other, _turn("bench", "nothing declared"))
    (other / "session.json").write_text(
        json.dumps(
            {
                "lessons": [
                    {"iteration": 5, "decision": "REVERT", "started": 900.0, "ts": 1100.0},
                    {"iteration": 5, "decision": "KEEP", "ts": 1150.0},
                ]
            }
        )
    )
    assert decisions.book_saved(other) == 1
    assert [d["outcome"]["verdict"] for d in decisions.read(other)] == ["REVERT"]


@pytest.mark.parametrize(
    "given, kept",
    [
        ('"evidence": "server.log line 40"', {"evidence": ["server.log line 40"]}),  # what an agent will write
        ('"evidence": ["F-1", 7, {"a": 1}, ""]', {"evidence": ["F-1", "7"]}),
        ('"because": ["a", "b"]', {"because": "a; b"}),
        ('"because": {"a": 1}', {}),
        ('"subject": 3', {"subject": "3"}),
        ('"subject": ["m-1"]', {"subject": "m-1"}),
        ('"over": "the other one"', {"over": [{"option": "the other one"}]}),
        ('"over": {"option": "m-2", "why_not": "later"}', {"over": [{"option": "m-2", "why_not": "later"}]}),
        ('"over": ["m-2", 3, {"option": "m-3"}]', {"over": [{"option": "m-2"}, {"option": "m-3"}]}),
        ('"expects": "about 3%"', {"expects": {"shows": "about 3%"}}),
        ('"expects": 3', {"expects": {"shows": "3"}}),
        ('"expects": ["a"]', {}),
        ('"subject": true, "because": null, "over": [], "evidence": {}', {}),
    ],
)
def test_an_optional_key_of_another_type_is_put_into_the_record_s_or_left_out(given, kept):
    """The harness wrote what the agent gave, in the agent's type, and the line then failed the record's own schema
    (`"evidence"` as one string is what an agent writes). Every line written is a record."""
    text = 'CHOICE: {"kind": "workaround", "chose": "x", %s}' % given
    (choice,) = decisions.parse(text)
    assert choice == {"kind": "workaround", "chose": "x", **kept}
    row = {"iteration": 5, "decision": "KEEP", "ts": 1100.0}
    for line in decisions.lines(row, [_turn("server", text)], now=0):
        assert interface.check_record("decision", line) == [], line


@pytest.mark.parametrize("ch", ["\u2028", "\u2029", "\x85"])
def test_a_line_separator_inside_what_an_agent_said_loses_neither_the_turn_nor_its_choices(tmp_path, ch):
    """The files hold these three characters raw inside a string, and str.splitlines breaks a line at each: the
    turn's account line was read as two halves and passed over, its choices with it, and a decision line that held
    one was never seen as written and was written again at every pass."""
    said = f"The wait is longer.{ch}It ends when the port answers.\nCHOICE: " + json.dumps(
        {"kind": "workaround", "chose": f"my wait{ch}is longer"}, ensure_ascii=False
    )
    written = [account.write(tmp_path, turn) for turn in (_turn("server", said), _turn("bench", "plain"))]
    assert written == [True, True]
    assert [t["turn"] for t in account.read(tmp_path)] == ["server", "bench"]
    assert account.read(tmp_path)[0]["blocks"][0]["text"] == said
    assert decisions.parse(said) == [{"kind": "workaround", "chose": f"my wait{ch}is longer"}]
    row = {"iteration": 5, "decision": "KEEP", "started": 900.0, "ts": 1100.0}
    (tmp_path / "session.json").write_text(json.dumps({"lessons": [row]}))
    assert decisions.book_saved(tmp_path) == 2
    assert decisions.book_saved(tmp_path) == 0, "a row whose line holds the character is seen as written"
    assert [(d["turn"], d["declared"]) for d in decisions.read(tmp_path)] == [("server", True), ("bench", False)]


def test_a_pass_reads_the_account_once_and_a_sigterm_s_handler_books_nothing(tmp_path, monkeypatch):
    """A row with no lines is looked at again every pass. Read once for each such row, a long campaign's account
    cost seconds a pass; and the same booking ran in the SIGTERM handler, before its watchdog was armed."""
    from arbor import component

    account.write(tmp_path, _turn("agent", "nothing owed", iteration=5))
    rows = [{"iteration": i, "decision": "PROBE", "started": 900.0 + i, "ts": 1100.0 + i} for i in range(1, 41)]
    (tmp_path / "session.json").write_text(json.dumps({"lessons": rows}))
    reads, real = [], account.read

    def read(session_dir, **kw):
        reads.append(kw)
        return real(session_dir, **kw)

    monkeypatch.setattr(account, "read", read)
    assert decisions.book_saved(tmp_path) == 0 and reads == [{}], "forty rows with no lines: one read of the account"
    assert decisions.book_saved(tmp_path) == 0 and len(reads) == 2

    booked = []
    monkeypatch.setattr(decisions, "book_saved", lambda session: booked.append(session) or 0)
    # The signal's handler writes the exit record and books nothing; once the pass has unwound, the record is
    # written again (`terminated`) and that one books, the cut pass's row included.
    run = component.Standalone({}, tmp_path)
    monkeypatch.setattr(run, "_arm", lambda code: None)
    monkeypatch.setattr("arbor.execute.preflight.signal_own_server", lambda path: None)
    with pytest.raises(component.Terminated):
        run._on_sigterm(15, None)
    assert booked == [] and (tmp_path / component.EXIT_RECORD).exists()
    monkeypatch.setattr(run, "_book_stopped", lambda: None)
    monkeypatch.setattr(run, "_server_after_sigterm", lambda: "stopped")
    monkeypatch.setattr(run, "close", lambda: None)
    run.terminated()
    assert len(booked) == 1, "after the unwinding: booked, as at any command's end"
    component.exit_record(tmp_path, "done", component.Ended(iteration=5, hosted=False, say=lambda _msg: None))
    assert len(booked) == 2


def test_a_line_written_nearly_right_is_read_and_one_that_cannot_be_is_said_to_have_failed():
    """A turn that wrote its line in a list, in a quote, or with a full stop after it was booked as having given
    none; so was one whose JSON ran over several lines. The first three are read. The last cannot be, and the
    harness's line then says a line was written and did not parse, which is not the same as silence."""
    line = 'CHOICE: {"kind": "workaround", "chose": "my wait is longer"}'
    for said in (
        "- " + line,
        "* " + line,
        "> " + line,
        "1. " + line,
        "- **" + line + "**",
        line + ".",
        "> `" + line + "`",
    ):
        assert decisions.parse(said) == [{"kind": "workaround", "chose": "my wait is longer"}], said
    assert decisions.parse("I would write " + line + " here") == [], "still a line of its own"

    row = {"iteration": 5, "decision": "KEEP", "ts": 1100.0}
    spread = 'CHOICE: {\n  "kind": "workaround",\n  "chose": "my wait is longer"\n}'
    for text, why in (
        (spread, decisions.UNPARSED),
        ('CHOICE: {"kind": "hunch", "chose": "x"}', decisions.UNPARSED),
        ("SERVER_READY", "none given"),
        ("As asked:" + decisions.asks("server"), None),
    ):
        found = decisions.lines(row, [_turn("server", text)], now=0)
        if why is None:  # the form echoed holds a real line too: "chose": "none"
            assert [(d["declared"], d["chose"]) for d in found] == [(True, "none")]
            continue
        assert [(d["declared"], d["why"]) for d in found] == [(False, why)], text
        assert interface.check_record("decision", found[0]) == []
    cut = decisions.lines(row, [_turn("server", spread, ended="cut")], now=0)
    assert cut[0]["why"] == decisions.UNPARSED, "it did write one: said before that it was cut"


def test_a_number_that_is_no_number_is_written_as_its_text(tmp_path):
    """Python reads `NaN` and `Infinity` where JSON has neither, and wrote them back bare: a strict reader (jq, a
    browser) then refuses that line of the file."""
    text = 'CHOICE: {"kind": "pick", "chose": "x", "expects": {"metric": "tok_s", "gain_pct": NaN, "top": Infinity}}'
    assert decisions.parse(text)[0]["expects"] == {"metric": "tok_s", "gain_pct": "nan", "top": "inf"}
    account.write(tmp_path, _turn("agent", text))
    assert decisions.book(tmp_path, {"iteration": 5, "decision": "KEEP", "ts": 1100.0}) == 1
    raw = (tmp_path / decisions.FILE).read_text()
    assert "NaN" not in raw and "Infinity" not in raw
    json.loads(raw, parse_constant=lambda name: (_ for _ in ()).throw(ValueError(name)))


def test_an_iteration_owes_one_pick_however_many_turns_it_took():
    """A turn's bound ends a proposing turn and the iteration goes on in the next, which is sent the whole prompt:
    each of them is asked. The pick is the iteration's: one line, the declared one where a turn declared it, and
    one of the harness's where none did. A turn that was cut is not booked as a pick withheld beside it."""
    ids = ["m-admission", "m-moe"]
    row = {"iteration": 5, "decision": "KEEP", "cause": "above_bar", "metric": 104.0, "change": "m-moe: one call"}
    pick = 'CHOICE: {"kind": "pick", "subject": "m-moe", "chose": "one call for the batch", "because": "the profile"}'
    cut = _turn("agent", "reading the profile", asked=["pick"], ended="cut")
    cut_too = _turn("agent", "still reading", asked=["pick"], ended="cut")

    said = decisions.lines(row, [cut, cut_too, _turn("agent", pick, asked=["pick"])], now=0, ids=ids)
    assert [(d["kind"], d["declared"]) for d in said] == [("pick", True)]
    first = decisions.lines(
        row,
        [_turn("agent", pick, asked=["pick"], ended="cut"), _turn("agent", "INTENT: WIN", asked=["pick"])],
        now=0,
        ids=ids,
    )
    assert [(d["kind"], d["declared"]) for d in first] == [("pick", True)], "declared in the turn that was cut"

    none = decisions.lines(row, [cut, cut_too, _turn("agent", "INTENT: WIN", asked=["pick"])], now=0, ids=ids)
    assert [(d["kind"], d["declared"], d["why"]) for d in none] == [("pick", False, "none given")], (
        "one line, the last asked turn's"
    )
    only_cut = decisions.lines(row, [cut, cut_too], now=0, ids=ids)
    assert [(d["kind"], d["declared"], d["why"]) for d in only_cut] == [("pick", False, decisions.CUT)]
    # A measuring turn's workaround stays its own turn's: two server turns are two lines.
    twice = decisions.lines(row, [_turn("server", "SERVER_READY"), _turn("server", "SERVER_READY")], now=0, ids=ids)
    assert [(d["kind"], d["turn"]) for d in twice] == [("workaround", "server")] * 2


def test_a_pass_books_a_pick_against_the_session_s_map(tmp_path):
    """The map's ids reach the booking of a pass: a pick the change names none of gets its deviate line there, as
    it does where the lines are made by hand."""
    from arbor import directions

    (tmp_path / directions.FILE).write_text(json.dumps({"directions": [{"id": "m-admission"}, {"id": "m-moe"}]}))
    assert decisions.map_ids(tmp_path) == ["m-admission", "m-moe"]
    row = {
        "iteration": 5,
        "decision": "KEEP",
        "verdict": "KEEP",
        "metric": 104.0,
        "change": "m-moe: one call",
        "started": 990.0,
        "ts": 1010.0,
    }
    (tmp_path / "session.json").write_text(json.dumps({"lessons": [row]}))
    pick = 'CHOICE: {"kind": "pick", "subject": "m-admission", "chose": "raise the cap", "because": "the queue"}'
    with open(tmp_path / account.FILE, "w", encoding="utf-8") as f:
        f.write(json.dumps(_turn("agent", pick, asked=["pick"])) + "\n")
    assert decisions.book_saved(tmp_path) == 2
    assert [(d["kind"], d["declared"]) for d in decisions.read(tmp_path)] == [("pick", True), ("deviate", False)]


def test_two_turns_of_an_iteration_that_each_declare_a_pick_each_have_their_line():
    """A turn that was cut had declared its pick, and the turn that went on declared another. Both are what the
    agent said, in the order it said them; the one the change then names none of gets its deviate line, as any
    pick does, so a reader can tell which the iteration worked. A line that did not parse stays text in the
    account: the harness's own line is for an iteration that has no pick at all."""
    ids = ["m-admission", "m-moe"]
    row = {"iteration": 5, "decision": "KEEP", "cause": "above_bar", "metric": 104.0, "change": "m-moe: one call"}
    pick = 'CHOICE: {"kind": "pick", "subject": "%s", "chose": "%s", "because": "the profile"}'
    first = _turn("agent", pick % ("m-admission", "raise the cap"), asked=["pick"], ended="cut")
    last = _turn("agent", pick % ("m-moe", "one call for the batch"), asked=["pick"])

    both = decisions.lines(row, [first, last], now=0, ids=ids)
    assert [(d["kind"], d["declared"], d.get("subject")) for d in both] == [
        ("pick", True, "m-admission"),
        ("deviate", False, "m-moe"),
        ("pick", True, "m-moe"),
    ]
    same = decisions.lines(
        row, [_turn("agent", pick % ("m-moe", "one call"), asked=["pick"], ended="cut"), last], now=0, ids=ids
    )
    assert [(d["kind"], d["declared"], d.get("subject")) for d in same] == [
        ("pick", True, "m-moe"),
        ("pick", True, "m-moe"),
    ], "said twice, kept twice: the record is what was said"
    garbled = _turn("agent", 'CHOICE: {"kind": "pick", "subject": "m-moe", "chose":', asked=["pick"], ended="cut")
    assert decisions.unsaid(garbled) == decisions.UNPARSED
    assert [(d["kind"], d["declared"]) for d in decisions.lines(row, [garbled, last], now=0, ids=ids)] == [
        ("pick", True)
    ], "the iteration has its pick: nothing is written for the line that did not parse"
    assert [(d["kind"], d["declared"], d["why"]) for d in decisions.lines(row, [garbled], now=0, ids=ids)] == [
        ("pick", False, decisions.UNPARSED)
    ], "with no pick at all, the harness's line says why"

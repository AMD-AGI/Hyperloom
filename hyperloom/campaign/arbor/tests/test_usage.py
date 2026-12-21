# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What an iteration used is on its row (``used``), and ``arbor usage`` sets it beside the verdicts."""

from __future__ import annotations

import asyncio
import json
import types
from pathlib import Path

from arbor import interface, version
from arbor.records import usage
from arbor.policy import claude_loop
from arbor.tests.fake_agent import FakeSDK, Msg, Tool
from arbor.tests.test_iteration_exits import CLEAN, Turn, rows, run, stub, world


# ── the collector ─────────────────────────────────────────────────────────────────────────────────────────────────


def _turns(**folders) -> usage.Turns:
    turns = usage.Turns(folders={name: list(where) for name, where in folders.items()})
    turns.given(["kernels", "dossier:read", "knowledge:search"])
    return turns


def test_a_skill_call_counts_once_by_the_name_the_pack_loads_in_order_of_first_use():
    turns = _turns()
    turns.saw("Skill", {"skill": "dossier:read"})
    turns.saw("Skill", {"command": "/kernels the attention path"})
    turns.saw("Skill", {"skill": "dossier:read"})
    turns.saw("Bash", {"command": "ls"})
    assert turns.skills == ["dossier:read", "kernels"]


def test_a_read_of_a_skill_s_file_counts_and_a_read_of_anything_else_does_not():
    turns = _turns(
        kernels=["/arbor/.claude/skills/kernels"],
        **{"dossier:read": ["/arbor/.claude/skills/dossier/read", "/session/plugins/dossier/skills/read"]},
    )
    turns.saw("Read", {"file_path": "/workspace/serve.py"})
    assert turns.skills == []
    turns.saw("Read", {"file_path": "/session/plugins/dossier/skills/read/SKILL.md"})
    turns.saw("Read", {"file_path": "/arbor/.claude/skills/kernels/reference/gemm.md"})
    assert turns.skills == ["dossier:read", "kernels"]


def test_a_skill_the_turn_was_not_given_is_not_counted():
    # The Skill tool refuses a skill outside the turn's list, and a read of its file is a read of a file.
    turns = usage.Turns(folders={"profiler": ["/arbor/.claude/skills/profiler"]})
    turns.given(["kernels"])
    turns.saw("Skill", {"skill": "profiler"})
    turns.saw("Read", {"file_path": "/arbor/.claude/skills/profiler/SKILL.md"})
    assert turns.skills == []


def test_a_family_s_skill_is_looked_for_in_the_plugin_built_for_the_session(monkeypatch, tmp_path):
    from arbor import skillcheck

    found = {
        "kernels": types.SimpleNamespace(path=tmp_path / "kernels"),
        "dossier:read": types.SimpleNamespace(path=tmp_path / "dossier" / "read"),
    }
    monkeypatch.setattr(skillcheck, "find", lambda root: found)
    got = usage.folders_of(tmp_path, [str(tmp_path / "plugins" / "dossier"), str(tmp_path / "plugins" / "other")])
    assert got["kernels"] == [str(tmp_path / "kernels")]
    assert got["dossier:read"] == [
        str(tmp_path / "dossier" / "read"),
        str(tmp_path / "plugins" / "dossier" / "skills" / "read"),
    ]

    def broken(root):
        raise ValueError("a skill's metadata does not parse")

    monkeypatch.setattr(skillcheck, "find", broken)
    assert usage.folders_of(tmp_path) == {}, "a row is not held back by a skill's metadata"


# ── the knowledge calls ───────────────────────────────────────────────────────────────────────────────────────────


def _log(session: Path, *recs: dict) -> None:
    (session / "knowledge").mkdir(parents=True, exist_ok=True)
    with (session / "knowledge" / "queries.jsonl").open("a") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
        f.write("not json\n")


def test_the_knowledge_calls_are_the_iteration_s_by_verb_with_the_refused_apart(tmp_path):
    _log(
        tmp_path,
        {"iteration": 3, "verb": "find", "query": "gemm"},
        {"iteration": 3, "verb": "find", "query": "moe"},
        {"iteration": 3, "verb": "get", "query": "page"},
        {"iteration": 3, "verb": "find", "query": "x", "refused": True},
        {"iteration": 4, "verb": "ask", "query": "why"},
        {"iteration": None, "verb": "find", "query": "by hand"},
        {"iteration": 3, "verb": "sources"},
    )
    assert usage.knowledge(tmp_path, 3) == {"find": 2, "get": 1, "refused": 1}
    assert usage.knowledge(tmp_path, 4) == {"ask": 1}
    assert usage.knowledge(tmp_path, 5) == {} and usage.knowledge(tmp_path / "none", 3) == {}


def test_the_row_s_note_leaves_out_what_is_empty_and_is_none_for_nothing(tmp_path):
    assert usage.note([], tmp_path, 1) is None
    assert usage.note(["kernels"], tmp_path, 1) == {"skills": ["kernels"]}
    _log(tmp_path, {"iteration": 1, "verb": "find", "query": "gemm"})
    assert usage.note([], tmp_path, 1) == {"knowledge": {"find": 1}}
    assert usage.note(["kernels"], tmp_path, 1) == {"skills": ["kernels"], "knowledge": {"find": 1}}


# ── the turn ──────────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_turn_notes_the_main_agent_s_calls_and_not_a_sub_agent_s(monkeypatch):
    steps = [
        Msg("reading", Tool("Skill", skill="kernels")),
        Msg(Tool("Skill", skill="hardware"), parent="toolu_1"),  # inside a sub-agent
        Msg(Tool("Read", file_path="/skills/dossier/read/SKILL.md"), "DONE: x"),
    ]
    FakeSDK(monkeypatch, [steps, steps], without=("env",))
    uses = usage.Turns(folders={"dossier:read": ["/skills/dossier/read"]})
    uses.given(["kernels", "hardware", "dossier:read"])
    out = asyncio.run(claude_loop._run_claude("p", "/tmp", ["Bash"], label="agent", asks=claude_loop._Asks(uses=uses)))
    assert "DONE: x" in out and uses.skills == ["kernels", "dossier:read"]
    # A turn with nothing to fill runs as it always did.
    assert "DONE: x" in asyncio.run(claude_loop._run_claude("p", "/tmp", ["Bash"], label="agent"))


# ── the row ───────────────────────────────────────────────────────────────────────────────────────────────────────


def _using(monkeypatch, at: int, skills=(), calls=(), raises: BaseException | None = None):
    """The stubbed agent turn of iteration ``at`` uses ``skills`` and makes the knowledge ``calls``."""
    stubbed = claude_loop._run_claude
    seen = {"n": 0}

    async def run_claude(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        if label == "agent":
            seen["n"] += 1
            if seen["n"] == at:
                asks.uses.given(skills)
                for name in skills:
                    asks.uses.saw("Skill", {"skill": name})
                _log(seen["session"], *({"iteration": at, "verb": verb, "query": "q"} for verb in calls))
                if raises is not None:
                    raise raises
        return await stubbed(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", run_claude)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", run_claude)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", run_claude)
    return seen


def test_a_row_says_what_its_turn_used_and_one_that_used_nothing_says_nothing(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [CLEAN, Turn()])
    _using(monkeypatch, 2, skills=["kernels", "dossier:read"], calls=["find", "find", "get"])["session"] = session
    assert run(cfg, 2) == 0
    assert usage.KEY not in rows(session, 1)[-1], "absent, never an empty object"
    assert rows(session, 2)[-1]["used"] == {"skills": ["kernels", "dossier:read"], "knowledge": {"find": 2, "get": 1}}


def test_a_turn_that_did_not_end_still_says_what_it_used(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [CLEAN, Turn()])
    _using(monkeypatch, 2, skills=["kernels"], calls=["ask"], raises=RuntimeError("the agent died"))["session"] = (
        session
    )
    assert run(cfg, 2) == 0
    row = rows(session, 2)[-1]
    assert row["verdict"] == "NO_CANDIDATE" and row["used"] == {"skills": ["kernels"], "knowledge": {"ask": 1}}


# ── the reader ────────────────────────────────────────────────────────────────────────────────────────────────────


def _session(tmp_path: Path) -> Path:
    lessons = [
        {"iteration": 0, "decision": "BASELINE"},
        {
            "iteration": 1,
            "decision": "KEEP",
            "verdict": "KEEP",
            "cause": "gain",
            "intent": "WIN",
            "used": {"skills": ["kernels", "dossier:read"], "knowledge": {"find": 3, "refused": 1}},
            "skills_owed": [{"skill": "kernels", "why": "first", "state": "used"}],
        },
        {"iteration": 1, "decision": "NOTE", "used": {"skills": ["never read"]}},
        {"iteration": 2, "decision": "REVERT", "verdict": "REVERT", "cause": "no_gain", "intent": "WIN"},
        {
            "iteration": 3,
            "decision": "REVERT",
            "verdict": "REVERT",
            "cause": "no_gain",
            "intent": "WIN",
            "used": {"skills": ["kernels"]},
        },
        {"iteration": 3, "decision": "ROUND_AB"},
        {
            "iteration": 4,
            "decision": "INVALID",
            "verdict": "NOT_MEASURED",
            "cause": "server_dead",
            "used": {"knowledge": {"ask": 1}},
        },
    ]
    (tmp_path / "session.json").write_text(json.dumps({"lessons": lessons}))
    return tmp_path


def test_the_report_sets_what_each_iteration_used_beside_its_verdict_and_sums_by_verdict(tmp_path):
    doc = usage.report(_session(tmp_path))
    assert doc["schema"] == "arbor.usage/1" == interface.USAGE_SCHEMA and set(doc) == set(usage.FIELDS)
    assert interface.check_record("usage", doc) == [], "the answer validates against the contract's schema"
    assert doc["interface"] == interface.ID and doc["arbor"] == version.provenance()
    assert [r["iteration"] for r in doc["iterations"]] == [1, 2, 3, 4], "an iteration once; no note, no round's row"
    first = doc["iterations"][0]
    assert first["skills"] == ["kernels", "dossier:read"] and first["knowledge"] == {"find": 3, "refused": 1}
    assert first["owed"] == {"kernels": "used"} and doc["iterations"][1]["skills"] == []
    assert doc["by_verdict"] == {
        "KEEP": {"iterations": 1, "with_skills": 1, "with_knowledge": 1, "with_nothing": 0, "knowledge_calls": 3},
        "REVERT": {"iterations": 2, "with_skills": 1, "with_knowledge": 0, "with_nothing": 1, "knowledge_calls": 0},
        "NOT_MEASURED": {
            "iterations": 1,
            "with_skills": 0,
            "with_knowledge": 1,
            "with_nothing": 0,
            "knowledge_calls": 1,
        },
    }
    assert doc["by_skill"] == {
        "kernels": {"iterations": 2, "owed": 1, "by_verdict": {"KEEP": 1, "REVERT": 1}},
        "dossier:read": {"iterations": 1, "owed": 0, "by_verdict": {"KEEP": 1}},
    }


def _lane(session: Path) -> None:
    """Iterations 1 to 3 were a lane's: S1 passed, S3 failed (declared a pass), then passed; the first two are in
    what the lane keeps between stretches, the last two in a stretch in flight."""
    (session / "kernel_lane").mkdir()
    (session / "kernel_lane" / "m-x.json").write_text(
        json.dumps(
            {
                "rewrite": "m-x",
                "items": [
                    {
                        "id": "m-x.s1",
                        "stage": "S1",
                        "attempts": [{"iteration": 1, "declared": "pass", "harness": "pass"}],
                    },
                    {
                        "id": "m-x.a.s3",
                        "stage": "S3",
                        "attempts": [{"iteration": 2, "declared": "pass", "harness": "fail"}],
                    },
                ],
            }
        )
    )
    (session / "kernel_lane" / "broken.json").write_text("not json")
    (session / "stages.json").write_text(
        json.dumps(
            {
                "items": {
                    "m-x.a.s3": {
                        "stage": "S3",
                        "attempts": [
                            {"iteration": 2, "declared": "pass", "harness": "fail"},
                            {"iteration": 3, "declared": "pass"},
                            {"iteration": "four", "declared": "pass"},
                        ],
                    }
                }
            }
        )
    )


def test_a_lane_s_iterations_say_their_stage_and_what_the_harness_judged(tmp_path, capsys):
    session = _session(tmp_path)
    _lane(session)
    doc = usage.report(session)
    assert interface.check_record("usage", doc) == []
    assert [r["stages"] for r in doc["iterations"]] == [
        [{"item": "m-x.s1", "stage": "S1", "declared": "pass", "harness": "pass"}],
        [{"item": "m-x.a.s3", "stage": "S3", "declared": "pass", "harness": "fail"}],  # in both files: once
        [{"item": "m-x.a.s3", "stage": "S3", "declared": "pass", "harness": None}],
        [],
    ]
    assert doc["by_stage"] == {
        "S1": {"attempts": 1, "results": {"pass": 1}, "declared": {"pass": 1}, "with_skills": 1, "with_knowledge": 1},
        "S3": {
            "attempts": 2,
            "results": {"fail": 1, "not judged": 1},
            "declared": {"pass": 2},
            "with_skills": 1,
            "with_knowledge": 0,
        },
    }
    assert usage.main(["--session", str(session)]) == 0
    said = capsys.readouterr().out
    assert "S1 pass" in said and "S3 fail (declared pass)" in said and "S3 not judged (declared pass)" in said
    assert "  S3            2            1               0  fail 1, not judged 1" in said


def test_a_session_with_no_lane_has_no_stage_and_its_table_no_stage_column(tmp_path, capsys):
    doc = usage.report(_session(tmp_path))
    assert doc["by_stage"] == {} and all(r["stages"] == [] for r in doc["iterations"])
    assert usage.main(["--session", str(tmp_path)]) == 0
    assert "stage" not in capsys.readouterr().out.splitlines()[0]


def test_the_command_prints_the_table_or_the_json_and_writes_nothing(tmp_path, capsys):
    session = _session(tmp_path)
    before = sorted(p.name for p in session.iterdir())
    assert usage.main(["--session", str(session)]) == 0
    said = capsys.readouterr().out
    assert "skills: kernels (owed), dossier:read; knowledge: find 3, refused 1" in said
    assert "   2  REVERT        no_gain                nothing" in said and "A count is not a cause" in said
    assert usage.main(["--session", str(session), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == usage.report(session)
    assert sorted(p.name for p in session.iterdir()) == before


def test_no_session_is_said_and_a_session_with_no_verdict_yet(tmp_path, capsys):
    assert usage.main(["--session", str(tmp_path / "none")]) == 2
    assert "no session at" in capsys.readouterr().err
    (tmp_path / "session.json").write_text(json.dumps({"lessons": [{"iteration": 0, "decision": "BASELINE"}]}))
    assert usage.main(["--session", str(tmp_path)]) == 0
    assert "No iteration with a verdict" in capsys.readouterr().out
    assert interface.check_record("usage", usage.report(tmp_path)) == [], "an empty answer validates too"


def test_a_row_s_odd_values_do_not_break_the_answer(tmp_path):
    rows_ = [
        {
            "iteration": 1,
            "decision": "REVERT",
            "verdict": "REVERT",
            "used": {"skills": ["kernels", 7], "knowledge": {"find": 2, "sources": 4, "ask": "many", "get": 0}},
            "skills_owed": [{"skill": "kernels", "why": "first"}, "not an entry"],
        }
    ]
    (tmp_path / "session.json").write_text(json.dumps({"lessons": rows_}))
    doc = usage.report(tmp_path)
    assert doc["iterations"][0]["skills"] == ["kernels"] and doc["iterations"][0]["knowledge"] == {"find": 2}
    assert doc["iterations"][0]["owed"] == {"kernels": None} and interface.check_record("usage", doc) == []

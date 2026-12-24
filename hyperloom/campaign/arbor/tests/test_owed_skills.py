# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A ``use`` skill that is owed (arbor/lifecycle/owed.py): its conditions, when a turn owes it, what pays, and where a
campaign's make-up lists it."""

from __future__ import annotations

import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import skillcheck
from arbor.lifecycle import makeup, owed


def _skill(root: Path, name: str, arbor: str) -> None:
    path = root / ".claude" / "skills" / name
    path.mkdir(parents=True)
    (path / "SKILL.md").write_text(
        "---\nname: "
        + name
        + '\ndescription: "a skill for the test"\nmetadata:\n  arbor:\n'
        + textwrap.indent(textwrap.dedent(arbor).strip("\n"), "    ")
        + "\n---\nbody\n",
        encoding="utf-8",
    )


OWED = """
    modes: [use]
    chapters: [iterate]
    owed:
      - first
      - after: revert
        streak: 2
      - every: 5
"""


# ── the conditions ───────────────────────────────────────────────────────────────────────────


def test_the_three_conditions_read_and_say_themselves():
    value = ["first", {"after": "revert", "streak": 2}, {"after": "barren"}, {"every": 5}]
    assert owed.errors(value) == []
    got = owed.conditions(value)
    assert got == [
        {"when": "first"},
        {"when": "after", "outcome": "revert", "streak": 2},
        {"when": "after", "outcome": "barren", "streak": 1},
        {"when": "every", "n": 5},
    ]
    assert [owed.said(c) for c in got] == [
        "the first turn",
        "after 2 REVERTs in a row",
        "after an iteration that did not KEEP",
        "every 5 turns",
    ]
    assert [owed.why(c) for c in got] == ["first", "after_revert", "after_barren", "every"]
    assert all(owed.why(c) in owed.WHYS for c in got)


def test_lane_is_owed_in_a_kernel_lanes_first_turn_and_nowhere_else():
    """A skill for kernel work: owed when a stretch starts, not at every round's first turn as `first` is."""
    value = ["lane"]
    assert owed.errors(value) == []
    got = owed.conditions(value)
    assert got == [{"when": "lane"}] and owed.said(got[0]) == "the first turn of a kernel lane"
    assert owed.why(got[0]) == "lane" and "lane" in owed.WHYS
    assert owed.due(value, [], 1) is None, "a campaign's own round: not owed"
    assert owed.due(value, [], 1, lane=True) == "lane"
    assert owed.due(value, ["keep"], 2, lane=True) is None, "the lane's second turn"
    assert owed.due(["first"], [], 1, lane=True) == "first", "`first` fires in a lane as anywhere"
    said = owed.section([{"skill": "kernels", "why": "lane", "unpaid": "note", "at": "start"}])
    assert "owed because this is the first turn of a kernel lane's stretch." in said


@pytest.mark.parametrize(
    "value,said",
    [
        ("first", "must be a list of conditions"),
        ([], "must be a list of conditions"),
        (["sometimes"], "is not a condition"),
        ([{"after": "crash"}], "unknown outcome 'crash'"),
        ([{"after": "revert", "streak": 0}], "streak must be a whole number of 1 or more"),
        ([{"after": "revert", "streak": True}], "streak must be a whole number of 1 or more"),
        ([{"after": "revert", "times": 2}], "takes after and streak only, not times"),
        ([{"every": 2.5}], "every must be a whole number of 1 or more"),
        ([{"every": 3, "streak": 2}], "takes every only, not streak"),
        ([{"when": "first"}], "names none of after, every and before"),
        ([{"before": "edit"}], "before: 'edit' is not read"),
        ([{"before": "read", "streak": 2}], "a before condition takes before only, not streak"),
    ],
)
def test_a_condition_that_does_not_read_is_named(value, said):
    found = owed.errors(value, "x: metadata.arbor.owed")
    assert found and said in found[0] and found[0].startswith("x: metadata.arbor.owed")
    assert owed.conditions(value) == [], "nothing is owed on a condition nobody can read"


# ── when a turn owes it ──────────────────────────────────────────────────────────────────────


def test_first_is_the_rounds_first_turn_only():
    assert owed.due(["first"], [], 1) == "first"
    assert owed.due(["first"], ["keep"], 2) is None


def test_after_counts_the_streak_and_fires_again_at_each_of_its_multiples():
    two = [{"after": "revert", "streak": 2}]
    assert owed.due(two, ["revert"], 2) is None, "one REVERT is under the threshold"
    assert owed.due(two, ["keep", "revert", "revert"], 4) == "after_revert"
    assert owed.due(two, ["revert", "revert", "revert"], 4) is None, "not at every turn of a long streak"
    assert owed.due(two, ["revert"] * 4, 5) == "after_revert", "again when the streak has doubled"
    assert owed.due(two, ["revert", "revert", "keep"], 4) is None, "a KEEP ends the streak"
    assert owed.due([{"after": "revert"}], ["REVERT"], 2) == "after_revert", "a row's decision is upper case"


def test_barren_is_any_iteration_that_did_not_keep():
    three = [{"after": "barren", "streak": 3}]
    assert owed.due(three, ["keep", "revert", "probe", "invalid"], 5) == "after_barren"
    assert owed.due(three, ["revert", "keep", "probe"], 4) is None


def test_every_is_every_nth_turn_and_the_first_condition_that_fires_names_the_reason():
    assert [owed.due([{"every": 3}], [], n) for n in (1, 2, 3, 4, 6)] == [None, None, "every", None, "every"]
    assert owed.due(["first", {"every": 1}], [], 1) == "first"
    assert owed.due(None, [], 1) is None and owed.due(["sometimes"], [], 1) is None


def test_the_rounds_history_is_how_its_iterations_ended():
    rows = [
        {"iteration": 1, "decision": "KEEP", "verdict": "KEEP"},
        {"iteration": 2, "decision": "REVERT", "verdict": "REVERT"},
        {"iteration": 3},
        {"iteration": 4, "decision": "PROBE", "verdict": "KEEP"},
        {"iteration": 5, "decision": "INVALID", "verdict": "NOT_MEASURED"},
        "not a row",
        {"iteration": 6, "decision": "REVERT"},
    ]
    assert owed.history(rows) == (["keep", "revert", "probe", "invalid", "revert"], 6)
    assert owed.history(rows, since=2) == (["revert", "probe", "invalid", "revert"], 5), (
        "a round counts its own iterations"
    )
    assert owed.history([]) == ([], 1)


def test_an_annotation_is_no_outcome_and_an_iteration_counts_once():
    """A session's rows also hold annotations, and an iteration can be booked twice: counted, each would move the
    turn on, break a streak, and read as barren."""
    rows = [
        {"iteration": 3, "decision": "MAP_ROUND"},
        {"iteration": 3, "decision": "REVERT", "verdict": "REVERT"},
        {"iteration": 3, "decision": "NOTE"},
        {"iteration": 4, "decision": "KEEP", "verdict": "KEEP"},
        {"iteration": 4, "decision": "REVERT", "verdict": "REVERT"},
        {"iteration": 4, "decision": "ROUND_AB"},
        {"decision": "NOTE"},
        {"iteration": True, "decision": "KEEP"},
    ]
    assert owed.history(rows, since=3) == (["revert", "revert"], 3)
    assert owed.due([{"after": "revert", "streak": 2}], *owed.history(rows, since=3)) == "after_revert"
    assert owed.history([{"iteration": 1, "decision": "MAP_ROUND"}]) == ([], 1), "the round's first turn is still 1"


def test_a_turn_that_proposed_nothing_is_no_outcome_so_what_it_owed_is_owed_again():
    """A turn that left an owed skill unpaid is booked NO_CANDIDATE, with a REVERT as its older decision: read as
    a REVERT it would make the skill owed for having reverted, and move the round past its first turn."""
    unpaid = {"iteration": 1, "decision": "REVERT", "verdict": "NO_CANDIDATE"}
    assert owed.history([unpaid]) == ([], 1)
    assert owed.due(["first"], *owed.history([unpaid])) == "first", "still the round's first turn"
    rows = [{"iteration": 1, "decision": "REVERT", "verdict": "REVERT"}, {**unpaid, "iteration": 2}]
    assert owed.due([{"after": "revert", "streak": 2}], *owed.history(rows)) is None, "one REVERT, not two"
    assert owed.due([{"after": "barren", "streak": 2}], *owed.history(rows)) is None


def test_a_skill_a_turn_noted_as_unpaid_stays_owed_until_a_turn_uses_it(tmp_path):
    found = _found(tmp_path)
    rows = [
        {
            "iteration": 1,
            "decision": "KEEP",
            "verdict": "KEEP",
            "skills_owed": [
                {"skill": "noted", "why": "first", "state": "unpaid"},
                {"skill": "roofline", "why": "first", "state": "used"},
            ],
        }
    ]
    assert owed.carried(rows) == {"noted": "first"}
    outcomes, turn = owed.history(rows)
    got = owed.owes(["roofline", "noted", "shelf"], found, owed.Round(outcomes, turn, debt=owed.carried(rows)))
    assert [(e["skill"], e["why"]) for e in got] == [("noted", "first")], "no condition fires at turn 2: the debt does"
    rows.append(
        {
            "iteration": 2,
            "decision": "REVERT",
            "verdict": "REVERT",
            "skills_owed": [{"skill": "noted", "why": "first", "state": "used"}],
        }
    )
    assert owed.carried(rows) == {}
    assert owed.carried(rows[:1], since=2) == {}, "another round's debt is not this one's"
    unchecked = [
        {"iteration": 1, "skills_owed": [{"skill": "noted", "why": "first", "state": "unpaid"}]},
        {"iteration": 2, "skills_owed": [{"skill": "noted", "why": "first", "state": "unchecked"}]},
    ]
    assert owed.carried(unchecked) == {}, "a turn that could not be checked carries nothing"
    nothing = owed.owes(["shelf"], found, owed.Round([], 3, debt={"shelf": "first"}))
    assert nothing == [], "a skill that owes nothing has no debt"


# ── a turn: what it owes, what pays, what it is told ─────────────────────────────────────────


def _found(tmp_path) -> dict:
    _skill(tmp_path, "roofline", OWED)
    _skill(tmp_path, "shelf", "modes: [use]\nchapters: [iterate]")
    _skill(tmp_path, "noted", "modes: [use]\nowed: [first]\nunpaid: note")
    return skillcheck.find(tmp_path)


def test_what_a_turn_owes_names_the_skill_the_reason_and_its_folder(tmp_path):
    found = _found(tmp_path)
    names = ["roofline", "shelf", "noted", "gone"]
    got = owed.owes(names, found, owed.Round([], 1))
    assert [(e["skill"], e["why"], e["unpaid"]) for e in got] == [
        ("roofline", "first", "refuse"),
        ("noted", "first", "note"),
    ]
    assert got[0]["folders"] == [str(tmp_path / ".claude" / "skills" / "roofline")]
    assert [e["skill"] for e in owed.owes(names, found, owed.Round(["revert", "revert"], 3))] == ["roofline"]
    assert owed.owes(names, found, owed.Round(["keep"], 2)) == []
    assert owed.owes(names, found, owed.Round([], 1), {"skills_owed": False}) == [], "the config turns every one off"


def test_a_skill_call_or_a_read_of_its_files_pays_and_nothing_else_does(tmp_path):
    entry = owed.owes(["roofline"], _found(tmp_path), owed.Round([], 1))[0]
    folder = tmp_path / ".claude" / "skills" / "roofline"
    assert owed.pays(entry, [{"tool": "Skill", "input": {"skill": "roofline"}}])
    assert owed.pays(entry, [{"tool": "Skill", "input": {"command": "/roofline the decode GEMM"}}])
    assert owed.pays(
        entry, [{"tool": "Bash", "input": {}}, {"tool": "Read", "input": {"file_path": str(folder / "SKILL.md")}}]
    )
    assert owed.pays(entry, [{"tool": "Read", "input": {"file_path": str(folder / "reference" / "a.md")}}])
    assert not owed.pays(entry, [])
    assert not owed.pays(entry, [{"tool": "Skill", "input": {"skill": "roofline-two"}}])
    assert not owed.pays(entry, [{"tool": "Read", "input": {"file_path": str(folder) + "-other/SKILL.md"}}])
    assert not owed.pays(entry, [{"tool": "Bash", "input": {"command": "cat " + str(folder / "SKILL.md")}}])
    # A family's skill is named family:name, and the turn may read the copy built for the session.
    family = {
        "skill": "kernels:roofline",
        "folders": ["/repo/.claude/skills/kernels/roofline", "/s/plugins/k/roofline"],
    }
    assert owed.pays(family, [{"tool": "Skill", "input": {"skill": "kernels:roofline"}}])
    assert owed.pays(family, [{"tool": "Read", "input": {"file_path": "/s/plugins/k/roofline/SKILL.md"}}])
    assert not owed.pays(family, [{"tool": "Skill", "input": {"skill": "roofline"}}])


def test_the_prompts_section_says_which_why_and_what_it_costs(tmp_path):
    found = _found(tmp_path)
    text = owed.section(owed.owes(["roofline", "noted"], found, owed.Round([], 1)))
    assert text.startswith("## Skills owed this turn")
    assert (
        "- `/roofline`: owed because this is the first turn of the round. A turn that ends without it is not "
        "taken." in text
    )
    assert "- `/noted`: owed because this is the first turn of the round.\n" in text
    text = owed.section(owed.owes(["roofline"], found, owed.Round(["revert", "revert"], 3)))
    assert "owed because the iterations before ended REVERT" in text
    assert owed.section([]) == ""


# ── the skill's check ────────────────────────────────────────────────────────────────────────


def test_the_skill_check_reads_owed_and_refuses_what_it_cannot_hold(tmp_path):
    _skill(tmp_path, "good", OWED + "    unpaid: note\n")
    _skill(tmp_path, "runs", "modes: [run]\nchapter: map.discover\nowed: [first]")
    _skill(tmp_path, "shape", "modes: [use]\nowed: [{after: crash}]")
    _skill(tmp_path, "cost", "modes: [use]\nowed: [first]\nunpaid: maybe")
    _skill(tmp_path, "alone", "modes: [use]\nunpaid: note")
    found = skillcheck.find(tmp_path)

    def errors(name: str) -> list[str]:
        return skillcheck.skill_problems(found[name])[0]

    assert errors("good") == []
    assert any("owed places a use skill, and it does not declare the use mode" in e for e in errors("runs"))
    assert any("metadata.arbor.owed: after: unknown outcome 'crash'" in e for e in errors("shape"))
    assert any("metadata.arbor.unpaid: 'maybe' is not one of refuse, note" in e for e in errors("cost"))
    assert any(
        "metadata.arbor.unpaid says what an owed skill costs, and the skill declares no owed" in e
        for e in errors("alone")
    )


# ── the make-up and the config ───────────────────────────────────────────────────────────────


def test_the_listing_is_what_the_loaded_skills_owe_as_written(tmp_path):
    found = _found(tmp_path)
    got = owed.listing(["shelf", "roofline", "noted", "gone"], found)
    assert got == [
        {
            "skill": "roofline",
            "chapters": ["iterate"],
            "when": ["first", {"after": "revert", "streak": 2}, {"every": 5}],
            "unpaid": "refuse",
        },
        {"skill": "noted", "chapters": [], "when": ["first"], "unpaid": "note"},
    ]
    assert owed.line(got[0]) == "roofline (iterate): the first turn; after 2 REVERTs in a row; every 5 turns"
    assert owed.line(got[1]) == "noted (every chapter): the first turn"


def test_the_configs_switch_takes_only_false():
    assert owed.config_errors({}) == [] and owed.config_errors({"skills_owed": False}) == []
    assert owed.off({"skills_owed": False}) and not owed.off({}) and not owed.off({"skills_owed": 0})
    for wrong in (True, "off", 0, None):
        found = owed.config_errors({"skills_owed": wrong})
        assert found and "skills_owed takes only false" in found[0]


def test_the_makeups_table_names_what_is_owed_and_says_when_the_run_turns_it_off():
    block = {
        "owed": [{"skill": "roofline", "chapters": ["iterate"], "when": ["first"], "unpaid": "refuse"}],
        "owed_off": False,
    }
    assert makeup.owed_row(block) == "roofline (iterate): the first turn"
    assert (
        makeup.owed_row({**block, "owed_off": True})
        == "off for this run (skills_owed: false): roofline (iterate): the first turn"
    )
    assert makeup.owed_row({"owed": [], "owed_off": False}) is None
    assert makeup.owed_row(SimpleNamespace(get=lambda *_: None)) is None


# ── owed before the turn reads the code ──────────────────────────────────────────────────────

READS = """
    modes: [use]
    chapters: [map.discover, map.directions, iterate]
    owed:
      - before: read
"""
WS = "/opt/python/lib/python3.14/site-packages/vllm"


def test_before_read_reads_and_says_itself():
    value = [{"before": "read"}]
    assert owed.errors(value) == []
    got = owed.conditions(value)
    assert got == [{"when": "before", "what": "read"}]
    assert owed.said(got[0]) == "before a turn reads the code" and owed.why(got[0]) == "before_read"
    assert "before_read" in owed.WHYS
    assert owed.due(value, ["revert", "revert"], 1) is None, "not known when the turn starts"


def test_a_skill_owed_before_a_read_is_due_at_the_turns_first_read_of_the_workspace(tmp_path):
    _skill(tmp_path, "codemap", READS)
    _skill(tmp_path, "both", "modes: [use]\nowed: [first, {before: read}]")
    found = skillcheck.find(tmp_path)
    got = owed.owes(["codemap", "both"], found, owed.Round(["keep"], 2), {"workspace_root": WS + "/"})
    assert [(e["skill"], e["why"], e["at"]) for e in got] == [
        ("codemap", "before_read", "read"),
        ("both", "before_read", "read"),
    ]
    assert got[0]["roots"] == [WS] and got[0]["unpaid"] == "refuse"
    # A condition that makes it due from the start wins: used at the start, it is used before any read.
    got = owed.owes(["both"], found, owed.Round([], 1), {"workspace_root": WS})
    assert [(e["why"], e["at"]) for e in got] == [("first", "start")] and "roots" not in got[0]
    no_workspace = owed.owes(["codemap"], found, owed.Round([], 1), {})
    assert no_workspace == [], "a campaign without a workspace has no code to read"
    assert owed.owes(["codemap"], found, owed.Round([], 1), {"workspace_root": WS, "skills_owed": False}) == []
    assert owed.listing(["codemap"], found)[0]["when"] == [{"before": "read"}]
    assert (
        owed.line(owed.listing(["codemap"], found)[0])
        == "codemap (map.discover, map.directions, iterate): before a turn reads the code"
    )


@pytest.mark.parametrize(
    "tool,given,waits",
    [
        ("Read", {"file_path": WS + "/engine/core.py"}, True),
        ("Read", {"file_path": WS}, True),
        ("Read", {"file_path": WS + "/arbor/config.json"}, False),  # Arbor's own folder in the workspace
        ("Read", {"file_path": WS + "-old/engine/core.py"}, False),
        ("Read", {"file_path": "/work/arbor/docs/dossier/x/README.md"}, False),
        ("Grep", {"pattern": "def forward", "path": WS + "/model_executor"}, True),
        ("Grep", {"pattern": "def forward"}, False),  # no path: the turn's own directory
        ("Glob", {"pattern": WS + "/**/*.py"}, True),
        ("Bash", {"command": "docker exec m32 cat " + WS + "/engine/core.py"}, True),
        ("Bash", {"command": "docker exec m32 bash -lc 'cd " + WS + " && grep -rn rope .'"}, True),
        ("Bash", {"command": "docker exec -w " + WS + " m32 git log --oneline -3"}, True),
        ("Bash", {"command": "docker exec m32 cat " + WS + "/arbor/config.json"}, False),
        (
            "Bash",
            {"command": "docker exec m32 cat " + WS + "/arbor/config.json; sed -n 1,40p " + WS + "/envs.py"},
            True,
        ),
        ("Bash", {"command": "ls " + WS + "-old; docker ps"}, False),
        ("Bash", {"command": "docker exec m32 rocm-smi"}, False),
        ("Edit", {"file_path": WS + "/engine/core.py"}, False),  # an edit follows a read; reads are the gate
        ("Skill", {"skill": "codemap"}, False),
    ],
)
def test_which_calls_wait_for_the_skill(tmp_path, tool, given, waits):
    _skill(tmp_path, "codemap", READS)
    entry = owed.owes(["codemap"], skillcheck.find(tmp_path), owed.Round([], 1), {"workspace_root": WS})[0]
    assert owed.blocks(entry, tool, given) is waits


def test_nothing_waits_for_a_skill_due_from_the_start_and_the_skill_call_pays_the_read_gate(tmp_path):
    _skill(tmp_path, "codemap", READS)
    found = skillcheck.find(tmp_path)
    entry = owed.owes(["codemap"], found, owed.Round([], 1), {"workspace_root": WS})[0]
    assert not owed.blocks({**entry, "at": "start"}, "Read", {"file_path": WS + "/a.py"})
    assert not owed.blocks(entry, "Read", None)
    assert owed.pays(entry, [{"tool": "Skill", "input": {"skill": "codemap"}}])
    said = owed.denial(entry)
    assert "`/codemap` is owed before a turn reads it" in said and WS in said and "make this call again" in said


def test_the_prompt_says_a_read_will_wait(tmp_path):
    _skill(tmp_path, "codemap", READS)
    _skill(tmp_path, "roofline", OWED)
    found = skillcheck.find(tmp_path)
    text = owed.section(owed.owes(["codemap"], found, owed.Round(["keep"], 2), {"workspace_root": WS}))
    assert text.startswith("## Skills owed this turn")
    assert "- `/codemap`: owed before you read the campaign's code (" + WS + ")." in text
    assert "a call that reads the code is refused until you have" in text
    assert "Before you design your change" not in text, "nothing is due from the start of this turn"
    both = owed.section(owed.owes(["roofline", "codemap"], found, owed.Round([], 1), {"workspace_root": WS}))
    assert "Before you design your change" in both and "- `/roofline`: owed because this is the first turn" in both
    assert "- `/codemap`: owed before you read the campaign's code" in both


def test_a_misspelt_lookups_value_is_refused_where_it_was_silently_off():
    from arbor.lifecycle import owed as skills_owed

    assert skills_owed.config_errors({"knowledge": {"lookups": "owed"}}) == []
    assert skills_owed.config_errors({"knowledge": {"lookups": "off"}}) == []
    assert skills_owed.config_errors({"knowledge": {"packages": []}}) == []
    said = skills_owed.config_errors({"knowledge": {"lookups": "owned"}, "skills_owed": True})
    assert len(said) == 2 and 'knowledge.lookups takes "owed" or "off"' in said[1] and "'owned'" in said[1]

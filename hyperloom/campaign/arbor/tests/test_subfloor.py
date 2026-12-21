# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.directions.subfloor: sub-floor ideas priced with their memory, and served as one bundle."""

from __future__ import annotations

from types import SimpleNamespace

from arbor import directions as d
from arbor.directions import subfloor as sf
from arbor.policy import claude_loop
from arbor.state import Policy
from arbor.tests.test_directions import _campaign, _state
from arbor.tests.test_iteration_exits import FINDING, Turn, _identity, rows, run, stub, world  # noqa: F401

POLICY = {"count_memory": 1, "mem_gain_pct_per_gib": 1.2, "subfloor_bundle_pct": 1.5}
MAP = (
    'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A"}, '
    '{"id": "m-b", "kind": "increment", "title": "B"}, '
    '{"id": "m-c", "kind": "increment", "title": "C"}, '
    '{"id": "m-r", "kind": "rewrite", "title": "R"}]'
)


def _active(tmp_path, policy=POLICY):
    c = _campaign(tmp_path, policy=dict(policy))
    c.pack.objective = {"measurement": {"threshold_rel": 1.005}}
    s = _state(0)
    d.advance(c, s, tmp_path)
    d.apply_output(d.Run(c, s, tmp_path), MAP, 1)
    s.iteration = 1
    d.advance(c, s, tmp_path)
    assert d.load(tmp_path)[0]["phase"] == "active"
    return c, s


def _status(tmp_path, did):
    return {x["id"]: x["status"] for x in d.load(tmp_path)[0]["directions"]}[did]


def test_off_by_default_closes_as_before(tmp_path):
    c, s = _active(tmp_path, policy={})
    d.apply_output(d.Run(c, s, tmp_path), 'DIRECTION: {"id": "m-a", "status": "below_floor", "why": "0.2 %"}', 2)
    assert _status(tmp_path, "m-a") == "below_floor" and sf.block(tmp_path, c, s) == ""


def test_a_close_without_memory_is_refused(tmp_path):
    c, s = _active(tmp_path)
    ev = d.apply_output(d.Run(c, s, tmp_path), 'DIRECTION: {"id": "m-a", "status": "killed", "why": "wrong"}', 2)
    assert _status(tmp_path, "m-a") == "open" and any("MEMORY" in e.get("error", "") for e in ev)
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-a", "status": "killed", "why": "wrong"}\n'
        'MEMORY: {"id": "m-a", "mib_per_gpu": 0, "basis": "no buffers change"}',
        3,
    )
    assert _status(tmp_path, "m-a") == "killed"


def test_memory_that_clears_the_bar_makes_a_candidate_not_a_closure(tmp_path):
    c, s = _active(tmp_path)
    ev = d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-a", "status": "below_floor", "why": "0.25 % speed"}\n'
        'MEMORY: {"id": "m-a", "mib_per_gpu": 512, "basis": "a buffer, sharded"}\n'
        'SUBFLOOR: {"id": "m-a", "speed_pct": 0.25, "ships": "shard it"}',
        2,
    )
    assert _status(tmp_path, "m-a") == "open"
    assert any("candidate" in e.get("error", "") for e in ev)


def test_below_floor_ideas_join_the_bundle_until_it_is_due_then_a_served_change_takes_them(tmp_path):
    c, s = _active(tmp_path, policy={**POLICY, "subfloor_bundle_pct": 1.2})
    ev = d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-a", "status": "below_floor", "why": "small"}\n'
        'MEMORY: {"id": "m-a", "mib_per_gpu": 0, "basis": "none"}',
        2,
    )
    assert _status(tmp_path, "m-a") == "open" and any("SUBFLOOR" in e.get("error", "") for e in ev)

    for it, (did, pct) in enumerate((("m-a", 0.4), ("m-b", 0.35), ("m-c", 0.3)), start=3):
        d.apply_output(
            d.Run(c, s, tmp_path),
            f'DIRECTION: {{"id": "{did}", "status": "below_floor", "why": "small"}}\n'
            f'MEMORY: {{"id": "{did}", "mib_per_gpu": 64, "basis": "a buffer"}}\n'
            f'SUBFLOOR: {{"id": "{did}", "speed_pct": {pct}, "ships": "knob {did}"}}',
            it,
        )
        assert _status(tmp_path, did) == "below_floor"
        assert sf.due(tmp_path, c, s) == (did == "m-c")
    assert sf.total(tmp_path) == 1.275
    assert [e["iteration"] for e in sf.open_entries(tmp_path)] == [3, 4, 5], "each filed at its own iteration"
    assert "BUNDLE DUE" in sf.block(tmp_path, c, s) and "knob m-b" in sf.block(tmp_path, c, s)

    out = 'served m-a and m-b together; m-c left out: conflicts\nSUBFLOOR_SERVED: ["m-a", "m-b"]'
    assert sf.mark_served(tmp_path, out, 6) == ["m-a", "m-b"]
    assert [e["id"] for e in sf.open_entries(tmp_path)] == ["m-c"] and not sf.due(tmp_path, c, s)


def test_only_a_subfloor_served_line_marks_entries(tmp_path):
    sf.save(
        tmp_path,
        {
            "entries": [
                {"id": "m-a", "status": "open", "estimate_pct": 1},
                {"id": "m-ab", "status": "open", "estimate_pct": 1},
            ]
        },
    )
    assert sf.mark_served(tmp_path, "this serves m-a and m-ab", 4) == []
    assert sf.mark_served(tmp_path, '**SUBFLOOR_SERVED:** ["m-ab"]', 4) == ["m-ab"]
    assert [e["id"] for e in sf.open_entries(tmp_path)] == ["m-a"]


def test_the_knobs_persist_in_session_policy():
    p = Policy.from_raw(POLICY)
    assert (p.count_memory, p.mem_gain_pct_per_gib, p.subfloor_bundle_pct) == (1, 1.2, 1.5)
    c = SimpleNamespace(config={}, pack=SimpleNamespace(policy={}))
    assert sf.enabled(c, SimpleNamespace(policy=p))


def test_knobs_that_only_the_session_s_policy_holds_reach_the_close_s_check_and_the_record(tmp_path):
    """The map's update hands the session's state on, to the check of a close and to the bundle's record: with
    the knobs in no config and no pack, both still read them."""
    c, s = _active(tmp_path, policy={})
    s.policy = Policy.from_raw({**POLICY, "subfloor_bundle_pct": 1.2})

    ev = d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-a", "status": "below_floor", "why": "small"}\n'
        'MEMORY: {"id": "m-a", "mib_per_gpu": 0, "basis": "none"}',
        2,
    )
    assert _status(tmp_path, "m-a") == "open" and any("SUBFLOOR" in e.get("error", "") for e in ev), (
        "the close's check read the session's policy"
    )

    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-a", "status": "below_floor", "why": "small"}\n'
        'MEMORY: {"id": "m-a", "mib_per_gpu": 64, "basis": "a buffer"}\n'
        'SUBFLOOR: {"id": "m-a", "speed_pct": 0.4, "ships": "knob m-a"}',
        3,
    )
    assert _status(tmp_path, "m-a") == "below_floor"
    assert [(e["id"], e["iteration"]) for e in sf.open_entries(tmp_path)] == [("m-a", 3)], (
        "the record read the session's policy"
    )


def test_an_entry_a_served_line_leaves_out_does_not_hold_the_bundle_due(tmp_path):
    c = SimpleNamespace(config={"policy": {"subfloor_bundle_pct": 0.4}}, pack=SimpleNamespace(policy={}))
    sf.save(tmp_path, {"entries": [{"id": "m-a", "status": "open", "iteration": 2, "estimate_pct": 0.45}]})
    assert sf.due(tmp_path, c)
    sf.mark_served(tmp_path, "m-a conflicts with the kept tree\nSUBFLOOR_SERVED: []", 3)
    assert not sf.due(tmp_path, c), "declined: due again only when another idea joins"
    doc = sf.load(tmp_path)
    doc["entries"].append({"id": "m-b", "status": "open", "iteration": 4, "estimate_pct": 0.1})
    sf.save(tmp_path, doc)
    assert sf.due(tmp_path, c)


def test_a_direction_added_already_closed_below_floor_needs_its_lines_and_joins_the_bundle(tmp_path):
    c, s = _active(tmp_path)
    add = 'DIRECTION: {"id": "m-n", "kind": "increment", "title": "N", "status": "below_floor", "why": "small"}'
    ev = d.apply_output(d.Run(c, s, tmp_path), add, 2)
    assert "m-n" not in {x["id"] for x in d.load(tmp_path)[0]["directions"]}
    assert any("MEMORY" in e.get("error", "") for e in ev)
    d.apply_output(
        d.Run(c, s, tmp_path),
        f'{add}\nMEMORY: {{"id": "m-n", "mib_per_gpu": 0, "basis": "none"}}\n'
        'SUBFLOOR: {"id": "m-n", "speed_pct": 0.2, "ships": "knob n"}',
        3,
    )
    assert [e["id"] for e in sf.open_entries(tmp_path)] == ["m-n"]


def test_only_upper_case_lines_with_finite_numbers_are_read_and_the_bar_defaults_to_the_gate_s():
    assert sf.parse("Memory: the KV cache grows with the batch") == ({}, {}, [])
    mem, _, errors = sf.parse('MEMORY: {"id": "m-a", "mib_per_gpu": NaN, "basis": "b"}')
    assert mem == {} and errors == ["MEMORY m-a: mib_per_gpu must be a number"]
    assert sf.floor_pct(SimpleNamespace(pack=SimpleNamespace(objective={}))) == 1.0


def test_a_due_bundle_is_in_the_agent_s_prompt_holds_its_probe_to_the_bar_and_is_marked_served(tmp_path, monkeypatch):
    """Through the driver: the loop's three hooks, the prompt block, the PROBE's demotion and the served mark."""
    import json

    cfg, session, ws = world(tmp_path)
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "policy": {"subfloor_bundle_pct": 1.0}}))
    session.mkdir(parents=True)
    sf.save(
        session,
        {
            "entries": [
                {
                    "id": "m-a",
                    "status": "open",
                    "iteration": 0,
                    "speed_pct": 0.6,
                    "mib_per_gpu": 0,
                    "estimate_pct": 0.6,
                    "ships": "knob a",
                },
                {
                    "id": "m-b",
                    "status": "open",
                    "iteration": 0,
                    "speed_pct": 0.5,
                    "mib_per_gpu": 0,
                    "estimate_pct": 0.5,
                    "ships": "knob b",
                },
            ]
        },
    )
    # A LEARN that serves the bundle, at +0.5 %: inside the noise band a PROBE's finding stands, a change is no KEEP.
    says = f'{FINDING}\nSUBFLOOR_SERVED: ["m-a", "m-b"]\nINTENT: LEARN'
    stub(monkeypatch, ws, session, [Turn(edit="x = 2", says=says, bench={"tput": 100.5}, bench_out="METRIC: 100.5")])
    prompts: list[str] = []
    fake = claude_loop._run_claude

    async def spy(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        if label == "agent":
            prompts.append(prompt)
        return await fake(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", spy)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", spy)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", spy)

    assert run(cfg, 1) == 0

    assert "BUNDLE DUE" in prompts[0] and "knob b" in prompts[0]
    assert rows(session, 1)[-1]["decision"] == "REVERT", "the PROBE was held to the bar as a class-B change"
    assert [(e["id"], e["status"]) for e in sf.load(session)["entries"]] == [("m-a", "served"), ("m-b", "served")]

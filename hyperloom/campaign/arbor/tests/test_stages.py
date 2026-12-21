# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.stages: a kernel plan's items, declared by the agent and gated by the harness.

The fixtures include both worked examples of the dossier skill's kernel-plan.md
(the finalize chain and the collectives plan), read from the skill itself.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import directions as d
from arbor import stages
from arbor.state import CampaignState
from arbor.tests.test_document import doc_campaign  # noqa: F401 - the fixture

ROOT = Path(__file__).resolve().parents[2]
KERNEL_PLAN = ROOT / ".claude" / "skills" / "dossier-v1" / "kernel-plan.md"

PLAN = """# Kernel plan: x

## 5. Stages

## Items

ITEMS: [
 {"id": "s1", "stage": "S1", "title": "Reference",
  "gate": {"measure": "region_us", "reference": 100.0, "tolerance_pct": 10},
  "stop": {"measure": "gap_x_gate", "below": 3, "status": "below_floor"}, "stops_plan": true},
 {"id": "c.s2", "stage": "S2", "after": ["s1"], "gate": {"require": ["correct"], "measure": "snr_db", "min": 30.0}},
 {"id": "c.s3", "stage": "S3", "after": ["c.s2"], "gate": {"measure": "gap_share", "min": 0.5}},
 {"id": "c.s4", "stage": "S4", "after": ["c.s3"], "gate": {"require": ["switch_default_off"]}},
 {"id": "c.s5", "stage": "S5", "after": ["c.s4"], "attempts": 2}]
"""


def _campaign(root, kind="document"):
    pack = SimpleNamespace(skills=[], opt_out_skills=None, workload={"kind": kind}, policy={})
    return SimpleNamespace(pack=pack, config={}, session_root=root)


def _served(lane):
    """The lane in a campaign that serves a model, where S4 has switches to serve on."""
    root, _, state = lane
    return root, _campaign(root, "serving"), state


@pytest.fixture
def lane(tmp_path):
    cfg = tmp_path / "campaign.json"
    cfg.write_text(json.dumps({"session_root": str(tmp_path / "session")}))
    plan = tmp_path / "11.u1-plan-x.md"
    plan.write_text(PLAN)
    root = stages.seed(cfg, "m-x", plan)
    return root, _campaign(root), CampaignState(iteration=0)


# The harness's check of an S4 KEEP's switches, as the row records it (switches.brief).
SERVED_ON = {"switches": {"VLLM_X": "1"}, "verdict": "pass", "reasons": []}
NOT_RUN = {"switches": {"VLLM_X": "1"}, "verdict": "not_run", "reasons": ["no time is left to serve the switches on"]}


def _row(it, decision, intent, change, started=None, **kw):
    verdict = {"KEEP": "KEEP", "PROBE": "KEEP", "REVERT": "REVERT", "INVALID": "NOT_MEASURED"}[decision]
    return {
        "iteration": it,
        "decision": decision,
        "verdict": verdict,
        "intent": intent,
        "change": change,
        "findings": [],
        "started": time.time() - 30 if started is None else started,
        **kw,
    }


def _artifact(root, it, name="out.json"):
    p = root / f"iter_{it}" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{}")
    return f"iter_{it}/{name}"


def _stage(item, result, measured, artifacts=(), ledger=()):
    ev = {}
    if artifacts:
        ev["artifacts"] = list(artifacts)
    if ledger:
        ev["ledger"] = list(ledger)
    return "STAGE: " + json.dumps({"item": item, "result": result, "measured": measured, "evidence": ev})


def _iterate(lane, it, output, row):
    """Iteration ``it``: the agent's lines, its verdict, then the next iteration's advance."""
    root, c, s = lane
    d.apply_output(d.Run(c, s, root), output, it)
    s.lessons.append(row)
    s.iteration = it
    return d.advance(c, s, root)


def _item(root, iid):
    doc, _ = d.load(root)
    return next(x for x in doc["directions"] if x["id"] == iid)


def _attempts(root, iid):
    return stages.load(root)["items"][iid]["attempts"]


# ── the ITEMS block ───────────────────────────────────────────────────────────


def test_both_worked_examples_parse():
    text = KERNEL_PLAN.read_text()
    blocks = stages._blocks(text[text.index("## Worked example") :])
    assert len(blocks) == 2
    (chain, err1), (census, err2) = blocks
    chain, errs = stages.validate_items(chain)
    assert not err1 and not errs and len(chain) == 9
    assert stages._order(chain)[:2] == ["s1", "a.s2"]
    by = {it["id"]: it for it in chain}
    # Two designs, each its own chain after s1: B does not wait for A.
    assert by["s1"]["stops_plan"] and by["a.s2"]["after"] == ["s1"] and by["b.s2"]["after"] == ["s1"]
    assert by["b.s2"]["gate"]["min"] == 30.0 and by["a.s5"]["attempts"] == 2 and by["b.s5"]["attempts"] == 2
    census, errs = stages.validate_items(census)
    assert not err2 and not errs and [it["id"] for it in census if it["stage"] == "S1"] == ["s1"]
    assert census[0]["stops_plan"] and census[0]["gate"]["require"] == ["census"]
    assert {it["id"] for it in census if "s1" in it["after"]} == {"f.s2"}


def test_a_bad_block_is_refused_whole_and_says_why():
    def errs(items):
        return " ".join(stages.validate_items(items)[1])

    ok = {"id": "s1", "stage": "S1"}
    assert "is not one of" in errs([{"id": "s1", "stage": "S9"}])
    assert "not an item ID" in errs([{"id": "S 1", "stage": "S1"}])
    assert "appears twice" in errs([ok, ok])
    assert "which is not an item" in errs([ok, {"id": "s2", "stage": "S2", "after": ["s0"]}])
    assert "an after cycle" in errs(
        [{"id": "a", "stage": "S2", "after": ["b"]}, {"id": "b", "stage": "S3", "after": ["a"]}]
    )
    assert "carries none of its own" in errs([{"id": "s5", "stage": "S5", "gate": {"measure": "x", "min": 1}}])
    assert "one of below or above" in errs(
        [{"id": "s1", "stage": "S1", "stop": {"measure": "x", "below": 1, "above": 2}}]
    )
    assert "names the measure" in errs([{"id": "s1", "stage": "S1", "gate": {"min": 1}}])
    assert "attempts" in errs([{"id": "s5", "stage": "S5", "attempts": 0}])
    assert stages.parse_items("no block here")[1] == ["no ITEMS block (the plan's ## Items section)"]
    assert "a plan carries one" in stages.parse_items(PLAN + "\n" + PLAN)[1][0]
    assert stages.parse_items("Items: the list below\n" + PLAN)[1] == []  # "Items:" in prose is not a block


def test_seed_writes_the_lane(lane):
    root, c, s = lane
    doc, _ = d.load(root)
    assert d.is_lane(doc) and doc["phase"] == "active" and doc["round_started"] == 1
    assert doc["lane"]["direction"] == "m-x" and doc["lane"]["kind"] == "kernel-plan"
    assert [x["id"] for x in doc["directions"]] == ["m-x.s1", "m-x.c.s2", "m-x.c.s3", "m-x.c.s4", "m-x.c.s5"]
    assert _item(root, "m-x.c.s2")["after"] == ["m-x.s1"]
    # Each item is first seen here: at the lane's start, in its round.
    assert all(
        (x["first_added_at"], x["first_round"]) == (x["added_at"], doc["map_round"]) == (1, 1)
        for x in doc["directions"]
    )
    assert (root / stages.PLAN_COPY).read_text() == PLAN
    st = stages.load(root)
    assert st["plan"]["sha256"] == doc["lane"]["plan_sha256"] and st["pending"] == []
    assert d.current(c, s) is not None  # on, though the pack has no dossier skill
    with pytest.raises(FileExistsError):
        stages.seed(root.parent / "campaign.json", "m-x", root.parent / "11.u1-plan-x.md")


# ── each kind's gate ──────────────────────────────────────────────────────────


def test_s1_passes_within_tolerance_and_a_false_pass_is_booked_as_a_fail(lane):
    root, c, s = lane
    out = _stage("m-x.s1", "pass", {"region_us": 125.0, "gap_x_gate": 4.0}, [_artifact(root, 1)])
    assert _iterate(lane, 1, out, _row(1, "PROBE", "LEARN", "m-x.s1 — reference")) is None
    assert _item(root, "m-x.s1")["status"] == "open"
    a = _attempts(root, "m-x.s1")[-1]
    assert (a["declared"], a["harness"]) == ("pass", "fail")
    assert "25.0 % from the reference 100.0" in a["why"][0] and "declared pass" in a["why"][-1]
    doc, _ = d.load(root)
    assert "Rejected last iteration" in d.render(doc, s, c)
    out = _stage("m-x.s1", "pass", {"region_us": 104.0, "gap_x_gate": 4.0}, [_artifact(root, 2)])
    _iterate(lane, 2, out, _row(2, "PROBE", "LEARN", "m-x.s1 — again"))
    it = _item(root, "m-x.s1")
    assert it["status"] == "done" and it["evidence"]["iterations"] == [2] and "region_us 104.0" in it["why"]


def _pass_s1(lane, it=1):
    root = lane[0]
    out = _stage("m-x.s1", "pass", {"region_us": 100.0, "gap_x_gate": 4.0}, [_artifact(root, it)])
    _iterate(lane, it, out, _row(it, "PROBE", "LEARN", "m-x.s1"))


def test_s2_needs_its_flags_and_a_negative_control(lane):
    root = lane[0]
    _pass_s1(lane)
    out = _stage("m-x.c.s2", "pass", {"snr_db": 32.7, "correct": True}, [_artifact(root, 2)])
    _iterate(lane, 2, out, _row(2, "PROBE", "LEARN", "m-x.c.s2"))
    assert "negative_control_fired is not true" in _attempts(root, "m-x.c.s2")[-1]["why"]
    out = _stage(
        "m-x.c.s2", "pass", {"snr_db": 28.0, "correct": True, "negative_control_fired": True}, [_artifact(root, 3)]
    )
    _iterate(lane, 3, out, _row(3, "PROBE", "LEARN", "m-x.c.s2"))
    assert "snr_db 28.0 < 30.0" in _attempts(root, "m-x.c.s2")[-1]["why"]
    out = _stage(
        "m-x.c.s2", "pass", {"snr_db": 32.7, "correct": True, "negative_control_fired": True}, [_artifact(root, 4)]
    )
    _iterate(lane, 4, out, _row(4, "KEEP", "WIN", "m-x.c.s2"))  # a stricter intent may declare it
    assert _item(root, "m-x.c.s2")["status"] == "done"


def test_order_staleness_and_ledger_are_checked_before_any_gate(lane):
    root, c, s = lane
    # c.s2 before s1 is done: refused, and not counted as an attempt's failure.
    out = _stage(
        "m-x.c.s2", "pass", {"snr_db": 40, "correct": True, "negative_control_fired": True}, [_artifact(root, 1)]
    )
    _iterate(lane, 1, out, _row(1, "PROBE", "LEARN", "m-x.c.s2"))
    a = _attempts(root, "m-x.c.s2")[-1]
    assert a["harness"] == "refused" and "it comes after m-x.s1, not done" in a["why"]
    # An artifact an earlier iteration wrote is stale; a ledger id must exist.
    old = _artifact(root, 1, "earlier.json")
    os.utime(root / old, (time.time() - 3600, time.time() - 3600))
    out = _stage("m-x.s1", "pass", {"region_us": 100.0}, [old], ["f-nope"])
    _iterate(lane, 2, out, _row(2, "PROBE", "LEARN", "m-x.s1"))
    why = " ".join(_attempts(root, "m-x.s1")[-1]["why"])
    assert "was written before iteration 2 started" in why and "not in the session's ledger: f-nope" in why
    # A pass with no evidence at all is refused too.
    _iterate(lane, 3, _stage("m-x.s1", "pass", {"region_us": 100.0}), _row(3, "PROBE", "LEARN", "m-x.s1"))
    assert "cites its evidence" in " ".join(_attempts(root, "m-x.s1")[-1]["why"])
    assert _item(root, "m-x.s1")["status"] == "open"


def test_an_artifact_in_the_iteration_s_own_directory_is_its_own_whatever_its_date(lane):
    """A reference stage cited its readings and a task file copied into its directory with the source's date (a
    copy that keeps dates). The file was a day older than the iteration, and the whole declaration was refused over
    it: the stage was measured again. The iteration's directory is empty when the iteration starts, so what it holds
    is the iteration's."""
    root, c, s = lane
    reading, copied = _artifact(root, 1, "reading.json"), _artifact(root, 1, "task/harness.py")
    os.utime(root / copied, (time.time() - 86400, time.time() - 86400))
    _iterate(
        lane, 1, _stage("m-x.s1", "pass", {"region_us": 100.0}, [reading, copied]), _row(1, "PROBE", "LEARN", "m-x.s1")
    )
    a = _attempts(root, "m-x.s1")[-1]
    assert a["harness"] == "pass" and a["why"] == [], a
    assert _item(root, "m-x.s1")["status"] == "done"
    assert stages._own(root, 1, root / copied) and not stages._own(root, 2, root / copied)
    # The directory is the one of that number, not one whose name begins with it.
    assert not stages._own(root, 1, root / "iter_10" / "task" / "harness.py")


def test_a_stale_artifact_is_refused_however_it_is_cited(lane):
    """What the date holds outside the iteration's directory, it still holds: an earlier iteration's file, a file
    of the session that no iteration's directory has, and either of them reached through the iteration's own
    directory by a link or by ``..``."""
    root, c, s = lane
    then = time.time() - 3600
    earlier, kept = _artifact(root, 1, "trace.db"), "lane_notes/harness.py"
    (root / kept).parent.mkdir()
    (root / kept).write_text("x")
    for old in (earlier, kept):
        os.utime(root / old, (then, then))
    own = _artifact(root, 2, "reading.json")
    for it in (4, 5):
        (root / f"iter_{it}").mkdir()
    (root / "iter_4" / "trace.db").symlink_to(root / earlier)  # cited by iteration 4
    (root / "iter_5" / "notes").symlink_to(root / "lane_notes", target_is_directory=True)  # and by iteration 5
    cited = [
        earlier,
        kept,
        "iter_4/trace.db",
        "iter_5/notes/harness.py",
        "iter_6/../iter_1/trace.db",
        str(root / earlier),
    ]
    for it, old in enumerate(cited, start=2):
        _iterate(
            lane, it, _stage("m-x.s1", "pass", {"region_us": 100.0}, [own, old]), _row(it, "PROBE", "LEARN", "m-x.s1")
        )
        a = _attempts(root, "m-x.s1")[-1]
        assert a["iteration"] == it and a["harness"] == "refused", (old, a)
        assert a["why"] == [f"artifact {old} was written before iteration {it} started"], (old, a["why"])
        own = _artifact(root, it + 1, "reading.json")
    # The iteration's directory replaced by a link to an earlier one's: what is cited through it is the earlier one's.
    (root / own).unlink()
    (root / "iter_8").rmdir()
    (root / "iter_8").symlink_to("iter_1", target_is_directory=True)
    _iterate(
        lane,
        8,
        _stage("m-x.s1", "pass", {"region_us": 100.0}, ["iter_8/trace.db"]),
        _row(8, "PROBE", "LEARN", "m-x.s1"),
    )
    a = _attempts(root, "m-x.s1")[-1]
    assert a["iteration"] == 8 and a["harness"] == "refused", a
    assert a["why"] == ["artifact iter_8/trace.db was written before iteration 8 started"], a["why"]
    assert _item(root, "m-x.s1")["status"] == "open"
    # A file written in place since the start is new by its date, as before; a link in the iteration's directory to
    # a file of the same directory is the iteration's.
    own = _artifact(root, 9, "reading.json")
    (root / kept).write_text("y")
    (root / "iter_9" / "task.py").write_text("z")
    os.utime(root / "iter_9" / "task.py", (then, then))
    (root / "iter_9" / "link.py").symlink_to(root / "iter_9" / "task.py")
    _iterate(
        lane,
        9,
        _stage("m-x.s1", "pass", {"region_us": 100.0}, [own, kept, "iter_9/link.py"]),
        _row(9, "PROBE", "LEARN", "m-x.s1"),
    )
    assert _attempts(root, "m-x.s1")[-1]["harness"] == "pass", _attempts(root, "m-x.s1")[-1]


def test_s4_needs_fix_or_stricter_and_a_keep(lane):
    lane = _served(lane)
    root = lane[0]
    _pass_s1(lane)
    for it, item, meas in (
        (2, "m-x.c.s2", {"snr_db": 31, "correct": True, "negative_control_fired": True}),
        (3, "m-x.c.s3", {"gap_share": 0.6}),
    ):
        _iterate(lane, it, _stage(item, "pass", meas, [_artifact(root, it)]), _row(it, "PROBE", "LEARN", item))
        assert _item(root, item)["status"] == "done"
    flags = {"switch_default_off": True}
    _iterate(lane, 4, _stage("m-x.c.s4", "pass", flags, [_artifact(root, 4)]), _row(4, "PROBE", "LEARN", "m-x.c.s4"))
    assert "S4 is declared by FIX or stricter; iteration 4 declared LEARN" in _attempts(root, "m-x.c.s4")[-1]["why"]
    _iterate(lane, 5, _stage("m-x.c.s4", "pass", flags, [_artifact(root, 5)]), _row(5, "REVERT", "FIX", "m-x.c.s4"))
    a = _attempts(root, "m-x.c.s4")[-1]
    assert a["harness"] == "fail" and "S4 needs the iteration to KEEP; it was REVERT" in a["why"]
    # A KEEP whose switches the harness did not serve on and pass is not S4 (arbor/measure/switches.py).
    _iterate(lane, 6, _stage("m-x.c.s4", "pass", flags, [_artifact(root, 6)]), _row(6, "KEEP", "FIX", "m-x.c.s4"))
    a = _attempts(root, "m-x.c.s4")[-1]
    assert a["harness"] == "fail" and any("no SWITCH: line was declared" in w for w in a["why"])
    _iterate(
        lane,
        7,
        _stage("m-x.c.s4", "pass", flags, [_artifact(root, 7)]),
        _row(7, "KEEP", "FIX", "m-x.c.s4", switches=NOT_RUN),
    )
    assert any("its check was not_run (no time is left" in w for w in _attempts(root, "m-x.c.s4")[-1]["why"])
    _iterate(
        lane,
        8,
        _stage("m-x.c.s4", "pass", flags, [_artifact(root, 8)]),
        _row(8, "KEEP", "FIX", "m-x.c.s4", switches=SERVED_ON),
    )
    assert _item(root, "m-x.c.s4")["status"] == "done"


def _to_s5(lane):
    root = lane[0]
    _pass_s1(lane)
    for it, item, meas, row in (
        (2, "m-x.c.s2", {"snr_db": 31, "correct": True, "negative_control_fired": True}, ("PROBE", "LEARN")),
        (3, "m-x.c.s3", {"gap_share": 0.6}, ("PROBE", "LEARN")),
        (4, "m-x.c.s4", {"switch_default_off": True}, ("KEEP", "FIX")),
    ):
        _iterate(
            lane,
            it,
            _stage(item, "pass", meas, [_artifact(root, it)]),
            _row(it, *row, item, **({"switches": SERVED_ON} if item.endswith("s4") else {})),
        )
    assert _item(root, "m-x.c.s4")["status"] == "done"


def test_s5_closes_from_a_booked_keep_that_cites_it(lane):
    root = lane[0]
    _to_s5(lane)
    # A booked KEEP that cites another item, and a WIN KEEP that is not booked: neither closes it.
    _iterate(lane, 5, "", _row(5, "KEEP", "WIN", "m-x.c.s4 — tidy", booked=True))
    assert _item(root, "m-x.c.s5")["status"] == "open" and _attempts(root, "m-x.c.s5") == []
    assert _iterate(lane, 6, "", _row(6, "KEEP", "WIN", "m-x.c.s5 — turn it on", booked=True)) == "stop"
    it = _item(root, "m-x.c.s5")
    assert it["status"] == "done" and it["evidence"]["iterations"] == [6]
    assert (root / "STOP").read_text().startswith("lane-closed:")


def test_s5_reverts_use_up_its_attempts(lane):
    root = lane[0]
    _to_s5(lane)
    _iterate(lane, 5, "", _row(5, "REVERT", "WIN", "m-x.c.s5 — on", reason="-1.9%"))
    assert _item(root, "m-x.c.s5")["status"] == "open"
    _iterate(lane, 6, "", _row(6, "INVALID", "WIN", "m-x.c.s5 — server never came up"))
    assert len(_attempts(root, "m-x.c.s5")) == 1  # not measured: not an attempt
    assert _iterate(lane, 7, "", _row(7, "REVERT", "WIN", "m-x.c.s5 — on again")) == "stop"
    it = _item(root, "m-x.c.s5")
    assert it["status"] == "killed" and "failed 2 of 2 attempts (iterations 5, 7)" in it["why"]


def test_a_stop_from_s1_kills_the_plan_and_closes_the_lane(lane):
    root, c, s = lane
    out = _stage("m-x.s1", "pass", {"region_us": 100.0, "gap_x_gate": 1.66}, [_artifact(root, 1)])
    assert _iterate(lane, 1, out, _row(1, "PROBE", "LEARN", "m-x.s1 — census")) == "stop"
    doc, _ = d.load(root)
    by = {x["id"]: x for x in doc["directions"]}
    assert by["m-x.s1"]["status"] == "below_floor" and "gap_x_gate 1.66 < 3" in by["m-x.s1"]["why"]
    assert all(
        by[i]["status"] == "killed" and by[i]["evidence"] == {"cascade": "m-x.s1", "iteration": 1}
        for i in by
        if i != "m-x.s1"
    )
    rec = json.loads((root / d.LANE_FILE).read_text())
    assert rec["counts"] == {"below_floor": 1, "killed": 4} and rec["lane"]["direction"] == "m-x"
    assert doc["phase"] == "closed" and s.lessons[-1]["phase"] == "lane-closed"
    # Nothing reopens: with STOP removed, the next advance stops again.
    (root / "STOP").unlink()
    assert d.advance(c, s, root) == "stop" and (root / "STOP").read_text().startswith("lane-closed:")


def test_a_declared_stop_must_be_the_plans_and_may_kill_an_item_unbuilt(lane):
    root = lane[0]
    out = _stage("m-x.s1", "stop", {"gap_x_gate": 4.2}, [_artifact(root, 1)])
    _iterate(lane, 1, out, _row(1, "PROBE", "LEARN", "m-x.s1"))
    a = _attempts(root, "m-x.s1")[-1]
    assert a["harness"] == "refused" and "the stop rule does not fire: gap_x_gate 4.2 ≥ 3" in a["why"]
    # c.s4 waits for c.s3, but a stop needs no order and no particular intent.
    out = _stage("m-x.c.s4", "stop", {}, [_artifact(root, 2)])
    _iterate(lane, 2, out, _row(2, "PROBE", "LEARN", "m-x.c.s4 — the hook cannot be narrowed"))
    it = _item(root, "m-x.c.s4")
    assert it["status"] == "killed" and _item(root, "m-x.c.s5")["status"] == "open"
    doc, _ = d.load(root)
    assert "**Blocked for good** (an item each comes after closed without passing): `m-x.c.s5`" in d.render(
        doc, lane[2], lane[1]
    )


def test_a_changed_plan_copy_settles_nothing(lane):
    root = lane[0]
    (root / stages.PLAN_COPY).write_text(PLAN.replace("30.0", "3.0"))
    out = _stage("m-x.s1", "pass", {"region_us": 100.0}, [_artifact(root, 1)])
    _iterate(lane, 1, out, _row(1, "PROBE", "LEARN", "m-x.s1"))
    doc, _ = d.load(root)
    assert any("changed since it was pinned" in (e.get("error") or "") for e in doc["events"])
    assert len(stages.load(root)["pending"]) == 1 and _item(root, "m-x.s1")["status"] == "open"


def test_the_other_kinds():
    keep, learn = _row(1, "KEEP", "FIX", "m-x.a"), _row(1, "PROBE", "LEARN", "m-x.a")
    arm = {"stage": "ARM", "gate": {}}
    assert stages.judge(arm, stages.KINDS["ARM"], {"points": [{"tp": 4}]}, learn)[0] == "fail"
    assert stages.judge(arm, stages.KINDS["ARM"], {"points": [{"tp": 4}, {"tp": 8}]}, learn)[0] == "pass"
    assert stages.judge({"gate": {}}, stages.KINDS["FRONTIER"], {}, learn)[0] == "fail"
    assert stages.judge({"gate": {}}, stages.KINDS["FRONTIER"], {}, keep)[0] == "pass"
    port = stages.KINDS["PORT"]
    assert "upstream_commit" in stages.judge({"gate": {}}, port, {}, keep)[1][0]
    assert stages.judge({"gate": {}}, port, {"upstream_commit": "abc123"}, keep)[0] == "pass"
    assert stages.judge({"gate": {}}, stages.KINDS["CORRECT"], {"negative_control_fired": True}, learn)[0] == "pass"
    assert stages.KINDS["AB"].booked and stages.KINDS["S5"].booked and not stages.KINDS["S4"].booked


def test_the_cap_is_waived_while_a_measuring_stage_is_next(lane):
    root = lane[0]
    doc, _ = d.load(root)
    assert stages.next_item(doc)["id"] == "m-x.s1" and d.waives_learn_cap(doc)
    _to_s5(lane)
    doc, _ = d.load(root)
    assert stages.next_item(doc)["id"] == "m-x.c.s5" and not d.waives_learn_cap(doc)


def test_the_program_shows_ready_items_their_gates_and_the_syntax(lane):
    root, c, s = lane
    doc, _ = d.load(root)
    text = d.render(doc, s, c)
    assert "## The lane — `m-x`: 0 of 5 items closed" in text
    assert "`m-x.s1` S1 Reference — Reference. Gate: `region_us` within 10 % of 100.0" in text
    assert "Stop when `gap_x_gate` < 3: below floor, and the plan stops" in text
    assert stages.STAGE_SYNTAX in text and "`m-x.c.s2`" in text
    # The turn is told the gate's rule as the gate holds it: a file in the iteration's own directory, whatever its date.
    assert "a file in its directory `iter_N/` whatever its date" in text and "written during this iteration" not in text
    assert "waived for the plan's measuring stages" in d.waiver_block(doc)


def test_the_skills_own_example_parses():
    """kernel-plan.md §5's block, the one an agent copies."""
    text = KERNEL_PLAN.read_text()
    ((raw, err),) = stages._blocks(text[text.index("### The `## Items` block") : text.index("## 6.")])
    items, errs = stages.validate_items(raw)
    assert not err and not errs and [it["stage"] for it in items] == ["S1", "S2", "S3", "S4", "S5"]


def test_check_notes_a_forged_gate_flag_the_driver_prints(tmp_path, capsys):
    plan = tmp_path / "plan.md"
    plan.write_text(PLAN.replace('"require": ["correct"]', '"require": ["correct", "topk_identical"]'))
    assert stages.forge_driver_flags({"stage": "S2", "gate": {"require": ["correct", "topk_identical"]}}) == [
        "topk_identical"
    ]
    assert stages.forge_driver_flags({"stage": "S4", "gate": {"require": ["switch_default_off"]}}) == []
    assert stages.main(["check", str(plan)]) == 0
    out = capsys.readouterr().out
    assert "NOTE c.s2" in out and "`check: topk_identical True`" in out and "NOTE c.s4" not in out


def test_check_notes_a_forged_gate_measure_the_turn_declares(tmp_path, capsys):
    """PLAN's S3 measures `gap_share`, the S3 turn's own number, which no forged report holds."""
    plan = tmp_path / "plan.md"
    plan.write_text(PLAN)
    assert stages.forge_turn_measure({"stage": "S3", "gate": {"measure": "gap_share", "min": 0.5}}) == "gap_share"
    assert stages.forge_turn_measure({"stage": "S3", "gate": {"measure": "speedup_total", "min": 1.4}}) is None
    assert stages.forge_turn_measure({"stage": "S3", "gate": {"measure": "case_speedup.r40", "min": 1.0}}) is None
    assert stages.forge_turn_measure({"stage": "S1", "gate": {"measure": "gap_x_gate", "min": 2.0}}) is None
    assert stages.main(["check", str(plan)]) == 0
    out = capsys.readouterr().out
    assert "NOTE c.s3" in out and "`gap_share` is in no forge's report" in out and "NOTE c.s2" not in out


def test_check_dossier_validates_a_rounds_plan_items(tmp_path):
    import subprocess
    import sys

    (tmp_path / "11.u1-plan-x.md").write_text(PLAN)
    (tmp_path / "11.u1-plan-y.md").write_text('## Items\n\nITEMS: [{"id": "s1", "stage": "S9"}]\n')
    (tmp_path / "11.u1-plan-z.md").write_text("# A plan from before stage gates\n")
    p = subprocess.run(
        [
            sys.executable,
            str(KERNEL_PLAN.parent / "check-dossier.py"),
            str(tmp_path),
            "--round",
            "u1",
            "--no-index",
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    rows = {os.path.basename(r["file"]): r for r in json.loads(p.stdout)["files"] if r["part"] == "plan items (ITEMS:)"}
    assert rows["11.u1-plan-x.md"]["ok"] and "5 items" in rows["11.u1-plan-x.md"]["why"]
    assert not rows["11.u1-plan-y.md"]["ok"] and "S9" in rows["11.u1-plan-y.md"]["why"]
    assert rows["11.u1-plan-z.md"]["ok"] and "no ITEMS block" in rows["11.u1-plan-z.md"]["why"]


def test_cli(lane, tmp_path, capsys):
    root = lane[0]
    plan = tmp_path / "11.u1-plan-x.md"
    assert stages.main(["check", str(plan)]) == 0
    assert "OK: 5 items; order: s1 -> c.s2 -> c.s3 -> c.s4 -> c.s5" in capsys.readouterr().out
    bad = tmp_path / "bad.md"
    bad.write_text('ITEMS: [{"id": "s1", "stage": "S7"}]')
    assert stages.main(["check", str(bad)]) == 1
    assert stages.main(["show", "--session", str(root)]) == 0
    assert "m-x.c.s5" in capsys.readouterr().out
    other = tmp_path / "other"
    assert (
        stages.main(
            [
                "seed",
                "--config",
                str(tmp_path / "campaign.json"),
                "--direction",
                "m-y",
                "--plan",
                str(plan),
                "--session",
                str(other),
                "--run",
                "r1",
                "--lane",
                "l2",
            ]
        )
        == 0
    )
    doc, _ = d.load(other)
    assert doc["lane"]["run"] == "r1" and doc["lane"]["lane"] == "l2" and doc["directions"][0]["id"] == "m-y.s1"
    assert (
        stages.main(
            [
                "seed",
                "--config",
                str(tmp_path / "campaign.json"),
                "--direction",
                "m-y",
                "--plan",
                str(bad),
                "--session",
                str(tmp_path / "third"),
            ]
        )
        == 1
    )


# ── end to end: one plan as one campaign ──────────────────────────────────────


E2E_PLAN = """# Kernel plan: the draft's switch

## Items

ITEMS: [
 {"id": "s1", "stage": "S1", "title": "Reference", "gate": {"require": ["reference"]}},
 {"id": "s4", "stage": "S4", "title": "In tree, off", "after": ["s1"], "gate": {"require": ["switch_default_off"]}},
 {"id": "s5", "stage": "S5", "title": "The A/B", "after": ["s4"]}]
"""


def test_a_seeded_document_campaign_runs_its_plan_to_lane_closed(doc_campaign, tmp_path, monkeypatch):
    """run_iteration, as the driver calls it, with a scripted agent: S1, S4, S5, then the lane closes."""
    from arbor.policy import claude_loop

    cfg, root, session, ws, edits = doc_campaign
    programs = []
    build = claude_loop._build_agent_prompt
    monkeypatch.setattr(
        claude_loop.propose,
        "_build_agent_prompt",
        lambda program, *a, **kw: programs.append(program) or build(program, *a, **kw),
    )
    plan = tmp_path / "11.u1-plan-doc.md"
    plan.write_text(E2E_PLAN)
    stages.seed(cfg, "m-doc", plan)

    def artifact(it, name):
        p = session / f"iter_{it}" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
        return f"iter_{it}/{name}"

    def s1(draft: Path) -> str:  # a LEARN: no tree change, a ledger FACT and an artifact
        return (
            'LEDGER: {"id": "f-ref", "type": "FACT", "claim": "the reference reproduces"}\n'
            + _stage("m-doc.s1", "pass", {"reference": True}, [artifact(1, "ref.json")], ["f-ref"])
            + "\nDONE: m-doc.s1 — measured the reference\nINTENT: LEARN"
        )

    def s4(draft: Path) -> str:  # a FIX that lands the change, off
        draft.write_text(draft.read_text() + "\n## 1. Switch\n\nOff.\n")
        return (
            _stage("m-doc.s4", "pass", {"switch_default_off": True}, [artifact(2, "switch.json")])
            + "\nDONE: m-doc.s4 — the switch, off by default\nINTENT: FIX"
        )

    def s5(draft: Path) -> str:  # the WIN that turns it on; its booked KEEP closes s5
        draft.write_text(draft.read_text() + "\n## 2. On\n\nOn.\n")
        return "DONE: m-doc.s5 — turn it on\nINTENT: WIN"

    edits += [s1, s4, s5]
    results = [claude_loop.run_iteration(str(cfg), str(root), str(session), n) for n in (1, 2, 3, 4)]
    assert [r["decision"] for r in results] == ["PROBE", "KEEP", "KEEP", "STOPPED"]
    assert not edits  # the fourth iteration ran no agent
    assert "## The lane — `m-doc`: 0 of 3 items closed" in programs[0] and "waived for the plan's" in programs[0]
    assert "`m-doc.s4` S4 In tree" in programs[1] and "`m-doc.s5` S5 A/B" in programs[2]
    assert (session / "STOP").read_text().startswith("lane-closed:")
    rec = json.loads((session / d.LANE_FILE).read_text())
    assert rec["counts"] == {"done": 3}
    by = {i["id"]: i for i in rec["items"]}
    assert by["m-doc.s1"]["evidence"]["ledger"] == ["f-ref"] and by["m-doc.s5"]["evidence"]["iterations"] == [3]
    assert all(isinstance(i["wall_s"], float) and i["wall_s"] > 0 for i in rec["items"])
    st = stages.load(session)
    assert [a["harness"] for i in st["items"].values() for a in i["attempts"]] == ["pass", "pass", "pass"]
    assert st["items"]["m-doc.s4"]["attempts"][0]["intent"] == "FIX"
    state = CampaignState.load(session / "session.json")
    assert state.lessons[-1]["decision"] == "MAP_ROUND" and state.lessons[-1]["phase"] == "lane-closed"


# ── a booked stage that served a faster kernel under the bar ─────────────────────────────────────────────────────────

UNDER = {"bar_pct": 2.0, "band_pct": 1.0}


def test_s5_that_served_a_faster_kernel_under_the_bar_closes_below_floor(lane):
    """It closed `killed`, as a kernel that lost does: a correct kernel that read above the kept tree twice, by less
    than the bar, ended with the ones that failed, and nothing collected it."""
    root = lane[0]
    _to_s5(lane)
    _iterate(lane, 5, "", _row(5, "REVERT", "WIN", "m-x.c.s5 — on", under_bar={"delta_pct": 0.9, **UNDER}))
    assert _item(root, "m-x.c.s5")["status"] == "open" and _attempts(root, "m-x.c.s5")[-1]["under_bar"]
    assert (
        _iterate(lane, 6, "", _row(6, "REVERT", "WIN", "m-x.c.s5 — on again", under_bar={"delta_pct": 1.3, **UNDER}))
        == "stop"
    )
    it = _item(root, "m-x.c.s5")
    assert it["status"] == "below_floor"
    assert it["evidence"] == {"iterations": [5, 6], "under_bar": [0.9, 1.3], "band_pct": 1.0}, "and their band"
    assert "read above the kept tree and under the bar in each of its 2 attempts" in it["why"]
    assert "+0.90 %, +1.30 %" in it["why"] and "too little to keep alone" in it["why"]


def test_s5_with_one_attempt_that_was_not_a_faster_kernel_is_killed_as_before(lane):
    root = lane[0]
    _to_s5(lane)
    _iterate(lane, 5, "", _row(5, "REVERT", "WIN", "m-x.c.s5 — on", under_bar={"delta_pct": 0.9, **UNDER}))
    _iterate(lane, 6, "", _row(6, "REVERT", "WIN", "m-x.c.s5 — on again", reason="-1.9%"))  # it read below
    it = _item(root, "m-x.c.s5")
    assert it["status"] == "killed" and "failed 2 of 2 attempts (iterations 5, 6)" in it["why"]
    assert stages.under_bar([{"harness": "fail", "under_bar": {"delta_pct": 0.9}}, {"harness": "refused"}]) == [0.9]
    assert stages.under_bar([{"harness": "fail", "under_bar": {"delta_pct": -0.2}}]) is None
    assert stages.under_bar([]) is None and stages.under_bar([{"harness": "pass"}]) is None


def test_the_band_a_stage_s_readings_were_taken_against_is_the_widest_its_rows_named():
    fail = lambda **u: {"harness": "fail", "under_bar": {"delta_pct": 0.5, **u}}  # noqa: E731
    assert stages.under_bar_band([fail(band_pct=1.0), fail(band_pct=1.5), {"harness": "refused"}]) == 1.5
    assert stages.under_bar_band([fail(), fail(band_pct=None)]) is None, "no row named one"
    assert stages.under_bar_band([]) is None


def test_an_s5_attempt_declared_by_a_stage_line_keeps_its_reading(lane):
    """The prompt says the booked stage needs no STAGE line, and agents write one. Such an attempt took another
    path that never carried the reading, and the loop that reads the rows then passed the iteration over as
    seen: two readings above the kept tree, and the kernel was killed."""
    root = lane[0]
    _to_s5(lane)
    _iterate(
        lane,
        5,
        _stage("m-x.c.s5", "fail", {}),
        _row(5, "REVERT", "WIN", "m-x.c.s5 — on", under_bar={"delta_pct": 1.5, **UNDER}),
    )
    assert _attempts(root, "m-x.c.s5")[-1]["under_bar"]["delta_pct"] == 1.5, "declared, and its reading is kept"
    _iterate(
        lane,
        6,
        _stage("m-x.c.s5", "pass", {}),
        _row(6, "REVERT", "WIN", "m-x.c.s5 — on again", under_bar={"delta_pct": 1.6, **UNDER}),
    )
    it = _item(root, "m-x.c.s5")
    assert it["status"] == "below_floor" and it["evidence"]["under_bar"] == [1.5, 1.6], it["why"]


def test_s5_stopped_after_it_was_served_under_the_bar_closes_below_floor(lane):
    """A plan gave S5 two attempts. The first read far under the bar, the turn rightly spent no second and declared
    the stage stopped, and a stop closed the item `killed`: a correct kernel, in the tree behind its switch and
    faster, ended with the ones that lost, while the turn's own text called it a sub-floor bundle member."""
    root = lane[0]
    _to_s5(lane)
    _iterate(lane, 5, "", _row(5, "REVERT", "WIN", "m-x.c.s5 — on", under_bar={"delta_pct": 12.34, **UNDER}))
    assert _item(root, "m-x.c.s5")["status"] == "open"
    _iterate(lane, 6, _stage("m-x.c.s5", "stop", {}), _row(6, "PROBE", "LEARN", "m-x.c.s5 — stopped below the floor"))
    it = _item(root, "m-x.c.s5")
    assert it["status"] == "below_floor", it["why"]
    assert it["evidence"]["under_bar"] == [12.34] and it["evidence"]["band_pct"] == 1.0
    assert it["evidence"]["iterations"] == [5] and it["evidence"]["stopped"] == 6
    assert (
        "stopped at iteration 6, after it read above the kept tree and under the bar (iteration 5: +12.34 %)"
        in it["why"]
    )


def test_s5_stopped_with_nothing_served_under_the_bar_is_killed_as_before(lane):
    root = lane[0]
    _to_s5(lane)
    _iterate(lane, 5, _stage("m-x.c.s5", "stop", {}), _row(5, "PROBE", "LEARN", "m-x.c.s5 — stopped"))
    it = _item(root, "m-x.c.s5")
    assert it["status"] == "killed" and it["why"].startswith("S5 stopped at iteration 5")
    assert "under_bar" not in (it.get("evidence") or {})


def test_s5_stopped_after_a_reading_below_the_kept_tree_is_killed(lane):
    """One attempt that was not a faster kernel: the stop has no measured gain to bring."""
    root = lane[0]
    _to_s5(lane)
    _iterate(lane, 5, "", _row(5, "REVERT", "WIN", "m-x.c.s5 — on", reason="-1.9%"))
    _iterate(lane, 6, _stage("m-x.c.s5", "stop", {}), _row(6, "PROBE", "LEARN", "m-x.c.s5 — stopped"))
    assert _item(root, "m-x.c.s5")["status"] == "killed"


# ── a stop declared in the turn that served the stage ────────────────────────────────────────────────────────────────


def test_a_stop_in_the_turn_that_served_under_the_bar_counts_that_reading(lane):
    """A declaration is judged before the rows are read. A turn that served S5, read above the kept tree's and
    under the bar, and stopped the stage in the same output had no reading booked when its stop was judged: the
    kernel was killed. The program's line for a booked stage names `stop`, so a turn may serve and stop at once."""
    root = lane[0]
    _to_s5(lane)
    _iterate(
        lane,
        5,
        _stage("m-x.c.s5", "stop", {}),
        _row(5, "REVERT", "WIN", "m-x.c.s5 — on", under_bar={"delta_pct": 7.88, **UNDER}),
    )
    it = _item(root, "m-x.c.s5")
    assert it["status"] == "below_floor", it["why"]
    assert it["evidence"]["under_bar"] == [7.88] and it["evidence"]["iterations"] == [5]
    assert it["evidence"]["stopped"] == 5
    assert [a["harness"] for a in _attempts(root, "m-x.c.s5")] == ["fail", "stop"], "the reading, then the stop"


def test_a_stop_in_a_turn_that_read_below_the_kept_tree_kills_after_an_earlier_reading_under_the_bar(lane):
    """The other side of the same order: an earlier reading under the bar, then a turn that served again, lost,
    and stopped. Judged before that turn's row, the stop saw only the earlier reading and filed the kernel."""
    root = lane[0]
    _to_s5(lane)
    _iterate(lane, 5, "", _row(5, "REVERT", "WIN", "m-x.c.s5 — on", under_bar={"delta_pct": 0.9, **UNDER}))
    _iterate(lane, 6, _stage("m-x.c.s5", "stop", {}), _row(6, "REVERT", "WIN", "m-x.c.s5 — on again", reason="-1.9%"))
    it = _item(root, "m-x.c.s5")
    assert it["status"] == "killed", it["why"]
    assert "under_bar" not in (it.get("evidence") or {})


def test_a_stop_in_a_turn_whose_change_was_booked_does_not_undo_the_keep(lane):
    """The turn served the stage, the gate kept and booked it, and its output also said stop: the stage passed."""
    root = lane[0]
    _to_s5(lane)
    _iterate(lane, 5, _stage("m-x.c.s5", "stop", {}), _row(5, "KEEP", "WIN", "m-x.c.s5 — on", booked=True))
    assert _item(root, "m-x.c.s5")["status"] == "done"


def test_only_a_booked_stage_s_stop_reads_the_readings_under_the_bar(lane):
    """S4 is kept by the gate, not booked: a row of its attempt may carry `under_bar` (its FIX was reverted on a
    reading above the kept tree's), and a stop of it is still a stop. The rule is the booked stage's alone."""
    root = lane[0]
    _pass_s1(lane)
    for it, item, meas in (
        (2, "m-x.c.s2", {"snr_db": 31, "correct": True, "negative_control_fired": True}),
        (3, "m-x.c.s3", {"gap_share": 0.6}),
    ):
        _iterate(lane, it, _stage(item, "pass", meas, [_artifact(root, it)]), _row(it, "PROBE", "LEARN", item))
    _iterate(
        lane,
        4,
        _stage("m-x.c.s4", "fail", {"switch_default_off": True}, [_artifact(root, 4)]),
        _row(4, "REVERT", "FIX", "m-x.c.s4", under_bar={"delta_pct": 0.9, **UNDER}),
    )
    assert _item(root, "m-x.c.s4")["status"] == "open" and _attempts(root, "m-x.c.s4")[-1].get("under_bar")
    _iterate(lane, 5, _stage("m-x.c.s4", "stop", {}, [_artifact(root, 5)]), _row(5, "PROBE", "LEARN", "m-x.c.s4"))
    it = _item(root, "m-x.c.s4")
    assert it["status"] == "killed" and "under_bar" not in (it.get("evidence") or {}), it["why"]


def test_the_program_s_line_for_a_booked_stage_says_what_a_reading_under_the_bar_comes_to(lane):
    """A turn closed the item in a LEARN, which the map refused, and then stopped it: two iterations to give a
    stage up. The line names `stop`, and says the kernel is kept; only a booked stage's line says so."""
    root = lane[0]
    items = stages.plan_items(root, d.load(root)[0])
    booked = stages.gate_text(items["m-x.c.s5"])
    assert "is not killed: it closes below the floor and is kept for the sub-floor bundle" in booked
    assert "declare `stop` with a STAGE line: it closes the same way" in booked
    for iid in ("m-x.s1", "m-x.c.s2", "m-x.c.s3", "m-x.c.s4"):
        assert "sub-floor bundle" not in stages.gate_text(items[iid]), iid

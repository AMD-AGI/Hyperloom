# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""No direction map without a profile of the served config (arbor/profile_gate.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arbor import directions as d
from arbor import profile_gate as g
from arbor.tests.test_directions import MAP3, _campaign, _state


@pytest.fixture(autouse=True)
def _gate_on(monkeypatch):
    """The suite turns the gate off (conftest.py); here it is the subject."""
    monkeypatch.setattr(g, "ENFORCE", True)


def _served(c, flags="--tp 4"):
    c.config.update(server_flags=flags, server_env={"A": "1"})
    return c


def _kept(root: Path, head: str, iteration=0, verdict="start"):
    (root / "kept.json").write_text(
        json.dumps({"workspace": head, "trees": {}, "iteration": iteration, "verdict": verdict})
    )


def _profile(root: Path, name="p1"):
    p = root / "profiles" / name
    p.mkdir(parents=True, exist_ok=True)
    (p / "PROFILE.md").write_text("# a profile\n")
    return p


def _record(c, root: Path, name="p1", running=14.0, steady=14.0, reason="", later=0.0):
    """The profiler's capture record; ``later`` dates it after a round that started within the clock's resolution."""
    doc = g.record(root, c.config, name, g.Capture((600, 1200), running, steady, reason))
    if later:
        doc["capture"]["recorded_ts"] += later
        (root / "profiles" / name / g.STAMP).write_text(json.dumps(doc))
    return doc


def _set_map(c, s, root: Path, it=1):
    d.advance(c, s, root)
    d.apply_output(d.Run(c, s, root), MAP3, it)
    s.iteration = it


def test_a_set_map_waits_for_a_profile_then_starts_on_one(tmp_path):
    c, s = _served(_campaign(tmp_path)), _state(0)
    _kept(tmp_path, "aaa")
    _set_map(c, s, tmp_path)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "bootstrap" and doc["pending"] and doc["profile_gate"]["held"]
    assert "THE MAP WAITS FOR A PROFILE" in d.render(doc, s, c)
    assert any("waits for a profile" in (e.get("error") or "") for e in doc["events"])

    _profile(tmp_path)  # a report alone: Arbor stamps it, and asks for the record
    s.iteration = 2
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["pending"] and "has no capture record" in doc["profile_gate"]["held"]
    assert g.RECORD in d.render(doc, s, c)
    stamp = json.loads((tmp_path / "profiles" / "p1" / g.STAMP).read_text())
    assert stamp["source"] == "found" and stamp["heads"]["workspace"] == "aaa"

    _record(c, tmp_path)
    s.iteration = 3
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and doc["map_round"] == 1 and doc["profile_gate"] == {"profile": "p1"}
    stamp = json.loads((tmp_path / "profiles" / "p1" / g.STAMP).read_text())
    assert stamp["schema"] == g.SCHEMA and stamp["source"] == "found, then recorded"
    assert stamp["heads"]["workspace"] == "aaa" and stamp["launch"] == g.launch_hash(c.config)
    assert stamp["capture"]["window_s"] == [600.0, 1200.0] and stamp["capture"]["running"] == 14.0


def test_a_profile_from_before_a_keep_does_not_count(tmp_path):
    c, s = _served(_campaign(tmp_path)), _state(0)
    _kept(tmp_path, "aaa")
    _profile(tmp_path, "root")
    assert g.stamp_new(c, s, tmp_path) == ["root"]
    _kept(tmp_path, "bbb", iteration=3, verdict="KEEP")  # a KEEP moved the served tree
    _set_map(c, s, tmp_path, it=4)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["pending"] and "tree bbb" in doc["profile_gate"]["held"]

    _profile(tmp_path, "after-keep")
    assert _record(c, tmp_path, "after-keep")["source"] == "profiler"
    s.iteration = 5
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and doc["profile_gate"] == {"profile": "after-keep"}


def test_a_resumed_session_reuses_a_stamp_that_matches(tmp_path):
    c, s = _served(_campaign(tmp_path)), _state(0)
    _kept(tmp_path, "aaa")
    _profile(tmp_path)
    _record(c, tmp_path)
    # A new process (a resume) sets a map: the stamp from before still measured what is served.
    c2, s2 = _served(_campaign(tmp_path)), _state(1)
    _set_map(c2, s2, tmp_path, it=2)
    d.advance(c2, s2, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active"


def test_another_launch_or_operating_point_is_another_config(tmp_path):
    c, s = _served(_campaign(tmp_path)), _state(0)
    _kept(tmp_path, "aaa")
    _profile(tmp_path)
    g.stamp_new(c, s, tmp_path)
    stamp = json.loads((tmp_path / "profiles" / "p1" / g.STAMP).read_text())
    assert g.matches(stamp, g.served(c, s, tmp_path))
    assert not g.matches(stamp, g.served(_served(_campaign(tmp_path), flags="--tp 8"), s, tmp_path))
    other = dict(stamp, scope=dict(stamp["scope"], concurrency=64))
    now = g.served(c, s, tmp_path)
    now["scope"]["concurrency"] = 32
    assert not g.matches(other, now)
    # An image docker could not read is unknown, not different.
    now["scope"].update(concurrency=64, image=None)
    assert g.matches(dict(other, scope=dict(other["scope"], image="sha256:x")), now)


def test_the_opt_out_needs_its_reason(tmp_path):
    c, s = _served(_campaign(tmp_path)), _state(0)
    c.config["profile_before_map"] = False
    assert g.refusals(c) and "profile_before_map_reason" in g.refusals(c)[0]
    c.config["profile_before_map_reason"] = "a document campaign: no server to profile"
    assert g.refusals(c) == []
    _set_map(c, s, tmp_path)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and doc["profile_gate"] == {"waived": "a document campaign: no server to profile"}

    pack_only = _campaign(tmp_path)
    pack_only.pack.profile_before_map, pack_only.pack.profile_before_map_reason = False, ""
    assert g.refusals(pack_only)
    pack_only.pack.profile_before_map = "no"
    assert "true or false" in g.refusals(pack_only)[0]


def test_under_a_host_its_profile_stands_for_the_root(tmp_path):
    c, s = _served(_campaign(tmp_path)), _state(0)
    c.config.update(mode="component", component={"profile": str(tmp_path / "host_profile.json")})
    _kept(tmp_path, "root")
    _set_map(c, s, tmp_path)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and "host" in doc["profile_gate"]["profile"]

    # A later map, after a KEEP: the host's profile was of the root, so it waits for one of the kept tree.
    doc2 = dict(doc, map_round=1)
    _kept(tmp_path, "kept", iteration=4, verdict="KEEP")
    assert not g._host_profile(c, doc2, tmp_path)


def test_a_gate_that_cannot_check_holds_nothing(tmp_path, monkeypatch):
    c, s = _served(_campaign(tmp_path)), _state(0)
    monkeypatch.setattr(g, "served", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    doc = {"pending": {"directions": []}}
    assert g.hold(c, s, tmp_path, doc) is None and "boom" in doc["profile_gate"]["unchecked"]


def test_version_names_the_gate():
    from arbor import version

    info = version.info()
    assert info["profile_gate"]["opt_out"] == "profile_before_map"


def test_a_map_that_waits_stays_the_master_s_and_goes_to_a_worker_once_profiled(tmp_path):
    from arbor import roles
    from arbor.lifecycle import MASTER, WORKER

    c, s = _served(_campaign(tmp_path)), _state(0)
    _kept(tmp_path, "aaa")
    _set_map(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    before = sorted(p.name for p in tmp_path.rglob("*"))
    assert g.waiting(c, s, tmp_path, doc) and roles.role_of(c, s, tmp_path) == MASTER
    assert sorted(p.name for p in tmp_path.rglob("*")) == before, "asking which side is next writes nothing"

    p = _profile(tmp_path)  # a report without its capture record still waits
    assert g.waiting(c, s, tmp_path, doc) and roles.role_of(c, s, tmp_path) == MASTER
    assert not (p / g.STAMP).exists()

    _record(c, tmp_path)
    assert not g.waiting(c, s, tmp_path, doc) and roles.role_of(c, s, tmp_path) == WORKER
    _kept(tmp_path, "bbb", iteration=3, verdict="KEEP")  # the tree moved: the profile is of another one
    assert g.waiting(c, s, tmp_path, doc) and roles.role_of(c, s, tmp_path) == MASTER

    c.config.update(profile_before_map=False, profile_before_map_reason="no server to profile")
    assert not g.waiting(c, s, tmp_path, doc) and roles.role_of(c, s, tmp_path) == WORKER


# ── the capture record: the profile's content ─────────────────────────────────


def test_a_window_that_caught_the_ramp_does_not_count(tmp_path):
    c, s = _served(_campaign(tmp_path)), _state(0)
    _kept(tmp_path, "aaa")
    _profile(tmp_path, "ramp")
    _record(c, tmp_path, "ramp", running=1.6, steady=14.0)
    _set_map(c, s, tmp_path)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    held = doc["profile_gate"]["held"]
    assert doc["pending"] and "`ramp` is of this config" in held and "caught the ramp" in held

    _profile(tmp_path, "steady")
    _record(c, tmp_path, "steady", running=11.5, steady=14.0)  # 82 % of the steady count
    s.iteration = 2
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and doc["profile_gate"] == {"profile": "steady"}


def test_what_a_capture_record_must_hold():
    ok = {"candidate": False, "capture": {"window_s": [600, 1200], "running": 14.0, "steady_running": 14.0}}
    assert g.content_problem(ok) is None
    assert "no capture record" in g.content_problem({})
    assert "no window" in g.content_problem({"capture": {"running": 3.0, "steady_running": 3.0}})
    assert "no window" in g.content_problem({"capture": dict(ok["capture"], window_s=[1200, 600])})
    assert "in flight inside the window" in g.content_problem({"capture": {"window_s": [0, 60]}})
    assert "neither" in g.content_problem({"capture": {"window_s": [0, 60], "running": 3.0}})
    stated = {
        "candidate": False,
        "capture": {"window_s": [0, 60], "running": 32.0, "steady_reason": "a closed loop at C32"},
    }
    assert g.content_problem(stated) is None
    assert "candidate" in g.content_problem(dict(ok, candidate=True))


def test_a_tree_whose_state_cannot_be_told_does_not_count():
    """Decision C: unknown is not clean. A campaign with no workspace of its own has no tree to be a candidate of."""
    ok = {"capture": {"window_s": [600, 1200], "running": 14.0, "steady_running": 14.0}}
    assert "cannot be told whether the tree" in g.content_problem(dict(ok, candidate=None))
    assert "cannot be told whether the tree" in g.content_problem(ok), "a stamp that never said is unknown too"
    assert g.content_problem(dict(ok, candidate=None, tree=False)) is None
    assert g.content_problem(dict(ok, candidate=None), tree=False) is None, "a stamp from before stamps said so"
    assert "in flight inside the window" in g.content_problem({"candidate": None, "capture": {"window_s": [0, 9]}}), (
        "what the capture lacks is said first"
    )


def test_a_steady_count_of_zero_is_no_count(tmp_path, capsys, monkeypatch):
    """A steady count that is not positive checks nothing, so it is not recorded as one: the map's record reads
    'stated, not checked', and the command refuses it."""
    c, s = _served(_campaign(tmp_path)), _state(0)
    _kept(tmp_path, "aaa")
    _profile(tmp_path)
    doc = _record(c, tmp_path, steady=0, reason="a closed loop")
    assert "steady_running" not in doc["capture"]
    _set_map(c, s, tmp_path)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["profile_gate"]["steady"].startswith("stated, not checked")
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps(c.config))
    monkeypatch.setattr("arbor.pack.load_campaign", lambda path, root: c)
    rc = g.main(
        [
            "record",
            "p1",
            "--session",
            str(tmp_path),
            "--config",
            str(cfg),
            "--window",
            "0:60",
            "--running",
            "3",
            "--steady-running",
            "0",
            "--steady-reason",
            "x",
        ]
    )
    assert rc == 2 and "above 0" in capsys.readouterr().err


def test_a_steady_state_that_is_stated_is_recorded_as_not_checked(tmp_path):
    c, s = _served(_campaign(tmp_path)), _state(0)
    _kept(tmp_path, "aaa")
    _profile(tmp_path)
    _record(c, tmp_path, steady=None, reason="a closed loop: C32 in flight once the first 32 are sent")
    _set_map(c, s, tmp_path)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and doc["profile_gate"]["steady"].startswith("stated, not checked: a closed loop")


def test_a_profile_of_a_candidate_tree_does_not_count(tmp_path, monkeypatch):
    c, s = _served(_campaign(tmp_path)), _state(0)
    _kept(tmp_path, "aaa")
    monkeypatch.setattr(g, "_candidate", lambda config, session: True)
    _profile(tmp_path)
    assert _record(c, tmp_path)["candidate"] is True
    _set_map(c, s, tmp_path)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["pending"] and "candidate" in doc["profile_gate"]["held"]


def test_the_record_command(tmp_path, monkeypatch, capsys):
    c = _served(_campaign(tmp_path))
    _kept(tmp_path, "aaa")
    monkeypatch.setattr(g, "_session_config", lambda args: (tmp_path, c.config, 0))
    _profile(tmp_path)
    assert g.main(["record", "p1", "--window", "600:1200", "--running", "13.9", "--steady-running", "14"]) == 0
    assert "it counts for a map" in capsys.readouterr().out
    assert g.main(["record", "p2", "--window", "0:120", "--running", "2", "--steady-running", "14"]) == 1
    out = capsys.readouterr().out
    assert "is not written yet" in out and "caught the ramp" in out
    assert g.main(["record", "p3", "--window", "0:120", "--running", "2"]) == 2
    with pytest.raises(SystemExit):
        g.main(["record", "p4", "--window", "120:0", "--running", "2", "--steady-running", "2"])
    assert g.main(["show"]) == 0
    out = capsys.readouterr().out
    assert "p1: counts" in out and "  p2:" not in out, "a directory without its report is not a profile"


# ── unmeasured directions, ranked again once a profile arrives ────────────────


def test_a_map_that_starts_without_a_profile_is_unmeasured_and_is_ranked_again_on_one(tmp_path):
    c, s = _served(_campaign(tmp_path)), _state(0)
    c.config.update(profile_before_map=False, profile_before_map_reason="the first pass has no node")
    _kept(tmp_path, "aaa")
    _set_map(c, s, tmp_path)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and all(x["measured"] is False for x in doc["directions"])
    text = d.render(doc, s, c)
    assert "unmeasured" in text and "rank the unmeasured directions again" not in text

    _profile(tmp_path)
    _record(c, tmp_path, later=10)
    s.iteration = 2
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["rerank"]["profile"] == "p1" and doc["rerank"]["since"] == 2
    text = d.render(doc, s, c)
    assert "Profile `p1` arrived: rank the unmeasured directions again" in text and "`m-a`, `m-b`, `m-r`" in text

    events = d.apply_output(d.Run(c, s, tmp_path), 'DIRECTION: {"id": "m-b", "measured": true}', 2)
    assert any("gives its measured ceiling" in (e.get("error") or "") for e in events)
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-b", "measured": true, "ceiling": "+6%", "rank": 1}\n'
        'DIRECTION: {"id": "m-a", "measured": true, "ceiling": "+1%", "rank": 2}\n'
        'DIRECTION: {"id": "m-r", "status": "killed", "why": "the profile: 0.2 % of a step"}',
        2,
    )
    doc, _ = d.load(tmp_path)
    by = {x["id"]: x for x in doc["directions"]}
    assert by["m-b"]["measured"] is True and by["m-b"]["ceiling"] == "+6%" and by["m-b"]["rank"] == 1
    assert by["m-a"]["rank"] == 2 and by["m-b"]["measured_at"] == 2 and by["m-r"]["status"] == "killed"

    s.iteration = 3
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["rerank"]["done_at"] == 3 and "rank the unmeasured directions again" not in d.render(doc, s, c)


def test_a_direction_the_agent_marks_unmeasured_waits_for_a_later_profile(tmp_path):
    c, s = _served(_campaign(tmp_path)), _state(0)
    _kept(tmp_path, "aaa")
    _profile(tmp_path, "c32")
    _record(c, tmp_path, "c32")
    d.advance(c, s, tmp_path)
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A", "rank": 1, '
        '"ceiling": "+2%"}, {"id": "m-coll", "kind": "increment", "title": "collectives", '
        '"rank": 2, "ceiling": "unknown: no counters yet", "measured": false}]',
        1,
    )
    s.iteration = 1
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    by = {x["id"]: x for x in doc["directions"]}
    assert doc["phase"] == "active" and by["m-coll"]["measured"] is False and "measured" not in by["m-a"]
    assert not doc.get("rerank"), "the profile the map started on is not one that arrived"
    assert "[increment #2 ceiling unknown: no counters yet unmeasured]" in d.render(doc, s, c)

    _profile(tmp_path, "c32-counters")
    _record(c, tmp_path, "c32-counters", later=10)
    s.iteration = 2
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["rerank"]["profile"] == "c32-counters"
    assert "without measured evidence: `m-coll`. " in d.render(doc, s, c)


def test_measured_travels_with_a_direction():
    e, err = d._entry({"id": "m-x", "kind": "increment", "title": "X", "measured": "false"}, listed=True)
    assert err is None and e["measured"] is False
    e, err = d._entry({"id": "m-x", "measured": True, "ceiling": "+3%"}, listed=False)
    assert err is None and e["measured"] is True
    _, err = d._entry({"id": "m-x"}, listed=False)
    assert "or `measured` with its ceiling" in err
    live = {"m-x"}
    assert (
        d._share_entry({"id": "m-x", "kind": "increment", "title": "X", "measured": False}, live)["measured"] is False
    )


# ── the record's window from a birdeye report ─────────────────────────────────

_PRINTED = (
    '{\n  "out": "RUN/birdeye",\n  "tables": {"steps": 4},\n  "skipped": {},\n  "window": {"steps": [12452, 60310], '
    '"steps_in_window": 47859, "start_s": 1794198585.0, "end_s": null, "first_engine_step_s": 1794197985.2, '
    '"from_first_step_s": [600.004, 1798.61]}\n}\nRUN/birdeye/REPORT.md\n'
)
_HEADER = (
    "# birdeye\n\nRanks 0 to 7, the 47859 steps that start in the window +600: (600.004 to 1798.61 s after the "
    "first engine step).\n"
)


def test_the_window_a_birdeye_report_was_cut_to(tmp_path):
    out = tmp_path / "birdeye"
    out.mkdir()
    (out / "REPORT.md").write_text(_HEADER)
    seen = g.birdeye_window(out)
    assert seen == {"window_s": [600.004, 1798.61], "steps_in_window": 47859, "from": "REPORT.md"}
    (out / "birdeye.out").write_text(_PRINTED)
    seen = g.birdeye_window(out)
    assert seen["steps"] == [12452, 60310] and seen["from"] == "birdeye.out" and seen["window_s"] == [600.004, 1798.61]
    assert g.birdeye_window(out / "birdeye.out")["steps_in_window"] == 47859
    # ruppell 0.14.3 on: the report's own birdeye.json holds the window, and is read first
    (out / "birdeye.json").write_text(
        json.dumps(
            {
                "options": {"window": "+600:"},
                "window": {"steps": [12452, 60311], "steps_in_window": 47860, "from_first_step_s": [600.004, 1798.7]},
            }
        )
    )
    seen = g.birdeye_window(out)
    assert seen == {
        "window_s": [600.004, 1798.7],
        "steps_in_window": 47860,
        "steps": [12452, 60311],
        "from": "birdeye.json",
    }

    whole = tmp_path / "whole"
    whole.mkdir()
    (whole / "birdeye.json").write_text(json.dumps({"options": {"window": None}, "window": None}))
    (whole / "REPORT.md").write_text("# birdeye\n\nRanks 0 to 7, every step.\n")
    with pytest.raises(ValueError, match="covers the whole capture"):
        g.birdeye_window(whole)


def test_the_record_command_takes_its_window_from_the_report(tmp_path, monkeypatch, capsys):
    c = _served(_campaign(tmp_path))
    _kept(tmp_path, "aaa")
    monkeypatch.setattr(g, "_session_config", lambda args: (tmp_path, c.config, 0))
    p = _profile(tmp_path)
    (p / "birdeye").mkdir()
    (p / "birdeye" / "birdeye.out").write_text(_PRINTED)
    assert g.main(["record", "p1", "--running", "13.9", "--steady-running", "14"]) == 0, "the profile's own report"
    assert "600.004 to 1798.61 s after the first engine step, 47859 steps" in capsys.readouterr().out
    cap = json.loads((p / g.STAMP).read_text())["capture"]
    assert cap["window_s"] == [600.004, 1798.61] and cap["steps"] == [12452, 60310]
    assert cap["steps_in_window"] == 47859 and cap["window_from"] == "birdeye (birdeye.out)"

    assert (
        g.main(
            [
                "record",
                "p1",
                "--birdeye",
                str(p / "birdeye"),
                "--window",
                "0:60",
                "--running",
                "14",
                "--steady-running",
                "14",
            ]
        )
        == 2
    )
    assert (
        g.main(["record", "p1", "--birdeye", str(tmp_path / "nowhere"), "--running", "14", "--steady-running", "14"])
        == 2
    )
    _profile(tmp_path, "bare")
    assert g.main(["record", "bare", "--running", "14", "--steady-running", "14"]) == 2, "no window and no report"
    assert "give --window START:END, or --birdeye DIR" in capsys.readouterr().err

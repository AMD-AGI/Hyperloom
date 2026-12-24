# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The master and its workers: which side runs each pass, the work order and the worker report a
worker's stretch starts and ends with, ``arbor run`` writing them, and the two sides as commands of their own,
``arbor master`` and ``arbor worker`` (arbor/roles.py, arbor/launcher/worker.py, arbor/master/, arbor/driver.py)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from arbor import component, directions, interface, lifecycle, roles
from arbor.launcher import rounds, worker
from arbor.lifecycle import MASTER, WORKER
from arbor.state import CampaignState
from arbor.tests.test_directions import _campaign


def _map(root: Path, phase: str, pending: bool = False, statuses=("open", "open")) -> dict:
    doc = directions.new_doc()
    doc.update(
        phase=phase,
        map_round=2,
        directions=[
            {
                "id": f"m-{n}",
                "kind": "increment",
                "title": f"d{n}",
                "status": status,
                "why": "",
                "added_at": 3,
                "closed_at": None if status == "open" else 6,
            }
            for n, status in enumerate(statuses)
        ],
    )
    if pending:
        doc["pending"] = {"directions": [], "from": phase, "iteration": 4}
    directions.save(root, doc)
    return doc


def test_each_chapter_has_one_side_and_the_map_is_the_master_s() -> None:
    assert set(lifecycle.ROLES[MASTER]) | set(lifecycle.ROLES[WORKER]) == set(lifecycle.CHAPTER_NAMES)
    assert not set(lifecycle.ROLES[MASTER]) & set(lifecycle.ROLES[WORKER])
    assert [lifecycle.role_of_chapter(c) for c in ("map", "map.measure", "iterate", "round_end", "end")] == [
        MASTER,
        MASTER,
        WORKER,
        MASTER,
        MASTER,
    ]


def test_the_next_pass_is_the_worker_s_while_the_map_is_active_and_the_master_s_otherwise(tmp_path: Path) -> None:
    campaign, state = _campaign(tmp_path), CampaignState(iteration=5)
    assert roles.role_of(campaign, state, tmp_path) == MASTER, "no map yet: the next pass starts one"
    cases = [
        (("bootstrap", False), MASTER),
        (("bootstrap", True), WORKER),  # a set map starts at the next pass, the worker's first
        (("unmapped", False), MASTER),
        (("active", False), WORKER),
        (("updating", False), MASTER),
        (("updating", True), WORKER),
        (("fresh", False), MASTER),
        (("verifying", False), MASTER),  # waiting on its round end's A/B
    ]
    for (phase, pending), side in cases:
        _map(tmp_path, phase, pending)
        assert roles.role_of(campaign, state, tmp_path) == side, (phase, pending)

    _map(tmp_path, "active", statuses=("done", "killed"))
    assert roles.role_of(campaign, state, tmp_path) == MASTER, "an explored map's next pass is the update round"
    _map(tmp_path, "active")
    rounds.request(tmp_path, state, "target", "reached")
    assert roles.role_of(campaign, state, tmp_path) == MASTER, "a pending round end is the master's"


def test_without_map_rounds_a_campaign_is_a_worker_s_and_a_document_one_the_master_s(tmp_path: Path) -> None:
    state = CampaignState(iteration=1)
    assert roles.role_of(_campaign(tmp_path / "a", skills=()), state, tmp_path / "a") == WORKER
    assert roles.role_of(_campaign(tmp_path / "b", kind="document"), state, tmp_path / "b") == MASTER


def _session(tmp_path: Path):
    pack = SimpleNamespace(
        name="p", skills=["dossier-v1"], opt_out_skills=None, workload={"kind": "serving"}, policy={}, lifecycle=None
    )
    campaign = SimpleNamespace(
        pack=pack, config={"policy": {}}, session_root=tmp_path, identity="m on g", mode="standalone"
    )
    state = CampaignState(iteration=4, baseline=100.0, best_metric=100.0, metric_name="tok_s")
    state.save(tmp_path / "session.json")
    return campaign, state


def test_a_stretch_writes_its_order_then_a_report_of_what_it_did(tmp_path: Path) -> None:
    campaign, state = _session(tmp_path)
    _map(tmp_path, "active", statuses=("open", "open", "open"))
    fired: list = []
    s = SimpleNamespace(
        campaign=campaign,
        session_dir=tmp_path,
        arbor_root=tmp_path,
        config_path="/c.json",
        state_path=tmp_path / "session.json",
        limits=lambda: {"max_iters": 9},
        target=lambda: 130.0,
        fire=lambda event, at=None, **detail: fired.append((event, at, detail)),
    )
    s.scene = lifecycle.Scene(s.campaign, s.session_dir, s.arbor_root, s.config_path)
    stretch = worker.Stretch(s)

    stretch.switch(WORKER, state)
    order = roles.load(tmp_path, roles.ORDER_FILE)
    assert (order["schema"], order["start_iteration"], order["round"], order["map"]["open"]) == (
        roles.ORDER_SCHEMA,
        5,
        2,
        ["m-0", "m-1", "m-2"],
    )
    assert (order["target"], order["limits"], order["skills"]) == (130.0, {"max_iters": 9}, ["dossier-v1"])

    state.lessons += [
        {"iteration": 5, "decision": "KEEP", "change": "fuse norm", "metric": 112.0},
        {"iteration": 6, "decision": "REVERT", "change": "tile 64"},
        {"iteration": 7, "decision": "KEEP", "change": "fp8 kv", "metric": 121.0},
    ]
    state.iteration, state.best_metric = 7, 121.0
    state.save(tmp_path / "session.json")
    doc = _map(tmp_path, "active", statuses=("done", "open", "killed"))
    doc["directions"].append({"id": "m-new", "kind": "increment", "title": "n", "status": "open", "added_at": 6})
    directions.save(tmp_path, doc)
    (tmp_path / "invalids.json").write_text(
        json.dumps(
            [  # the revisit queue: one waits, one was measured
                {"iteration": 6, "change": "tile 64", "revisit": None},
                {"iteration": 3, "change": "fp8 o-proj", "revisit": {"iteration": 5, "decision": "KEEP"}},
            ]
        )
    )
    rounds.request(tmp_path, state, "target", "130 reached")

    stretch.switch(MASTER, state)

    report = roles.load(tmp_path, roles.REPORT_FILE)
    assert (report["schema"], report["iterations"], report["ended"]) == (roles.REPORT_SCHEMA, [5, 7], "round_end")
    assert report["decisions"] == {"KEEP": 2, "REVERT": 1}
    assert [k["change"] for k in report["keeps"]] == ["fuse norm", "fp8 kv"]
    assert [d["id"] for d in report["directions"]["closed"]] == ["m-0", "m-2"]
    assert report["directions"]["open"] == ["m-1", "m-new"] and report["directions"]["added"] == ["m-new"]
    assert report["summary"].startswith("Round 2, iterations 5-7: 2 KEEP, 1 REVERT. Best tok_s 121 (+21.0% on")
    assert "Ended: round_end (round end 1 (target))." in report["summary"]
    assert report["revisit"] == [{"iteration": 6, "change": "tile 64", "why": "not_measured"}], "the master's to deal"
    text = (tmp_path / roles.REPORT_DOC).read_text()
    assert text.startswith("# Worker report: round 2, iterations 5-7")
    assert text.endswith("## Still unmeasured\n\n- iteration 6: tile 64 (not measured)\n")
    assert sorted(p.name for p in (tmp_path / roles.HISTORY).iterdir()) == [
        "0005-work_order.json",
        "0005-worker_report.json",
    ]
    assert not stretch.open
    stretch.end("done")  # no stretch open: nothing written again
    assert roles.load(tmp_path, roles.REPORT_FILE)["ended"] == "round_end"
    assert fired == [
        (
            "stretch_end",
            7,
            {"order": order["id"], "ended": "round_end", "report": str(tmp_path / roles.REPORT_FILE), "first": 5},
        )
    ]
    assert "account" not in report, "no skill wrote an account"


def test_a_stretch_s_end_names_the_account_its_skill_wrote(tmp_path: Path) -> None:
    """``stretch_end``'s blocking skill (worker-summary) writes WORKER_SUMMARY.md before the worker hands over, and the
    report names it; an account the stretch's end did not write is a previous stretch's, and is not named."""
    campaign, state = _session(tmp_path)
    _map(tmp_path, "active")
    (tmp_path / roles.ACCOUNT_DOC).write_text("# an older stretch's\n")

    def writes_the_account(event, at=None, **detail):
        assert Path(detail["report"]).exists(), "the skill reads the report, so it is written first"
        (tmp_path / roles.ACCOUNT_DOC).write_text("# Worker summary: round 2, iterations 5-4\n")

    for fire, named in ((lambda *a, **k: None, False), (writes_the_account, True)):
        s = SimpleNamespace(
            campaign=campaign,
            session_dir=tmp_path,
            arbor_root=tmp_path,
            config_path="/c.json",
            state_path=tmp_path / "session.json",
            limits=dict,
            target=lambda: None,
            fire=fire,
        )
        s.scene = lifecycle.Scene(s.campaign, s.session_dir, s.arbor_root, s.config_path)
        stretch = worker.Stretch(s)
        stretch.start(state)
        stretch.end("done")
        report = roles.load(tmp_path, roles.REPORT_FILE)
        assert (report.get("account") == roles.ACCOUNT_DOC) is named
        kept = json.loads((tmp_path / roles.HISTORY / "0005-worker_report.json").read_text())
        assert (kept.get("account") == roles.ACCOUNT_DOC) is named, "the stretch's history copy names it too"
        account = tmp_path / roles.HISTORY / f"0005-{roles.ACCOUNT_DOC}"
        assert account.exists() is named and (not named or account.read_text().startswith("# Worker summary"))


def test_the_time_left_bounds_a_blocking_skill_by_the_host_s_deadline_or_the_budget() -> None:
    import time

    from arbor import component, master

    now = time.time()
    hosted = SimpleNamespace(comp=SimpleNamespace(deadline=now + 600), time_budget=None, start_time=now)
    budgeted = SimpleNamespace(comp=None, time_budget=30, start_time=now - 25 * 60)
    free = SimpleNamespace(comp=None, time_budget=None, start_time=now)
    assert abs(master.Session.time_left(hosted) - (600 - component.DEADLINE_MARGIN_S)) < 5
    assert abs(master.Session.time_left(budgeted) - 300) < 5
    assert master.Session.time_left(free) is None


def test_the_time_left_is_before_this_jobs_hand_off_time_when_that_comes_first(tmp_path: Path) -> None:
    """A host that runs a campaign over several jobs gives each its hand-off time (``component.handoff``): a
    blocking skill and a worker's share get the time before the earlier of it and the deadline."""
    import time

    from arbor import component, master

    now = time.time()
    config = {"mode": "component", "component": {"host": "h", "seconds": 7200, "handoff": now + 900}}
    component.resolve_deadline(config, tmp_path, now=now)
    hosted = SimpleNamespace(
        comp=SimpleNamespace(deadline=now + 7200), time_budget=None, start_time=now, session_dir=tmp_path
    )
    assert abs(master.Session.time_left(hosted) - (900 - component.DEADLINE_MARGIN_S)) < 5
    hosted.comp.deadline = now + 300  # a deadline message moved it before the hand-off time
    assert abs(master.Session.time_left(hosted) - (300 - component.DEADLINE_MARGIN_S)) < 5


def test_arbor_run_writes_a_worker_s_order_and_report_and_nothing_else_changes(tmp_path: Path, monkeypatch) -> None:
    from arbor import driver
    from arbor.tests.test_component_mode import _exit, _fake_iterations, _world

    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _root, session, _ws = _world(tmp_path)

    assert driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", "2"]) == 0

    assert ran == [1, 2] and _exit(session)["reason"] == "done", "the run as before"
    order = json.loads((session / roles.ORDER_FILE).read_text())
    report = json.loads((session / roles.REPORT_FILE).read_text())
    assert (order["start_iteration"], order["campaign"]["mode"]) == (1, "component")
    assert order["limits"]["deadline"] and order["limits"]["max_iters"] == 2
    assert (report["iterations"], report["ended"], report["decisions"]) == ([1, 2], "done", {"REVERT": 2})


def test_a_dossier_pass_under_a_host_is_the_master_s_alone(tmp_path: Path, monkeypatch) -> None:
    """Hyperloom's dossier pass (``stop_at: "map"``) sets up and maps, and stops before a worker's first pass."""
    from arbor import driver
    from arbor.tests.test_component_mode import BLOCK, MAP, _dossier_world, _exit, _fake_iterations

    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    stub = driver.run_iteration

    def writes_the_map_on_2(config_path, arbor_root, session_dir, iteration):
        out = stub(config_path, arbor_root, session_dir, iteration)
        if iteration == 2:
            doc = directions.new_doc()
            doc["pending"] = {
                "directions": [dict(e, status="open") for e in MAP],
                "source": "",
                "iteration": 2,
                "from": "bootstrap",
            }
            directions.save(session_dir, doc)
        return out

    monkeypatch.setattr("arbor.driver.run_iteration", writes_the_map_on_2)
    cfg, _root, session, _ws = _dossier_world(tmp_path, component={**BLOCK, "stop_at": "map"})

    assert driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", "5"]) == 0

    assert ran == [1, 2] and _exit(session)["reason"] == "mapped"
    assert not (session / roles.ORDER_FILE).exists() and not (session / roles.REPORT_FILE).exists()


def test_a_standalone_round_end_is_the_master_s_and_the_next_round_is_a_new_worker_stretch(
    tmp_path: Path, monkeypatch
) -> None:
    from arbor import driver
    from arbor.tests.test_rounds import CONFIRMED, _target_env

    its: list[int] = []
    cfg, session = _target_env(tmp_path, monkeypatch, its, CONFIRMED)

    assert driver.main(["--config", str(cfg), "--max-iters", "47", "--cooldown", "0"]) == 0

    assert its == [47], "the target's round end, then the next round's first iteration, as before"
    assert sorted(p.name for p in (session / roles.HISTORY).iterdir()) == [
        "0047-work_order.json",
        "0047-worker_report.json",
    ], "the round end's A/B opened no worker stretch"
    report = roles.load(session, roles.REPORT_FILE)
    assert (report["iterations"], report["ended"]) == ([47, 47], "done")
    assert roles.load(session, roles.ORDER_FILE)["target"] == rounds.target(session, "output_throughput")


# ── the two sides as commands ─────────────────────────────────────────────────


def _mapping_world(tmp_path: Path, monkeypatch, ran: list, **world):
    """A standalone campaign with map rounds, whose fake iterations move the map as an agent's would: the bootstrap
    (1, 2: the map set), two directions worked and closed (3, 4), the update round (5: the next map set), and its
    direction (6 on). ``world`` replaces config keys (a host's campaign). (config, session)"""
    from arbor import driver
    from arbor.tests.test_component_mode import MAP, _dossier_world, _fake_iterations

    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    _fake_iterations(monkeypatch, ran)
    stub = driver.run_iteration

    def moves_the_map(config_path, arbor_root, session_dir, iteration):
        out = stub(config_path, arbor_root, session_dir, iteration)
        root = Path(session_dir)
        doc = directions.load(root)[0] or directions.new_doc()
        if iteration in (2, 5):
            listed = MAP if iteration == 2 else [dict(MAP[0], id="m-kv", title="fp8 kv cache")]
            if iteration == 5:
                doc["phase"] = "updating"
            doc["pending"] = {
                "directions": [dict(e, status="open") for e in listed],
                "source": "",
                "iteration": iteration,
                "from": doc["phase"],
            }
        elif iteration in (3, 6):  # the pass's start: the set map is active
            pend = doc["pending"]
            doc.update(
                phase="active",
                pending=None,
                map_round=doc.get("map_round", 0) + 1,
                directions=[
                    dict(e, status="open", added_at=pend["iteration"], closed_at=None) for e in pend["directions"]
                ],
            )
        elif iteration == 4:  # both directions closed: the map is explored
            for d in doc["directions"]:
                d.update(status="done", why="worked", closed_at=4)
        directions.save(root, doc)
        return out

    monkeypatch.setattr("arbor.driver.run_iteration", moves_the_map)
    cfg, _root, session, _ws = _dossier_world(
        tmp_path, **{"mode": None, "component": None, "docker_container": "", **world}
    )
    return cfg, session


def _stretches(session: Path) -> list[tuple]:
    """Each stretch's (first iteration, its report's iterations and why it ended), from the session's history."""
    out = []
    for path in sorted((session / roles.HISTORY).glob("*-work_order.json")):
        order = json.loads(path.read_text())
        report = json.loads(path.with_name(path.name.replace("work_order", "worker_report")).read_text())
        assert report["order"] == order["id"], "a report names the order it answers"
        out.append((order["start_iteration"], report["iterations"], report["ended"]))
    return out


RUN = ["--cooldown", "0", "--max-iters", "6", "--no-review-gate"]
STRETCHES = [(3, [3, 4], "map"), (6, [6, 6], "done")]


def _events(session: Path, name: str) -> list[dict]:
    lines = (session / lifecycle.JOURNAL).read_text().splitlines()
    return [e for e in map(json.loads, lines) if e.get("kind") == "event" and e.get("name") == name]


def _announced(session: Path) -> tuple[list, list, int]:
    """Each map round's ``map_set``, once however many processes ran; each command's ``end`` (one per start since
    arbor.host 2.3), as its outcome; and how many of them are the campaign's (``interface.campaign_ended``)."""
    ends = _events(session, "end")
    return (
        [e["map_round"] for e in _events(session, "map_set")],
        [e["outcome"] for e in ends],
        sum(interface.campaign_ended(e) for e in ends),
    )


def test_arbor_run_alternates_the_master_and_a_worker_stretch_per_map(tmp_path: Path, monkeypatch) -> None:
    from arbor import driver

    ran: list = []
    cfg, session = _mapping_world(tmp_path, monkeypatch, ran)

    assert driver.main(["--config", str(cfg), *RUN]) == 0

    assert ran == [1, 2, 3, 4, 5, 6]
    assert _stretches(session) == STRETCHES, "the bootstrap and the update round are the master's"
    assert not (session / roles.EXIT_FILE).exists(), "one process: no side hands over to another"
    assert _announced(session) == ([1, 2], ["finished"], 1)


def test_the_master_and_the_worker_commands_run_the_same_campaign_in_turn(tmp_path: Path, monkeypatch) -> None:
    from arbor import driver

    ran: list = []
    cfg, session = _mapping_world(tmp_path, monkeypatch, ran)

    def master_then(*args) -> dict:
        assert driver.main_master(["--config", str(cfg), *args]) == 0
        return roles.load(session, roles.EXIT_FILE)

    def worker_then(order: str, *args) -> dict:
        assert driver.main_worker(["--order", order, *args]) == 0
        return roles.load(session, roles.EXIT_FILE)

    first = master_then(*RUN)
    assert (first["side"], first["outcome"], ran) == (MASTER, roles.ORDERED, [1, 2]), "set up and mapped, then stops"
    order = roles.load(session, roles.ORDER_FILE)
    assert first["path"] == str(session / roles.ORDER_FILE) and order["map"]["pending"]
    assert (order["round"], order["map"]["open"]) == (1, ["m-attn", "m-moe"]), "the set map's, not the last one's"
    assert order["map"]["directions"][0] == {
        "id": "m-attn",
        "kind": "increment",
        "title": "attention decode",
        "rank": 1,
    }

    assert master_then(*RUN)["outcome"] == roles.ORDERED and ran == [1, 2], "an open order waits: nothing runs"
    assert roles.load(session, roles.ORDER_FILE)["id"] == order["id"]

    done = worker_then(first["path"], "--cooldown", "0", "--max-iters", "6")
    assert (done["side"], done["outcome"], done["reason"], ran) == (WORKER, roles.REPORTED, None, [1, 2, 3, 4])
    assert done["detail"] == "every direction of the map is closed"
    assert worker_then(first["path"])["outcome"] == roles.REPORTED and ran == [1, 2, 3, 4], "reported: nothing runs"

    assert master_then(*RUN)["outcome"] == roles.ORDERED and ran == [1, 2, 3, 4, 5], "the update round, then a map"
    last = worker_then(str(session / roles.ORDER_FILE), "--cooldown", "0", "--max-iters", "6")
    assert (last["outcome"], last["reason"], ran) == (roles.REPORTED, "done", [1, 2, 3, 4, 5, 6]), "the run's end"

    end = master_then(*RUN)
    assert (end["side"], end["outcome"], end["reason"], end["path"]) == (MASTER, roles.ENDED, "done", None)
    assert ran == [1, 2, 3, 4, 5, 6] and _stretches(session) == STRETCHES, "the same campaign as arbor run's"
    # Seven commands: each round announced once, as arbor run does, and an end per command. The last worker's run
    # ended (--max-iters), so its end is the campaign's, as the master's after it is.
    assert _announced(session) == ([1, 2], ["handed_over"] * 5 + ["finished"] * 2, 2)
    assert component.read_exit(session)["reason"] == "done", "the last command's record"


def _in_process(monkeypatch) -> list:
    """``_call`` runs each side's command in this process; the commands, in order."""
    from arbor import driver

    calls: list = []

    def in_process(cmd: list[str]) -> int:  # [python, -m, arbor, master|worker, ...]
        calls.append(cmd[3])
        return {"master": driver.main_master, "worker": driver.main_worker}[cmd[3]](cmd[4:])

    monkeypatch.setattr(driver, "_call", in_process)
    monkeypatch.setattr(driver, "_stopping", [])
    return calls


def test_arbor_run_split_into_processes_runs_the_commands_until_the_master_ends(tmp_path: Path, monkeypatch) -> None:
    from arbor import driver

    ran: list = []
    cfg, session = _mapping_world(tmp_path, monkeypatch, ran)
    calls = _in_process(monkeypatch)

    assert driver.main(["--config", str(cfg), "--split", "processes", *RUN]) == 0

    assert calls == ["master", "worker", "master", "worker", "master"]
    assert ran == [1, 2, 3, 4, 5, 6] and _stretches(session) == STRETCHES
    assert roles.load(session, roles.EXIT_FILE)["outcome"] == roles.ENDED
    assert _announced(session) == ([1, 2], ["handed_over"] * 3 + ["finished"] * 2, 2), (
        "each round's map_set once (it once fired per process); an end per command"
    )


def test_a_host_that_launches_arbor_run_splits_it_by_the_environment(tmp_path: Path, monkeypatch, capsys) -> None:
    import pytest

    from arbor import driver

    ran: list = []
    cfg, _session = _mapping_world(tmp_path, monkeypatch, ran)
    calls = _in_process(monkeypatch)
    monkeypatch.setenv(driver.SPLIT_ENV, "processes")
    assert driver.main(["--config", str(cfg), *RUN]) == 0
    assert calls[:2] == ["master", "worker"] and ran == [1, 2, 3, 4, 5, 6]

    monkeypatch.setenv(driver.SPLIT_ENV, "threads")
    with pytest.raises(SystemExit) as exc:
        driver.main(["--config", str(cfg), *RUN])
    assert exc.value.code == 2 and "ARBOR_SPLIT is 'threads', not one of loop, processes" in capsys.readouterr().err


def test_a_sigterm_to_arbor_run_reaches_the_side_that_runs(tmp_path: Path, monkeypatch) -> None:
    """A host that stops ``arbor run --split processes`` stops its master or worker, and no command starts after."""
    import os
    import signal
    import sys
    import threading
    import time

    from arbor import driver

    monkeypatch.setattr(driver, "_stopping", [])
    ready, got = tmp_path / "ready", tmp_path / "got"
    child = (
        "import pathlib, signal, sys, time\n"
        f"signal.signal(signal.SIGTERM, lambda *a: (pathlib.Path({str(got)!r}).touch(), sys.exit(7)))\n"
        f"pathlib.Path({str(ready)!r}).touch()\n"
        "time.sleep(60)\n"
    )

    def stop_when_ready() -> None:
        for _ in range(300):
            if ready.exists():
                os.kill(os.getpid(), signal.SIGTERM)
                return
            time.sleep(0.05)

    threading.Thread(target=stop_when_ready, daemon=True).start()
    before = signal.getsignal(signal.SIGTERM)
    assert driver._call([sys.executable, "-c", child]) == 7
    assert got.exists() and driver._stopping == [signal.SIGTERM]
    assert signal.getsignal(signal.SIGTERM) is before, "the handler is put back"


def test_a_worker_refuses_an_order_it_cannot_run(tmp_path: Path, monkeypatch, capsys) -> None:
    from arbor import driver

    ran: list = []
    cfg, session = _mapping_world(tmp_path, monkeypatch, ran)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "arbor.work_order/0"}))
    assert driver.main_worker(["--order", str(bad)]) == 2
    assert "is not a work order (arbor.work_order/3)" in capsys.readouterr().err

    assert driver.main_master(["--config", str(cfg), *RUN]) == 0
    order = roles.load(session, roles.ORDER_FILE)
    assert order["schema"] == roles.ORDER_SCHEMA == "arbor.work_order/3", "the roles interface's version"
    old = tmp_path / "old.json"
    old.write_text(json.dumps({**order, "schema": "arbor.work_order/1"}))
    assert roles.read_order(old)["id"] == order["id"], "an order an Arbor before 2.11 wrote is read, this release"
    order["session"] = str(tmp_path / "elsewhere")
    bad.write_text(json.dumps(order))
    assert driver.main_worker(["--order", str(bad)]) == 2
    assert "a worker runs in its master's session" in capsys.readouterr().err
    assert ran == [1, 2]


def test_a_worker_s_time_budget_starts_with_its_master(tmp_path: Path, monkeypatch) -> None:
    from arbor import driver

    ran: list = []
    cfg, session = _mapping_world(tmp_path, monkeypatch, ran)
    raw = json.loads(cfg.read_text())
    cfg.write_text(json.dumps({**raw, "time_budget_minutes": 30}))
    assert driver.main_master(["--config", str(cfg), *RUN, "--started", "1000"]) == 0, "1000: long before now"
    assert ran == [] and roles.load(session, roles.EXIT_FILE)["outcome"] == roles.ENDED, "its budget ran out"

    started = __import__("time").time() - 25 * 60  # 5 minutes left
    (session / roles.EXIT_FILE).unlink()
    assert driver.main_master(["--config", str(cfg), *RUN, "--started", repr(started)]) == 0
    order = roles.load(session, roles.ORDER_FILE)
    assert ran == [1, 2] and order["limits"]["started"] == worker.iso(started)
    raw_order = json.loads((session / roles.ORDER_FILE).read_text())
    raw_order["limits"]["started"] = worker.iso(1000)  # as if the worker started 30 minutes late
    (session / roles.ORDER_FILE).write_text(json.dumps(raw_order))

    assert driver.main_worker(["--order", str(session / roles.ORDER_FILE), "--cooldown", "0"]) == 0
    assert ran == [1, 2], "the order's budget has run out: the worker reports at once"
    assert roles.load(session, roles.REPORT_FILE)["ended"] == "done"


def _apart(tmp_path: Path, cfg: Path, name: str, **extra) -> tuple[Path, Path]:
    """A config for a worker of its own session: the campaign's, with its own session and dossier. (config, session)"""
    raw = json.loads(cfg.read_text())
    session = tmp_path / "sessions" / name
    raw.update(session_root=str(session), dossier=f"dossier-{name}", **extra)
    path = cfg.parent / f"{name}.json"  # beside it: the config finds its Arbor root from where it is
    path.write_text(json.dumps(raw))
    return path, session


def test_workers_of_their_own_sessions_each_work_a_share_of_the_master_s_order(tmp_path: Path, monkeypatch) -> None:
    from arbor import chapters, driver
    from arbor.tests.test_component_mode import _fake_iterations

    ran: list = []
    cfg, master_session = _mapping_world(tmp_path, monkeypatch, ran)
    assert driver.main_master(["--config", str(cfg), *RUN]) == 0 and ran == [1, 2]
    order = roles.load(master_session, roles.ORDER_FILE)
    theirs = Path(order["dossier"])
    theirs.mkdir(parents=True)
    (theirs / "README.md").write_text("# the master's dossier\n")

    assert (
        roles.main(
            [
                "split",
                "--order",
                str(master_session / roles.ORDER_FILE),
                "--shares",
                "2",
                "--out",
                str(tmp_path / "shares"),
            ]
        )
        == 0
    )
    shares = [json.loads((tmp_path / "shares" / f"work_order-{k}.json").read_text()) for k in (1, 2)]
    assert [s["map"]["open"] for s in shares] == [["m-attn"], ["m-moe"]]
    assert [s["share"] for s in shares] == [{"index": k, "of": 2, "order": order["id"]} for k in (1, 2)]
    assert len({order["id"], *(s["id"] for s in shares)}) == 3

    worked: list = []
    _fake_iterations(monkeypatch, worked)
    stub = driver.run_iteration

    def closes_its_directions_on_2(config_path, arbor_root, session_dir, iteration):
        out = stub(config_path, arbor_root, session_dir, iteration)
        if iteration == 2:
            doc = directions.load(session_dir)[0]
            for d in doc["directions"]:
                d.update(status="done", why="iteration 2", closed_at=2)
            directions.save(session_dir, doc)
        return out

    monkeypatch.setattr("arbor.driver.run_iteration", closes_its_directions_on_2)
    for k, share in enumerate(shares, 1):
        path = tmp_path / "shares" / f"work_order-{k}.json"
        own, session = _apart(tmp_path, cfg, f"w{k}")
        assert driver.main_worker(["--order", str(path), "--config", str(own), "--cooldown", "0"]) == 0

        lane = directions.load(session)[0]
        assert directions.is_lane(lane) and [d["id"] for d in lane["directions"]] == share["map"]["open"]
        assert lane["lane"]["run"] == share["id"] and lane["lane"]["lane"] == f"share {k} of 2"
        local = roles.load(session, roles.ORDER_FILE)
        assert (local["id"], local["start_iteration"], local["session"]) == (share["id"], 1, str(session))
        assert local["from"] == {"session": str(master_session), "start_iteration": 3}
        report = roles.load(session, roles.REPORT_FILE)
        assert (report["order"], report["iterations"], report["ended"]) == (share["id"], [1, 2], "map")
        assert [d["id"] for d in report["directions"]["closed"]] == share["map"]["open"]
        assert report["directions"]["added"] == [], "a lane seeded at the stretch's first iteration is the order's"
        done = roles.load(session, roles.EXIT_FILE)
        assert (done["outcome"], done["detail"]) == (roles.REPORTED, "every direction of the map is closed")
        mine = tmp_path / "arbor" / chapters.DOSSIER_ROOT / f"dossier-w{k}"
        assert (mine / "README.md").read_text() == "# the master's dossier\n", "the master's dossier, copied"

        assert driver.main_worker(["--order", str(path), "--config", str(own)]) == 0, "run again: nothing runs"
    assert worked == [1, 2, 1, 2]
    assert ran == [1, 2] and not (master_session / roles.REPORT_FILE).exists(), "the master's session is untouched"


def test_a_worker_of_its_own_session_needs_the_order_s_directions_and_no_plan_of_its_own(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from arbor import component, driver
    from arbor.tests.test_component_mode import BLOCK

    ran: list = []
    cfg, master_session = _mapping_world(tmp_path, monkeypatch, ran)
    assert driver.main_master(["--config", str(cfg), *RUN]) == 0
    order = roles.load(master_session, roles.ORDER_FILE)
    old = dict(order, map={k: v for k, v in order["map"].items() if k != "directions"})
    bare = tmp_path / "old.json"
    bare.write_text(json.dumps(old))
    own, _ = _apart(tmp_path, cfg, "w1")
    assert driver.main_worker(["--order", str(bare), "--config", str(own)]) == 2
    assert "this order lists none" in capsys.readouterr().err

    planned, session = _apart(
        tmp_path,
        cfg,
        "w2",
        mode="component",
        component={**BLOCK, "plan": [{"id": "m-x", "kind": "increment", "title": "x"}]},
    )
    assert driver.main_worker(["--order", str(master_session / roles.ORDER_FILE), "--config", str(planned)]) == 2
    refused = json.loads((session / component.REFUSED_FILE).read_text())
    assert "its config gives no component.plan" in json.dumps(refused)
    assert ran == [1, 2]


# ── dealing the master's map ──────────────────────────────────────────────────


def _master_order() -> dict:
    """The master's order: a (rank 1), b (2), c (3, depends on b), d (4)."""
    dirs = [
        {"id": "m-a", "kind": "increment", "title": "a", "rank": 1},
        {"id": "m-b", "kind": "increment", "title": "b", "rank": 2},
        {"id": "m-c", "kind": "increment", "title": "c", "rank": 3, "depends_on": ["m-b"]},
        {"id": "m-d", "kind": "increment", "title": "d", "rank": 4},
    ]
    return {
        "schema": roles.ORDER_SCHEMA,
        "id": "master1",
        "start_iteration": 3,
        "round": 1,
        "session": "/s",
        "campaign": {"config": "/c.json"},
        "map": {"directions": dirs, "open": [d["id"] for d in dirs]},
    }


def _report(order_id: str, closed=(), open_=(), proposals=()) -> dict:
    return {
        "schema": roles.REPORT_SCHEMA,
        "order": order_id,
        "iterations": [3, 6],
        "directions": {
            "closed": [{"id": d, "status": s, "why": f"{d} {s}"} for d, s in closed],
            "open": list(open_),
            "added": [],
            "proposals": list(proposals),
        },
    }


def test_deal_hands_out_the_best_ranked_free_directions_a_few_at_a_time() -> None:
    order = _master_order()

    first = roles.deal(order)
    assert first["map"]["open"] == ["m-a", "m-b"], "by rank; c needs b, which would make three"
    assert first["id"] != order["id"] and first["deal"] == {"order": "master1", "returned": {}}
    assert roles.deal(order, held=["m-a", "m-b"])["map"]["open"] == ["m-d"], "c waits while b is held"

    back = [_report("w1", closed=[("m-a", "done")], open_=["m-b"])]
    again = roles.deal(order, back, held=["m-d"])
    assert again["map"]["open"] == ["m-b", "m-c"], "c comes with the b it depends on"
    assert again["deal"]["returned"] == {"m-b": 1}
    assert roles.deal(order, held=["m-a", "m-b", "m-c", "m-d"]) is None, "everything is held"


def test_a_direction_two_workers_handed_back_is_exhausted_and_what_depends_on_it_waits() -> None:
    order = _master_order()
    reports = [_report("w1", closed=[("m-a", "done"), ("m-d", "killed")], open_=["m-b"]), _report("w2", open_=["m-b"])]

    assert roles.deal(order, reports) is None
    state = roles.pool(order, reports)
    assert state["exhausted"] == ["m-b"] and state["settled"] == {"m-a": "done", "m-d": "killed"}
    assert state["free"] == ["m-c"] and state["returned"] == {"m-b": 2}


def test_a_report_folds_into_the_master_s_map_once(tmp_path: Path) -> None:
    _map(tmp_path, "active", statuses=("open", "open"))
    report = _report(
        "w1",
        closed=[("m-0", "killed")],
        open_=["m-1"],
        proposals=[{"id": "m-new", "kind": "increment", "title": "n", "from": "w1"}],
    )

    assert roles.fold(tmp_path, report) == {"closed": ["m-0"], "proposals": 1}
    assert roles.fold(tmp_path, report) == {"closed": [], "proposals": 0}, "folding it again changes nothing"
    doc = directions.load(tmp_path)[0]
    m0 = doc["directions"][0]
    assert (m0["status"], m0["why"], m0["closed_by"], m0["closed_at"]) == ("killed", "m-0 killed", "w1", 6)
    assert doc["directions"][1]["status"] == "open" and [p["id"] for p in doc["proposals"]] == ["m-new"]


def test_deal_s_command_writes_the_order_and_says_what_is_left(tmp_path: Path, capsys) -> None:
    master = tmp_path / "work_order.json"
    master.write_text(json.dumps(_master_order()))
    report = tmp_path / "r1.json"
    report.write_text(json.dumps(_report("w1", closed=[("m-a", "done")])))

    out = tmp_path / "deals" / "next.json"
    assert (
        roles.main(["deal", "--order", str(master), "--report", str(report), "--held", "m-b", "--out", str(out)]) == 0
    )
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["directions"] == ["m-d"] and json.loads(out.read_text())["id"] == line["id"]
    assert (line["held"], line["settled"]) == (["m-b"], {"m-a": "done"})

    assert (
        roles.main(
            [
                "deal",
                "--order",
                str(master),
                "--held",
                "m-a",
                "--held",
                "m-b",
                "--held",
                "m-c",
                "--held",
                "m-d",
                "--out",
                str(tmp_path / "none.json"),
            ]
        )
        == 0
    )
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["order"] is None and not (tmp_path / "none.json").exists()


def test_a_host_deals_from_its_map_and_gets_shares(tmp_path: Path, capsys) -> None:
    """MB's call: its map, the reports so far, the shares running workers hold; a share back, the list
    empty when nothing is left."""
    dirs = _master_order()["map"]["directions"] + [
        {"id": "m-z", "kind": "increment", "title": "z", "status": "killed", "why": "measured"}
    ]
    mapfile = tmp_path / "map.json"
    mapfile.write_text(json.dumps({"directions": dirs}))
    held = tmp_path / "share-1.json"
    held.write_text(json.dumps({"directions": [{"id": "m-a", "kind": "increment", "title": "a"}]}))
    report = tmp_path / "r.json"
    report.write_text(json.dumps(_report("w1", closed=[("m-d", "done")])))
    out = tmp_path / "next.json"

    assert (
        roles.main(
            ["deal", "--map", str(mapfile), "--reports", str(report), "--held-order", str(held), "--out", str(out)]
        )
        == 0
    )
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    share = json.loads(out.read_text())
    assert [d["id"] for d in share["directions"]] == ["m-b", "m-c"] == line["directions"], "the closed m-z never"
    assert share["directions"][1]["depends_on"] == ["m-b"] and line["held"] == ["m-a"]

    held.write_text(json.dumps({"directions": [{"id": d} for d in ("m-a", "m-b", "m-c")]}))
    assert (
        roles.main(
            ["deal", "--map", str(mapfile), "--reports", str(report), "--held-order", str(held), "--out", str(out)]
        )
        == 0
    )
    assert json.loads(out.read_text()) == {"directions": []}, "nothing left: an empty share"

    (tmp_path / "bad.json").write_text(json.dumps({"directions": [{"id": "not a map id"}]}))
    assert roles.main(["deal", "--map", str(tmp_path / "bad.json"), "--out", str(out)]) == 1


def test_a_dealt_worker_s_prompt_is_its_order_with_no_plan_file_to_read(tmp_path: Path) -> None:
    """A worker of its own session once got the kernel-plan lane's prompt, which sent its agent to a
    lane_plan.md no order writes; it stopped every iteration. Its lane is a list of directions, as a host's share."""
    from arbor import stages

    order = dict(_master_order(), id="order7")
    roles.seed_map(tmp_path, order)
    text = stages.render(directions.load(tmp_path)[0])
    assert text.startswith("## The work order — 0 of 4 directions closed")
    assert "Your master (order `order7`)" in text and "goes to the master" in text
    assert "lane_plan.md" not in text and "There is no plan file" in text
    assert all(f"`{d}`" in text for d in ("m-a", "m-b", "m-c", "m-d"))


# ── a spent share goes back ───────────────────────────────────────────────────


def test_a_direction_is_spent_when_worked_that_often_since_its_last_keep() -> None:
    doc = {
        "directions": [
            {"id": "m-a", "status": "open", "worked": [3, 4, 5], "keeps": []},
            {"id": "m-b", "status": "open", "worked": [3, 4, 5, 6], "keeps": [4]},  # two since its KEEP
            {"id": "m-c", "status": "done", "worked": [3, 4, 5, 6], "keeps": []},
            {"id": "m-d", "status": "open", "worked": [3, 4], "keeps": []},
        ]
    }
    assert directions.spent(doc, 3) == ["m-a"]
    assert directions.spent(doc, 2) == ["m-a", "m-b", "m-d"]


def test_a_worker_of_its_own_session_hands_a_spent_share_back(tmp_path: Path, monkeypatch) -> None:
    """Both directions worked twice (``map_worked_flag`` 2) with no KEEP: the worker closes them ``killed``, marked
    ``spent``, reports ``ended: spent`` before a third pass, and the master's map takes the closures; nothing of them is
    dealt again."""
    from arbor import driver
    from arbor.tests.test_component_mode import _fake_iterations

    ran: list = []
    cfg, master_session = _mapping_world(tmp_path, monkeypatch, ran)
    assert driver.main_master(["--config", str(cfg), *RUN]) == 0 and ran == [1, 2]
    path = master_session / roles.ORDER_FILE
    order = roles.load(master_session, roles.ORDER_FILE)

    worked: list = []
    _fake_iterations(monkeypatch, worked)
    stub = driver.run_iteration

    def cites_both(config_path, arbor_root, session_dir, iteration):
        out = stub(config_path, arbor_root, session_dir, iteration)
        p = Path(session_dir) / "session.json"
        state = CampaignState.load(p)
        state.lessons[-1]["change"] = "m-attn: a split-K decode; m-moe: a retuned table"
        state.save(p)
        return out

    monkeypatch.setattr("arbor.driver.run_iteration", cites_both)
    own, session = _apart(tmp_path, cfg, "w1", policy={"map_worked_flag": 2})
    assert driver.main_worker(["--order", str(path), "--config", str(own), "--cooldown", "0"]) == 0
    assert worked == [1, 2], "the third pass never starts"

    report = roles.load(session, roles.REPORT_FILE)
    assert (report["ended"], report["detail"]) == (roles.SPENT, "spent: m-attn, m-moe")
    closed = report["directions"]["closed"]
    assert [(d["id"], d["status"], d.get("spent")) for d in closed] == [
        ("m-attn", "killed", True),
        ("m-moe", "killed", True),
    ]
    assert closed[0]["why"].startswith("spent: worked 2 times, 2 of them since its last KEEP (iterations 1, 2)")
    assert report["directions"]["open"] == []
    done = roles.load(session, roles.EXIT_FILE)
    assert (done["outcome"], done["reason"]) == (roles.REPORTED, None)
    assert driver.main_worker(["--order", str(path), "--config", str(own)]) == 0 and worked == [1, 2], "run again"

    live = directions.new_doc()  # the master's map as it deals: active (here still set, for its own worker)
    live.update(phase="active", directions=[dict(d, status="open") for d in order["map"]["directions"]])
    directions.save(master_session, live)
    assert roles.fold(master_session, report)["closed"] == ["m-attn", "m-moe"]
    mine = {d["id"]: d for d in directions.load(master_session)[0]["directions"]}
    assert mine["m-attn"]["spent"] and mine["m-attn"]["closed_by"] == order["id"]
    assert roles.deal(order, [report]) is None, "a spent direction is settled for the round"


# ── arbor run --exit-at-handover: one process, a host deals each report ──────────


def test_arbor_run_exit_at_handover_stops_at_each_report_and_continues_from_it(tmp_path: Path, monkeypatch) -> None:
    """The master's passes and one worker stretch, then the report and exit 0; the same command again runs the
    master's next passes and the next stretch, and the campaign is the one ``arbor run`` runs."""
    from arbor import driver

    ran: list = []
    cfg, session = _mapping_world(tmp_path, monkeypatch, ran)
    run = ["--config", str(cfg), *RUN, "--exit-at-handover"]

    assert driver.main(run) == 0
    first = roles.load(session, roles.EXIT_FILE)
    assert (first["side"], first["outcome"], first["reason"], ran) == (WORKER, roles.REPORTED, None, [1, 2, 3, 4])
    assert first["path"] == str(session / roles.REPORT_FILE), "the report, for the host to deal"
    assert roles.load(session, roles.REPORT_FILE)["iterations"] == [3, 4] and roles.open_order(session) is None

    assert driver.main(run) == 0
    end = roles.load(session, roles.EXIT_FILE)
    assert (end["side"], end["outcome"], end["reason"], end["path"]) == (MASTER, roles.ENDED, "done", None)
    assert ran == [1, 2, 3, 4, 5, 6] and _stretches(session) == STRETCHES, "the same campaign as arbor run's"
    assert _announced(session) == ([1, 2], ["handed_over", "finished"], 1), (
        "each round announced once; the hand-over's end, then the campaign's"
    )


def test_arbor_run_exit_at_handover_works_an_order_still_open_first(tmp_path: Path, monkeypatch) -> None:
    """A run stopped mid-stretch left its order without a report: the same command works that order, from where
    the session is, before any master's pass."""
    from arbor import driver

    ran: list = []
    cfg, session = _mapping_world(tmp_path, monkeypatch, ran)
    assert driver.main_master(["--config", str(cfg), *RUN]) == 0
    order = roles.open_order(session)
    assert order and ran == [1, 2]

    assert driver.main(["--config", str(cfg), *RUN, "--exit-at-handover"]) == 0
    done = roles.load(session, roles.EXIT_FILE)
    assert (done["side"], done["outcome"], ran) == (WORKER, roles.REPORTED, [1, 2, 3, 4])
    assert roles.load(session, roles.REPORT_FILE)["order"] == order["id"], "the open order's report"


def test_arbor_run_exit_at_handover_says_reported_to_a_host(tmp_path: Path, monkeypatch) -> None:
    """Under a host the exit record says ``reported`` too, so the host knows to deal the report and run again."""
    from arbor import driver
    from arbor.tests.test_component_mode import BLOCK, HOST, _exit

    ran: list = []
    cfg, session = _mapping_world(
        tmp_path, monkeypatch, ran, mode="component", component=dict(BLOCK), docker_container=HOST
    )
    assert driver.main(["--config", str(cfg), *RUN, "--exit-at-handover"]) == 0
    assert ran == [1, 2, 3, 4] and _exit(session)["reason"] == roles.REPORTED
    assert roles.load(session, roles.EXIT_FILE)["outcome"] == roles.REPORTED


def test_exit_at_handover_is_the_loop_split_s(tmp_path: Path, monkeypatch, capsys) -> None:
    from arbor import driver

    ran: list = []
    cfg, _session = _mapping_world(tmp_path, monkeypatch, ran)
    assert driver.main(["--config", str(cfg), *RUN, "--split", "processes", "--exit-at-handover"]) == 2
    assert "--split processes hands over between commands already" in capsys.readouterr().err and ran == []


def _lane_world(tmp_path: Path, monkeypatch, ran: list):
    """A host's campaign with a plan of two directions, whose fake iterations work the lane as the real ones do: each
    works its first open direction, and that close is settled at the next iteration's start, by the map's own advance
    (arbor/directions/), which also hands the share back or closes the lane. (config, session)"""
    from arbor.pack import load_campaign
    from arbor.tests.test_component_mode import PLAN, _fake_iterations, _plan_cfg

    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    _fake_iterations(monkeypatch, [])
    worked: list = []

    def lane_iteration(config_path, arbor_root, session_dir, iteration):
        root = Path(session_dir)
        doc = directions.load(root)[0]
        for did in worked:  # the last iteration's close, settled at this one's start
            directions.close_item(doc, did, directions.Close("killed", "worked", {}), iteration - 1)
        worked.clear()
        directions.save(root, doc)
        campaign = load_campaign(config_path, arbor_root)
        state = CampaignState.load(root / "session.json")
        directions.advance(campaign, state, root)
        state.save(root / "session.json")
        if (root / "STOP").exists():
            return {"decision": "STOPPED", "change": "lane closed", "metric": None}
        if directions.hands_back(directions.load(root)[0]):
            return {"decision": "HANDED_BACK", "change": "share worked out", "metric": None}
        doc = directions.load(root)[0]
        worked.append(next(d["id"] for d in doc["directions"] if d["status"] == directions.OPEN))
        state.iteration = iteration
        state.lessons.append(
            {"iteration": iteration, "decision": "REVERT", "change": worked[0], "ts": float(iteration)}
        )
        state.save(root / "session.json")
        ran.append(iteration)
        return {"decision": "REVERT", "change": worked[0], "metric": None}

    monkeypatch.setattr("arbor.driver.run_iteration", lane_iteration)
    cfg, _root, session, _doc = _plan_cfg(tmp_path, PLAN)
    return cfg, session


def test_under_a_host_s_plan_a_worked_out_share_is_handed_back_and_the_next_share_dealt(
    tmp_path: Path, monkeypatch
) -> None:
    """MB's deal: each share comes back ``reported`` (not ``done``), the relaunch takes the plan's new directions as
    the next share, and with nothing new dealt the master's turn closes the lane and the run ends ``done``."""
    from arbor import driver
    from arbor.tests.test_component_mode import PLAN, _exit

    ran: list = []
    cfg, session = _lane_world(tmp_path, monkeypatch, ran)
    run = ["--config", str(cfg), "--cooldown", "0", "--max-iters", "20", "--no-review-gate", "--exit-at-handover"]

    assert driver.main(run) == 0
    assert ran == [1, 2] and _exit(session)["reason"] == roles.REPORTED, "the share worked, then handed back"
    report = roles.load(session, roles.REPORT_FILE)
    assert [d["id"] for d in report["directions"]["closed"]] == ["m-attn", "m-moe"]
    assert not (session / directions.LANE_FILE).exists() and not (session / "STOP").exists(), "the lane is not closed"

    raw = json.loads(cfg.read_text())
    raw["component"]["plan"] = PLAN + [{"id": "m-kv", "kind": "increment", "title": "fp8 kv cache", "rank": 3}]
    cfg.write_text(json.dumps(raw))
    assert driver.main(run) == 0
    assert ran == [1, 2, 3] and _exit(session)["reason"] == roles.REPORTED, "the next share: m-kv"
    report = roles.load(session, roles.REPORT_FILE)
    assert [d["id"] for d in report["directions"]["closed"]] == ["m-kv"]
    assert roles.load(session, roles.ORDER_FILE)["map"]["open"] == ["m-kv"]

    assert driver.main(run) == 0
    end = roles.load(session, roles.EXIT_FILE)
    assert (end["side"], end["outcome"], _exit(session)["reason"]) == (MASTER, roles.ENDED, "done"), "nothing dealt"
    assert (session / directions.LANE_FILE).exists() and ran == [1, 2, 3]


def test_without_the_flag_a_worked_out_plan_still_closes_its_lane(tmp_path: Path, monkeypatch) -> None:
    from arbor import driver
    from arbor.tests.test_component_mode import _exit

    ran: list = []
    cfg, session = _lane_world(tmp_path, monkeypatch, ran)
    assert driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", "20", "--no-review-gate"]) == 0
    assert ran == [1, 2] and _exit(session)["reason"] == "done" and (session / directions.LANE_FILE).exists()


def test_a_report_folded_twice_changes_nothing_the_second_time(tmp_path: Path) -> None:
    """A master that takes a round in may be started again with the same deliveries: a report it has folded is
    folded again, and the map is as it was."""
    from arbor import directions, roles

    doc = directions.new_doc()
    doc.update(
        phase="active",
        map_round=1,
        directions=[
            {
                "id": "m-a",
                "kind": "increment",
                "title": "a",
                "rank": 1,
                "status": "open",
                "why": "",
                "worked": [],
                "keeps": [],
                "flagged": False,
            },
            {
                "id": "m-b",
                "kind": "increment",
                "title": "b",
                "rank": 2,
                "status": "open",
                "why": "",
                "worked": [],
                "keeps": [],
                "flagged": False,
            },
        ],
    )
    directions.save(tmp_path, doc)
    report = {
        "order": "o1",
        "iterations": [5, 9],
        "directions": {
            "closed": [{"id": "m-a", "status": "done", "why": "kept at 7"}],
            "proposals": [{"id": "m-c", "kind": "increment", "title": "c"}],
        },
    }
    assert roles.fold(tmp_path, report) == {"closed": ["m-a"], "proposals": 1}
    once = (tmp_path / "directions.json").read_text()
    assert roles.fold(tmp_path, report) == {"closed": [], "proposals": 0}
    assert json.loads((tmp_path / "directions.json").read_text()) == json.loads(once)


def test_a_group_is_filled_from_a_chain_as_deep_as_one_is_started_from() -> None:
    """``deal`` walks a map's dependencies by recursion when it starts a group and when it fills one, and a host's
    map is as deep as the host wrote it. Both walks start in ``deal``'s own frame: a helper put between ``deal``
    and one of them would take a chain one level less deep there than in the other."""

    def chain(n: int) -> list[dict]:
        return [
            {"id": f"m-{k}", "status": "open", "rank": 2, **({"depends_on": [f"m-{k + 1}"]} if k + 1 < n else {})}
            for k in range(n)
        ]

    def order(found: list[dict]) -> dict:
        return {"schema": roles.ORDER_SCHEMA, "id": "o", "map": {"directions": found, "open": []}}

    def started(n: int):
        return roles.deal(order(chain(n)), size=1)

    def filled(n: int):
        return roles.deal(order([{"id": "ahead", "status": "open", "rank": 1}, *chain(n)]), size=n + 5)

    def deepest(walk) -> int:
        low, high = 1, 4000
        while low < high:
            mid = (low + high + 1) // 2
            try:
                walk(mid)
                low = mid
            except RecursionError:
                high = mid - 1
        return low

    assert deepest(started) == deepest(filled) > 100

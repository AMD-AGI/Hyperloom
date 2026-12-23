# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``arbor run --split workers`` (arbor/launcher/dealer.py): the master maps and starts its map, the dealer hands
each slot an order, the workers run in sessions of their own, their reports fold into the master's map, what they kept
is integrated, and the round's report lets the master take the map on. The commands run in this process; the
iterations and the A/B are fakes; git is real (``@host`` workspaces)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from arbor import directions, roles
from arbor.launcher import dealer, integrate
from arbor.execute.workspace import HOST
from arbor.state import CampaignState
from arbor.tests.test_component_mode import MAP, _dossier_world
from arbor.tests.test_roles import _in_process
from arbor.tests.test_slots import _git


class InProcess:
    """A worker's command as a process that runs, in this process, when first polled."""

    def __init__(self, argv: list[str]):
        self.argv, self.rc = argv, None

    def poll(self):
        from arbor import driver

        if self.rc is None:
            self.rc = driver.main_worker(self.argv[4:])
        return self.rc

    def send_signal(self, signum) -> None:
        pass


def _world(tmp_path: Path, monkeypatch, verdicts: dict, spent: str | None = None):
    """A standalone campaign on an @host workspace with two worker slots (copies of its image), size-1 orders. The
    master's fake iterations set a two-direction map at 2 and the next map at the update round's pass; a worker keeps
    a file for its direction at 1 and closes it at 2, unless its direction is ``spent`` (then it only reverts). The
    integration's A/B answers ``verdicts`` by direction. (config, session, master workspace, A/B calls)"""
    from arbor import driver

    for k, v in (("NAME", "t"), ("EMAIL", "t@t")):
        monkeypatch.setenv(f"GIT_AUTHOR_{k}", v)
        monkeypatch.setenv(f"GIT_COMMITTER_{k}", v)
    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    cfg, root, session, ws = _dossier_world(tmp_path, mode=None, component=None, docker_container=HOST)
    monkeypatch.setenv("ARBOR_ROOT", str(root))
    for k in (1, 2):
        mine = tmp_path / f"w{k}"
        shutil.copytree(ws, mine, ignore=shutil.ignore_patterns(".git"))
        for args in (("init", "-q"), ("add", "-A"), ("commit", "-q", "-m", "image")):
            _git(mine, *args)
    raw = json.loads(cfg.read_text())
    raw.update(
        policy={"map_worked_flag": 2},
        workers={
            "size": 1,
            "reserve_minutes": 0,
            "slots": [
                {
                    "docker_container": HOST,
                    "workspace_root": str(tmp_path / f"w{k}"),
                    "gpu_ids": str(k - 1),
                    "port": 8006 + 10 * k,
                }
                for k in (1, 2)
            ],
        },
    )
    cfg.write_text(json.dumps(raw))

    def iteration(config_path, arbor_root, session_dir, n):
        p = Path(session_dir) / "session.json"
        state = CampaignState.load(p)
        state.iteration = n
        doc = directions.load(session_dir)[0]
        row = {"iteration": n, "decision": "REVERT", "change": "x", "metric": 100.0, "ts": float(n)}
        if Path(session_dir) == session:  # the master: the map at 2, the next at the update pass
            if n == 2 or (doc and doc.get("phase") == "active" and directions.exhausted(doc)):
                doc = doc or directions.new_doc()
                doc["phase"] = "bootstrap" if n == 2 else "updating"
                listed = MAP if n == 2 else [dict(MAP[0], id="m-kv", title="fp8 kv cache")]
                doc["pending"] = {
                    "directions": [dict(e, status="open") for e in listed],
                    "source": "",
                    "iteration": n,
                    "from": doc["phase"],
                }
                directions.save(session_dir, doc)
        else:  # a worker: its one direction
            did = doc["directions"][0]["id"]
            workspace = Path(json.loads(Path(config_path).read_text())["workspace_root"])
            if did == spent:
                row["change"] = f"{did}: tried again"
            elif n == 1:
                (workspace / f"{did}.py").write_text(f"KEPT = {did!r}\n")
                _git(workspace, "add", "-A")
                _git(workspace, "commit", "-q", "-m", f"iter-1: {did}")
                row.update(decision="KEEP", change=f"{did}: kept", metric=110.0)
            else:
                doc["directions"][0].update(status="done", why=f"{did} worked out", closed_at=n)
                directions.save(session_dir, doc)
        state.lessons.append(row)
        state.save(p)
        return {"decision": row["decision"], "change": row["change"], "metric": row["metric"]}

    monkeypatch.setattr(driver, "run_iteration", iteration)
    monkeypatch.setattr(dealer, "POLL_S", 0)
    calls: list = []

    def ab(config_path, out, deadline, asked):
        message = _git(ws, "log", "-1", "--format=%s", asked.current)
        did = message.split("(")[1].rstrip(")")
        calls.append(did)
        return {"verdict": verdicts[did], "current_mean": 112.0, "gain": 0.12}, 0

    monkeypatch.setattr("arbor.ab.run", ab)
    return cfg, session, ws, calls


RUN = ["--cooldown", "0", "--max-iters", "7", "--no-review-gate"]


def test_a_round_deals_each_slot_a_direction_and_integrates_what_the_workers_kept(tmp_path: Path, monkeypatch) -> None:
    from arbor import driver

    cfg, session, ws, calls = _world(tmp_path, monkeypatch, {"m-attn": "confirmed", "m-moe": "confirmed"})
    commands = _in_process(monkeypatch)
    spawned: list = []
    args = driver._parse(["--config", str(cfg), "--split", "workers", *RUN])

    assert (
        dealer.run(
            ["--config", str(cfg), "--split", "workers", *RUN],
            args,
            spawn=lambda argv, log, env: spawned.append(env["ARBOR_ROOT"]) or InProcess(argv),
        )
        == 0
    )

    assert commands == ["master", "master"] and len(spawned) == 2
    order = json.loads((session / roles.HISTORY / "0003-work_order.json").read_text())
    assert (order["round"], order["map"]["open"]) == (1, ["m-attn", "m-moe"]), "the master started its map"
    workers = sorted((session / "workers").iterdir())
    reports = [roles.load(d / "session", roles.REPORT_FILE) for d in workers]
    assert sorted((r["ended"], r["iterations"]) for r in reports) == [("map", [1, 2]), ("map", [1, 2])]
    dealt = {json.loads((d / roles.ORDER_FILE).read_text())["map"]["open"][0]: d for d in workers}
    assert set(dealt) == {"m-attn", "m-moe"}
    assert json.loads((dealt["m-attn"] / "config.json").read_text())["workspace_root"] == str(tmp_path / "w1")
    assert "time_budget_minutes" not in json.loads((dealt["m-attn"] / "config.json").read_text()), "none to shorten"

    assert calls == ["m-attn", "m-moe"], "by rank"
    assert (ws / "m-attn.py").exists() and (ws / "m-moe.py").exists()
    doc = integrate.load(session, 1)
    assert [e["outcome"] for e in doc["additions"]] == ["kept", "kept"]
    rows = CampaignState.load(session / "session.json").lessons
    booked = [(r["iteration"], r["decision"]) for r in rows if r.get("worker") or r.get("integration")]
    assert booked == [(3, "NOTE"), (4, "NOTE"), (5, "KEEP"), (6, "KEEP")]

    round_report = json.loads((session / roles.HISTORY / "0003-worker_report.json").read_text())
    assert (round_report["order"], round_report["ended"]) == (order["id"], "drained")
    assert [d["id"] for d in round_report["directions"]["closed"]] == ["m-attn", "m-moe"]
    assert len(round_report["workers"]) == 2 and round_report["integration"].endswith("integration.json")
    nxt = directions.load(session)[0]
    assert nxt["pending"]["directions"][0]["id"] == "m-kv", "the update round wrote the next map"
    assert roles.load(session, roles.EXIT_FILE)["outcome"] == roles.ENDED


def test_each_round_the_one_process_deals_has_a_number_a_base_and_a_record_of_its_own(
    tmp_path: Path, monkeypatch
) -> None:
    """A campaign that deals its later map rounds too, in one process. Each dealt round is kept under a number of
    its own, here the map's (each map round is dealt once), with its own base and its own integration record. The
    count reads what either route leaves of a round: this dealer writes no record of taking a round in, and with a
    count of those alone every round was round 1, its base written over and three rounds' additions in one record."""
    from arbor import driver

    cfg, session, ws, calls = _world(
        tmp_path, monkeypatch, {"m-attn": "confirmed", "m-moe": "confirmed", "m-kv": "confirmed"}
    )
    _in_process(monkeypatch)
    argv = ["--config", str(cfg), "--split", "workers", "--cooldown", "0", "--max-iters", "13", "--no-review-gate"]

    assert dealer.run(argv, driver._parse(argv), spawn=lambda argv, log, env: InProcess(argv)) == 0

    orders = [json.loads(p.read_text()) for p in sorted((session / roles.HISTORY).glob("*-work_order.json"))]
    dealt = [(o["round"], o["map_round"]) for o in orders]
    assert len(dealt) >= 3 and dealt == [(n, n) for n in range(1, len(dealt) + 1)], dealt
    folders = sorted(p.name for p in (session / "integrate").glob("round-*"))
    assert folders == [f"round-{n}" for n in range(1, len(dealt) + 1)], "a folder a round"
    bases = [json.loads((integrate.where(session, n) / "base" / "base.json").read_text())["commit"] for n in (1, 2, 3)]
    assert len(set(bases)) == 3, "each round's base is the master's tree as it then stood"
    kept = [[(e["directions"], e["outcome"]) for e in integrate.load(session, n)["additions"]] for n in (1, 2)]
    assert kept == [[(["m-attn"], "kept"), (["m-moe"], "kept")], [(["m-kv"], "kept")]], "a record a round"
    assert calls == ["m-attn", "m-moe", "m-kv"]


def test_a_spent_worker_s_direction_is_settled_and_only_what_held_is_integrated(tmp_path: Path, monkeypatch) -> None:
    from arbor import driver

    cfg, session, ws, calls = _world(tmp_path, monkeypatch, {"m-attn": "not_confirmed"}, spent="m-moe")
    _in_process(monkeypatch)
    argv = ["--config", str(cfg), "--split", "workers", "--cooldown", "0", "--max-iters", "6", "--no-review-gate"]

    assert dealer.run(argv, driver._parse(argv), spawn=lambda argv, log, env: InProcess(argv)) == 0

    closed = {
        d["id"]: d
        for d in json.loads((session / roles.HISTORY / "0003-worker_report.json").read_text())["directions"]["closed"]
    }
    assert closed["m-moe"]["status"] == "killed" and closed["m-moe"]["spent"]
    assert calls == ["m-attn"], "the spent worker kept nothing: no addition"
    assert not (ws / "m-attn.py").exists(), "not confirmed: the master's tree went back"
    rows = CampaignState.load(session / "session.json").lessons
    assert [r["decision"] for r in rows if r.get("integration")] == ["REVERT"]
    assert _git(ws, "status", "--porcelain") == ""


def test_a_worker_s_budget_ends_the_integration_s_reserve_before_the_run_s(tmp_path: Path, monkeypatch) -> None:
    from arbor import driver, slots

    cfg, session, ws, calls = _world(tmp_path, monkeypatch, {"m-attn": "confirmed", "m-moe": "confirmed"})
    raw = json.loads(cfg.read_text())
    raw.update(time_budget_minutes=240)
    raw["workers"]["reserve_minutes"] = 60
    cfg.write_text(json.dumps(raw))
    _in_process(monkeypatch)
    argv = ["--config", str(cfg), "--split", "workers", *RUN]
    assert dealer.run(argv, driver._parse(argv), spawn=lambda argv, log, env: InProcess(argv)) == 0

    for d in (session / "workers").iterdir():
        assert json.loads((d / "config.json").read_text())["time_budget_minutes"] == 180.0
        order = json.loads((d / roles.ORDER_FILE).read_text())
        assert order["limits"]["time_budget_minutes"] == 180.0 and order["slot"]["name"] in ("w1", "w2")
    assert slots.reserve_s(raw) == 3600.0


def test_a_config_that_says_it_has_no_time_budget_runs_with_workers_too(tmp_path: Path, monkeypatch) -> None:
    """`"time_budget_minutes": "none"` is how a campaign says it has no budget (Arbor's launcher refuses a config
    that says nothing). The dealer reads the config's own file, where the word is still a word."""
    from arbor import driver

    cfg, session, ws, calls = _world(tmp_path, monkeypatch, {"m-attn": "confirmed", "m-moe": "confirmed"})
    raw = json.loads(cfg.read_text())
    raw.update(time_budget_minutes="none")
    cfg.write_text(json.dumps(raw))
    _in_process(monkeypatch)
    argv = ["--config", str(cfg), "--split", "workers", *RUN]
    assert dealer.run(argv, driver._parse(argv), spawn=lambda argv, log, env: InProcess(argv)) == 0
    for d in (session / "workers").iterdir():
        assert (
            "time_budget_minutes" not in json.loads((d / roles.ORDER_FILE).read_text())["limits"]
            or not json.loads((d / roles.ORDER_FILE).read_text())["limits"]["time_budget_minutes"]
        )


def test_workers_need_slots_that_can_run_side_by_side(tmp_path: Path, monkeypatch, capsys) -> None:
    from arbor import driver

    cfg, *_ = _world(tmp_path, monkeypatch, {})
    raw = json.loads(cfg.read_text())
    raw["workers"]["slots"][1]["gpu_ids"] = "0"
    cfg.write_text(json.dumps(raw))
    argv = ["--config", str(cfg), "--split", "workers", *RUN]
    assert dealer.run(argv, driver._parse(argv)) == 2
    assert "two slots share a card" in capsys.readouterr().err


def test_a_worker_that_died_settles_nothing_and_its_direction_stays_open(tmp_path: Path) -> None:
    """A round closes what it leaves open as ``killed``: handed back unsettled, or never dealt. A worker that exited
    without a report said neither, so its direction was closed for no reason anyone gave. It stays open."""
    import types

    session = tmp_path / "session"
    session.mkdir()
    doc = directions.new_doc()
    doc["directions"] = [{"id": i, "title": i, "status": "open"} for i in ("m-died", "m-back", "m-waits")]
    doc["directions"][2]["depends_on"] = ["m-back"]
    directions.save(session, doc)
    order = {"round": 1, "start_iteration": 3, "map": {"directions": [{"id": d["id"]} for d in doc["directions"]]}}
    r = dealer.Round(
        dealer.Of(tmp_path / "c.json", {}, session), order, dealer.Workers(None, [], {}, None), dealer.Timing(None)
    )
    slot = types.SimpleNamespace(name="slot-1", gpu_ids=[0])

    r.finish(
        {
            "slot": slot,
            "order": {"id": "o1", "map": {"open": ["m-died"], "directions": []}},
            "dir": tmp_path / "w1",
            "at": "HEAD",
        },
        137,
    )
    r.reports.append({"order": "o2", "directions": {"closed": [], "open": ["m-back"], "added": [], "proposals": []}})

    assert r.crashed == {"m-died"}
    assert sorted(r.close_left(timed_out=False)) == ["m-back", "m-waits"]
    now = {d["id"]: d for d in directions.load(session)[0]["directions"]}
    assert now["m-died"]["status"] == "open" and "why" not in now["m-died"], "exited without a report: still open"
    assert now["m-back"]["status"] == "killed" and "handed back open by 1 workers" in now["m-back"]["why"]
    assert now["m-waits"]["status"] == "killed" and "waits on m-back" in now["m-waits"]["why"]


LAUNCHED = {"host": "arbor-launcher", "keeps": "campaign"}


def _launched(cfg: Path, monkeypatch, seconds: int, reserve_minutes: int) -> None:
    """The config as Arbor's launcher derives it: a host's run in which the campaign owns its KEEPs. The root's
    baseline, which a host's run measures first, is left out: nothing serves here."""
    monkeypatch.setattr("arbor.master._root_baseline", lambda *a, **k: None)
    raw = json.loads(cfg.read_text())
    raw.update(mode="component", component={**LAUNCHED, "seconds": seconds})
    raw["workers"]["reserve_minutes"] = reserve_minutes
    cfg.write_text(json.dumps(raw))


def test_a_master_that_deals_holds_under_a_host_whose_campaign_owns_its_keeps(tmp_path: Path, monkeypatch) -> None:
    """What Arbor's launcher starts when the workers move in: ``arbor master --deal`` on the config it derives. The
    master maps, starts its map itself and exits ``ordered``, as it does for the dealer in one job."""
    from arbor import driver, host

    cfg, session, ws, calls = _world(tmp_path, monkeypatch, {})
    _launched(cfg, monkeypatch, seconds=4 * 3600, reserve_minutes=60)

    assert driver.main_master(["--config", str(cfg), "--deal", *RUN]) == 0

    done = roles.load(session, roles.EXIT_FILE)
    assert done["outcome"] == roles.ORDERED
    order = roles.read_order(done["path"])
    assert (order["round"], order["map"]["open"]) == (1, ["m-attn", "m-moe"]), "the master started its map"
    assert directions.load(session)[0]["phase"] == "active"
    end = host.end(session)
    assert end is not None and (end.end, end.outcome, end.code) == ("ordered", "handed_over", 0), end
    assert calls == [], "nothing is integrated before a round"


def test_a_dealing_master_under_a_host_ends_the_campaign_at_the_integration_s_reserve(
    tmp_path: Path, monkeypatch
) -> None:
    """The reserve is read against the host's deadline as it is against a time budget: with less left than the
    integration needs, the master starts no round and ends the campaign."""
    from arbor import driver, host

    cfg, session, ws, calls = _world(tmp_path, monkeypatch, {})
    _launched(cfg, monkeypatch, seconds=1800, reserve_minutes=60)

    assert driver.main_master(["--config", str(cfg), "--deal", *RUN]) == 0

    done = roles.load(session, roles.EXIT_FILE)
    assert done["outcome"] == roles.ENDED, done
    end = host.end(session)
    assert end is not None and end.end == "done", end
    assert "under the integration's reserve (60 min): no round" in json.dumps(done) + json.dumps(end.as_dict())
    assert "for each slot" not in json.dumps(done), "the config's own reserve needs no explaining"


def test_a_dealing_master_under_the_floor_by_its_job_s_time_alone_hands_over(tmp_path: Path, monkeypatch) -> None:
    """A job's hand-off time is not the campaign's end. With less than a round's floor left of the job and hours of
    the campaign, the master ended ``done``, and a host read a campaign that had finished. It ends ``handed_off``,
    with a checkpoint of its tree as it stands, and the next job's launch goes on from it."""
    import time

    from arbor import component, driver, host

    cfg, session, ws, calls = _world(tmp_path, monkeypatch, {})
    _launched(cfg, monkeypatch, seconds=4 * 3600, reserve_minutes=60)
    raw = json.loads(cfg.read_text())
    raw["component"]["handoff"] = component.iso(time.time() + 1800)  # this job hands off in half an hour
    cfg.write_text(json.dumps(raw))

    assert driver.main_master(["--config", str(cfg), "--deal", *RUN]) == component.EXIT_HANDOFF

    end = host.end(session)
    assert end is not None and end.end == "handed_off", end
    said = json.dumps(roles.load(session, roles.EXIT_FILE)) + json.dumps(end.as_dict())
    assert "min of this job left, under the integration's reserve (60 min): no round in this job" in said
    assert "The campaign, which has" in said and "goes on in the next job" in said
    cp = host.checkpoint(session)
    assert cp is not None and cp.current, "the hand-over names a checkpoint of the session's own iteration"
    assert calls == [], "nothing was dealt or integrated"


def test_a_default_reserve_says_what_it_is_made_of_when_it_ends_the_campaign(tmp_path: Path, monkeypatch) -> None:
    from arbor import driver

    cfg, session, ws, calls = _world(tmp_path, monkeypatch, {})
    _launched(cfg, monkeypatch, seconds=4 * 3600, reserve_minutes=60)
    raw = json.loads(cfg.read_text())
    del raw["workers"]["reserve_minutes"]  # two slots, an A/B of the default 150 minutes each
    cfg.write_text(json.dumps(raw))

    assert driver.main_master(["--config", str(cfg), "--deal", *RUN]) == 0

    done = roles.load(session, roles.EXIT_FILE)
    assert done["outcome"] == roles.ENDED
    assert (
        "under the integration's reserve (300 min): no round. The reserve is one A/B of 150 min for each slot, "
        "a default nothing of this campaign states: `workers.reserve_minutes` in the config states another"
    ) in json.dumps(done)


def test_a_dealt_worker_runs_in_a_session_of_its_own_under_the_same_host(tmp_path: Path, monkeypatch) -> None:
    """The worker Arbor's launcher starts for a dealt order: ``arbor worker --order W --config C``, where C is the
    slot's config with the host's block and a deadline of its own, the campaign's less the integration's reserve.
    It runs its order in its own session, reports there, and what it kept is in the slot's workspace."""
    import time

    from arbor import driver, host, slots

    cfg, session, ws, calls = _world(tmp_path, monkeypatch, {})
    _launched(cfg, monkeypatch, seconds=4 * 3600, reserve_minutes=60)
    assert driver.main_master(["--config", str(cfg), "--deal", *RUN]) == 0
    raw = json.loads(cfg.read_text())
    order = roles.read_order(roles.load(session, roles.EXIT_FILE)["path"])
    slot = slots.plan(raw)[0]
    base = slots.export_base(raw, integrate.where(session, order["round"]) / "base")
    dealt = roles.deal(order, [], [], slots.size(raw))
    where = slots.order_dir(session, dealt["id"])
    at = slots.prepare(slot, base, "round 1")
    doc = slots.worker_config(raw, slot, where, base.get("config") or {})
    ends = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3 * 3600))
    doc["component"] = {**LAUNCHED, "deadline": ends}
    dealt.update(
        slot={
            "name": slot.name,
            "container": slot.container,
            "gpu_ids": list(slot.gpu_ids),
            "port": slot.port,
            "base": at,
        }
    )
    config = slots.write_config(where, doc)
    (where / roles.ORDER_FILE).write_text(json.dumps(dealt))

    assert (
        driver.main_worker(
            ["--order", str(where / roles.ORDER_FILE), "--config", str(config), "--cooldown", "0", "--max-iters", "7"]
        )
        == 0
    )

    mine = where / "session"
    report = roles.load(mine, roles.REPORT_FILE)
    assert (report["order"], report["ended"], report["iterations"]) == (dealt["id"], "map", [1, 2])
    end = host.end(mine)
    assert end is not None and (end.end, end.code) == ("reported", 0), end
    assert json.loads((mine / "component.json").read_text())["deadline"] == ends, "its own deadline, not its start's"
    kept = slots.addition(slot, at, raw, where / "addition.patch")
    assert kept is not None and dealt["map"]["open"][0] in Path(kept["patch"]).read_text()
    assert roles.load(session, roles.EXIT_FILE)["outcome"] == roles.ORDERED, "the master's session is untouched"


def _measured(session: Path, minutes: float = 60.0, order: str = "o-before") -> None:
    """A worker of this master's has run ordinary iterations of ``minutes`` each: its own session says so."""
    theirs = session / "workers" / order / "session"
    theirs.mkdir(parents=True)
    (theirs / "session.json").write_text(
        json.dumps(
            {
                "lessons": [
                    {
                        "iteration": n,
                        "decision": "REVERT",
                        "change": "m-x: tried",
                        "wall_s": 60.0 * minutes,
                        "ts": float(n),
                    }
                    for n in (1, 2)
                ]
            }
        )
    )


def test_the_round_s_floor_is_the_reserve_until_the_workers_have_measured_an_iteration(tmp_path: Path) -> None:
    from arbor import slots

    raw = {"workers": {"reserve_minutes": 60, "slots": []}}
    kept = slots.round_floor(raw, None, tmp_path)
    assert (kept["floor_s"], kept["iteration_from"], kept["iteration_s"]) == (3600.0, "default", 3600.0), (
        "a guess holds no round back"
    )
    assert slots.floor_says(kept) == "the integration's reserve (60 min)"
    _measured(tmp_path)
    (tmp_path / "workers" / "o-torn" / "session").mkdir(parents=True)
    (tmp_path / "workers" / "o-torn" / "session" / "session.json").write_text("{")  # passed over
    kept = slots.round_floor(raw, None, tmp_path)
    assert (kept["floor_s"], kept["iteration_from"]) == (3600.0 + 4140.0, "measured"), "q75 of 60 min x 1.15"
    assert slots.floor_says(kept) == (
        "the round's floor (129 min: the integration's reserve of 60 min and one "
        "worker iteration of 69 min, as this run's workers measured)"
    )
    # A chapter's own iteration and a forge's are no sample of a worker's ordinary one.
    only = tmp_path / "b"
    theirs = only / "workers" / "o1" / "session"
    theirs.mkdir(parents=True)
    (theirs / "session.json").write_text(
        json.dumps(
            {
                "lessons": [
                    {"iteration": 1, "wall_s": 9000.0, "ts": 1.0, "chapter": "map"},
                    {
                        "iteration": 2,
                        "wall_s": 9000.0,
                        "ts": 2.0,
                        "forge": {"item": "m-x.s2", "status": "done", "seconds": 8000},
                    },
                ]
            }
        )
    )
    assert slots.round_floor(raw, None, only)["iteration_from"] == "default"


def test_a_dealing_master_starts_no_round_under_its_floor(tmp_path: Path, monkeypatch) -> None:
    """Two hours left and a reserve of one: a first round starts. The same with workers whose iterations took an
    hour: one more would not fit before the reserve, and the campaign ends saying the three numbers."""
    from arbor import driver, host, stretch

    monkeypatch.setattr(stretch.modes, "_DEALS", [False])  # a master that deals says so for its process: put back
    cfg, session, ws, calls = _world(tmp_path, monkeypatch, {})
    _launched(cfg, monkeypatch, seconds=2 * 3600, reserve_minutes=60)
    _measured(session)

    assert driver.main_master(["--config", str(cfg), "--deal", *RUN]) == 0

    done = roles.load(session, roles.EXIT_FILE)
    assert done["outcome"] == roles.ENDED, done
    end = host.end(session)
    assert end is not None and end.end == "done", end
    assert (
        "under the round's floor (129 min: the integration's reserve of 60 min and one worker iteration of "
        "69 min, as this run's workers measured): no round"
    ) in json.dumps(done) + json.dumps(end.as_dict())
    # Without a measured iteration the same two hours start a round, as they always did.
    other = tmp_path / "first"
    other.mkdir()
    cfg, session, ws, calls = _world(other, monkeypatch, {})
    _launched(cfg, monkeypatch, seconds=2 * 3600, reserve_minutes=60)
    assert driver.main_master(["--config", str(cfg), "--deal", *RUN]) == 0
    assert roles.load(session, roles.EXIT_FILE)["outcome"] == roles.ORDERED


def _stub_round(tmp_path: Path, monkeypatch, deadline, ended: str, detail: str, polls: int = 0, **clock):
    """A round of three orders for one slot, whose workers end with ``ended`` and ``detail`` at the poll after
    ``polls`` polls; everything around the dealing is a stub. ``clock``: the round's ``clock`` and ``sleep``. (the
    round, the orders still to deal, how the round closed)"""
    import types

    from arbor import slots

    monkeypatch.setattr(dealer, "POLL_S", 0)
    monkeypatch.setattr(slots, "export_base", lambda raw, out: {"commit": "0" * 40})
    monkeypatch.setattr(slots, "stop_master", lambda raw: None)
    monkeypatch.setattr(integrate, "run", lambda *a, **k: {})
    todo = [{"id": f"o{k}", "map": {"open": [f"m-{k}"], "directions": []}} for k in (1, 2, 3)]
    monkeypatch.setattr(roles, "deal", lambda order, reports, held, size: todo.pop(0) if todo else None)
    closed: list = []

    class Round(dealer.Round):
        def start(self, slot, dealt, base):
            answers = iter([None] * polls + [0])
            self.running[slot.name] = {
                "slot": slot,
                "order": dealt,
                "proc": types.SimpleNamespace(poll=lambda: next(answers)),
            }

        def finish(self, w, rc):
            self.reports.append({"order": w["order"]["id"], "ended": ended, "detail": detail})

        def close_left(self, timed_out):
            closed.append(timed_out)
            return []

        def report(self, doc, how):
            closed.append(how)
            return {}

    order = {"round": 1, "start_iteration": 3, "map": {"open": ["m-1", "m-2", "m-3"], "directions": []}}
    slot = types.SimpleNamespace(name="w1", gpu_ids=[0])
    return (
        Round(
            dealer.Of(tmp_path / "c.json", {}, tmp_path),
            order,
            dealer.Workers([slot], [], {}, None),
            dealer.Timing(deadline, reserve=0.0, **clock),
        ),
        todo,
        closed,
    )


def test_a_round_deals_nothing_more_once_a_worker_ended_for_its_time(tmp_path: Path, monkeypatch, capsys) -> None:
    """A worker's time is the round's. Dealt on, its direction went to a next worker with the same end, and after
    two such hand-backs the round read as drained and closed what it had left, for lack of time."""
    import time

    from arbor import component
    from arbor.launcher import intake

    spent = f"the next iteration (est 20 min) does not fit {component.BUDGET_SAID} (170 of 180 min spent)"
    r, todo, closed = _stub_round(tmp_path / "a", monkeypatch, time.time() + 36000, "done", spent)
    assert r.run() == 0
    assert [x["order"] for x in r.reports] == ["o1"] and len(todo) == 2, "nothing dealt after it"
    assert closed == [True, "time"], "the round's time is out: what is open stays open"
    assert "order o1's worker ended for its time" in capsys.readouterr().out
    # Under a host a worker's own deadline says the same.
    r, todo, closed = _stub_round(tmp_path / "b", monkeypatch, time.time() + 36000, "deadline", "")
    assert r.run() == 0 and len(r.reports) == 1 and closed == [True, "time"]
    # A worker that ended for anything else frees its slot, and the round goes on until nothing is left to deal.
    r, todo, closed = _stub_round(tmp_path / "c", monkeypatch, time.time() + 36000, "map", "")
    assert r.run() == 0 and len(r.reports) == 3 and closed == [False, "drained"]
    # A campaign with no deadline has no time to be out of.
    r, todo, closed = _stub_round(tmp_path / "d", monkeypatch, None, "done", spent)
    assert r.run() == 0 and len(r.reports) == 3 and closed == [False, "drained"]
    assert intake.out_of_time({"ended": "done", "detail": f"{component.BUDGET_SAID} is spent (180 of 180 min)"})
    assert not intake.out_of_time({"ended": "done", "detail": ""})
    assert not intake.out_of_time({"ended": "map"})


def test_a_round_whose_time_runs_out_while_its_worker_runs_deals_nothing_more(tmp_path: Path, monkeypatch) -> None:
    """The round reads its time on its own clock (``clock``, ``sleep``): here a poll is a minute, and nothing waits.
    150 s are left at the start, over the floor (the reserve, 0 here): an order is dealt. Its worker ends three polls
    later, for its map; by then the round's time is spent, so its slot is dealt nothing more."""
    now = [1_800_000_000.0]
    slept: list[float] = []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    r, todo, closed = _stub_round(
        tmp_path, monkeypatch, now[0] + 150, "map", "", polls=2, clock=lambda: now[0], sleep=sleep
    )
    monkeypatch.setattr(dealer, "POLL_S", 60)
    assert r.run() == 0
    assert [x["order"] for x in r.reports] == ["o1"] and len(todo) == 2 and closed == [True, "time"]
    assert slept == [60, 60, 60] and r.left() == -30.0
    # The same round with time to spare deals all three.
    now[0], slept[:] = 1_800_000_000.0, []
    r, todo, closed = _stub_round(
        tmp_path / "b", monkeypatch, now[0] + 3600, "map", "", polls=2, clock=lambda: now[0], sleep=sleep
    )
    assert r.run() == 0 and len(r.reports) == 3 and closed == [False, "drained"] and len(slept) == 9


def test_no_order_is_dealt_under_the_round_s_floor(tmp_path: Path, monkeypatch) -> None:
    """Ten minutes over the reserve, and this run's workers take an hour an iteration: a worker dealt now would
    start one all the same, its session being new, and run into the reserve."""
    import time

    (tmp_path / "s").mkdir()
    _measured(tmp_path / "s")
    r, todo, closed = _stub_round(tmp_path / "s", monkeypatch, time.time() + 600, "map", "")
    assert r.floor() == 4140.0
    assert r.run() == 0
    assert r.reports == [] and len(todo) == 3 and closed == [True, "time"]

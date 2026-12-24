# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``python3 -m arbor slots plan|base|prepare`` (arbor/slots/): what a launcher that deals asks of the slots. Each
verb prints one JSON object; a request it cannot carry out prints ``{"error", "key"}`` and exits 2. Git is real
(``@host`` workspaces); the iterations are the dealer tests' fakes."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest

from arbor import driver, host, interface, roles, slots
from arbor.launcher import integrate
from arbor.tests.test_dealer import RUN, _launched, _world
from arbor.tests.test_slots import _git


def _ask(capsys, *argv: str) -> tuple[int, dict]:
    capsys.readouterr()
    code = slots.main(list(argv))
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _mapped(tmp_path: Path, monkeypatch, **more):
    """A campaign under Arbor's launcher whose master has dealt its map: (config, session, master workspace, the
    master's order, a dealt order's file). ``more``: keys the campaign's config has beside the world's."""
    cfg, session, ws, _calls = _world(tmp_path, monkeypatch, {})
    if more:
        cfg.write_text(json.dumps({**json.loads(cfg.read_text()), **more}))
    _launched(cfg, monkeypatch, seconds=4 * 3600, reserve_minutes=60)
    assert driver.main_master(["--config", str(cfg), "--deal", *RUN]) == 0
    order = roles.read_order(roles.load(session, roles.EXIT_FILE)["path"])
    dealt = tmp_path / "dealt.json"
    dealt.write_text(json.dumps(roles.deal(order, [], [], 1)))
    return cfg, session, ws, order, dealt


def _ends(hours: float = 3) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + hours * 3600))


def test_plan_gives_the_slots_the_order_size_and_the_reserve_and_writes_nothing(tmp_path, monkeypatch, capsys):
    cfg, session, ws, _calls = _world(tmp_path, monkeypatch, {})
    before = sorted(p.name for p in tmp_path.rglob("*"))
    code, doc = _ask(capsys, "plan", "--config", str(cfg))
    assert code == 0 and interface.check_record("slots_plan", doc) == [], interface.check_record("slots_plan", doc)
    assert [(s["name"], s["workspace"], s["gpu_ids"], s["port"]) for s in doc["slots"]] == [
        ("w1", str(tmp_path / "w1"), [0], 8016),
        ("w2", str(tmp_path / "w2"), [1], 8026),
    ]
    assert (doc["size"], doc["reserve_s"], doc["reserve_from"]) == (1, 0.0, "config")
    assert doc["kernel_lane"] == "off", "said in data: a dealt worker runs no lane"
    assert sorted(p.name for p in tmp_path.rglob("*")) == before, "plan reads only"
    # The default reserve: one A/B a slot, and where an A/B's time is from.
    raw = json.loads(cfg.read_text())
    del raw["workers"]["reserve_minutes"]
    cfg.write_text(json.dumps(raw))
    code, doc = _ask(capsys, "plan", "--config", str(cfg))
    assert code == 0 and doc["reserve_from"] == "default" and doc["reserve_s"] == 2 * doc["ab_s"]
    assert doc["ab_from"] in ("stated", "declared", "default")


@pytest.mark.parametrize(
    "change, key, said",
    [
        (lambda raw: raw.pop("workers"), "workers", "the config has no `workers` block"),
        (lambda raw: raw["workers"]["slots"][1].update(gpu_ids="0"), "workers", "two slots share a card"),
    ],
)
def test_a_config_whose_workers_do_not_plan_is_refused_in_one_object(tmp_path, monkeypatch, capsys, change, key, said):
    cfg, *_ = _world(tmp_path, monkeypatch, {})
    raw = json.loads(cfg.read_text())
    change(raw)
    cfg.write_text(json.dumps(raw))
    code, doc = _ask(capsys, "plan", "--config", str(cfg))
    assert code == slots.EXIT_REFUSED and set(doc) == {"error", "key"} and doc["key"] == key and said in doc["error"]
    code, doc = _ask(capsys, "plan", "--config", str(tmp_path / "none.json"))
    assert code == slots.EXIT_REFUSED and doc["key"] == "config"


def test_base_exports_the_master_s_tree_once_a_round(tmp_path, monkeypatch, capsys):
    cfg, session, ws, order, _dealt = _mapped(tmp_path, monkeypatch)
    code, doc = _ask(capsys, "base", "--config", str(cfg), "--round", "1")
    assert code == 0 and interface.check_record("slots_base", doc) == [], interface.check_record("slots_base", doc)
    where = integrate.where(session, 1) / "base"
    assert (doc["round"], doc["dir"], doc["commit"]) == (1, str(where), _git(ws, "rev-parse", "HEAD"))
    assert Path(doc["patch"]).exists() and _git(ws, "status", "--porcelain") == "", "it changes no workspace"
    assert Path(doc["patch"]).is_absolute() and Path(doc["dir"]).is_absolute()
    # Given again: the recorded base, and nothing rewritten.
    written = (where / "base.json").stat().st_mtime_ns
    assert _ask(capsys, "base", "--config", str(cfg), "--round", "1") == (0, doc)
    assert (where / "base.json").stat().st_mtime_ns == written
    # The master's tree has moved since: workers prepared from the first base must not find a second.
    (ws / "later.py").write_text("X = 1\n")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "iter-9: later")
    code, refused = _ask(capsys, "base", "--config", str(cfg), "--round", "1")
    assert code == slots.EXIT_REFUSED and refused["key"] == "round" and "nothing was exported" in refused["error"]
    assert (where / "base.json").stat().st_mtime_ns == written


def test_prepare_makes_a_slot_ready_and_its_worker_runs_from_what_it_wrote(tmp_path, monkeypatch, capsys):
    cfg, session, ws, order, dealt = _mapped(tmp_path, monkeypatch)
    assert _ask(capsys, "base", "--config", str(cfg), "--round", "1")[0] == 0
    ends = _ends()
    ask = ("prepare", "--config", str(cfg), "--round", "1", "--slot", "w1", "--order", str(dealt), "--deadline", ends)
    (tmp_path / "w1" / "left.py").write_text("an earlier order's leftover\n")

    code, doc = _ask(capsys, *ask)

    assert code == 0 and interface.check_record("slots_prepared", doc) == [], interface.check_record(
        "slots_prepared", doc
    )
    oid = json.loads(dealt.read_text())["id"]
    where = slots.order_dir(session, oid)
    assert (doc["slot"], doc["order"], doc["round"], doc["deadline"]) == ("w1", oid, 1, ends)
    assert (doc["config"], doc["order_file"], doc["session"]) == (
        str(where / "config.json"),
        str(where / roles.ORDER_FILE),
        str(where / "session"),
    )
    assert all(Path(doc[key]).is_absolute() for key in ("config", "order_file", "session", "log"))
    assert not (tmp_path / "w1" / "left.py").exists(), "untracked files are removed"
    assert _git(tmp_path / "w1", "rev-parse", "HEAD") == doc["base"]
    assert _git(tmp_path / "w1", "log", "-1", "--format=%s").startswith(slots.BASE_PREFIX)
    written = json.loads((where / "config.json").read_text())
    assert written["component"] == {"host": "arbor-launcher", "keeps": "campaign", "deadline": ends}
    assert written["policy"]["kernel_lane"] == "off" and "workers" not in written
    assert (written["workspace_root"], written["session_root"]) == (str(tmp_path / "w1"), str(where / "session"))
    placed = json.loads((where / roles.ORDER_FILE).read_text())
    assert placed["slot"] == {
        "name": "w1",
        "container": written["docker_container"],
        "gpu_ids": [0],
        "port": 8016,
        "base": doc["base"],
    }
    assert placed["limits"]["deadline"] == ends and placed["limits"]["time_budget_minutes"] is None
    assert interface.check_record("work_order", placed) == [], interface.check_record("work_order", placed)

    # Given again before any worker ran: the same answer, and nothing reset.
    (tmp_path / "w1" / "kept.py").write_text("not reset\n")
    assert _ask(capsys, *ask) == (0, doc) and (tmp_path / "w1" / "kept.py").exists()
    (tmp_path / "w1" / "kept.py").unlink()

    # The worker runs from exactly what was written.
    assert (
        driver.main_worker(
            ["--order", doc["order_file"], "--config", doc["config"], "--cooldown", "0", "--max-iters", "7"]
        )
        == 0
    )
    assert roles.load(Path(doc["session"]), roles.REPORT_FILE)["order"] == oid
    assert json.loads((Path(doc["session"]) / "component.json").read_text())["deadline"] == ends

    # The order ran: a reset now would lose what it kept.
    code, refused = _ask(capsys, *ask)
    assert code == slots.EXIT_REFUSED and refused["key"] == "order" and "already ran in slot w1" in refused["error"]
    assert (tmp_path / "w1" / f"{placed['map']['open'][0]}.py").exists(), "what it kept is still there"


def test_prepare_refuses_a_slot_whose_worker_is_alive(tmp_path, monkeypatch, capsys):
    """A launcher that is started again after a kill may ask for a slot whose worker still runs."""
    cfg, session, ws, order, dealt = _mapped(tmp_path, monkeypatch)
    assert _ask(capsys, "base", "--config", str(cfg), "--round", "1")[0] == 0
    code, doc = _ask(
        capsys,
        "prepare",
        "--config",
        str(cfg),
        "--round",
        "1",
        "--slot",
        "w1",
        "--order",
        str(dealt),
        "--deadline",
        "none",
    )
    assert code == 0 and doc["deadline"] == "none"
    mine = Path(doc["session"])
    mine.mkdir(parents=True)
    beat = time.time() - 100  # written 100 s ago: about 500 s of the 600 left
    (mine / host.HEARTBEAT).write_text(json.dumps({"epoch": beat, "phase": "gate"}))
    other = tmp_path / "other.json"
    held = json.loads(dealt.read_text())["map"]["open"]
    other.write_text(json.dumps(roles.deal(order, [], held, 1)))
    head = _git(tmp_path / "w1", "rev-parse", "HEAD")

    asked = time.time() - beat
    code, refused = _ask(
        capsys,
        "prepare",
        "--config",
        str(cfg),
        "--round",
        "1",
        "--slot",
        "w1",
        "--order",
        str(other),
        "--deadline",
        "none",
    )
    since = time.time() - beat

    assert code == slots.EXIT_REFUSED and refused["key"] == "slot"
    assert "a worker is alive in slot w1" in refused["error"] and str(mine) in refused["error"]
    # How long to wait: what is left of the 600 s at the heartbeat's age, which runs on while the verb runs (whole
    # seconds on a busy runner), so it is judged between the age when asked and the age when answered.
    wait = re.search(r"ask again in (\d+) s", refused["error"])
    assert "older than 600 s" in refused["error"] and wait, refused["error"]
    assert 600 - since - 1 <= int(wait.group(1)) <= 600 - asked + 1, (wait.group(1), asked, since)
    assert _git(tmp_path / "w1", "rev-parse", "HEAD") == head
    # Its heartbeat ends: the slot is dealt again, once what that worker kept was taken (nothing, here).
    (mine / host.HEARTBEAT).write_text(json.dumps({"epoch": time.time(), "phase": "exit"}))
    code, taken = _ask(
        capsys, "addition", "--config", str(cfg), "--round", "1", "--slot", "w1", "--order-id", doc["order"]
    )
    assert code == 0 and taken["addition"] is None
    code, again = _ask(
        capsys,
        "prepare",
        "--config",
        str(cfg),
        "--round",
        "1",
        "--slot",
        "w1",
        "--order",
        str(other),
        "--deadline",
        "none",
    )
    assert code == 0 and again["order"] == json.loads(other.read_text())["id"]


@pytest.mark.parametrize(
    "flags, key, said",
    [
        ({"--deadline": None}, "deadline", "--deadline is required"),
        ({"--deadline": "tomorrow"}, "deadline", "--deadline 'tomorrow'"),
        ({"--slot": "w9"}, "slot", "no slot 'w9': the config's are w1, w2"),
        ({"--round": "2"}, "round", "round 2 has no base"),
        ({"--order": "CONFIG"}, "order", "not a work order"),
    ],
)
def test_prepare_says_what_it_was_not_given(tmp_path, monkeypatch, capsys, flags, key, said):
    cfg, session, ws, order, dealt = _mapped(tmp_path, monkeypatch)
    assert _ask(capsys, "base", "--config", str(cfg), "--round", "1")[0] == 0
    ask = {
        "--config": str(cfg),
        "--round": "1",
        "--slot": "w1",
        "--order": str(dealt),
        "--deadline": "none",
        **{k: (str(cfg) if v == "CONFIG" else v) for k, v in flags.items()},
    }
    head = _git(tmp_path / "w1", "rev-parse", "HEAD")
    code, refused = _ask(capsys, "prepare", *[x for k, v in ask.items() if v is not None for x in (k, v)])
    assert code == slots.EXIT_REFUSED and refused["key"] == key and said in refused["error"], refused
    assert _git(tmp_path / "w1", "rev-parse", "HEAD") == head, "nothing was reset"


def test_prepare_is_for_a_host_s_run(tmp_path, monkeypatch, capsys):
    cfg, session, ws, _calls = _world(tmp_path, monkeypatch, {})
    code, refused = _ask(
        capsys, "prepare", "--config", str(cfg), "--round", "1", "--slot", "w1", "--order", "x", "--deadline", "none"
    )
    assert code == slots.EXIT_REFUSED and refused["key"] == "mode" and "arbor run --split workers" in refused["error"]


def test_the_client_asks_the_slots_and_deals_as_a_launcher_does(tmp_path, monkeypatch, capsys):
    """A launcher loads the client alone: the same answers through ``host.slots`` and ``host.deal``, each a command
    of its own (run in this process here). A refusal comes back as the answer it is."""
    import subprocess

    cfg, session, ws, order, _dealt = _mapped(tmp_path, monkeypatch)
    ran: list = []

    def run(args, how, sub=""):
        capsys.readouterr()
        ran.append((sub, args[0], args[1]))
        code = roles.main(args) if sub == ".roles" else slots.main(args[1:])
        return subprocess.CompletedProcess(args, code, capsys.readouterr().out, "")

    monkeypatch.setattr(host, "_run", run)

    plan = host.slots("plan", cfg)
    assert [s["name"] for s in plan["slots"]] == ["w1", "w2"] and plan["size"] == 1
    base = host.slots("base", cfg, round=1)
    assert base["commit"] == _git(ws, "rev-parse", "HEAD")

    master_order = roles.load(session, roles.EXIT_FILE)["path"]
    out = tmp_path / "next.json"
    line = host.deal(master_order, out, size=plan["size"])
    assert interface.check_record("deal", line) == [] and line["order"] == str(out)
    first = json.loads(out.read_text())
    assert line["directions"] == first["map"]["open"] == ["m-attn"], "by rank"
    ready = host.slots("prepare", cfg, round=1, slot="w1", order=out, deadline="none")
    assert ready["order"] == first["id"] and Path(ready["config"]).exists()

    again = host.slots("prepare", cfg, round=1, slot="w9", order=out, deadline="none")
    assert set(again) == {"error", "key"} and again["key"] == "slot"
    second = host.deal(master_order, tmp_path / "second.json", held=line["directions"], size=1)
    assert second["directions"] == ["m-moe"]
    third = host.deal(master_order, tmp_path / "third.json", held=["m-attn", "m-moe"], size=1)
    assert interface.check_record("deal", third) == [] and third["order"] is None, "nothing dealt: the line still"
    assert (third["directions"], third["free"], third["held"]) == ([], 0, ["m-attn", "m-moe"]), "wait for workers"
    assert not (tmp_path / "third.json").exists()
    with pytest.raises(host.HostError, match="not one of plan, base, prepare, addition"):
        host.slots("deal", cfg)
    assert ran[:3] == [("", "slots", "plan"), ("", "slots", "base"), (".roles", "deal", "--order")]


def _ran(tmp_path, monkeypatch, capsys, **more):
    """A dealt order whose worker ran in slot w1 and kept one change: (config, session, the order's id, the
    prepare's answer). ``more``: keys the campaign's config has beside the world's."""
    cfg, session, ws, order, dealt = _mapped(tmp_path, monkeypatch, **more)
    assert _ask(capsys, "base", "--config", str(cfg), "--round", "1")[0] == 0
    code, ready = _ask(
        capsys,
        "prepare",
        "--config",
        str(cfg),
        "--round",
        "1",
        "--slot",
        "w1",
        "--order",
        str(dealt),
        "--deadline",
        "none",
    )
    assert code == 0
    assert (
        driver.main_worker(
            ["--order", ready["order_file"], "--config", ready["config"], "--cooldown", "0", "--max-iters", "7"]
        )
        == 0
    )
    return cfg, session, ready["order"], ready


def test_addition_takes_what_the_worker_kept_and_writes_the_master_s_record(tmp_path, monkeypatch, capsys):
    cfg, session, oid, ready = _ran(tmp_path, monkeypatch, capsys)
    ask = ("addition", "--config", str(cfg), "--round", "1", "--slot", "w1", "--order-id", oid)
    head = _git(tmp_path / "w1", "rev-parse", "HEAD")

    code, doc = _ask(capsys, *ask)

    assert code == 0 and interface.check_record("slots_addition", doc) == [], interface.check_record(
        "slots_addition", doc
    )
    where = slots.order_dir(session, oid)
    assert (doc["order"], doc["slot"], doc["round"], doc["left"]) == (oid, "w1", 1, None)
    assert doc["addition"] == str(where / "addition.json") and Path(doc["addition"]).is_absolute()
    record = json.loads((where / "addition.json").read_text())
    assert interface.check_record("addition", record) == [], interface.check_record("addition", record)
    assert (record["order"], record["base"], record["head"]) == (oid, ready["base"], doc["head"])
    assert record["patch"] == f"workers/{oid}/addition.patch", "relative to the session: the master's record"
    assert "KEPT = 'm-attn'" in (session / record["patch"]).read_text()
    assert "left" not in record and _git(tmp_path / "w1", "rev-parse", "HEAD") == head, "it changes no workspace"
    # Given again: the same answer, the same files.
    assert _ask(capsys, *ask) == (0, doc)

    # The workspace was left at an unjudged commit (a worker killed inside an iteration): said, and not taken.
    (tmp_path / "w1" / "cut.py").write_text("never judged\n")
    _git(tmp_path / "w1", "add", "-A")
    _git(tmp_path / "w1", "commit", "-q", "-m", "iter-9: cut")
    code, left = _ask(capsys, *ask)
    assert code == 0 and left["head"] == doc["head"]
    assert left["left"] == {"kept": doc["head"], "workspace": _git(tmp_path / "w1", "rev-parse", "HEAD")}
    assert json.loads((where / "addition.json").read_text())["left"] == left["left"]
    assert "never judged" not in (where / "addition.patch").read_text()


def test_addition_of_a_worker_that_kept_nothing_is_null_and_writes_no_file(tmp_path, monkeypatch, capsys):
    cfg, session, ws, order, dealt = _mapped(tmp_path, monkeypatch)
    assert _ask(capsys, "base", "--config", str(cfg), "--round", "1")[0] == 0
    code, ready = _ask(
        capsys,
        "prepare",
        "--config",
        str(cfg),
        "--round",
        "1",
        "--slot",
        "w1",
        "--order",
        str(dealt),
        "--deadline",
        "none",
    )
    assert code == 0  # and its worker never started
    code, doc = _ask(
        capsys, "addition", "--config", str(cfg), "--round", "1", "--slot", "w1", "--order-id", ready["order"]
    )
    assert code == 0 and interface.check_record("slots_addition", doc) == []
    assert (doc["addition"], doc["head"], doc["left"]) == (None, None, None)
    where = slots.order_dir(session, ready["order"])
    assert not (where / "addition.json").exists() and not (where / "addition.patch").exists()


@pytest.mark.parametrize(
    "verb, flags, key, said",
    [
        ("addition", {"--order-id": "not-the-slots-order"}, "order-id", "slot w1 was last prepared for order"),
        ("addition", {"--order-id": None, "--order": "x.json"}, "order-id", "`addition` takes the dealt order's id as"),
        ("addition", {"--slot": "w2"}, "order-id", "slot w2 was last prepared for nothing"),
        ("addition", {"--slot": "w9"}, "slot", "no slot 'w9'"),
        ("addition", {"--round": "2"}, "round", "round 2 has no base"),
        ("prepare", {"--order-id": "abc", "--deadline": "none"}, "order", "`prepare` takes the dealt order's file as"),
    ],
)
def test_each_of_the_two_refuses_the_other_s_flag_and_says_what_it_was_not_given(
    tmp_path, monkeypatch, capsys, verb, flags, key, said
):
    cfg, session, oid, ready = _ran(tmp_path, monkeypatch, capsys)
    ask = {"--config": str(cfg), "--round": "1", "--slot": "w1", "--order-id": oid, **flags}
    code, refused = _ask(capsys, verb, *[x for k, v in ask.items() if v is not None for x in (k, v)])
    assert code == slots.EXIT_REFUSED and set(refused) == {"error", "key"}, refused
    assert refused["key"] == key and said in refused["error"], refused


def test_addition_waits_for_a_worker_that_is_alive(tmp_path, monkeypatch, capsys):
    cfg, session, oid, ready = _ran(tmp_path, monkeypatch, capsys)
    (Path(ready["session"]) / host.HEARTBEAT).write_text(json.dumps({"epoch": time.time(), "phase": "gate"}))
    code, refused = _ask(capsys, "addition", "--config", str(cfg), "--round", "1", "--slot", "w1", "--order-id", oid)
    assert code == slots.EXIT_REFUSED and refused["key"] == "slot"
    assert "what it kept is taken once it has ended" in refused["error"] and "ask again in" in refused["error"]


def test_the_client_takes_an_addition_by_the_order_s_id(tmp_path, monkeypatch, capsys):
    import subprocess

    cfg, session, oid, ready = _ran(tmp_path, monkeypatch, capsys)

    def run(args, how, sub=""):
        capsys.readouterr()
        code = slots.main(args[1:])
        return subprocess.CompletedProcess(args, code, capsys.readouterr().out, "")

    monkeypatch.setattr(host, "_run", run)
    doc = host.slots("addition", cfg, round=1, slot="w1", order_id=oid)
    assert doc["order"] == oid and Path(doc["addition"]).exists()
    with pytest.raises(host.HostError, match="`addition` takes order_id="):
        host.slots("addition", cfg, round=1, slot="w1", order=ready["order_file"])
    with pytest.raises(host.HostError, match="`prepare` takes order="):
        host.slots("prepare", cfg, round=1, slot="w1", order_id=oid, deadline="none")


def test_prepare_does_not_reset_a_slot_whose_last_addition_nobody_took(tmp_path, monkeypatch, capsys):
    """Nothing but this holds a launcher to "addition, then prepare". A restart after a kill is where the order
    is lost: the reset threw the kept change away, and the addition asked for afterwards was refused as if the
    caller had named the wrong order."""
    cfg, session, oid, ready = _ran(tmp_path, monkeypatch, capsys)
    master_order = roles.read_order(roles.load(session, roles.EXIT_FILE)["path"])
    other = tmp_path / "other.json"
    other.write_text(json.dumps(roles.deal(master_order, [], ["m-attn"], 1)))
    again = (
        "prepare",
        "--config",
        str(cfg),
        "--round",
        "1",
        "--slot",
        "w1",
        "--order",
        str(other),
        "--deadline",
        "none",
    )
    head = _git(tmp_path / "w1", "rev-parse", "HEAD")

    code, refused = _ask(capsys, *again)

    assert code == slots.EXIT_REFUSED and refused["key"] == "slot", refused
    assert f"slot w1's last order ({oid}, round 1) has an addition nobody took" in refused["error"]
    assert f"--round 1 --slot w1 --order-id {oid}" in refused["error"] and "--drop-last" in refused["error"]
    assert _git(tmp_path / "w1", "rev-parse", "HEAD") == head and (tmp_path / "w1" / "m-attn.py").exists()

    # Taken: the slot is the next order's.
    code, taken = _ask(capsys, "addition", "--config", str(cfg), "--round", "1", "--slot", "w1", "--order-id", oid)
    assert code == 0 and Path(taken["addition"]).exists()
    code, nxt = _ask(capsys, *again)
    assert code == 0 and nxt["order"] == json.loads(other.read_text())["id"]
    assert not (tmp_path / "w1" / "m-attn.py").exists(), "reset to the base"
    assert "KEPT = 'm-attn'" in (slots.order_dir(session, oid) / "addition.patch").read_text(), "and nothing lost"


def test_prepare_drops_the_last_order_s_work_only_when_told_to(tmp_path, monkeypatch, capsys):
    cfg, session, oid, ready = _ran(tmp_path, monkeypatch, capsys)
    master_order = roles.read_order(roles.load(session, roles.EXIT_FILE)["path"])
    other = tmp_path / "other.json"
    other.write_text(json.dumps(roles.deal(master_order, [], ["m-attn"], 1)))
    code, nxt = _ask(
        capsys,
        "prepare",
        "--config",
        str(cfg),
        "--round",
        "1",
        "--slot",
        "w1",
        "--order",
        str(other),
        "--deadline",
        "none",
        "--drop-last",
    )
    assert code == 0 and nxt["order"] == json.loads(other.read_text())["id"]
    assert not (tmp_path / "w1" / "m-attn.py").exists()
    assert not (slots.order_dir(session, oid) / "addition.json").exists(), "dropped, as asked"


def test_a_config_outside_the_checkout_needs_to_be_told_where_the_packs_are(tmp_path, monkeypatch, capsys):
    """The config a launcher runs is in the session, with no `packs/` above it. The verbs find the campaign's pack
    through ARBOR_ROOT, as a master and a worker do; without it they say that the config does not load."""
    cfg, session, ws, _calls = _world(tmp_path, monkeypatch, {})
    elsewhere = tmp_path / "elsewhere" / "config.json"
    elsewhere.parent.mkdir()
    elsewhere.write_text(cfg.read_text())
    code, doc = _ask(capsys, "plan", "--config", str(elsewhere))
    assert code == 0 and len(doc["slots"]) == 2, "the tests' world sets ARBOR_ROOT, as a launcher does"
    monkeypatch.delenv("ARBOR_ROOT")
    code, refused = _ask(capsys, "plan", "--config", str(elsewhere))
    assert code == slots.EXIT_REFUSED and refused["key"] == "config" and "pack" in refused["error"]


def _checkout(where: Path, monkeypatch, text: str = "KERNEL = 1\n") -> str:
    """A git checkout outside every workspace, as a kernel library mounted from shared storage is; its commit."""
    for k, v in (("NAME", "t"), ("EMAIL", "t@t")):
        monkeypatch.setenv(f"GIT_AUTHOR_{k}", v)
        monkeypatch.setenv(f"GIT_COMMITTER_{k}", v)
    where.mkdir(parents=True)
    (where / "kernel.py").write_text(text)
    for args in (("init", "-q"), ("add", "-A"), ("commit", "-q", "-m", "the library")):
        _git(where, *args)
    return _git(where, "rev-parse", "HEAD")


def test_base_and_addition_say_where_each_pinned_source_stands(tmp_path, monkeypatch, capsys):
    """A checkout the served stack reads is in no patch: the round's base and the worker's addition each say the
    commit it stood at, and whether its tracked files were as that commit has them."""
    lib = tmp_path / "shared" / "kernels"
    at = _checkout(lib, monkeypatch)
    cfg, session, oid, _ready = _ran(
        tmp_path, monkeypatch, capsys, pinned_sources=[{"name": "kernels", "path": str(lib)}]
    )
    stands = [{"name": "kernels", "path": str(lib), "commit": at, "clean": True}]
    where = integrate.where(session, 1) / "base"
    assert json.loads((where / "base.json").read_text())["sources"] == stands
    code, base = _ask(capsys, "base", "--config", str(cfg), "--round", "1")
    assert code == 0 and base["sources"] == stands and interface.check_record("slots_base", base) == []

    # A cache the server left in the checkout is a file git does not track: not a change.
    (lib / "__pycache__").mkdir()
    (lib / "__pycache__" / "kernel.pyc").write_bytes(b"compiled")
    ask = ("addition", "--config", str(cfg), "--round", "1", "--slot", "w1", "--order-id", oid)
    assert _ask(capsys, *ask)[0] == 0
    record = json.loads((slots.order_dir(session, oid) / "addition.json").read_text())
    assert interface.check_record("addition", record) == [], interface.check_record("addition", record)
    assert record["sources"] == stands
    assert _git(lib, "rev-parse", "HEAD") == at and (lib / "kernel.py").read_text() == "KERNEL = 1\n", "read only"

    # A tracked file edited in place: the record says the checkout is not as its commit has it.
    (lib / "kernel.py").write_text("KERNEL = 2\n")
    assert _ask(capsys, *ask)[0] == 0
    record = json.loads((slots.order_dir(session, oid) / "addition.json").read_text())
    assert record["sources"] == [{**stands[0], "clean": False}]


def test_a_pinned_source_that_is_no_checkout_has_no_commit_and_a_bad_entry_is_refused(tmp_path, monkeypatch, capsys):
    plain = tmp_path / "shared" / "plain"
    plain.mkdir(parents=True)
    (plain / "kernel.py").write_text("KERNEL = 1\n")
    assert slots.sources({"pinned_sources": [{"name": "plain", "path": f"{plain}/"}]}, slots.ws.HOST) == [
        {"name": "plain", "path": str(plain), "commit": None, "clean": None}
    ]
    assert slots.sources({}, slots.ws.HOST) == []
    # A plain folder inside a checkout is not one: the outer repository's commit says nothing of the folder.
    outer = tmp_path / "shared" / "repo"
    _checkout(outer, monkeypatch)
    (outer / "vendor" / "kernels").mkdir(parents=True)
    (outer / "vendor" / "kernels" / "kernel.py").write_text("KERNEL = 1\n")
    assert slots.sources(
        {"pinned_sources": [{"name": "inner", "path": str(outer / "vendor" / "kernels")}]}, slots.ws.HOST
    ) == [{"name": "inner", "path": str(outer / "vendor" / "kernels"), "commit": None, "clean": None}]
    # A status that fails is not read as clean: the checkout has a commit, and nothing says its files are as it.
    whole = slots.sources({"pinned_sources": [{"name": "outer", "path": str(outer)}]}, slots.ws.HOST)
    assert whole[0]["commit"] and whole[0]["clean"] is True
    from arbor.execute import trees

    real = trees._git

    def failing(container, tree, *args, **kw):
        if "status" in args:
            raise RuntimeError("git status in the checkout: fatal: index file corrupt")
        return real(container, tree, *args, **kw)

    monkeypatch.setattr(trees, "_git", failing)
    broken = slots.sources({"pinned_sources": [{"name": "outer", "path": str(outer)}]}, slots.ws.HOST)
    assert broken[0]["commit"] == whole[0]["commit"] and broken[0]["clean"] is None
    monkeypatch.setattr(trees, "_git", real)
    for bad, said in (
        ([{"name": "x"}], "lacks one of them"),
        (["/a/path"], "lacks one of them"),
        ([{"name": "x", "path": "/a"}, {"name": "x", "path": "/b"}], "given twice"),
    ):
        with pytest.raises(ValueError, match=said):
            slots.pinned({"pinned_sources": bad})
    # A verb says so in its one object, by the config's key.
    cfg, _session, _ws, _order, _dealt = _mapped(tmp_path, monkeypatch, pinned_sources=[{"name": "x"}])
    code, refused = _ask(capsys, "base", "--config", str(cfg), "--round", "1")
    assert code == slots.EXIT_REFUSED and refused["key"] == "pinned_sources" and "lacks one of them" in refused["error"]

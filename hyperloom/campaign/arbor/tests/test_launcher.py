# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The default launcher (arbor/launcher/): what it writes, the commands it starts in turn, and how it ends. The
client's seams (``host.check``, ``host.launch``) are stubbed; no Arbor command runs."""

from __future__ import annotations

import calendar
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from arbor import host, interface, launcher, roles
from arbor.launcher import prepare as prepare_mod
from arbor.launcher import run as run_mod
from arbor.launcher.run import Asked, Budget, Console

ROOT = Path(__file__).resolve().parents[2]


def _config(tmp_path: Path, **over) -> Path:
    doc = {
        "pack": "serving",
        "identity": "t",
        "goal": "g",
        "docker_container": "c1",
        "workspace_root": "/ws",
        "session_root": str(tmp_path / "sessions" / "s"),
        "time_budget_minutes": 90,
        "port": 8006,
    }
    for k, v in over.items():
        if v is None:
            doc.pop(k, None)
        else:
            doc[k] = v
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(doc))
    return path


# ── prepare ───────────────────────────────────────────────────


def test_the_campaign_runs_as_a_hosts_and_its_own_config_is_not_touched(tmp_path):
    source = _config(tmp_path)
    before = source.read_text()
    p = prepare_mod.prepare(source)
    session = tmp_path / "sessions" / "s"
    assert p.source == source and p.config == session / launcher.DIR / launcher.CONFIG and p.session == session
    assert p.derived and p.seconds == 5400 and source.read_text() == before
    doc = json.loads(p.config.read_text())
    assert doc["mode"] == "component" and doc["component"] == {
        "host": launcher.HOST_NAME,
        "keeps": "campaign",
        "seconds": 5400,
    }
    assert p.keeps == "campaign" and not p.no_deadline
    assert "time_budget_minutes" not in doc, "under a host the deadline is the clock"
    assert {k: v for k, v in doc.items() if k not in ("mode", "component")} == {
        k: v for k, v in json.loads(before).items() if k != "time_budget_minutes"
    }
    assert p.env == {"ARBOR_ROOT": str(p.root)} and (p.root / "packs").is_dir()
    assert not list((session / launcher.DIR).glob("*.tmp"))


def test_minutes_is_the_budget_and_a_block_of_the_configs_own_is_kept(tmp_path):
    source = _config(tmp_path, component={"notes": "/n.md"})
    p = prepare_mod.prepare(source, minutes=30)
    assert json.loads(p.config.read_text())["component"] == {
        "notes": "/n.md",
        "host": launcher.HOST_NAME,
        "keeps": "campaign",
        "seconds": 1800,
    }
    given = _config(tmp_path, component={"host": "mine", "seconds": 600, "keeps": "host"})
    p = prepare_mod.prepare(given)
    assert p.seconds is None and p.keeps == "host", "a block of the config's own says who owns the KEEPs"
    assert json.loads(p.config.read_text())["component"] == {"host": "mine", "seconds": 600, "keeps": "host"}


def test_a_config_that_says_it_has_no_deadline_gets_none_and_the_start_says_what_bounds_it(tmp_path, monkeypatch):
    """Allowed only when said: a config that forgot its budget is still refused."""
    p = prepare_mod.prepare(_config(tmp_path, time_budget_minutes="none"))
    block = json.loads(p.config.read_text())["component"]
    assert block == {"host": launcher.HOST_NAME, "keeps": "campaign", "deadline": "none"}
    assert p.no_deadline and p.seconds is None
    p = prepare_mod.prepare(_config(tmp_path, time_budget_minutes="none"), minutes=30)
    assert not p.no_deadline and p.seconds == 1800, "--minutes is a budget, and it is this start's word"
    with pytest.raises(prepare_mod.LauncherError, match='"time_budget_minutes": "none"'):
        prepare_mod.prepare(_config(tmp_path, time_budget_minutes=None))
    monkeypatch.setattr(host, "check", lambda *a, **k: {"ok": False, "refused": ["stop here"]})
    out = io.StringIO()
    run_mod.launch(_config(tmp_path, time_budget_minutes="none"), console=Console(out=out))
    said = out.getvalue()
    assert "no deadline: nothing bounds the run but a STOP, a pause, the iteration limit" in said
    assert "the campaign owns its KEEPs:" in said


def test_the_campaigns_own_turn_caps_are_the_hosts_and_a_block_of_its_own_wins(tmp_path):
    """A standalone config's `phase_minutes` (0: no cap) is nothing a host's run reads: the launcher carries it into
    the block, where no cap is -1."""
    p = prepare_mod.prepare(_config(tmp_path, phase_minutes={"agent": 300, "bench": 0}))
    doc = json.loads(p.config.read_text())
    assert doc["component"]["phase_minutes"] == {"agent": 300, "bench": -1} and "phase_minutes" not in doc
    p = prepare_mod.prepare(
        _config(tmp_path, phase_minutes={"agent": 300, "critic": 25}, component={"phase_minutes": {"agent": 120}})
    )
    assert json.loads(p.config.read_text())["component"]["phase_minutes"] == {"agent": 120, "critic": 25}
    p = prepare_mod.prepare(_config(tmp_path))
    assert "phase_minutes" not in json.loads(p.config.read_text())["component"], "none stated: the engine's defaults"
    for wrong in ("90", {"agent": "long"}):
        with pytest.raises(prepare_mod.LauncherError, match="phase_minutes"):
            prepare_mod.prepare(_config(tmp_path, phase_minutes=wrong))


def test_launch_check_prepares_and_checks_and_starts_nothing(tmp_path, monkeypatch):
    """A person's check of a campaign the launcher runs: the same refusals as a start, and no command."""
    monkeypatch.setattr(host, "launch", lambda *a, **k: pytest.fail("started"))
    monkeypatch.setattr(host, "check", lambda *a, **k: {"ok": True, "warnings": ["w1"], "waits": ["a review"]})
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out), asked=Asked(check_only=True)) == 0
    said = out.getvalue()
    assert "warning: w1" in said and "the start will wait for: a review" in said
    assert "the start would go ahead" in said and "Nothing was started" in said
    assert (tmp_path / "sessions" / "s" / launcher.DIR / launcher.CONFIG).is_file(), "the config Arbor would run"
    assert not (tmp_path / "sessions" / "s" / launcher.DIR / "launcher.json").exists(), "no record of a launch"
    monkeypatch.setattr(host, "check", lambda *a, **k: {"ok": False, "refused": ["no such pack"]})
    out = io.StringIO()
    assert (
        run_mod.launch(_config(tmp_path), console=Console(out=out), asked=Asked(check_only=True))
        == host.EXIT_CODES["refused"]
    )
    assert "refused: no such pack" in out.getvalue() and "would go ahead" not in out.getvalue()
    assert "--check" in run_mod.parser().format_help()


def _changing(spent):
    """`arbor check`'s answers for a session last run in one process: it changes hands; then a refusal, to end there."""
    answers = [
        {"ok": True, "plan": {"bounds": {"changing_from": "standalone", "spent_s": spent}}},
        {"ok": False, "refused": ["stop here"]},
    ]
    return lambda *a, **k: answers.pop(0) if answers else pytest.fail("checked a third time")


def test_a_session_arbor_run_started_gets_what_is_left_of_its_budget_from_this_start(tmp_path, monkeypatch):
    """The deadline of a session that changes hands (arbor.host 2.57) is the budget less its spent time, absolute and
    kept: counted from the session's first start, as `seconds` is, it would be past already."""
    monkeypatch.setattr(host, "launch", lambda *a, **k: pytest.fail("started"))
    monkeypatch.setattr(host, "check", _changing(1200.0))
    out = io.StringIO()
    before = time.time()
    run_mod.launch(_config(tmp_path), console=Console(out=out))  # the config's budget: 90 minutes
    session = tmp_path / "sessions" / "s"
    record = json.loads((session / launcher.DIR / prepare_mod.TAKEOVER).read_text())
    assert (record["from"], record["budget_s"], record["spent_s"], record["left_s"]) == (
        "standalone",
        5400,
        1200.0,
        4200.0,
    )
    block = json.loads((session / launcher.DIR / launcher.CONFIG).read_text())["component"]
    assert block["deadline"] == record["deadline"] and "seconds" not in block and block["keeps"] == "campaign"
    ends = calendar.timegm(time.strptime(record["deadline"], "%Y-%m-%dT%H:%M:%SZ"))
    assert before + 4199 <= ends <= time.time() + 4201
    said = out.getvalue()
    assert "this session changes hands" in said and "has spent 20 of its 90 budget minutes" in said
    # The launcher's later starts keep that deadline: the session is a host's by then, and the check says no change.
    p = prepare_mod.prepare(_config(tmp_path))
    assert p.deadline == record["deadline"] and p.seconds is None
    assert json.loads(p.config.read_text())["component"]["deadline"] == record["deadline"]


def test_a_taken_over_session_with_nothing_left_is_refused_and_one_without_a_deadline_has_none(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "launch", lambda *a, **k: pytest.fail("started"))
    monkeypatch.setattr(host, "check", _changing(6000.0))
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == host.EXIT_CODES["refused"]
    assert "has spent its time budget (100 of 90 minutes)" in out.getvalue()
    assert not (tmp_path / "sessions" / "s" / launcher.DIR / prepare_mod.TAKEOVER).exists()
    monkeypatch.setattr(
        host,
        "check",
        lambda *a, **k: {
            "ok": False,
            "refused": ["stop here"],
            "plan": {"bounds": {"changing_from": "standalone", "spent_s": 6000.0}},
        },
    )
    out = io.StringIO()
    run_mod.launch(_config(tmp_path, time_budget_minutes="none"), console=Console(out=out))
    assert "changes hands" in out.getvalue() and "it has no deadline, as its config says" in out.getvalue()
    assert not (tmp_path / "sessions" / "s" / launcher.DIR / prepare_mod.TAKEOVER).exists()


def _epoch(stamp: str) -> int:
    return calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ"))


def test_minutes_on_a_taken_over_session_are_its_whole_budget_from_the_take_over(tmp_path, monkeypatch):
    """`--minutes` is a session's whole budget everywhere. For one taken over, what it had spent in one process counts
    against it, and the time since the take-over; a budget below the spent time is refused."""
    monkeypatch.setattr(host, "launch", lambda *a, **k: pytest.fail("started"))
    monkeypatch.setattr(host, "check", _changing(1200.0))
    run_mod.launch(_config(tmp_path), console=Console(out=io.StringIO()))
    takeover = tmp_path / "sessions" / "s" / launcher.DIR / prepare_mod.TAKEOVER
    first = json.loads(takeover.read_text())
    monkeypatch.setattr(host, "check", lambda *a, **k: {"ok": False, "refused": ["stop here"]})
    out = io.StringIO()
    run_mod.launch(_config(tmp_path), budget=Budget(minutes=30), console=Console(out=out))
    record = json.loads(takeover.read_text())
    assert (record["at"], record["budget_s"], record["spent_s"], record["left_s"]) == (first["at"], 1800, 1200.0, 600.0)
    assert _epoch(record["deadline"]) == _epoch(first["at"]) + 600
    assert "--minutes 30 is this session's budget now" in out.getvalue()
    out = io.StringIO()
    assert (
        run_mod.launch(_config(tmp_path), budget=Budget(minutes=15), console=Console(out=out))
        == host.EXIT_CODES["refused"]
    )
    assert "has spent its time budget (20 of 15 minutes)" in out.getvalue()
    assert json.loads(takeover.read_text()) == record


def test_a_session_handed_back_and_taken_over_again_gets_the_sum_anew(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "launch", lambda *a, **k: pytest.fail("started"))
    monkeypatch.setattr(host, "check", _changing(1200.0))
    run_mod.launch(_config(tmp_path), console=Console(out=io.StringIO()))
    monkeypatch.setattr(host, "check", _changing(3000.0))  # a run in one process had it again, and spent more
    before = time.time()
    run_mod.launch(_config(tmp_path), console=Console(out=io.StringIO()))
    record = json.loads((tmp_path / "sessions" / "s" / launcher.DIR / prepare_mod.TAKEOVER).read_text())
    assert (record["spent_s"], record["left_s"]) == (3000.0, 2400.0)
    assert before + 2399 <= _epoch(record["deadline"]) <= time.time() + 2401


def test_a_take_over_whose_budget_was_only_minutes_keeps_its_deadline_at_the_next_start(tmp_path, monkeypatch):
    """A config with no budget of its own, taken over with --minutes: the next start, without the flag, has the
    deadline the take-over kept, and is not refused for a missing budget."""
    monkeypatch.setattr(host, "launch", lambda *a, **k: pytest.fail("started"))
    monkeypatch.setattr(host, "check", _changing(600.0))
    config = _config(tmp_path, time_budget_minutes=None)
    run_mod.launch(config, budget=Budget(minutes=60), console=Console(out=io.StringIO()))
    record = json.loads((tmp_path / "sessions" / "s" / launcher.DIR / prepare_mod.TAKEOVER).read_text())
    assert (record["budget_s"], record["left_s"]) == (3600, 3000.0)
    assert prepare_mod.prepare(config).deadline == record["deadline"]


def test_packs_are_found_above_the_campaigns_config_as_arbor_finds_them(tmp_path):
    (tmp_path / "site" / "packs").mkdir(parents=True)
    (tmp_path / "site" / "configs" / "a").mkdir(parents=True)
    assert prepare_mod.arbor_root(tmp_path / "site" / "configs" / "a" / "c.json") == tmp_path / "site"
    assert prepare_mod.arbor_root(tmp_path / "elsewhere" / "c.json") == ROOT


def test_a_hosts_config_runs_as_it_is(tmp_path):
    source = _config(tmp_path, mode="component", component={"host": "mb", "seconds": 60})
    p = prepare_mod.prepare(source)
    assert p.config == source and not p.derived and not (p.session / launcher.DIR).exists()
    with pytest.raises(prepare_mod.LauncherError, match="--minutes does not apply"):
        prepare_mod.prepare(source, minutes=5)


@pytest.mark.parametrize(
    "over,said",
    [
        ({"time_budget_minutes": None}, "needs a time budget"),
        ({"time_budget_minutes": 0}, "needs a time budget"),
        ({"time_budget_minutes": True}, "needs a time budget"),
        ({"session_root": None}, "no `session_root`"),
        ({"component": "x"}, "is not an object"),
    ],
)
def test_what_the_launcher_cannot_run_is_refused_before_anything_starts(tmp_path, monkeypatch, over, said):
    monkeypatch.setattr(host, "check", lambda *a, **k: pytest.fail("checked"))
    monkeypatch.setattr(host, "launch", lambda *a, **k: pytest.fail("started"))
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path, **over), console=Console(out=out)) == host.EXIT_CODES["refused"]
    assert "[launcher] refused: " in out.getvalue() and said in out.getvalue()


def test_a_config_that_is_not_json_is_refused(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    with pytest.raises(prepare_mod.LauncherError, match="is not JSON"):
        prepare_mod.prepare(bad)
    with pytest.raises(prepare_mod.LauncherError, match="does not read"):
        prepare_mod.prepare(tmp_path / "none.json")


# ── the run ───────────────────────────────────────────────────


class FakeRun:
    """What ``host.launch`` gives, ended at once as its script says."""

    def __init__(self, world, command, how):
        self.world, self.command, self.how = world, command, how
        self.terminated = 0
        self.polls = 0

    def running(self):
        self.polls += 1
        if self.how.get("signal") and self.polls == 1:
            os.kill(os.getpid(), self.how["signal"])  # a stop arrives while this command runs
            return True
        return bool(self.how.get("signal")) and not self.terminated

    def terminate(self):
        self.terminated += 1
        return True

    def wait(self, timeout=None):
        return self.how.get("code", 0)

    def end(self):
        if self.how.get("end") is None:
            return None
        return host.ExitInfo(
            self.how["end"],
            self.how.get("code", 0),
            self.how.get("outcome", "handed_over"),
            self.how.get("resumable", False),
        )

    def role_exit(self):
        role = self.how.get("role")
        return host.RoleExit(*role) if role else None


class World:
    def __init__(self, monkeypatch, script, checked=None):
        self.script, self.launched, self.checks, self.runs = list(script), [], [], []
        self.checked = checked
        monkeypatch.setattr(run_mod, "POLL_S", 0)
        monkeypatch.setattr(host, "check", self.check)
        monkeypatch.setattr(host, "launch", self.launch)

    def check(self, config, args=(), **kw):
        self.checks.append((Path(config), list(args), kw))
        doc = json.loads(Path(config).read_text())
        return self.checked or {
            "ok": True,
            "refused": [],
            "warnings": [],
            "waits": [],
            "session": doc["session_root"],
            "mode": doc.get("mode"),
        }

    def launch(self, config, args=(), **kw):
        how = self.script.pop(0)
        self.launched.append((kw["command"], config, list(args), kw))
        if how.get("raises"):
            raise host.HostError(how["raises"])
        Path(kw["log"]).parent.mkdir(parents=True, exist_ok=True)
        Path(kw["log"]).write_text(how.get("says", ""))
        run = FakeRun(self, kw["command"], how)
        self.runs.append(run)
        return run


ORDER = "/s/work_order.json"
ORDERED = {"end": "ordered", "role": ("master", "ordered", ORDER), "says": "[arbor] the map is set\n"}
REPORTED = {"end": "reported", "role": ("worker", "reported", "/s/worker_report.json"), "says": "[arbor] KEEP\n"}
ENDED = {"end": "done", "outcome": "finished", "role": ("master", "ended", None, "done")}


@pytest.mark.parametrize(
    "clearable, another, said, unsaid",
    [
        (True, False, "--kind clear --body", "on another node"),
        (True, True, "or start the same command on another node", "does not apply"),
        (False, False, "a `clear` message does not apply to this stop", "--kind clear"),
        (None, False, "arbor master ended: done", "stopped itself"),
    ],
)
def test_a_stop_a_person_must_clear_is_named_and_never_cleared(tmp_path, monkeypatch, clearable, another, said, unsaid):
    """An aborted end waits for a person. The exit record says whether a `clear` message applies (arbor.host 2.67):
    the launcher names the command, with the session, and sends nothing; where it does not apply it points at the
    record's detail; an end that is not such a stop says nothing of it."""
    end = "done" if clearable is None else "aborted"
    stopped = {
        "end": end,
        "outcome": "finished" if clearable is None else "broken",
        "role": ("master", "ended", None, end),
    }
    World(monkeypatch, [stopped])
    monkeypatch.setattr(
        FakeRun,
        "end",
        lambda self: host.ExitInfo(
            end,
            0,
            stopped["outcome"],
            False,
            detail="3 iterations in a row had no measurement",
            cause="agent_failed",
            by="agent",
            another_node=another,
            clearable=clearable,
        ),
    )
    monkeypatch.setattr(host, "send", lambda *a, **k: pytest.fail("the launcher cleared the stop itself"))
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == 0
    text = out.getvalue()
    assert said in text and unsaid not in text
    if clearable:
        assert f"--session {tmp_path / 'sessions' / 's'}" in text and "(agent_failed, by agent)" in text


def test_the_master_then_a_worker_for_its_order_in_turn_until_the_campaign_ends(tmp_path, monkeypatch):
    world = World(monkeypatch, [ORDERED, REPORTED, ORDERED, REPORTED, ENDED])
    out = io.StringIO()
    flags = ["--no-review-gate", "--cooldown", "5"]
    assert run_mod.launch(_config(tmp_path), flags, console=Console(out=out)) == 0
    session = tmp_path / "sessions" / "s"
    derived = session / launcher.DIR / launcher.CONFIG
    assert [(c, cfg, a) for c, cfg, a, _ in world.launched] == [
        ("master", derived, flags),
        ("worker", None, ["--order", ORDER, "--cooldown", "5"]),  # no review flag: its master had it reviewed
        ("master", derived, flags),
        ("worker", None, ["--order", ORDER, "--cooldown", "5"]),
        ("master", derived, flags),
    ]
    for _, _, _, kw in world.launched:
        assert kw["precheck"] is False and Path(kw["session"]) == session
        assert kw["env"] == {"ARBOR_ROOT": str(ROOT)} or (Path(kw["env"]["ARBOR_ROOT"]) / "packs").is_dir()
    assert [c[:2] for c in world.checks] == [(derived, flags)], "one check, of the config Arbor runs, with the flags"
    said = out.getvalue()
    assert "[arbor] the map is set\n" in said and "[arbor] KEEP\n" in said, "each command's output is relayed"
    assert "[launcher] 2: arbor worker --order /s/work_order.json\n" in said
    assert "[launcher] 5: arbor master ended: done (exit 0, finished)\n" in said
    rec = json.loads((session / launcher.DIR / launcher.RECORD).read_text())
    assert rec["schema"] == launcher.RECORD_SCHEMA and len(rec["launches"]) == 1
    last = rec["launches"][-1]
    assert (last["n"], last["code"], last["stopped_by"], last["flags"]) == (1, 0, None, flags) and last["ended"]
    assert {c["launch"] for c in rec["commands"]} == {1}
    assert [(c["n"], c["command"], c["end"], c["code"]) for c in rec["commands"]] == [
        (1, "master", "ordered", 0),
        (2, "worker", "reported", 0),
        (3, "master", "ordered", 0),
        (4, "worker", "reported", 0),
        (5, "master", "done", 0),
    ]
    assert rec["commands"][0]["role"]["next"] == "worker" and rec["commands"][4]["role"]["next"] is None
    assert [Path(c["log"]).name for c in rec["commands"]][:2] == ["0001-master.log", "0002-worker.log"]


def test_a_refused_check_starts_nothing(tmp_path, monkeypatch):
    world = World(
        monkeypatch,
        [],
        checked={
            "ok": False,
            "refused": ["component mode needs server_flags"],
            "warnings": [],
            "waits": [],
            "session": None,
        },
    )
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == host.EXIT_CODES["refused"]
    assert world.launched == [] and "[launcher] refused: component mode needs server_flags\n" in out.getvalue()
    assert not (tmp_path / "sessions" / "s" / launcher.DIR / launcher.RECORD).exists()


@pytest.mark.parametrize(
    "last,code",
    [
        ({"end": "paused", "code": 76, "outcome": "paused", "resumable": True, "role": None}, 76),
        ({"end": "unreachable", "code": 3, "outcome": "resumable", "resumable": True, "role": None}, 3),
        # A model that cannot be reached exits 0 standalone, and its record says it can be resumed: no master after it.
        (
            {
                "end": "unreachable",
                "code": 0,
                "outcome": "resumable",
                "resumable": True,
                "role": ("worker", "reported", "/r.json"),
            },
            0,
        ),
        ({"end": None, "code": 1, "role": None}, 1),  # a crash: no record at all
        ({"end": "aborted", "code": 0, "outcome": "broken", "role": ("worker", "ended", None, "aborted")}, 0),
        # A worker that ended the campaign itself (its last iteration, a stop message) still reports. On a GPU node the
        # master was started after it, and its own `done` was written over the record that said why the run ended.
        ({"end": "done", "code": 0, "outcome": "finished", "role": ("worker", "reported", "/r.json", "done")}, 0),
        ({"end": "ordered", "code": 0, "outcome": None, "role": None}, 0),  # handed over, and no role exit says to whom
    ],
)
def test_any_other_end_ends_the_launcher_with_that_commands_code(tmp_path, monkeypatch, last, code):
    world = World(monkeypatch, [ORDERED, last])
    assert (
        run_mod.launch(_config(tmp_path), console=Console(quiet=True, out=io.StringIO()), asked=Asked(restarts=0))
        == code
    )
    assert [c for c, *_ in world.launched] == ["master", "worker"], "nothing is started after it"
    rec = json.loads((tmp_path / "sessions" / "s" / launcher.DIR / launcher.RECORD).read_text())
    assert rec["launches"][-1]["code"] == code and rec["commands"][-1]["end"] == last["end"]


def test_an_order_without_its_path_ends_the_run(tmp_path, monkeypatch):
    world = World(monkeypatch, [{"end": "ordered", "role": ("master", "ordered", None)}])
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == 1
    assert len(world.launched) == 1 and "named no work order" in out.getvalue()


def test_a_command_that_cannot_be_started_ends_the_run(tmp_path, monkeypatch):
    World(monkeypatch, [{"raises": "could not start python3 -m arbor master: no such file"}])
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == host.EXIT_CODES["refused"]
    assert "could not start arbor master" in out.getvalue()


def test_a_stop_is_passed_on_once_and_no_command_is_started_after_it(tmp_path, monkeypatch):
    before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    stopped = {
        "end": "sigterm",
        "outcome": "finished",
        "signal": signal.SIGTERM,
        "role": ("worker", "reported", "/s/worker_report.json"),
    }
    world = World(monkeypatch, [ORDERED, stopped, ENDED])
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == 0
    assert [c for c, *_ in world.launched] == ["master", "worker"], "the master is not started after the stop"
    assert world.runs[1].terminated == 1, "passed on once"
    assert "passing the stop on to the running command" in out.getvalue()
    rec = json.loads((tmp_path / "sessions" / "s" / launcher.DIR / launcher.RECORD).read_text())
    assert rec["launches"][-1]["stopped_by"] == int(signal.SIGTERM) and rec["commands"][-1]["end"] == "sigterm"
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == before, "the handlers are put back"


def test_a_launch_that_continues_the_session_goes_on_from_the_last_command(tmp_path, monkeypatch):
    """Found on a GPU node: a second launch wrote its record over the first's and appended to the same logs, so the
    first launch's output was relayed again."""
    config = _config(tmp_path)
    world = World(monkeypatch, [ORDERED, {"end": "sigterm", "outcome": "finished", "role": None, "says": "first\n"}])
    assert run_mod.launch(config, console=Console(quiet=True, out=io.StringIO())) == 0
    world = World(monkeypatch, [ORDERED, REPORTED, ENDED])
    out = io.StringIO()
    assert run_mod.launch(config, ["--max-iters", "9"], console=Console(out=out)) == 0
    place = tmp_path / "sessions" / "s" / launcher.DIR
    rec = json.loads((place / launcher.RECORD).read_text())
    assert [(c["n"], c["launch"], c["command"], c["end"]) for c in rec["commands"]] == [
        (1, 1, "master", "ordered"),
        (2, 1, "worker", "sigterm"),
        (3, 2, "master", "ordered"),
        (4, 2, "worker", "reported"),
        (5, 2, "master", "done"),
    ]
    assert [(x["n"], x["flags"], x["code"]) for x in rec["launches"]] == [(1, [], 0), (2, ["--max-iters", "9"], 0)]
    assert sorted(p.name for p in place.glob("*.log")) == [
        "0001-master.log",
        "0002-worker.log",
        "0003-master.log",
        "0004-worker.log",
        "0005-master.log",
    ]
    assert "first\n" not in out.getvalue(), "an earlier launch's output is not relayed again"
    # A record that does not read as the launcher's is not continued, and the logs still are not written over.
    (place / launcher.RECORD).write_text("{ not json")
    World(monkeypatch, [ENDED])
    assert run_mod.launch(config, console=Console(quiet=True, out=io.StringIO())) == 0
    rec = json.loads((place / launcher.RECORD).read_text())
    assert [(c["n"], c["launch"]) for c in rec["commands"]] == [(6, 1)] and (place / "0006-master.log").exists()


# ── what it is built on ─────────────────────────────────────────────────


def test_the_launcher_loads_nothing_of_arbor_but_the_client():
    """It is written against the reference client alone, and never imports the loop: any other launcher can do what
    it does with the client's folder, ``arbor/host/``."""
    code = (
        "import sys, arbor.launcher, arbor.launcher.run, arbor.launcher.prepare; "
        "print(' '.join(sorted(m for m in sys.modules if m == 'arbor' or m.startswith('arbor.'))))"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == [
        "arbor",
        "arbor.host",
        "arbor.host.messages",
        "arbor.host.names",
        "arbor.host.records",
        "arbor.launcher",
        "arbor.launcher.ask",
        "arbor.launcher.prepare",
        "arbor.launcher.roll",
        "arbor.launcher.round",
        "arbor.launcher.run",
    ]


def test_launch_is_a_command_of_arbor():
    from arbor import version

    assert "launch" in version.COMMANDS
    for argv in (["-m", "arbor", "launch", "--help"], ["-m", "arbor.launcher", "--help"]):
        r = subprocess.run([sys.executable, *argv], cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and "usage: arbor launch" in r.stdout, r.stderr
    assert "python3 -m arbor launch --config" in (ROOT / "arbor" / "__main__.py").read_text()


def test_the_flags_it_does_not_name_are_passed_on(tmp_path, monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(
        run_mod,
        "launch",
        lambda config, flags, budget, console, asked: (
            seen.update(config=config, flags=flags, budget=budget, console=console, asked=asked) or 0
        ),
    )
    assert run_mod.main(["--config", "c.json", "--minutes", "45", "--max-iters", "2", "--no-review-gate"]) == 0
    assert seen == {
        "config": "c.json",
        "flags": ["--max-iters", "2", "--no-review-gate"],
        "budget": Budget(minutes=45.0, until=None, successor=None),
        "console": Console(quiet=False, out=None, say=None, typed=None, full_review=False),
        "asked": Asked(check_only=False, split=None, drop_round=None, restarts=run_mod.RESTARTS),
    }
    assert run_mod.main(["--config", "c.json", "--split", "workers", "--drop-round", "4"]) == 0
    assert (seen["asked"].split, seen["asked"].drop_round) == ("workers", 4)
    assert run_mod.main(["--config", "c.json", "--restarts", "-4", "--quiet", "--full-review", "--check"]) == 0
    assert (seen["asked"].restarts, seen["console"].quiet, seen["flags"], seen["console"].full_review) == (
        0,
        True,
        [],
        True,
    )
    assert seen["asked"].check_only is True


# ── recovery ──────────────────────────────────────────────────

UNREACHABLE = {"end": "unreachable", "code": 3, "outcome": "resumable", "resumable": True, "role": None}
CRASH = {"end": None, "code": 1, "role": None}


class Crashed(FakeRun):
    """A command that exited non-zero and left no record: the client classes it as a crash, which can be resumed."""

    def end(self):
        return host.ExitInfo(*("crash", self.how["code"], *host.CRASH[1:]))


def _recovering(monkeypatch, script):
    world = World(monkeypatch, script)
    monkeypatch.setattr(run_mod, "RESTART_PAUSE_S", 0)
    real = world.launch

    def launch(config, args=(), **kw):
        run = real(config, args, **kw)
        if run.how is CRASH:
            run.__class__ = Crashed
        return run

    monkeypatch.setattr(host, "launch", launch)
    return world


def test_a_command_that_can_be_resumed_is_started_again_the_same_command(tmp_path, monkeypatch):
    """The launcher family's `recover` skill: on `resumable`, the same command again, a bounded number of times."""
    world = _recovering(monkeypatch, [ORDERED, UNREACHABLE, CRASH, REPORTED, ENDED])
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), ["--cooldown", "5"], console=Console(out=out)) == 0
    order = ["--order", ORDER, "--cooldown", "5"]
    assert [(c, a) for c, _, a, _ in world.launched] == [
        ("master", ["--cooldown", "5"]),
        ("worker", order),
        ("worker", order),
        ("worker", order),
        ("master", ["--cooldown", "5"]),
    ]
    said = out.getvalue()
    assert "it can be resumed (unreachable): starting the same command again in 0 s (1 of 3)" in said
    assert "it can be resumed (crash): starting the same command again in 0 s (2 of 3)" in said
    assert "arbor worker --order /s/work_order.json (started again, 2 of 3)" in said
    rec = json.loads((tmp_path / "sessions" / "s" / launcher.DIR / launcher.RECORD).read_text())
    assert [(c["command"], c["restart"], c["end"]) for c in rec["commands"]] == [
        ("master", 0, "ordered"),
        ("worker", 0, "unreachable"),
        ("worker", 1, "crash"),
        ("worker", 2, "reported"),
        ("master", 0, "done"),
    ]


def test_the_restarts_are_bounded_in_a_row_and_counted_anew_after_a_good_end(tmp_path, monkeypatch):
    world = _recovering(monkeypatch, [UNREACHABLE, ORDERED, UNREACHABLE, UNREACHABLE, UNREACHABLE])
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), asked=Asked(restarts=2), console=Console(out=out)) == 3
    assert [c for c, *_ in world.launched] == ["master", "master", "worker", "worker", "worker"]
    assert "was started again 2 time(s) in a row: ending here" in out.getvalue()
    world = _recovering(monkeypatch, [UNREACHABLE])
    assert (
        run_mod.launch(_config(tmp_path), asked=Asked(restarts=0), console=Console(quiet=True, out=io.StringIO())) == 3
    )
    assert len(world.launched) == 1


@pytest.mark.parametrize(
    "how,said",
    [
        ({"end": "paused", "code": 76, "outcome": "paused", "resumable": True, "role": None}, None),
        ({"end": "refused", "code": 2, "outcome": "refused", "resumable": False, "role": None}, None),
        ({"end": "aborted", "code": 0, "outcome": "broken", "resumable": False, "role": None}, None),
    ],
)
def test_a_paused_a_refused_or_a_broken_command_is_never_started_again(tmp_path, monkeypatch, how, said):
    world = _recovering(monkeypatch, [how])
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == how["code"]
    assert len(world.launched) == 1 and "starting the same command again" not in out.getvalue()


def test_a_run_whose_node_failed_is_not_started_again_here(tmp_path, monkeypatch):
    world = _recovering(monkeypatch, [{"end": "aborted", "code": 0, "role": None}])
    real = host.launch

    def launch(config, args=(), **kw):
        run = real(config, args, **kw)
        run.end = lambda: host.ExitInfo("aborted", 0, "resumable", True, another_node=True)
        return run

    monkeypatch.setattr(host, "launch", launch)
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == 0
    assert len(world.launched) == 1 and "start the same command on another node" in out.getvalue()


def test_a_stop_during_the_pause_starts_nothing(tmp_path, monkeypatch):
    world = _recovering(monkeypatch, [UNREACHABLE, ENDED])
    monkeypatch.setattr(run_mod, "RESTART_PAUSE_S", 30)

    def sleep(_s):
        os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(run_mod.time, "sleep", sleep)
    assert run_mod.launch(_config(tmp_path), console=Console(quiet=True, out=io.StringIO())) == 3
    assert len(world.launched) == 1
    rec = json.loads((tmp_path / "sessions" / "s" / launcher.DIR / launcher.RECORD).read_text())
    assert rec["launches"][-1]["stopped_by"] == int(signal.SIGTERM)


# ── the gates ─────────────────────────────────────────────────

REVIEW_MD = """# Review before Arbor runs: t

Nothing has run yet.

## The campaign
- **Goal:** serve faster
- **Mode:** component (host `arbor-launcher`)

## The plan: what happens before the first iteration

1. The root's baseline.

## What it optimizes and the bar
- **Metric:** `tput`

## The program the agent reads at iteration 1

A very long program.
"""


class Gated:
    """A master at its review gate: the heartbeat says so, and the client reads the review the session holds."""

    def __init__(self, session: Path, answers=()):
        self.session, self.sent, self.answers = session, [], list(answers)
        self.phase = "review"
        session.mkdir(parents=True, exist_ok=True)
        (session / host.REVIEW_DOC).write_text(REVIEW_MD)
        self.write("pending")

    def write(self, status, **more):
        (self.session / host.REVIEW_RECORD).write_text(
            json.dumps({"schema": "arbor.review/1", "status": status, **more})
        )

    def heartbeat(self):
        return {"phase": self.phase}

    def review(self):
        return host.review(self.session)

    def send(self, kind, body=None, *, wait_s=60.0, **kw):
        assert wait_s == 0, "the launcher never waits on a message: a stop must still get through"
        msg = {"id": f"m{len(self.sent) + 1}", "kind": kind, "body": body, **kw}
        self.sent.append(msg)
        return host.Sent(msg)

    def answer(self, msg_id):
        return self.answers.pop(0) if self.answers else None


class Lines:
    def __init__(self, *lines):
        self.lines = list(lines)

    def get(self):
        return self.lines.pop(0) if self.lines else None


def _gate(typed=None, **kw):
    from arbor.launcher import ask

    out = io.StringIO()
    gate = ask.Gate(lambda text: print(f"[launcher] {text}", file=out), out, typed=typed, who="ada", **kw)
    return gate, out


def test_at_the_review_the_launcher_prints_the_campaign_and_the_plan_once(tmp_path):
    run = Gated(tmp_path / "s")
    gate, out = _gate()
    gate.poll(run)
    gate.poll(run)
    said = out.getvalue()
    assert said.count("a new campaign waits for a person's review before anything runs") == 1
    assert "## The campaign\n- **Goal:** serve faster" in said
    assert "## The plan: what happens before the first iteration\n\n1. The root's baseline." in said
    assert "What it optimizes" not in said and "A very long program" not in said, "not the whole document"
    whole = f"the whole document, with what it runs and the program the agent reads: {tmp_path / 's' / 'REVIEW.md'}"
    assert whole in said
    assert f"python3 -m arbor review --session {tmp_path / 's'} approve|reject" in said
    assert "type `approve" not in said and run.sent == [], "not at a terminal: it shows and waits"

    gate, out = _gate(full=True)
    gate.poll(Gated(tmp_path / "full"))
    assert "A very long program." in out.getvalue() and "the whole document, with" not in out.getvalue()


def test_at_a_terminal_a_typed_decision_is_sent_and_its_answer_decides_what_is_said(tmp_path):
    run = Gated(
        tmp_path / "s",
        answers=[
            None,  # not answered yet
            {"status": "refused", "why": "the bench script is missing"},  # an approval Arbor refuses
            {"status": "pending"},  # read, not settled
            {"status": "applied"},
        ],
    )
    gate, out = _gate(Lines("what?\n", "approve the plan is right\n", "\n", "a\n"))
    gate.poll(run)  # shown, and "what?" is no decision
    assert "to decide: type `approve [note]` or `reject [note]` here" in out.getvalue()
    assert out.getvalue().count("type `approve [note]` or `reject [note]`") == 2 and run.sent == []
    gate.poll(run)  # the approval is sent
    assert run.sent == [
        {
            "id": "m1",
            "kind": "review",
            "sender": "arbor-launcher",
            "body": {"decision": "approve", "by": "ada", "note": "the plan is right"},
        }
    ]
    assert "sent: approve (the plan is right); waiting for Arbor's answer" in out.getvalue()
    gate.poll(run)  # no answer yet: nothing typed is read meanwhile
    assert len(run.sent) == 1
    gate.poll(run)  # refused: said, and the review is still pending
    assert "the decision was refused: the bench script is missing. The review is still pending" in out.getvalue()
    gate.poll(run)  # an empty line is nothing
    gate.poll(run)  # "a" is approve, with no note
    assert run.sent[1]["body"] == {"decision": "approve", "by": "ada"}
    gate.poll(run)  # pending: still waiting for the answer that settles it
    gate.poll(run)  # applied: nothing is said until the record says so
    assert "the review is approved" not in out.getvalue(), "a message sent is never taken as an approval"
    run.write("approved", by="ada", note="", changed=["packs/serve-pack/pack.yaml"])
    run.phase = "start"
    gate.poll(run)
    gate.poll(run)
    assert (
        out.getvalue().count("the review is approved by ada; edited during the review: packs/serve-pack/pack.yaml") == 1
    )


def test_a_review_decided_elsewhere_is_said_and_a_rejection_can_be_typed(tmp_path):
    run = Gated(tmp_path / "s")
    gate, out = _gate()
    gate.poll(run)
    run.write("rejected", by="bo", note="wrong target")
    gate.poll(run)
    assert "the review is rejected by bo (wrong target)" in out.getvalue()

    run = Gated(tmp_path / "t")
    gate, out = _gate(Lines("reject not this model\n"))
    gate.poll(run)
    assert run.sent[0]["body"] == {"decision": "reject", "by": "ada", "note": "not this model"}


def test_no_review_to_show_says_nothing_and_a_conflict_names_its_command(tmp_path):
    for status in ("host", "skipped", "approved"):
        run = Gated(tmp_path / status)
        run.write(status)
        gate, out = _gate(Lines("approve\n"))
        gate.poll(run)
        assert out.getvalue() == "" and run.sent == [], status
    run = Gated(tmp_path / "none")
    (tmp_path / "none" / host.REVIEW_RECORD).unlink()
    gate, out = _gate()
    gate.poll(run)
    assert out.getvalue() == ""
    run.phase = "conflicts"
    gate.poll(run)
    gate.poll(run)
    assert out.getvalue().count(f"python3 -m arbor conflicts --session {tmp_path / 'none'} show") == 1


def test_the_gate_is_looked_at_while_the_master_runs_and_never_stops_the_run(tmp_path, monkeypatch):
    world = World(monkeypatch, [ORDERED, REPORTED, ENDED])
    monkeypatch.setattr(run_mod, "ASK_S", 0)
    polled: list = []

    class Seen(run_mod.Gate):
        def poll(self, run):
            polled.append(run.command)
            raise OSError("the session went away")

    monkeypatch.setattr(run_mod, "Gate", Seen)
    real = FakeRun.running
    monkeypatch.setattr(FakeRun, "running", lambda self: real(self) or self.polls == 1)  # one loop each
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == 0
    assert polled == ["master", "master"], "the masters' gate only, and an error ends that command's polling"
    assert out.getvalue().count("the gate could not be read (OSError: the session went away)") == 2
    assert [c for c, *_ in world.launched] == ["master", "worker", "master"]


def test_what_is_printed_of_a_document_without_those_sections_is_its_head():
    from arbor.launcher import ask

    assert ask.brief("# T\n\nline\n") == "# T\n\nline\n"
    assert ask.parse("  Approve  fine by me ") == ("approve", "fine by me") and ask.parse("r") == ("reject", "")
    assert ask.parse("yes") is None and ask.parse("") is None


# ── the client's role exit ──────────────────────────────────────────────


def test_the_client_reads_the_role_exit_the_roles_write(tmp_path):
    schema = json.loads((interface.ROLE_SCHEMA_DIR / "role_exit.schema.json").read_text())
    props = schema["properties"]
    assert host.ROLE_EXIT == roles.EXIT_FILE
    assert {s for s, _ in host.ROLE_NEXT} <= set(props["side"]["enum"])
    assert {o for _, o in host.ROLE_NEXT} <= set(props["outcome"]["enum"])
    assert set(host.ROLE_NEXT.values()) <= set(props["side"]["enum"])
    assert set(host.RoleExit.__dataclass_fields__) <= set(props), "every field the client reads is the record's"
    assert host.role_exit(tmp_path) is None

    doc = roles.write_exit(tmp_path, roles.RoleExit("master", roles.ORDERED, tmp_path / roles.ORDER_FILE))
    assert interface.check_record("role_exit", doc) == []
    got = host.role_exit(tmp_path)
    assert (got.side, got.outcome, got.path, got.next) == (
        "master",
        "ordered",
        str(tmp_path / roles.ORDER_FILE),
        "worker",
    )
    roles.write_exit(tmp_path, roles.RoleExit("worker", roles.REPORTED, tmp_path / roles.REPORT_FILE))
    assert host.role_exit(tmp_path).next == "master"
    roles.write_exit(tmp_path, roles.RoleExit("master", roles.ENDED, reason="done", detail="the target"))
    got = host.role_exit(tmp_path)
    assert (got.next, got.reason, got.detail, got.path) == (None, "done", "the target", None)
    assert got.as_dict() == {
        "side": "master",
        "outcome": "ended",
        "path": None,
        "reason": "done",
        "detail": "the target",
        "next": None,
    }
    assert set(got.as_dict()) - set(props) == set(host.ADDS["role_exit"])


def test_the_role_exit_reader_is_tolerant(tmp_path):
    import time

    target = tmp_path / host.ROLE_EXIT
    # A record of a newer Arbor: a key this client does not know is ignored, a value of another type is None.
    target.write_text(
        json.dumps(
            {
                "schema": "arbor.role_exit/9",
                "side": "worker",
                "outcome": "reported",
                "path": 7,
                "later": {"x": 1},
                "written_at": "2030-01-01T00:00:00Z",
            }
        )
    )
    got = host.role_exit(tmp_path)
    assert (got.side, got.outcome, got.path, got.detail, got.next) == ("worker", "reported", None, "", "master")
    # The record an earlier command left is not this command's.
    target.write_text(json.dumps({"side": "master", "outcome": "ordered", "written_at": "2020-01-01T00:00:00Z"}))
    assert host.role_exit(tmp_path, since=time.time()) is None and host.role_exit(tmp_path).next == "worker"
    # A record whose time does not read cannot be told from an earlier command's: with `since`, it is not taken,
    # or a launcher would start a worker on a stale order.
    for when in ({}, {"written_at": "yesterday"}, {"written_at": 7}):
        target.write_text(json.dumps({"side": "master", "outcome": "ordered", "path": "/o.json", **when}))
        assert host.role_exit(tmp_path, since=time.time() - 3600) is None, when
        assert host.role_exit(tmp_path).next == "worker", "without `since` the caller asked for whatever is there"
    target.write_text("{ not json")
    assert host.role_exit(tmp_path) is None
    target.write_text("[1]")
    assert host.role_exit(tmp_path) is None


# ── a campaign over several jobs: rolling under the launcher (arbor/launcher/roll.py) ──────────────────────


def _checkpoint(session: Path, iteration: int, *, state: int | None = None, tree=True, **more) -> None:
    """A session's checkpoint as Arbor writes its manifest, and the session's own iteration."""
    base = session / host.CHECKPOINTS
    base.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": "arbor.checkpoint/2",
        "session_format": 2,
        "iteration": iteration,
        "id": f"id{iteration}",
        "at": "2030-01-01T00:00:00Z",
        "tree": {"root_tree": "abc"} if tree else None,
        **more,
    }
    (base / f"{iteration:04d}.json").write_text(json.dumps(doc))
    (base / host.CHECKPOINT_LATEST).write_text(f"{iteration:04d}\n")
    (session / host.STATE).write_text(json.dumps({"iteration": iteration if state is None else state}))


def test_the_client_reads_the_latest_checkpoint_as_a_launcher_must_check_it(tmp_path):
    schema = json.loads((interface.SCHEMA_DIR / "checkpoint.schema.json").read_text())
    from arbor import checkpoints

    assert schema["properties"]["schema"]["const"] == checkpoints.SCHEMA
    assert (host.CHECKPOINTS, host.CHECKPOINT_LATEST) == (checkpoints.DIR, checkpoints.LATEST)
    read = set(host.Checkpoint.__dataclass_fields__) - set(host.ADDS["checkpoint"])
    assert read <= set(schema["properties"]), "every field the client reads is one the contract names"
    assert host.checkpoint(tmp_path) is None

    _checkpoint(tmp_path, 7, reason="pause: asked")
    got = host.checkpoint(tmp_path)
    assert (got.iteration, got.id, got.session_format, got.has_tree, got.tree_error, got.current, got.reason) == (
        7,
        "id7",
        2,
        True,
        None,
        True,
        "pause: asked",
    )
    assert got.file == str(tmp_path / "checkpoints" / "0007.json")
    assert interface.validate(json.loads(Path(got.file).read_text()), schema) == []
    # The session moved on and its pass's checkpoint did not write: do not continue from it by yourself.
    _checkpoint(tmp_path, 7, state=8)
    assert host.checkpoint(tmp_path).current is False
    # A tree that was not captured cannot be restored; a campaign with no workspace has none, which is no fault.
    _checkpoint(tmp_path, 9, tree=False, tree_error="a credential-shaped value in tree.patch")
    got = host.checkpoint(tmp_path)
    assert (got.has_tree, got.tree_error) == (False, "a credential-shaped value in tree.patch")
    _checkpoint(tmp_path, 9, tree=False)
    assert (host.checkpoint(tmp_path).has_tree, host.checkpoint(tmp_path).tree_error) == (False, None)
    # LATEST gone: the highest numbered manifest, as Arbor falls back. A manifest that does not read: None.
    (tmp_path / "checkpoints" / "LATEST").unlink()
    assert host.checkpoint(tmp_path).iteration == 9
    (tmp_path / "checkpoints" / "0009.json").write_text("{ not json")
    assert host.checkpoint(tmp_path) is None


def test_the_clients_restore_runs_the_command_and_a_refusal_is_an_answer(tmp_path, monkeypatch):
    calls: list = []

    def run(args, how):
        calls.append((args, how.env))
        return subprocess.CompletedProcess(args, *answers.pop(0))

    monkeypatch.setattr(host, "_run", run)
    config = tmp_path / "c.json"
    answers = [
        (0, '[arbor] restoring\n{\n "action": "restored (exact history)",\n "checkpoint": 7\n}\n', ""),
        (2, "", "[arbor] restore refused: the workspace is not at its root (HEAD abc, root def)\n"),
        (1, "", ""),
    ]
    got = host.restore(config, env={"ARBOR_ROOT": "/a"})
    assert got.ok and got.code == 0 and got.done == {"action": "restored (exact history)", "checkpoint": 7}
    assert calls[0] == (
        ["restore", "--config", str(config.resolve()), "--checkpoint", "latest", "--json"],
        {"ARBOR_ROOT": "/a"},
    )
    assert "--force" not in calls[0][0], "this client never restores onto another image's tree"
    got = host.restore(config, checkpoint=7)
    assert (got.ok, got.code, got.done) == (False, 2, None) and "the workspace is not at its root" in got.refused
    assert calls[1][0][4] == "7"
    got = host.restore(config)
    assert (got.ok, got.code, got.refused) == (False, 1, "arbor restore exited 1")


def test_the_clients_restore_asks_for_the_checkpoints_dossier_only_when_told_and_says_what_became_of_it(
    tmp_path, monkeypatch
):
    calls: list = []

    def run(args, how):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, json.dumps(answers.pop(0), indent=1), "")

    monkeypatch.setattr(host, "_run", run)
    config = tmp_path / "c.json"
    answers = [
        {"action": "restored", "dossier_state": "kept", "dossier": "differs: kept as it is"},
        {"action": "restored", "dossier_state": "replaced"},
        {"action": "restored"},
        {"action": "restored", "dossier_state": "a word this client does not know"},
    ]
    got = host.restore(config)
    assert "--dossier" not in calls[0], "the default is the command's own: a command without the flag still runs"
    assert got.dossier == "kept"
    got = host.restore(config, dossier="checkpoint")
    assert calls[1][-2:] == ["--dossier", "checkpoint"] and "--force" not in calls[1] and got.dossier == "replaced"
    assert host.restore(config).dossier is None, "the checkpoint holds no dossier, or the command does not say"
    assert host.restore(config).dossier is None
    assert host.Restored(2, False, None, "refused").dossier is None
    with pytest.raises(ValueError, match="dossier must be one of keep, checkpoint"):
        host.restore(config, dossier="force")
    assert len(calls) == 4, "a wrong word starts nothing"
    from arbor import checkpoints

    assert host.DOSSIER_CHOICES == tuple(checkpoints.DOSSIER_CHOICES), "the client's words are the command's"
    assert host.DOSSIER_STATES == tuple(checkpoints.DOSSIER_STATES)


def test_the_exit_says_this_starts_hand_off_time(tmp_path):
    (tmp_path / host.EXIT_RECORD).write_text(
        json.dumps(
            {
                "reason": "handed_off",
                "code": 75,
                "outcome": "handed_over",
                "resumable": False,
                "deadline": "2030-01-02T00:00:00Z",
                "handoff": "2030-01-01T04:00:00Z",
            }
        )
    )
    info = host.end(tmp_path, 75)
    assert (info.end, info.outcome, info.handoff, info.campaign_ended) == (
        "handed_off",
        "handed_over",
        "2030-01-01T04:00:00Z",
        False,
    )
    (tmp_path / host.EXIT_RECORD).write_text(json.dumps({"reason": "done", "outcome": "finished", "handoff": 7}))
    assert host.end(tmp_path, 0).handoff is None


def test_a_jobs_hand_off_time_goes_into_the_config_arbor_runs(tmp_path):
    from arbor.launcher import roll

    p = prepare_mod.prepare(_config(tmp_path), handoff=2_000_000_000)
    block = json.loads(p.config.read_text())["component"]
    assert block == {"host": launcher.HOST_NAME, "keeps": "campaign", "seconds": 5400, "handoff": 2_000_000_000.0}
    with pytest.raises(prepare_mod.LauncherError, match="continues from its checkpoints"):
        prepare_mod.prepare(_config(tmp_path, checkpoints=False), handoff=2_000_000_000)
    with pytest.raises(prepare_mod.LauncherError, match="its host gives each job's"):
        prepare_mod.prepare(_config(tmp_path, mode="component", component={"host": "mb", "seconds": 9}), handoff=1)
    assert roll.when("2033-05-18T03:33:20Z") == roll.when(2_000_000_000) == roll.when("2000000000") == 2e9
    for bad in ("soon", "2033-05-18T03:33:20"):
        with pytest.raises(prepare_mod.LauncherError):
            roll.when(bad)


def test_the_successor_is_submitted_once_when_three_quarters_of_the_job_have_passed(tmp_path):
    from arbor.launcher import roll

    ran: list = []
    clock = {"now": 1000.0}

    def run(command, **kw):
        ran.append((command, kw["shell"]))
        return subprocess.CompletedProcess(command, 0, "Submitted batch job 42\n", "")

    said: list = []
    job = roll.Roll(
        tmp_path,
        1000.0 + 4 * 3600,
        "sbatch next.sbatch",
        say=said.append,
        means=roll.Means(run=run, clock=lambda: clock["now"]),
    )
    assert job.due == 1000.0 + 3 * 3600
    job.tick()
    clock["now"] = job.due - 1
    job.tick()
    assert ran == []
    clock["now"] = job.due
    job.tick()
    job.tick()
    assert ran == [("sbatch next.sbatch", True)], "once"
    assert job.submitted["code"] == 0 and job.submitted["output"] == "Submitted batch job 42"
    assert any(
        "the successor (three quarters of the job have passed): exit 0: Submitted batch job 42" in s for s in said
    )
    # No command given: nothing is run. A command that fails is said, and kept.
    none = roll.Roll(
        tmp_path, 2000.0, None, means=roll.Means(clock=lambda: 9e9, run=lambda *a, **k: pytest.fail("ran"))
    )
    none.tick()
    failing = roll.Roll(
        tmp_path,
        2000.0,
        "false",
        say=said.append,
        means=roll.Means(
            clock=lambda: 9e9, run=lambda c, **k: subprocess.CompletedProcess(c, 1, "", "sbatch: error: no partition\n")
        ),
    )
    failing.tick()
    assert failing.submitted["code"] == 1 and any("nothing will continue this campaign by itself" in s for s in said)


def _handing_over(tmp_path, monkeypatch, successor="sbatch next.sbatch"):
    """A launch whose worker its host's hand-off time stops: the session it leaves, and what was run."""
    session = tmp_path / "sessions" / "s"
    handed = {
        "end": "handed_off",
        "code": 75,
        "outcome": "handed_over",
        "role": ("worker", "reported", "/s/worker_report.json"),
    }
    world = World(monkeypatch, [ORDERED, handed, ENDED])
    ran: list = []
    monkeypatch.setattr(
        "arbor.launcher.roll.subprocess.run",
        lambda c, **k: ran.append(c) or subprocess.CompletedProcess(c, 0, "Submitted 42\n", ""),
    )
    real_end = FakeRun.end
    monkeypatch.setattr(
        FakeRun,
        "end",
        lambda self: (
            host.ExitInfo("handed_off", 75, "handed_over", False, handoff="2033-05-18T03:33:20Z")
            if self.how.get("end") == "handed_off"
            else real_end(self)
        ),
    )
    _checkpoint(session, 4)
    out = io.StringIO()
    code = run_mod.launch(
        _config(tmp_path), console=Console(out=out), budget=Budget(until=2_000_000_000.0, successor=successor)
    )
    return session, world, ran, out.getvalue(), code


def test_a_launch_its_hand_off_time_stops_hands_over_and_ends_75(tmp_path, monkeypatch):
    session, world, ran, said, code = _handing_over(tmp_path, monkeypatch)
    assert code == 75 and [c for c, *_ in world.launched] == ["master", "worker"], "nothing is started after it"
    assert json.loads((session / launcher.DIR / launcher.CONFIG).read_text())["component"]["handoff"] == 2e9
    assert ran == ["sbatch next.sbatch"], "the successor, at the hand-over at the latest, once"
    from arbor.launcher import roll

    doc = json.loads((session / launcher.DIR / roll.HANDOVER).read_text())
    assert doc["schema"] == roll.HANDOVER_SCHEMA and doc["launch"] == 1
    assert doc["handoff"] == "2033-05-18T03:33:20Z", "the time the exit record says stopped it"
    assert doc["checkpoint"] == {
        "iteration": 4,
        "id": "id4",
        "at": "2030-01-01T00:00:00Z",
        "current": True,
        "has_tree": True,
    }
    assert doc["successor"]["code"] == 0 and doc["successor"]["why"] == "the hand-over"
    assert "this job hands over at 2033-05-18T03:33:20Z" in said
    assert "handed over at checkpoint 4; the next job's launch continues from it" in said
    rec = json.loads((session / launcher.DIR / launcher.RECORD).read_text())
    last = rec["launches"][-1]
    assert last["code"] == 75 and last["until"] == "2033-05-18T03:33:20Z" and last["handed_over"]["launch"] == 1
    assert last["successor"] == "sbatch next.sbatch"


def test_the_next_jobs_launch_checks_the_checkpoint_restores_it_and_goes_on(tmp_path, monkeypatch):
    from arbor.launcher import roll

    session, _world, _ran, _said, _code = _handing_over(tmp_path, monkeypatch)
    world = World(monkeypatch, [ORDERED, REPORTED, ENDED])
    restores: list = []
    monkeypatch.setattr(
        host,
        "restore",
        lambda config, **kw: (
            restores.append((Path(config), kw))
            or host.Restored(0, True, {"action": "restored (exact history)", "checkpoint": 4})
        ),
    )
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == 0
    derived = session / launcher.DIR / launcher.CONFIG
    assert restores == [(derived, {"env": {"ARBOR_ROOT": str(ROOT)}, "dossier": "checkpoint"})], (
        "before its first command, once, asking for the dossier the campaign was handed over with"
    )
    assert [c for c, *_ in world.launched] == ["master", "worker", "master"]
    assert "continuing the campaign launch 1 handed over: checkpoint 4, restored (exact history)" in out.getvalue()
    assert not (session / launcher.DIR / roll.HANDOVER).exists()
    assert (session / launcher.DIR / "handover-0001.json").exists(), "set aside: a later launch restores nothing"
    assert "handoff" not in json.loads(derived.read_text())["component"], "this job gave no hand-off time"
    rec = json.loads((session / launcher.DIR / launcher.RECORD).read_text())
    assert [x["n"] for x in rec["launches"]] == [1, 2] and [c["n"] for c in rec["commands"]] == [1, 2, 3, 4, 5]
    # A launch after it finds nothing handed over, and restores nothing.
    World(monkeypatch, [ENDED])
    monkeypatch.setattr(host, "restore", lambda *a, **k: pytest.fail("restored with nothing handed over"))
    assert run_mod.launch(_config(tmp_path), console=Console(quiet=True, out=io.StringIO())) == 0


def test_a_hand_over_the_record_names_is_waited_for_when_its_file_shows_late(tmp_path, monkeypatch):
    """Shared storage can show a file another node just wrote late, and latest to a node that was polling for it:
    the next job's launcher. The last launch's record names the hand-over too, so a launch that does not see the
    file waits for it, and never goes on as if nothing had been handed over."""
    from arbor.launcher import roll

    session, *_ = _handing_over(tmp_path, monkeypatch)
    path, hidden = session / launcher.DIR / roll.HANDOVER, session / launcher.DIR / "not-seen-yet"
    assert roll.owed(session) == 1
    path.rename(hidden)  # this node's view: the file is not there yet
    restores, said, naps = [], [], []
    monkeypatch.setattr(
        host,
        "restore",
        lambda config, **kw: (
            restores.append(1) or host.Restored(0, True, {"action": "restored (exact history)", "checkpoint": 4})
        ),
    )
    prepared = prepare_mod.prepare(_config(tmp_path))

    def nap(seconds):
        naps.append(seconds)
        if len(naps) == 2:
            hidden.rename(path)  # and now it is

    assert roll.take(session, prepared, said.append, sleep=nap) is None
    assert restores == [1] and len(naps) == 2 and "handed over, and its hand-over is not in this node's view" in said[0]
    assert "continuing the campaign launch 1 handed over: checkpoint 4" in said[-1]
    assert (session / launcher.DIR / "handover-0001.json").exists() and roll.owed(session) is None
    assert roll.take(session, prepared, said.append, sleep=lambda s: pytest.fail("waited with nothing owed")) is None


def test_a_hand_over_the_record_names_and_that_never_shows_stops_the_launch(tmp_path, monkeypatch):
    from arbor.launcher import roll

    session, *_ = _handing_over(tmp_path, monkeypatch)
    (session / launcher.DIR / roll.HANDOVER).unlink()
    monkeypatch.setattr(host, "restore", lambda *a, **k: pytest.fail("restored without the hand-over"))
    World(monkeypatch, [])
    now = [1000.0]
    why = roll.take(
        session,
        prepare_mod.prepare(_config(tmp_path)),
        lambda _line: None,
        clock=lambda: now[0],
        sleep=lambda s: now.__setitem__(0, now[0] + s),
    )
    assert "record says it handed over" in why and "cannot be read here 180 s later" in why
    assert now[0] >= 1000.0 + roll.SEEN_S
    # A session that was never handed over owes nothing, and a launch of it does not wait.
    other = tmp_path / "other"
    assert roll.owed(other) is None
    assert roll.take(other, prepare_mod.prepare(_config(tmp_path)), None, sleep=lambda s: pytest.fail("waited")) is None


def test_the_next_jobs_restore_comes_before_its_check(tmp_path, monkeypatch):
    """The campaign owns its KEEPs, so the check refuses a workspace that does not hold the tree the session kept:
    a new job's, until the checkpoint is laid in. The restore is first; `--check` restores nothing, and says a
    hand-over waits."""
    _handing_over(tmp_path, monkeypatch)
    World(monkeypatch, [ORDERED, REPORTED, ENDED])
    restores: list = []
    monkeypatch.setattr(
        host,
        "restore",
        lambda config, **kw: (
            restores.append(1) or host.Restored(0, True, {"action": "restored (exact history)", "checkpoint": 4})
        ),
    )
    monkeypatch.setattr(
        host,
        "check",
        lambda *a, **k: (
            {"ok": True}
            if restores
            else {"ok": False, "refused": ["the workspace does not hold the tree this session kept"]}
        ),
    )
    out = io.StringIO()
    assert (
        run_mod.launch(_config(tmp_path), asked=Asked(check_only=True), console=Console(out=out))
        == host.EXIT_CODES["refused"]
    )
    assert not restores and "a hand-over waits in this session" in out.getvalue()
    assert run_mod.launch(_config(tmp_path), console=Console(quiet=True, out=io.StringIO())) == 0 and restores == [1]


@pytest.mark.parametrize(
    "spoil,said",
    [
        (lambda s: (s / "launcher" / "handover.json").write_text("{ not json"), "does not read as one"),
        (lambda s: (s / "session.json").write_text(json.dumps({"iteration": 5})), "is not the session's own iteration"),
        (lambda s: _checkpoint(s, 6), "handed over at checkpoint 4 and its latest is 6"),
        (lambda s: _checkpoint(s, 4, tree=False, tree_error="git failed"), "holds no tree, so it cannot be restored"),
        (lambda s: [p.unlink() for p in (s / "checkpoints").iterdir()], "has no checkpoint that reads"),
        ("refuse", "`arbor restore` did not lay checkpoint 4 in: the workspace is not at its root"),
    ],
)
def test_a_hand_over_that_does_not_pass_is_not_continued_by_itself(tmp_path, monkeypatch, spoil, said):
    session, _world, _ran, _said, _code = _handing_over(tmp_path, monkeypatch)
    world = World(monkeypatch, [ENDED])
    refused = host.Restored(2, False, None, "the workspace is not at its root (HEAD abc, root def)")
    if spoil == "refuse":
        monkeypatch.setattr(host, "restore", lambda *a, **k: refused)
    else:
        spoil(session)
        monkeypatch.setattr(host, "restore", lambda *a, **k: pytest.fail("restored from a checkpoint that failed"))
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == host.EXIT_CODES["refused"]
    assert world.launched == [] and "[launcher] not continuing by itself: " in out.getvalue()
    assert said in out.getvalue()
    assert (session / "launcher" / "handover.json").exists(), "left for a person to read"


@pytest.mark.parametrize(
    "state,said",
    [
        ("same", "restored (exact history); the dossier is the checkpoint's"),
        ("written", "the dossier written from the checkpoint (this checkout had none)"),
        ("replaced", "this checkout's dossier differed: the checkpoint's is in its place, the old one moved aside"),
        (None, "checkpoint 4, restored (exact history)\n"),
    ],
)
def test_the_next_jobs_launch_says_what_became_of_the_dossier(tmp_path, monkeypatch, state, said):
    _session, _world, _ran, _said, _code = _handing_over(tmp_path, monkeypatch)
    World(monkeypatch, [ENDED])
    done = {"action": "restored (exact history)", "checkpoint": 4, **({"dossier_state": state} if state else {})}
    monkeypatch.setattr(host, "restore", lambda config, **kw: host.Restored(0, True, done))
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == 0
    assert said in out.getvalue()


def test_a_dossier_the_restore_kept_though_asked_for_the_checkpoints_is_not_continued(tmp_path, monkeypatch):
    """It cannot happen unless the write failed or the command is another's: the campaign would go on with a
    dossier it was not handed over with, and nothing would say so."""
    session, _world, _ran, _said, _code = _handing_over(tmp_path, monkeypatch)
    world = World(monkeypatch, [ENDED])
    monkeypatch.setattr(
        host,
        "restore",
        lambda config, **kw: host.Restored(
            0,
            True,
            {
                "action": "restored (exact history)",
                "dossier_state": "kept",
                "dossier": "the checkout's dossier D differs from the checkpoint's: kept as it is",
            },
        ),
    )
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == host.EXIT_CODES["refused"]
    assert world.launched == [] and "[launcher] not continuing by itself: " in out.getvalue()
    assert (
        "the checkout's dossier differs from the checkpoint's and was kept: the checkout's dossier D" in out.getvalue()
    )
    assert (session / "launcher" / "handover.json").exists(), "left for a person to read"


def test_a_campaign_without_a_workspace_is_continued_with_nothing_restored(tmp_path, monkeypatch):
    session, _world, _ran, _said, _code = _handing_over(tmp_path, monkeypatch)
    _checkpoint(session, 4, tree=False)
    World(monkeypatch, [ENDED])
    monkeypatch.setattr(host, "restore", lambda *a, **k: pytest.fail("nothing to restore"))
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == 0
    assert "the campaign has no workspace, so nothing is restored" in out.getvalue()


def test_the_rolling_flags(tmp_path, monkeypatch, capsys):
    seen: dict = {}
    monkeypatch.setattr(
        run_mod, "launch", lambda config, flags, budget, console, asked: seen.update(budget=budget) or 0
    )
    assert run_mod.main(["--config", "c.json", "--until", "2033-05-18T03:33:20Z", "--successor", "sbatch n"]) == 0
    assert (seen["budget"].until, seen["budget"].successor) == (2e9, "sbatch n")
    monkeypatch.setattr(run_mod.time, "time", lambda: 1000.0)
    assert run_mod.main(["--config", "c.json", "--job-minutes", "240"]) == 0
    assert seen["budget"].until == 1000.0 + 240 * 60
    assert run_mod.main(["--config", "c.json", "--until", "5", "--job-minutes", "5"]) == host.EXIT_CODES["refused"]
    assert "give --until or --job-minutes, not both" in capsys.readouterr().err
    assert run_mod.main(["--config", "c.json", "--until", "tomorrow"]) == host.EXIT_CODES["refused"]
    monkeypatch.undo()
    monkeypatch.setattr(host, "check", lambda *a, **k: pytest.fail("checked"))
    out = io.StringIO()
    assert (
        run_mod.launch(_config(tmp_path), console=Console(out=out), budget=Budget(successor="sbatch n"))
        == host.EXIT_CODES["refused"]
    )
    assert "--successor needs this job's hand-off time" in out.getvalue()


def test_the_next_job_waits_for_the_hand_over_of_a_launch_that_still_runs(tmp_path):
    """The successor is submitted before the job ends, so the next job may start first. Without the wait it found
    nothing handed over, and started on a workspace nobody had restored."""
    from arbor.launcher import roll

    session = tmp_path / "s"
    place = session / launcher.DIR
    place.mkdir(parents=True)
    said: list = []
    assert roll.wait(session, said.append) is None and said == [], "no record: nothing to wait for"

    def record(**last):
        (place / launcher.RECORD).write_text(
            json.dumps(
                {
                    "schema": launcher.RECORD_SCHEMA,
                    "launches": [{"n": 1, "ended": "2030-01-01T00:00:00Z"}, {"n": 2, **last}],
                }
            )
        )

    record(until="2033-05-18T03:33:20Z", ended=None)
    assert roll.running(session)["n"] == 2
    clock = {"now": 2e9 - 600}
    naps: list = []

    def sleep(seconds):
        naps.append(seconds)
        clock["now"] += seconds
        if len(naps) == 3:
            (place / roll.HANDOVER).write_text("{}")  # the launch before this one hands over

    assert roll.wait(session, said.append, clock=lambda: clock["now"], sleep=sleep) is None
    assert naps == [roll.WAIT_POLL_S] * 3 and "launch 2 of this campaign still runs" in said[0]
    # It ended without handing over (the campaign ended, or a person stopped it): nothing to wait for.
    (place / roll.HANDOVER).unlink()
    record(until="2033-05-18T03:33:20Z", ended="2033-05-18T03:00:00Z")
    assert roll.running(session) is None
    assert roll.wait(session, said.append, sleep=lambda s: pytest.fail("waited")) is None
    # A launch with no hand-off time is not a rolling job: a second launcher meets the session's lock instead.
    record(ended=None)
    assert roll.running(session) is None
    # It never hands over and never ends: its job died. Half an hour past its time, this launcher gives up.
    record(until="2033-05-18T03:33:20Z", ended=None)
    clock["now"] = 2e9 - 60
    late = roll.wait(
        session, said.append, clock=lambda: clock["now"], sleep=lambda s: clock.__setitem__("now", clock["now"] + s)
    )
    assert "has neither handed over nor ended 30 min after it" in late and clock["now"] >= 2e9 + roll.WAIT_PAST_S


def test_a_launch_that_was_killed_outright_is_not_waited_for(tmp_path):
    """A job that is killed outright ends nothing: its launch has no end in the record and hands nothing over. The
    next job's launcher waited for it until half an hour past its hand-off time, and refused then. A command that
    runs rewrites the session's heartbeat, so its silence says sooner that the launch is gone."""
    from arbor.launcher import roll

    session = tmp_path / "s"
    place = session / launcher.DIR
    place.mkdir(parents=True)
    start = 2e9 - 3600  # an hour before the launch's hand-off time
    clock = {"now": start}
    said: list = []

    def record(**command):
        (place / launcher.RECORD).write_text(
            json.dumps(
                {
                    "schema": launcher.RECORD_SCHEMA,
                    "launches": [{"n": 1, "until": "2033-05-18T03:33:20Z", "ended": None}],
                    "commands": [
                        {"n": 1, "launch": 1, "started": roll._iso(start - 7200), "ended": roll._iso(start - 7000)},
                        {"n": 2, "launch": 1, "started": roll._iso(start - 6000), "ended": None, **command},
                    ],
                }
            )
        )

    def beat(age):
        (session / host.HEARTBEAT).write_text(json.dumps({"epoch": start - age, "phase": "gate"}))

    def wait(naps):
        nap = lambda s: (naps.append(s), clock.__setitem__("now", clock["now"] + s))  # noqa: E731
        return roll.wait(session, said.append, clock=lambda: clock["now"], sleep=nap)

    prior = {"n": 1}
    # Its command runs: the heartbeat is young.
    record()
    beat(100)
    assert roll.gone(session, prior, start) is None
    # The heartbeat stopped a quarter of an hour ago and more: no command of that launch runs.
    beat(roll.GONE_S + 60)
    assert roll.gone(session, prior, start) == roll.GONE_S + 60
    naps: list = []
    assert wait(naps) is None and naps == [], "not waited for, and not refused: the start's check decides"
    assert "it was killed, and hands nothing over" in said[-1] and "python3 -m arbor restore" in said[-1]
    assert len(said) == 1, "and not said to be running"
    # No heartbeat at all, an hour and a half after the command started: the same.
    (session / host.HEARTBEAT).unlink()
    assert roll.gone(session, prior, start) == 6000
    # A command that has just started under an old heartbeat (the command before it wrote it) may live.
    beat(5000)
    record(started=roll._iso(start - 60))
    assert roll.gone(session, prior, start) is None
    # Between two commands, and at a gate that waits for a person, no command runs and nothing writes a heartbeat:
    # nothing is read into that silence.
    record(ended=roll._iso(start - 4000))
    assert roll.gone(session, prior, start) is None
    # It is killed while the next job waits: the wait ends when the silence is long enough, not at the hand-off time.
    record()
    beat(0)
    del said[:]
    assert wait(naps) is None
    assert roll.GONE_S < sum(naps) <= roll.GONE_S + 2 * roll.WAIT_POLL_S and clock["now"] < 2e9
    assert "still runs" in said[0] and "it was killed" in said[-1] and len(said) == 2


def test_the_job_after_a_killed_launch_goes_on_to_its_check(tmp_path, monkeypatch):
    from arbor.launcher import roll

    session, *_ = _handing_over(tmp_path, monkeypatch)
    place = session / launcher.DIR
    doc = json.loads((place / launcher.RECORD).read_text())
    doc["launches"][-1].update(ended=None, handed_over=None)  # the job was killed in its last command
    doc["commands"][-1].update(started="2020-01-01T00:00:00Z", ended=None)
    (place / launcher.RECORD).write_text(json.dumps(doc))
    (place / roll.HANDOVER).unlink()
    world = World(monkeypatch, [ORDERED, REPORTED, ENDED])
    monkeypatch.setattr(host, "restore", lambda *a, **k: pytest.fail("restored with nothing handed over"))
    monkeypatch.setattr(roll.time, "sleep", lambda s: pytest.fail("waited for a launch that is gone"))
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(quiet=True, out=out)) == 0
    assert len(world.checks) == 1 and [c for c, *_ in world.launched] == ["master", "worker", "master"]
    assert out.getvalue().count("it was killed, and hands nothing over") == 1, "said once"
    assert json.loads((place / launcher.RECORD).read_text())["launches"][-1]["n"] == 2


def test_the_next_job_writes_nothing_while_the_launch_before_it_still_runs(tmp_path, monkeypatch):
    """The config Arbor runs is in the session, and a launch's commands read it at each start. A next job whose own
    config names another container waits for the launch before it, and only then writes its own."""
    from arbor.launcher import roll

    session, *_ = _handing_over(tmp_path, monkeypatch)
    place = session / launcher.DIR
    derived, record, hand = place / launcher.CONFIG, place / launcher.RECORD, place / roll.HANDOVER
    was, ended = derived.read_text(), json.loads(record.read_text())
    running = json.loads(record.read_text())
    running["launches"][-1].update(ended=None)  # the launch before this one still runs
    record.write_text(json.dumps(running))
    hand.rename(place / "later")
    seen: list = []

    def wait(where, say, **kw):
        if (place / "later").exists():
            seen.append(derived.read_text() == was)  # nothing of this job's is written yet
            (place / "later").rename(hand)  # and now that launch hands over and ends
            record.write_text(json.dumps(ended))

    monkeypatch.setattr(roll, "wait", wait)
    World(monkeypatch, [ORDERED, REPORTED, ENDED])
    monkeypatch.setattr(
        host,
        "restore",
        lambda config, **kw: host.Restored(0, True, {"action": "restored (exact history)", "checkpoint": 4}),
    )
    assert (
        run_mod.launch(
            _config(tmp_path, docker_container="another-node-s"), console=Console(quiet=True, out=io.StringIO())
        )
        == 0
    )
    assert seen == [True], "the wait came before the config was written"
    assert json.loads(derived.read_text())["docker_container"] == "another-node-s"


def test_a_launch_that_does_not_get_its_predecessors_hand_over_starts_nothing(tmp_path, monkeypatch):
    from arbor.launcher import roll

    world = World(monkeypatch, [ENDED])
    monkeypatch.setattr(roll, "wait", lambda session, say, **kw: "launch 1 was to hand over and did not")
    monkeypatch.setattr(roll, "take", lambda *a, **k: pytest.fail("took a hand-over that never came"))
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out)) == host.EXIT_CODES["refused"]
    assert world.launched == [] and "not continuing by itself: launch 1 was to hand over and did not" in out.getvalue()


# ── several workers at once ───────────────────────────────────────────────────────────────


class _Rounds:
    """The rounds a launch ran, faked: each answers the next of ``answers`` (a deliveries file and how it ended)."""

    def __init__(self, monkeypatch, answers):
        from arbor.launcher import round as dealt

        self.answers, self.ran = list(answers), []
        rounds = self

        class Round:
            def __init__(self, config, session, order_path, by):
                rounds.ran.append({"config": str(config), "order": order_path, "flags": list(by.worker_flags)})

            def run(self):
                return rounds.answers.pop(0)

        monkeypatch.setattr(dealt, "Round", Round)


def test_with_the_split_the_master_deals_and_takes_each_round_in(tmp_path, monkeypatch):
    """`arbor launch --split workers`: the master is started with `--deal`; when it has ordered, the launcher runs
    the round and gives the master its deliveries, and so on until the master ends the campaign."""
    world = World(monkeypatch, [ORDERED, ORDERED, ENDED])
    rounds = _Rounds(
        monkeypatch,
        [("/s/integrate/round-1/delivered.json", "drained"), ("/s/integrate/round-2/delivered.json", "deadline")],
    )
    out = io.StringIO()

    assert (
        run_mod.launch(
            _config(tmp_path),
            ["--cooldown", "0", "--no-review-gate"],
            console=Console(out=out, quiet=True),
            asked=Asked(split="workers"),
        )
        == 0
    )

    assert [c for c, *_ in world.launched] == ["master", "master", "master"], "no worker is the launcher's own here"
    assert [a for _, _, a, _ in world.launched] == [
        ["--deal", "--cooldown", "0", "--no-review-gate"],
        ["--deal", "--delivered", "/s/integrate/round-1/delivered.json", "--cooldown", "0", "--no-review-gate"],
        ["--deal", "--delivered", "/s/integrate/round-2/delivered.json", "--cooldown", "0", "--no-review-gate"],
    ]
    assert [r["order"] for r in rounds.ran] == [ORDER, ORDER] and rounds.ran[0]["flags"] == ["--cooldown", "0"]
    assert world.checks[0][1][-2:] == ["--split", "workers"], "the start is checked as it will be run"
    record = json.loads((tmp_path / "sessions" / "s" / launcher.DIR / launcher.RECORD).read_text())
    assert [(c["command"], c["end"]) for c in record["commands"]] == [
        ("master", "ordered"),
        ("round", "drained"),
        ("master", "ordered"),
        ("round", "deadline"),
        ("master", "done"),
    ]


def test_without_the_split_nothing_deals(tmp_path, monkeypatch):
    world = World(monkeypatch, [ORDERED, REPORTED, ENDED])
    assert run_mod.launch(_config(tmp_path), console=Console(quiet=True, out=io.StringIO())) == 0
    assert [c for c, *_ in world.launched] == ["master", "worker", "master"]
    assert not any("--deal" in a for _, _, a, _ in world.launched)
    monkeypatch.setenv("ARBOR_SPLIT", "workers")  # the environment's split, as `arbor run` reads it
    world = World(monkeypatch, [ORDERED, ENDED])
    _Rounds(monkeypatch, [("/s/d.json", "drained")])
    assert run_mod.launch(_config(tmp_path), console=Console(quiet=True, out=io.StringIO())) == 0
    assert world.launched[0][2][0] == "--deal"
    with pytest.raises(run_mod.LauncherError, match="the launcher runs loop or workers"):
        run_mod.launch(
            _config(tmp_path), console=Console(quiet=True, out=io.StringIO()), asked=Asked(split="processes")
        )


@pytest.mark.parametrize("how, code", [("stopped", 0), ("refused", host.EXIT_CODES["refused"])])
def test_a_round_that_gives_no_deliveries_ends_the_launch(tmp_path, monkeypatch, how, code):
    world = World(monkeypatch, [ORDERED, ENDED])
    _Rounds(monkeypatch, [(None, how)])
    assert (
        run_mod.launch(_config(tmp_path), console=Console(quiet=True, out=io.StringIO()), asked=Asked(split="workers"))
        == code
    )
    assert [c for c, *_ in world.launched] == ["master"], "the master is not started again"
    record = json.loads((tmp_path / "sessions" / "s" / launcher.DIR / launcher.RECORD).read_text())
    assert record["launches"][-1]["code"] == code, "the record says what the launch exited with, not the master's 0"


def test_a_launch_gives_the_master_the_deliveries_it_wrote_last_first(tmp_path, monkeypatch):
    """After a kill, or a hand-over whose integration did not fit, the round's deliveries are in the session and
    the master has not taken them in. The next launch gives the file again before it deals anything."""
    from arbor.launcher import round as dealt

    session = tmp_path / "sessions" / "s"
    delivered = dealt.where(session, 3)
    delivered.parent.mkdir(parents=True)
    delivered.write_text("{}")
    (session / launcher.DIR).mkdir(parents=True)
    (session / launcher.DIR / "round-3.json").write_text(json.dumps({"round": 3, "delivered": str(delivered)}))
    world = World(monkeypatch, [ENDED])
    out = io.StringIO()
    assert run_mod.launch(_config(tmp_path), console=Console(out=out, quiet=True), asked=Asked(split="workers")) == 0
    assert world.launched[0][2] == ["--deal", "--delivered", str(delivered)]
    assert "a dealt round's deliveries wait in this session" in out.getvalue()
    world = World(monkeypatch, [ENDED])
    assert run_mod.launch(_config(tmp_path), console=Console(out=io.StringIO(), quiet=True)) == 0
    assert world.launched[0][2] == [], "one worker at a time: nothing was dealt, nothing is given"


def test_a_next_job_gives_the_deliveries_the_exit_record_names(tmp_path, monkeypatch):
    """A master that handed off inside its integration says which deliveries wait (the exit record's `intake`). A
    launcher started by a new job has no memory of a file: the record is what it reads."""
    from types import SimpleNamespace

    from arbor.launcher import round as dealt

    session = tmp_path / "sessions" / "s"
    named = dealt.where(session, 2)
    named.parent.mkdir(parents=True)
    named.write_text("{}")
    monkeypatch.setattr(
        host,
        "end",
        lambda where, *a, **k: SimpleNamespace(intake={"round": 2, "deliveries": "integrate/round-2/delivered.json"}),
    )
    assert dealt.pending(session) == str(named)
    world = World(monkeypatch, [ENDED])
    assert (
        run_mod.launch(_config(tmp_path), console=Console(out=io.StringIO(), quiet=True), asked=Asked(split="workers"))
        == 0
    )
    assert world.launched[0][2] == ["--deal", "--delivered", str(named)]
    # Nothing named, and nothing written by this launcher: nothing is given.
    monkeypatch.setattr(host, "end", lambda where, *a, **k: SimpleNamespace(intake=None))
    named.unlink()
    assert dealt.pending(session) is None


def _refused_at_a_start(tmp_path, file_round: int, waiting_round: int | None):
    """A session whose launcher wrote round ``file_round``'s deliveries, and whose waiting order is of
    ``waiting_round`` (None: no order waits). (session, the deliveries file)"""
    from arbor.launcher import round as dealt

    session = tmp_path / "sessions" / "s"
    stale = dealt.where(session, file_round)
    stale.parent.mkdir(parents=True)
    stale.write_text(json.dumps({"round": file_round}))
    (session / launcher.DIR).mkdir(parents=True)
    (session / launcher.DIR / f"round-{file_round}.json").write_text(
        json.dumps({"round": file_round, "delivered": str(stale)})
    )
    if waiting_round is not None:
        (session / "work_order.json").write_text(json.dumps({"id": "m", "round": waiting_round}))
    return session, stale


REFUSED_FILE = {"end": "refused", "code": host.EXIT_CODES["refused"], "outcome": "refused"}


@pytest.mark.parametrize(
    "waiting, why", [(None, "no order of the session waits"), (1, "the order that waits is of round 1")]
)
def test_deliveries_whose_round_is_gone_are_set_aside_and_the_master_started_without(
    tmp_path, monkeypatch, waiting, why
):
    """The file is of a round the session no longer has (it was restored to an earlier checkpoint). The master
    refuses it; the launcher reads from the two files that the round is gone, and goes on without them."""
    from arbor.launcher import round as dealt

    session, stale = _refused_at_a_start(tmp_path, 3, waiting)
    world = World(monkeypatch, [REFUSED_FILE, ENDED])
    out = io.StringIO()

    assert run_mod.launch(_config(tmp_path), console=Console(out=out, quiet=True), asked=Asked(split="workers")) == 0

    assert [a for _, _, a, _ in world.launched] == [["--deal", "--delivered", str(stale)], ["--deal"]]
    assert why in out.getvalue() and "starting the master without them" in out.getvalue()
    assert "--drop-round" not in out.getvalue(), "nothing to decide: the round is gone"
    assert stale.is_file(), "nothing is deleted"
    noted = json.loads((session / launcher.DIR / "round-3.json").read_text())["not_taken"]
    assert noted["round_gone"] is True and noted["deliveries"] == str(stale)
    assert dealt.last_delivered(session) is None, "and it is not given again"


def test_deliveries_the_master_refuses_for_a_round_it_still_waits_for_end_the_launch(tmp_path, monkeypatch):
    """Any other refusal is a broken hand-in of a round that is still owed: a report that is not there, an order
    not dealt from the one that waits. Going on would lose what the workers kept, in silence."""
    from arbor.launcher import round as dealt

    session, stale = _refused_at_a_start(tmp_path, 3, 3)
    world = World(monkeypatch, [REFUSED_FILE, ENDED])
    real_end = FakeRun.end
    monkeypatch.setattr(
        FakeRun,
        "end",
        lambda self: (
            host.ExitInfo("refused", 2, "refused", False, reasons=("order o-7: its report is not in the session",))
            if self.how.get("end") == "refused"
            else real_end(self)
        ),
    )
    out = io.StringIO()

    assert (
        run_mod.launch(_config(tmp_path), console=Console(out=out, quiet=True), asked=Asked(split="workers"))
        == host.EXIT_CODES["refused"]
    )

    assert len(world.launched) == 1, "the master is not started without them"
    said = out.getvalue()
    assert "refused: order o-7: its report is not in the session" in said
    assert "which the session's order still waits for. Not continuing by itself" in said
    assert "the master refused round 3's deliveries" in said
    assert f"--deal --delivered {stale}" in said
    noted = json.loads((session / launcher.DIR / "round-3.json").read_text())["not_taken"]
    assert noted["round_gone"] is False and noted["reasons"] == ["order o-7: its report is not in the session"]
    assert stale.is_file() and dealt.last_delivered(session) == str(stale), "still owed, and still given"
    assert "--drop-round 3" in said and "at this start or any later one" in said
    # A second start is often not a person's (a requeued job, a successor): it ends on the same refusal.
    world = World(monkeypatch, [REFUSED_FILE, ENDED])
    assert (
        run_mod.launch(_config(tmp_path), console=Console(out=io.StringIO(), quiet=True), asked=Asked(split="workers"))
        == host.EXIT_CODES["refused"]
    )
    assert [a for _, _, a, _ in world.launched] == [["--deal", "--delivered", str(stale)]]
    # Dropping is said: `--drop-round N`. The file is kept, the master started without it, the round dealt again.
    world = World(monkeypatch, [ENDED])
    out = io.StringIO()
    assert (
        run_mod.launch(
            _config(tmp_path), console=Console(out=out, quiet=True), asked=Asked(split="workers", drop_round=3)
        )
        == 0
    )
    assert world.launched[0][2] == ["--deal"] and "round 3's dealt work is dropped, as asked" in out.getvalue()
    record = json.loads((session / launcher.DIR / "round-3.json").read_text())
    dropped = record["drops"][0]
    assert record["delivered"] is None and Path(dropped["deliveries"]).is_file()
    assert json.loads(Path(dropped["deliveries"]).read_text()) == {"round": 3}
    assert dropped["refused"]["reasons"] == ["order o-7: its report is not in the session"], "why, kept with it"
    assert dealt.last_delivered(session) is None
    # The flag for a round whose deliveries do not wait drops nothing.
    world = World(monkeypatch, [ENDED])
    out = io.StringIO()
    assert (
        run_mod.launch(
            _config(tmp_path), console=Console(out=out, quiet=True), asked=Asked(split="workers", drop_round=3)
        )
        == 0
    )
    assert "no deliveries of round 3 wait in this session: nothing is dropped" in out.getvalue()


def test_a_round_the_master_began_to_take_in_cannot_be_freed_by_a_drop_and_the_launcher_says_so(tmp_path, monkeypatch):
    """The master had begun taking in other deliveries for the round: a delivery is final, and a round dealt again
    is refused the same way. The launcher does not offer the flag."""
    session, stale = _refused_at_a_start(tmp_path, 3, 3)
    World(monkeypatch, [REFUSED_FILE])
    real_end = FakeRun.end
    monkeypatch.setattr(
        FakeRun,
        "end",
        lambda self: (
            host.ExitInfo(
                "refused",
                2,
                "refused",
                False,
                reasons=("round 3 was given to the master with other deliveries: a delivery is final",),
            )
            if self.how.get("end") == "refused"
            else real_end(self)
        ),
    )
    out = io.StringIO()
    assert (
        run_mod.launch(_config(tmp_path), console=Console(out=out, quiet=True), asked=Asked(split="workers"))
        == host.EXIT_CODES["refused"]
    )
    said = out.getvalue()
    assert "`--drop-round` cannot free this round" in said and "with `--drop-round 3`" not in said
    assert "integrate/round-3/intake.json" in said and "which the launcher never does" in said


def test_deliveries_the_master_refuses_right_after_their_round_end_the_launch_the_same_way(tmp_path, monkeypatch):
    """Not only at a start: the master may refuse the file of the round the launcher has just run."""
    from arbor.launcher import round as dealt

    session = tmp_path / "sessions" / "s"
    fresh = dealt.where(session, 1)
    fresh.parent.mkdir(parents=True)
    fresh.write_text(json.dumps({"round": 1}))
    (session / "work_order.json").write_text(json.dumps({"id": "m", "round": 1}))
    world = World(monkeypatch, [ORDERED, REFUSED_FILE])
    _Rounds(monkeypatch, [(str(fresh), "drained")])
    out = io.StringIO()
    assert (
        run_mod.launch(_config(tmp_path), console=Console(out=out, quiet=True), asked=Asked(split="workers"))
        == host.EXIT_CODES["refused"]
    )
    assert [a for _, _, a, _ in world.launched] == [["--deal"], ["--deal", "--delivered", str(fresh)]]
    assert "the master refused round 1's deliveries" in out.getvalue() and "--drop-round 1" in out.getvalue()
    assert json.loads((session / launcher.DIR / "round-1.json").read_text())["not_taken"]["round_gone"] is False


def test_a_refusal_with_nothing_given_is_the_start_s_own(tmp_path, monkeypatch):
    world = World(monkeypatch, [REFUSED_FILE])
    assert (
        run_mod.launch(_config(tmp_path), console=Console(out=io.StringIO(), quiet=True), asked=Asked(split="workers"))
        == host.EXIT_CODES["refused"]
    )
    assert len(world.launched) == 1 and world.launched[0][2] == ["--deal"]

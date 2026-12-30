# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: Arbor run by a host that owns the node, the GPUs and the clock.

docs/component-mode.md is the design and its decisions;
arbor/component.py says what each piece answers in MB's sandbox findings. Every
test runs on "@host" fakes: nothing starts a GPU server, an agent or docker.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from arbor import component, driver, frameworks, secret_env

# The part that writes a KEEP's snapshot: a stand-in for a name it reads is set there, not on arbor.component.
from arbor.component_parts import keeps as snapshot_part
from arbor.cli.iterate import cmd_init
from arbor.execute import preflight
from arbor.execute.workspace import HOST
from arbor.frameworks.vllm import VLLM
from arbor.measure import armcheck
from arbor.pack import load_campaign, validate_campaign
from arbor.policy import claude_loop
from arbor.state import CampaignState, Policy, Recorded
from arbor.tests.fake_agent import FakeAgent

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="process groups and /proc")


@pytest.fixture(autouse=True)
def _quick_polls(monkeypatch):
    """The fakes here answer at once: the suite does not wait the 10 s between polls a real server and a real bench
    turn are given (claude_loop.WAIT_POLL_S, for the server's health; DONE_POLL_S, for a turn's output). A test that
    runs the driver in a process of its own still waits them."""
    monkeypatch.setattr(claude_loop.server, "WAIT_POLL_S", 0.05)
    monkeypatch.setattr(claude_loop.bounds, "DONE_POLL_S", 0.05)


SERVE_PACK = {
    "name": "serve-pack",
    "description": "Serve a model.",
    "objective": {
        "kind": "maximize_perf",
        "metric": "tput",
        "direction": "max",
        "unit": "tok/s",
        "measurement": {"count": 1, "threshold_rel": 1.01, "noise_band_pct": 1.0},
    },
    "validator": {
        "bench": "validator/bench.sh",
        "correctness": "validator/correctness.sh",
        "protected": ["validator/"],
    },
    "workload": {"kind": "serving"},
    "constraints": ["Keep it served."],
}

BLOCK = {"host": "mb-test", "seconds": 36000}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _edit(ws: Path, *also: str):
    """The stub agent's turn (fake_agent.FakeAgent's answer): it edits serve.py, writes ``also``, and says so."""

    def turn(prompt, **kw):
        (ws / "serve.py").write_text("x = 2\n")
        for name in also:
            (ws / name).write_text("y = 1\n")
        return "DONE: x is 2\nCLASS: B"

    return turn


def _pack_and_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    """The serving pack in a checkout under ``tmp_path`` and a host workspace at its template commit:
    (root, pack, ws)."""
    root = tmp_path / "arbor"
    pack = root / "packs" / "serve-pack"
    (pack / "knowledge").mkdir(parents=True)
    (pack / "validator").mkdir()
    (pack / "pack.yaml").write_text(yaml.dump(SERVE_PACK))
    (pack / "knowledge" / "how.md").write_text("# How\n")
    (pack / "validator" / "bench.sh").write_text("exit 1\n")
    (pack / "validator" / "correctness.sh").write_text("exit 1\n")
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "serve.py").write_text("x = 1\n")
    _git(ws, "init", "-q")
    _git(ws, "config", "user.email", "t@t")
    _git(ws, "config", "user.name", "t")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "template")
    return root, pack, ws


def _world(tmp_path: Path, **overrides) -> tuple[Path, Path, Path, Path]:
    """A serving pack, a host workspace and a component-mode config: (config, root, session, ws).

    ``overrides`` replace config keys; a value of None removes the key.
    """
    root, pack, ws = _pack_and_workspace(tmp_path)
    config = {
        "pack": "serve-pack",
        "identity": "serve:test",
        "goal": "serve",
        "framework": "vllm",
        "docker_container": HOST,
        "workspace_root": str(ws),
        "model_path": "/m",
        "model_name": "m",
        "port": 8006,
        "server_env": {"VLLM_X": "1"},
        "server_flags": "--a 1",
        "bench_script": str(pack / "validator" / "bench.sh"),
        "correctness_script": str(pack / "validator" / "correctness.sh"),
        "session_root": str(tmp_path / "sessions" / "serve"),
        "mode": "component",
        "component": dict(BLOCK),
    }
    for k, v in overrides.items():
        if v is None:
            config.pop(k, None)
        else:
            config[k] = v
    cfg = root / "configs" / "serve.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps(config))
    return cfg, root, Path(config["session_root"]), ws


# ── the switch ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "config,mode,comp",
    [
        ({}, "standalone", False),
        ({"mode": None}, "standalone", False),
        ({"mode": ""}, "standalone", False),
        ({"mode": "standalone"}, "standalone", False),
        ({"mode": "component"}, "component", True),
        ({"mode": " Component "}, "component", True),
        ({"mode": "hosted"}, "hosted", False),  # unknown: never component, and refused below
    ],
)
def test_the_mode_a_config_names(config, mode, comp):
    assert component.mode_of(config) == mode
    assert component.is_component(config) is comp


GOOD = {
    "mode": "component",
    "docker_container": HOST,
    "component": {
        "host": "mb",
        "deadline": "2026-10-29T03:20:00Z",
        "seconds": 25200,
        "notes": "/n.md",
        "bench_command": "b {port} {out}",
        "outbox": "keeps",
        "phase_minutes": {"agent": 30, "critic": 5},
    },
}


@pytest.mark.parametrize(
    "config,error",
    [
        (GOOD, None),
        ({"mode": "standalone", "component": "ignored"}, None),  # standalone reads no block
        ({"mode": "hosted"}, "unknown mode 'hosted'"),
        ({"mode": "component", "component": []}, '"component" must be an object'),
        ({"mode": "component", "component": {"deadine": "x"}}, "component.deadine is not a component-mode key"),
        ({"mode": "component", "component": {"host": 7}}, "component.host must be a string"),
        ({"mode": "component", "component": {"deadline": "2026-10-29T03:20:00"}}, "has no timezone"),
        ({"mode": "component", "component": {"deadline": "tomorrow"}}, "neither epoch seconds nor ISO 8601"),
        ({"mode": "component", "component": {"seconds": -1}}, "component.seconds must be a positive number"),
        ({"mode": "component", "component": {"seconds": True}}, "component.seconds must be a positive number"),
        ({"mode": "component", "component": {"phase_minutes": {"lunch": 5}}}, "phase_minutes.lunch is not a phase"),
        (
            {"mode": "component", "component": {"phase_minutes": {"agent": -2}}},
            "phase_minutes.agent must be a positive",
        ),
        ({"mode": "component", "component": {"phase_minutes": {"bench": -1}}}, None),  # -1: no cap
    ],
)
def test_config_errors(config, error):
    errors = component.config_errors(config)
    if error is None:
        assert errors == []
    else:
        assert any(error in e for e in errors), errors


@pytest.mark.parametrize(
    "value,epoch",
    [
        ("2026-10-29T03:20:00Z", 1793244000.0),
        ("2026-10-29T05:20:00+02:00", 1793244000.0),
        (1793244000, 1793244000.0),
        ("1793244000.5", 1793244000.5),
    ],
)
def test_a_deadline_is_iso_8601_with_a_timezone_or_epoch_seconds(value, epoch):
    assert component.parse_deadline(value) == epoch


def test_load_and_validate_campaign_carry_the_mode(tmp_path):
    cfg, root, _, _ = _world(tmp_path)
    c = load_campaign(cfg, root)
    assert c.mode == "component" and validate_campaign(c) == []
    c.config["mode"] = "hosted"
    assert "unknown mode 'hosted' (one of standalone, component)" in validate_campaign(c)


def test_an_editable_packages_sources_that_are_not_a_list_of_patterns_refuse_the_start(tmp_path):
    """Read letter by letter, a string's `*` would name every file of the package, and every change to it would be
    refused as never built (arbor/execute/builds.py)."""
    cfg, root, _, _ = _world(tmp_path)
    c = load_campaign(cfg, root)
    c.config["editable_packages"] = [{"name": "aiter", "path": "/ws/aiter", "sources": ["csrc/*"]}]
    assert validate_campaign(c) == []
    c.config["editable_packages"] = [{"name": "aiter", "path": "/ws/aiter", "sources": "csrc/*"}]
    found = validate_campaign(c)
    assert len(found) == 1 and found[0].startswith("editable_packages: aiter: `sources` is a list of path patterns")
    c.config["editable_packages"] = [{"name": "aiter", "path": "/ws/aiter"}]
    assert validate_campaign(c) == [], "a package without the key is fine"


def test_an_editable_packages_built_into_names_another_editable_package_or_refuses_the_start(tmp_path):
    """A wheel's sources in one package and its libraries in another: the source package names the other one. A
    name that is no editable package's would leave the libraries unwatched without a word."""
    cfg, root, _, _ = _world(tmp_path)
    c = load_campaign(cfg, root)
    lib = {"name": "aiter", "path": "/ws/aiter"}
    c.config["editable_packages"] = [
        lib,
        {"name": "aiter_meta", "path": "/ws/aiter_meta", "sources": ["csrc/*"], "built_into": "aiter"},
    ]
    assert validate_campaign(c) == []
    c.config["editable_packages"][1]["built_into"] = "/ws/aiter/"
    assert validate_campaign(c) == [], "by path too"
    for wrong in ("aiter_meta", "torch", ["aiter"]):
        c.config["editable_packages"][1]["built_into"] = wrong
        found = validate_campaign(c)
        assert len(found) == 1 and found[0].startswith(
            "editable_packages: aiter_meta: `built_into` names another editable package"
        ), (wrong, found)


@pytest.mark.parametrize("mode", ["component", None])
def test_init_records_the_mode_in_session_json(tmp_path, mode):
    cfg, _, session, _ = _world(tmp_path, mode=mode)
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0
    assert json.loads((session / "session.json").read_text())["mode"] == (mode or "standalone")


# ── the refusals: exit 2, before anything else touches the session ───────────


def _refused(tmp_path, capsys, monkeypatch, env=None, **overrides) -> tuple[str, Path]:
    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    cfg, _, session, _ = _world(tmp_path, **overrides)
    assert driver.main(["--config", str(cfg), "--cooldown", "0"]) == component.EXIT_REFUSED
    return capsys.readouterr().err, session


def _only_the_refusal(session: Path) -> list[str]:
    """A refused component run writes its reasons for the host, and nothing else: refused.json and, under a host, the
    same record by the name hosts read before arbor.host 2.3."""
    assert sorted(p.name for p in session.iterdir()) == [component.REFUSED_FILE, component.REFUSED_RECORD]
    rec = json.loads((session / component.REFUSED_RECORD).read_text())
    assert json.loads((session / component.REFUSED_FILE).read_text()) == rec
    assert set(rec) == {"schema", "reasons", "ts", "arbor"} and rec["ts"].endswith("Z")
    from arbor import interface

    assert interface.check_record("refused", rec) == []
    return rec["reasons"]


def test_no_deadline_is_refused(tmp_path, capsys, monkeypatch):
    err, session = _refused(tmp_path, capsys, monkeypatch, component={"host": "mb"})
    assert "refusing to start: component mode needs a deadline" in err
    assert any("needs a deadline" in r for r in _only_the_refusal(session))


@pytest.mark.parametrize("container,said", [(None, "None"), ("", "''"), ("  ", "'  '"), (7, "7")])
def test_no_container_is_refused(tmp_path, capsys, monkeypatch, container, said):
    err, session = _refused(tmp_path, capsys, monkeypatch, docker_container=container)
    assert f'component mode needs a docker_container (it is {said}): "@host", where Arbor serves' in err
    _only_the_refusal(session)


def test_a_named_container_is_not_refused_and_is_where_the_server_runs(tmp_path):
    """``arbor.host`` 2.33: a host's run may serve in a container. Who drives the run and where the server runs are
    two questions, and each call asks its own."""
    cfg, _, session, _ = _world(tmp_path, docker_container="arbor-c")
    config = json.loads(cfg.read_text())
    assert component.refusals(config, env={}, session_dir=session) == []
    assert component.is_component(config) and not component.server_on_host(config)
    on_host = {**config, "docker_container": HOST}
    assert component.is_component(on_host) and component.server_on_host(on_host)
    standalone = {**config, "mode": "standalone"}
    assert not component.is_component(standalone) and not component.server_on_host(standalone)


def test_the_hosts_bench_command_is_refused_with_a_named_container(tmp_path, capsys, monkeypatch):
    block = {**BLOCK, "bench_command": "bash /host/bench.sh --port {port} --out {out}"}
    err, session = _refused(tmp_path, capsys, monkeypatch, docker_container="arbor-c", component=block)
    assert (
        "component.bench_command is refused with a named container (docker_container is 'arbor-c'): the "
        "host's command runs on this host"
    ) in err
    assert len(_only_the_refusal(session)) == 1
    cfg, _, _, _ = _world(tmp_path / "on-host", component=block)  # on "@host" it stands
    assert not [r for r in component.refusals(json.loads(cfg.read_text()), env={}) if "bench_command" in r]


def test_in_a_container_the_hosts_rules_name_it_and_drop_the_ones_about_this_host(tmp_path):
    cfg, _, session, ws = _world(tmp_path, docker_container="arbor-c")
    rules = claude_loop._component_rules(json.loads(cfg.read_text()))
    assert rules.startswith("## HARD CONSTRAINTS — Arbor runs inside mb-test\n")
    assert (
        "- The workspace, the server and the bench are in the container `arbor-c`: reach them with "
        "`docker exec arbor-c`. Never stop, remove or recreate it"
    ) in rules
    for gone in ("kill -TERM", "Never run `docker`", "ROCR_VISIBLE_DEVICES", "server.pid"):
        assert gone not in rules, gone
    assert "- Use only port 8006.\n" in rules and "Add to it, never replace it." in rules
    assert f"- Keep every file you write in the workspace (`{ws}`) or the session (`{session}`)" in rules
    assert rules.rstrip().endswith("the host merges the change.")


def test_rolling_chunks_are_refused(tmp_path, capsys, monkeypatch):
    err, session = _refused(tmp_path, capsys, monkeypatch, env={"ARBOR_ROLL": "1"})
    assert "ARBOR_ROLL=1 is refused in component mode" in err
    _only_the_refusal(session)


def test_no_session_root_is_refused(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    err, _ = _refused(tmp_path, capsys, monkeypatch, session_root="")
    assert "component mode needs a session_root" in err
    assert not (tmp_path / component.REFUSED_FILE).exists()  # "" is not ".": nothing written


@pytest.mark.parametrize(
    "override,reason",
    [
        ({"bench_script": None}, "config missing 'bench_script'"),
        ({"workspace_root": None}, "config missing 'workspace_root'"),
    ],
)
def test_a_campaign_that_does_not_validate_is_refused_in_component_mode(
    tmp_path, capsys, monkeypatch, override, reason
):
    err, session = _refused(tmp_path, capsys, monkeypatch, **override)
    assert f"refusing to start: {reason}" in err
    assert reason in _only_the_refusal(session)


def test_a_standalone_campaign_is_not_validated_at_start(tmp_path, capsys, monkeypatch):
    # Standalone keeps its old start: it gets past the refusals, to the session's init.
    cfg, _, _, _ = _world(tmp_path, mode=None, component=None, bench_script=None)
    monkeypatch.delenv("ARBOR_ROLL", raising=False)

    class PastTheRefusals(Exception):
        pass

    def init(_ns):
        raise PastTheRefusals

    monkeypatch.setattr("arbor.master.cmd_init", init)  # the setup moved to the master
    with pytest.raises(PastTheRefusals):
        driver.main(["--config", str(cfg), "--cooldown", "0"])


def test_a_standalone_campaign_is_warned_of_what_its_pack_s_check_finds(tmp_path, capsys, monkeypatch):
    # The pack's check answers a standalone start too (arbor/pack/schema.py): a directory Arbor does not know is a
    # warning in both modes. The config's keys are not checked standalone, so this config without a bench_script is
    # not warned of.
    cfg, root, _, _ = _world(tmp_path, mode=None, component=None, bench_script=None)
    (root / "packs" / "serve-pack" / "rogue_dir").mkdir()
    monkeypatch.delenv("ARBOR_ROLL", raising=False)

    class PastTheRefusals(Exception):
        pass

    def init(_ns):
        raise PastTheRefusals

    monkeypatch.setattr("arbor.master.cmd_init", init)
    with pytest.raises(PastTheRefusals):
        driver.main(["--config", str(cfg), "--cooldown", "0"])
    err = capsys.readouterr().err
    assert "WARNING: pack serve-pack: unrecognized directory: rogue_dir/" in err
    assert "bench_script" not in err


def test_a_standalone_start_on_a_pack_a_campaign_cannot_run_on_is_refused(tmp_path, capsys, monkeypatch):
    # It was a warning standalone, and the run failed later on the node; the finding's type decides now, not the mode.
    cfg, root, session, _ = _world(tmp_path, mode=None, component=None)
    manifest = root / "packs" / "serve-pack" / "pack.yaml"
    manifest.write_text(manifest.read_text().replace("maximize_perf", "guess"))
    assert "guess" in manifest.read_text()
    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    monkeypatch.setattr("arbor.master.cmd_init", lambda _ns: pytest.fail("a refused start initialized the session"))
    assert driver.main(["--config", str(cfg), "--cooldown", "0"]) == 2
    err = capsys.readouterr().err
    assert "refusing to start: unknown objective.kind: 'guess'" in err
    assert not (session / "session.json").exists()


@pytest.mark.parametrize(
    "breakage,reason",
    [
        ("json", "JSONDecodeError"),
        ("no-pack", "KeyError: 'pack'"),
        ("missing-pack", "FileNotFoundError"),
        ("broken-pack", "ParserError"),
    ],
)
def test_a_config_that_does_not_load_is_refused_not_crashed(tmp_path, capsys, monkeypatch, breakage, reason):
    cfg, root, session, _ = _world(tmp_path)
    config = json.loads(cfg.read_text())
    if breakage == "json":
        cfg.write_text(cfg.read_text()[:-5])
    elif breakage == "no-pack":
        config.pop("pack")
        cfg.write_text(json.dumps(config))
    elif breakage == "missing-pack":
        config["pack"] = "no-such-pack"
        cfg.write_text(json.dumps(config))
    else:
        (root / "packs" / "serve-pack" / "pack.yaml").write_text("name: [unclosed\n")
    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    assert driver.main(["--config", str(cfg), "--cooldown", "0"]) == component.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "does not load" in err and reason in err
    if breakage == "json":
        assert not session.exists()  # no session_root to write to
    else:
        assert reason in _only_the_refusal(session)[0]


def test_a_start_removes_a_stale_refusal(tmp_path):
    cfg, _, session, _ = _world(tmp_path)
    session.mkdir(parents=True)
    for name in component.END_RECORDS:
        (session / name).write_text('{"reasons": ["old"], "ts": "x"}')
    run = component.Run(json.loads(cfg.read_text()), session)
    run.exit_after = None
    run.start()
    try:
        assert not any((session / name).exists() for name in component.END_RECORDS)
    finally:
        run.close()


def test_an_unknown_mode_is_refused_whatever_else_the_config_says(tmp_path, capsys, monkeypatch):
    err, session = _refused(tmp_path, capsys, monkeypatch, mode="hosted")
    assert "refusing to start: unknown mode 'hosted'" in err
    # Not a host's config: its record only, refused.json (arbor.host 2.3), in the session it names.
    assert sorted(p.name for p in session.iterdir()) == [component.REFUSED_RECORD]


def test_every_reason_is_given(tmp_path, capsys, monkeypatch):
    err, _ = _refused(
        tmp_path,
        capsys,
        monkeypatch,
        env={"ARBOR_ROLL": "1"},
        docker_container="c",
        component={"bench_command": "bash b.sh {port} {out}"},
    )
    assert err.count("refusing to start:") == 3


@pytest.mark.parametrize("recorded,mode", [("standalone", "component"), ("component", None)])
def test_a_session_keeps_its_mode(tmp_path, capsys, monkeypatch, recorded, mode):
    cfg, _, session, _ = _world(tmp_path, mode=mode)
    session.mkdir(parents=True)
    (session / "session.json").write_text(json.dumps({"iteration": 4, "mode": recorded}))
    before = (session / "session.json").read_bytes()
    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    assert driver.main(["--config", str(cfg), "--cooldown", "0"]) == component.EXIT_REFUSED
    assert f"was started in {recorded} mode and this config is {mode or 'standalone'}" in capsys.readouterr().err
    assert (session / "session.json").read_bytes() == before
    # Each records why, in refused.json (arbor.host 2.3); a component config by its host's name too.
    assert sorted(p.name for p in session.iterdir()) == (
        [component.REFUSED_FILE, component.REFUSED_RECORD, "session.json"]
        if mode == "component"
        else [component.REFUSED_RECORD, "session.json"]
    )


def test_a_standalone_config_is_not_refused(tmp_path):
    cfg, _, session, _ = _world(tmp_path, mode=None, component=None, docker_container="c")
    c = load_campaign(cfg, cfg.parent.parent)
    assert component.refusals(c.config, {"ARBOR_ROLL": "1"}, session) == []


# ── the deadline: from the first launch, never restarted ──────────────────────


def test_seconds_run_from_the_first_launch_and_a_resume_keeps_the_clock(tmp_path):
    cfg = {"mode": "component", "component": {"host": "mb", "seconds": 3600}}
    first = component.resolve_deadline(cfg, tmp_path, now=1000.0)
    assert (first["first_start"], first["deadline_epoch"]) == (1000.0, 4600.0)
    again = component.resolve_deadline(cfg, tmp_path, now=4000.0)  # a resume
    assert (again["first_start"], again["deadline_epoch"]) == (1000.0, 4600.0)
    assert component.deadline_of(tmp_path) == 4600.0
    assert json.loads((tmp_path / component.STATE_FILE).read_text())["host"] == "mb"


def test_an_absolute_deadline_and_the_earlier_of_the_two(tmp_path):
    cfg = {"mode": "component", "component": {"deadline": "2026-10-29T03:20:00Z"}}
    assert component.resolve_deadline(cfg, tmp_path, now=1.0)["deadline_epoch"] == 1793244000.0
    cfg["component"]["seconds"] = 60
    rec = component.resolve_deadline(cfg, tmp_path, now=2.0)
    assert (rec["deadline_epoch"], rec["source"]) == (61.0, "first start + 60 s")


def test_without_component_json_the_clock_is_the_sessions_start_not_now(tmp_path):
    (tmp_path / "session.json").write_text(json.dumps({"start_epoch": 500.0}))
    cfg = {"mode": "component", "component": {"seconds": 100}}
    assert component.resolve_deadline(cfg, tmp_path, now=9000.0)["deadline_epoch"] == 600.0


# ── the iteration gate: the rolling handoff's estimate, against the deadline ──


def _walls(*minutes):
    return [
        {"iteration": i + 1, "decision": "REVERT", "ts": float(i), "wall_s": m * 60.0} for i, m in enumerate(minutes)
    ]


@pytest.mark.parametrize(
    "lessons,est_min",
    [
        ([], 60.0),  # nothing measured yet
        (_walls(2, 3), 15.0),  # the floor
        (_walls(40, 10, 20, 30), 30 * 1.15),  # q75 of 4 is the 3rd smallest
        (_walls(*([100] * 8 + [20] * 8)), 20 * 1.15),  # the last 8 only
        ([{"decision": "MAP_ROUND", "ts": 1.0}], 60.0),  # annotations carry no wall time
    ],
)
def test_the_estimate(lessons, est_min):
    assert component.estimate(lessons)[0] == pytest.approx(est_min * 60)


def test_the_estimate_is_from_iterations_of_the_next_one_s_kind():
    # A dossier's own iteration (144 minutes) and nothing else: the next ordinary iteration is a guess, not 165
    # minutes. Asked without a kind, the estimate is from every iteration, as it always was.
    dossier = {"wall_s": 144 * 60.0, "ts": 1.0, "chapter": "map"}
    before_the_field = {"wall_s": 119 * 60.0, "ts": 2.0, "change": "chapter map: benchmark:study done"}
    ordinary = [{"wall_s": 20 * 60.0, "ts": 3.0 + i, "change": "m-a \u2014 a flag"} for i in range(2)]
    assert component.chapter_row(dossier) and component.chapter_row(before_the_field)
    assert not component.chapter_row(ordinary[0])
    assert component.estimate([dossier], component.ITERATION_KIND) == (60 * 60.0, "default")
    assert component.estimate([dossier, before_the_field], component.ITERATION_KIND)[1] == "default"
    assert component.estimate([dossier, *ordinary], component.ITERATION_KIND)[0] == pytest.approx(20 * 1.15 * 60)
    assert component.estimate([dossier, *ordinary], component.CHAPTER_KIND)[0] == pytest.approx(144 * 1.15 * 60)
    assert component.estimate(ordinary, component.CHAPTER_KIND)[1] == "default"
    assert component.estimate([dossier, *ordinary])[0] == pytest.approx(144 * 1.15 * 60), "no kind: every iteration"


def test_after_a_two_hour_dossier_the_next_iteration_starts_under_a_host_s_deadline(tmp_path, monkeypatch, capsys):
    # The default path since the launcher: the time budget is the host's deadline, and `Run.may_start` decides.
    # One dossier iteration of two hours, a deadline two hours after it: by the dossier's length the next
    # iteration (138 minutes) would not fit and the run exited `deadline`, its map written and nothing started.
    from types import SimpleNamespace

    now = 100_000.0
    dossier = [{"iteration": 1, "wall_s": 120 * 60.0, "ts": now - 1, "chapter": "map", "decision": "PROBE"}]
    state = SimpleNamespace(lessons=dossier)
    run = component.Run(
        {
            "mode": "component",
            "component": {"host": "h", "deadline": "none"},
            "session_root": str(tmp_path),
            "docker_container": "@host",
        },
        tmp_path,
    )
    run.deadline, run.clock = now + 2 * 3600, lambda: now
    assert run.may_start(state) is False and run.reason == "deadline", "asked without a kind: as it was"
    assert run.may_start(state, component.ITERATION_KIND) is True and run.reason is None
    assert "est 60 min (default)" in capsys.readouterr().out
    assert run.may_start(state, component.CHAPTER_KIND) is False, "another dossier-long chapter would not fit"
    assert component.last_that_fits(dossier, now + 3 * 3600, now, component.ITERATION_KIND) is None
    assert component.last_that_fits(dossier, now + 100 * 60, now, component.ITERATION_KIND)["estimate_s"] == 3600

    # The kind is told from the map: a map that waits to start makes the next iteration an ordinary one.
    from arbor import chapters, directions, lifecycle

    monkeypatch.setattr(lifecycle, "chapter_of", lambda campaign, st=None: "map")
    monkeypatch.setattr(chapters, "turn_runs", lambda campaign, chapter, arbor_root: ["dossier:discover"])
    monkeypatch.setattr(directions, "load", lambda root: ({"phase": "bootstrap", "pending": {"directions": []}}, None))
    assert component.next_kind(object(), state, tmp_path, str(tmp_path)) == component.ITERATION_KIND
    monkeypatch.setattr(directions, "load", lambda root: ({"phase": "bootstrap", "pending": None}, None))
    assert component.next_kind(object(), state, tmp_path, str(tmp_path)) == component.CHAPTER_KIND


def test_a_guessed_estimate_refuses_no_start_where_the_campaign_owns_its_keeps(tmp_path, capsys):
    # After a dossier that leaves under an hour, nothing ordinary is measured and the estimate is the default
    # hour. The one process starts the first iteration on such a guess; under the launcher the run exited
    # `deadline` with its map written and nothing started.
    from types import SimpleNamespace

    now = 100_000.0
    dossier = [{"iteration": 1, "wall_s": 150 * 60.0, "ts": now - 1, "chapter": "map", "decision": "PROBE"}]
    state = SimpleNamespace(lessons=dossier)

    def run(keeps, left_min):
        r = component.Run(
            {
                "mode": "component",
                "component": {"host": "h", "deadline": "none", "keeps": keeps},
                "session_root": str(tmp_path),
                "docker_container": "@host",
            },
            tmp_path,
        )
        r.deadline, r.clock = now + left_min * 60, lambda: now
        return r

    own = run("campaign", 40)
    assert own.may_start(state, component.ITERATION_KIND) is True and own.reason is None
    assert "the estimate is a guess" in capsys.readouterr().out
    host = run("host", 40)
    assert host.may_start(state, component.ITERATION_KIND) is False and host.reason == "deadline", "the hour must fit"
    assert run("campaign", 2).may_start(state, component.ITERATION_KIND) is False, "inside the margin: no time left"
    # A measured estimate is no guess: it refuses as before, whoever owns the KEEPs.
    measured = SimpleNamespace(lessons=[*dossier, {"iteration": 2, "wall_s": 50 * 60.0, "ts": now}])
    late = run("campaign", 40)
    assert late.may_start(measured, component.ITERATION_KIND) is False and late.reason == "deadline"
    assert run("campaign", 40).may_start(state, component.CHAPTER_KIND) is False, "a chapter's length is measured"
    # The hand-off time bounds it the same way.
    ok, reason, line = component.gate(
        tmp_path,
        dossier,
        None,
        now,
        start=component.NextStart(handoff=now + 40 * 60, kind=component.ITERATION_KIND, guess_starts=True),
    )
    assert ok and reason is None and "bounded by the hand-off time" in line
    assert component.gate(
        tmp_path, dossier, None, now, start=component.NextStart(handoff=now + 40 * 60, kind=component.ITERATION_KIND)
    )[:2] == (False, "handed_off")


def test_the_gate_starts_what_fits_and_names_why_it_stops(tmp_path):
    from arbor import directions as d

    now, lessons = 10_000.0, _walls(20)  # est 23 min
    fits = now + 23 * 60 + component.DEADLINE_MARGIN_S
    assert component.gate(tmp_path, lessons, fits, now)[:2] == (True, None)
    assert component.gate(tmp_path, lessons, fits - 1, now)[:2] == (False, "deadline")
    doc = d.new_doc()
    doc["directions"] = [{"id": "m-a", "status": "done"}, {"id": "m-b", "status": "killed"}]
    d.save(tmp_path, doc)
    assert component.gate(tmp_path, lessons, fits - 1, now)[:2] == (False, "map_exhausted")
    doc["directions"][1]["status"] = "open"
    d.save(tmp_path, doc)
    assert component.gate(tmp_path, lessons, fits - 1, now)[:2] == (False, "deadline")


# ── the driver: the gate, the exit record ─────────────────────────────────────


def _fake_iterations(monkeypatch, ran: list, wall_s: float | None = None):
    """run_iteration as a stub: it books a REVERT row for the iteration (with ``wall_s``)."""

    def fake(config_path, arbor_root, session_dir, iteration):
        p = Path(session_dir) / "session.json"
        s = CampaignState.load(p)
        s.iteration = iteration
        row = {"iteration": iteration, "decision": "REVERT", "change": "x", "ts": float(iteration)}
        if wall_s is not None:
            row["wall_s"] = wall_s
        s.lessons.append(row)
        s.save(p)
        ran.append(iteration)
        return {"decision": "REVERT", "change": "x", "metric": None}

    monkeypatch.setattr("arbor.driver.run_iteration", fake)
    # The root's bar (arbor/master/) is a measurement too: none with stub iterations, and no server is booted.
    monkeypatch.setattr("arbor.master._root_baseline", lambda *a, **k: None)


def _run(cfg, *args) -> int:
    return driver.main(["--config", str(cfg), "--cooldown", "0", *args])


def _exit(session: Path) -> dict:
    return json.loads((session / component.EXIT_FILE).read_text())


def test_a_run_that_ends_by_max_iterations_says_done(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path, time_budget_minutes=0.0001)  # not read: the deadline is the clock
    assert _run(cfg, "--max-iters", "2") == 0
    assert ran == [1, 2]
    rec = _exit(session)
    assert (rec["reason"], rec["iteration"], rec["keeps"], rec["map"]) == ("done", 2, 0, None)
    assert rec["deadline"] == component.iso(component.deadline_of(session))
    assert json.loads((session / "session.json").read_text())["mode"] == "component"


def test_no_iteration_starts_that_would_end_after_the_deadline(tmp_path, monkeypatch, capsys):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path, component={"host": "mb", "seconds": 1800})  # est 60 min
    assert _run(cfg, "--max-iters", "3") == 0
    assert ran == [] and _exit(session)["reason"] == "deadline"
    out = capsys.readouterr().out
    assert "next iteration est 60 min (default)" in out and "-- exiting (deadline)" in out
    assert '[arbor] component: exit {"reason": "deadline"' in out


def test_an_exhausted_map_with_no_time_for_its_update_round_says_so(tmp_path, monkeypatch):
    from arbor import directions as d

    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path, component={"host": "mb", "seconds": 1800})
    session.mkdir(parents=True)
    doc = d.new_doc()
    doc["directions"] = [{"id": "m-a", "status": "done"}]
    d.save(session, doc)
    assert _run(cfg, "--max-iters", "3") == 0
    rec = _exit(session)
    assert rec["reason"] == "map_exhausted" and rec["map"]["open"] == 0 and rec["map"]["closed"] == 1


def test_a_relaunch_does_not_restart_the_clock(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran, wall_s=600.0)  # each 10 min: est 15 min (the floor)
    cfg, _, session, _ = _world(tmp_path, component={"host": "mb", "seconds": 7200})
    assert _run(cfg, "--max-iters", "1") == 0 and ran == [1]
    first = json.loads((session / component.STATE_FILE).read_text())
    # 110 minutes later (the first start moved back by as much): 10 min left, 7 less the margin.
    first["first_start"] -= 6600
    (session / component.STATE_FILE).write_text(json.dumps(first))
    assert _run(cfg, "--max-iters", "3") == 0
    assert ran == [1] and _exit(session)["reason"] == "deadline"
    assert component.deadline_of(session) == pytest.approx(first["first_start"] + 7200)


def test_a_stop_file_is_done(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path)
    session.mkdir(parents=True)
    (session / "STOP").write_text("operator\n")
    assert _run(cfg) == 0 and ran == [] and _exit(session)["reason"] == "done"


def test_a_retraction_that_could_not_be_made_ends_the_run_naming_its_finding(tmp_path, monkeypatch):
    from arbor.records import retraction

    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path)
    session.mkdir(parents=True)
    retraction.write_conflict(
        session,
        {"iteration": 7, "keep": 4, "finding": "iter7-selection-invalid"},
        "git revert of iteration 7 does not apply",
    )

    assert _run(cfg) == 0 and ran == []
    rec = _exit(session)
    assert rec["reason"] == "retraction_conflict"
    assert rec["detail"].startswith("iter7-selection-invalid: KEEP 4 (iteration 7) could not be retracted")


def test_a_session_from_before_modes_records_the_mode_that_resumes_it(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path)
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0
    raw = json.loads((session / "session.json").read_text())
    del raw["mode"]
    (session / "session.json").write_text(json.dumps(raw))
    assert _run(cfg, "--max-iters", "1") == 0
    assert json.loads((session / "session.json").read_text())["mode"] == "component"


def test_standalone_writes_no_component_files(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path, mode=None, component=None)
    assert _run(cfg, "--max-iters", "1") == 0 and ran == [1]
    assert not any((session / f).exists() for f in (component.STATE_FILE, component.EXIT_FILE))


# ── the target and round ends: off, the host gates and merges ─────────────────


def test_the_round_end_hook_is_off_whatever_the_env_and_the_config_say(tmp_path, monkeypatch):
    from arbor.launcher import rounds
    from arbor.tests.test_directions import _campaign

    monkeypatch.setenv(rounds.ENV_HOOK, "echo ab")
    c = _campaign(tmp_path)
    c.config["round_ab"] = {"command": "echo cfg"}
    assert rounds.hook(c) == "echo ab"
    c.config["mode"] = "component"
    assert rounds.hook(c) is None


def test_an_explored_map_goes_straight_to_its_update_round(tmp_path, monkeypatch):
    from arbor import directions as d
    from arbor.launcher import rounds
    from arbor.tests.test_directions import _campaign, _state
    from arbor.tests.test_rounds import _close_all, _mapped

    monkeypatch.delenv(rounds.ENV_HOOK, raising=False)
    c, s = _campaign(tmp_path), _state(0)
    c.config.update(mode="component", round_ab={"command": "true"})
    _mapped(tmp_path, c, s)
    _close_all(tmp_path, c, s, 3)
    assert d.advance(c, s, tmp_path) is None
    assert d.load(tmp_path)[0]["phase"] == "updating" and rounds.pending(tmp_path) is None


def test_a_reached_target_and_a_pending_round_end_are_not_read(tmp_path, monkeypatch, capsys):
    from arbor.launcher import rounds

    ran: list = []
    _fake_iterations(monkeypatch, ran)
    monkeypatch.setenv(rounds.ENV_HOOK, "false")
    cfg, _, session, _ = _world(tmp_path, target=200.0, round_ab={"command": "false"})
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0
    s = CampaignState.load(session / "session.json")
    s.best_metric, s.baseline = 215.0, 150.0  # past the target
    rounds.request(session, s, "map", "left by hand")
    s.save(session / "session.json")
    pending = (session / rounds.FILE).read_text()
    assert _run(cfg, "--max-iters", "2") == 0
    assert ran == [1, 2] and _exit(session)["reason"] == "done"
    assert (session / rounds.FILE).read_text() == pending  # no A/B ran, nothing booked
    assert not (session / "STOP").exists() and not (session / rounds.STOP_FILE).exists()
    out = capsys.readouterr().out
    assert "[arbor] Target: 200.0 tok/s, not read in component mode: the host gates and merges" in out
    assert "the target, round ends and the round-end A/B are off" in out
    assert "Round ends:" not in out and "Target reached" not in out


# ── the serving path: the launch, the stop by PID file, no docker ─────────────

MASKED = {"VLLM_X": "1", "ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "1", "CUDA_VISIBLE_DEVICES": "2"}


def test_the_component_launch_drops_the_masks_and_runs_in_its_own_group(tmp_path):
    cfg = {
        "framework": "vllm",
        "model_path": "/m",
        "model_name": "m",
        "port": 8006,
        "mode": "component",
        "session_root": str(tmp_path / "s"),
    }
    s = tmp_path / "s" / "server"
    # On the host the command starts by dropping what holds a credential, when this environment has any.
    assert claude_loop._server_launch_cmd(cfg, "--a 1", MASKED) == secret_env.unset_words() + (
        f"setsid bash -c 'echo $$ > {s}/server.pid; exec env VLLM_X=1 vllm serve /m "
        f"--served-model-name m /m --host 0.0.0.0 --port 8006 --tensor-parallel-size 1 --a 1' "
        f"> {s}/server.log 2>&1 < /dev/null & echo $!"
    )
    # The same config, standalone: byte for byte what it always was, masks and all.
    del cfg["mode"]
    assert claude_loop._server_launch_cmd(cfg, "--a 1", MASKED) == (
        "nohup env CUDA_VISIBLE_DEVICES=2 HIP_VISIBLE_DEVICES=1 ROCR_VISIBLE_DEVICES=0 VLLM_X=1 "
        "vllm serve /m --served-model-name m /m --host 0.0.0.0 --port 8006 "
        "--tensor-parallel-size 1 --a 1 > /tmp/server.log 2>&1 & echo $!"
    )


def test_the_adapter_quotes_what_it_is_given():
    fw = frameworks.get("sglang")
    cmd = fw.launch_cmd(
        {"model_path": "/m", "model_name": "m"},
        {"Q": "a b"},
        "--x '{\"k\": 1}'",
        log_path="/s p/server.log",
        pid_file="/s p/server.pid",
    )
    assert cmd.startswith("setsid bash -c ") and cmd.endswith(" > '/s p/server.log' 2>&1 < /dev/null & echo $!")
    # What bash -c runs: the PID first, then the server itself, its quoting intact.
    import shlex

    inner = shlex.split(cmd)[3]
    assert inner == (
        "echo $$ > '/s p/server.pid'; exec env Q='a b' python3 -m sglang.launch_server "
        "--model-path /m --served-model-name m --host 0.0.0.0 --port 8888 --x '{\"k\": 1}'"
    )
    assert fw.launch_cmd({"model_path": "/m"}, {}, "", log_path="/l") == (
        "nohup python3 -m sglang.launch_server --model-path /m --served-model-name  "
        "--host 0.0.0.0 --port 8888  > /l 2>&1 & echo $!"
    )


class _FakeServer(VLLM):
    """vLLM's launch around a stand-in: a shell that waits on a child, so the group has two."""

    def serve_cmd(self, config, server_flags):
        return "sh -c 'sleep 300 & wait'"


def _launch(session: Path, env=None) -> tuple[Path, int]:
    """Start the fake server with the component-mode launch; (PID file, its PID)."""
    pid_file, log = component.server_paths(session)
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = _FakeServer().launch_cmd(
        {}, env if env is not None else {"VLLM_X": "1"}, "", log_path=str(log), pid_file=str(pid_file)
    )
    subprocess.run(["bash", "-c", cmd], check=True, capture_output=True, timeout=10)
    for _ in range(100):
        if pid_file.is_file() and pid_file.read_text().strip():
            return pid_file, int(pid_file.read_text())
        time.sleep(0.05)
    raise AssertionError("the fake server wrote no PID")


def _members(pgid: int) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        st = preflight._proc_stat(int(d.name)) if d.name.isdigit() else None
        if st and st[1] == pgid and st[0] not in ("Z", "X"):
            out.append(int(d.name))
    return out


@pytest.fixture
def decoy():
    """An unrelated process every old stop pattern matches: its command line says `vllm serve`."""
    p = subprocess.Popen(["bash", "-c", "exec -a 'vllm serve /models/the-hosts' sleep 300"])
    time.sleep(0.2)
    yield p
    p.kill()
    p.wait()


@linux
def test_the_stop_ends_our_group_and_leaves_a_server_the_old_sweep_would_have_hit(tmp_path, decoy):
    hits = subprocess.run(["pgrep", "-f", "vllm serve"], capture_output=True, text=True).stdout.split()
    assert str(decoy.pid) in hits  # what `pkill -f "vllm serve"` would signal
    pid_file, pid = _launch(tmp_path)
    # The launch's shell writes the PID before it execs the server, whose shell then forks its child: wait for the
    # child. Counted at once, the group had one member on a loaded node and this test failed.
    waited = time.monotonic()
    while len(_members(pid)) < 2 and time.monotonic() - waited < 10:
        time.sleep(0.01)
    assert os.getpgid(pid) == pid and len(_members(pid)) == 2  # the shell and its child
    assert preflight.stop_own_server(pid_file, timeout=20) == {"status": "stopped", "pgid": pid}
    assert _members(pid) == [] and not pid_file.exists()
    assert decoy.poll() is None  # the host's server runs on
    assert preflight.stop_own_server(pid_file) == {"status": "none"}


@linux
def test_a_stale_or_reused_pid_is_left_alone(tmp_path):
    pid_file, _ = component.server_paths(tmp_path)
    pid_file.parent.mkdir(parents=True)
    other = subprocess.Popen(["sleep", "300"], start_new_session=True)  # a group leader, not ours
    try:
        pid_file.write_text(f"{other.pid}\n")
        old = time.time() - 3600  # the file predates the process: reused
        os.utime(pid_file, (old, old))
        assert preflight.stop_own_server(pid_file, timeout=1) == {"status": "none"}
        assert other.poll() is None and not pid_file.exists()
        pid_file.write_text(f"{os.getpgrp()}\n")  # never our own group
        assert preflight.signal_own_server(pid_file) is None
        pid_file.write_text("1\n")
        assert preflight.signal_own_server(pid_file) is None
    finally:
        other.kill()
        other.wait()
    pid_file.write_text(f"{other.pid}\n")  # gone
    assert preflight.stop_own_server(pid_file) == {"status": "none"} and not pid_file.exists()


@linux
def test_a_server_that_ignores_sigterm_is_never_sigkilled(tmp_path, monkeypatch):
    pid_file, log = component.server_paths(tmp_path)
    pid_file.parent.mkdir(parents=True)
    import shlex

    inner = f"echo $$ > {pid_file}; trap '' TERM; exec sleep 300"
    subprocess.run(["bash", "-c", f"setsid bash -c {shlex.quote(inner)} > {log} 2>&1 < /dev/null &"], check=True)
    for _ in range(100):
        if pid_file.is_file() and pid_file.read_text().strip():
            break
        time.sleep(0.05)
    pid = int(pid_file.read_text())
    sent: list = []
    real = os.killpg
    monkeypatch.setattr(os, "killpg", lambda g, s: (sent.append(s), real(g, s))[1])
    try:
        assert preflight.stop_own_server(pid_file, timeout=1)["status"] == "running"
        assert sent == [signal.SIGTERM] and pid_file.exists()  # kept, so the next stop tries again
    finally:
        real(pid, signal.SIGKILL)


def test_the_stop_helper_is_mode_aware(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(preflight, "stop_server", lambda *a, **k: calls.append(("sweep", a, k)))
    monkeypatch.setattr(preflight, "stop_own_server", lambda p, **k: calls.append(("own", str(p))))
    cfg = {"mode": "component", "session_root": str(tmp_path)}
    claude_loop._stop_server(cfg, HOST, [0, 1], graceful_wait=15)
    claude_loop._stop_server({"session_root": str(tmp_path)}, "c", [0, 1], graceful_wait=15)
    # As a config gives them (arbor.ab once passed "0" through, and the A/Bs failed on it), or none.
    claude_loop._stop_server({}, "c", "0,1")
    claude_loop._stop_server({}, "c", None)
    assert calls == [
        ("own", str(tmp_path / "server" / "server.pid")),
        ("sweep", ("c",), {"gpu_ids": [0, 1], "graceful_wait": 15}),
        ("sweep", ("c",), {"gpu_ids": [0, 1]}),
        ("sweep", ("c",), {"gpu_ids": None}),
    ]


def test_armcheck_reads_the_server_by_its_pid_file_never_by_pattern(tmp_path):
    pid_file, log = component.server_paths(tmp_path)
    calls: list = []

    def run(argv):
        calls.append(argv)
        return 0, ("VLLM_X=1\0PATH=/bin\0" if argv[1].endswith("environ") else "vllm\0serve\0--a\0001\0")

    cfg = {"mode": "component", "docker_container": HOST, "framework": "vllm"}
    assert "no PID in" in armcheck.capture(cfg, tmp_path / "i1", runner=run, pid_file=pid_file)["error"]
    pid_file.parent.mkdir(parents=True)
    pid_file.write_text("4242\n")
    eff = armcheck.capture(cfg, tmp_path / "i2", runner=run, pid_file=pid_file, server_log=log)
    assert calls == [
        ["cat", "/proc/4242/environ"],
        ["cat", "/proc/4242/cmdline"],
        ["tail", "-c", str(armcheck.LOG_TAIL_BYTES), str(log)],
    ]
    assert (eff["pid"], eff["pid_file"], eff["env"]) == (4242, str(pid_file), {"VLLM_X": "1"})


def test_the_claim_leaves_out_the_masks_the_launch_drops(monkeypatch):
    from arbor.execute import bench

    monkeypatch.setattr(bench, "_live_env", lambda c: dict(MASKED))
    monkeypatch.setattr(bench, "_live_flags", lambda c: "")
    assert armcheck.expected({"mode": "component"})["env"] == {"VLLM_X": "1"}
    assert armcheck.expected({})["env"] == {"VLLM_X": "1", "HIP_VISIBLE_DEVICES": "1"}


def test_no_docker_reads_the_image_on_host(tmp_path, monkeypatch):
    from arbor.execute import packages
    from arbor.measure import scope

    real = subprocess.run

    def run(argv, *a, **k):
        assert "docker" not in argv, argv
        return real(argv, *a, **k)

    monkeypatch.setattr(subprocess, "run", run)
    cfg = {
        "mode": "component",
        "docker_container": HOST,
        "workspace_root": str(tmp_path),
        "editable_packages": [{"name": "aiter", "path": str(tmp_path / "aiter")}],
    }
    assert scope.image_of(cfg) is None
    assert packages.capture(HOST, cfg, tmp_path) == {}


@linux
def test_an_iteration_serves_on_the_host_without_docker(tmp_path, monkeypatch):
    """run_iteration in component mode, up to the gate: the server agent runs the launch
    it is given (a stand-in server), the bench agent reports; no docker anywhere, the
    masks never reach the server, and only our server is stopped, by its PID file."""
    for k in component.MASK_KEYS:
        monkeypatch.delenv(k, raising=False)
    cfg, root, session, ws = _world(
        tmp_path, gpu_ids="0,1", server_env={"VLLM_X": "1", "ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "1"}
    )
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0
    component.resolve_deadline(json.loads(cfg.read_text()), session)
    monkeypatch.setattr(VLLM, "serve_cmd", _FakeServer.serve_cmd)
    real_run = subprocess.run
    argvs: list = []

    def run(argv, *a, **k):
        argvs.append(argv)
        assert "docker" not in argv, argv
        return real_run(argv, *a, **k)

    monkeypatch.setattr(subprocess, "run", run)
    # VRAM is read only on the leased cards, before a start; never the host's other cards.
    vram_reads: list = []
    monkeypatch.setattr("arbor.execute.watch.gpu_vram_used", lambda ids: vram_reads.append(ids) or {})
    monkeypatch.setattr(preflight, "stop_server", lambda *a, **k: pytest.fail("pattern sweep"))
    stops: list = []
    real_stop = preflight.stop_own_server
    monkeypatch.setattr(preflight, "stop_own_server", lambda p, **k: stops.append(real_stop(p, **k)))
    monkeypatch.setattr(claude_loop.restarts, "_wait_healthy", lambda config, timeout=600: True)
    monkeypatch.setattr(claude_loop.serve, "_wait_healthy", lambda config, timeout=600: True)

    def server(prompt, **kw):
        real_run(
            ["bash", "-c", claude_loop._server_launch_cmd(json.loads(cfg.read_text()))],
            check=True,
            capture_output=True,
            timeout=10,
        )
        return "SERVER_READY"

    def bench(prompt, **kw):
        (session / "iter_1" / "bench_output.json").write_text(json.dumps({"tput": 1.0}))
        return "METRIC: 1.0"

    agent = FakeAgent(monkeypatch, agent=_edit(ws), server=server, bench=bench, default="DECISION: UPHOLD\nREASON: ok")
    pid_file, log = component.server_paths(session)
    try:
        claude_loop.run_iteration(str(cfg), str(root), str(session), 1)
        pid = int(pid_file.read_text())
        eff = json.loads((session / "iter_1" / "effective_config.json").read_text())
        assert eff["pid"] == pid and eff["env"] == {"VLLM_X": "1"}  # no mask reached it
        environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        assert not [e for e in environ if e.split(b"=")[0].decode() in component.MASK_KEYS]
        assert stops == [{"status": "none"}, {"status": "none"}]  # step 0, then before the launch
        assert vram_reads and all(ids == [0, 1] for ids in vram_reads), vram_reads
        # A host's worktree is outside the Arbor checkout: the turns that write may create files there.
        dirs = {label: asks.dirs for label, _prompt, asks in agent.calls}
        assert dirs["agent"] == dirs["server"] == dirs["bench"] == [str(session), str(ws)]
    finally:
        assert real_stop(pid_file, timeout=20)["status"] in ("stopped", "none")


# ── phase timeouts ────────────────────────────────────────────────────────────


async def _slow(seconds: float, result: str = "late"):
    import asyncio

    await asyncio.sleep(seconds)
    return result


def test_a_standalone_phase_has_no_timeout():
    assert component.phase_seconds({}, "agent") is None
    assert claude_loop._run_phase(_slow(0.2, "done"), "agent", {}) == "done"


def test_a_phase_ends_at_its_cap_or_the_deadline(tmp_path):
    cfg = {
        "mode": "component",
        "session_root": str(tmp_path),
        "component": {"seconds": 36000, "phase_minutes": {"bench": 0.001}},
    }
    assert component.phase_seconds(cfg, "agent") == 90 * 60  # no deadline recorded yet
    assert not component.deadline_bound(cfg, "agent")
    component.resolve_deadline(cfg, tmp_path, now=1000.0)  # deadline 37000
    assert component.phase_seconds(cfg, "critic", now=2000.0) == 15 * 60
    assert component.phase_seconds(cfg, "agent", now=36000.0) == 1000 - component.DEADLINE_MARGIN_S
    assert component.phase_seconds(cfg, "bench", now=2000.0) == pytest.approx(0.06)
    # Which of the two it is: a phase the deadline cuts is booked as a deliberate stop, one its own cap cuts is not.
    assert component.deadline_bound(cfg, "agent", now=36000.0) and not component.deadline_bound(
        cfg, "critic", now=2000.0
    )
    assert not component.deadline_bound({"session_root": str(tmp_path)}, "agent", now=36000.0), "never standalone"


def test_a_slow_turn_is_cut_off_and_one_past_the_deadline_never_starts(tmp_path):
    cfg = {
        "mode": "component",
        "session_root": str(tmp_path),
        "component": {"seconds": 36000, "phase_minutes": {"server": 0.002}},
    }
    t0 = time.monotonic()
    with pytest.raises(component.PhaseTimeout, match="server phase timed out after 0 s") as capped:
        claude_loop._run_phase(_slow(30), "server", cfg)
    assert time.monotonic() - t0 < 5 and not capped.value.by_deadline, "its own cap"
    component.resolve_deadline(cfg, tmp_path, now=time.time() - 36000)  # the deadline has passed
    coro = _slow(30)
    with pytest.raises(component.PhaseTimeout, match="agent phase not started: no time is left") as late:
        claude_loop._run_phase(coro, "agent", cfg)
    assert coro.cr_frame is None  # closed, never awaited
    assert late.value.by_deadline


def test_a_turn_the_deadline_cuts_says_so(tmp_path):
    cfg = {"mode": "component", "session_root": str(tmp_path), "component": {"seconds": 36000}}
    component.resolve_deadline(cfg, tmp_path, now=time.time() - 36000 + component.DEADLINE_MARGIN_S + 0.3)
    with pytest.raises(component.PhaseTimeout, match="agent phase cut by the deadline") as cut:
        claude_loop._run_phase(_slow(30), "agent", cfg)  # 0.3 s are left of a 90-minute cap
    assert cut.value.by_deadline


def test_the_agents_own_timeout_is_not_the_phases(tmp_path):
    cfg = {"mode": "component", "session_root": str(tmp_path), "component": {"seconds": 36000}}

    async def own():
        raise TimeoutError("the gateway timed out")

    with pytest.raises(TimeoutError, match="the gateway"):
        claude_loop._run_phase(own(), "agent", cfg)


def _component_iteration(tmp_path, monkeypatch, slow: str, **phase_minutes):
    """run_iteration in component mode with stub agents; the ``slow`` one sleeps 30 s."""
    cfg, root, session, ws = _world(
        tmp_path, component={"host": "mb", "seconds": 36000, "phase_minutes": phase_minutes}
    )
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0
    component.resolve_deadline(json.loads(cfg.read_text()), session)
    stops: list = []
    monkeypatch.setattr(preflight, "stop_own_server", lambda p, **k: stops.append(str(p)) or {"status": "none"})
    monkeypatch.setattr(claude_loop.restarts, "_wait_healthy", lambda config, timeout=600: True)
    monkeypatch.setattr(claude_loop.serve, "_wait_healthy", lambda config, timeout=600: True)
    monkeypatch.setattr(claude_loop.checks, "_arm_check", lambda *a, **k: None)
    monkeypatch.setattr(claude_loop.restarts, "_arm_check", lambda *a, **k: None)
    monkeypatch.setattr(claude_loop.serve, "_arm_check", lambda *a, **k: None)

    answers = {
        "agent": _edit(ws, "half_done.py"),
        "server": "SERVER_READY",
        "bench": "METRIC: 1.0",
        "critic": "DECISION: REVERT\nREASON: no",
    }
    quick = answers.get(slow)

    async def late(prompt, **kw):
        said = quick(prompt, **kw) if callable(quick) else quick  # its edits land before its time runs out
        await _slow(30)
        return said

    FakeAgent(monkeypatch, **{**answers, **({slow: late} if slow in answers else {})})  # "nobody": none is slow
    r = claude_loop.run_iteration(str(cfg), str(root), str(session), 1)
    return r, CampaignState.load(session / "session.json"), stops, ws


@pytest.mark.parametrize("from_agent", [False, True])
def test_a_bench_with_no_file_is_not_measured_unless_the_config_takes_the_agents_number(
    tmp_path, monkeypatch, from_agent
):
    """The pack's bench writes bench_output.json. Without it, the agent's METRIC would skip every
    check the file carries (the pack's failure guard, duration_seconds), so it is not booked, and
    the reason names the mount. A config that takes the agent's number books it, marked."""
    cfg, root, session, ws = _world(tmp_path, component={"host": "mb", "seconds": 36000})
    doc = json.loads(cfg.read_text())
    doc["bench_metric_from_agent"] = from_agent
    cfg.write_text(json.dumps(doc))
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0
    component.resolve_deadline(json.loads(cfg.read_text()), session)
    monkeypatch.setattr(preflight, "stop_own_server", lambda p, **k: {"status": "none"})
    monkeypatch.setattr(claude_loop.restarts, "_wait_healthy", lambda config, timeout=600: True)
    monkeypatch.setattr(claude_loop.serve, "_wait_healthy", lambda config, timeout=600: True)
    monkeypatch.setattr(claude_loop.checks, "_arm_check", lambda *a, **k: None)
    monkeypatch.setattr(claude_loop.restarts, "_arm_check", lambda *a, **k: None)
    monkeypatch.setattr(claude_loop.serve, "_arm_check", lambda *a, **k: None)
    monkeypatch.setattr("arbor.execute.bench.run_correctness", lambda *a, **k: {"passed": True, "score": 1.0})

    FakeAgent(
        monkeypatch, agent=_edit(ws), server="SERVER_READY", bench="METRIC: 1.0", default="DECISION: UPHOLD\nREASON: ok"
    )
    r = claude_loop.run_iteration(str(cfg), str(root), str(session), 1)
    if from_agent:
        assert r["decision"] != "INVALID", r
    else:
        assert r["decision"] == "INVALID", r
        assert "no bench_output.json" in r["reason"] and "not booked" in r["reason"], r


@pytest.mark.parametrize("slow", ["server", "bench"])
def test_a_server_or_bench_phase_that_times_out_is_not_measured(tmp_path, monkeypatch, slow):
    r, state, stops, ws = _component_iteration(tmp_path, monkeypatch, slow, **{slow: 0.002})
    assert r["decision"] == "INVALID" and f"{slow} phase timed out" in r["reason"]
    row = state.lessons[-1]
    assert (row["iteration"], row["decision"], state.invalid_streak) == (1, "INVALID", 1)
    assert f"{slow} phase timed out" in row["reason"]
    assert (ws / "serve.py").read_text() == "x = 2\n"  # the candidate stays committed


def test_an_agent_turn_that_times_out_leaves_nothing_half_done(tmp_path, monkeypatch):
    r, state, _, ws = _component_iteration(tmp_path, monkeypatch, "agent", agent=0.002)
    assert r["decision"] == "INVALID" and "agent phase timed out" in r["reason"]
    assert (ws / "serve.py").read_text() == "x = 1\n" and not (ws / "half_done.py").exists()


def test_a_critic_that_times_out_leaves_the_gates_verdict_when_the_host_says_it_is_advisory(
    tmp_path, monkeypatch, capsys
):
    """A host that gates every KEEP again says ``"critic": "advisory"``: its phase cap then does not cost a KEEP the
    gate measured. As a critic that crashed does there: the critic may only downgrade."""
    from types import SimpleNamespace
    from arbor.tests.test_armcheck import OBJ

    ws = tmp_path / "ws"
    ws.mkdir()
    _git(ws, "init", "-q")
    _git(ws, "config", "user.email", "t@t")
    _git(ws, "config", "user.name", "t")
    for i in (1, 2):
        (ws / "f.txt").write_text(f"{i}\n")
        _git(ws, "add", "-A")
        _git(ws, "commit", "-q", "-m", f"c{i}")

    async def slow_critic(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        return await _slow(30, "DECISION: REVERT\nREASON: too late")

    monkeypatch.setattr(claude_loop.ruling, "_run_claude", slow_critic)
    cfg = {
        "mode": "component",
        "session_root": str(tmp_path / "s"),
        "component": {"seconds": 36000, "phase_minutes": {"critic": 0.002}, "critic": "advisory"},
    }
    campaign = SimpleNamespace(
        pack=SimpleNamespace(objective=OBJ, constraints=[], pack_dir=tmp_path), session_root=tmp_path / "s", config=cfg
    )
    (tmp_path / "i1").mkdir()
    at = claude_loop._Pass(CampaignState(metric_name="tput", best_metric=100.0), campaign.config, HOST, tmp_path, 1)
    r = claude_loop._finalize_iteration(
        turn=claude_loop._Turn(campaign, at, str(tmp_path), None),
        proposed=claude_loop._Proposed("c", "B"),
        work=claude_loop._Work(str(ws), tmp_path / "i1", "DONE: c"),
        measured=claude_loop._Measured(bench_output={"status": "ok", "tput": 110.0}, correctness={"passed": True}),
    )
    assert r["decision"] == "KEEP"
    assert "Critic: UPHOLD — critic unavailable (critic phase timed out after 0 s" in capsys.readouterr().err


# ── SIGTERM ───────────────────────────────────────────────────────────────────


def test_the_sigterm_handler_records_the_exit_and_books_the_iteration(tmp_path):
    cfg, _, session, _ = _world(tmp_path)
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0
    before = signal.getsignal(signal.SIGTERM)
    run = component.Run(json.loads(cfg.read_text()), session)
    run.exit_after = None  # no os._exit inside the test process
    run.start()
    try:
        run.begin(1, time.time() - 5)
        with pytest.raises(component.Terminated):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)  # interrupted at once
        assert json.loads((session / component.EXIT_FILE).read_text())["reason"] == "sigterm"
        assert run.terminated() == 0
    finally:
        run.close()
    assert signal.getsignal(signal.SIGTERM) is before
    row = CampaignState.load(session / "session.json").lessons[-1]
    assert (row["iteration"], row["decision"]) == (1, "INVALID") and "SIGTERM" in row["reason"]
    assert row["wall_s"] >= 5
    rec = json.loads((session / component.EXIT_FILE).read_text())
    assert (rec["reason"], rec["iteration"], rec["detail"]) == ("sigterm", 1, "our server: none")
    assert json.loads((session / component.HEARTBEAT_FILE).read_text())["reason"] == "sigterm"


def test_after_sigterm_the_watchdog_outlives_close_and_a_crash_puts_the_handler_back(tmp_path):
    cfg, _, session, _ = _world(tmp_path)
    before = signal.getsignal(signal.SIGTERM)
    run = component.Run(json.loads(cfg.read_text()), session)
    run.exit_after = 600  # cancelled below, long before it fires
    run.start()
    try:
        with pytest.raises(component.Terminated):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
        assert run.terminated() == 0
        assert run._watchdog.is_alive()  # the exit itself may still hang
    finally:
        run._watchdog.cancel()
        run.close()
    crash = component.Run(json.loads(cfg.read_text()), tmp_path / "s2")
    crash.start()
    assert signal.getsignal(signal.SIGTERM) == crash._on_sigterm
    crash.abort()
    assert signal.getsignal(signal.SIGTERM) is before and component._heartbeat is None


DRIVER = """
import sys, time
from pathlib import Path
from arbor import driver
from arbor.tests.test_component_mode import _launch

def fake(config_path, arbor_root, session_dir, iteration):
    _launch(Path(session_dir))
    Path(session_dir, "READY").write_text("1")
    time.sleep(300)

driver.run_iteration = fake
sys.exit(driver.main(["--config", sys.argv[1], "--cooldown", "0"]))
"""


@linux
def test_sigterm_stops_our_server_and_exits_0_within_the_hosts_grace(tmp_path):
    cfg, _, session, _ = _world(tmp_path)
    repo = Path(__file__).resolve().parents[2]
    env = {k: v for k, v in os.environ.items() if k != "ARBOR_ROLL"}
    env["PYTHONPATH"] = str(repo)
    out = open(tmp_path / "driver.out", "w")
    p = subprocess.Popen(
        [sys.executable, "-c", DRIVER, str(cfg)], env=env, stdout=out, stderr=subprocess.STDOUT, cwd=tmp_path
    )
    pid = None
    try:
        for _ in range(300):
            if (session / "READY").exists() or p.poll() is not None:
                break
            time.sleep(0.1)
        assert (session / "READY").exists(), (tmp_path / "driver.out").read_text()
        pid = int(component.server_paths(session)[0].read_text())
        assert json.loads((session / component.HEARTBEAT_FILE).read_text())["phase"] == "iteration"
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=30) == 0, (tmp_path / "driver.out").read_text()
        assert time.monotonic() - t0 < 25
    finally:
        if p.poll() is None:
            p.kill()
        out.close()
    log = (tmp_path / "driver.out").read_text()
    assert _members(pid) == [] and not component.server_paths(session)[0].exists()
    rec = json.loads((session / component.EXIT_FILE).read_text())
    assert (rec["reason"], rec["iteration"], rec["detail"]) == ("sigterm", 1, "our server: stopped"), log
    row = CampaignState.load(session / "session.json").lessons[-1]
    assert (row["iteration"], row["decision"]) == (1, "INVALID")
    assert json.loads((session / component.HEARTBEAT_FILE).read_text())["phase"] == "exit"
    assert "SIGTERM from the host" in log and '[arbor] component: exit {"reason": "sigterm"' in log


# ── the heartbeat ─────────────────────────────────────────────────────────────


def test_the_heartbeat_beats_and_marks_each_phase(tmp_path):
    hb = component.Heartbeat(tmp_path, interval=0.05).start()
    component._heartbeat = hb
    try:
        first = json.loads((tmp_path / component.HEARTBEAT_FILE).read_text())
        assert (first["phase"], first["iteration"], first["pid"]) == ("start", None, os.getpid())
        component.phase("agent", iteration=3)
        now = json.loads((tmp_path / component.HEARTBEAT_FILE).read_text())
        assert (now["phase"], now["iteration"]) == ("agent", 3)
        # It beats: the thread writes the record again every interval. Counted here, and not read off the record's
        # `epoch`: that is the wall clock's, and where the clock steps back (WSL2) a later beat can say an earlier
        # time, which failed this test once in a full run.
        beats, write = [], hb.write
        hb.write = lambda: (beats.append(time.monotonic()), write())[1]
        end = time.monotonic() + 5
        while len(beats) < 2 and time.monotonic() < end:
            time.sleep(0.02)
        assert len(beats) >= 2 and beats[1] - beats[0] >= 0.04, "two beats, an interval apart"
        assert json.loads((tmp_path / component.HEARTBEAT_FILE).read_text())["phase"] == "agent"
    finally:
        hb.stop()
        component._heartbeat = None
    component.phase("ignored")  # no heartbeat running: a no-op
    assert json.loads((tmp_path / component.HEARTBEAT_FILE).read_text())["phase"] == "agent"


def test_a_run_leaves_its_heartbeat_at_the_exit(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path)
    before = signal.getsignal(signal.SIGTERM)
    assert _run(cfg, "--max-iters", "1") == 0
    hb = json.loads((session / component.HEARTBEAT_FILE).read_text())
    assert (hb["phase"], hb["reason"], hb["iteration"]) == ("exit", "done", 1)
    assert component._heartbeat is None and signal.getsignal(signal.SIGTERM) is before


# ── the prompts: stop by the PID file, no docker, no masks, the port, the files ─


def _prompts(tmp_path, monkeypatch, **overrides) -> tuple[dict, Path]:
    """Every agent's prompt in one iteration with stub agents (served, benched)."""
    cfg, root, session, ws = _world(tmp_path, **overrides)
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0
    agent = FakeAgent(
        monkeypatch, agent=_edit(ws), server="SERVER_READY", bench="METRIC: 1.0", default="DECISION: UPHOLD"
    )
    monkeypatch.setattr(claude_loop.bounds, "DONE_POLL_S", 0.01)  # the bench turn's poll for its output
    monkeypatch.setattr(claude_loop.restarts, "_wait_healthy", lambda config, timeout=600: True)
    monkeypatch.setattr(claude_loop.serve, "_wait_healthy", lambda config, timeout=600: True)
    monkeypatch.setattr(claude_loop.checks, "_arm_check", lambda *a, **k: None)
    monkeypatch.setattr(claude_loop.restarts, "_arm_check", lambda *a, **k: None)
    monkeypatch.setattr(claude_loop.serve, "_arm_check", lambda *a, **k: None)
    monkeypatch.setattr(preflight, "stop_server", lambda *a, **k: None)
    monkeypatch.setattr(preflight, "stop_own_server", lambda *a, **k: {"status": "none"})
    claude_loop.run_iteration(str(cfg), str(root), str(session), 1)
    return {label: prompt for label, prompt, _kw in agent.calls}, session


RULES = [
    "## HARD CONSTRAINTS — Arbor runs inside mb-test\n",
    "- Stop the server only with `kill -TERM -- -$(cat {pid})`",
    "Never `pkill`, `killall` or `pgrep` by pattern, and never `kill -9`",
    "- Never run `docker`: there is no container.",
    "- Never set `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES`",
    "- Use only port 8006.\n",
    "- Keep every file you write in the workspace (`{ws}`) or the session (`{session}`)",
]


def _rules(prompt: str, session: Path) -> list[str]:
    pid = session / "server" / "server.pid"
    return [
        r for r in RULES if r.format(pid=pid, ws=session.parent.parent / "workspace", session=session) not in prompt
    ]


def test_every_agent_gets_the_hosts_rules_and_no_docker(tmp_path, monkeypatch):
    prompts, session = _prompts(
        tmp_path, monkeypatch, bench_repeats=2, server_env={"VLLM_X": "1", "ROCR_VISIBLE_DEVICES": "0"}
    )
    assert sorted(prompts) == ["agent", "bench", "server"]
    for label in ("agent", "server", "bench"):
        assert _rules(prompts[label], session) == [], label
    for label in ("server", "bench"):
        p = prompts[label]
        assert "docker" not in p.replace("Never run `docker`", ""), label
        assert "/tmp/server.log" not in p and "ROCR_VISIBLE_DEVICES=" not in p, label
    pid, log = session / "server" / "server.pid", session / "server" / "server.log"
    launch = secret_env.unset_words() + (
        f"setsid bash -c 'echo $$ > {pid}; exec env VLLM_X=1 vllm serve /m --served-model-name m "
        f"/m --host 0.0.0.0 --port 8006 --tensor-parallel-size 1 --a 1' > {log} 2>&1 < /dev/null & echo $!"
    )
    server = prompts["server"]
    assert f"   ```bash\n   {launch}\n   ```" in server
    assert f"Server log: `{log}`\nServer PID file: `{pid}`\n" in server
    assert f"     tail -30 {log}\n" in server
    assert "check valid options with: `vllm serve --help 2>&1 | grep <flag>`" in server
    bench = prompts["bench"]
    out = session / "iter_1" / "bench_output.json"
    assert f"Output file: `{out}`\n" in bench  # the host path, not a mount
    # The bench runs detached (a command the CLI ends takes its children along): its commands are in a script.
    it = session / "iter_1"
    script = (it / "bench_run.sh").read_text()
    assert f"   setsid nohup bash {it / 'bench_run.sh'} > {it / 'bench.log'} 2>&1 < /dev/null &\n" in bench
    assert script.startswith("#!/usr/bin/env bash\n") and f"echo $$ > {it / 'bench.pid'}\n" in script
    assert "     env \\\n     PORT=8006 \\\n" in script and 'BENCH_OUTPUT="${OUT}" \\\n' in script
    assert "     VLLM_X=1 \\\n     bash " in script and "PORT=8006" not in bench
    wait = (it / "wait_bench.sh").read_text()  # the harness's wait, which the turn runs in the background
    assert f"bash {it / 'wait_bench.sh'}" in bench and "run_in_background: true" in bench
    assert f"[ -s {out} ]" in wait and f"if runs {it / 'bench.pid'}; then gone=0" in wait, "on the bench's PID too"
    assert f"read progress with `tail -5 {it / 'bench.log'}`" in bench and f"Server log: `{log}`" in bench
    assert launch in bench and "Re-run the bench: step 1's line again" in bench
    assert "The harness ends this turn itself" in bench and "sleep 60" not in bench
    assert "the bench keeps\n   running, and the harness waits for its output and reads it itself" in bench


def test_the_agent_prompt_puts_the_rules_last_and_the_map_of_what_it_may_edit(tmp_path, monkeypatch):
    prompts, session = _prompts(tmp_path, monkeypatch)
    agent = prompts["agent"]
    assert agent.rstrip().endswith("the host merges the change.")
    assert "There is no container: the server runs on this host, on the GPUs the host leases" in agent
    # The host's kernel-table lists: added to, never replaced.
    assert "Add to it, never replace it. Keep every part in order and append your own rows file" in agent
    assert "There is no container and no server" not in agent  # the document campaign's line


def test_standalone_prompts_still_name_the_container(tmp_path, monkeypatch):
    prompts, _ = _prompts(tmp_path, monkeypatch, mode=None, component=None)
    assert "HARD CONSTRAINTS — Arbor runs inside" not in "".join(prompts.values())
    assert "docker exec @host bash -c 'nohup env VLLM_X=1 vllm serve" in prompts["server"]
    assert "Container: `@host`\nServer log: `docker exec @host tail -5 /tmp/server.log`\n" in prompts["bench"]
    assert "Output file: `/workspace/sessions/serve/iter_1/bench_output.json`" in prompts["bench"]


@pytest.mark.parametrize("repeats", [None, 2])
def test_standalone_starts_the_packs_bench_detached_as_component_mode_does(tmp_path, monkeypatch, repeats):
    """In the agent's shell, a replay longer than the CLI's limit on a command was cut off, or left running in the
    container with no one to read it: standalone's step 1 is the same detached script, holding the `docker exec`."""
    extra = {"bench_repeats": repeats} if repeats else {}
    prompts, session = _prompts(tmp_path, monkeypatch, mode=None, component=None, **extra)
    bench, it = prompts["bench"], session / "iter_1"
    script = (it / "bench_run.sh").read_text()
    assert script.startswith("#!/usr/bin/env bash\n") and f"echo $$ > {it / 'bench.pid'}\n" in script
    assert '-e PORT="8006" \\\n' in script and "@host bash " in script
    assert f"   setsid nohup bash {it / 'bench_run.sh'} > {it / 'bench.log'} 2>&1 < /dev/null &\n" in bench
    assert '-e PORT="8006"' not in bench, "the commands are the script's, not the agent's"
    out = it / "bench_output.json"
    wait = (it / "wait_bench.sh").read_text()  # the harness's wait, which the turn runs in the background
    assert f"bash {it / 'wait_bench.sh'}" in bench and "run_in_background: true" in bench
    assert f"[ -s {out} ]" in wait and f"if runs {it / 'bench.pid'}; then gone=0" in wait, "on the bench's PID too"
    assert f"read progress with `tail -5 {it / 'bench.log'}`" in bench
    assert "Re-run the bench: step 1's line again" in bench and "the harness waits for its output" in bench
    assert "Do not start the bench again\n   while it runs." in bench
    if repeats:
        assert "for i in $(seq 1 2); do\n" in script and 'BENCH_OUTPUT="${OUT}"' in script
        assert "/workspace/sessions/serve/iter_1/bench_output.json.run$i" in script
    else:
        assert 'docker exec \\\n  -e PORT="8006" \\\n' in script and "seq 1" not in script


def test_the_loop_names_the_bench_inside_the_container_for_the_sweep_and_the_stop(tmp_path, monkeypatch):
    """Standalone in a container, the iteration sets what the bench turn's sweep spares there and the harness's stop
    looks for: the pack's bench as the container lists it. Unset, the sweep stopped the bench with its turn, and the
    stop never reached it. On this host, or under one, there is no container to ask."""
    import subprocess as sp
    from arbor.execute import turns

    for name in ("CONTAINER", "BENCH_PATTERN", "BENCH_PID_FILE", "SERVER_GROUP_FILE", "SERVER_PATTERN"):
        monkeypatch.setattr(turns, name, getattr(turns, name))  # the iteration sets them: put back after
    monkeypatch.setattr(turns.time, "sleep", lambda s: None)
    t0, seen, kills = "Sat Nov  8 01:00:00 2026", [], []

    class Reached(Exception):
        pass

    def set_aside(session_dir_p, iter_dir, iteration):  # the iteration's first act after it sets them
        seen.append((turns.CONTAINER, turns.BENCH_PATTERN, turns.BENCH_PID_FILE))
        claude_loop._stop_detached_bench(iter_dir)  # as it stops an earlier attempt's bench
        raise Reached

    monkeypatch.setattr(claude_loop.propose, "_set_aside_earlier_attempt", set_aside)

    for i, container in enumerate(("c", HOST)):
        cfg, root, session, _ = _world(tmp_path / str(i), mode=None, component=None, docker_container=container)
        script = json.loads(cfg.read_text())["bench_script"]
        procs = {1: (0, "sleep infinity"), 70: (1, f"bash {script}"), 71: (70, "python bench_client.py")}

        def docker(container, argv, timeout=60):
            if argv[0] == "kill":
                kills.append(argv[2:])
                for pid in argv[2:]:
                    procs.pop(int(pid), None)
                return sp.CompletedProcess(argv, 0, "", "")
            return sp.CompletedProcess(argv, 0, "".join(f"{p} {pp} S {t0} {c}\n" for p, (pp, c) in procs.items()), "")

        monkeypatch.setattr(turns, "_docker", docker)
        with pytest.raises(Reached):
            claude_loop.run_iteration(str(cfg), str(root), str(session), 1)
        if container == "c":
            assert seen[-1] == ("c", f"bash {script}", None) and kills == [["70"], ["71"]] and sorted(procs) == [1]
        else:
            assert seen[-1] == (None, None, None) and len(kills) == 2 and sorted(procs) == [1, 70, 71]

    # The pattern is the command as a shell leaves it, and a bracket in a path is itself.
    assert claude_loop._bench_pattern("'/my packs/bench.sh'  --fast") == "bash /my packs/bench.sh --fast"
    assert claude_loop._bench_pattern("") is None and claude_loop._bench_pattern(None) is None
    odd = claude_loop._bench_pattern("/packs/[v]1/bench.sh")
    assert turns.server_tree({5: (1, "bash /packs/[v]1/bench.sh"), 6: (1, "bash /packs/v1/bench.sh")}, odd) == {5}


# ── the host's notes and its bench command ────────────────────────────────────


def test_the_hosts_notes_go_into_the_agents_prompt_before_the_rules(tmp_path, monkeypatch):
    notes = tmp_path / "mb-notes.md"
    notes.write_text("# Merged\n- MoE tile 128x64 (+3.1%)\n")
    prompts, _ = _prompts(tmp_path, monkeypatch, component={**BLOCK, "notes": str(notes)})
    agent = prompts["agent"]
    assert (
        "## What the host has already merged\nThe host has already measured and merged the "
        "following; never redo a change it lists, and do not copy it into your workspace.\n"
        f"Its notes, from `{notes}`:\n\n# Merged\n- MoE tile 128x64 (+3.1%)\n\n"
        "## HARD CONSTRAINTS — Arbor runs inside mb-test\n"
    ) in agent
    assert agent.rstrip().endswith("the host merges the change.")  # the rules stay last
    assert "MoE tile" not in prompts["server"] + prompts["bench"]


def test_the_notes_are_read_every_time_capped_and_never_fatal(tmp_path, monkeypatch):
    notes = tmp_path / "notes.md"
    cfg = {"mode": "component", "component": {"notes": str(notes)}}
    out = component.notes_block(cfg)
    assert "could not be read this iteration: No such file or directory" in out
    assert component.NOTES_RULE in out
    notes.write_text("")
    assert "are empty: it lists nothing yet" in component.notes_block(cfg)
    notes.write_text("first\n")
    assert "first" in component.notes_block(cfg)
    # Over the cap: the first 20 KB, a multi-byte character the cap splits left out whole.
    body = "a" * (component.NOTES_MAX_BYTES - 1) + "é" + "TAIL\n"
    notes.write_text(body)
    out = component.notes_block(cfg)
    assert "a" * (component.NOTES_MAX_BYTES - 1) + "\n" in out and "TAIL" not in out and "�" not in out
    assert (
        f"[The notes are {len(body.encode())} bytes and only the first {component.NOTES_MAX_BYTES} "
        f"are above: read the rest in `{notes}` before you choose a change.]"
    ) in out
    # A missing file costs nothing but the note: the iteration runs.
    prompts, _ = _prompts(tmp_path / "w", monkeypatch, component={**BLOCK, "notes": str(tmp_path / "gone.md")})
    assert "could not be read this iteration" in prompts["agent"] and "bench" in prompts
    assert component.notes_block({"component": {"notes": str(notes)}}) == ""  # standalone


HOST_BENCH = "python3 /h/bench.py --base-url http://127.0.0.1:{port} --result-dir {out} --extra '{\"k\": 1}'"


@pytest.mark.parametrize("detach", [True, False])
@pytest.mark.parametrize("repeats", [1, 2])
def test_the_hosts_bench_command_is_every_measurement(tmp_path, monkeypatch, repeats, detach):
    """Without bench_read the host's command runs detached by default (the CLI ended a command, and the replay with
    it, at 30 min), and the agent reads its result once the script has ended; ARBOR_DETACH_HOST_BENCH=0 runs it in
    the agent's shell, as before."""
    if detach:
        monkeypatch.delenv(claude_loop.DETACH_HOST_BENCH_ENV, raising=False)
    else:
        monkeypatch.setenv(claude_loop.DETACH_HOST_BENCH_ENV, "0")
    prompts, session = _prompts(
        tmp_path, monkeypatch, bench_repeats=repeats, component={**BLOCK, "bench_command": HOST_BENCH}
    )
    bench = prompts["bench"]
    it = session / "iter_1"
    out = it / "bench_output.json"
    dirs = [it / "host_bench"] if repeats == 1 else [it / "host_bench" / f"run{i}" for i in (1, 2)]
    lines = "".join(
        f"   python3 /h/bench.py --base-url http://127.0.0.1:8006 --result-dir {d} --extra '{{\"k\": 1}}'\n"
        for d in dirs
    )
    assert all(d.is_dir() for d in dirs)
    if detach:
        script = (it / "bench_run.sh").read_text()
        assert script.endswith("".join(line[3:] for line in lines.splitlines(keepends=True))), script
        assert f"   setsid nohup bash {it / 'bench_run.sh'} > {it / 'bench.log'} 2>&1 < /dev/null &\n" in bench
        assert f"   ```bash\n{lines}   ```\n" not in bench, "the agent never runs the command itself"
        wait = (it / "wait_bench.sh").read_text()
        assert f"bash {it / 'wait_bench.sh'}" in bench and "the bench's script has ended" in bench
        assert f"if runs {it / 'bench.pid'}; then gone=0" in wait
        assert f"[ -s {out} ]" not in wait, "the agent writes the output after the script, so it is not waited on"
        assert (
            "When the script has ended (step 2), it has written its results" in bench
            if repeats == 1
            else "When the script\n   has ended (step 2), for each replay i" in bench
        )
        assert "Re-run the bench: step 1's line again" in bench
    else:
        assert f"   ```bash\n{lines}   ```\n" in bench and not (it / "bench_run.sh").exists()
        assert "setsid nohup" not in bench
    assert "exactly as given here, for every measurement this iteration" in bench
    assert "Bench script:" not in bench and "validator/bench.sh" not in bench
    record = (
        'python3 -c \'import json, sys; json.dump({"status": "ok", "tput": float(sys.argv[1]), '
        '"source": "bench_command"}, open(sys.argv[2], "w"))\' <value> '
    )
    if repeats == 1:
        assert record + f"{out}\n" in bench and "<<'AGG'" not in bench
    else:
        assert record + f"{out}.run<i>\n" in bench
        assert claude_loop._mean_script(str(out), "tput") in bench and "book the MEAN" in bench
    assert _rules(bench, session) == []  # the host's rules still apply


def test_the_hosts_bench_command_is_not_held_to_a_layout_arbor_never_tells_it(tmp_path, monkeypatch):
    """The pack's bench is told its layout (``GPU_COUNT``, ``TP``, ...) and held to the served launch before it runs.
    The host's own command is given a port and a directory and none of these, but an iteration under it was refused
    on them all the same: NOT MEASURED at every iteration, on a config that ran before. Its own client counts its
    own cards: the bench turn runs."""
    off = dict(
        framework="vllm", server_flags="--tensor-parallel-size 4 --data-parallel-size 2", server_env={"GPU_COUNT": "4"}
    )  # 4 told under a launch of 8: the pack's bench is refused
    monkeypatch.delenv(claude_loop.DETACH_HOST_BENCH_ENV, raising=False)
    prompts, session = _prompts(tmp_path / "host", monkeypatch, component={**BLOCK, "bench_command": HOST_BENCH}, **off)
    assert "bench" in prompts, "the bench turn ran"
    assert "python3 /h/bench.py --base-url http://127.0.0.1:8006" in (session / "iter_1" / "bench_run.sh").read_text()
    row = json.loads((session / "session.json").read_text())["lessons"][-1]
    assert row.get("cause") != "bench_divisor" and "layout" not in row, row
    prompts, session = _prompts(tmp_path / "pack", monkeypatch, **off)
    row = json.loads((session / "session.json").read_text())["lessons"][-1]
    assert "bench" not in prompts and (row["verdict"], row["cause"]) == ("NOT_MEASURED", "bench_divisor"), row
    assert row["layout"] == {"GPU_COUNT": {"told": 4, "served": 8}, "from": "launch"}


@pytest.mark.parametrize("repeats", [1, 2])
def test_the_hosts_bench_also_records_the_packs_second_metric(tmp_path, repeats):
    # With the host's bench every KEEP once had `secondary: None`, so the gate
    # judged throughput alone.
    out = tmp_path / "bench_output.json"
    steps = claude_loop._host_bench_steps(
        HOST_BENCH,
        claude_loop._BenchPlace(8006, tmp_path / "iter_1", str(out)),
        claude_loop._BenchMetric("tput", repeats, "p90_interactivity"),
    )
    assert "Read `p90_interactivity` too, the pack's second metric" in steps
    assert "1000 / the p90 time per output token (TPOT) in ms" in steps
    record = re.search(r"   (python3 -c '.*') <value> ", steps).group(1)
    target = str(out) if repeats == 1 else f"{out}.run<i>"
    assert f"{record} <value> {target} <p90_interactivity>\n" in steps
    # As the agent runs it: with the second value, and without it.
    subprocess.run(["bash", "-c", f"{record} 455.0 {out}.run1 61.5"], check=True)
    subprocess.run(["bash", "-c", f"{record} 457.0 {out}.run2"], check=True)
    assert json.loads(Path(f"{out}.run1").read_text()) == {
        "status": "ok",
        "tput": 455.0,
        "source": "bench_command",
        "p90_interactivity": 61.5,
    }
    assert "p90_interactivity" not in json.loads(Path(f"{out}.run2").read_text())
    if repeats == 2:
        mean = claude_loop._mean_script(str(out), "tput", "p90_interactivity")
        assert mean in steps
        subprocess.run(["bash", "-c", mean], check=True, capture_output=True)
        agg = json.loads(out.read_text())
        assert (agg["tput"], agg["p90_interactivity"], agg["replays"]) == (456.0, 61.5, 2)
    # A metric with no latency rule is read as the client names it.
    other = claude_loop._host_bench_steps(
        HOST_BENCH,
        claude_loop._BenchPlace(8006, tmp_path / "iter_2", str(out)),
        claude_loop._BenchMetric("tput", 1, "goodput"),
    )
    assert "Read `goodput` too" in other and "TPOT" not in other
    assert "'goodput'" in claude_loop._mean_script(str(out), "tput", "goodput")


def test_a_packs_second_metric_reaches_the_hosts_bench_prompt(tmp_path, monkeypatch):
    monkeypatch.setitem(
        SERVE_PACK["objective"],
        "measurement",
        {**SERVE_PACK["objective"]["measurement"], "secondary_metric": "p90_interactivity"},
    )
    prompts, session = _prompts(tmp_path, monkeypatch, component={**BLOCK, "bench_command": HOST_BENCH})
    out = session / "iter_1" / "bench_output.json"
    assert f"<value> {out} <p90_interactivity>\n" in prompts["bench"]
    assert "Read `p90_interactivity` too" in prompts["bench"]


def test_without_a_bench_command_the_packs_bench_runs(tmp_path, monkeypatch):
    prompts, session = _prompts(tmp_path, monkeypatch)
    assert f"Bench script: `{tmp_path / 'arbor/packs/serve-pack/validator/bench.sh'}`" in prompts["bench"]
    assert not (session / "iter_1" / "host_bench").exists()
    cfg = {"mode": "standalone", "component": {"bench_command": HOST_BENCH}}
    assert component.bench_command(cfg) is None and component.bench_command({"mode": "component"}) is None


# ── the KEEP snapshot: keeps/NNNN/ and LATEST, before the KEEP count moves ────

BINARY = bytes(range(256)) * 4  # NUL bytes: git diffs it as binary


def _rev(repo: Path, rev: str = "HEAD") -> str:
    return subprocess.run(
        ["git", "rev-parse", rev], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _keep_world(tmp_path, monkeypatch, mode="component") -> tuple[Path, Path, dict]:
    """The host's worktree at its root commit (the template), the seeded arbor/config.json not
    yet committed, a session with no KEEP, a component config, and a critic that upholds."""
    ws = tmp_path / "ws"
    ws.mkdir()
    _git(ws, "init", "-q")
    _git(ws, "config", "user.email", "t@t")
    _git(ws, "config", "user.name", "t")
    (ws / "serve.py").write_text("x = 1\n")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "template")
    (ws / "arbor").mkdir()
    (ws / "arbor" / "config.json").write_text(json.dumps({"server_env": {"VLLM_X": "1"}, "server_flags": "--a 1"}))
    session = tmp_path / "sessions" / "s"
    session.mkdir(parents=True)
    CampaignState(metric_name="tput", best_metric=100.0).save(session / "session.json")
    cfg = {"docker_container": HOST, "workspace_root": str(ws), "session_root": str(session)}
    if mode:
        cfg.update(mode=mode, component={"host": "mb-test", "seconds": 36000})

    async def critic(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        return "DECISION: UPHOLD\nREASON: ok"

    monkeypatch.setattr(claude_loop.measure, "_run_claude", critic)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", critic)
    monkeypatch.setattr(claude_loop.ruling, "_run_claude", critic)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", critic)
    return ws, session, cfg


def _commit(ws: Path, iteration: int, files: dict) -> str:
    """The harness's commit of an iteration: every file written, `git add -A`."""
    for rel, content in files.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content if isinstance(content, bytes) else content.encode())
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", f"iter-{iteration}: change {iteration}")
    return _rev(ws)


def _keep(
    tmp_path,
    session: Path,
    cfg: dict,
    iteration: int,
    tput: float,
    output: str = "DONE: c",
    policy: Policy | None = None,
) -> dict:
    """_finalize_iteration on a measured arm that clears the bar: the gate KEEPs it."""
    from types import SimpleNamespace
    from arbor.tests.test_armcheck import OBJ

    campaign = SimpleNamespace(
        pack=SimpleNamespace(objective=OBJ, constraints=[], pack_dir=tmp_path), session_root=session, config=cfg
    )
    iter_dir = session / f"iter_{iteration}"
    iter_dir.mkdir(exist_ok=True)
    state = CampaignState.load(session / "session.json")
    if policy is not None:
        state.policy = policy
    at = claude_loop._Pass(state, campaign.config, HOST, session, iteration)
    return claude_loop._finalize_iteration(
        turn=claude_loop._Turn(campaign, at, str(tmp_path), None),
        proposed=claude_loop._Proposed(f"change {iteration}", "B"),
        work=claude_loop._Work(cfg["workspace_root"], iter_dir, output),
        measured=claude_loop._Measured(bench_output={"status": "ok", "tput": tput}, correctness={"passed": True}),
    )


def _keeps(session: Path) -> int:
    return component.keep_count(json.loads((session / "session.json").read_text())["lessons"])


def _snap(session: Path, number: int) -> tuple[Path, dict]:
    d = session / "keeps" / component.keep_name(number)
    return d, json.loads((d / "keep.json").read_text())


def _served(ws: Path, commit: str) -> list[str]:
    files = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", commit], cwd=ws, check=True, capture_output=True, text=True
    ).stdout.split()
    return [f for f in files if not f.startswith("arbor/eval/") and f != "arbor/config.json"]


def _applies(tmp_path, ws: Path, patch: Path, at: str, commit: str) -> Path:
    """`git apply` the patch to a clone of the worktree at ``at``: it must apply cleanly and
    leave every served file as ``commit`` has it."""
    clone = tmp_path / f"clone-{patch.parent.name}-{patch.stem}"
    subprocess.run(["git", "clone", "-q", str(ws), str(clone)], check=True, capture_output=True)
    _git(clone, "checkout", "-q", at)
    r = subprocess.run(["git", "apply", str(patch)], cwd=clone, capture_output=True, text=True)
    assert (r.returncode, r.stderr) == (0, ""), r.stderr
    for f in _served(ws, commit):
        want = subprocess.run(["git", "show", f"{commit}:{f}"], cwd=ws, check=True, capture_output=True).stdout
        assert (clone / f).read_bytes() == want, f
    return clone


def test_a_keep_names_the_earlier_changes_it_carries_that_no_gate_judged(tmp_path, monkeypatch, capsys):
    # A host's run: an iteration's INT4 QuickReduce env was NOT_MEASURED, stayed in the tree
    # and rode into a later KEEP, whose change named only its own iteration's.
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    p = session / "session.json"
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    assert _keep(tmp_path, session, cfg, 1, 110.0)["decision"] == "KEEP"
    assert _snap(session, 1)[1]["carries"] == []
    # Iteration 2: an env change, not measured; its tree stays.
    env = {"server_env": {"VLLM_X": "1", "QUICK_REDUCE": "INT4"}, "server_flags": "--a 1"}
    qr = _commit(ws, 2, {"arbor/config.json": json.dumps(env)})
    s = CampaignState.load(p)
    s.record_invalid(Recorded(iteration=2, change="change 2", tier=s.tier, reason="bench never ran"))
    s.save(p)
    # Iteration 3: reverted, so not carried. Iteration 4: a probe's eval/ file, nothing served.
    _commit(ws, 3, {"serve.py": "x = 3\n"})
    _git(ws, "revert", "--no-edit", "HEAD")
    s = CampaignState.load(p)
    s.record_revert(Recorded(iteration=3, metric=90.0, change="change 3", tier=s.tier, reason="slower"))
    s.save(p)
    _commit(ws, 4, {"arbor/eval/probe.py": "print(4)\n"})
    _commit(ws, 5, {"serve.py": "x = 5\n"})
    assert _keep(tmp_path, session, cfg, 5, 130.0)["decision"] == "KEEP"
    carries = _snap(session, 2)[1]["carries"]
    assert [(c["iteration"], c["verdict"], c["commit"]) for c in carries] == [(2, "NOT_MEASURED", qr)]
    assert (carries[0]["change"], carries[0]["reason"]) == ("change 2", "bench never ran")
    assert (
        "carries 1 earlier change(s) no gate judged on its own: iteration 2 (NOT_MEASURED): change 2"
    ) in capsys.readouterr().out


def test_a_keep_is_snapshotted_before_the_keep_count_moves(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    seen: list = []
    real_keep = CampaignState.record_keep

    def record_keep(self, said):
        out = session / "keeps"
        seen.append(((out / "LATEST").read_text(), sorted(p.name for p in out.iterdir()), _keeps(session)))
        return real_keep(self, said)

    monkeypatch.setattr(CampaignState, "record_keep", record_keep)
    renames: list = []
    real_rename = os.rename
    monkeypatch.setattr(os, "rename", lambda a, b: (renames.append((Path(a).name, Path(b).name)), real_rename(a, b))[1])
    assert _keep(tmp_path, session, cfg, 1, 110.0)["decision"] == "KEEP"
    # When record_keep ran: the snapshot whole, LATEST naming it (no newline), no temp left, the count 0.
    assert seen == [("0001", ["0001", "LATEST"], 0)]
    assert (".0001.tmp", "0001") in renames  # built aside, then renamed
    assert _keeps(session) == 1


def test_the_snapshot_holds_the_keep_its_patches_its_config_and_its_tables(tmp_path, monkeypatch, capsys):
    import hashlib

    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    root = _rev(ws)
    moe = "e,b\n8,16\n"
    commit = _commit(
        ws,
        1,
        {
            "serve.py": "x = 2\n",
            "arbor/tuned/moe.csv": moe,
            "arbor/eval/probe.py": "print('probe')\n",
            "zz.bin": BINARY,
        },
    )
    gemm = tmp_path / "elsewhere" / "gemm.csv"  # a table outside the worktree
    gemm.parent.mkdir()
    gemm.write_text("m,n,k\n1,2,3\n")
    big = tmp_path / "big.bin"
    big.write_bytes(b"\1" * 100)
    monkeypatch.setattr(snapshot_part, "TABLE_MAX_BYTES", 64)
    # The server agent's edit after the commit: what was measured, in the live arbor/config.json.
    env = {
        "VLLM_X": "1",
        "ROCR_VISIBLE_DEVICES": "0",
        "MOE_TABLE": str(ws / "arbor" / "tuned" / "moe.csv"),
        "GEMM_TABLE": str(gemm),
        "BIG": str(big),
        "A_DIR": str(ws / "arbor"),
        "REL": "arbor/tuned/moe.csv",
        "GONE": str(tmp_path / "gone.csv"),
    }
    (ws / "arbor" / "config.json").write_text(json.dumps({"server_env": env, "server_flags": "--a 2"}))
    assert _keep(tmp_path, session, cfg, 1, 110.0)["decision"] == "KEEP"

    d, doc = _snap(session, 1)
    assert sorted(p.name for p in d.iterdir()) == ["change.patch", "config.json", "keep.json", "served.patch", "tables"]
    assert {
        k: doc[k] for k in ("number", "previous", "iteration", "metric", "change", "intent", "root", "parent", "commit")
    } == {
        "number": 1,
        "previous": None,
        "iteration": 1,
        "metric": 110.0,
        "change": "change 1",
        "intent": "WIN",
        "root": root,
        "parent": root,
        "commit": commit,
    }
    assert doc["ts"].endswith("Z") and "notes" not in doc
    assert (session / "keeps" / "LATEST").read_text() == "0001"

    # config.json: the live server_flags and server_env, without the GPU mask the launch drops.
    assert json.loads((d / "config.json").read_text()) == {
        "server_flags": "--a 2",
        "server_env": {k: v for k, v in env.items() if k != "ROCR_VISIBLE_DEVICES"},
    }

    # tables/: every env var naming an existing file, by name; the big one listed, not copied.
    assert sorted(doc["tables"]) == ["BIG", "GEMM_TABLE", "MOE_TABLE"]
    assert doc["tables"]["MOE_TABLE"] == {
        "path": env["MOE_TABLE"],
        "file": "tables/MOE_TABLE/moe.csv",
        "sha256": hashlib.sha256(moe.encode()).hexdigest(),
        "bytes": len(moe),
    }
    assert (d / "tables" / "GEMM_TABLE" / "gemm.csv").read_bytes() == gemm.read_bytes()
    assert doc["tables"]["GEMM_TABLE"]["sha256"] == hashlib.sha256(gemm.read_bytes()).hexdigest()
    assert doc["tables"]["BIG"]["file"] is None and doc["tables"]["BIG"]["bytes"] == 100
    assert "not copied" in doc["tables"]["BIG"]["skipped"] and not (d / "tables" / "BIG").exists()
    # ... and the ones outside the worktree flagged, with a log line.
    assert doc["tables_outside_workspace"] == {"GEMM_TABLE": str(gemm), "BIG": str(big)}
    out = capsys.readouterr().out
    assert f"KEEP 0001: GEMM_TABLE={gemm} is outside the workspace ({ws})" in out
    assert "MOE_TABLE=" not in out

    # The patches: the served tree only (no probe, no arbor/config.json), the binary last, whole.
    for name, at in (("change.patch", root), ("served.patch", root)):
        text = (d / name).read_bytes()
        assert b"arbor/eval" not in text and b"arbor/config.json" not in text
        assert text.rsplit(b"diff --git", 1)[1].startswith(b" a/zz.bin b/zz.bin")
        assert b"GIT binary patch" in text and text.endswith(b"\n\n")
        clone = _applies(tmp_path, ws, d / name, at, commit)
        assert not (clone / "arbor" / "eval").exists()


def test_a_file_too_large_for_a_patch_is_left_out_of_the_snapshot_and_named(tmp_path, monkeypatch, capsys):
    """A GPU core dump rode in a KEEP's patches under Hyperloom MB."""
    from arbor.execute import workspace

    monkeypatch.setattr(workspace, "OVERSIZE_BYTES", 64)
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    _commit(ws, 1, {"serve.py": "x = 2\n", "dump.bin": "z" * 100, "eval/probe.log": "ok\n"})
    assert _keep(tmp_path, session, cfg, 1, 110.0)["decision"] == "KEEP"

    d, doc = _snap(session, 1)
    assert doc["left_out"] == [{"path": "dump.bin", "bytes": 100}]
    for name in ("change.patch", "served.patch"):
        text = (d / name).read_text()
        assert "serve.py" in text and "dump.bin" not in text and "eval/probe.log" not in text
    assert "KEEP 0001: dump.bin (100 bytes) is too large for a patch" in capsys.readouterr().out


@linux
def test_a_table_linked_into_the_worktree_from_outside_is_outside(tmp_path):
    ws = tmp_path / "ws"
    (ws / "arbor").mkdir(parents=True)
    real = tmp_path / "elsewhere.csv"
    real.write_text("a\n")
    (ws / "arbor" / "link.csv").symlink_to(real)
    (ws / "arbor" / "in.csv").write_text("b\n")
    env = {"LINKED": str(ws / "arbor" / "link.csv"), "IN": str(ws / "arbor" / "in.csv")}
    tables, outside = component._copy_tables(env, str(ws), component._CopyTo(tmp_path / "snap", say=lambda m: None))
    assert outside == {"LINKED": env["LINKED"]} and sorted(tables) == ["IN", "LINKED"]
    assert (tmp_path / "snap" / "tables" / "LINKED" / "link.csv").read_text() == "a\n"


def test_a_file_an_evaluation_variable_names_is_no_table(tmp_path):
    ws, python, rows = tmp_path / "ws", tmp_path / "lm-eval-python" / "python3", tmp_path / "ws" / "rows.csv"
    for path in (python, rows):
        path.parent.mkdir()
        path.write_text("x\n")
    said: list = []
    env = {"LM_EVAL_PYTHON": str(python), "ROWS": str(rows)}

    tables, outside = component._copy_tables(env, str(ws), component._CopyTo(tmp_path / "snap", say=said.append))

    assert (sorted(tables), outside, said) == (["ROWS"], {}, [])
    assert [p.name for p in (tmp_path / "snap" / "tables").iterdir()] == ["ROWS"]


def test_in_a_container_a_table_is_read_there_and_copied_out(tmp_path, monkeypatch):
    """A KEEP's tables under a host with a named container: the paths are the container's. None of them exists on
    this host, so a copy proves the file was read there."""
    import hashlib
    from arbor.execute import workspace

    there = {"/ws/arbor/rows.csv": b"r\n", "/opt/tables/gemm.csv": b"g\n", "/ws/arbor/stuck.csv": b"s\n"}
    calls: list = []

    def run_in(container, argv, workdir=None, **kw):
        assert container == "arbor-c" and argv[:4] == ["stat", "-L", "-c", "%F|%s"], argv
        data = there.get(argv[4])
        if argv[4] == "/ws/arbor":
            return subprocess.CompletedProcess(argv, 0, "directory|4096\n", "")
        if data is None:
            return subprocess.CompletedProcess(argv, 1, "", "stat: cannot statx: No such file or directory\n")
        return subprocess.CompletedProcess(argv, 0, f"regular file|{len(data)}\n", "")

    monkeypatch.setattr(workspace, "run_in", run_in)
    real = subprocess.run

    def run(argv, *a, **k):
        if list(argv[:3]) != ["docker", "cp", "-L"]:
            return real(argv, *a, **k)
        calls.append(argv[3])
        name, _, path = argv[3].partition(":")
        assert name == "arbor-c"
        if path.endswith("stuck.csv"):
            Path(argv[4]).write_bytes(b"s")  # half of it, then the failure
            return subprocess.CompletedProcess(argv, 1, "", "Error response from daemon: no such container\n")
        Path(argv[4]).write_bytes(there[path])
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    said: list = []
    env = {
        "ROWS": "/ws/arbor/rows.csv",
        "GEMM": "/opt/tables/gemm.csv",
        "STUCK": "/ws/arbor/stuck.csv",
        "MISSING": "/ws/arbor/none.csv",
        "DIR": "/ws/arbor",
        "N": "8",
    }
    snap = tmp_path / "snap"
    tables, outside = component._copy_tables(env, "/ws", component._CopyTo(snap, say=said.append, container="arbor-c"))
    assert sorted(tables) == ["GEMM", "ROWS", "STUCK"] and outside == {"GEMM": "/opt/tables/gemm.csv"}
    assert tables["ROWS"] == {
        "path": "/ws/arbor/rows.csv",
        "file": "tables/ROWS/rows.csv",
        "sha256": hashlib.sha256(b"r\n").hexdigest(),
        "bytes": 2,
    }
    assert (snap / "tables" / "GEMM" / "gemm.csv").read_bytes() == b"g\n"
    stuck = tables["STUCK"]
    assert stuck["file"] is None and stuck["sha256"] is None and stuck["bytes"] == 2
    assert not (snap / "tables" / "STUCK" / "stuck.csv").exists()  # no half copy in the snapshot
    assert stuck["skipped"] == (
        "not copied out of the container arbor-c: Error response from daemon: no such container"
    )
    assert said == [
        "STUCK=/ws/arbor/stuck.csv was not copied out of the container arbor-c (Error response from "
        "daemon: no such container): listed in keep.json, not copied"
    ]
    assert calls == ["arbor-c:/opt/tables/gemm.csv", "arbor-c:/ws/arbor/rows.csv", "arbor-c:/ws/arbor/stuck.csv"]
    # On "@host" the same paths are this host's, and none is a file here.
    assert component._copy_tables(env, "/ws", component._CopyTo(tmp_path / "snap2", say=said.append)) == ({}, {})


def test_a_table_list_copies_each_file_in_order(tmp_path):
    # MB's start tables: its private default copies, the start's rows, then
    # the agent's own rows appended inside the workspace; a placeholder that is no file.
    import hashlib

    host = tmp_path / "agent" / "start-tables"
    (host / "VAR" / "a").mkdir(parents=True)
    (host / "VAR" / "b").mkdir(parents=True)
    (host / "files").mkdir(parents=True)
    d1, d2, rows = host / "VAR" / "a" / "gemm.csv", host / "VAR" / "b" / "gemm.csv", host / "files" / "rows.csv"
    for p, text in ((d1, "d1\n"), (d2, "d2\n"), (rows, "r\n")):
        p.write_text(text)
    ws = tmp_path / "ws"
    ws.mkdir()
    mine = ws / "my_rows.csv"
    mine.write_text("m\n")
    value = os.pathsep.join([str(d1), str(d2), "{default}", str(rows), str(mine)])
    env = {"AITER_CONFIG_GEMM": value, "SINGLE": str(mine), "URL": "http://example.com:80/x"}
    tables, outside = component._copy_tables(env, str(ws), component._CopyTo(tmp_path / "snap", say=lambda m: None))
    entry = tables["AITER_CONFIG_GEMM"]
    assert entry["path"] == value and "file" not in entry
    assert [f["file"] for f in entry["files"]] == [
        "tables/AITER_CONFIG_GEMM/1-gemm.csv",
        "tables/AITER_CONFIG_GEMM/2-gemm.csv",
        "tables/AITER_CONFIG_GEMM/4-rows.csv",
        "tables/AITER_CONFIG_GEMM/5-my_rows.csv",
    ]
    assert [(tmp_path / "snap" / f["file"]).read_text() for f in entry["files"]] == ["d1\n", "d2\n", "r\n", "m\n"]
    assert entry["files"][3]["sha256"] == hashlib.sha256(b"m\n").hexdigest()
    assert tables["SINGLE"]["file"] == "tables/SINGLE/my_rows.csv"  # a single file: as before
    assert "URL" not in tables  # a list with no file
    assert outside == {"AITER_CONFIG_GEMM": value}


def test_keeps_chain_and_a_resume_continues_the_numbering(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    root = _rev(ws)
    k1 = _commit(ws, 1, {"serve.py": "x = 2\n"})
    assert _keep(tmp_path, session, cfg, 1, 110.0)["decision"] == "KEEP"
    k2 = _commit(ws, 2, {"serve.py": "x = 3\n", "zz.bin": BINARY})
    assert _keep(tmp_path, session, cfg, 2, 120.0)["decision"] == "KEEP"
    d2, second = _snap(session, 2)
    assert {k: second[k] for k in ("number", "previous", "root", "parent", "commit")} == {
        "number": 2,
        "previous": 1,
        "root": root,
        "parent": k1,
        "commit": k2,
    }
    assert b"serve.py" in (d2 / "change.patch").read_bytes()
    _applies(tmp_path, ws, d2 / "change.patch", k1, k2)  # this KEEP alone, at its parent
    _applies(tmp_path, ws, d2 / "served.patch", root, k2)  # the served tree, at root
    assert (session / "keeps" / "LATEST").read_text() == "0002"
    # A resumed run knows only the disk: session.json's count and the outbox.
    k3 = _commit(ws, 3, {"serve.py": "x = 4\n"})
    assert _keep(tmp_path, session, cfg, 3, 130.0)["decision"] == "KEEP"
    _, third = _snap(session, 3)
    assert (third["number"], third["previous"], third["parent"], third["commit"]) == (3, 2, k2, k3)
    assert _keeps(session) == 3


def test_a_snapshot_session_json_never_recorded_is_set_aside(tmp_path, monkeypatch, capsys):
    """The run stopped between a snapshot and its record: that snapshot is no KEEP. The next
    KEEP takes its number and chains to the last recorded one, its change carried along."""
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    k1 = _commit(ws, 1, {"serve.py": "x = 2\n"})
    assert _keep(tmp_path, session, cfg, 1, 110.0)["decision"] == "KEEP"
    _commit(ws, 2, {"serve.py": "x = 3\n", "two.py": "y = 2\n"})
    component.snapshot_keep(
        cfg,
        session,
        component.Keep(number=2, iteration=2, metric=120.0, change="change 2", intent="WIN"),
        container=HOST,
        workspace=str(ws),
    )  # then the stop
    assert (session / "keeps" / "LATEST").read_text() == "0002" and _keeps(session) == 1
    k3 = _commit(ws, 3, {"serve.py": "x = 4\n"})  # the tree kept iteration 2's change
    assert _keep(tmp_path, session, cfg, 3, 130.0)["decision"] == "KEEP"
    d, doc = _snap(session, 2)
    assert (doc["number"], doc["iteration"], doc["previous"], doc["parent"], doc["commit"]) == (2, 3, 1, k1, k3)
    assert b"two.py" in (d / "change.patch").read_bytes()
    _applies(tmp_path, ws, d / "change.patch", k1, k3)
    assert [p.name.split(".")[1:3] for p in (session / "keeps").iterdir() if p.name.startswith(".")] == [
        ["0002", "unrecorded"]
    ]
    assert "KEEP 0002: 0002 was never recorded in session.json" in capsys.readouterr().out


def test_a_snapshot_is_told_its_keep_as_one_value_and_refuses_the_keywords_it_took_before(tmp_path, monkeypatch):
    """What a snapshot is told of its KEEP is one value. A call in the form it had (each fact a keyword) is
    refused before anything is written, and so is a value that leaves a fact out. The value's number names the
    snapshot and its iteration finds the iteration's check records: a first KEEP made in iteration 3 is 0001."""
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    _commit(ws, 3, {"serve.py": "x = 2\n"})
    checked = {"verdict": "skipped", "reason": "no server"}
    (session / "iter_3").mkdir()
    (session / "iter_3" / "short_prompts_check.json").write_text(json.dumps(checked))
    with pytest.raises(TypeError):
        component.snapshot_keep(
            cfg,
            session,
            container=HOST,
            workspace=str(ws),
            number=1,
            iteration=3,
            metric=110.0,
            change="change 3",
            intent="WIN",
        )
    with pytest.raises(TypeError, match="iteration"):
        component.snapshot_keep(cfg, session, component.Keep(number=1), container=HOST, workspace=str(ws))
    assert not (session / "keeps").exists()
    doc = component.snapshot_keep(
        cfg, session, component.Keep(1, 3, 110.0, "change 3", "WIN"), container=HOST, workspace=str(ws)
    )
    assert (doc["number"], doc["iteration"], doc["metric"]) == (1, 3, 110.0)
    assert doc["short_prompts"] == checked
    assert (session / "keeps" / "LATEST").read_text() == "0001"


def test_a_snapshot_that_fails_keeps_the_verdict_and_the_next_one_shows_the_gap(tmp_path, monkeypatch, capsys):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    root = _rev(ws)
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    real = component._copy_tables

    def full(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(snapshot_part, "_copy_tables", full)
    assert _keep(tmp_path, session, cfg, 1, 110.0)["decision"] == "KEEP" and _keeps(session) == 1
    assert "WARNING: KEEP snapshot not written: disk full" in capsys.readouterr().err
    assert sorted(p.name for p in (session / "keeps").iterdir()) == []  # no half, no temp
    monkeypatch.setattr(snapshot_part, "_copy_tables", real)
    k2 = _commit(ws, 2, {"serve.py": "x = 3\n"})
    assert _keep(tmp_path, session, cfg, 2, 120.0)["decision"] == "KEEP"
    _, doc = _snap(session, 2)
    assert (doc["number"], doc["previous"], doc["parent"], doc["commit"]) == (2, None, root, k2)


def test_the_outbox_is_the_configs(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    cfg["component"]["outbox"] = "out/snaps"
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    assert _keep(tmp_path, session, cfg, 1, 110.0)["decision"] == "KEEP"
    assert (session / "out" / "snaps" / "0001" / "keep.json").is_file() and not (session / "keeps").exists()


def test_standalone_writes_no_snapshot(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch, mode=None)
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    assert _keep(tmp_path, session, cfg, 1, 110.0)["decision"] == "KEEP" and _keeps(session) == 1
    assert not (session / "keeps").exists() and (session / "landed.patch").is_file()


# ── component.root: the commit the host gave, when the worktree has history behind it ──


def test_component_root_is_the_base_of_the_snapshot_and_both_patches(tmp_path, monkeypatch):
    # MB's worktree is its experiment repository at the branch's start commit, with the
    # session root and earlier merges behind it.
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    (ws / "serve.py").write_text("x = 2\n")
    (ws / "host_merge.py").write_text("merged = True\n")
    _git(ws, "add", "serve.py", "host_merge.py")
    _git(ws, "commit", "-q", "-m", "host: an earlier merge")
    start = _rev(ws)
    cfg["component"]["root"] = start
    commit = _commit(ws, 1, {"serve.py": "x = 3\n", "kernel.bin": BINARY})
    _keep(tmp_path, session, cfg, 1, 120.0)
    d, keep = _snap(session, 1)
    assert keep["root"] == start and keep["parent"] == start and keep["commit"] == commit
    for patch in (d / "served.patch", d / "change.patch", session / "landed.patch"):
        text = patch.read_text(errors="replace")
        assert "host_merge.py" not in text and "x = 2" in text, patch  # from the start, not the first commit
        _applies(tmp_path, ws, patch, start, commit)


def test_a_malformed_component_root_is_a_config_error():
    cfg = {"mode": "component", "docker_container": HOST, "component": {"seconds": 60, "root": "main"}}
    assert any("component.root must be a commit sha" in e for e in component.config_errors(cfg))
    cfg["component"]["root"] = "0123abc"
    assert component.config_errors(cfg) == []


def test_a_component_root_the_workspace_lacks_is_refused(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    cfg["server_flags"] = "--a 1"
    cfg["component"]["root"] = "0" * 40
    assert any("is not a commit of the workspace" in r for r in component.refusals(cfg, env={}))
    cfg["component"]["root"] = _rev(ws)
    assert component.refusals(cfg, env={}) == []


def test_without_component_root_the_first_commit_stays_the_base(tmp_path, monkeypatch):
    from arbor.execute.workspace import base_commit

    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    first = _rev(ws)
    _commit(ws, 1, {"serve.py": "x = 9\n"})
    assert base_commit(HOST, str(ws), cfg) == first
    assert base_commit(HOST, str(ws), {"component": {"root": _rev(ws)}}) == first  # standalone ignores it


# ── component.seconds 0: MB's "no end" (agent_onboarding.py), so the deadline decides ──


def test_seconds_zero_is_no_bound_and_the_deadline_decides(tmp_path):
    cfg = {
        "mode": "component",
        "docker_container": HOST,
        "session_root": str(tmp_path),
        "server_flags": "--a 1",
        "component": {"seconds": 0, "deadline": 1793244000},
    }
    assert component.config_errors(cfg) == [] and component.refusals(cfg, env={}) == []
    got = component.resolve_deadline(cfg, tmp_path, now=1.0)
    assert got["deadline_epoch"] == 1793244000.0 and got["source"] == "deadline"


def test_seconds_zero_alone_is_still_no_deadline():
    cfg = {"mode": "component", "docker_container": HOST, "component": {"seconds": 0}}
    assert component.config_errors(cfg) == []
    assert any("needs a deadline" in r for r in component.refusals(cfg, env={}))
    for bad in (-5, False, "60"):
        cfg["component"]["seconds"] = bad
        assert any("component.seconds must be a positive number" in e for e in component.config_errors(cfg)), bad


# ── what the GPU test's preparation found ──


def test_gpu_ids_may_be_a_list_or_a_string():
    # A host's manifest may write a list; `.split(",")` on one crashed every iteration.
    for value in ("4,5,6,7", [4, 5, 6, 7], ["4", "5", "6", "7"], " 4, 5,6 ,7 "):
        assert component.gpu_list(value) == [4, 5, 6, 7], value
    for value in ("", None, []):
        assert component.gpu_list(value) is None


def test_the_seeded_workspace_config_has_no_gpu_masks_in_component_mode():
    env = {"ROCR_VISIBLE_DEVICES": "0,1,2,3", "HIP_VISIBLE_DEVICES": "0", "VLLM_X": "1"}
    comp = {"mode": "component", "component": {"seconds": 60}, "server_env": env}
    assert component.seed_env(comp) == {"VLLM_X": "1"}
    assert component.seed_env({"server_env": env}) == env  # standalone as before


def test_correctness_is_capped_below_the_packs_timeout(tmp_path):
    from arbor.execute.bench import run_correctness

    script = tmp_path / "correctness.sh"
    script.write_text('sleep 5; echo \'{"passed": true, "score": 1.0}\' > "$CORRECTNESS_OUTPUT"\n')
    cfg = {"docker_container": HOST, "correctness_script": str(script), "bench_timeout": 600}
    got = run_correctness(cfg, tmp_path / "i1", cap=1)
    assert got["passed"] is False and got["capped"] == 1
    script.write_text('echo \'{"passed": true, "score": 1.0}\' > "$CORRECTNESS_OUTPUT"\n')
    assert run_correctness(cfg, tmp_path / "i2", cap=1)["passed"] is True
    assert "capped" not in run_correctness(cfg, tmp_path / "i3", cap=900)  # the pack's own bound


def test_a_correctness_run_cut_off_by_its_phase_is_not_measured(tmp_path, monkeypatch):
    from arbor.execute import bench

    caps = []

    def capped(config, session_dir, extra_env=None, cap=None):
        caps.append(cap)
        return {"passed": False, "score": 0.0, "error": "correctness script timed out", "capped": 7}

    monkeypatch.setattr(bench, "run_correctness", capped)
    r, state, _, ws = _component_iteration(tmp_path, monkeypatch, "nobody", correctness=5)
    assert r["decision"] == "INVALID" and "correctness phase timed out after 7 s" in r["reason"]
    assert 299 <= caps[0] <= 300  # its cap, well inside the deadline
    assert state.invalid_streak == 1 and (ws / "serve.py").read_text() == "x = 2\n"


# ── slice 3: the short-prompt check at a KEEP (arbor/measure/short_prompts.py) ──


def _sp_check(monkeypatch, rec):
    from arbor.measure import short_prompts as sp

    calls = []

    def fake(config, session_dir, iter_dir, *, relaunch, probe_seconds):
        calls.append((Path(iter_dir).name, probe_seconds()))
        Path(iter_dir).mkdir(parents=True, exist_ok=True)
        (Path(iter_dir) / "short_prompts_check.json").write_text(json.dumps(rec))
        return rec

    monkeypatch.setattr(sp, "check_keep", fake)
    return calls


def test_a_short_prompt_defect_turns_the_keep_into_a_revert(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    calls = _sp_check(
        monkeypatch,
        {
            "verdict": "defect",
            "differ": 9,
            "compared": 64,
            "floor": 0,
            "reason": "the tree's two processes disagree on 9 of 64",
        },
    )
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    r = _keep(tmp_path, session, cfg, 1, 120.0)
    assert r["decision"] == "REVERT" and "short prompts: the tree's two processes" in r["critic_reason"]
    assert calls and calls[0][0] == "iter_1" and 590 <= calls[0][1] <= 600  # its 10-minute cap
    assert _keeps(session) == 0 and not (session / "keeps").exists()
    assert (ws / "serve.py").read_text() == "x = 1\n"  # reverted


def test_a_passed_check_rides_in_the_snapshot(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    _sp_check(
        monkeypatch,
        {
            "verdict": "floor",
            "differ": 0,
            "compared": 64,
            "floor": 0,
            "reason": "the session's first KEEP",
            "first_difference": {},
        },
    )
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    assert _keep(tmp_path, session, cfg, 1, 120.0)["decision"] == "KEEP"
    d, keep = _snap(session, 1)
    assert keep["short_prompts"] == {
        "verdict": "floor",
        "differ": 0,
        "compared": 64,
        "floor": 0,
        "reason": "the session's first KEEP",
    }
    assert json.loads((d / "short_prompts.json").read_text())["verdict"] == "floor"


def test_a_check_that_did_not_run_leaves_the_keep_and_says_why(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    _sp_check(monkeypatch, {"verdict": "not_run", "reason": "no time is left before the deadline"})
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    assert _keep(tmp_path, session, cfg, 1, 120.0)["decision"] == "KEEP"
    d, keep = _snap(session, 1)
    assert keep["short_prompts"]["verdict"] == "not_run" and not (d / "short_prompts.json").exists()


def test_standalone_never_runs_the_short_prompt_check(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch, mode=None)
    calls = _sp_check(monkeypatch, {"verdict": "defect", "reason": "x"})
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    assert _keep(tmp_path, session, cfg, 1, 120.0)["decision"] == "KEEP" and calls == []


# ── v0.9.1: every KEEP's full GSM8K, and S4's switches ──

GSM8K = Policy(accuracy_gate=True)
OSK = 'import os\nx = os.environ.get("HL_OSK_DECODE", "0") == "1"\n'


def _full_set(monkeypatch, score):
    """accuracy.measure, faked: the score it reads, its record where the snapshot looks."""
    from arbor.measure import accuracy as acc

    calls = []

    def fake(config, iter_dir, by, tolerance, how=acc.DEFAULT_HOW):
        calls.append(by)
        rec = {
            "triggered": True,
            "by": by,
            "score": score,
            "measurable": True,
            "error": None,
            "golden": 0.945,
            "source": acc.ROOT_SOURCE,
            "tolerance": tolerance,
        }
        d = Path(how.out_dir) if how.out_dir else Path(iter_dir) / "accuracy"
        d.mkdir(parents=True, exist_ok=True)
        (d / acc.ACCURACY_FILE).write_text(json.dumps(rec))
        return rec

    monkeypatch.setattr(acc, "measure", fake)
    return calls


def _switch_check(monkeypatch, verdict, reasons=()):
    from arbor.measure import switches as sw

    calls = []

    def fake(config, iter_dir, found, rule, harness):
        calls.append((found, rule.gsm8k))
        rec = {"switches": found, "verdict": verdict, "reasons": list(reasons)}
        sw.save(iter_dir, rec)
        return rec

    monkeypatch.setattr(sw, "check", fake)
    return calls


def test_component_mode_holds_every_keep_to_the_full_gsm8k(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    _sp_check(monkeypatch, {"verdict": "not_run", "reason": "x"})
    calls = _full_set(monkeypatch, 0.944)
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    assert _keep(tmp_path, session, cfg, 1, 120.0, policy=GSM8K)["decision"] == "KEEP"
    assert calls == [["a KEEP in component mode"]]
    _, keep = _snap(session, 1)
    assert keep["accuracy"]["score"] == 0.944 and keep["accuracy"]["by"] == ["a KEEP in component mode"]


def test_a_keep_below_the_roots_score_is_a_revert(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    _full_set(monkeypatch, 0.0)
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    r = _keep(tmp_path, session, cfg, 1, 120.0, policy=GSM8K)
    assert r["decision"] == "REVERT" and "accuracy: 0.0 < 0.945" in r["critic_reason"] + r.get("reason", "")


def test_only_an_arm_the_gate_would_keep_pays_for_the_full_set(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    calls = _full_set(monkeypatch, 0.944)
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    assert _keep(tmp_path, session, cfg, 1, 90.0, policy=GSM8K)["decision"] == "REVERT" and calls == []


@pytest.mark.parametrize("mode, env", [(None, {}), ("component", {"SGLANG_SIMULATE_ACC_LEN": "3.61"})])
def test_not_standalone_nor_a_launch_that_simulates_acceptance(tmp_path, monkeypatch, mode, env):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch, mode=mode)
    _sp_check(monkeypatch, {"verdict": "not_run", "reason": "x"})
    calls = _full_set(monkeypatch, 0.0)
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    cfg["server_env"] = env
    assert _keep(tmp_path, session, cfg, 1, 120.0, policy=GSM8K)["decision"] == "KEEP" and calls == []


def test_an_undeclared_switch_turns_the_keep_into_a_revert(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    calls = _switch_check(monkeypatch, "pass")
    _commit(ws, 1, {"serve.py": OSK})
    r = _keep(tmp_path, session, cfg, 1, 120.0)
    assert r["decision"] == "REVERT" and calls == []
    assert "S4: the change starts to read HL_OSK_DECODE" in r["critic_reason"] + r.get("reason", "")
    assert json.loads((session / "iter_1" / "switches" / "switches.json").read_text())["verdict"] == "fail"


def test_a_declared_switch_is_served_on_and_rides_in_the_snapshot(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    _sp_check(monkeypatch, {"verdict": "not_run", "reason": "x"})
    calls = _switch_check(monkeypatch, "pass")
    _commit(ws, 1, {"serve.py": OSK})
    r = _keep(tmp_path, session, cfg, 1, 120.0, output="DONE: osk, off\nSWITCH: HL_OSK_DECODE=1")
    assert r["decision"] == "KEEP" and calls == [({"HL_OSK_DECODE": "1"}, False)]
    _, keep = _snap(session, 1)
    assert keep["switches"] == {"switches": {"HL_OSK_DECODE": "1"}, "verdict": "pass", "reasons": []}
    assert json.loads((session / "switches.json").read_text())["HL_OSK_DECODE"]["verdict"] == "pass"


def test_a_switch_that_fails_served_on_or_lands_on_is_a_revert(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    _switch_check(monkeypatch, "fail", ["accuracy with HL_OSK_DECODE on: 0.0 < 0.945 − 0.015"])
    _commit(ws, 1, {"serve.py": OSK})
    r = _keep(tmp_path, session, cfg, 1, 120.0, output="DONE: osk\nSWITCH: HL_OSK_DECODE=1")
    assert r["decision"] == "REVERT" and not (session / "switches.json").exists()
    arm = {"server_env": {"VLLM_X": "1", "HL_OSK_DECODE": "1"}, "server_flags": "--a 1"}
    _commit(ws, 2, {"serve.py": OSK + "y = 1\n", "arbor/config.json": json.dumps(arm)})
    r = _keep(tmp_path, session, cfg, 2, 120.0, output="DONE: osk on\nSWITCH: HL_OSK_DECODE=1")
    assert r["decision"] == "REVERT"
    assert "HL_OSK_DECODE is not off by default: the arm sets HL_OSK_DECODE=1" in r["critic_reason"] + r.get(
        "reason", ""
    )


def test_the_iterations_probe_runs_after_a_passed_correctness(tmp_path, monkeypatch):
    from arbor.execute import bench
    from arbor.measure import short_prompts as sp

    probes = []
    monkeypatch.setattr(
        bench, "run_correctness", lambda config, d, extra_env=None, cap=None: {"passed": True, "score": 1.0}
    )
    monkeypatch.setattr(
        sp,
        "probe_iteration",
        lambda config, s, d, seconds: probes.append((Path(d).name, seconds)) or {"answered": 64, "prompts": 64},
    )
    _sp_check(monkeypatch, {"verdict": "not_run", "reason": "test"})
    _component_iteration(tmp_path, monkeypatch, "nobody")
    assert probes and probes[0][0] == "iter_1" and 590 <= probes[0][1] <= 600


# ── component.plan: this campaign's share of the host's directions ──

PLAN = [
    {"id": "m-attn", "kind": "increment", "title": "attention decode path", "rank": 1},
    {"id": "m-moe", "kind": "increment", "title": "MoE GEMM tables", "rank": 2, "ceiling": "3%"},
]


def _plan_cfg(tmp_path, plan=PLAN):
    cfg, root, session, ws = _world(tmp_path)
    doc = json.loads(cfg.read_text())
    doc["component"]["plan"] = plan
    cfg.write_text(json.dumps(doc))
    return cfg, root, session, doc


@pytest.mark.parametrize(
    "plan, error",
    [
        ([], "must be a non-empty list"),
        ([{"id": "attn", "kind": "increment", "title": "x"}], "is not a map ID"),
        ([{"id": "m-a", "kind": "increment"}], "no title"),
        ([{"id": "m-a", "kind": "increment", "title": "x", "status": "done", "why": "y"}], "a plan gives open"),
        (
            [{"id": "m-a", "kind": "increment", "title": "x"}, {"id": "m-a", "kind": "rewrite", "title": "y"}],
            "appears twice",
        ),
        ("/no/such/plan.json", "cannot be read"),
    ],
)
def test_a_bad_plan_is_a_config_error(tmp_path, plan, error):
    _, _, _, doc = _plan_cfg(tmp_path, plan)
    assert any(error in e for e in component.config_errors(doc)), component.config_errors(doc)


def test_the_plan_seeds_a_lane_of_the_hosts_directions_once(tmp_path):
    from arbor import directions

    _, _, session, doc = _plan_cfg(tmp_path)
    assert component.config_errors(doc) == []
    assert "works 2 directions (m-attn, m-moe)" in component.seed_plan(doc, session)
    m, err = directions.load(session)
    assert err is None and directions.is_lane(m) and m["lane"]["kind"] == "host-plan"
    assert [(d["id"], d["status"], d["kind"]) for d in m["directions"]] == [
        ("m-attn", "open", "increment"),
        ("m-moe", "open", "increment"),
    ]
    assert "kept the map" in component.seed_plan(doc, session)  # a resume keeps it
    text = directions.render(m)
    assert "The host's plan — 0 of 2 directions closed" in text and "`m-moe`" in text
    assert "ceiling 3%" in text and "DIRECTIONS line is refused" in text


def test_the_plan_may_be_a_file(tmp_path):
    from arbor import directions

    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"directions": PLAN, "source": "split 1 of 2"}))
    _, _, session, doc = _plan_cfg(tmp_path, str(plan))
    assert component.config_errors(doc) == [] and component.seed_plan(doc, session)
    assert len(directions.load(session)[0]["directions"]) == 2


def test_a_hosts_plan_refuses_a_map_and_sends_additions_to_the_host(tmp_path):
    from arbor import directions

    _, _, session, doc = _plan_cfg(tmp_path)
    component.seed_plan(doc, session)
    restate = 'DIRECTIONS: [{"id": "m-new", "kind": "increment", "title": "mine"}]'
    events = directions.apply_output(directions.Run(None, None, session), restate, 1)
    assert any(not e["ok"] and "DIRECTIONS" in e["error"] for e in events)
    add = 'DIRECTION: {"id": "m-kv", "kind": "increment", "title": "KV cache layout"}'
    directions.apply_output(directions.Run(None, None, session), add, 2)
    m = directions.load(session)[0]
    assert [d["id"] for d in m["directions"]] == ["m-attn", "m-moe"]
    assert [p["id"] for p in m["proposals"]] == ["m-kv"]
    assert "Proposed to the host: `m-kv`" in directions.render(m)


def test_closing_every_direction_of_the_plan_stops_the_campaign(tmp_path):
    from arbor import directions

    cfg, root, session, doc = _plan_cfg(tmp_path)
    component.seed_plan(doc, session)
    m = directions.load(session)[0]
    for d in m["directions"]:
        d.update(status="killed", why="below the floor on this node", closed_at=3)
    directions.save(session, m)
    campaign = load_campaign(cfg, root)
    assert directions.advance(campaign, CampaignState(metric_name="tput"), session) == "stop"
    assert (session / "STOP").exists() and (session / directions.LANE_FILE).exists()


def test_run_start_seeds_the_plan_and_standalone_ignores_it(tmp_path):
    from arbor import directions

    cfg, _, session, doc = _plan_cfg(tmp_path)
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0
    run = component.Run(doc, session)
    run.exit_after = None
    run.start()
    try:
        assert directions.is_lane(directions.load(session)[0])
    finally:
        run.close()
    other = tmp_path / "standalone"
    standalone = {k: v for k, v in doc.items() if k != "mode"}
    assert component.seed_plan(standalone, other) is None and not (other / directions.FILE).exists()


# ── the host's dossier pass: component.stop_at "map", component.profile ───────
# One Arbor writes the dossier and its map, the
# host splits the map among several Arbors (python3 -m arbor.directions split).


def _dossier_world(tmp_path, **overrides):
    """_world with the dossier skill in its pack, so map rounds run: (config, root, session, ws)."""
    cfg, root, session, ws = _world(tmp_path, **overrides)
    (root / "packs" / "serve-pack" / "pack.yaml").write_text(yaml.dump({**SERVE_PACK, "skills": ["dossier-v1"]}))
    skill = root / ".claude" / "skills" / "dossier-v1" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("# dossier\n")
    return cfg, root, session, ws


MAP = [
    {"id": "m-attn", "kind": "increment", "title": "attention decode", "rank": 1},
    {"id": "m-moe", "kind": "increment", "title": "MoE GEMM tables", "rank": 2},
]


@pytest.mark.parametrize(
    "raw,error",
    [
        ({"stop_at": "plan"}, "component.stop_at is 'plan', not one of map"),
        ({"stop_at": "map", "plan": MAP}, "a dossier pass takes no plan"),
        ({"profile": 7}, "component.profile must be a string"),
        ({"stop_at": "map", "profile": "/p.json"}, None),
    ],
)
def test_stop_at_and_profile_are_checked(raw, error):
    errors = component.config_errors({"mode": "component", "component": {**BLOCK, **raw}})
    assert errors == [] if error is None else any(error in e for e in errors), errors


def test_only_a_component_run_stops_at_its_map():
    assert component.stops_at_map({"mode": "component", "component": {"stop_at": "map"}})
    assert not component.stops_at_map({"component": {"stop_at": "map"}})  # standalone
    assert not component.stops_at_map({"mode": "component", "component": {}})


def test_a_dossier_pass_ends_mapped_once_its_map_is_set(tmp_path, monkeypatch, capsys):
    from arbor import directions

    ran: list = []
    _fake_iterations(monkeypatch, ran)
    stub = driver.run_iteration

    def writes_the_map_on_2(config_path, arbor_root, session_dir, iteration):
        out = stub(config_path, arbor_root, session_dir, iteration)
        if iteration == 2:  # the bootstrap's DIRECTIONS list: pending until the next begin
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
    cfg, _, session, _ = _dossier_world(tmp_path, component={**BLOCK, "stop_at": "map"})
    assert _run(cfg, "--max-iters", "5") == 0
    assert ran == [1, 2]  # no iteration works the map
    rec = _exit(session)
    assert rec["reason"] == "mapped" and "2 open directions (m-attn, m-moe)" in rec["detail"]
    doc, _ = directions.load(session)
    assert doc["phase"] == "active" and doc["pending"] is None and doc["map_round"] == 1
    # The map is what the host splits.
    assert (
        directions.main(
            ["split", str(directions.map_path(session)), "--shares", "2", "--out", str(tmp_path / "shares")]
        )
        == 0
    )
    assert json.loads((tmp_path / "shares" / "share-2.json").read_text())["directions"][0]["id"] == "m-moe"


def test_a_resumed_dossier_pass_whose_map_is_set_exits_at_once(tmp_path, monkeypatch):
    from arbor import directions

    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _dossier_world(tmp_path, component={**BLOCK, "stop_at": "map"})
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0
    doc = directions.new_doc()
    doc.update(phase="active", map_round=1, directions=[dict(e, status="open") for e in MAP])
    directions.save(session, doc)
    assert _run(cfg, "--max-iters", "3") == 0
    assert ran == [] and _exit(session)["reason"] == "mapped"


def test_a_dossier_pass_without_map_rounds_is_refused(tmp_path, capsys, monkeypatch):
    # The test pack has no dossier skill, so no map rounds: it would never write a map.
    err, session = _refused(tmp_path, capsys, monkeypatch, component={**BLOCK, "stop_at": "map"})
    assert "needs map rounds" in err and any("dossier skill" in r for r in _only_the_refusal(session))


def test_a_packs_results_dir_runs_only_with_the_flag(tmp_path, capsys, monkeypatch):
    # Refused at start (exit 2) with why and how to opt in; --allow-pack-results runs it, warned.
    cfg, root, session, _ = _world(tmp_path)
    (root / "packs" / "serve-pack" / "results").mkdir()
    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    assert _run(cfg) == component.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "results/ inside the pack is refused by default" in err and "--allow-pack-results" in err
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    assert _run(cfg, "--max-iters", "1", "--allow-pack-results") == 0 and ran == [1]
    err = capsys.readouterr().err
    assert "WARNING: --allow-pack-results: keeping" in err and "A pack is the contract" in err


def test_a_dossier_pass_whose_policy_turns_map_rounds_off_is_refused(tmp_path, capsys, monkeypatch):
    cfg, _, session, _ = _dossier_world(tmp_path, policy={"map_rounds": 0}, component={**BLOCK, "stop_at": "map"})
    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    assert _run(cfg) == component.EXIT_REFUSED
    assert "needs map rounds" in capsys.readouterr().err


def test_the_dossier_pass_and_the_hosts_profile_go_into_the_prompt(tmp_path, monkeypatch):
    profile = tmp_path / "op_shares.json"
    profile.write_text('{"shares": {"attention": 0.41, "moe": 0.33}}\n')
    prompts, _ = _prompts(tmp_path, monkeypatch, component={**BLOCK, "stop_at": "map", "profile": str(profile)})
    agent = prompts["agent"]
    i_pass, i_prof = agent.index("## The host's dossier pass"), agent.index("## The host's profile")
    assert i_pass < i_prof < agent.index("## HARD CONSTRAINTS")
    assert "This run is mb-test's dossier pass" in agent and "LEARN only" in agent
    assert f'From `{profile}`:\n\n{{"shares": {{"attention": 0.41, "moe": 0.33}}}}' in agent
    assert "op_shares" not in prompts["server"] + prompts["bench"]


def test_the_hosts_profile_is_never_fatal(tmp_path):
    profile = tmp_path / "missing.json"
    cfg = {"mode": "component", "component": {"profile": str(profile)}}
    assert "could not be read this iteration" in component.profile_block(cfg)
    assert "Profile on your own." in component.profile_block(cfg)
    profile.write_text("")
    assert "is empty. Profile on your own." in component.profile_block(cfg)
    assert component.profile_block({"mode": "component", "component": {}}) == ""
    assert component.dossier_pass_block({"mode": "component", "component": {}}) == ""


def test_an_aborted_harness_exits_as_aborted_with_its_message(tmp_path, monkeypatch):
    # A host's run: agent starts that could not reach the gateway wrote ABORTED.md,
    # and the exit record said `done`, which a host reads as a finished run.
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path)
    session.mkdir(parents=True)
    (session / "ABORTED.md").write_text(
        "# Harness failure\n\n3 consecutive not-measured iterations — the harness is broken, "
        "not the campaign. Last: agent did not run: API Error: Couldn't connect through your "
        "proxy (ERR_PROXY_TUNNEL)\n"
    )
    assert _run(cfg) == 0 and ran == []
    rec = _exit(session)
    assert rec["reason"] == "aborted"
    assert "3 consecutive not-measured" in rec["detail"] and "ERR_PROXY_TUNNEL" in rec["detail"]
    assert "#" not in rec["detail"]


def test_a_run_whose_model_cannot_be_reached_exits_3_and_the_host_resumes_it(tmp_path, monkeypatch):
    # A host's run: a gateway outage longer than the agents' retries ended a long run, and
    # an exit 0 retires Arbor's branch in MB. Exit 3 is a crash to MB, which resumes it.
    cfg, _, session, _ = _world(tmp_path)

    def unreachable(config_path, arbor_root, session_dir, iteration):
        p = Path(session_dir) / "session.json"
        s = CampaignState.load(p)
        s.iteration, s.invalid_streak = iteration, 3
        s.save(p)
        (Path(session_dir) / "ABORTED.md").write_text(
            f"{component.UNREACHABLE_HEAD}\n\nThe model could not be reached: API Error: Couldn't "
            "connect through your proxy (ERR_PROXY_TUNNEL)\n3 consecutive not-measured iterations "
            "— the harness is broken, not the campaign. Last: agent did not run\n"
        )
        return {"decision": "INVALID", "change": "x", "metric": None}

    monkeypatch.setattr("arbor.driver.run_iteration", unreachable)
    assert _run(cfg) == component.EXIT_UNREACHABLE
    rec = _exit(session)
    assert rec["reason"] == "unreachable"
    assert rec["detail"].startswith("The model could not be reached:") and "ERR_PROXY_TUNNEL" in rec["detail"]

    # The resumed run: that ABORTED.md goes aside, the streak starts again, the loop runs.
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    assert _run(cfg, "--max-iters", "2") == 0 and ran == [2]
    assert not (session / "ABORTED.md").exists()
    assert len(list(session.glob("ABORTED-unreachable-*.md"))) == 1
    assert CampaignState.load(session / "session.json").invalid_streak == 0
    assert _exit(session)["reason"] == "done"


def test_an_iteration_that_fails_the_same_way_ends_the_run_with_its_traceback(tmp_path, monkeypatch, capsys):
    # A ledger field of the wrong type raised in every iteration's cmd_begin, and the
    # driver retried it every 30 s, over and over, printing one line each; MB saw a running branch.
    cfg, _, session, _ = _world(tmp_path)
    calls: list = []

    def broken(config_path, arbor_root, session_dir, iteration):
        calls.append(iteration)
        if len(calls) > 2 * driver.SAME_FAILURE_LIMIT:
            raise KeyboardInterrupt  # the bound, should the run not end by itself
        raise TypeError("unsupported operand type(s) for /: 'str' and 'int'")

    monkeypatch.setattr("arbor.driver.run_iteration", broken)
    assert _run(cfg) == 0
    # Each failure is booked NOT MEASURED under its own number, so the unmeasured streak ends the run at three.
    assert calls == [1, 2, 3]
    rec = _exit(session)
    assert (rec["reason"], rec["cause"], rec["by"]) == ("aborted", "harness_error", "harness")
    assert "3 consecutive not-measured iterations" in rec["detail"]
    assert "TypeError: unsupported operand" in rec["detail"]
    assert "Traceback (most recent call last)" in (session / "ABORTED.md").read_text()
    assert capsys.readouterr().err.count("Traceback (most recent call last)") == 1  # the first failure's
    booked = [r for r in json.loads((session / "session.json").read_text())["lessons"] if r.get("verdict")]
    assert [(r["iteration"], r["verdict"], r["cause"]) for r in booked] == [
        (n, "NO_CANDIDATE", "harness_error") for n in (1, 2, 3)
    ]


def test_what_a_failed_iteration_says_of_its_error_is_redacted_wherever_it_is_said(tmp_path, monkeypatch, capsys):
    """Arbor's own code raising can carry the words of the agent's client, which is given the gateway's key. The line
    of the failure, the printed traceback, each row's reason, ABORTED.md and the exit record hold those words only
    through the engine's redaction: no file of the session and no output holds the value."""
    from arbor import checkpoints

    cfg, _, session, _ = _world(tmp_path)
    shaped = "api_key=" + "k" * 32
    calls: list = []

    def broken(config_path, arbor_root, session_dir, iteration):
        calls.append(iteration)
        if len(calls) > 2 * driver.SAME_FAILURE_LIMIT:
            raise KeyboardInterrupt  # the bound, should the run not end by itself
        raise RuntimeError("the gateway refused " + shaped)

    monkeypatch.setattr("arbor.driver.run_iteration", broken)
    assert _run(cfg) == 0
    assert calls == [1, 2, 3]

    out, err = capsys.readouterr()
    assert shaped not in out and shaped not in err
    assert "[arbor] Iteration failed: the gateway refused" in out and checkpoints.REDACTED in out
    assert err.count("Traceback (most recent call last)") == 1 and checkpoints.REDACTED in err
    holds = sorted(
        str(f.relative_to(session))
        for f in session.rglob("*")
        if f.is_file() and shaped in f.read_text(encoding="utf-8", errors="replace")
    )
    assert holds == [], "no file of the session holds the value"
    aborted = (session / "ABORTED.md").read_text()
    assert "Traceback (most recent call last)" in aborted and checkpoints.REDACTED in aborted
    assert "RuntimeError: the gateway refused" in _exit(session)["detail"]
    booked = [r for r in json.loads((session / "session.json").read_text())["lessons"] if r.get("verdict")]
    assert len(booked) == 3 and all(
        r["reason"].startswith("Arbor's own code raised before iteration") and checkpoints.REDACTED in r["reason"]
        for r in booked
    )


def test_a_different_failure_or_a_pass_starts_the_count_again(tmp_path):
    import types

    s = types.SimpleNamespace(failures={"last": "", "count": 0}, session_dir=tmp_path)
    for _ in range(driver.SAME_FAILURE_LIMIT - 1):
        driver._same_failure(s, 2, ValueError("a"))
    driver._same_failure(s, 2, ValueError("b"))
    assert s.failures == {"last": "ValueError: b", "count": 1}
    assert not (tmp_path / "ABORTED.md").exists()


def test_only_an_unreachable_abort_is_moved_aside(tmp_path):
    assert component.clear_unreachable(tmp_path) is None  # none at all
    (tmp_path / "ABORTED.md").write_text("# Harness failure\n\nbench never ran\n")
    assert component.clear_unreachable(tmp_path) is None
    assert (tmp_path / "ABORTED.md").exists()
    (tmp_path / "ABORTED.md").write_text(f"{component.UNREACHABLE_HEAD}\n\nx\n")
    assert component.clear_unreachable(tmp_path, now=0) == "ABORTED-unreachable-19700101T000000Z.md"
    assert not (tmp_path / "ABORTED.md").exists()


# ── start checks: an empty server_flags, a framework extension that does not import ──


def _comp_cfg(tmp_path, **extra):
    cfg = {
        "mode": "component",
        "docker_container": HOST,
        "framework": "vllm",
        "session_root": str(tmp_path / "s"),
        "server_flags": "--a 1",
        "component": {"seconds": 60},
    }
    cfg.update(extra)
    return cfg


def test_an_empty_server_flags_is_refused(tmp_path):
    for flags in ("", "   ", None):
        cfg = _comp_cfg(tmp_path, server_flags=flags)
        assert any("needs server_flags" in r for r in component.refusals(cfg, env={}))
    assert not any("server_flags" in r for r in component.refusals(_comp_cfg(tmp_path), env={}))


def _fake_vllm(root: Path, ext_ok: bool) -> Path:
    """A `vllm` package whose `_C` imports, or raises as a source-only tree's does."""
    pkg = root / "vllm"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    if ext_ok:
        (pkg / "_C.py").write_text("")
    else:
        (pkg / "_C.py").write_text("raise ImportError('libtorch_hip.so: cannot open shared object file')\n")
    return root


def test_a_source_only_framework_tree_is_refused(tmp_path):
    import os

    tree = _fake_vllm(tmp_path / "tree", ext_ok=False)
    env = {**os.environ, "PYTHONPATH": str(tree)}
    refused = [r for r in component.refusals(_comp_cfg(tmp_path), env=env) if "vllm._C" in r]
    assert refused and "does not import" in refused[0] and "libtorch_hip.so" in refused[0]


def test_a_framework_tree_that_imports_is_accepted(tmp_path):
    import os

    tree = _fake_vllm(tmp_path / "tree", ext_ok=True)
    env = {**os.environ, "PYTHONPATH": str(tree)}
    assert not [r for r in component.refusals(_comp_cfg(tmp_path), env=env) if "vllm._C" in r]


def test_the_server_envs_pythonpath_is_the_one_checked(tmp_path):
    import os

    tree = _fake_vllm(tmp_path / "tree", ext_ok=False)
    cfg = _comp_cfg(tmp_path, server_env={"PYTHONPATH": str(tree)})
    assert [r for r in component.refusals(cfg, env=dict(os.environ)) if "vllm._C" in r]


def test_no_framework_package_at_all_refuses_nothing(tmp_path):
    import os

    env = {**os.environ, "PYTHONPATH": str(tmp_path / "empty")}
    assert not [r for r in component.refusals(_comp_cfg(tmp_path), env=env) if "_C" in r]


# ── the agent is told its turn's time ──


def test_the_turn_block_names_the_cap_and_the_time_left(tmp_path):
    cfg = {
        "mode": "component",
        "docker_container": HOST,
        "session_root": str(tmp_path),
        "component": {"seconds": 36000, "phase_minutes": {"agent": 30}},
    }
    component.resolve_deadline(cfg, tmp_path, now=1000.0)  # deadline at 37000
    text = component.turn_block(cfg, tmp_path, now=1000.0)
    assert "at most 30 min" in text and "deadline is in 600 min" in text
    assert "tuning sweep" in text
    # Near the deadline the cap shrinks to what is left, less the margin.
    near = component.turn_block(cfg, tmp_path, now=37000.0 - 600)
    assert "at most 7 min" in near and "deadline is in 10 min" in near


def test_standalone_gets_no_turn_block(tmp_path):
    assert component.turn_block({"docker_container": HOST, "session_root": str(tmp_path)}, tmp_path) == ""


# ── the host's base launch (arbor/base_launch.py) ─────────────────────────────


def _base_record(tmp_path: Path, args: list) -> str:
    from arbor import base_launch

    path = tmp_path / "base_launch.json"
    path.write_text(
        json.dumps(
            {
                "schema": base_launch.SCHEMA,
                "entrypoint": ["vllm", "serve"],
                "args": args,
                "env": {"VLLM_X": "1"},
                "digest": "sha256:d",
                "runner_owned": {"args": ["--port"], "env": ["HIP_VISIBLE_DEVICES"]},
            }
        )
    )
    return str(path)


def test_a_launch_that_is_not_the_hosts_base_is_refused_before_any_gpu_work(tmp_path, monkeypatch):
    from arbor import base_launch

    ran: list = []
    _fake_iterations(monkeypatch, ran)
    record = _base_record(tmp_path, ["--tensor-parallel-size", "1", "--a", "2"])
    cfg, _, session, _ = _world(tmp_path, component={**BLOCK, "base_launch": {"path": record, "digest": "sha256:d"}})
    assert _run(cfg, "--max-iters", "1") == component.EXIT_REFUSED
    assert ran == []
    reasons = json.loads((session / component.REFUSED_FILE).read_text())["reasons"]
    assert (
        "the launch differs from the host's base launch: the flag --a 1 is in Arbor's launch, not in the host's"
        in reasons
    )
    host = json.loads((session / base_launch.HOST_LAUNCH_FILE).read_text())
    assert host["same"] is False and host["base_launch"]["digest"] == "sha256:d"


def test_the_hosts_base_launch_passes_and_the_run_goes_on(tmp_path, monkeypatch):
    from arbor import base_launch

    ran: list = []
    _fake_iterations(monkeypatch, ran)
    record = _base_record(tmp_path, ["--a", "1", "--tensor-parallel-size", "1", "--port", "9"])
    cfg, _, session, _ = _world(tmp_path, component={**BLOCK, "base_launch": {"path": record, "digest": "sha256:d"}})
    assert _run(cfg, "--max-iters", "1") == 0 and ran == [1]
    assert json.loads((session / base_launch.HOST_LAUNCH_FILE).read_text())["same"] is True

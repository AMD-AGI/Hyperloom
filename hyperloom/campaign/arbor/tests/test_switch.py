# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The switch: `python3 -m arbor run --config C` on a campaign's own config starts the launcher (arbor/driver.py
``launches``), in the default split and with ``--split workers``; a host's config, ``--split processes`` and
``ARBOR_STANDALONE=1`` keep the driver's own path."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from arbor import driver, launcher, master


def _config(tmp_path, **over):
    doc = {
        "pack": "serving",
        "identity": "t",
        "goal": "g",
        "docker_container": "c1",
        "workspace_root": "/ws",
        "session_root": str(tmp_path / "s"),
        "time_budget_minutes": 90,
        **over,
    }
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(doc))
    return str(path)


@pytest.fixture
def seen(monkeypatch):
    """Where a run went: the launcher (its arguments) or the driver's own path (``master.prepare``)."""
    got = SimpleNamespace(launcher=None, own=0)
    monkeypatch.setattr(launcher, "main", lambda argv=None: got.__setattr__("launcher", list(argv)) or 11)

    def prepare(args, held):
        got.own += 1
        return 7

    monkeypatch.setattr(master, "prepare", prepare)
    monkeypatch.delenv(driver.STANDALONE_ENV, raising=False)
    return got


def test_a_campaigns_own_config_goes_to_the_launcher_with_the_commands_arguments(tmp_path, seen, capsys):
    config = _config(tmp_path)
    assert driver.main(["--config", config, "--max-iters", "2", "--no-review-gate"]) == 11, "the launcher's code"
    assert seen.launcher == ["--config", config, "--max-iters", "2", "--no-review-gate"] and seen.own == 0
    said = capsys.readouterr().err
    assert "runs under Arbor's launcher" in said and "ARBOR_STANDALONE=1" in said
    driver.main(["--config", config, "--split", "loop", "--cooldown", "5"])
    assert seen.launcher == ["--config", config, "--cooldown", "5"], "--split loop is this command's own"
    driver.main(["--split=loop", "--config", config])
    assert seen.launcher == ["--config", config]


@pytest.mark.parametrize("env", ["1", "true", "on"])
def test_arbor_standalone_keeps_the_run_in_this_process(tmp_path, seen, monkeypatch, env):
    monkeypatch.setenv(driver.STANDALONE_ENV, env)
    assert driver.main(["--config", _config(tmp_path)]) == 7
    assert seen.launcher is None and seen.own == 1


def test_a_hosts_config_and_the_other_splits_keep_the_drivers_path(tmp_path, seen, monkeypatch):
    assert driver.main(["--config", _config(tmp_path, mode="component", component={"host": "h", "seconds": 60})]) == 7
    assert seen.launcher is None and seen.own == 1, "a host's run is its host's"
    assert driver.main(["--config", _config(tmp_path), "--exit-at-handover"]) == 7
    assert seen.launcher is None and seen.own == 2
    args = SimpleNamespace(config=_config(tmp_path), split="processes", exit_at_handover=False)
    assert not driver.launches(args)
    args.split = "loop"
    assert driver.launches(args)


def test_the_workers_split_goes_to_the_launcher_with_its_flag(tmp_path, seen, monkeypatch, capsys):
    """Since arbor.host 2.79 `arbor run --split workers` on a campaign's own config is the launcher's, as the
    default split is: the flag goes on to it, and the command says who deals. `ARBOR_STANDALONE=1` and the older
    rolling keep the one process's dealer."""
    from arbor.launcher import dealer

    dealt = []
    monkeypatch.setattr(dealer, "run", lambda argv, args: dealt.append(list(argv)) or 9)
    config = _config(tmp_path, workers={"count": 2, "gpu_ids": "0,1"})
    assert driver.main(["--config", config, "--split", "workers", "--cooldown", "5"]) == 11, "the launcher's code"
    assert seen.launcher == ["--config", config, "--split", "workers", "--cooldown", "5"] and not dealt
    said = capsys.readouterr().err
    assert (
        "arbor launch --split workers" in said
        and "the launcher starts a worker in each slot" in said
        and "ARBOR_STANDALONE=1" in said
    )
    driver.main(["--split=workers", "--config", config])
    assert seen.launcher == ["--split=workers", "--config", config]
    monkeypatch.setenv(driver.SPLIT_ENV, "workers")  # the split from the environment: the launcher reads it
    driver.main(["--config", config])
    assert seen.launcher == ["--config", config] and not dealt
    monkeypatch.delenv(driver.SPLIT_ENV)
    assert driver.main(["--config", config, "--split", "workers", "--exit-at-handover"]) == 2, "as before"
    for name in (driver.STANDALONE_ENV, "ARBOR_ROLL"):
        monkeypatch.setenv(name, "1")
        assert driver.main(["--config", config, "--split", "workers"]) == 9, f"{name}: the one process's dealer"
        monkeypatch.delenv(name)
    assert len(dealt) == 2 and seen.own == 0
    hosted = _config(tmp_path, mode="component", component={"host": "h", "seconds": 60})
    assert driver.main(["--config", hosted, "--split", "workers"]) == 9, "a host's config is not the launcher's"


@pytest.mark.parametrize("code, own", [(0, 0), (2, 2), (70, 70), (73, 73), (75, 75), (76, 76), (3, 0)])
def test_the_command_keeps_the_exit_codes_it_had(tmp_path, seen, monkeypatch, capsys, code, own):
    """The launcher's code is this command's, as a run's code was before. One end differs between the two: a run
    whose model could not be reached exits 3 under a host and under `arbor launch`, and 0 under `arbor run`, whose
    exit record says it is resumable. `arbor run` keeps its 0, and says so."""
    monkeypatch.setattr(launcher, "main", lambda argv=None: code)
    assert driver.main(["--config", _config(tmp_path)]) == own
    said = capsys.readouterr().err
    assert ("could not be reached" in said) == (code == 3)


def test_a_job_scripts_own_rolling_keeps_the_drivers_path(tmp_path, seen, monkeypatch):
    """ARBOR_ROLL=1 is the older rolling, a job script's own chunks: the one process's, and refused under a host. A
    script that sets it keeps the one process; the launcher's rolling is what replaces it."""
    args = SimpleNamespace(config=_config(tmp_path), split="loop", exit_at_handover=False)
    assert driver.launches(args)
    monkeypatch.setenv("ARBOR_ROLL", "1")
    assert not driver.launches(args)
    monkeypatch.setenv("ARBOR_ROLL", "0")
    assert driver.launches(args)


def test_the_check_says_that_the_command_refuses_a_policy_of_its_own_under_the_launcher(tmp_path, monkeypatch):
    """A policy other than the loop runs in the one process only, and `arbor run` refuses it before the launcher
    starts. The check of the campaign's own config refuses it, as the command does (it judges the config the command
    would run: until then it said so in a warning, and passed); in one process nothing is said."""
    from pathlib import Path

    from arbor.cli import check
    from arbor.tests.test_no_deadline import _world

    monkeypatch.delenv(driver.STANDALONE_ENV, raising=False)
    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    cfg, *_ = _world(tmp_path / "a", mode=None, component=None, time_budget_minutes=60)
    raw = json.loads(Path(cfg).read_text())
    raw["policy_type"] = "kf_loop"
    Path(cfg).write_text(json.dumps(raw))
    doc = check.check(cfg)
    said = [r for r in doc["refused"] if "under Arbor's launcher" in r]
    assert not doc["ok"] and len(said) == 1 and "is refused: policy_type 'kf_loop' is experimental" in said[0]
    assert "ARBOR_STANDALONE=1" in said[0], "the way to run it"
    monkeypatch.setenv(driver.STANDALONE_ENV, "1")
    doc = check.check(cfg)
    assert not [x for x in doc["refused"] + doc["warnings"] if "under Arbor's launcher" in x]


def test_the_check_says_what_the_launchers_start_would_refuse(tmp_path, monkeypatch):
    """`arbor check` asks the same rule as the command (``prepare.runs_under_launcher``). A campaign's own config
    with no time budget is refused by `arbor run`, and the check refuses it too (it judges the config the command
    would run: until then it passed the check, with a warning)."""
    from arbor.cli import check
    from arbor.launcher import prepare
    from arbor.tests.test_no_deadline import _world

    monkeypatch.delenv(driver.STANDALONE_ENV, raising=False)
    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    cfg, *_ = _world(tmp_path / "a", mode=None, component=None, time_budget_minutes=None)
    assert prepare.runs_under_launcher(cfg)
    doc = check.check(cfg)
    said = [r for r in doc["refused"] if "under Arbor's launcher" in r]
    assert not doc["ok"] and len(said) == 1 and "is refused" in said[0] and "needs a time budget" in said[0]
    for budget in (90, "none"):
        cfg, *_ = _world(tmp_path / str(budget), mode=None, component=None, time_budget_minutes=budget)
        doc = check.check(cfg)
        assert not [x for x in doc["refused"] + doc["warnings"] if "launcher" in x], "a start that would go ahead"
    cfg, *_ = _world(tmp_path / "b", mode=None, component=None, time_budget_minutes=None)
    monkeypatch.setenv(driver.STANDALONE_ENV, "1")
    assert not prepare.runs_under_launcher(cfg)
    doc = check.check(cfg)
    assert not [x for x in doc["refused"] + doc["warnings"] if "launcher" in x], "in one process no budget is needed"
    cfg, *_ = _world(tmp_path / "c")  # a host's config: its host's
    monkeypatch.delenv(driver.STANDALONE_ENV)
    assert not prepare.runs_under_launcher(cfg)


def test_the_check_says_how_the_campaign_would_be_run(tmp_path, monkeypatch):
    """`runs_under` (arbor.host 2.59): one word for how `python3 -m arbor run` would run the config, by the config
    and the environment; the plan's bounds say the same, and its text has a line for it."""
    from arbor import interface
    from arbor.cli import check, plan
    from arbor.launcher import prepare
    from arbor.tests.test_no_deadline import _world

    for name in (driver.STANDALONE_ENV, "ARBOR_ROLL", driver.SPLIT_ENV):
        monkeypatch.delenv(name, raising=False)
    own, root, *_ = _world(tmp_path / "own", mode=None, component=None, time_budget_minutes=90)
    doc = check.check(own)
    assert doc["runs_under"] == "launcher" == doc["plan"]["bounds"]["runs_under"]
    assert interface.check_record("check", doc) == []
    said = plan.text(doc["plan"], root)
    assert "**How it is run:** under Arbor's launcher" in said and "arbor launch --config" in said
    for name, value in ((driver.STANDALONE_ENV, "1"), ("ARBOR_ROLL", "1"), (driver.SPLIT_ENV, "processes")):
        monkeypatch.setenv(name, value)
        doc = check.check(own)
        assert doc["runs_under"] == "process" == doc["plan"]["bounds"]["runs_under"], (name, value)
        assert "**How it is run:** by the command itself" in plan.text(doc["plan"], root)
        monkeypatch.delenv(name)
    # The workers split is the launcher's too (arbor.host 2.79), from the flag and from the environment alike; in
    # one process it is the command's own.
    raw = json.loads(own.read_text())
    raw["workers"] = {"count": 2, "gpu_ids": "0,1"}
    own.write_text(json.dumps(raw))
    monkeypatch.setenv(driver.SPLIT_ENV, "workers")
    by_env = check.check(own)
    monkeypatch.delenv(driver.SPLIT_ENV)
    for doc in (check.check(own, flags=check.Flags(split="workers")), by_env):
        assert doc["runs_under"] == "launcher" == doc["plan"]["bounds"]["runs_under"]
        assert interface.check_record("check", doc) == []
        said = plan.text(doc["plan"], root)
        assert (
            "**How it is run:** under Arbor's launcher" in said
            and "a worker in each slot, started by the launcher" in said
            and "arbor launch --config <this config> --split workers --check" in said
        )
    monkeypatch.setenv(driver.STANDALONE_ENV, "1")
    assert check.check(own, flags=check.Flags(split="workers"))["runs_under"] == "process"
    monkeypatch.delenv(driver.STANDALONE_ENV)
    assert prepare.LAUNCHED_SPLITS == ("loop", "workers") and set(prepare.LAUNCHED_SPLITS) < set(driver.SPLITS)
    hosted, *_ = _world(tmp_path / "hosted")
    doc = check.check(hosted)
    assert doc["runs_under"] == "host" and "as its host's run" in plan.text(doc["plan"], root)
    assert check.check(tmp_path / "missing.json")["runs_under"] is None
    assert set(prepare.RUNS_UNDER) == {"launcher", "process", "host"} and prepare.SPLIT_ENV == driver.SPLIT_ENV
    # A run's own plan says how it is run: a campaign under the launcher is a host's run whose host is the launcher.
    from arbor import component
    from arbor.pack import load_campaign

    launched = json.loads(hosted.read_text())
    launched["component"]["host"] = component.LAUNCHER_HOST
    hosted.write_text(json.dumps(launched))
    assert plan.of(load_campaign(hosted, root), root, None)["bounds"]["runs_under"] == "launcher"


def test_a_config_that_does_not_read_is_left_to_the_path_that_says_why(tmp_path, seen):
    missing = SimpleNamespace(config=str(tmp_path / "nowhere.json"), split="loop", exit_at_handover=False)
    assert not driver.launches(missing)
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    assert not driver.launches(SimpleNamespace(config=str(bad), split="loop", exit_at_handover=False))

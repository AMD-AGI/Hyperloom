# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``arbor check`` judges the config that ``arbor run`` would run. A campaign's own config goes to Arbor's launcher,
which runs the same campaign as a host's config and checks that one before it starts anything. The check of the own
config looked at the own config instead, so the two could give two answers for one file: a workspace with a
project's history whose start the config names (``component.root``) was refused by the check and started by the
command, and a config the launcher's start refuses (no time budget, a ``component`` block a host's config may not
hold, a policy of the one process) passed the check with a warning at most.

Each case here asks both: the check, and the launcher's own start up to its first command (``launch(...,
check_only=True)``, which is what ``arbor run`` does before it starts anything). The worlds are the tests' own: an
``@host`` workspace, real git, no server, no agent."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from arbor import driver
from arbor.cli import check
from arbor.execute import workspace
from arbor.launcher import prepare, run
from arbor.tests.test_component_mode import _git, _world

HISTORY = "carries a project's history"


@pytest.fixture(autouse=True)
def _the_default_path(monkeypatch):
    for name in (driver.STANDALONE_ENV, "ARBOR_ROLL", driver.SPLIT_ENV):
        monkeypatch.delenv(name, raising=False)


def _head(ws: Path) -> str:
    return subprocess.run(["git", "-C", str(ws), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def _own(tmp_path: Path, commits: int = 0, **keys):
    """A campaign's own config (no mode) on an ``@host`` workspace with ``commits`` commits of a project behind the
    tree the campaign starts from; ``keys`` are written into the config. (config, session, workspace, the start)"""
    over = {"mode": None, "component": None, "time_budget_minutes": 60, **keys}
    cfg, _root, session, ws = _world(tmp_path, **over)
    for k in range(commits):
        _git(ws, "commit", "-q", "--allow-empty", "-m", f"upstream {k}")
    return cfg, session, ws, _head(ws)


def _name_root(cfg: Path, root: str) -> None:
    doc = json.loads(cfg.read_text())
    doc["component"] = {"root": root}
    cfg.write_text(json.dumps(doc))


def _both(cfg: Path) -> tuple[dict, int, list[str]]:
    """(the check of the config, the launcher's own answer for it, what the launcher said). The check comes first:
    it writes nothing, and the launcher's start writes the config Arbor runs into the session."""
    doc = check.check(cfg)
    said: list[str] = []
    code = run.launch(cfg, asked=run.Asked(check_only=True), console=run.Console(say=said.append))
    return doc, code, said


def _agree(doc: dict, code: int, said: list[str]) -> None:
    assert doc["runs_under"] == "launcher"
    assert doc["ok"] == (code == 0), (doc["refused"], said)


# ── one config, checked and run: one answer ─────────────────────────────────────────────────────────────────────────


def test_a_plain_campaign_goes_ahead_in_both(tmp_path):
    cfg, *_ = _own(tmp_path)
    doc, code, said = _both(cfg)
    _agree(doc, code, said)
    assert doc["ok"] and doc["refused"] == []


def test_a_history_with_no_start_named_is_refused_in_both(tmp_path):
    cfg, *_ = _own(tmp_path, commits=workspace.HISTORY_COMMITS + 1)
    doc, code, said = _both(cfg)
    _agree(doc, code, said)
    assert not doc["ok"] and len(doc["refused"]) == 1 and HISTORY in doc["refused"][0]
    assert any(HISTORY in line for line in said)


def test_a_history_whose_start_the_config_names_goes_ahead_in_both(tmp_path):
    """The finding: the launcher keeps the config's ``component.root``, so its start has a base and goes ahead; the
    check judged the own config, where a root counts for nothing, and refused the same file."""
    cfg, _session, _ws, start = _own(tmp_path, commits=workspace.HISTORY_COMMITS + 1)
    _name_root(cfg, start)
    doc, code, said = _both(cfg)
    _agree(doc, code, said)
    assert doc["ok"] and not any(HISTORY in r for r in doc["refused"]), doc["refused"]
    assert doc["mode"] == "standalone", "the config's own mode is said as before"


def test_a_start_that_is_no_commit_of_the_workspace_is_refused_in_both_for_that(tmp_path):
    cfg, *_ = _own(tmp_path, commits=workspace.HISTORY_COMMITS + 1)
    _name_root(cfg, "0" * 40)
    doc, code, said = _both(cfg)
    _agree(doc, code, said)
    assert not doc["ok"] and any("is not a commit of the workspace" in r for r in doc["refused"])
    assert not any(HISTORY in r for r in doc["refused"]), (
        "the launcher's start is refused for the root, not the history"
    )


def test_a_config_with_no_time_budget_is_refused_in_both(tmp_path):
    """It passed the check with a warning, and the launcher refused it."""
    cfg, *_ = _own(tmp_path, time_budget_minutes=None)
    doc, code, said = _both(cfg)
    _agree(doc, code, said)
    assert (
        len(doc["refused"]) == 1
        and "under Arbor's launcher" in doc["refused"][0]
        and "needs a time budget" in doc["refused"][0]
    )
    assert not [w for w in doc["warnings"] if "launcher" in w], "said once, as a refusal"


def test_a_component_block_a_host_s_config_may_not_hold_is_refused_in_both(tmp_path):
    """The launcher keeps the own config's block, and its start is refused for what the block holds; the check of the
    own config did not look at it."""
    cfg, *_ = _own(tmp_path, component={"outbox": 7})
    doc, code, said = _both(cfg)
    _agree(doc, code, said)
    assert not doc["ok"] and any("component.outbox" in r for r in doc["refused"])


def test_skills_that_conflict_are_refused_in_both_and_wait_in_one_process(tmp_path, monkeypatch):
    """Under the launcher the campaign is a host's, and a host's start has no person to decide a skill conflict: it
    is refused. The check of the own config said the start would wait for one (``waits``), and passed."""
    from arbor.tests.test_conflicts import _driver_world

    cfg, _root, _session = _driver_world(tmp_path, monkeypatch, mode=None, component=None, time_budget_minutes=60)
    doc, code, said = _both(cfg)
    _agree(doc, code, said)
    assert not doc["ok"] and "conflicts" not in doc["waits"]
    assert any(r.startswith("skill conflicts, and no person under a host to decide them") for r in doc["refused"])
    monkeypatch.setenv(driver.STANDALONE_ENV, "1")
    doc = check.check(cfg)
    assert doc["ok"] and "conflicts" in doc["waits"], "in one process a person decides, as before"


def test_a_policy_of_the_one_process_is_refused_by_the_check_as_by_the_command(tmp_path, monkeypatch):
    """``arbor run`` refuses it before the launcher starts (arbor/driver.py); the check said so in a warning."""
    cfg, *_ = _own(tmp_path, policy_type="kf_loop")
    doc = check.check(cfg)
    assert not doc["ok"] and len([r for r in doc["refused"] if "policy_type 'kf_loop' is experimental" in r]) == 1
    from arbor import launcher

    monkeypatch.setattr(launcher, "main", lambda argv=None: pytest.fail("the launcher is not started"))
    assert driver.main(["--config", str(cfg)]) == 2


# ── what does not change ────────────────────────────────────────────────────────────────────────────────────────────


def test_in_one_process_the_own_config_is_judged_as_before(tmp_path, monkeypatch):
    """``ARBOR_STANDALONE=1``: the command runs the own config itself, and the check judges that one. A root the
    config names counts for nothing there (the mode is not component), and no time budget is needed."""
    cfg, _session, _ws, start = _own(tmp_path / "a", commits=workspace.HISTORY_COMMITS + 1)
    _name_root(cfg, start)
    bare, *_ = _own(tmp_path / "b", time_budget_minutes=None)
    monkeypatch.setenv(driver.STANDALONE_ENV, "1")
    doc = check.check(cfg)
    assert doc["runs_under"] == "process" and not doc["ok"] and any(HISTORY in r for r in doc["refused"])
    doc = check.check(bare)
    assert doc["runs_under"] == "process" and doc["ok"] and not [w for w in doc["warnings"] if "launcher" in w]


def test_a_session_that_has_started_is_not_held_to_its_history(tmp_path):
    cfg, session, *_ = _own(tmp_path, commits=workspace.HISTORY_COMMITS + 1)
    session.mkdir(parents=True, exist_ok=True)
    (session / "session.json").write_text("{}")
    assert not any(HISTORY in r for r in check.check(cfg)["refused"])


def test_a_host_s_own_config_is_judged_as_it_is(tmp_path):
    """``mode: component``: no launcher, and the config is the one that runs. With a root it passes; without one a
    history is refused."""
    cfg, _root, _session, ws = _world(tmp_path / "a", docker_container="@host")
    for k in range(workspace.HISTORY_COMMITS + 1):
        _git(ws, "commit", "-q", "--allow-empty", "-m", f"upstream {k}")
    doc = check.check(cfg)
    assert doc["runs_under"] == "host" and any(HISTORY in r for r in doc["refused"])
    raw = json.loads(cfg.read_text())
    raw["component"] = {**raw["component"], "root": _head(ws)}
    cfg.write_text(json.dumps(raw))
    doc = check.check(cfg)
    assert doc["runs_under"] == "host" and not any(HISTORY in r for r in doc["refused"])


def test_the_check_writes_nothing_in_the_session(tmp_path):
    """The launcher writes the config Arbor runs into the session; the check makes it in memory."""
    cfg, session, _ws, start = _own(tmp_path, commits=workspace.HISTORY_COMMITS + 1)
    _name_root(cfg, start)
    assert check.check(cfg)["ok"]
    assert not (session / prepare.DIR).exists() and not session.exists()
    before = cfg.read_text()
    check.check(cfg)
    assert cfg.read_text() == before


def test_the_campaign_judged_is_the_one_the_launcher_writes(tmp_path):
    """The config made in memory is the launcher's own, key for key, and its path is where the launcher writes it."""
    cfg, session, _ws, start = _own(tmp_path)
    _name_root(cfg, start)
    from arbor.cli.iterate import _find_arbor_root
    from arbor.pack import load_campaign

    judged = check._launched(load_campaign(str(cfg), str(_find_arbor_root(cfg))), session)
    written = prepare.prepare(cfg)
    assert judged.config == json.loads(Path(written.config).read_text())
    assert judged.mode == "component" and Path(judged.config_path) == Path(written.config)
    assert judged.config["component"]["root"] == start
    # A session the launcher took over from a run in one process keeps the deadline it was given then: the config
    # judged holds that deadline, as the one the launcher writes does.
    took = prepare.take_over(session, 3600, 600)
    judged = check._launched(load_campaign(str(cfg), str(_find_arbor_root(cfg))), session)
    assert judged.config["component"]["deadline"] == took["deadline"]
    assert judged.config == json.loads(Path(prepare.prepare(cfg).config).read_text())

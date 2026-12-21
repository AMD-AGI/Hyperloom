# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Who owns a run's KEEPs (``component.keeps``, arbor.host 2.54): the predicate, the sites that ask it, and what
follows it. A standalone run and a host's run with ``"keeps": "campaign"`` own theirs; a host's run without the key
is gated by the host, as before."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import component, master
from arbor.launcher import rounds
from arbor.lifecycle import makeup
from arbor.execute import kept
from arbor.pack.loader import load_campaign, validate_campaign
from arbor.tests.test_component_mode import _world

ROOT = Path(__file__).resolve().parents[2]
HOSTED = {"mode": "component", "component": {"host": "h", "seconds": 3600}}
OWNED = {"mode": "component", "component": {"host": "h", "seconds": 3600, "keeps": "campaign"}}


@pytest.mark.parametrize("config, who", [
    ({}, "campaign"), ({"mode": "standalone", "component": {"keeps": "host"}}, "campaign"),
    (HOSTED, "host"), ({"mode": "component"}, "host"), (OWNED, "campaign"),
    ({"mode": "component", "component": {"keeps": "master"}}, "host"),
])
def test_who_owns_the_keeps(config, who):
    assert component.keeps_by(config) == who
    assert component.host_gates(config) is (who == "host")
    assert component.host_gates(SimpleNamespace(config=config)) is (who == "host"), "a Campaign reads the same"


def test_a_value_that_is_neither_refuses_the_start(tmp_path):
    cfg, root, _, _ = _world(tmp_path)
    c = load_campaign(cfg, root)
    for value in ("host", "campaign"):
        c.config["component"]["keeps"] = value
        assert validate_campaign(c) == []
    c.config["component"]["keeps"] = "master"
    assert validate_campaign(c) == ["component.keeps is 'master', not one of host, campaign"]
    assert "keeps" in component.BLOCK_KEYS


def test_every_site_that_follows_the_key_asks_the_predicate():
    """A behaviour that follows who owns the KEEPs is added to ``KEEPS_SITES`` on purpose, and asks ``host_gates``."""
    assert list(component.KEEPS_SITES) == ["the round's end", "the kept tree's check at a resume",
                                           "a KEEP's snapshot", "the user's settings.env",
                                           "each turn's default cap", "a pack's kernel lane",
                                           "a start on a guessed estimate"]
    for what, files in component.KEEPS_SITES.items():
        for rel in files:
            assert "host_gates(" in (ROOT / rel).read_text(encoding="utf-8"), (what, rel)


def _campaign(tmp_path, config):
    script = tmp_path / "bench.sh"
    script.write_text("exit 0\n")
    return SimpleNamespace(config={"workspace_root": "/ws", "bench_script": str(script), "docker_container": "box",
                                   **config},
                           config_path=str(tmp_path / "c.json"), pack=SimpleNamespace(policy={}, objective={}))


def test_a_campaign_that_owns_its_keeps_ends_its_rounds_and_one_a_host_gates_does_not(tmp_path, monkeypatch):
    monkeypatch.delenv(rounds.ENV_HOOK, raising=False)
    assert rounds.hook(_campaign(tmp_path, {})), "standalone"
    assert rounds.hook(_campaign(tmp_path, HOSTED)) is None
    owned = rounds.hook(_campaign(tmp_path, OWNED))
    assert owned and "arbor.ab" in owned
    # Arbor's own A/B serves in a container: on "@host" there is none, and a launcher's own command still counts.
    on_host = _campaign(tmp_path, {**OWNED, "docker_container": "@host"})
    assert rounds.hook(on_host) is None
    monkeypatch.setenv(rounds.ENV_HOOK, "my-ab {out}")
    assert rounds.hook(on_host) == "my-ab {out}"
    assert rounds.hook(_campaign(tmp_path, HOSTED)) is None, "a host that gates has none, whatever the env says"


def test_a_round_end_that_does_not_fit_the_hosts_time_stays_pending_and_the_exit_says_which_bound(tmp_path,
                                                                                               monkeypatch):
    import time

    from arbor.state import CampaignState
    session = tmp_path / "s"
    session.mkdir()
    state_path = session / "state.json"
    CampaignState().save(state_path)
    campaign = _campaign(tmp_path, OWNED)
    monkeypatch.setattr(rounds, "pending", lambda root: {"end": 1, "trigger": "target"})
    monkeypatch.setattr(rounds, "hook", lambda c=None: ["ab"])
    monkeypatch.setattr(rounds, "ab_minutes", lambda c=None, trigger=None: 60.0)
    ran = []
    monkeypatch.setattr(rounds, "run_ab", lambda *a, **k: ran.append(a) or {})
    for name, reason in ((component.HANDOFF, component.HANDED_OFF), (component.DEADLINE, "deadline")):
        monkeypatch.setattr(component, "bound_of", lambda s, name=name: (time.time() + 1800, name))
        assert master._round_end(campaign, session, state_path, None) == "exit"
        s = SimpleNamespace(campaign=campaign, session_dir=session, state_path=state_path, roll=None, comp=object(),
                            exit_reason="done", exit_detail="", fire=lambda *a, **k: None,
                            args=SimpleNamespace(cooldown=0))
        step = master.round_end(s, 3)
        assert step.kind == "exit" and s.exit_reason == reason and "pending" in s.exit_detail
    assert ran == [], "an A/B that cannot end in time is not started"
    # With time for it, it runs, and its deadline is the host's bound less the margin.
    bound = time.time() + 4 * 3600
    monkeypatch.setattr(component, "bound_of", lambda s: (bound, component.DEADLINE))
    monkeypatch.setattr(rounds, "apply", lambda *a, **k: "pending")
    assert master._round_end(campaign, session, state_path, None) == "pending"
    assert len(ran) == 1 and ran[0][2] <= bound - component.DEADLINE_MARGIN_S


def test_the_kept_trees_check_is_the_campaigns_where_it_owns_its_keeps(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(kept, "load", lambda session: asked.append(session) or None)
    base = {"workspace_root": "/ws", "docker_container": "box"}
    assert kept.foreign("box", {**base, **HOSTED}, tmp_path) is None and asked == [], "the host owns the tree"
    kept.foreign("box", {**base, **OWNED}, tmp_path)
    assert asked == [tmp_path], "the campaign's own tree is compared, as standalone"


def test_the_users_settings_apply_where_the_campaign_owns_its_keeps(tmp_path, monkeypatch):
    import arbor
    dropped = []
    monkeypatch.setattr(arbor, "forget_user_settings", lambda: dropped.append(1) or [])
    cfg, root, _, _ = _world(tmp_path)
    load_campaign(cfg, root)
    assert dropped == [1], "a host that gates takes them back"
    doc = json.loads(cfg.read_text())
    doc["component"]["keeps"] = "campaign"
    cfg.write_text(json.dumps(doc))
    load_campaign(cfg, root)
    assert dropped == [1], "the launcher is the user's: they stay"


def test_a_turns_default_cap_follows_the_owner_and_a_given_one_still_wins(tmp_path):
    hosted = {**HOSTED, "session_root": str(tmp_path)}
    owned = {**OWNED, "session_root": str(tmp_path)}
    minutes = lambda config, phase, **k: component.phase_seconds(config, phase, tmp_path, **k) / 60  # noqa: E731
    assert [minutes(hosted, p) for p in ("agent", "server", "bench", "critic")] == [90, 45, 60, 15]
    assert [minutes(owned, p) for p in ("agent", "server", "bench", "critic")] == [240, 60, 90, 20]
    assert minutes(owned, "correctness") == minutes(hosted, "correctness") == 30, "a phase standalone does not name"
    assert minutes({**owned, "bench_timeout": 7200}, "bench") == 150, "never under bench_timeout plus 30 minutes"
    assert minutes(owned, "bench", floor_minutes=100) == 115, "a pack's declared length still raises a default"
    given = {**owned, "component": {**owned["component"], "phase_minutes": {"bench": 45, "agent": -1}}}
    assert minutes(given, "bench", floor_minutes=100) == 45, "a value the host gives wins"
    assert component.phase_seconds(given, "agent", tmp_path) is None, "-1: no cap"
    assert component.turn_seconds({}, "agent") == 240 * 60, "a standalone run, as it was"


def test_the_start_says_what_holds_for_the_owner(tmp_path, capsys, monkeypatch):
    """The run's opening line said the target and the round ends are off for every host's run."""
    for config, said in ((HOSTED, "are off: the host gates and merges"), (OWNED, "the campaign owns its KEEPs")):
        session = tmp_path / said[:8].replace(" ", "_")
        run = component.Run({**config, "session_root": str(session), "docker_container": "@host"}, session)
        monkeypatch.setattr(run, "_start_heartbeat", lambda s: None)
        run.start()
        out = capsys.readouterr().out
        assert said in out, out


def test_a_launchers_session_met_without_the_launcher_names_the_command_that_continues_it(tmp_path):
    import json as _json

    from arbor import launcher
    assert component.LAUNCHER_HOST == launcher.HOST_NAME
    session = tmp_path / "s"
    session.mkdir()
    (session / "session.json").write_text(_json.dumps({"mode": "component"}))
    own = {"session_root": str(session), "docker_container": "box"}
    # A launcher's session whose block said the host gates: it may not change hands (arbor.host 2.57), so the
    # refusal is what a person meets.
    (session / component.STATE_FILE).write_text(_json.dumps({"host": component.LAUNCHER_HOST,
                                                             "keeps": "host"}))
    said = [r for r in component.refusals(own, session_dir=session) if "keeps its mode" in r]
    assert len(said) == 1 and "arbor launch --config" in said[0] and "launcher/config.json" in said[0]
    assert '"mode"' not in said[0], "the person's config is right as it is"
    (session / component.STATE_FILE).write_text(_json.dumps({"host": "mb"}))
    said = [r for r in component.refusals(own, session_dir=session) if "keeps its mode" in r]
    assert len(said) == 1 and 'set "mode": "component"' in said[0], "another host's session: as before"


def test_the_makeup_says_who_owns_the_keeps():
    pack = SimpleNamespace(objective={}, policy={})
    for config, who in (({}, "campaign"), (HOSTED, "host"), (OWNED, "campaign")):
        assert makeup._gates(SimpleNamespace(pack=pack, config=config), None)["keeps"] == who
    assert "keeps" in makeup.FIELDS["gates"]

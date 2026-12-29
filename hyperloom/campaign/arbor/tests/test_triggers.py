# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The lifecycle's events (arbor/triggers.py): journaled for a host, the pack's trigger skills started (or run, when
blocking), the host's callbacks called; and the driver firing them through a run."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml

from arbor import component, lifecycle, triggers
from arbor.pack import load_pack
from arbor.tests.test_component_mode import BLOCK, SERVE_PACK, _fake_iterations, _run, _world
from arbor.tests.test_lifecycle import _pack, _skill


def _journal(session: Path) -> list[dict]:
    return [json.loads(line) for line in (session / lifecycle.JOURNAL).read_text().splitlines()]


class _Spawn:
    def __init__(self):
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw))
        return SimpleNamespace(pid=1)


def _trigger_skill(root: Path, name: str, blocking: bool = False, events=("keep", "end")) -> None:
    meta = {"modes": ["trigger"], "triggers": list(events), **({"blocking": True} if blocking else {})}
    _skill(root / ".claude" / "skills" / name, {"name": name, "description": "on events", "metadata": {"arbor": meta}})


def _campaign(tmp: Path, config: dict | None = None, load=("collector",)) -> SimpleNamespace:
    """A campaign loading the trigger skills ``load``: ``collector`` (keep, end) and ``archive`` (end, blocking)."""
    _trigger_skill(tmp, "collector")
    _trigger_skill(tmp, "archive", blocking=True, events=("end",))
    pack = load_pack(_pack(tmp, lifecycle={"load": list(load)}))
    return SimpleNamespace(
        pack=pack, mode=(config or {}).get("mode", "standalone"), config=config or {}, identity="m", goal="g"
    )


def test_an_event_is_journaled_and_starts_its_trigger_skills_without_waiting(tmp_path, monkeypatch):
    session = tmp_path / "session"
    session.mkdir()
    spawn, run = _Spawn(), _Spawn()
    monkeypatch.setattr(triggers, "SPAWN", spawn)
    monkeypatch.setattr(triggers, "RUN", run)

    entry = triggers.fire(lifecycle.Scene(_campaign(tmp_path), session, tmp_path, "/cfg.json"), "keep", 4, change="x")
    triggers.fire(lifecycle.Scene(_campaign(tmp_path / "q"), session, tmp_path / "q", "/cfg.json"), "revert", 5)

    assert (entry["kind"], entry["name"], entry["iteration"], entry["change"]) == ("event", "keep", 4, "x")
    assert len(spawn.calls) == 1 and run.calls == []
    argv, kw = spawn.calls[0]
    assert argv[1:4] == ["-m", "arbor.triggers", "run"] and argv[argv.index("--skill") + 1] == "collector"
    assert kw["start_new_session"] is True
    assert [(e["kind"], e["name"]) for e in _journal(session)] == [
        ("event", "keep"),
        ("trigger", "collector"),
        ("event", "revert"),
    ]


def test_a_blocking_trigger_skill_runs_to_its_end_first(tmp_path, monkeypatch):
    session = tmp_path / "session"
    session.mkdir()
    spawn, run = _Spawn(), _Spawn()
    monkeypatch.setattr(triggers, "SPAWN", spawn)
    monkeypatch.setattr(triggers, "RUN", run)

    triggers.fire(lifecycle.Scene(_campaign(tmp_path, load=["archive"]), session, tmp_path, "/cfg.json"), "end", 9)

    assert spawn.calls == [] and len(run.calls) == 1 and run.calls[0][1]["timeout"] == triggers.BLOCKING_TIMEOUT_S
    assert _journal(session)[-1]["status"] == "ran"


def test_a_blocking_skill_gets_no_more_than_the_time_the_session_has_left(tmp_path, monkeypatch):
    """A host's deadline or a time budget bounds a blocking skill: run within it, skipped under a minute, and journaled
    timed_out when it overruns."""
    import subprocess

    session = tmp_path / "session"
    session.mkdir()
    campaign = _campaign(tmp_path, load=["archive"])
    spawn, run = _Spawn(), _Spawn()
    monkeypatch.setattr(triggers, "SPAWN", spawn)
    monkeypatch.setattr(triggers, "RUN", run)

    triggers.fire(lifecycle.Scene(campaign, session, tmp_path, "/cfg.json"), "end", 9, budget_s=300.0)
    triggers.fire(lifecycle.Scene(campaign, session, tmp_path, "/cfg.json"), "end", 9, budget_s=20.0)

    def overruns(argv, **kw):
        raise subprocess.TimeoutExpired(argv, kw["timeout"])

    monkeypatch.setattr(triggers, "RUN", overruns)
    triggers.fire(lifecycle.Scene(campaign, session, tmp_path, "/cfg.json"), "end", 9, budget_s=120.0)

    assert [kw["timeout"] for _argv, kw in run.calls] == [300.0], "the 20 s one never started"
    ran = [e for e in _journal(session) if e["kind"] == "trigger"]
    assert [e["status"] for e in ran] == ["ran", "skipped", "timed_out"]
    assert ran[1]["reason"] == "20 s left before the session must stop"
    assert all(e["kind"] != "event_error" for e in _journal(session))


def test_a_host_s_callbacks_are_called_with_the_event_and_only_in_component_mode(tmp_path, monkeypatch):
    session = tmp_path / "session"
    session.mkdir()
    hosted = {"mode": "component", "component": {"callbacks": {"keep": ["notify --kind keep", ["/bin/echo", "k"]]}}}
    spawn = _Spawn()

    monkeypatch.setattr(triggers, "SPAWN", spawn)
    triggers.fire(lifecycle.Scene(_campaign(tmp_path, hosted, load=["archive"]), session, tmp_path, "/c"), "keep", 2)
    standalone = _Spawn()
    monkeypatch.setattr(triggers, "SPAWN", standalone)
    alone = _campaign(tmp_path / "s", {"component": hosted["component"]}, load=["archive"])
    triggers.fire(lifecycle.Scene(alone, session, tmp_path / "s", "/c"), "keep", 3)

    assert [argv for argv, _kw in spawn.calls] == [["notify", "--kind", "keep"], ["/bin/echo", "k"]]
    env = spawn.calls[0][1]["env"]
    assert (env["ARBOR_EVENT"], env["ARBOR_SESSION"]) == ("keep", str(session))
    assert json.loads(env["ARBOR_EVENT_JSON"])["iteration"] == 2
    assert standalone.calls == []


LISTS = 'must be a list of commands (strings, argument lists or {"shell": "<line>"})'


def test_callbacks_are_checked_with_the_component_block():
    def errors(callbacks):
        return [
            e
            for e in component.config_errors({"mode": "component", "component": {**BLOCK, "callbacks": callbacks}})
            if "callbacks" in e
        ]

    assert errors({"keep": ["notify"], "end": [["/bin/true"]]}) == []
    assert errors({"kept": ["x"]})[0].startswith("component.callbacks: unknown event 'kept'")
    assert errors({"keep": []}) == [f"component.callbacks.keep {LISTS}"]
    assert errors(["notify"]) == ["component.callbacks must map events to commands: ['notify']"]
    assert "callbacks" in component.BLOCK_KEYS


def _fired(tmp_path: Path, config: dict, event: str = "keep") -> list[list[str]]:
    session = tmp_path / "session"
    session.mkdir(parents=True, exist_ok=True)
    spawn = _Spawn()
    with mock.patch.object(triggers, "SPAWN", spawn):
        triggers.fire(lifecycle.Scene(_campaign(tmp_path, config, load=["archive"]), session, tmp_path, "/c"), event, 1)
    return [argv for argv, _kw in spawn.calls]


def test_a_standalone_campaign_runs_its_top_level_callbacks_at_the_event(tmp_path):
    config = {"callbacks": {"keep": [["python3", "-m", "arbor.collect", "kb"]], "end": ["notify --end"]}}

    assert _fired(tmp_path, config) == [["python3", "-m", "arbor.collect", "kb"]]
    entries = [e for e in _journal(tmp_path / "session") if e["kind"] == "callback"]
    assert [(e["form"], e["program"]) for e in entries] == [("argv", "python3")]
    assert all("argv" not in e for e in entries), "never its arguments: they may hold a secret"


def test_a_callback_takes_a_declared_shell_line_and_its_placeholders_are_filled(tmp_path):
    """arbor.host 2.11 (arbor/measure/commands.py): a shell line declared as one runs under bash; {event}, {session} and
    {seq} are filled, any other braces kept, as in every launcher's command."""
    session = tmp_path / "session"
    config = {
        "callbacks": {
            "keep": [
                {"shell": "notify {event} {seq} >> {session}/n.log; echo '{\"a\": 1}'"},
                ["post", "--seq={seq}", "{nothing}"],
            ]
        }
    }

    fired = _fired(tmp_path, config)

    entry = [e for e in _journal(session) if e["kind"] == "event"][-1]
    line = f"notify keep {entry['seq']} >> {session}/n.log; echo '{{\"a\": 1}}'"
    assert fired == [["bash", "-c", line], ["post", f"--seq={entry['seq']}", "{nothing}"]]
    assert [e["form"] for e in _journal(session) if e["kind"] == "callback"] == ["shell", "argv"]


def test_a_callback_on_a_retired_event_is_a_warning_for_one_release():
    config = {
        "callbacks": {"baseline_set": ["notify"]},
        "mode": "component",
        "component": {**BLOCK, "callbacks": {"escalate": ["notify"]}},
    }

    assert [e for e in component.config_errors(config) if "callbacks" in e] == []
    warned = triggers.callback_warnings(config)
    assert [w.split(":")[0] for w in warned] == ["component.callbacks", "callbacks"]
    assert "escalate is a retired event, removed in arbor.host 2.11" in warned[0]
    assert triggers.callbacks(config, "baseline_set") and "baseline_set" not in lifecycle.EVENT_NAMES


def test_a_config_without_callbacks_runs_none(tmp_path):
    assert _fired(tmp_path / "standalone", {}) == []
    assert _fired(tmp_path / "hosted", {"mode": "component", "component": dict(BLOCK)}) == []


def test_under_a_host_both_blocks_run_the_component_block_first(tmp_path):
    config = {
        "mode": "component",
        "callbacks": {"keep": ["own --keep"]},
        "component": {**BLOCK, "callbacks": {"keep": ["host --keep"]}},
    }

    assert _fired(tmp_path, config) == [["host", "--keep"], ["own", "--keep"]]


def test_a_malformed_top_level_block_is_refused_when_the_config_loads():
    assert component.config_errors({"callbacks": {"keep": ["notify"], "end": [["/bin/true"]]}}) == []
    assert component.config_errors({"callbacks": {"kept": ["x"]}})[0].startswith("callbacks: unknown event 'kept'")
    assert component.config_errors({"callbacks": ["notify"]}) == ["callbacks must map events to commands: ['notify']"]
    hosted = component.config_errors({"mode": "component", "callbacks": {"keep": []}, "component": dict(BLOCK)})
    assert f"callbacks.keep {LISTS}" in hosted


def test_a_trigger_skill_s_turn_is_journaled_done_or_failed(tmp_path):
    cfg, root, session, _ws = _world(tmp_path)
    session.mkdir(parents=True)

    def boom(_prompt):
        raise RuntimeError("no model")

    assert (
        triggers.run_skill(cfg, root, session, triggers.Fired("collector", "keep", 3), run_agent=lambda p: f"ran {p}")
        == 0
    )
    assert triggers.run_skill(cfg, root, session, triggers.Fired("collector", "keep", 4), run_agent=boom) == 1
    done, failed = [e for e in _journal(session) if e["kind"] == "trigger"]
    assert (done["status"], failed["status"], failed["error"]) == ("done", "failed", "no model")
    assert (
        "# Brief: collector, on keep, iteration 4" in (session / "runs" / "trigger-collector-keep.brief.md").read_text()
    )

    lifecycle.record(session, "event", "stretch_end", iteration=7, report="/s/worker_report.json", first=5)
    assert (
        triggers.run_skill(cfg, root, session, triggers.Fired("collector", "stretch_end", 7), run_agent=lambda p: "ok")
        == 0
    )
    brief = (session / "runs" / "trigger-collector-stretch_end.brief.md").read_text()
    assert '"report": "/s/worker_report.json"' in brief and '"first": 5' in brief, "the event's entry is in the brief"
    assert f"- **pack:** `{root / 'packs' / 'serve-pack'}`" in brief, "where a skill finds the pack's knowledge"


def test_a_trigger_turn_that_leaves_its_declared_file_unwritten_is_journaled_no_output(tmp_path):
    """The upstream survey once declined in a launcher's session and its turn was journaled done: a skill's declared
    files are checked after its turn, ``<round>`` from the event's map round, as a chapter's are."""
    cfg, root, session, _ws = _world(tmp_path)
    session.mkdir(parents=True)
    meta = {"modes": ["trigger"], "triggers": ["map_set"], "produces": ["{session}/upstream/survey-round-<round>.md"]}
    _skill(
        root / ".claude" / "skills" / "collector",
        {"name": "collector", "description": "x", "metadata": {"arbor": meta}},
    )
    lifecycle.record(session, "event", "map_set", iteration=5, map_round=2, open=["m-a"])

    assert (
        triggers.run_skill(
            cfg,
            root,
            session,
            triggers.Fired("collector", "map_set", 5),
            run_agent=lambda p: "looked\n\nSURVEY: skipped (a lane's session)\n",
        )
        == 0
    )
    (session / "upstream").mkdir()
    (session / "upstream" / "survey-round-2.md").write_text("# survey\n")
    assert (
        triggers.run_skill(
            cfg, root, session, triggers.Fired("collector", "map_set", 5), run_agent=lambda p: "SURVEY: done"
        )
        == 0
    )
    declined, wrote = [e for e in _journal(session) if e["kind"] == "trigger"]
    assert declined["status"] == "no_output" and declined["said"] == "SURVEY: skipped (a lane's session)"
    assert declined["missing"] == [str(session / "upstream" / "survey-round-2.md")]
    assert wrote["status"] == "done" and "missing" not in wrote


def test_a_trigger_turn_whose_files_cannot_be_checked_is_still_journaled_done(tmp_path, monkeypatch):
    cfg, root, session, _ws = _world(tmp_path)
    session.mkdir(parents=True)

    def broken(*_args):
        raise RuntimeError("no skills")

    monkeypatch.setattr(triggers, "_outputs", broken)
    assert triggers.run_skill(cfg, root, session, triggers.Fired("collector", "keep", 3), run_agent=lambda p: "ok") == 0
    [entry] = [e for e in _journal(session) if e["kind"] == "trigger"]
    assert entry["status"] == "done" and entry["output_check"] == "could not run: no skills"


def test_a_run_fires_session_start_each_iteration_s_start_and_decision_and_its_end(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, root, session, _ = _world(tmp_path, component={**BLOCK, "callbacks": {"revert": ["notify"]}})
    (root / "packs" / "serve-pack" / "pack.yaml").write_text(yaml.safe_dump(SERVE_PACK))
    spawn = _Spawn()
    monkeypatch.setattr(triggers, "SPAWN", spawn)

    assert _run(cfg, "--max-iters", "2") == 0

    events = [(e["name"], e.get("iteration")) for e in _journal(session) if e["kind"] == "event"]
    assert events == [
        ("session_start", None),
        ("iteration_start", 1),
        ("revert", 1),
        ("iteration_start", 2),
        ("revert", 2),
        ("stretch_end", 2),
        ("end", 2),
    ], "the worker's report, then the campaign's end"
    assert [argv for argv, _kw in spawn.calls] == [["notify"], ["notify"]]
    assert [e for e in _journal(session) if e["name"] == "end"][0]["reason"] == "done"


def test_a_trigger_turn_may_write_in_its_session_outside_the_checkout(tmp_path, monkeypatch):
    """The worker-summary skill's Write into a session outside the Arbor checkout was once refused, since
    acceptEdits accepts edits inside the turn's working directories only. The session is one of them now."""
    import asyncio

    from arbor.policy import claude_loop
    from arbor.tests.fake_agent import FakeSDK

    sdk = FakeSDK(monkeypatch, [[], []], without=("env",))
    asyncio.run(claude_loop._run_claude("p", "/arbor", ["Bash"], asks=claude_loop._Asks(dirs=["/srv/sessions/s1"])))
    asyncio.run(claude_loop._run_claude("p", "/arbor", ["Bash"]))
    assert sdk.options[0].add_dirs == ["/srv/sessions/s1"] and sdk.options[1].add_dirs is None

    calls: list = []

    async def fake(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        calls.append(asks)
        return "ok"

    monkeypatch.setattr(claude_loop, "_run_claude", fake)
    cfg, root, session, _ws = _world(tmp_path)
    session.mkdir(parents=True)
    assert triggers.run_skill(cfg, root, session, triggers.Fired("collector", "stretch_end", 7)) == 0
    assert calls[0].dirs == [str(session)]


def test_an_events_failure_is_one_raw_line_on_standard_error(tmp_path, monkeypatch, capfd):
    """``end`` is fired on a run's last step, which a stop signal reaches too: a failure of an event's skills or
    call-backs is said with no logger and no print, as one line on standard error that says where the error came
    from. The journal keeps the error, as before, and standard output gains nothing."""

    def broken(*_args):
        raise RuntimeError("no callbacks")

    monkeypatch.setattr(triggers, "_call_back", broken)
    session = tmp_path / "session"
    session.mkdir()

    scene = lifecycle.Scene(SimpleNamespace(pack=None, config={}), session, tmp_path, "/cfg.json")
    entry = triggers.fire(scene, "end", 1)

    out, err = capfd.readouterr()
    assert entry["name"] == "end"
    assert "[arbor] WARNING: event end: its skills and call-backs were not all started (at test_triggers.py:" in err
    assert "WARNING" not in out
    failed = [e for e in _journal(session) if e["kind"] == "event_error"]
    assert [e["error"] for e in failed] == ["no callbacks"]


def test_a_failed_skill_turn_is_recorded_only_through_the_redaction(tmp_path, caplog):
    """A trigger skill's turn runs the agent's client, which is given a credential: what its error says of one
    never reaches a log as it is, and the record carries no traceback of its own. The journal keeps the error's
    first words, as before."""
    import logging

    from arbor import checkpoints

    cfg, root, session, _ws = _world(tmp_path)
    session.mkdir(parents=True)
    shaped = "api_key=" + "k" * 32

    def boom(_prompt):
        raise RuntimeError("the gateway refused " + shaped)

    with caplog.at_level(logging.DEBUG, logger="arbor.triggers"):
        assert triggers.run_skill(cfg, root, session, triggers.Fired("collector", "keep", 4), run_agent=boom) == 1

    records = [r for r in caplog.records if r.name == "arbor.triggers"]
    said = "\n".join(r.getMessage() for r in records)
    assert "a trigger skill's turn failed" in said and "RuntimeError" in said, "the traceback's text is recorded"
    assert shaped not in said and checkpoints.REDACTED in said
    assert all(r.exc_info is None for r in records), "never the traceback as it is"

# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""SIGTERM in both modes (``arbor.host`` 2.8, arbor/component.py ``Stoppable``): a standalone run stopped by a
scheduler's cancel, a job's end or a person's ``kill`` books the iteration in flight, writes its exit record and fires
``end``, as a host's run does; and a deliberate stop holds the unmeasured streak, in both modes."""

from __future__ import annotations

import json
import os
import signal

import pytest

from arbor import component, lifecycle
from arbor.state import CampaignState
from arbor.tests.test_iteration_safety import Turn, run, stub, world


def test_a_standalone_run_stops_cleanly_on_sigterm(tmp_path, monkeypatch):
    from arbor.policy import claude_loop

    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(), Turn(edit="x = 3")])
    fake, benches = claude_loop._run_claude, []

    async def stopped_in_the_second_bench(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        if label == "bench":
            benches.append(1)
            if len(benches) == 2:
                os.kill(os.getpid(), signal.SIGTERM)       # the handler raises Terminated here
        return await fake(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", stopped_in_the_second_bench)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", stopped_in_the_second_bench)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", stopped_in_the_second_bench)
    before = signal.getsignal(signal.SIGTERM)

    assert run(cfg, 3) == 0

    rec = component.read_exit(session)
    assert (rec["reason"], rec["code"], rec["outcome"]) == ("sigterm", 0, "finished")
    assert rec["detail"].startswith("our server: ") and not (session / component.EXIT_FILE).exists()
    row = json.loads((session / "session.json").read_text())["lessons"][-1]
    assert (row["iteration"], row["verdict"]) == (2, "NOT_MEASURED") and "SIGTERM" in row["reason"]
    assert row["change"] != "iteration 2 (stopped by outside)", "booked with what it declared at its commit"
    end = [json.loads(line) for line in (session / lifecycle.JOURNAL).read_text().splitlines()][-1]
    assert (end["name"], end["reason"], end["outcome"]) == ("end", "sigterm", "finished")
    assert signal.getsignal(signal.SIGTERM) is before, "the handler put back"


@pytest.mark.parametrize("guard", [lambda s: component.Standalone({}, s),
                                   lambda s: component.Run({"mode": "component"}, s)], ids=["standalone", "host"])
def test_a_stop_holds_the_unmeasured_streak(tmp_path, guard):
    state = CampaignState(iteration=4, metric_name="tok_s")
    state.invalid_streak = 2
    state.save(tmp_path / "session.json")
    (tmp_path / "iter_5").mkdir()
    (tmp_path / "iter_5" / component.CLAIM_FILE).write_text(json.dumps({"change": "fuse the norm",
                                                                        "claim_class": "WIN"}))
    g = guard(tmp_path)
    g.begin(5, 1000.0)

    g._book_stopped()
    g._book_stopped()                                      # booked once

    after = CampaignState.load(tmp_path / "session.json")
    rows = [r for r in after.lessons if r.get("iteration") == 5]
    assert [(r["verdict"], r["change"], r["intent"]) for r in rows] == [("NOT_MEASURED", "fuse the norm", "WIN")]
    assert after.invalid_streak == 2, "a deliberate stop says nothing about the harness"


@pytest.mark.parametrize("guard", [component.Standalone, component.Run])
def test_a_run_in_a_container_signals_its_servers(tmp_path, monkeypatch, guard):
    """Standalone, and under a host (``arbor.host`` 2.33): a GPU check found a host's run left its server running
    in the container after a SIGTERM, since only the standalone guard knew a container has no PID file."""
    calls: list = []
    monkeypatch.setattr("arbor.execute.preflight.stop_server", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr("arbor.execute.preflight.stop_own_server", lambda *a, **k: pytest.fail("no PID file there"))

    said = guard({"docker_container": "c1"}, tmp_path)._stop_server(5)

    assert said == {"status": "signalled"} and calls == [(("c1", None), {"graceful_wait": 0})], (
        "SIGTERM to its servers, no wait for their memory: the next start's launch clears what is left")


@pytest.mark.parametrize("guard", [component.Standalone, component.Run])
def test_a_run_on_the_host_stops_its_server_by_its_pid_file(tmp_path, monkeypatch, guard):
    from arbor.execute.workspace import HOST
    monkeypatch.setattr("arbor.execute.preflight.stop_server", lambda *a, **k: pytest.fail("a pattern sweep"))
    stops: list = []
    monkeypatch.setattr("arbor.execute.preflight.stop_own_server",
                        lambda p, **k: stops.append((p, k)) or {"status": "none"})

    assert guard({"docker_container": HOST}, tmp_path)._stop_server(5) == {"status": "none"}
    assert stops == [(component.server_paths(tmp_path)[0], {"timeout": 5})]


def test_a_sigterm_after_a_standalone_run_s_record_leaves_it_standing(tmp_path):
    before = signal.getsignal(signal.SIGTERM)
    g = component.Standalone({}, tmp_path).start()
    seen: list = []

    def end(rec):
        g._on_sigterm(signal.SIGTERM, None)                # no Terminated, and no record of its own
        seen.append(component.read_exit(tmp_path)["reason"])

    assert g.finish("done", "STOP", then=end) == 0
    assert seen == ["done"] and component.read_exit(tmp_path)["reason"] == "done"
    assert component._heartbeat is None and signal.getsignal(signal.SIGTERM) is before


def test_what_an_exit_record_cannot_read_is_one_raw_line_each_and_never_a_logger_s(tmp_path, monkeypatch, capfd):
    """SIGTERM's handler writes the exit record, so what that record's writer catches on the way runs inside a
    signal's handler: each says one unbuffered line with where its error came from, no logger is called, and the
    record is written all the same."""
    from arbor import directions
    from arbor.directions import revisit
    from arbor.launcher import intake

    def gone(*_args, **_kwargs):
        raise RuntimeError("cannot be read")

    def no_logger(*_args, **_kwargs):
        raise AssertionError("a logger was called on the exit record's way")

    for module, name in ((directions, "load"), (intake, "pending"), (revisit, "left")):
        monkeypatch.setattr(module, name, gone)
    monkeypatch.setattr(component._logger, "debug", no_logger)
    session = tmp_path / "session"
    session.mkdir()
    rec = component.exit_record(session, "sigterm",
                                component.Ended(iteration=3, say=lambda _line: None, hosted=False, book=False))
    assert rec["reason"] == "sigterm" and rec["map"] is None and "intake" not in rec and "revisit" not in rec
    assert json.loads((session / component.EXIT_RECORD).read_text())["reason"] == "sigterm"
    said = [line for line in capfd.readouterr().out.splitlines() if "for an exit record" in line]
    assert [line.split(" (at ")[0] for line in said] == [
        "[arbor] component: the map could not be loaded for an exit record",
        "[arbor] component: a round's intake could not be read for an exit record",
        "[arbor] component: the changes that wait for a measurement could not be read for an exit record"]
    assert all(" (at " in line and "test_sigterm.py:" in line for line in said), said

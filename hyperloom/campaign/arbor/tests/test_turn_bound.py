# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A config's bound on one turn of the proposing agent (``agent_turn_minutes``): past it the harness ends the turn
and the same iteration goes on in the next, whose prompt holds the notes sent meanwhile. Without the key nothing
changes. A note about the work in flight once waited more than two hours for the iteration to end."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from arbor import component, interface, lifecycle
from arbor.records import account, inbox
from arbor.execute import turns
from arbor.policy import claude_loop
from arbor.tests.fake_agent import FakeSDK, Msg, error_result, init
from arbor.tests.test_iteration_safety import Turn, _identity, booked, run, stub, world  # noqa: F401 - a fixture

#: The bound the loop tests run with, in seconds, and a turn that runs past it.
BOUND_S, LONG_S = 0.3, 30.0
#: The real turn: the loop's tests put a stand-in in its place.
_real_run_claude = claude_loop._run_claude


# ── the key ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def test_without_the_key_a_turn_has_no_bound_and_the_key_is_minutes():
    assert component.agent_turn_seconds({}) is None
    assert component.agent_turn_seconds({"agent_turn_minutes": 45}) == 45 * 60
    assert component.agent_turn_seconds({"agent_turn_minutes": 12.5}) == 750
    assert component.agent_turn_seconds({"mode": "component", "agent_turn_minutes": 30}) == 1800, "either mode"


@pytest.mark.parametrize("value", [0, -1, 5, True, "60", [60], float("nan"), float("inf")])
def test_a_bound_that_is_no_number_of_at_least_ten_minutes_refuses_the_start_in_either_mode(value):
    for mode in ({}, {"mode": "component", "component": {}}):
        assert any("agent_turn_minutes" in e for e in component.config_errors({"agent_turn_minutes": value, **mode}))
    assert component.agent_turn_seconds({"agent_turn_minutes": value}) is None


@pytest.mark.parametrize("value", [10, 60, 90.5])
def test_a_bound_of_ten_minutes_or_more_is_not_refused(value):
    assert component.config_errors({"agent_turn_minutes": value}) == []


def test_the_contract_names_the_key_the_row_s_count_and_when_a_note_acts():
    doc = interface.contract()
    assert doc["config"]["top_level"]["agent_turn_minutes"] == interface.LAUNCHER_KEYS["agent_turn_minutes"]
    assert claude_loop.TURNS_ENDED in json.dumps(doc)
    assert "agent_turn_minutes" in inbox.EFFECTS[inbox.NOTE]["acted_at"]


# ── the turns of one iteration ──────────────────────────────────────────────────────────────────────────────────────


def test_a_turn_that_ends_within_the_bound_is_the_only_one():
    async def turn(text):
        return f"said: {text}"

    def again(ended, seconds):
        pytest.fail("no turn was ended")

    assert asyncio.run(claude_loop._turns_within(turn, "p", 5.0, again)) == "said: p"


def test_a_turn_past_the_bound_is_ended_and_the_next_one_gets_the_next_prompt():
    seen, ended_at = [], []

    async def turn(text):
        seen.append(text)
        if len(seen) < 3:
            try:
                await asyncio.sleep(LONG_S)
            finally:
                ended_at.append(len(seen))  # the ended turn is through before the next one starts
        return f"done after {len(seen)} turns"

    def again(ended, seconds):
        assert ended_at == list(range(1, ended + 1)) and seconds >= 0.05
        return f"turn {ended + 1}"

    assert asyncio.run(claude_loop._turns_within(turn, "turn 1", 0.05, again)) == "done after 3 turns"
    assert seen == ["turn 1", "turn 2", "turn 3"]


def test_a_turn_that_ends_by_itself_as_it_is_being_ended_stands_and_no_next_turn_starts():
    async def turn(text):
        try:
            await asyncio.sleep(LONG_S)
        except asyncio.CancelledError:
            return "its own end"
        raise AssertionError("the turn was not ended at its bound")

    def again(ended, seconds):
        pytest.fail("the turn ended by itself: no next turn")

    assert asyncio.run(claude_loop._turns_within(turn, "p", 0.05, again)) == "its own end"


def test_the_phase_s_own_cap_ends_the_turns_and_the_running_one_is_through_first():
    through = []

    async def turn(text):
        try:
            await asyncio.sleep(LONG_S)
        finally:
            await asyncio.sleep(0.05)  # what a turn's end takes: stopping what it started
            through.append(text)

    with pytest.raises(component.PhaseTimeout):
        claude_loop._run_phase(
            claude_loop._turns_within(turn, "p", 0.1, lambda ended, seconds: f"p{ended}"),
            "agent",
            {"phase_minutes": {"agent": 0.25 / 60}},
        )
    assert through[:2] == ["p", "p1"] and len(through) in (2, 3), "each turn that was started was ended"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_what_an_ended_turn_left_running_is_stopped_before_the_next_turn_starts(monkeypatch, tmp_path):
    """Through the real turn (``_run_claude``) on the fake SDK: the turn starts a process, which carries the turn's
    tag as everything a turn starts does, and never ends. It has reached its model: the bound counts from there."""
    started: list[subprocess.Popen] = []

    def hangs(prompt, options):
        async def play():
            started.append(subprocess.Popen(["sleep", "60"], env={**os.environ, **options.env}))
            yield Msg("at work")
            await asyncio.sleep(LONG_S)
            yield "never said"

        return play()

    sdk = FakeSDK(monkeypatch, [hangs, ["DONE: the second turn"]])
    at_next: list = []

    def again(ended, seconds):
        at_next.append(started[0].wait(timeout=10))  # gone already: the harness stopped it with the turn
        return "go on"

    def turn(text):
        return claude_loop._run_claude(text, str(tmp_path), allowed_tools=["Bash"], label="agent")

    try:
        out = asyncio.run(_soon(claude_loop._turns_within(turn, "start", BOUND_S, again)))
    finally:
        for p in started:
            p.kill()
            p.wait()
    assert out == "DONE: the second turn" and sdk.prompts == ["start", "go on"]
    assert len(at_next) == 1 and at_next[0] is not None
    assert turns.TURN_ENV in sdk.options[0].env


# ── a turn that has not reached its model ───────────────────────────────────────────────────────────────────────────
# The bound is for a turn that runs long. A turn that waits for a model it cannot reach has not run: ended at the
# bound inside that wait, the next turn started the wait again, the error never reached the loop, and the iteration
# was booked `agent_turn_cap` at the phase's cap, not as the model's. These drive the real turn (``_run_claude``) on
# the fake SDK; arbor/tests/test_agent_connect_retry.py holds the wait itself.

PROXY = "API Error: Couldn't connect through your proxy (ERR_PROXY_TUNNEL)"
#: A test's own limit: one whose turns would follow one another without end fails here, and does not hang.
TEST_LIMIT_S = 20.0


def _soon(coro):
    return asyncio.wait_for(coro, TEST_LIMIT_S)


def _cannot_connect(options):
    options.stderr(PROXY)
    raise RuntimeError("Command failed with exit code 1")


def _model(monkeypatch, turns: list, connect_wait_s: float, backoff_s: float | None = None) -> FakeSDK:
    """The fake SDK playing ``turns`` ("down": a start that cannot reach the model), with a turn's whole wait for
    its model ``connect_wait_s``, and ``backoff_s`` between two starts."""
    sdk = FakeSDK(monkeypatch, turns, named={"down": [_cannot_connect]})
    monkeypatch.setenv(claude_loop.CONNECT_WAIT_ENV, str(connect_wait_s))
    if backoff_s is not None:
        monkeypatch.setattr(claude_loop.turn, "CONNECT_BACKOFF_S", (backoff_s,))
    monkeypatch.setattr(claude_loop.turn, "_unreachable", None)
    monkeypatch.setattr(claude_loop.turn, "_WAIT_NOTES", None)
    return sdk


def _real_turn(tmp_path):
    return lambda text: claude_loop._run_claude(text, str(tmp_path), allowed_tools=["Bash"], label="agent")


def _no_next(ended, seconds):
    pytest.fail(f"a turn that had not reached its model was ended at the bound ({seconds:.2f} s)")


def test_a_model_out_of_reach_for_longer_than_the_bound_is_the_connect_wait_s_error_and_no_turn_is_ended(
    monkeypatch, tmp_path
):
    sdk = _model(monkeypatch, ["down"] * 50, connect_wait_s=1.0)
    began = time.monotonic()

    with pytest.raises(claude_loop.AgentLaunchError, match="ERR_PROXY_TUNNEL"):
        asyncio.run(_soon(claude_loop._turns_within(_real_turn(tmp_path), "p", 0.2, _no_next)))

    assert time.monotonic() - began >= 1.0, "after the whole connect wait, five times the bound"
    assert claude_loop._agent_symptom() == claude_loop.oc.AGENT_UNREACHABLE
    assert sdk.prompts == ["p", "p"], "one turn: its two starts, the wait between them"


def _real_for_the_agent(fake, real):
    """A turn that is ``real`` under the agent's label and ``fake`` under every other."""

    async def agent(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        return await (real if label == "agent" else fake)(prompt, cwd, allowed_tools, label=label, asks=asks)

    return agent


def test_a_model_out_of_reach_under_a_short_bound_is_booked_as_the_model_s_and_not_as_the_turn_s_cap(
    tmp_path, monkeypatch
):
    """Through the driver: the proposing turn is the real one, and the phase's cap is far above the connect wait."""
    cfg, session, ws = world(tmp_path)
    _set(cfg, agent_turn_minutes=60, phase_minutes={"agent": 8.0 / 60})
    stub(monkeypatch, ws, session, [Turn()])
    _bounded(monkeypatch, 0.2)
    fake, real = claude_loop._run_claude, _real_run_claude
    _model(monkeypatch, ["down"] * 200, connect_wait_s=1.0)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", _real_for_the_agent(fake, real))

    assert run(cfg, 1) == 0

    row = json.loads((session / "session.json").read_text())["lessons"][-1]
    assert (row["cause"], row["by"], row["metric"]) == ("agent_unreachable", "agent", None)
    assert claude_loop.TURNS_ENDED not in row, "the bound ended no turn"
    assert row[claude_loop.MODEL_WAIT] == 1.0, "one connect wait, not one per turn the bound ended"


# A model that answers and refuses the agent (a 401, a 403) before the turn's first word is a case of its own on
# main, with its own wait (``ARBOR_AGENT_REFUSED_WAIT_S``): the same rule holds it. The CLI plays it as it plays an
# outage: the refusal as a message of its own from ``<synthetic>``, its error result, exit 1.

REFUSALS = {
    "401": 'Failed to authenticate. API Error: 401 {"type":"error","error":{"type":"authentication_error",'
    '"message":"invalid x-api-key"}}',
    "403": "Failed to authenticate. API Error: 403 the gateway returned Forbidden. Reason: Access denied due to "
    "network rules.",
}


def _refuses(said: str, result_model: str | None = None):
    """A start the model refuses with ``said``. ``result_model``: the model the CLI's error result names (the real
    SDK's names none; main's own fake of a refusal leaves the shared fake's default on it, and an error result is
    no word from the model under either)."""

    def refused(prompt, options):
        async def play():
            options.stderr("Ignoring 6 permissions.allow entries: this workspace has not been trusted.")
            yield Msg(said, model=claude_loop.SYNTHETIC_MODEL)
            result = error_result(said)
            result.model = result_model
            yield result
            raise RuntimeError(f"Claude Code returned an error result: {said} (exit code: 1)")

        return play()

    return refused


def _refusing_model(monkeypatch, said: str, refused_wait_s: float, result_model: str | None = None) -> FakeSDK:
    """The fake SDK whose every start is refused with ``said``, a turn's whole wait for it ``refused_wait_s``."""
    sdk = _model(monkeypatch, [_refuses(said, result_model)] * 200, connect_wait_s=30.0)
    monkeypatch.setenv(claude_loop.REFUSED_WAIT_ENV, str(refused_wait_s))
    return sdk


@pytest.mark.parametrize("status", sorted(REFUSALS))
@pytest.mark.parametrize("result_model", [None, "claude-test"], ids=["as_the_cli", "as_main_s_fake"])
def test_a_model_that_refuses_for_longer_than_the_bound_is_the_refused_wait_s_error_and_no_turn_is_ended(
    monkeypatch, tmp_path, status, result_model
):
    sdk = _refusing_model(monkeypatch, REFUSALS[status], refused_wait_s=1.0, result_model=result_model)
    began = time.monotonic()

    with pytest.raises(claude_loop.AgentLaunchError, match=f"API Error: {status}"):
        asyncio.run(_soon(claude_loop._turns_within(_real_turn(tmp_path), "p", 0.2, _no_next)))

    assert time.monotonic() - began >= 1.0, "after the whole refused wait, five times the bound"
    assert claude_loop._agent_symptom() == claude_loop.oc.AGENT_UNREACHABLE
    assert f"API Error: {status}" in claude_loop.turn._unreachable
    assert sdk.prompts == ["p", "p"], "one turn: its two starts, the refused wait between them"


@pytest.mark.parametrize("status", sorted(REFUSALS))
@pytest.mark.parametrize("key", [True, False], ids=["under_a_short_bound", "without_the_key"])
def test_a_model_that_refuses_is_booked_under_a_short_bound_as_main_books_it_without_the_key(
    tmp_path, monkeypatch, status, key
):
    """Through the driver, the proposing turn the real one. Without the key: main's booking, pinned here. With it,
    and a bound a fifth of the refused wait: the same row, and no turn the bound ended."""
    cfg, session, ws = world(tmp_path)
    _set(cfg, phase_minutes={"agent": 8.0 / 60}, **({"agent_turn_minutes": 60} if key else {}))
    stub(monkeypatch, ws, session, [Turn()])
    _bounded(monkeypatch, 0.2)
    fake, real = claude_loop._run_claude, _real_run_claude
    sdk = _refusing_model(monkeypatch, REFUSALS[status], refused_wait_s=1.0)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", _real_for_the_agent(fake, real))

    assert run(cfg, 1) == 0

    row = json.loads((session / "session.json").read_text())["lessons"][-1]
    assert (row["cause"], row["by"], row["metric"]) == ("agent_unreachable", "agent", None)
    assert claude_loop.TURNS_ENDED not in row, "the bound ended no turn"
    assert row[claude_loop.MODEL_WAIT] == 1.0, "one refused wait, not one per turn the bound ended"
    assert len(sdk.prompts) == 2 and len(set(sdk.prompts)) == 1, "one turn: its two starts"
    assert ("ONE TURN'S LENGTH" in sdk.prompts[0]) is key
    assert f"API Error: {status}" in claude_loop.turn._unreachable


def test_a_turn_that_reaches_its_model_late_has_the_whole_bound_from_then_and_is_ended_at_it(monkeypatch, tmp_path):
    said, ends = [], []

    def late(prompt, options):
        async def play():
            yield Msg("at work")
            await asyncio.sleep(0.1)
            said.append("half the bound after it reached its model")
            await asyncio.sleep(LONG_S)
            yield "never said"

        return play()

    sdk = _model(monkeypatch, ["down", late, ["DONE: the next turn"]], connect_wait_s=5.0, backoff_s=0.4)

    def again(ended, seconds):
        ends.append((ended, seconds))
        return "go on"

    began = time.monotonic()
    out = asyncio.run(_soon(claude_loop._turns_within(_real_turn(tmp_path), "start", 0.2, again)))

    assert out == "DONE: the next turn" and sdk.prompts == ["start", "start", "go on"]
    assert said, "the 0.4 s it waited for its model are not the turn's: it ran half its bound and more"
    [(ended, seconds)] = ends
    assert ended == 1 and 0.2 <= seconds < 0.4, "what the turn ran, from its model's first message"
    assert time.monotonic() - began >= 0.6


def test_the_cli_s_own_messages_of_an_outage_are_no_word_from_the_model_and_the_bound_does_not_count(
    monkeypatch, tmp_path
):
    """An outage as the CLI reports it: its ``init`` message, which names no model, then the failed call as a
    message of its own from ``<synthetic>``, then its error result. None of them is the model's."""

    def of_the_cli(msg):
        msg.model = None  # the SDK's system message and its result name no model
        return msg

    def outage(prompt, options):
        async def play():
            yield of_the_cli(init([]))
            yield Msg(PROXY, model=claude_loop.SYNTHETIC_MODEL)
            yield of_the_cli(error_result(PROXY))

        return play()

    sdk = _model(monkeypatch, [outage] * 50, connect_wait_s=1.0)
    began = time.monotonic()

    with pytest.raises(claude_loop.AgentLaunchError, match="ERR_PROXY_TUNNEL"):
        asyncio.run(_soon(claude_loop._turns_within(_real_turn(tmp_path), "p", 0.2, _no_next)))

    assert time.monotonic() - began >= 1.0 and sdk.prompts == ["p", "p"]
    assert claude_loop._agent_symptom() == claude_loop.oc.AGENT_UNREACHABLE


def test_a_turn_that_goes_on_talking_is_ended_at_the_bound_from_its_first_message_not_from_its_last(
    monkeypatch, tmp_path
):
    def talks(prompt, options):
        async def play():
            for n in range(20):  # a second of messages, one every 0.05 s
                yield Msg(f"step {n}")
                await asyncio.sleep(0.05)

        return play()

    sdk, ends = _model(monkeypatch, [talks, ["DONE: the next turn"]], connect_wait_s=1.0), []

    def again(ended, seconds):
        ends.append((ended, seconds))
        return "go on"

    out = asyncio.run(_soon(claude_loop._turns_within(_real_turn(tmp_path), "start", 0.2, again)))

    assert out == "DONE: the next turn" and sdk.prompts == ["start", "go on"]
    [(ended, seconds)] = ends
    assert ended == 1 and 0.2 <= seconds < 0.5, "a later message does not start the bound again"


def test_the_phase_s_cap_ends_a_turn_that_waits_for_its_model_as_it_does_without_the_bound(monkeypatch, tmp_path):
    sdk = _model(monkeypatch, ["down"] * 50, connect_wait_s=30.0)
    began = time.monotonic()

    with pytest.raises(component.PhaseTimeout):
        claude_loop._run_phase(
            claude_loop._turns_within(_real_turn(tmp_path), "p", 0.1, _no_next),
            "agent",
            {"phase_minutes": {"agent": 0.5 / 60}},
        )

    assert time.monotonic() - began < 5, "at the cap, not at the connect wait's end"
    assert sdk.prompts == ["p"] and "ERR_PROXY_TUNNEL" in claude_loop.turn._unreachable


def test_a_host_s_deadline_ends_a_turn_that_waits_for_its_model_as_it_does_without_the_bound(monkeypatch, tmp_path):
    sdk = _model(monkeypatch, ["down"] * 50, connect_wait_s=30.0)
    config = {"mode": "component", "component": {"seconds": 3600}, "session_root": str(tmp_path)}
    # 0.5 s are left before the deadline's margin; the phase's cap is far above it
    component.resolve_deadline(config, tmp_path, now=time.time() - 3600 + component.DEADLINE_MARGIN_S + 0.5)
    began = time.monotonic()

    with pytest.raises(component.PhaseTimeout, match="agent phase cut by the deadline") as cut:
        claude_loop._run_phase(claude_loop._turns_within(_real_turn(tmp_path), "p", 0.1, _no_next), "agent", config)

    assert cut.value.by_deadline and time.monotonic() - began < 5
    assert sdk.prompts == ["p"] and "ERR_PROXY_TUNNEL" in claude_loop.turn._unreachable


# ── the loop ────────────────────────────────────────────────────────────────────────────────────────────────────────


def _slow_first(monkeypatch, n_slow: int = 1, during=None):
    """The stubbed agent's first ``n_slow`` proposing turns edit the tree and then never end; the next is the
    stub's own. ``during``: called once the first has made its edit. The prompts and what each turn found."""
    fake, seen = claude_loop._run_claude, {"prompts": [], "found": [], "labels": []}

    async def agent(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        seen["labels"].append(label)
        if label != "agent":
            return await fake(prompt, cwd, allowed_tools, label=label, asks=asks)
        seen["prompts"].append(prompt)
        ws = Path(seen["ws"])
        seen["found"].append((ws / "serve.py").read_text())
        if len(seen["prompts"]) <= n_slow:
            (ws / "serve.py").write_text("x = 7  # half done\n")
            if during is not None and len(seen["prompts"]) == 1:
                during()
            await asyncio.sleep(LONG_S)
        return await fake(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", agent)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", agent)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", agent)
    return seen


def _bounded(monkeypatch, seconds: float = BOUND_S):
    """The config's key stands, and a minute of it is a moment: the loop reads the bound here."""
    real = component.agent_turn_seconds
    monkeypatch.setattr(component, "agent_turn_seconds", lambda config: seconds if real(config) else None)


def _set(cfg: Path, **keys) -> None:
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), **keys}))


def _answers(session: Path, msg_id: str) -> list[str]:
    path = session / lifecycle.JOURNAL
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [e["status"] for e in rows if e.get("name") == inbox.EVENT and e.get("id") == msg_id]


def test_a_note_sent_inside_a_long_turn_is_in_the_iteration_s_next_turn_and_nothing_is_booked_for_the_cut(
    tmp_path, monkeypatch
):
    cfg, session, ws = world(tmp_path)
    _set(cfg, agent_turn_minutes=60)
    stub(monkeypatch, ws, session, [Turn()])
    _bounded(monkeypatch)
    inbox.send(session, inbox.NOTE, {"text": "the first note"}, envelope=inbox.Envelope(msg_id="n1", sender="host"))
    seen = _slow_first(
        monkeypatch,
        during=lambda: inbox.send(
            session,
            inbox.NOTE,
            {"text": "the kv cache change is merged already"},
            envelope=inbox.Envelope(msg_id="n2", sender="host"),
        ),
    )
    seen["ws"] = ws

    assert run(cfg, 1) == 0

    first, second = seen["prompts"]
    assert "## ONE TURN'S LENGTH" in first and "`agent_turn_minutes`" in first and "the first note" in first
    assert "THIS ITERATION GOES ON" not in first and "the kv cache change" not in first
    assert second.startswith("## THIS ITERATION GOES ON") and "turn 2 of the same iteration" in second
    assert "the kv cache change is merged already" in second, "the note sent inside the turn"
    assert second.endswith(first), "and the iteration's own prompt, whole, with its first note"
    assert seen["found"] == ["x = 1\n", "x = 7  # half done\n"], "the ended turn's work is in the tree"
    assert _answers(session, "n2")[-1] == inbox.APPLIED and _answers(session, "n1")[-1] == inbox.APPLIED
    # One iteration, measured as the turn that ended left it: no row of the cut, no cause of a cap, no streak.
    [row] = booked(session, 1)
    assert row["change"] == "x = 2" and row["metric"] == 90.0 and row[claude_loop.TURNS_ENDED] == 1
    state = json.loads((session / "session.json").read_text())
    assert state["invalid_streak"] == 0 and state["iteration"] == 1
    assert not [r for r in state["lessons"] if r.get("cause") == "agent_turn_cap"]
    assert seen["labels"].count("agent") == 2 and seen["labels"].count("bench") == 1


def test_a_third_turn_holds_the_notes_of_both_ended_turns_and_the_last_words_of_the_second(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    _set(cfg, agent_turn_minutes=60)
    stub(monkeypatch, ws, session, [Turn()])
    _bounded(monkeypatch)
    fake, prompts = claude_loop._run_claude, []

    async def agent(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        if label == "agent":
            prompts.append(prompt)
            n = len(prompts)
            if n <= 2:
                inbox.send(
                    session,
                    inbox.NOTE,
                    {"text": f"note of turn {n}"},
                    envelope=inbox.Envelope(msg_id=f"n{n}", sender="host"),
                )
                try:
                    await asyncio.sleep(LONG_S)
                finally:  # what the real turn's meter writes as the turn is cut (arbor/records/turn_metrics.py)
                    _line(session, 1, "agent", account.CUT, f"turn {n} got as far as step {n}")
        return await fake(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", agent)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", agent)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", agent)

    assert run(cfg, 1) == 0

    first, second, third = prompts
    assert "note of turn 1" in second and "note of turn 2" not in second
    assert "> turn 1 got as far as step 1" in second, "the ended turn's last words, from the account"
    assert "turn 3 of the same iteration" in third
    assert "note of turn 1" in third and "note of turn 2" in third, "a cold turn reads every note since the first"
    assert "> turn 2 got as far as step 2" in third and "step 1" not in third, "the last ended turn's words"
    assert third.endswith(first)
    [row] = booked(session, 1)
    assert row[claude_loop.TURNS_ENDED] == 2 and row["metric"] == 90.0


def test_without_the_key_a_long_turn_runs_on_and_its_prompt_and_row_are_as_before(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn()])
    _bounded(monkeypatch, 0.05)  # the key is absent: there is nothing to read
    fake, prompts = claude_loop._run_claude, []

    async def agent(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        if label == "agent":
            prompts.append(prompt)
            await asyncio.sleep(0.4)  # many times the bound a key would have set
        return await fake(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", agent)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", agent)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", agent)
    inbox.send(session, inbox.NOTE, {"text": "a note"}, envelope=inbox.Envelope(msg_id="n1", sender="host"))

    assert run(cfg, 1) == 0

    assert len(prompts) == 1 and "ONE TURN'S LENGTH" not in prompts[0] and "agent_turn_minutes" not in prompts[0]
    [row] = booked(session, 1)
    assert row["metric"] == 90.0 and claude_loop.TURNS_ENDED not in row


def test_the_bound_ends_no_server_turn_no_bench_turn_and_no_forge(tmp_path, monkeypatch):
    """Each takes several times the bound and runs to its end: the bound is the proposing turn's alone, and its
    time starts with that turn, after the forge."""
    cfg, session, ws = world(tmp_path)
    _set(cfg, agent_turn_minutes=60)
    stub(monkeypatch, ws, session, [Turn()])
    _bounded(monkeypatch, 0.1)
    fake, order = claude_loop._run_claude, []

    async def agent(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        order.append(label)
        if label in ("server", "bench"):
            await asyncio.sleep(0.5)
        return await fake(prompt, cwd, allowed_tools, label=label, asks=asks)

    def forge(*a, **k):
        order.append("forge")
        time.sleep(0.5)
        return {}

    monkeypatch.setattr(claude_loop.measure, "_run_claude", agent)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", agent)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", agent)
    monkeypatch.setattr(claude_loop.propose, "_forge_step", forge)

    assert run(cfg, 1) == 0

    assert order[:4] == ["forge", "agent", "server", "bench"] and order.count("agent") == 1
    [row] = booked(session, 1)
    assert row["metric"] == 90.0 and claude_loop.TURNS_ENDED not in row


def test_the_agent_phase_s_cap_still_cuts_the_iteration_whose_turns_never_end(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    _set(cfg, agent_turn_minutes=60, phase_minutes={"agent": 1.0 / 60})
    stub(monkeypatch, ws, session, [Turn()])
    _bounded(monkeypatch)
    seen = _slow_first(monkeypatch, n_slow=99)
    seen["ws"] = ws

    assert run(cfg, 1) == 0

    row = json.loads((session / "session.json").read_text())["lessons"][-1]
    assert (row["cause"], row["by"], row["metric"]) == ("agent_turn_cap", "agent", None), "as before the key"
    assert row[claude_loop.TURNS_ENDED] >= 1 and len(seen["prompts"]) == row[claude_loop.TURNS_ENDED] + 1
    assert (ws / "serve.py").read_text() == "x = 1\n", "a cap discards what the turns left, as it did"


# ── the next turn's prompt ──────────────────────────────────────────────────────────────────────────────────────────


def _line(session: Path, iteration: int, turn: str, ended: str, *said: str, sub: bool = False) -> None:
    rec = {
        "schema": account.SCHEMA,
        "turn": turn,
        "iteration": iteration,
        "ended": ended,
        "blocks": [{"at": "t", "text": text, **({"sub": True} if sub else {})} for text in said],
    }
    with (session / account.FILE).open("a") as f:
        f.write(json.dumps(rec) + "\n")


def test_the_next_turn_reads_the_last_words_of_the_turn_that_was_cut(tmp_path):
    assert claude_loop._said_last(tmp_path, 3) == "", "no account: the turn starts without"
    _line(tmp_path, 3, "agent", account.CUT, "I will try the cache first.", "The build is at step 2 of 4.")
    _line(tmp_path, 3, "critic", account.CUT, "the critic's")
    _line(tmp_path, 2, "agent", account.CUT, "another iteration's")
    _line(tmp_path, 3, "agent", account.DONE, "a turn that ended by itself")
    assert claude_loop._said_last(tmp_path, 3) == "I will try the cache first.\nThe build is at step 2 of 4."
    assert claude_loop._said_last(tmp_path, 3, limit=12) == "[...] step 2 of 4."
    said = claude_loop._turn_goes_on(1, 3600, claude_loop._said_last(tmp_path, 3), "## Notes from the host\n- n\n")
    assert "> The build is at step 2 of 4." in said and said.endswith("## Notes from the host\n- n\n")
    assert "ran 60 min" in said and "account.jsonl" in said
    assert "account.jsonl" not in claude_loop._turn_goes_on(1, 3600), "nothing was said: nothing is quoted"


# ── an owed skill and a turn that goes on ───────────────────────────────────────────────────────────────────────────
# What an iteration owes is one object over its turns (``_Owes``). A turn that goes on is cold: the skill the ended
# turn called is not in its context, so that call must not let its first read of the code pass.

CODE = "/ws/vllm"
TIPS = {
    "skill": "tips",
    "why": "before_read",
    "unpaid": "refuse",
    "at": "read",
    "roots": [CODE],
    "folders": ["/repo/.claude/skills/tips"],
}
READS = {"tool_name": "Read", "tool_input": {"file_path": f"{CODE}/vllm/attention.py"}}
INVOKES = {"tool_name": "Skill", "tool_input": {"skill": "tips"}}


def _hook(options, event: str):
    """The turn's hook for ``event``, as the SDK would call it: its answer to one call of the main agent."""
    [matcher] = options.hooks[event]
    [hook] = matcher.hooks
    return lambda **given: hook({"hook_event_name": event, **given}, None, {"signal": None})


def _refused(said: dict) -> bool:
    return (said.get("hookSpecificOutput") or {}).get("permissionDecision") == "deny"


def _real_proposing_turn(monkeypatch):
    """The proposing turn is the real one (on the fake SDK); once it ends by itself the stub's own makes its edit."""
    fake, real = claude_loop._run_claude, _real_run_claude

    async def agent(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        if label == "agent":
            await real(prompt, cwd, allowed_tools, label=label, asks=asks)
        return await fake(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", agent)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", agent)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", agent)


def test_a_skill_the_ended_turn_called_does_not_let_the_cold_next_turn_read_the_code(tmp_path, monkeypatch):
    """Through the driver, the proposing turn real on the fake SDK. The first turn calls the skill, reads the code
    and is ended at the bound. The next turn's first read of the code is refused until it calls the skill itself;
    the row keeps the iteration's account."""
    cfg, session, ws = world(tmp_path)
    _set(cfg, agent_turn_minutes=60)
    stub(monkeypatch, ws, session, [Turn()])
    _bounded(monkeypatch)
    owes = claude_loop._Owes([dict(TIPS)])
    monkeypatch.setattr(claude_loop.propose, "_turn_owes", lambda *a, **k: owes)
    seen: dict = {}

    def first(prompt, options):
        async def play():
            before, used = _hook(options, "PreToolUse"), _hook(options, "PostToolUse")
            seen["refused before the skill"] = _refused(await before(**READS))
            await before(**INVOKES)
            await used(**INVOKES)
            seen["read after the skill"] = not _refused(await before(**READS))
            yield Msg("the skill is read, and the code")
            await asyncio.sleep(LONG_S)

        return play()

    def second(prompt, options):
        async def play():
            before, used = _hook(options, "PreToolUse"), _hook(options, "PostToolUse")
            seen["the cold turn's read"] = _refused(await before(**READS))
            await before(**INVOKES)
            await used(**INVOKES)
            seen["its read after its own call"] = not _refused(await before(**READS))
            seen["its end"] = await _hook(options, "Stop")()
            yield Msg("DONE")

        return play()

    sdk = _model(monkeypatch, [first, second], connect_wait_s=1.0)
    _real_proposing_turn(monkeypatch)

    assert run(cfg, 1) == 0

    assert len(sdk.prompts) == 2 and sdk.prompts[1].startswith("## THIS ITERATION GOES ON")
    assert seen["refused before the skill"] and seen["read after the skill"], "the first turn, as without the key"
    assert seen["the cold turn's read"], "the ended turn's Skill call is not the next turn's: its read is refused"
    assert seen["its read after its own call"] and seen["its end"] == {}
    [row] = booked(session, 1)
    assert row["skills_owed"] == [{"skill": "tips", "why": "before_read", "state": "used"}]
    assert row[claude_loop.TURNS_ENDED] == 1 and row["metric"] == 90.0
    assert len(owes.calls) == 2 and owes.holds == 0, "the row's account is the iteration's, over both turns"


def test_a_next_turn_s_gate_starts_afresh_and_the_iteration_s_account_stays():
    owes = claude_loop._Owes(
        [dict(TIPS)],
        checked=True,
        calls=[{"tool": "Skill", "input": {"skill": "tips"}}],
        issued=[{"tool": "Skill", "input": {"skill": "tips"}}],
        reads={"tips"},
        denials={"tips": claude_loop.OWED_DENIALS},
        holds=1,
    )
    owes.next_turn()
    assert owes.issued == [] and owes.denials == {}, "no call of the ended turn passes a read, and none was refused"
    assert len(owes.calls) == 1 and owes.holds == 1 and owes.reads == {"tips"}
    assert owes.record() == [{"skill": "tips", "why": "before_read", "state": "used"}]


# ── the other agent backend ─────────────────────────────────────────────────────────────────────────────────────────
# Its turn runs in a thread, which cannot be ended, and gives no message from a model: the key bounds none of its
# turns. So its prompt must not promise a bound, and the start says that the key does nothing there.


@pytest.mark.parametrize("name", sorted(component.OTHER_AGENT_BACKENDS))
def test_on_the_other_agent_backend_the_key_gives_no_bound_and_the_start_says_so(name):
    config, env = {"agent_turn_minutes": 30}, {"ARBOR_AGENT_BACKEND": name.upper()}
    assert component.agent_turn_seconds(config, env) is None
    [said] = component.agent_turn_warnings(config, env)
    assert "agent_turn_minutes is 30" in said and name in said and "default agent backend's turns only" in said
    assert component.agent_turn_seconds(config, {"ARBOR_AGENT_BACKEND": "claude"}) == 1800
    assert component.agent_turn_seconds(config, {}) == 1800 and component.agent_turn_warnings(config, {}) == []
    assert component.agent_turn_warnings({}, env) == [], "without the key there is nothing to say"


def test_on_the_other_agent_backend_no_turn_is_ended_and_its_prompt_promises_no_bound(tmp_path, monkeypatch, capsys):
    """Through the driver, the proposing turn the real ``_run_claude`` on a stand-in for the other backend's
    module: a turn of several times the bound runs to its end, alone, and is told of no bound."""
    cfg, session, ws = world(tmp_path)
    _set(cfg, agent_turn_minutes=60)
    stub(monkeypatch, ws, session, [Turn()])
    _bounded(monkeypatch, 0.1)
    prompts = []

    def backend_run(prompt, cwd, allowed_tools, label):
        prompts.append(prompt)
        time.sleep(0.6)
        return "DONE"

    monkeypatch.setitem(sys.modules, "arbor.policy.openai_backend", type(sys)("openai_backend"))
    sys.modules["arbor.policy.openai_backend"].run = backend_run
    monkeypatch.setenv("ARBOR_AGENT_BACKEND", "openai")
    _real_proposing_turn(monkeypatch)

    assert run(cfg, 1) == 0

    [prompt] = prompts
    assert "ONE TURN'S LENGTH" not in prompt and "agent_turn_minutes" not in prompt
    [row] = booked(session, 1)
    assert row["metric"] == 90.0 and claude_loop.TURNS_ENDED not in row
    said = capsys.readouterr().err
    assert "WARNING: agent_turn_minutes is 60, and ARBOR_AGENT_BACKEND is openai" in said


# ── the turn's meter and the next prompt ────────────────────────────────────────────────────────────────────────────


def test_the_real_turn_s_account_of_a_cut_is_what_the_next_prompt_quotes(tmp_path, monkeypatch):
    """The two halves together, through the driver with the real turn on the fake SDK: the turn's meter writes its
    line (``ended: cut``, the iteration's number) before the next prompt is built, and that prompt quotes it. A
    second ended turn that said nothing quotes nothing, and not the first one's words."""
    from arbor.tests.fake_agent import Tool

    cfg, session, ws = world(tmp_path)
    _set(cfg, agent_turn_minutes=60)
    stub(monkeypatch, ws, session, [Turn()])
    _bounded(monkeypatch)

    def says(*blocks):
        def turn(prompt, options):
            async def play():
                yield Msg(*blocks)
                await asyncio.sleep(LONG_S)

            return play()

        return turn

    sdk = _model(
        monkeypatch,
        [
            says("I will try the cache first.", "The build is at step 2 of 4."),
            says(Tool("Bash", command="make -j")),
            ["DONE"],
        ],
        connect_wait_s=1.0,
    )
    _real_proposing_turn(monkeypatch)

    assert run(cfg, 1) == 0

    first, second, third = sdk.prompts
    assert "> I will try the cache first.\n> The build is at step 2 of 4." in second
    assert "turn 3 of the same iteration" in third
    assert "What that turn said last" not in third and "the cache first" not in third.replace(first, "")
    lines = account.read(session, 1, "agent")
    assert [r["ended"] for r in lines] == [account.CUT, account.CUT, account.DONE]
    assert all(r["iteration"] == 1 for r in lines)
    [row] = booked(session, 1)
    assert row[claude_loop.TURNS_ENDED] == 2 and row["metric"] == 90.0


# ── a note read that fails inside the iteration ─────────────────────────────────────────────────────────────────────


def test_an_inbox_that_cannot_be_read_as_a_turn_goes_on_costs_no_iteration_and_answers_no_note(
    tmp_path, monkeypatch, capsys
):
    cfg, session, ws = world(tmp_path)
    _set(cfg, agent_turn_minutes=60)
    stub(monkeypatch, ws, session, [Turn()])
    _bounded(monkeypatch)
    real_notes, fault = inbox.notes, []

    def notes(session_dir):
        if fault:
            raise OSError(5, "Input/output error")
        return real_notes(session_dir)

    def during():
        inbox.send(
            session, inbox.NOTE, {"text": "sent inside the turn"}, envelope=inbox.Envelope(msg_id="n2", sender="host")
        )
        fault.append("the storage fails from here")

    monkeypatch.setattr(inbox, "notes", notes)
    seen = _slow_first(monkeypatch, during=during)
    seen["ws"] = ws

    assert run(cfg, 1) == 0

    first, second = seen["prompts"]
    assert second.startswith("## THIS ITERATION GOES ON") and second.endswith(first)
    assert "sent inside the turn" not in second
    assert inbox.APPLIED not in _answers(session, "n2"), "in no prompt yet: it waits for the next that can read it"
    assert seen["found"] == ["x = 1\n", "x = 7  # half done\n"], "the ended turn's work is kept"
    [row] = booked(session, 1)
    assert row["metric"] == 90.0 and row[claude_loop.TURNS_ENDED] == 1 and row.get("cause") != "agent_failed"
    assert "the inbox could not be read as the iteration's next turn starts" in capsys.readouterr().err


# ── a bound at or above the agent phase's cap ───────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "config, cap",
    [
        ({"agent_turn_minutes": 240}, "240 min (`phase_minutes.agent`"),  # standalone's default
        ({"agent_turn_minutes": 300}, "240 min (`phase_minutes.agent`"),
        ({"agent_turn_minutes": 30, "phase_minutes": {"agent": 30}}, "30 min (`phase_minutes.agent`"),
        (
            {"agent_turn_minutes": 45, "mode": "component", "component": {"phase_minutes": {"agent": 40}}},
            "40 min (`component.phase_minutes.agent`",
        ),
    ],
)
def test_a_bound_at_or_above_the_agent_phase_s_cap_is_said_at_the_start(config, cap):
    [said] = component.agent_turn_warnings(config, {})
    assert f"agent_turn_minutes is {config['agent_turn_minutes']}, at or above the agent phase's cap of {cap}" in said
    assert "no turn is ended" in said


@pytest.mark.parametrize(
    "config",
    [
        {"agent_turn_minutes": 239},
        {"agent_turn_minutes": 30, "phase_minutes": {"agent": 31}},
        {"agent_turn_minutes": 600, "phase_minutes": {"agent": 0}},  # no cap: the bound stands
        {"agent_turn_minutes": 600, "mode": "component", "component": {"phase_minutes": {"agent": -1}}},
        {"agent_turn_minutes": 30, "mode": "component", "component": {"phase_minutes": {"agent": "soon"}}},
        {"phase_minutes": {"agent": 5}},
    ],
)
def test_a_bound_under_the_cap_or_with_no_cap_or_no_key_says_nothing_at_the_start(config):
    assert component.agent_turn_warnings(config, {}) == []


def test_a_host_s_deadline_nearer_than_the_bound_is_not_the_phase_s_cap_and_says_nothing(tmp_path):
    """The warning is of the phase's own cap, the same in every job of a campaign. A host's deadline that leaves
    less than the bound cuts this job's iteration as it always did, and the next job's turns are ended at the key."""
    config = {
        "agent_turn_minutes": 30,
        "mode": "component",
        "session_root": str(tmp_path),
        "component": {"seconds": 3600, "phase_minutes": {"agent": 240}},
    }
    component.resolve_deadline(config, tmp_path, now=time.time() - 3600 + component.DEADLINE_MARGIN_S + 60)
    assert component.turn_seconds(config, "agent") <= 60, "a minute is left before the deadline's margin"

    assert component.agent_turn_warnings(config, {}) == []
    [said] = component.agent_turn_warnings({**config, "agent_turn_minutes": 240}, {})
    assert "at or above the agent phase's cap of 240 min (`component.phase_minutes.agent`" in said


def test_arbor_check_gives_the_key_s_warnings_before_a_start_standalone_and_under_a_host(tmp_path, monkeypatch):
    from arbor.cli import check

    cfg, session, ws = world(tmp_path)

    def warned() -> list[str]:
        return [w for w in check.check(str(cfg))["warnings"] if w.startswith("agent_turn_minutes is 60")]

    _set(cfg, agent_turn_minutes=60, phase_minutes={"agent": 45})
    [said] = warned()
    assert "at or above the agent phase's cap of 45 min (`phase_minutes.agent`" in said
    _set(cfg, mode="component", component={"seconds": 3600, "phase_minutes": {"agent": 45}})
    [said] = warned()
    assert "at or above the agent phase's cap of 45 min (`component.phase_minutes.agent`" in said, "under a host"
    monkeypatch.setenv("ARBOR_AGENT_BACKEND", "gpt")
    [said] = warned()
    assert "ARBOR_AGENT_BACKEND is gpt" in said, "under a host, the other backend"
    _set(cfg, agent_turn_minutes=30)
    monkeypatch.delenv("ARBOR_AGENT_BACKEND")
    assert check.check(str(cfg))["warnings"] and not [
        w for w in check.check(str(cfg))["warnings"] if "agent_turn_minutes" in w
    ], "a bound that ends turns"


def test_the_start_of_a_run_says_that_its_bound_is_never_reached(tmp_path, monkeypatch, capsys):
    cfg, session, ws = world(tmp_path)
    _set(cfg, agent_turn_minutes=60, phase_minutes={"agent": 45})
    stub(monkeypatch, ws, session, [Turn()])

    assert run(cfg, 1) == 0

    assert "WARNING: agent_turn_minutes is 60, at or above the agent phase's cap of 45 min" in capsys.readouterr().err

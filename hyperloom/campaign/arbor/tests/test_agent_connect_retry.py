# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""An agent that cannot reach its model is started again before the iteration is booked.

Under Hyperloom, a gateway outage once made several agent starts in
a row fail with `API Error: Couldn't connect through your proxy (ERR_PROXY_TUNNEL)`; the
not-measured streak then ended a long run. These drive `_run_claude` against a fake SDK.
"""

from __future__ import annotations

import asyncio

import pytest

from arbor import component
from arbor.policy import claude_loop
from arbor.tests.fake_agent import OPTIONS, FakeSDK, Msg, error_result

PROXY = "API Error: Couldn't connect through your proxy (ERR_PROXY_TUNNEL)"
# A gateway that answers and refuses: the CLI's line, and the notice a healthy turn's stderr carries too.
REFUSED_403 = ("Failed to authenticate. API Error: 403 the gateway returned Forbidden. Reason: Access denied due to "
               "network rules.")
TRUST_NOTICE = "Ignoring 6 permissions.allow entries from .claude/settings.json: this workspace has not been trusted."


def _says(line: str):
    """A step: the CLI writes ``line`` to its stderr."""
    return lambda options: options.stderr(line)


def _exits(text: str = "Command failed with exit code 1"):
    """A step: the CLI exits with ``text``, a fresh error each time it is played."""
    def step(options):
        raise RuntimeError(text)
    return step


EXIT_403 = f"Claude Code returned an error result: {REFUSED_403} (exit code: 1)"
SYNTHETIC = claude_loop.SYNTHETIC_MODEL
#: The line the CLI puts into the stream after a response cut off mid-stream, as a user's message.
RESUME = ("Your response above was cut off mid-stream. Resume directly from where it stops, with no apology and "
          "no recap. DONE: not the agent's")
#: The outcomes a test's script names, as the CLI plays them; any other name is the agent's text. A message is an
#: assistant's unless it says ``model=None``: a user's carries no model, and is how the CLI's own words arrive.
OUTCOMES = {
    "proxy_stderr": [_says(PROXY), _exits()],                                 # the CLI's stderr, then exit 1
    "proxy_result": [error_result(PROXY), _exits()],                          # its own error result, then exit 1
    # What the CLI really does: the API error as an assistant message of its own, from the model "<synthetic>",
    # then an error result.
    "synthetic": [Msg(PROXY, model=SYNTHETIC), error_result(PROXY), _exits()],
    "synthetic_exit0": [Msg(PROXY, model=SYNTHETIC), error_result(PROXY)],
    # As the CLI does it: the synthetic message, the error result, exit 1.
    "refused": [_says(TRUST_NOTICE), Msg(REFUSED_403, model=SYNTHETIC), error_result(REFUSED_403), _exits(EXIT_403)],
    # A 403 named only in the CLI's stderr: not the model's answer.
    "status_on_stderr_only": [_says("API Error: 403 (a notice about something else)"), _exits()],
    "rate_limit": [_says("API Error: 429 rate limited, try again later"), _exits()],
    "half_then_refused": [Msg("editing serve.py"), error_result(REFUSED_403), _exits(EXIT_403)],
    "bad_model": [_says("API Error: 400 Claude Code 2.1.273 does not support this model"), _exits()],
    "half_then_proxy": [Msg("editing serve.py"), _says(PROXY), _exits()],                     # text first: work
    # The CLI's own line as a user's message, between two of the agent's.
    "cut_then_resumed": [Msg("FINDING: the indexer"), Msg(RESUME, model=None), Msg("DONE: x")],
    # The CLI's line alone, then the call fails: the agent wrote nothing.
    "resume_line_then_proxy": [Msg(RESUME, model=None), _says(PROXY), _exits()],
    # A gateway that sends no model name: an assistant's message all the same.
    "no_model_name": [Msg("DONE: through a gateway", model="")],
    # Text in the stream, and none of it the agent's.
    "users_text_only": [Msg(RESUME, model=None)],
}


class _Calls:
    """``calls["n"]``: how many turns the fake SDK was asked for."""

    def __init__(self, sdk: FakeSDK):
        self.sdk = sdk

    def __getitem__(self, key):
        return len(self.sdk.prompts)


@pytest.fixture
def sdk(monkeypatch):
    """The shared fake SDK, playing a script of outcomes by name (OUTCOMES), and no real sleeps."""
    script: list = []
    sleeps: list = []
    fake = FakeSDK(monkeypatch, named=OUTCOMES, without=tuple(set(OPTIONS) - {"cwd", "allowed_tools",
                                                                            "permission_mode", "stderr"}))
    fake.turns = script          # the test sets it after the fixture: the same list

    async def fake_sleep(s):
        sleeps.append(s)

    monkeypatch.setattr(claude_loop.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(claude_loop.turn, "_unreachable", None)
    monkeypatch.setattr(claude_loop.turn, "_WAIT_NOTES", None)
    monkeypatch.delenv(claude_loop.CONNECT_WAIT_ENV, raising=False)
    monkeypatch.delenv(claude_loop.REFUSED_WAIT_ENV, raising=False)
    monkeypatch.delenv("ARBOR_AGENT_BACKEND", raising=False)
    return script, _Calls(fake), sleeps


def _run():
    return asyncio.run(claude_loop._run_claude("p", "/tmp", ["Bash"], label="agent"))


def test_a_proxy_outage_is_waited_out(sdk):
    script, calls, sleeps = sdk
    script[:] = ["proxy_stderr", "proxy_result", "DONE: x"]
    assert _run() == "DONE: x"
    assert calls["n"] == 3 and sleeps == [30.0, 60.0]


def test_the_wait_is_bounded_then_the_error_reaches_the_caller(sdk, monkeypatch):
    script, calls, sleeps = sdk
    monkeypatch.setenv(claude_loop.CONNECT_WAIT_ENV, "100")
    script[:] = ["proxy_stderr"] * 10
    with pytest.raises(claude_loop.AgentLaunchError, match="ERR_PROXY_TUNNEL"):
        _run()
    assert sleeps == [30.0, 60.0, 10.0] and sum(sleeps) == 100.0


def test_a_client_error_is_not_retried(sdk):
    script, calls, sleeps = sdk
    script[:] = ["bad_model", "DONE: never"]
    with pytest.raises(claude_loop.AgentLaunchError, match="does not support this model"):
        _run()
    assert calls["n"] == 1 and sleeps == []


def test_a_turn_that_did_work_is_never_started_again(sdk):
    script, calls, sleeps = sdk
    script[:] = ["half_then_proxy", "DONE: twice"]
    with pytest.raises(claude_loop.AgentLaunchError):
        _run()
    assert calls["n"] == 1 and sleeps == []


def test_a_zero_budget_turns_the_retry_off(sdk, monkeypatch):
    script, calls, sleeps = sdk
    monkeypatch.setenv(claude_loop.CONNECT_WAIT_ENV, "0")
    script[:] = ["proxy_stderr", "DONE: x"]
    with pytest.raises(claude_loop.AgentLaunchError):
        _run()
    assert calls["n"] == 1


def test_the_clis_synthetic_error_message_is_not_the_agent_starting(sdk):
    # Once three iterations were NOT_MEASURED minutes apart with no backoff, because the
    # "<synthetic>" message's text counted as the turn having done work.
    script, calls, sleeps = sdk
    script[:] = ["synthetic", "synthetic", "DONE: x"]
    assert _run() == "DONE: x"
    assert calls["n"] == 3 and sleeps == [30.0, 60.0]


def test_the_clis_own_line_in_a_users_message_is_not_the_turns_output(sdk):
    # After a response cut off mid-stream the CLI asks the model to resume, in a user's message with a text block.
    # Every block with a text was once taken for the turn's output, so that line was parsed with the agent's.
    script, calls, sleeps = sdk
    script[:] = ["cut_then_resumed"]
    out = _run()
    assert "FINDING: the indexer" in out and "DONE: x" in out
    assert "cut off mid-stream" not in out and "not the agent's" not in out
    assert calls["n"] == 1 and sleeps == []


def test_a_turn_with_the_clis_line_alone_has_not_started(sdk):
    # Such a line is no sign that the agent did work: the outage after it is waited out and the turn started again.
    script, calls, sleeps = sdk
    script[:] = ["resume_line_then_proxy", "DONE: x"]
    assert _run() == "DONE: x"
    assert calls["n"] == 2 and sleeps == [30.0]


def test_an_assistants_message_with_no_model_name_is_still_the_agents(sdk):
    # What tells the kinds apart is the field, not its value: an assistant's message carries a model, named or not,
    # and a user's carries none. A gateway that sends no name must not empty every turn.
    script, calls, _sleeps = sdk
    script[:] = ["no_model_name"]
    assert _run() == "DONE: through a gateway" and calls["n"] == 1


def test_an_empty_output_says_when_text_was_in_the_stream_and_not_counted(sdk, capsys):
    script, _calls, _sleeps = sdk
    script[:] = ["users_text_only"]
    assert _run() == ""
    said = capsys.readouterr().err
    assert "the turn's output is empty: 1 text block(s) came in messages that carry no model" in said
    script[:] = ["DONE: x"]
    assert _run() == "DONE: x" and "output is empty" not in capsys.readouterr().err


def test_a_turn_that_ends_on_the_clis_error_alone_is_a_failed_start(sdk, monkeypatch):
    script, calls, sleeps = sdk
    script[:] = ["synthetic_exit0", "DONE: x"]
    assert _run() == "DONE: x" and sleeps == [30.0]
    monkeypatch.setenv(claude_loop.CONNECT_WAIT_ENV, "0")
    script[:] = ["synthetic_exit0"]
    with pytest.raises(claude_loop.AgentLaunchError, match="ERR_PROXY_TUNNEL") as err:
        _run()
    assert err.value.arbor_started is False


# ── when the streak still ends the run: ABORTED.md says whether the model could be reached ──
# A component run exits 3 on `# Model unreachable`, so the host resumes it (driver.py).

def test_a_model_that_stays_unreachable_says_so_in_aborted_md(sdk, monkeypatch, tmp_path):
    script, calls, sleeps = sdk
    monkeypatch.setenv(claude_loop.CONNECT_WAIT_ENV, "0")
    script[:] = ["proxy_stderr"]
    with pytest.raises(claude_loop.AgentLaunchError):
        _run()
    claude_loop._write_aborted(tmp_path, "3 consecutive not-measured iterations")
    text = (tmp_path / "ABORTED.md").read_text()
    assert text.startswith(component.UNREACHABLE_HEAD + "\n")
    assert "could not be reached" in text and "ERR_PROXY_TUNNEL" in text
    assert "3 consecutive not-measured iterations" in text
    assert component.unreachable(tmp_path)


def test_a_model_that_answers_again_clears_it(sdk, tmp_path):
    script, calls, sleeps = sdk
    script[:] = ["proxy_stderr", "DONE: x"]
    assert _run() == "DONE: x"
    assert claude_loop.turn._unreachable is None
    claude_loop._write_aborted(tmp_path, "3 consecutive not-measured iterations")
    assert (tmp_path / "ABORTED.md").read_text().startswith("# Harness failure\n")
    assert not component.unreachable(tmp_path)


def test_a_reachable_model_that_refuses_is_a_broken_harness(sdk):
    script, calls, sleeps = sdk
    script[:] = ["proxy_stderr", "bad_model"]
    with pytest.raises(claude_loop.AgentLaunchError, match="does not support this model"):
        _run()
    assert claude_loop.turn._unreachable is None


def test_a_phase_cap_that_cancels_the_wait_leaves_it_unreachable(sdk, monkeypatch):
    script, calls, sleeps = sdk
    script[:] = ["proxy_stderr"]

    async def cancelled(s):
        raise asyncio.CancelledError

    monkeypatch.setattr(claude_loop.asyncio, "sleep", cancelled)
    with pytest.raises(asyncio.CancelledError):
        _run()
    assert "ERR_PROXY_TUNNEL" in claude_loop.turn._unreachable


# ── a model that answers and refuses the agent (401, 403), and a rate limit (429) ──
# Three starts a gateway refused for a network rule were once booked minutes apart as the agent's failed turns, and
# the run ended as a broken harness. A refusal before the turn's first word is waited for a short bound of its own,
# and then reads as a model out of reach: the run ends `unreachable`, which the same command continues.

def test_a_refusal_before_the_turns_first_word_is_waited_for(sdk):
    script, calls, sleeps = sdk
    script[:] = ["refused", "refused", "DONE: x"]
    assert _run() == "DONE: x"
    assert calls["n"] == 3 and sleeps == [30.0, 60.0]
    assert claude_loop.turn._unreachable is None


def test_a_refusal_s_wait_is_short_and_then_the_model_is_out_of_reach(sdk, tmp_path):
    from arbor import outcome as oc
    script, calls, sleeps = sdk
    script[:] = ["refused"] * 10
    with pytest.raises(claude_loop.AgentLaunchError, match="API Error: 403"):
        _run()
    assert sleeps == [30.0, 60.0, 30.0] and sum(sleeps) == claude_loop.REFUSED_WAIT_S
    assert calls["n"] == 4
    assert claude_loop._agent_symptom() == oc.AGENT_UNREACHABLE
    claude_loop._write_aborted(tmp_path, "3 iterations in a row had no measurement")
    text = (tmp_path / "ABORTED.md").read_text()
    assert text.startswith(component.UNREACHABLE_HEAD + "\n") and component.unreachable(tmp_path)
    assert "The model refused the agent: " in text and "API Error: 403" in text
    assert "could not be reached" not in text


def test_the_refusal_s_bound_is_its_own_and_a_host_can_set_it(sdk, monkeypatch):
    script, calls, sleeps = sdk
    monkeypatch.setenv(claude_loop.REFUSED_WAIT_ENV, "40")
    script[:] = ["refused"] * 5
    with pytest.raises(claude_loop.AgentLaunchError):
        _run()
    assert sleeps == [30.0, 10.0]
    # 0: no wait. The model is still out of reach, so the end is the resumable one.
    monkeypatch.setenv(claude_loop.REFUSED_WAIT_ENV, "0")
    sleeps.clear()
    script[:] = ["refused", "DONE: never"]
    with pytest.raises(claude_loop.AgentLaunchError):
        _run()
    assert sleeps == [] and "API Error: 403" in claude_loop.turn._unreachable
    from arbor import outcome as oc
    assert claude_loop._agent_symptom() == oc.AGENT_UNREACHABLE, "0 does not bring the earlier behaviour back"
    # The connection's bound does not lengthen it, and its own does not shorten the connection's.
    monkeypatch.setenv(claude_loop.REFUSED_WAIT_ENV, "30")
    sleeps.clear()
    script[:] = ["proxy_stderr", "refused", "proxy_stderr", "refused", "DONE: never"]
    with pytest.raises(claude_loop.AgentLaunchError, match="API Error: 403"):
        _run()
    assert sleeps == [30.0, 30.0, 60.0]


def test_a_status_in_the_clis_stderr_alone_is_not_a_refusal(sdk):
    # The stderr trail holds notices a healthy turn prints too: only the error's own words and the CLI's error
    # results say how the model answered.
    script, calls, sleeps = sdk
    script[:] = ["status_on_stderr_only", "DONE: never"]
    with pytest.raises(claude_loop.AgentLaunchError):
        _run()
    assert calls["n"] == 1 and sleeps == [] and claude_loop.turn._unreachable is None
    err = claude_loop.AgentLaunchError(f"Command failed with exit code 1 :: stderr: {TRUST_NOTICE} | API Error: 403")
    err.arbor_started = False
    assert claude_loop._refusal(err) is False
    told = claude_loop.AgentLaunchError(f"Command failed :: stderr: {TRUST_NOTICE} :: sdk: {REFUSED_403}")
    told.arbor_started = False
    assert claude_loop._refusal(told) is True


def test_a_refusal_after_the_turn_said_a_word_is_a_failed_turn(sdk):
    script, calls, sleeps = sdk
    script[:] = ["half_then_refused", "DONE: twice"]
    with pytest.raises(claude_loop.AgentLaunchError):
        _run()
    assert calls["n"] == 1 and sleeps == [] and claude_loop.turn._unreachable is None


def test_a_rate_limit_is_waited_out_as_an_outage_is(sdk):
    script, calls, sleeps = sdk
    script[:] = ["rate_limit", "rate_limit", "DONE: x"]
    assert _run() == "DONE: x"
    assert calls["n"] == 3 and sleeps == [30.0, 60.0]


def test_the_iterations_row_says_what_its_turns_waited(sdk):
    script, calls, sleeps = sdk
    notes: dict = {}
    claude_loop._waits_into(notes)
    script[:] = ["DONE: x"]
    assert _run() == "DONE: x" and notes == {}, "a turn that waited for nothing notes nothing"
    script[:] = ["refused", "proxy_stderr", "DONE: x"]
    assert _run() == "DONE: x"
    assert notes == {claude_loop.MODEL_WAIT: 60.0}, "the refusal's wait and the connection's, added up"
    script[:] = ["rate_limit", "DONE: y"]           # the iteration's next turn adds to it
    assert _run() == "DONE: y" and notes == {"model_wait_s": 90.0}
    claude_loop._waits_into(None)                   # outside an iteration nothing is noted
    script[:] = ["refused", "DONE: z"]
    assert _run() == "DONE: z" and notes == {"model_wait_s": 90.0}


def test_a_wait_a_phases_cap_cancels_is_still_on_the_row(sdk, monkeypatch):
    script, calls, sleeps = sdk
    notes: dict = {}
    claude_loop._waits_into(notes)
    script[:] = ["refused"]

    async def cancelled(s):
        import time
        time.sleep(0.3)                       # what was really waited before the cap cut it, not the 30 s planned
        raise asyncio.CancelledError

    monkeypatch.setattr(claude_loop.asyncio, "sleep", cancelled)
    with pytest.raises(asyncio.CancelledError):
        _run()
    assert 0.2 <= notes["model_wait_s"] < 10.0 and "API Error: 403" in claude_loop.turn._unreachable


def test_the_wait_is_on_the_row_of_the_iteration_that_waited(tmp_path, monkeypatch):
    import json

    from arbor.state import CampaignState, Recorded
    monkeypatch.setattr(claude_loop.turn, "_WAIT_NOTES", None)
    state = CampaignState()
    claude_loop._waits_into(state.iteration_notes)          # an iteration's start (run_iteration)
    claude_loop._model_waited(30.0)
    claude_loop._model_waited(60.0)
    state.record_invalid(Recorded(iteration=1, change="x", tier="config", reason="agent did not run: API Error: 403"))
    claude_loop._model_waited(30.0)                         # a turn between iterations: no row's
    claude_loop._waits_into(state.iteration_notes)          # the next iteration, which waits for nothing
    state.record_invalid(Recorded(iteration=2, change="y", tier="config", reason="r"))
    state.save(tmp_path / "s.json")
    rows = {r["iteration"]: r for r in json.loads((tmp_path / "s.json").read_text())["lessons"]}
    assert rows[1]["model_wait_s"] == 90.0
    assert "model_wait_s" not in rows[2]

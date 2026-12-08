# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PD engine profiling by step count per role, opened once the role is busy, or by a timed window."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from hyperloom.inference_optimizer.multi_node import pd_session
from hyperloom.orchestrator.actions.executors import _multi_node_env, _pd_profile_window, profile
from hyperloom.orchestrator.actions.executors.serving import _pd_round_server as rs

# Bound here so its is_pd_session is the real one, not the window fixture's patch.
from hyperloom.orchestrator.actions.executors.serving import _multi_node_server_lifecycle  # noqa: F401

_ROLE_BY_PORT = {8010: "prefill", 8020: "decode"}
_URLS = {"prefill": ["http://10.0.0.1:8010"], "decode": ["http://10.0.0.2:8020"]}


@pytest.fixture
def engines(monkeypatch: pytest.MonkeyPatch):
    """Route PD engine requests to a mock transport; return the request log, the status and the load per role."""
    seen: list[tuple[str, str, dict]] = []
    status: dict[str, int] = {}
    load: dict[str, object] = {}
    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        role = _ROLE_BY_PORT[request.url.port]
        if request.url.path == "/v1/loads":
            return httpx.Response(200, json=load.get(role, {"loads": [{"num_running_reqs": 0}]}))
        seen.append((role, request.url.path, json.loads(request.content or b"{}")))
        return httpx.Response(status.get(f"{role}{request.url.path}", 200))

    monkeypatch.setattr(rs, "_read_state", dict)
    monkeypatch.setattr(pd_session, "session_engine_urls", lambda state: _URLS)
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real_client(transport=httpx.MockTransport(handler)))
    for key in (
        "HYPERLOOM_MN_PD_PROFILE_MODE",
        "HYPERLOOM_MN_PD_PREFILL_PROFILE_STEPS",
        "HYPERLOOM_MN_PD_DECODE_PROFILE_STEPS",
        "HYPERLOOM_MN_PROFILE_WITH_STACK",
    ):
        monkeypatch.delenv(key, raising=False)
    return seen, status, load


def _starts(seen: list[tuple[str, str, dict]]) -> dict[str, dict]:
    return {role: body for role, path, body in seen if path == "/start_profile"}


def test_steps_mode_sends_each_role_its_step_window(engines, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen, _status, _load = engines
    monkeypatch.setenv("HYPERLOOM_MN_PD_PROFILE_MODE", "steps")

    asyncio.run(rs.trigger_pd_engine_profile("start", {"output_dir": str(tmp_path)}))

    assert _starts(seen) == {
        "prefill": {
            "num_steps": 8,
            "profile_by_stage": True,
            "record_shapes": True,
            "detailed_annotations": True,
            "with_stack": False,
            "output_dir": str(tmp_path / "prefill" / "0"),
        },
        "decode": {
            "num_steps": 40,
            "profile_by_stage": False,
            "record_shapes": True,
            "detailed_annotations": True,
            "with_stack": False,
            "output_dir": str(tmp_path / "decode" / "0"),
        },
    }


def test_steps_mode_step_counts_and_stack_follow_env(engines, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen, _status, _load = engines
    monkeypatch.setenv("HYPERLOOM_MN_PD_PROFILE_MODE", "steps")
    monkeypatch.setenv("HYPERLOOM_MN_PD_PREFILL_PROFILE_STEPS", "4")
    monkeypatch.setenv("HYPERLOOM_MN_PD_DECODE_PROFILE_STEPS", "16")
    monkeypatch.setenv("HYPERLOOM_MN_PROFILE_WITH_STACK", "1")

    asyncio.run(rs.trigger_pd_engine_profile("start", {"output_dir": str(tmp_path)}))

    starts = _starts(seen)
    assert (starts["prefill"]["num_steps"], starts["decode"]["num_steps"]) == (4, 16)
    assert starts["prefill"]["with_stack"] is True and starts["decode"]["with_stack"] is True


def test_an_unknown_profile_mode_is_refused(engines, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HYPERLOOM_MN_PD_PROFILE_MODE", "step")

    with pytest.raises(ValueError, match="step"):
        asyncio.run(rs.trigger_pd_engine_profile("start", {"output_dir": str(tmp_path)}))


def test_start_reaches_only_the_given_roles_and_returns_those_that_accepted(engines, tmp_path: Path) -> None:
    seen, status, _load = engines
    status["prefill/start_profile"] = 500

    assert asyncio.run(rs.trigger_pd_engine_profile("start", {"output_dir": str(tmp_path)}, roles=["decode"])) == [
        "decode"
    ]
    assert asyncio.run(rs.trigger_pd_engine_profile("start", {"output_dir": str(tmp_path)})) == ["decode"]
    assert [role for role, _path, _body in seen] == ["decode", "prefill", "decode"]


def test_a_role_is_busy_only_when_its_engines_run_requests(engines) -> None:
    _seen, _status, load = engines
    load["prefill"] = {"loads": [{"dp_rank": 0, "num_running_reqs": 0}, {"dp_rank": 1, "num_running_reqs": 3}]}
    load["decode"] = {"loads": [{"dp_rank": 0, "num_running_reqs": 0}]}

    assert asyncio.run(rs.pd_role_busy(["prefill", "decode"])) == {"prefill": True, "decode": False}

    load["decode"] = {"unexpected": True}
    assert asyncio.run(rs.pd_role_busy(["decode"])) == {"decode": None}


@pytest.fixture
def window(monkeypatch: pytest.MonkeyPatch):
    """Record the PD profile calls, load probes and trace polls of the step window; return the event log."""
    events: list[str] = []
    busy: list[dict] = [{"prefill": True, "decode": True}]
    polls: list[list[dict]] = [[]]

    async def pd(action: str, body: dict | None = None, *, roles=None) -> list[str]:
        events.append(f"pd:{action}:{','.join(roles or ['all'])}")
        return list(roles or ["prefill", "decode"]) if action == "start" else []

    async def probe(roles) -> dict:
        events.append("load")
        return busy.pop(0) if len(busy) > 1 else busy[0]

    def select(root: str, since_unix: float) -> dict:
        events.append("poll")
        script = polls[0]
        return script.pop(0) if len(script) > 1 else (script[0] if script else {})

    monkeypatch.setattr(_multi_node_env, "is_pd_session", lambda: True)
    monkeypatch.setattr(rs, "trigger_pd_engine_profile", pd)
    monkeypatch.setattr(rs, "pd_role_busy", probe)
    monkeypatch.setattr(rs, "select_pd_node_traces", select)
    monkeypatch.setattr(_pd_profile_window, "PD_POLL_S", 0.01)
    monkeypatch.setenv("HYPERLOOM_MN_PROFILE_WARMUP_S", "0")
    monkeypatch.setenv("HYPERLOOM_MN_PROFILE_WINDOW_S", "0")
    monkeypatch.delenv("HYPERLOOM_MN_PROFILE_WARMUP_MAX_S", raising=False)
    monkeypatch.setenv("HYPERLOOM_MN_PD_PROFILE_MODE", "steps")
    monkeypatch.delenv("HYPERLOOM_MN_STOP_PROFILE_TIMEOUT_S", raising=False)
    monkeypatch.delenv("PROFILE_EXTRA_BODY", raising=False)
    return events, busy, polls


async def _run_body(root: str, *, body_s: float = 0.1, fail: bool = False) -> None:
    async with profile._engine_profile_window(root, 0.0):
        await asyncio.sleep(body_s)
        if fail:
            raise RuntimeError("benchmark failed")


_BOTH_ROLES = {"prefill": ["/t/prefill/a.trace.json.gz"], "decode": ["/t/decode/b.trace.json.gz"]}


def test_each_role_window_opens_once_that_role_is_busy(window) -> None:
    events, busy, polls = window
    busy[:] = [{"prefill": True, "decode": False}, {"decode": False}, {"decode": True}]
    polls[0] = [_BOTH_ROLES]

    asyncio.run(_run_body("/t"))

    assert events == ["load", "pd:start:prefill", "load", "load", "pd:start:decode", "poll", "pd:stop:prefill,decode"]


def test_an_idle_role_is_opened_at_the_warmup_limit(window, monkeypatch: pytest.MonkeyPatch) -> None:
    events, busy, polls = window
    busy[:] = [{"prefill": False, "decode": False}]
    polls[0] = [_BOTH_ROLES]
    monkeypatch.setenv("HYPERLOOM_MN_PROFILE_WARMUP_MAX_S", "0.02")

    asyncio.run(_run_body("/t"))

    assert "pd:start:prefill,decode" in events and events[-1] == "pd:stop:prefill,decode"


def test_a_role_without_a_readable_load_is_opened_at_once(window) -> None:
    events, busy, polls = window
    busy[:] = [{"prefill": None, "decode": None}]
    polls[0] = [_BOTH_ROLES]

    asyncio.run(_run_body("/t"))

    assert events[:2] == ["load", "pd:start:prefill,decode"]


def test_the_safety_stop_follows_the_traces(window) -> None:
    events, _busy, polls = window
    polls[0] = [{}, {"decode": ["/t/decode/b.trace.json.gz"]}, _BOTH_ROLES]

    asyncio.run(_run_body("/t"))

    assert events == ["load", "pd:start:prefill,decode", "poll", "poll", "poll", "pd:stop:prefill,decode"]


def test_the_safety_stop_is_sent_when_traces_never_appear(window, monkeypatch: pytest.MonkeyPatch) -> None:
    events, _busy, polls = window
    polls[0] = [{}]
    monkeypatch.setenv("HYPERLOOM_MN_STOP_PROFILE_TIMEOUT_S", "0.05")

    asyncio.run(_run_body("/t"))

    assert events.count("poll") >= 2
    assert events[-1] == "pd:stop:prefill,decode" and events.count("pd:stop:prefill,decode") == 1


def test_a_failed_body_sends_the_safety_stop_without_waiting(window) -> None:
    events, _busy, _polls = window

    with pytest.raises(RuntimeError, match="benchmark failed"):
        asyncio.run(_run_body("/t", fail=True))

    assert "poll" not in events
    assert events[-1] == "pd:stop:prefill,decode"


def test_a_body_done_before_warmup_sends_no_pd_request(window, monkeypatch: pytest.MonkeyPatch) -> None:
    events, _busy, _polls = window
    monkeypatch.setenv("HYPERLOOM_MN_PROFILE_WARMUP_S", "60")

    asyncio.run(_run_body("/t", body_s=0.0))

    assert events == []


def test_time_mode_window_starts_and_stops_every_engine(window, monkeypatch: pytest.MonkeyPatch) -> None:
    events, _busy, _polls = window
    monkeypatch.setenv("HYPERLOOM_MN_PD_PROFILE_MODE", "time")

    asyncio.run(_run_body("/t"))

    assert events == ["pd:start:all", "pd:stop:all"]


def test_a_multi_node_start_body_asks_for_step_annotations_and_keeps_the_operators_output_dir(monkeypatch):
    monkeypatch.delenv("PROFILE_EXTRA_BODY", raising=False)
    assert profile._profile_start_body("/round") == {"detailed_annotations": True, "output_dir": "/round"}
    monkeypatch.setenv("PROFILE_EXTRA_BODY", '{"output_dir": "/op", "num_steps": 3}')
    assert profile._profile_start_body("/round") == {"detailed_annotations": True, "output_dir": "/op"}

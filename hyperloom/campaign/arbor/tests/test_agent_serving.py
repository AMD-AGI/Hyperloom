# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The control after a serving failure (arbor/policy/claude_loop/ ``_control``): the kept tree served again on this
node to tell a change that broke serving from a node that no longer serves; what the classifier is given beside the
failure (``_serving_evidence``); whose the cards held after a stop are (``_stuck``); the one-token asks
(``_asked``); and the cold cache's restart under a host. The server, its lease, the kept tree and the clock are
stand-ins: nothing serves, nothing waits. test_iteration_exits.py reaches the control through whole iterations;
test_cold_cache.py holds the cold cache on a fake HTTP server."""

from __future__ import annotations

from pathlib import Path

import pytest

from arbor import component
from arbor import outcome as oc
from arbor.execute import bench, kept
from arbor.measure import stability
from arbor.policy import claude_loop
from arbor.state import CampaignState, Policy

CONFIG = {"docker_container": "box", "workspace_root": "/ws", "port": 8123, "gpu_ids": "0,1", "server_boot_s": 900}


class Node:
    """The node as the control sees it: what the stop leaves held, whose processes those are, whether the kept tree
    comes up, and what it answers to one token. ``did`` records the harness's steps in order."""

    def __init__(self, monkeypatch, tmp_path):
        self.held, self.ours, self.healthy, self.answers = "", [], True, [200]
        self.did: list = []
        self.slept: list = []
        self.correctness = None
        self.session = tmp_path / "s"
        self.session.mkdir()
        p = monkeypatch.setattr
        p(claude_loop.control, "_server_log_tail", lambda config, container, n=0: "the candidate's last lines")
        p(claude_loop.control, "_stop_server", lambda config, container, gpu_ids, **k: self.did.append("stop"))
        p(claude_loop.control, "_lease_held_after_stop", lambda config, container, gpu_ids: self.held)
        p(claude_loop.server, "_own_server_processes", lambda config, container: list(self.ours))
        p(claude_loop.control, "_start_server", lambda config: self.did.append("start") or 4242)
        p(
            claude_loop.control,
            "_wait_healthy",
            lambda config, timeout=600: self.did.append(("health", timeout)) or self.healthy,
        )
        p(claude_loop.control, "_one_token", self._token)
        p(claude_loop.time, "sleep", self.slept.append)
        p(kept, "load", lambda session_dir: {"workspace": "abc"})
        p(
            kept,
            "note_invalid",
            lambda container, config, session_dir, invalid: self.did.append(
                ("note", invalid.iteration, invalid.result["change"], invalid.result["claim_class"])
            ),
        )
        p(kept, "restore", lambda container, config, session_dir, iteration, why: self.did.append(("restore", why)))
        p(bench, "run_correctness", self._correctness)

    def _token(self, config):
        self.did.append("ask")
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]

    def _correctness(self, config, out, cap=None):
        self.did.append("correctness")
        if isinstance(self.correctness, BaseException):
            raise self.correctness
        if self.correctness is not None:
            self.answers = list(self.correctness)

    def control(self, state=None, load=False, config=CONFIG):
        return claude_loop._control(
            claude_loop._Pass(state or CampaignState(), config, "box", self.session, 4),
            claude_loop._Proposed("flags", "B"),
            load,
        )


@pytest.fixture
def node(monkeypatch, tmp_path):
    return Node(monkeypatch, tmp_path)


# ── no control is run ────────────────────────────────────────────────────────────────────────────────────────────


def test_no_control_when_the_policy_has_it_off(node, capsys):
    result = node.control(CampaignState(policy=Policy(control="off")))
    assert result[:2] == ("unavailable", "the policy's `control` is off") and node.did == []
    assert "[arbor] Control: unavailable — the policy's `control` is off" in capsys.readouterr().err


@pytest.mark.parametrize("config", [{**CONFIG, "workspace_root": ""}, CONFIG])
def test_no_control_without_a_kept_tree_to_serve(node, monkeypatch, config):
    if config is CONFIG:
        monkeypatch.setattr(kept, "load", lambda session_dir: None)
    assert node.control(config=config)[:2] == ("unavailable", "the session has no kept tree to serve")
    assert node.did == []


def test_no_control_with_no_time_left_before_a_host_s_bound(node, monkeypatch):
    monkeypatch.setattr(component, "phase_seconds", lambda config, phase, *a, **k: 0)
    monkeypatch.setattr(component, "bound_name", lambda config, phase, *a, **k: component.HANDOFF)
    assert node.control()[:2] == ("unavailable", "no time is left before the hand-off time") and node.did == []


def test_a_candidate_server_that_did_not_stop_leaves_the_tree_alone(node):
    node.held, node.ours = "card 0 holds 61 GB", ["4242 python -m serve --port 8123"]
    result, detail, _ = node.control()
    assert result == "stuck" and claude_loop.STUCK_MARK in detail and "(card 0 holds 61 GB)" in detail
    assert "Still running: 4242 python -m serve --port 8123." in detail
    assert node.did == ["stop"], "no note, no restore, no start: a person clears it"


# ── the control runs ─────────────────────────────────────────────────────────────────────────────────────────────


def test_the_kept_tree_that_answers_passes_and_the_candidate_is_noted_and_its_log_kept(node):
    result, detail, seconds = node.control()
    assert (result, detail) == ("pass", "the kept tree's server came up and answered a one-token request")
    assert isinstance(seconds, float) and seconds >= 0
    assert node.did == [
        "stop",
        ("note", 4, "flags", "B"),
        ("restore", "the control serves the kept tree"),
        "start",
        ("health", 900),
        "ask",
        "stop",
    ]
    control = node.session / "iter_4" / "control"
    assert (control / "candidate_server.log").read_text() == "the candidate's last lines"
    assert (control / "server.log").read_text() == "the candidate's last lines"


def test_cards_another_process_holds_fail_the_control_without_a_start(node):
    node.held = "card 1 holds 30 GB"
    assert node.control()[:2] == ("fail", "its cards are held by another process: card 1 holds 30 GB")
    assert (
        "start" not in node.did
        and node.did[-1] == "stop"
        and ("restore", "the control serves the kept tree") in node.did
    ), "the kept tree is restored all the same"


def test_a_kept_tree_that_does_not_come_up_fails_within_the_boot_wait(node):
    node.healthy = False
    assert node.control()[:2] == ("fail", "the kept tree's server did not come up in 900 s")
    assert node.did[-1] == "stop" and "ask" not in node.did


def test_a_kept_tree_that_never_answers_fails_after_three_asks(node):
    node.answers = [503, 0, 502]
    assert node.control()[:2] == ("fail", "the kept tree's server came up and one-token requests got [503, 0, 502]")
    assert node.did.count("ask") == claude_loop.LOST_TRIES == 3 and node.slept == [claude_loop.LOST_GAP_S] * 2


def test_one_answer_is_enough_and_a_404_is_an_answer(node):
    node.answers = [503, 404]
    assert node.control()[0] == "pass" and node.did.count("ask") == 2


def test_under_load_the_correctness_check_runs_and_the_server_is_asked_again(node):
    result, detail, _ = node.control(load=True)
    assert (result, detail) == (
        "pass",
        "the kept tree's server came up, and answered before and after the correctness check",
    )
    assert node.did[-4:] == ["ask", "correctness", "ask", "stop"]


def test_a_kept_tree_that_stops_answering_under_the_check_fails(node):
    node.correctness = [500, 500, 500]
    assert node.control(load=True)[:2] == (
        "fail",
        "the kept tree's server stopped answering under the correctness check: one-token requests got [500, 500, 500]",
    )


def test_a_correctness_check_that_raises_is_only_load(node, capsys):
    node.correctness = RuntimeError("lm_eval missing")
    assert node.control(load=True)[0] == "pass"
    assert "[arbor] Control: the correctness check raised (lm_eval missing)" in capsys.readouterr().err


def test_no_time_for_the_check_under_a_host_skips_it(node, monkeypatch):
    monkeypatch.setattr(component, "phase_seconds", lambda config, phase, *a, **k: 600 if phase == "server" else 0)
    result, detail, _ = node.control(load=True)
    assert (result, detail) == ("pass", "the kept tree's server came up and answered a one-token request")
    assert "correctness" not in node.did and ("health", 600) in node.did


# ── what the classifier is given ─────────────────────────────────────────────────────────────────────────────────


def _evidence(monkeypatch, *, base=None, needs=True, control=("pass", "200", 31.0)):
    monkeypatch.setattr(stability, "base_failure", lambda *a, **k: base)
    monkeypatch.setattr(oc, "classify", lambda obs: oc.NEEDS_CONTROL if needs else "judged")
    ran = []
    monkeypatch.setattr(
        claude_loop.control, "_control", lambda at, proposed, load: ran.append((at, proposed, load)) or control
    )
    state = CampaignState()
    state.node = {"container": "c1", "since": 1, "clean_ever": True, "clean_gap": 5, "clean_at": 2, "iteration": 6}
    got = claude_loop._serving_evidence(
        claude_loop._Pass(state, CONFIG, "box", Path("/s"), 6),
        claude_loop._Symptom("start", "start_failed", "dead"),
        claude_loop._Proposed("flags", "B"),
    )
    return got, state, ran


def test_a_kept_tree_that_fails_the_same_way_is_an_unstable_base_and_no_control_is_spent(monkeypatch):
    got, state, ran = _evidence(monkeypatch, base="3 of its own serves")
    assert got == {"clean_ever": True, "clean_gap": 3, "base_unstable": True} and ran == []
    assert state.iteration_notes["base_unstable"] == "3 of its own serves"


def test_evidence_that_decides_alone_runs_no_control(monkeypatch):
    got, state, ran = _evidence(monkeypatch, needs=False)
    assert got == {"clean_ever": True, "clean_gap": 3} and ran == [] and "control" not in state.iteration_notes


@pytest.mark.parametrize(
    "control,row,said",
    [
        (("pass", "200", 31.0), {"result": "pass", "detail": "200", "seconds": 31.0, "restored": True}, "pass"),
        (
            ("fail", "no health", 600.0),
            {"result": "fail", "detail": "no health", "seconds": 600.0, "restored": True},
            "fail",
        ),
        (
            ("unavailable", "off", 0.0),
            {"result": "unavailable", "detail": "off", "seconds": 0.0, "restored": False},
            "unavailable",
        ),
        (
            ("stuck", "held", 2.0),
            {"result": "unavailable", "detail": "held", "seconds": 2.0, "restored": False, "stuck": True},
            None,
        ),
    ],
)
def test_the_control_s_result_goes_on_the_row_and_to_the_classifier(monkeypatch, control, row, said):
    got, state, ran = _evidence(monkeypatch, control=control)
    assert len(ran) == 1 and state.iteration_notes["control"] == row
    assert got.get("control") == said and got["clean_gap"] == 3
    assert claude_loop._control_stuck(state) is (control[0] == "stuck")
    assert state.node["clean_gap"] == (0 if control[0] == "pass" else 5), "a passed control is a clean serve"


# ── whose the cards are, and the cold cache's restart under a host ───────────────────────────────────────────────


def test_cards_held_by_no_server_of_arbor_s_are_another_process_s(monkeypatch):
    monkeypatch.setattr(claude_loop.server, "_own_server_processes", lambda config, container: [])
    assert claude_loop._stuck(CONFIG, "box", "card 0 holds 9 GB") is None
    procs = [f"{p} VLLM::Worker" for p in range(10)]
    monkeypatch.setattr(claude_loop.server, "_own_server_processes", lambda config, container: procs)
    said = claude_loop._stuck(CONFIG, "box", "card 0 holds 9 GB")
    assert said.startswith(f"a server Arbor started {claude_loop.STUCK_MARK} (card 0 holds 9 GB).")
    assert "; ".join(procs[:6]) + "." in said and procs[6] not in said


def test_a_host_s_cold_cache_restarts_its_own_server(monkeypatch):
    host = {
        "mode": "component",
        "component": {"seconds": 0},
        "docker_container": "@host",
        "port": 8123,
        "bench_cache_fresh_tokens": 1000,
    }
    monkeypatch.setattr(claude_loop.restarts, "_served_prompt_tokens", lambda config: 999.0)
    assert claude_loop._cold_cache(host, "@host", None) == (
        "fresh",
        "the server has taken 999 prompt tokens since it booted, fewer than 1000",
    )
    monkeypatch.setattr(claude_loop.restarts, "_served_prompt_tokens", lambda config: 1000.0)
    monkeypatch.setattr(claude_loop.restarts, "_flush_cache", lambda config: False)
    relaunched = []
    monkeypatch.setattr(claude_loop.restarts, "_relaunch_own_server", lambda config: relaunched.append(1) or True)
    monkeypatch.setattr(
        claude_loop.restarts, "_start_server", lambda config: pytest.fail("a host's server is relaunched")
    )
    assert claude_loop._cold_cache(host, "@host", None) == (
        "restarted",
        "no cache-flush endpoint answered, so the same tree was started again",
    )
    assert relaunched == [1]

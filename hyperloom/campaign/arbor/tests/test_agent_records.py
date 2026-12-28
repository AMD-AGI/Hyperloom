# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The bookkeeping around an agent's turn (arbor/policy/claude_loop/): the ledger records a turn writes and the
DEAD_END a REVERT owes (``_persist_findings``, ``_synthesize_dead_end``), an earlier attempt's files set aside, the
agent's prompt, the /tmp probe before a turn, the revert of an iteration (``_safe_revert``, ``_lost_revert``), the
servers left after a stop (``_own_server_processes``) and the arm check's read (``_arm_check``). On temporary
sessions and real @host repositories; docker, pgrep and the arm check are stand-ins. The loop's tests reach these
through whole iterations only."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import component
from arbor.knowledge import ledger
from arbor.execute import trees, workspace
from arbor.execute.workspace import HOST
from arbor.measure import armcheck
from arbor.policy import claude_loop
from arbor.state import CampaignState, Policy


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _records(session: Path) -> dict:
    return {f.id: f for f in ledger.current(ledger.load(ledger.ledger_path(session)))}


def _campaign(tmp_path: Path, secondary: str | None = "lat", **config) -> SimpleNamespace:
    measurement = {"secondary_metric": secondary} if secondary else {}
    return SimpleNamespace(
        session_root=str(tmp_path),
        config=config,
        pack=SimpleNamespace(objective={"metric": "tput", "measurement": measurement}),
    )


# ── the ledger records of a turn ─────────────────────────────────────────────────────────────────────────────────

OUTPUT = "\n".join(
    [
        "I tried it.",
        'LEDGER: {"id": "f-fact", "type": "fact", "claim": "the kernel is memory bound", "config_keys": ["tp"]}',
        'LEDGER: {"id": "f-dead", "type": "DEAD_END", "claim": "graphs do not help"}',
        'LEDGER: {"id": "f-own", "type": "FACT", "claim": "x", "scope": {"image": "mine"}}',
        'LEDGER: {"id": "f-open", "type": "UNKNOWN", "claim": "why the tail"}',
        'LEDGER: {"id": "f-bad", "type": "OPINION", "claim": "no such type"}',
        "LEDGER: not json",
        "DONE: tried graphs",
    ]
)


def test_a_turn_s_records_are_stamped_and_written_in_order(tmp_path, capsys):
    campaign = _campaign(tmp_path, tp=8)
    scope = {"image": "sha256:aa", "point": "c32"}
    ids = claude_loop._persist_findings(campaign, OUTPUT, 7, scope=scope)
    assert ids == ["f-fact", "f-dead", "f-own", "f-open"]
    got = _records(tmp_path)
    assert all(got[i].iteration == 7 for i in ids)
    assert got["f-fact"].config_fingerprint == ledger.fingerprint({"tp": 8}, ["tp"]) != ""
    assert got["f-dead"].config_fingerprint == "", "no config keys, no fingerprint"
    assert got["f-fact"].scope == got["f-dead"].scope == scope
    assert got["f-own"].scope == {"image": "mine"}, "the agent's own scope stays"
    assert got["f-open"].scope is None, "only a FACT or a DEAD_END is stamped with the scope"
    assert "Ledger: +4 record(s) — f-fact, f-dead, f-own, f-open" in capsys.readouterr().err


def test_no_records_or_no_session_writes_nothing(tmp_path):
    assert claude_loop._persist_findings(_campaign(tmp_path), "DONE: x", 1) == []
    nowhere = SimpleNamespace(session_root="", config={}, pack=None)
    assert claude_loop._persist_findings(nowhere, OUTPUT, 1) == []
    assert not ledger.ledger_path(tmp_path).exists()


# ── the DEAD_END a REVERT owes ───────────────────────────────────────────────────────────────────────────────────


def _gate(passed=True, delta=-0.4, secondary=None):
    return SimpleNamespace(correctness_passed=passed, delta_pct=delta, secondary_delta_pct=secondary)


def test_a_revert_with_no_record_writes_a_dead_end_that_says_what_was_measured(tmp_path, capsys):
    ids = claude_loop._synthesize_dead_end(
        _campaign(tmp_path),
        claude_loop._Rejected(9, "batch 64", "regressed", _gate(secondary=1.25), "B"),
        scope={"image": "i"},
    )
    assert ids == ["iter-9-reverted"]
    f = _records(tmp_path)["iter-9-reverted"]
    assert (f.type, f.iteration, f.scope) == ("DEAD_END", 9, {"image": "i"})
    assert f.claim == "[B] batch 64 — REVERTED: regressed"
    assert f.evidence == "iter_9/ (tput -0.40%, lat +1.25%)"
    assert f.revisit_if.startswith("the agent recorded no reason")
    assert (
        "synthesized DEAD_END iter-9-reverted — a REVERT with no agent record (tput -0.40%, lat +1.25%)"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "gate,reason,evidence",
    [
        (
            _gate(passed=False),
            "correctness failed: 0.41",
            "iter_2/ (no measurement — correctness failed before the metric was scored)",
        ),
        (
            _gate(passed=False),
            "accuracy below 0.9",
            "iter_2/ (no measurement — accuracy failed before the metric was scored)",
        ),
        (_gate(delta=None, secondary=None), "critic", "iter_2/ (tput not measured, lat not measured)"),
    ],
)
def test_a_revert_reached_without_a_measurement_never_reads_as_a_measured_null(tmp_path, gate, reason, evidence):
    claude_loop._synthesize_dead_end(_campaign(tmp_path), claude_loop._Rejected(2, "c", reason, gate, "A"))
    assert _records(tmp_path)["iter-2-reverted"].evidence == evidence


def test_a_reverted_bundle_is_one_dead_end_named_for_the_bundle(tmp_path):
    bundle = {"id": "b1", "members": ["qr-int4", "qr-min"]}
    claude_loop._synthesize_dead_end(
        _campaign(tmp_path, secondary=None), claude_loop._Rejected(4, "", "regressed", _gate(), "B"), bundle=bundle
    )
    f = _records(tmp_path)["iter-4-reverted"]
    assert f.claim == "[B] bundle b1 (qr-int4, qr-min):  — REVERTED: regressed"
    assert f.evidence == "iter_4/ (tput -0.40%)", "no second metric, no second axis"
    claude_loop._synthesize_dead_end(
        _campaign(tmp_path, secondary=None), claude_loop._Rejected(5, "", "regressed", _gate(), "B")
    )
    assert _records(tmp_path)["iter-5-reverted"].claim == "[B] (no DONE line) — REVERTED: regressed"
    assert (
        claude_loop._synthesize_dead_end(
            SimpleNamespace(session_root=""), claude_loop._Rejected(6, "c", "r", _gate(), "B")
        )
        == []
    )


# ── an earlier attempt's files ───────────────────────────────────────────────────────────────────────────────────


def test_an_earlier_attempt_s_files_are_set_aside_before_this_attempt_reads_any(tmp_path, monkeypatch, capsys):
    stopped = []
    monkeypatch.setattr(claude_loop.bench, "_stop_detached_bench", lambda d: stopped.append(d))
    it = tmp_path / "iter_3"
    assert claude_loop._set_aside_earlier_attempt(tmp_path, it, 3) is None, "no directory"
    it.mkdir()
    assert claude_loop._set_aside_earlier_attempt(tmp_path, it, 3) is None and it.is_dir(), "an empty one stays"
    (it / "bench_output.json").write_text("{}")
    first = claude_loop._set_aside_earlier_attempt(tmp_path, it, 3)
    assert first == tmp_path / "attempts" / "iter_3.1" and (first / "bench_output.json").exists()
    assert not it.exists() and stopped == [first]
    it.mkdir()
    (it / "x").write_text("x")
    assert claude_loop._set_aside_earlier_attempt(tmp_path, it, 3).name == "iter_3.2"
    assert "moved to attempts/iter_3.2, so this attempt reads only its own files" in capsys.readouterr().err


# ── the agent's prompt ───────────────────────────────────────────────────────────────────────────────────────────


def test_the_prompt_is_the_program_the_iteration_the_template_the_place_and_the_notes(tmp_path, monkeypatch):
    from arbor.directions import subfloor
    from arbor.policy import prompts

    template = tmp_path / "main.md"
    template.write_text("Make it faster.")
    monkeypatch.setattr(prompts, "template", lambda *a, **k: template)
    monkeypatch.setattr(subfloor, "block", lambda *a, **k: "")
    campaign = SimpleNamespace(config={"docker_container": "box", "workspace_root": "/ws"}, session_root=str(tmp_path))
    state = CampaignState(tier="config")
    at = claude_loop._Pass(state, campaign.config, "box", tmp_path, 4)
    got = claude_loop._build_agent_prompt("PROGRAM", campaign, at, notes="NOTE: from the inbox")
    assert got == (
        "PROGRAM\n\n---\n\n## Iteration 4 — tier: config\n\nMake it faster.\n\n"
        f"Container: `box`\nWorkspace: `/ws`\n\n{claude_loop.ALONE_RULE}\nNOTE: from the inbox"
    )
    monkeypatch.setattr(subfloor, "block", lambda *a, **k: "SUB-FLOOR")
    template.unlink()
    got = claude_loop._build_agent_prompt("P", campaign, claude_loop._Pass(state, campaign.config, "box", tmp_path, 5))
    assert "## Iteration 5 — tier: config\n\nSUB-FLOOR\n\n\nContainer" in got and got.endswith(claude_loop.ALONE_RULE)


# ── /tmp before a turn ───────────────────────────────────────────────────────────────────────────────────────────

_AGENT_TMP_NAMES = ("CLAUDE_CODE_TMPDIR", "TMPDIR", "TMP", "TEMP")


def test_a_writable_tmp_is_said_ok_and_one_that_is_not_names_its_error(tmp_path, monkeypatch, capsys):
    assert claude_loop._report_agent_tmp_health() is None
    ok = capsys.readouterr().err
    assert "[arbor] /tmp OK (listable=True" in ok
    assert f" folder={claude_loop._agent_tmp_dir()})" in ok, "the line names the folder it looked at"
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("TMPDIR", str(tmp_path / "file" / "sub"))
    said = claude_loop._report_agent_tmp_health()
    assert said.startswith("NotADirectoryError errno=20: ")
    assert "/tmp UNHEALTHY: NotADirectoryError errno=20" in capsys.readouterr().err


def test_the_probe_looks_where_the_agent_will_make_its_folder_not_where_python_settled(tmp_path, monkeypatch, capsys):
    """A process that starts when ``/tmp`` cannot be written is given another temporary folder by Python, for good
    (``tempfile.tempdir``). The agent's program is not: it takes the folder the environment names, ``/tmp`` with
    none, and fails there. The probe looked where Python had settled and said OK; each turn then failed to start,
    and after three the run stopped as the agent's fault, not the node's."""
    import tempfile

    settled = tmp_path / "settled"
    settled.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(settled))  # what Python gave this process at its start
    (tmp_path / "file").write_text("")
    for name in _AGENT_TMP_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "file" / "gone"))  # where the agent will make its folder
    said = claude_loop._report_agent_tmp_health()
    err = capsys.readouterr().err
    assert said is not None, f"the probe said OK of a folder the agent will not use: {err}"
    assert said.startswith("NotADirectoryError errno=20: ") and "/tmp UNHEALTHY" in err
    assert not list(settled.iterdir()), "nothing is probed where Python settled"


def test_the_agent_s_folder_is_the_first_its_program_reads_and_tmp_with_none(monkeypatch):
    for name in _AGENT_TMP_NAMES:
        monkeypatch.delenv(name, raising=False)
    assert claude_loop._AGENT_TMP_ENV == _AGENT_TMP_NAMES
    assert str(claude_loop._agent_tmp_dir()) == "/tmp"
    for name in reversed(_AGENT_TMP_NAMES):  # each one named earlier wins over those after it
        monkeypatch.setenv(name, f"/folder/of/{name}")
        assert str(claude_loop._agent_tmp_dir()) == f"/folder/of/{name}"
    monkeypatch.setenv("CLAUDE_CODE_TMPDIR", "")  # set and empty is not set
    assert str(claude_loop._agent_tmp_dir()) == "/folder/of/TMPDIR"


def test_a_probe_that_cannot_run_breaks_nothing(monkeypatch, capsys):
    def broken(path):
        raise ValueError("no statvfs here")

    monkeypatch.setattr(claude_loop.os, "statvfs", broken)
    assert claude_loop._report_agent_tmp_health() is None
    assert "/tmp probe failed to run: no statvfs here" in capsys.readouterr().err


# ── the revert of an iteration ───────────────────────────────────────────────────────────────────────────────────


def _repo(tmp_path: Path, subject: str = "iter-3: x") -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    _git(ws, "init", "-q")
    _git(ws, "config", "user.email", "t@t")
    _git(ws, "config", "user.name", "t")
    (ws / "serve.py").write_text("x = 1\n")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "template")
    (ws / "serve.py").write_text("x = 2\n")
    _git(ws, "commit", "-qam", subject)
    return ws


def test_a_revert_drops_what_the_turn_left_and_undoes_the_commit_in_every_tree(tmp_path, monkeypatch):
    ws = _repo(tmp_path)
    (ws / "serve.py").write_text("x = 3, uncommitted\n")
    (ws / "scratch.txt").write_text("left by the turn")
    seen = []
    monkeypatch.setattr(trees, "paths", lambda config: ["/other"])
    monkeypatch.setattr(trees, "revert", lambda container, others, subject: seen.append((others, subject)) or others)
    claude_loop._safe_revert(HOST, str(ws), {})
    assert (ws / "serve.py").read_text() == "x = 1\n" and not (ws / "scratch.txt").exists()
    assert _git(ws, "log", "-1", "--format=%s") == 'Revert "iter-3: x"'
    assert seen == [(["/other"], "iter-3: x")], "the same iteration's commits in the other trees, by subject"


def test_a_commit_that_is_not_an_iteration_s_is_not_looked_for_elsewhere(tmp_path, monkeypatch, capsys):
    ws = _repo(tmp_path, subject="the agent's own")
    seen = []
    monkeypatch.setattr(trees, "paths", lambda config: ["/other"])
    monkeypatch.setattr(trees, "revert", lambda *a: seen.append(a) or [])
    claude_loop._safe_revert(HOST, str(ws), {})
    assert seen == [] and (ws / "serve.py").read_text() == "x = 1\n"

    def refused(container, ws):
        raise RuntimeError("git revert: conflict")

    monkeypatch.setattr(workspace, "revert", refused)
    claude_loop._safe_revert(HOST, str(ws), {})
    assert "[arbor] revert failed: git revert: conflict" in capsys.readouterr().err, "said, never raised"


def test_a_lost_server_s_revert_stops_it_notes_it_and_reverts_unless_the_control_did(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        claude_loop.control, "_stop_server", lambda config, container, gpus: calls.append(("stop", gpus))
    )
    monkeypatch.setattr(claude_loop.control, "_safe_revert", lambda *a: calls.append(("revert", a[1])))
    state = CampaignState(iteration=6)
    got = claude_loop._lost_revert(
        claude_loop._Pass(state, {"gpu_ids": "0,1"}, "box", tmp_path, 6), "c", "/ws", "it hung", {"signals": ["hang"]}
    )
    assert got == {"iteration": 6, "decision": "REVERT", "metric": 0.0, "change": "c", "reason": "it hung"}
    assert calls == [("stop", "0,1"), ("revert", "/ws")]
    row = state.lessons[-1]
    assert row["server_lost"] == {"signals": ["hang"]} and row["decision"] == "REVERT", "the notes go on the row"
    assert CampaignState.load(tmp_path / "session.json").lessons[-1]["decision"] == "REVERT"
    calls.clear()
    state = CampaignState(iteration=7)
    state.iteration_notes["control"] = {"result": "fail", "detail": "no health", "restored": True}
    got = claude_loop._lost_revert(claude_loop._Pass(state, {}, "box", tmp_path, 7), "c", "/ws", "it hung", {})
    assert calls == [("stop", None)], "the control put the kept tree back: nothing left to revert"
    assert got["reason"].startswith("it hung [the kept tree did not serve on this node either")


# ── the servers left after a stop ────────────────────────────────────────────────────────────────────────────────


def test_the_servers_left_in_a_container_are_listed_once_each(monkeypatch):
    first = claude_loop._not_itself(claude_loop.frameworks.union("stop_patterns")[0])  # as pgrep is asked
    long = "python -m sglang.launch_server " + "--flag " * 30

    def run_in(container, argv, **kw):
        pattern = argv[-1]
        if pattern == first:
            return SimpleNamespace(returncode=0, stdout=f"101 {long}\n102 vllm serve m\n")
        if "grace" in pattern or pattern.startswith("VLLM"):
            raise RuntimeError("docker gone")
        return SimpleNamespace(returncode=0, stdout="102 vllm serve m\n")

    monkeypatch.setattr(workspace, "run_in", run_in)
    got = claude_loop._own_server_processes({"docker_container": "box"}, "box")
    assert got == [f"101 {long[:80]}".strip(), "102 vllm serve m"]


def test_a_pgrep_that_found_without_a_listing_still_names_the_pattern(monkeypatch):
    patterns = (*claude_loop.frameworks.union("stop_patterns"), *claude_loop.frameworks.union("post_grace_patterns"))
    monkeypatch.setattr(
        workspace,
        "run_in",
        lambda c, argv, **kw: SimpleNamespace(
            returncode=0 if argv[-1] == claude_loop._not_itself(patterns[0]) else 1, stdout=""
        ),
    )
    assert claude_loop._own_server_processes({}, "box") == [f"? {patterns[0]}"], "named by the pattern, unbracketed"


def test_under_a_host_the_server_left_is_the_group_its_pid_file_names(tmp_path, monkeypatch):
    """The look asks the server's process group, as the stop does: with no PID file there is no server of Arbor's
    to name; a group whose leader runs is the server; one whose leader has exited while a member still runs is
    still Arbor's, and the line says so; a group that is gone is nothing."""
    from arbor.execute import preflight

    config = {
        "mode": "component",
        "component": {"seconds": 0},
        "docker_container": "@host",
        "session_root": str(tmp_path),
    }
    pid_file = component.server_paths(component.session_root(config))[0]
    runs = {"group": True, "leader": True}
    monkeypatch.setattr(preflight, "group_alive", lambda pgid: runs["group"])
    monkeypatch.setattr(claude_loop.server, "_server_alive", lambda config: runs["leader"])
    assert claude_loop._own_server_processes(config, "@host") == [], "no PID file"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text("4242 1700000000\n")
    assert claude_loop._own_server_processes(config, "@host") == ["4242 (the server in server.pid)"]
    runs["leader"] = False
    assert claude_loop._own_server_processes(config, "@host") == [
        "4242 (the process group of the server in server.pid: its leader has exited, and a member of the group "
        "still runs)"
    ]
    runs["group"] = False
    assert claude_loop._own_server_processes(config, "@host") == []


# ── the arm check's read ─────────────────────────────────────────────────────────────────────────────────────────


def _armed(mode: str) -> CampaignState:
    return CampaignState(policy=Policy(arm_check=mode))


def test_the_arm_check_reads_the_live_server_unless_it_is_off(tmp_path, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(armcheck, "check", lambda config, d, **kw: asked.append(kw) or {"status": "ok", "reason": "r"})
    assert claude_loop._arm_check(_armed("off"), {}, tmp_path) is None and asked == []
    assert claude_loop._arm_check(_armed("enforce"), {}, tmp_path) == {"status": "ok", "reason": "r"}
    assert asked == [{}] and "Arm check (enforce): ok — r" in capsys.readouterr().err
    state = _armed("strict")
    assert claude_loop._arm_check(state, {}, tmp_path)["status"] == "ok"
    assert state.policy.arm_check == "record"
    assert "policy arm_check 'strict' is not one of" in capsys.readouterr().err


def test_under_a_host_the_arm_check_reads_the_server_by_its_pid_file_and_log(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(armcheck, "check", lambda config, d, **kw: asked.append(kw) or {"status": "ok"})
    config = {
        "mode": "component",
        "component": {"seconds": 0},
        "docker_container": "@host",
        "session_root": str(tmp_path),
    }
    claude_loop._arm_check(_armed("record"), config, tmp_path)
    pid_file, log = component.server_paths(component.session_root(config))
    assert asked == [{"pid_file": pid_file, "server_log": log}]


def test_a_read_that_failed_keeps_the_earlier_read(tmp_path, monkeypatch):
    def broken(config, d, **kw):
        raise OSError("no /proc")

    monkeypatch.setattr(armcheck, "check", broken)
    assert claude_loop._arm_check(_armed("record"), {}, tmp_path) == {
        "status": "unknown",
        "reason": "arm check failed: no /proc",
    }
    prior = {"status": "mismatch", "missing_flags": ["--x"]}
    assert claude_loop._arm_check(_armed("record"), {}, tmp_path, prior=prior) is prior
    unknown = {"status": "unknown", "reason": "earlier"}
    assert claude_loop._arm_check(_armed("record"), {}, tmp_path, prior=unknown)["reason"].startswith("arm check")

# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Every way an iteration ends, and what it books: the row (its legacy decision, its verdict, its intent, its reason),
the unmeasured streak, and the tree the pass leaves.

Through the real driver (``arbor.driver.main``) on a serving campaign over a host workspace, with only the seams that
need a GPU or a model stubbed: the agents' turns, the server's health and start, the card lease, the one-token probe,
correctness. One test per exit of ``run_iteration`` and of the gate's not-measured branches. They are the net under the
iteration machine: a change that moves where a verdict is decided leaves each of these as it is, and a change that
means to move a verdict changes the one line that says so.

The tree: ``serve.py`` says ``x = 1`` at the start; a pass that keeps nothing leaves it there.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

from arbor import component, driver
from arbor import outcome as oc
from arbor.execute import bench as bench_mod
from arbor.execute.workspace import HOST
from arbor.measure import scope as _scope
from arbor.policy import claude_loop
from arbor.tests.fake_agent import FakeAgent
from arbor.tests.test_iteration_safety import _git, _identity, _on_a_host_workspace  # noqa: F401 - a fixture

PACK = {
    "name": "serve-pack",
    "description": "Serve a model.",
    "objective": {
        "kind": "maximize_perf",
        "metric": "tput",
        "direction": "max",
        "unit": "tok/s",
        "measurement": {"count": 1, "threshold_rel": 1.01, "noise_band_pct": 1.0},
    },
    "validator": {
        "bench": "validator/bench.sh",
        "correctness": "validator/correctness.sh",
        "protected": ["validator/"],
    },
    "workload": {"kind": "serving"},
    "constraints": ["Keep it served."],
}
FINDING = 'LEDGER: {"id": "f-1", "type": "FACT", "claim": "the kernel is launch-bound"}'


def world(tmp_path: Path, component_mode: bool = False, kind: str = "serving") -> tuple[Path, Path, Path]:
    """A campaign on a host workspace whose serve.py says x = 1: (config, session, workspace)."""
    root = tmp_path / "arbor"
    pack = root / "packs" / "serve-pack"
    (pack / "knowledge").mkdir(parents=True)
    (pack / "validator").mkdir()
    (pack / "pack.yaml").write_text(yaml.dump({**PACK, "workload": {"kind": kind}}))
    (pack / "knowledge" / "how.md").write_text("# How\n")
    (pack / "validator" / "bench.sh").write_text("exit 1\n")
    (pack / "validator" / "correctness.sh").write_text("exit 1\n")
    return _on_a_host_workspace(tmp_path, root, pack, component_mode)


@dataclass
class Turn:
    """One iteration's script: what each stubbed seam returns, or raises."""

    edit: str | None = "x = 2"  # the agent's serve.py; None: it changes nothing
    path: str = "serve.py"  # the file the agent writes
    commits: bool = False  # the agent commits its edit itself, against its instructions
    says: str = "INTENT: WIN"  # the agent's last lines: its intent, its ledger records
    agent: BaseException | None = None  # the agent's turn raises this (after its edit)
    rule: dict = field(default_factory=dict)  # a static rule that refuses the change: {weights|golden|tables: [...]}
    server: object = "SERVER_READY"  # the server turn's output, or an exception
    healthy: bool = True  # the health check after the server turn
    lease: list = field(default_factory=list)  # successive answers of the card-lease check ("" when free)
    bench: dict | None = field(default_factory=lambda: {"tput": 90.0})  # bench_output.json, or None
    bench_out: object = "METRIC: 90"  # the bench turn's output, or an exception
    after_bench: str = ""  # why the server the bench measured cannot be checked
    correctness: object = field(default_factory=lambda: {"passed": True, "score": 1.0})
    silent: bool = False  # the server stopped answering the one-token probe
    moved: bool = False  # a pinned validator moved
    critic: object = "DECISION: UPHOLD\nREASON: ok"  # the critic's output, or an exception
    switches: str | None = None  # S4's refusal of a KEEP's switches
    unserved: tuple | None = None  # S4 could not serve them, and not for the change: (symptom, why)
    short: dict = field(default_factory=lambda: {"verdict": "not_run"})  # the short-prompt check at a KEEP
    node: bool = True  # the kept tree serves on this node when a control asks
    restart: str | None = None  # the cold cache before the bench: None, the flush answers; "back" or
    #                                             "lost", no flush, and the same tree started again comes back or not


CLEAN = Turn(edit="x = 9")  # a measured REVERT (90 against 100): the node served cleanly
AGENTS_OWN = "the agent's own commit"  # the subject of a commit the agent makes itself
WIN = dict(bench={"tput": 110.0}, bench_out="METRIC: 110")


def stub(monkeypatch, ws: Path, session: Path, turns: list[Turn]) -> dict:
    cur: dict = {"t": None, "n": None}
    real_run_iteration = claude_loop.run_iteration

    def run_iteration(config_path, arbor_root, session_dir, iteration):
        cur["n"] = iteration
        return real_run_iteration(config_path, arbor_root, session_dir, iteration)

    monkeypatch.setattr(driver, "run_iteration", run_iteration)

    def agent(prompt, **kw):
        t = cur["t"] = turns.pop(0)
        if t.edit is not None:
            (ws / t.path).parent.mkdir(parents=True, exist_ok=True)
            (ws / t.path).write_text(t.edit + "\n")
            if t.commits:
                _git(ws, "add", "-A")
                _git(ws, "commit", "-q", "-m", AGENTS_OWN)
        if t.agent is not None:
            raise t.agent
        return f"DONE: {t.edit or 'nothing to change'}\n{t.says}"

    def said(field: str):
        """The current turn's answer for ``field``, raised when it is an exception."""

        def answer(prompt, **kw):
            out = getattr(cur["t"], field)
            if isinstance(out, BaseException):
                raise out
            return out

        return answer

    def bench(prompt, **kw):
        if cur["t"].bench is not None:
            (session / f"iter_{cur['n']}" / "bench_output.json").write_text(json.dumps(cur["t"].bench))
        return said("bench_out")(prompt)

    # The critic, and any turn of another label, answer as the turn's ``critic`` says.
    FakeAgent(monkeypatch, agent=agent, server=said("server"), bench=bench, default=said("critic"))
    # The loop is a package (arbor/policy/claude_loop), and a function looks a name up in the part it lives in: each
    # stand-in is set on every part whose functions read the name. One stays on the entry, ``_lease_held``, which
    # the master reads through ``claude_loop`` when it clears a stop.
    monkeypatch.setattr(claude_loop.bounds, "DONE_POLL_S", 0.01)
    monkeypatch.setattr(claude_loop.control, "LOST_GAP_S", 0)

    def nothing(*a, **k):
        return None

    def no_log(*a, **k):
        return ""

    def start(*a, **k):
        return 4242 if cur["t"] is not None and cur["t"].restart == "back" else 0

    def lease(config, container, gpu_ids):
        return cur["t"].lease.pop(0) if cur["t"].lease else ""

    # While a control runs, the health check and the one-token request are the kept tree's on this node (``node``).
    def healthy(config, timeout=600):
        return cur["t"].node if cur.get("control") else cur["t"].healthy

    for name, stand_in in (
        ("_stop_server", nothing),
        ("_server_log_tail", no_log),
        ("_wait_healthy", healthy),
        ("_lease_held_after_stop", lease),
    ):
        monkeypatch.setattr(claude_loop.control, name, stand_in)  # the control of the kept tree
        monkeypatch.setattr(claude_loop.restarts, name, stand_in)  # the cold cache, the switch check
        monkeypatch.setattr(claude_loop.serve, name, stand_in)  # the iteration's own serve
    monkeypatch.setattr(claude_loop.propose, "_stop_server", nothing)  # Step 0's cleanup
    monkeypatch.setattr(claude_loop.ruling, "_server_log_tail", no_log)  # a stability claim's evidence
    monkeypatch.setattr(claude_loop.control, "_start_server", start)
    monkeypatch.setattr(claude_loop.restarts, "_start_server", start)
    for name in ("_arm_check", "_collect_kv_trace"):
        monkeypatch.setattr(claude_loop.checks, name, nothing)
    monkeypatch.setattr(claude_loop.restarts, "_arm_check", nothing)
    monkeypatch.setattr(claude_loop.serve, "_arm_check", nothing)
    monkeypatch.setattr(
        claude_loop.restarts, "_flush_cache", lambda config: cur["t"] is None or cur["t"].restart is None
    )
    monkeypatch.setattr(
        claude_loop.judge,
        "_check_switches",
        lambda at, work, git_diff, pair: (cur["t"].switches or "", cur["t"].unserved),
    )
    real_control = claude_loop._control

    def control(*a, **k):
        cur["control"] = True
        try:
            return real_control(*a, **k)
        finally:
            cur["control"] = False

    monkeypatch.setattr(claude_loop.control, "_control", control)
    monkeypatch.setattr(
        claude_loop.control,
        "_one_token",
        lambda config: (200 if cur["t"].node else 0) if cur.get("control") else (0 if cur["t"].silent else 200),
    )
    monkeypatch.setattr(claude_loop, "_lease_held", lease)
    # No server of Arbor's is left running after its stop, unless a test says so. Standalone, the harness asks pgrep
    # on the workspace's machine (``_own_server_processes``), and on ``@host`` that is the machine the suite runs on:
    # a server another suite started there, or that suite's own pgrep for "vllm serve", made a node_busy row read
    # server_stuck (seen with 4 runs of this file at once).
    monkeypatch.setattr(claude_loop.server, "_own_server_processes", lambda config, container: [])
    for name in ("weights", "golden", "tables"):
        target = {
            "weights": "_weight_precision_changes",
            "golden": "_golden_changes",
            "tables": "_aiter_table_problems",
        }[name]
        monkeypatch.setattr(claude_loop.commit, target, lambda *a, _n=name, **k: list(cur["t"].rule.get(_n) or []))
    real_after = claude_loop._after_bench
    monkeypatch.setattr(
        claude_loop.checks,
        "_after_bench",
        lambda state, config, container, iter_dir, arm: (
            (arm, False, cur["t"].after_bench)
            if cur["t"].after_bench
            else real_after(state, config, container, iter_dir, arm)
        ),
    )
    real_verify = claude_loop.verify_unchanged

    def verify(pinned, current):
        if cur["t"] is not None and cur["t"].moved:
            return type(
                "R", (), {"ok": False, "changed": tuple(sorted(pinned))[:1], "reason": "validator/bench.sh changed"}
            )()
        return real_verify(pinned, current)

    monkeypatch.setattr(claude_loop.ruling, "verify_unchanged", verify)

    def correctness(config, d, extra_env=None, cap=None):
        c = cur["t"].correctness
        if isinstance(c, BaseException):
            raise c
        return dict(c)

    monkeypatch.setattr(bench_mod, "run_correctness", correctness)
    monkeypatch.setattr(
        bench_mod,
        "run_bench",
        lambda config, d, extra_env=None: (  # a document's bench
            {"status": "ok", **cur["t"].bench} if cur["t"].bench else {"status": "failed", "error": "it wrote nothing"}
        ),
    )
    monkeypatch.setattr(_scope, "image_of", lambda config, runner=None: "sha256:probe")
    monkeypatch.setattr("arbor.execute.watch.gpu_vram_used", lambda ids: {})
    monkeypatch.setattr("arbor.measure.short_prompts.check_keep", lambda *a, **k: dict(cur["t"].short))
    monkeypatch.setattr("arbor.measure.short_prompts.probe_iteration", lambda *a, **k: {"answered": 0})
    monkeypatch.setattr("arbor.master._root_baseline", lambda *a, **k: None)
    return cur


def test_a_turn_s_content_in_a_submodule_ends_the_run_and_a_restart_goes_on_only_once_it_is_put_back(
    tmp_path, monkeypatch
):
    """No commit of a tree holds a submodule's content. Counted as no change, such an edit stayed in the tree under
    every later server and was credited to the next reading; before that its commit failed as a harness error."""
    from arbor.execute import trees

    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [CLEAN, Turn(), CLEAN, CLEAN])
    move = {"tree": "/pkg/aiter", "submodule": "3rdparty/ck", "change": "new", "files": ["fmha.hpp"]}
    looks = iter([[], [move]])
    monkeypatch.setattr(trees, "submodule_moves", lambda container, config, session_dir: next(looks, [move]))

    assert run(cfg, 9) == 0

    row = rows(session, 2)[-1]
    assert (row["verdict"], row["cause"], row["by"]) == (NOTHING, "change_uncarried", "undetermined")
    assert row["submodules"] == [move] and "3rdparty/ck of /pkg/aiter" in row["reason"]
    assert (ws / "serve.py").read_text().strip() == "x = 1", "what the turn left in the workspace went back"
    assert _git(ws, "log", "--format=%s").count("iter-2:") == 0, "nothing of it was committed"
    assert rows(session, 3) == [], "the run ends at this iteration, not after three"
    assert state(session)["invalid_streak"] == 0, "a stop holds the streak"
    aborted = (session / "ABORTED.md").read_text()
    assert "\nCause: change_uncarried (undetermined)" in aborted
    assert not aborted.startswith("# The agent's turns"), "a build's leftovers read the same: the turn is not blamed"
    assert "Among the files that differ: fmha.hpp" in aborted and "a `clear` message is refused" in aborted
    exit_ = json.loads((session / "exit.json").read_text())
    assert (exit_["reason"], exit_["cause"], exit_["by"]) == ("aborted", "change_uncarried", "undetermined")
    assert (exit_["outcome"], exit_["resumable"], exit_["clearable"]) == ("broken", False, False)
    assert "another_node" not in exit_, "the content is in the tree wherever the run is started"
    from arbor import component, interface

    assert interface.check_record("exit", exit_) == []
    assert component.clearable(session) == (False, component.clearable(session)[1])
    assert "set aside at a start once no submodule holds other content" in component.clearable(session)[1]

    # Started again with the content still there: the stop stands, and nothing runs.
    monkeypatch.setattr(trees, "submodule_look", lambda container, config, session_dir: [move])
    assert run(cfg, 9) == 0
    assert rows(session, 3) == [] and (session / "ABORTED.md").exists()

    # A start that cannot look does not take that for a submodule put back.
    def cannot(container, config, session_dir):
        raise RuntimeError("the container did not answer")

    monkeypatch.setattr(trees, "submodule_look", cannot)
    assert run(cfg, 9) == 0
    assert rows(session, 3) == [] and (session / "ABORTED.md").exists()

    # Put back: the stop is set aside by itself, and the next iteration is measured.
    monkeypatch.setattr(trees, "submodule_look", lambda container, config, session_dir: [])
    monkeypatch.setattr(trees, "submodule_moves", lambda container, config, session_dir: [])
    assert run(cfg, 3) == 0
    assert not (session / "ABORTED.md").exists() and len(list(session.glob("ABORTED-submodule-*.md"))) == 1
    assert Booked.of(session, ws, 3) == Booked(**REVERT, intent="WIN"), "CLEAN: served and measured again"


def test_a_bench_that_divided_by_another_gpu_count_is_not_booked(tmp_path, monkeypatch, capsys):
    """A launch moved to TP8 was benched with a divisor of 4, and twice its throughput per GPU was kept as a gain."""
    cfg, session, ws = world(tmp_path)
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "tp": 8}))  # the launch serves on eight cards
    monkeypatch.setattr(claude_loop.checks, "_UNSIZED_SAID", [])
    win = dict(bench_out="METRIC: 110")
    stub(
        monkeypatch,
        ws,
        session,
        [
            Turn(edit="x = 2", bench={"tput": 110.0, "tp": 4}, **win),  # the bench divided by four
            Turn(edit="x = 3", bench={"tput": 110.0, "tp": 8}, **win),  # by eight: a reading
            Turn(edit="x = 4", bench={"tput": 120.0}, **win),
        ],
    )  # it reports none: not checked

    assert run(cfg, 3) == 0

    row = rows(session, 1)[-1]
    assert (row["decision"], row["verdict"], row["intent"]) == ("INVALID", "NOT_MEASURED", "WIN")
    assert (row["cause"], row["by"]) == ("bench_divisor", "harness")
    assert row["divisor"] == {"served": 8, "bench": 4, "from": "launch"}
    assert row["reason"].startswith("the bench divided by TP 4 and the server ran TP 8 (the launch's flags)")
    assert row.get("metric") in (None, 0, 0.0), "110 was not booked: it is half of it on this launch"
    assert [e["iteration"] for e in _queue(session)] == [1], "nothing is known of the change: it is measured again"
    kept = rows(session, 2)[-1]
    assert (kept["decision"], kept["metric"]) == ("KEEP", 110.0) and "divisor" not in kept
    assert kept["scope"]["tp"] == 8, "the row's scope is the served launch's"
    last = rows(session, 3)[-1]
    assert (last["decision"], last["metric"]) == ("KEEP", 120.0) and last["scope"]["tp"] == 8
    said = capsys.readouterr().err
    assert said.count("the bench reports no tensor-parallel size") == 1, "said once, with the launch's size"
    assert "not checked against the launch's TP 8" in said


def test_a_bench_told_fewer_cards_than_the_launch_serves_is_not_run(tmp_path, monkeypatch):
    """The bench takes its layout from the live config, which the agent edits: a GPU_COUNT of 4 under a launch that
    serves two TP4 replicas (8 cards) would double the per-GPU figure with nothing served differently. It is not run,
    and the iteration is not measured; told the 8 it serves, the same launch is measured."""
    cfg, session, ws = world(tmp_path)
    serves_8 = "--tensor-parallel-size 4 --data-parallel-size 2"

    def told(n):
        return json.dumps({"server_env": {"VLLM_X": "1", "GPU_COUNT": str(n)}, "server_flags": serves_8})

    win = dict(bench_out="METRIC: 110", bench={"tput": 110.0})
    stub(
        monkeypatch,
        ws,
        session,
        [Turn(path="arbor/config.json", edit=told(4), **win), Turn(path="arbor/config.json", edit=told(8), **win)],
    )

    assert run(cfg, 2) == 0

    row = rows(session, 1)[-1]
    assert (row["decision"], row["verdict"], row["intent"]) == ("INVALID", "NOT_MEASURED", "WIN")
    assert (row["cause"], row["by"]) == ("bench_divisor", "harness")
    assert row["layout"] == {"GPU_COUNT": {"told": 4, "served": 8}, "from": "launch"}
    assert row["reason"].startswith("the bench would be told GPU_COUNT 4 where the server serves 8")
    assert row.get("metric") in (None, 0, 0.0), "nothing was booked"
    kept = rows(session, 2)[-1]
    assert (kept["decision"], kept["metric"]) == ("KEEP", 110.0) and "layout" not in kept


def test_a_campaign_whose_own_config_tells_the_bench_another_count_books_no_reading_on_another_scale(
    tmp_path, monkeypatch, capsys
):
    """Found in the review of this change. vLLM at TP 4 with ``GPU_COUNT=8`` in the campaign's own ``server_env`` (a
    count copied from a node of eight), and a bench that divides by ``GPU_COUNT``: the root's bar was a total of
    8,000 over 8. Iteration 1 was not measured ("told GPU_COUNT 8 where the server serves 4"), the reason asked the
    agent to make the live config name what the launch serves, the agent wrote 4, and iteration 2 read 8,000 over 4
    against that bar: a KEEP at +100 % with nothing served differently.

    Now the start is refused: the person who wrote the config corrects it. And where such a campaign runs all the
    same (a session from before this rule), none of its iterations is measured, whatever the live config says."""
    from arbor import master

    cfg, session, ws = world(tmp_path)
    own = {
        **json.loads(cfg.read_text()),
        "tp": 4,
        "server_env": {"VLLM_X": "1", "GPU_COUNT": "8", "TP": "4"},
        "baseline_record": {"mean": 1000.0},
    }  # the root's 8,000 over the 8 it was told
    cfg.write_text(json.dumps(own))
    corrected = json.dumps({"server_env": {"VLLM_X": "1", "GPU_COUNT": "4", "TP": "4"}, "server_flags": "--a 1"})
    turns = [
        Turn(bench={"tput": 1000.0}, bench_out="METRIC: 1000"),
        Turn(path="arbor/config.json", edit=corrected, bench={"tput": 2000.0}, bench_out="METRIC: 2000"),
    ]
    stub(monkeypatch, ws, session, turns)

    assert run(cfg, 2) == 2, "refused at the start"
    said = capsys.readouterr()
    assert "the bench would be told GPU_COUNT 8 where the server serves 4 (the launch's flags)" in said.out + said.err
    assert "The campaign's own config tells the bench this under its own launch" in said.out + said.err
    assert not (session / "session.json").exists() or rows(session, 1) == [], "nothing ran"

    # A session that is past its start: the same two turns, with the start's refusal taken out.
    real = master.start_refusals
    monkeypatch.setattr(
        master,
        "start_refusals",
        lambda *a, **k: ([r for r in real(*a, **k)[0] if "GPU_COUNT" not in r], real(*a, **k)[1]),
    )
    assert run(cfg, 2) == 0
    for n in (1, 2):
        row = rows(session, n)[-1]
        assert (row["decision"], row["verdict"], row["cause"], row["by"]) == (
            "INVALID",
            "NOT_MEASURED",
            "bench_divisor",
            "harness",
        ), row
        assert row["layout"] == {"GPU_COUNT": {"told": 8, "served": 4}, "from": "launch"}
        assert "The agent is not asked to" in row["reason"] and "it must name what the launch" not in row["reason"]
    assert state(session)["best_metric"] == 1000.0, "the bar did not move: no reading on another scale"


def test_the_served_layout_is_the_live_process_s_as_its_parser_reads_it(tmp_path, monkeypatch):
    """vLLM's launch writes the config's TP before the flags, so a change to TP 8 ends as
    ``--tensor-parallel-size 4 -tp 8``, and the server keeps the last. Read as the first spelling, 4 cards: a bench
    told 4 ran and its figure was booked for a launch on 8, and one told the 8 it serves was refused. The process is
    asked, not the live config's flags, which here name no size."""
    cfg, session, ws = world(tmp_path)
    argv = ["vllm", "serve", "/m", "--port", "8006", "--tensor-parallel-size", "4", "--a", "1", "-tp", "8"]

    def told(n):
        return json.dumps({"server_env": {"VLLM_X": "1", "GPU_COUNT": str(n)}, "server_flags": "--a 1"})

    win = dict(bench_out="METRIC: 110", bench={"tput": 110.0})
    stub(
        monkeypatch,
        ws,
        session,
        [Turn(path="arbor/config.json", edit=told(4), **win), Turn(path="arbor/config.json", edit=told(8), **win)],
    )
    monkeypatch.setattr(
        claude_loop.checks,
        "_arm_check",
        lambda *a, **k: {
            "status": "ok",
            "effective": {"pid": 7, "argv": argv, "flags": {"--tensor-parallel-size": "4", "-tp": "8"}},
        },
    )
    monkeypatch.setattr(
        claude_loop.restarts,
        "_arm_check",
        lambda *a, **k: {
            "status": "ok",
            "effective": {"pid": 7, "argv": argv, "flags": {"--tensor-parallel-size": "4", "-tp": "8"}},
        },
    )
    monkeypatch.setattr(
        claude_loop.serve,
        "_arm_check",
        lambda *a, **k: {
            "status": "ok",
            "effective": {"pid": 7, "argv": argv, "flags": {"--tensor-parallel-size": "4", "-tp": "8"}},
        },
    )

    assert run(cfg, 2) == 0

    row = rows(session, 1)[-1]
    assert (row["decision"], row["verdict"], row["cause"]) == ("INVALID", "NOT_MEASURED", "bench_divisor")
    assert row["layout"] == {"GPU_COUNT": {"told": 4, "served": 8}, "from": "process"}
    assert row["reason"].startswith(
        "the bench would be told GPU_COUNT 4 where the server serves 8 (the live server's own flags)"
    )
    kept = rows(session, 2)[-1]
    assert (kept["decision"], kept["metric"]) == ("KEEP", 110.0) and "layout" not in kept


def test_a_node_whose_temporary_directory_is_gone_starts_no_agent_and_ends_the_run_as_the_node_s(tmp_path, monkeypatch):
    """A preempted job loses its /tmp before its grace ends. Three agent turns were spent on such a node in
    seventy seconds, each booked `agent_failed`, and the run ended as the agent's doing, not to be resumed."""
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [CLEAN, Turn(), Turn()])
    probes = iter([None, "FileNotFoundError errno=2: [Errno 2] No such file or directory: '/tmp/.arbor-tmp-probe-7'"])
    monkeypatch.setattr(claude_loop.propose, "_report_agent_tmp_health", lambda: next(probes))

    assert run(cfg, 9) == 0

    row = rows(session, 2)[-1]
    assert (row["verdict"], row["cause"], row["by"]) == (NOTHING, "node_tmp", "environment")
    assert "temporary directory cannot be written" in row["reason"]
    assert (ws / "serve.py").read_text().strip() == "x = 1", "no agent ran: nothing was edited"
    assert rows(session, 3) == [], "the run ends at this iteration, not after three"
    aborted = (session / "ABORTED.md").read_text()
    assert aborted.startswith("# The node\n") and "\nCause: node_tmp (environment)" in aborted
    assert state(session)["invalid_streak"] == 0, "it says nothing about the next iteration on another node"
    from arbor import component

    assert component.another_node_may_serve(session), "the same command goes on elsewhere"


def test_each_end_of_a_pass_writes_what_it_booked_to_the_session_s_metrics(tmp_path, monkeypatch):
    """A pass ends in two places (arbor/driver.py): as it usually does, and where a failure that ends the run takes
    it out. Each writes the session's rows to its metrics (arbor/records/row_metrics.py).

    Held by what the file holds when the run's own end comes. The exit record writes the same rows a moment later,
    so a test that read the file after the run passed with both calls gone, and one that asked who had called
    held the calls and not what they wrote."""
    from arbor import metrics

    def verdicts(session):
        return {r["labels"].get("iteration"): r["value"] for r in metrics.read(session, "campaign.verdict")}

    real, at_the_end = component.exit_record, []

    def exit_record(session_dir, *args, **kwargs):
        at_the_end.append(verdicts(session_dir))  # before the run's own end writes anything
        return real(session_dir, *args, **kwargs)

    monkeypatch.setattr(component, "exit_record", exit_record)

    (tmp_path / "usual").mkdir()
    cfg, session, ws = world(tmp_path / "usual")
    stub(monkeypatch, ws, session, [CLEAN])
    assert run(cfg, 1) == 0
    assert at_the_end and at_the_end[0] == {1: "REVERT"}, f"the usual end of a pass: {at_the_end}"

    del at_the_end[:]
    (tmp_path / "failed").mkdir()
    cfg, session, ws = world(tmp_path / "failed")
    stub(monkeypatch, ws, session, [Turn(correctness=RuntimeError("the eval harness crashed")), Turn(edit="x = 3")])
    monkeypatch.setattr(driver, "SAME_FAILURE_LIMIT", 1)  # the first failure of its kind ends the run
    assert run(cfg, 3) == 0
    assert (session / "ABORTED.md").exists() and rows(session, 2) == [], "the run ended at the failure"
    assert at_the_end and at_the_end[0] == {1: "NOT_MEASURED"}, f"the end a failure takes: {at_the_end}"


def run(cfg: Path, iters: int) -> int:
    return driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", str(iters)])


def state(session: Path) -> dict:
    return json.loads((session / "session.json").read_text())


def rows(session: Path, n: int) -> list[dict]:
    """The gate rows of iteration n (annotations aside)."""
    return [r for r in state(session)["lessons"] if r.get("iteration") == n and r.get("verdict")]


@dataclass
class Booked:
    """What an iteration booked, as these tests compare it."""

    decision: str
    verdict: str | None = None
    intent: str | None = None
    streak: int = 0
    x: str = "x = 1"

    @classmethod
    def of(cls, session: Path, ws: Path, n: int) -> "Booked":
        found = rows(session, n)
        tree = (ws / "serve.py").read_text().strip()
        if not found:
            return cls("(no row)", None, None, state(session)["invalid_streak"], tree)
        row = found[-1]
        return cls(row["decision"], row["verdict"], row["intent"], state(session)["invalid_streak"], tree)


def after_a_clean_serve(
    tmp_path, monkeypatch, fault: Turn, component_mode: bool = False, kind: str = "serving"
) -> tuple[Booked, dict, Path]:
    """Iteration 1 serves cleanly (a measured REVERT); iteration 2 is ``fault``: what it booked, its row, the
    session."""
    cfg, session, ws = world(tmp_path, component_mode, kind)
    stub(monkeypatch, ws, session, [CLEAN, fault])
    assert run(cfg, 2) == 0
    assert rows(session, 1)[-1]["decision"] == "REVERT"
    found = rows(session, 2)
    return Booked.of(session, ws, 2), (found[-1] if found else {}), session


INVALID = dict(decision="INVALID", verdict="NOT_MEASURED", streak=1)
HELD = dict(INVALID, streak=0)  # not measured, by something that says nothing about the next iteration
NOTHING = "NO_CANDIDATE"  # the row's verdict when the iteration produced no change to judge
REVERT = dict(decision="REVERT", verdict="REVERT")
NOTHING_LEARNED = "probe closed no ledger entry — nothing was learned"
#: What a lost server changes: not measured while it answers, the change's REVERT once it stopped answering.
BY_LIVENESS = [(False, dict(INVALID, intent="WIN")), (True, dict(REVERT, intent="WIN"))]
LOST = "the server hung or died under this change"


def test_an_iteration_names_where_its_turns_metrics_go(tmp_path, monkeypatch):
    """``run_iteration`` tells the turn meter the session and the iteration (arbor/records/turn_metrics.py ``into``). With
    that line gone every turn's metrics would be written nowhere, and no test said so."""
    from arbor.records import turn_metrics

    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [CLEAN, CLEAN])
    stubbed, seen = claude_loop._run_claude, []

    async def noting(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        seen.append(dict(turn_metrics._TO or {}))
        return await stubbed(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", noting)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", noting)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", noting)
    monkeypatch.setattr(turn_metrics, "_TO", None)
    assert run(cfg, 2) == 0
    assert seen and all(Path(to["session"]).resolve() == session.resolve() for to in seen)
    assert sorted({to["iteration"] for to in seen}) == [1, 2], "each iteration's turns name their own iteration"


# ── the agent's turn ────────────────────────────────────────────────────────────────────────────────────────────────


def test_an_agent_turn_past_its_cap_is_not_measured_and_its_edits_go(tmp_path, monkeypatch):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(agent=component.PhaseTimeout("agent", 5400)))
    assert got == Booked(**dict(INVALID, verdict=NOTHING), intent="LEARN") and "agent" in row["reason"]


#: A host's two time bounds, and what a row's reason calls each. A cut by either holds the streak; the hand-off
#: time's has its own cause, because the campaign goes on in the next job.
BOUNDS = [("deadline", "the deadline"), ("handoff", "the hand-off time")]


def test_a_model_that_refuses_the_agent_ends_the_run_unreachable_and_resumable(tmp_path, monkeypatch):
    # What `_run_claude` leaves when the model refused a start for the whole of its bound
    # (arbor/tests/test_agent_connect_retry.py holds that half): from there to the run's end.
    refused = "Claude Code returned an error result: Failed to authenticate. API Error: 403 Forbidden (exit code: 1)"
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit=None, agent=RuntimeError(refused))] * 3)
    monkeypatch.setattr(claude_loop.turn, "_unreachable", refused)

    assert run(cfg, 9) == 0, "a standalone run exits 0 for it; its record says resumable"

    assert [Booked.of(session, ws, n).decision for n in (1, 2, 3, 4)] == ["INVALID"] * 3 + ["(no row)"]
    row = rows(session, 3)[-1]
    assert (row["cause"], row["by"]) == ("agent_unreachable", "agent")
    aborted = (session / "ABORTED.md").read_text()
    assert aborted.startswith("# Model unreachable\n"), "the head a resumed run sets aside"
    assert "The model refused the agent: " in aborted and "API Error: 403" in aborted
    exit_ = json.loads((session / "exit.json").read_text())
    assert (exit_["reason"], exit_["cause"], exit_["by"]) == ("unreachable", "agent_unreachable", "agent")
    assert (exit_["outcome"], exit_["resumable"]) == ("resumable", True)


@pytest.mark.parametrize("bound", ["deadline", "handoff"])
def test_an_agent_turn_a_host_s_bound_cuts_is_not_measured_and_holds_the_streak(tmp_path, monkeypatch, bound):
    fault = Turn(agent=component.PhaseTimeout("agent", 900, bound=bound))
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**dict(HELD, verdict=NOTHING), intent="LEARN")
    assert (row["cause"], row["by"]) == (bound, "outside")


def test_a_cut_raised_as_by_deadline_alone_is_still_the_deadline_s(tmp_path, monkeypatch):
    fault = Turn(agent=component.PhaseTimeout("agent", 900, by_deadline=True))
    _got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert (row["cause"], row["by"]) == ("deadline", "outside")


def test_an_agent_that_could_not_run_is_not_measured_and_three_end_the_run(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit=None, agent=RuntimeError("ENOENT: mkdir '/tmp/claude-1'"))] * 3)

    assert run(cfg, 9) == 0

    assert [Booked.of(session, ws, n).decision for n in (1, 2, 3, 4)] == ["INVALID"] * 3 + ["(no row)"]
    row = rows(session, 3)[-1]
    assert (row["intent"], row["reason"]) == ("LEARN", "agent did not run: ENOENT: mkdir '/tmp/claude-1'")
    assert row["verdict"] == NOTHING, "no change was committed: counted as not measured, and said as it is"
    aborted = (session / "ABORTED.md").read_text()
    assert aborted.startswith("# The agent's turns\n"), "whose it is, where a reader starts"
    assert "3 iterations in a row had no measurement, each on the agent's side" in aborted
    assert "(its turn could not run, left undone what it owed, or its own doing took the measurement away)" in aborted
    assert "the harness is broken" not in aborted, "the agent's doing is not sent to the harness"
    assert "\nCause: agent_failed (agent)\n" in aborted, "what ended the run, for its exit record"
    assert state(session)["invalid_streak"] == 3


def test_an_agent_that_changes_nothing_is_no_candidate_counted_as_a_null(tmp_path, monkeypatch):
    got, row, session = after_a_clean_serve(tmp_path, monkeypatch, Turn(edit=None))
    assert got == Booked(**dict(REVERT, verdict=NOTHING), intent="WIN")
    assert row["reason"] == "agent made no changes to workspace"
    assert state(session)["null_streak"] == 2, "a null for the pace, as its REVERT was"


def test_an_agent_that_commits_its_change_itself_is_measured_as_one_that_left_it_uncommitted(tmp_path, monkeypatch):
    """The agent is told to leave its edits for the harness to commit. One that committed anyway left nothing
    uncommitted to see: the iteration was booked as having changed nothing, and its change was never measured. Its
    commits are folded into the iteration's own, so it is measured, kept or reverted as any other."""
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit="x = 2", commits=True, **WIN), Turn(edit="x = 3", commits=True)])

    assert run(cfg, 2) == 0

    assert Booked.of(session, ws, 1).decision == "KEEP" and rows(session, 1)[-1]["metric"] == 110.0
    assert Booked.of(session, ws, 2) == Booked(**REVERT, intent="WIN", x="x = 2"), "back to the kept tree"
    subjects = _git(ws, "log", "--format=%s").splitlines()
    assert AGENTS_OWN not in subjects, "one commit an iteration, the harness's"
    for n, line in ((1, "+x = 2"), (2, "+x = 3")):
        sha = _git(ws, "log", "--format=%H", f"--grep=^iter-{n}:", "-1")
        assert line in _git(ws, "show", "--format=", sha).splitlines(), f"iter-{n}'s commit holds the change"


def test_a_change_the_agent_committed_itself_waits_for_the_revisit_when_it_is_not_measured(tmp_path, monkeypatch):
    """The note for the revisit keeps the change as a patch of the iteration's commit: an agent's own commit under
    an empty one of the harness's would leave the note holding nothing."""
    got, _row, session = after_a_clean_serve(
        tmp_path, monkeypatch, Turn(edit="x = 2", commits=True, lease=["GPU 0 holds 40 GB"])
    )
    assert got == Booked(**INVALID, intent="WIN"), "the kept tree is back, and the change is not measured"
    [entry] = [e for e in _queue(session) if e["iteration"] == 2]
    kept = [p.read_text() for p in (session / "revisit").rglob("*.patch")]
    assert entry["revisit"] is None and any("+x = 2" in text for text in kept), "the note holds the change itself"


def test_a_cut_turn_that_had_committed_by_itself_leaves_neither_its_commit_nor_its_edit(tmp_path, monkeypatch):
    """A turn that ran out of time is no candidate, and what it left goes: what it had committed too."""
    fault = Turn(edit="x = 2", commits=True, agent=component.PhaseTimeout("agent", 5400))
    got, _row, _session = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**dict(INVALID, verdict=NOTHING), intent="LEARN"), "the kept tree, x = 1"
    assert AGENTS_OWN not in _git(tmp_path / "workspace", "log", "--format=%s").splitlines()


def test_a_learn_that_changes_nothing_and_records_a_finding_is_a_probe(tmp_path, monkeypatch):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(edit=None, says=f"{FINDING}\nINTENT: LEARN"))
    assert got == Booked("PROBE", "KEEP", "LEARN") and row["findings"] == ["f-1"]


# ── before any GPU time ─────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "rule,says",
    [
        ({"weights": ["dtype fp8"]}, "changes the model's weight precision"),
        ({"golden": ["max_model_len"]}, "changes the host's golden acceptance"),
        ({"tables": ["fmoe.csv lacks its columns"]}, "a tuned AITER table lacks AITER's own columns"),
    ],
)
def test_a_change_a_hard_rule_refuses_is_reverted_unmeasured(tmp_path, monkeypatch, rule, says):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(rule=rule))
    assert got == Booked(**REVERT, intent="WIN") and row["reason"].startswith(says)


def test_a_read_only_learn_skips_the_server_and_keeps_its_finding(tmp_path, monkeypatch):
    probe = Turn(edit="notes", path="arbor/eval/notes.md", says=f"{FINDING}\nINTENT: LEARN", bench=None)
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, probe)
    assert got == Booked("PROBE", "KEEP", "LEARN") and "read-only probe" in row["reason"]


def test_a_learn_that_closes_no_ledger_entry_is_a_revert(tmp_path, monkeypatch):
    probe = Turn(edit="notes", path="arbor/eval/notes.md", says="INTENT: LEARN", bench=None)
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, probe)
    assert got == Booked(**REVERT, intent="LEARN") and row["reason"] == NOTHING_LEARNED


def test_a_win_whose_commit_changes_nothing_served_is_no_candidate_without_a_server(tmp_path, monkeypatch):
    scratch = Turn(edit="notes", path="arbor/eval/notes.md", server=RuntimeError("no server is started"), bench=None)
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, scratch)
    assert got == Booked(**dict(REVERT, verdict=NOTHING), intent="WIN")
    assert row["reason"].startswith("no served change:")


def test_a_document_is_judged_on_the_harness_s_own_validators(tmp_path, monkeypatch):
    got, _, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(bench={"tput": 110.0}), kind="document")
    assert got == Booked("KEEP", "KEEP", "WIN", x="x = 2")


# ── the server ──────────────────────────────────────────────────────────────────────────────────────────────────────


def test_cards_another_process_holds_before_the_start_are_not_measured(tmp_path, monkeypatch):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(lease=["GPU 0 holds 40 GB"]))
    assert got == Booked(**INVALID, intent="WIN") and row["reason"].startswith("the server cannot start: GPU 0 holds")


def test_a_server_turn_past_its_cap_is_not_measured(tmp_path, monkeypatch):
    got, _, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(server=component.PhaseTimeout("server", 2700)))
    assert got == Booked(**INVALID, intent="WIN")


@pytest.mark.parametrize("bound", ["deadline", "handoff"])
def test_a_server_turn_a_host_s_bound_cuts_is_not_measured_and_holds_the_streak(tmp_path, monkeypatch, bound):
    fault = Turn(server=component.PhaseTimeout("server", 900, bound=bound))
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**HELD, intent="WIN") and (row["cause"], row["by"]) == (bound, "outside")


def test_a_server_the_agent_gives_up_on_is_the_change_s_revert(tmp_path, monkeypatch):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(server="SERVER_FAILED: OOM at load"))
    assert got == Booked(**REVERT, intent="WIN") and row["reason"] == "server failed: OOM at load"


def test_a_server_given_up_on_with_its_cards_held_is_not_measured(tmp_path, monkeypatch):
    fault = Turn(server="SERVER_FAILED: OOM at load", lease=["", "GPU 0 holds 40 GB"])
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**INVALID, intent="WIN") and row["reason"].startswith("server failed with its cards held")


def test_a_server_that_is_not_healthy_after_its_turn_is_the_change_s_revert(tmp_path, monkeypatch):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(healthy=False))
    assert got == Booked(**REVERT, intent="WIN") and row["reason"].startswith("server not healthy after agent startup")


def test_an_unhealthy_server_with_its_cards_held_is_not_measured(tmp_path, monkeypatch):
    fault = Turn(healthy=False, lease=["", "GPU 0 holds 40 GB"])
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**INVALID, intent="WIN") and row["reason"].startswith("server not healthy with its cards held")


def test_a_server_turn_whose_agent_never_ran_is_not_measured(tmp_path, monkeypatch):
    fault = Turn(server=claude_loop.AgentLaunchError("API Error: Couldn't connect"), healthy=False)
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**INVALID, intent="WIN") and "the server turn's agent did not run" in row["reason"]


def test_a_server_turn_that_raised_over_a_healthy_server_carries_on(tmp_path, monkeypatch):
    fault = Turn(server=RuntimeError("the CLI died after the launch"), **WIN)
    got, _, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked("KEEP", "KEEP", "WIN", x="x = 2")


# ── the bench ───────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("silent,want", BY_LIVENESS)
def test_a_bench_turn_past_its_cap_is_not_measured_unless_the_server_stopped_answering(
    tmp_path, monkeypatch, silent, want
):
    fault = Turn(bench=None, bench_out=component.PhaseTimeout("bench", 5400), silent=silent)
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**want) and (LOST in row["reason"]) == silent


@pytest.mark.parametrize("silent,want", [(False, dict(HELD, intent="WIN")), (True, dict(REVERT, intent="WIN"))])
def test_a_bench_turn_the_deadline_cuts_holds_the_streak_unless_the_server_stopped_answering(
    tmp_path, monkeypatch, silent, want
):
    fault = Turn(bench=None, bench_out=component.PhaseTimeout("bench", 900, by_deadline=True), silent=silent)
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**want) and (LOST in row["reason"]) == silent
    assert (row["cause"], row["by"]) == (("broke", "change") if silent else ("deadline", "outside"))


@pytest.mark.parametrize(
    "fault,says",
    [
        (Turn(bench=None, bench_out=RuntimeError("the CLI died")), "bench did not run (bench_output.json not found"),
        (Turn(bench=None, bench_out="BENCH_FAILED: the client crashed"), "bench did not run (the client crashed)"),
        (Turn(bench=None, bench_out="METRIC: 101"), "bench did not run (no bench_output.json at"),
        (Turn(bench={"other": 1.0}), "bench output missing metric key 'tput'"),
        (Turn(bench={"tput": "fast"}), "metric 'tput' is not numeric"),
        (Turn(bench={"tput": 0.0}), "metric 'tput'=0.0 — bench returned no traffic"),
        # R8: an error and no status is a bench that failed, whatever it also wrote (once booked as a gain of 31 %).
        (
            Turn(bench={"tput": 131.0, "error": "client crashed after 3 of 640"}),
            "bench did not run (client crashed after 3 of 640)",
        ),
        (Turn(bench=[{"tput": 131.0}]), "bench did not run (the bench's JSON is not an object (list))"),
    ],
)
def test_a_bench_that_measured_nothing_is_not_measured(tmp_path, monkeypatch, fault, says):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**INVALID, intent="WIN") and row["reason"].startswith(says), row["reason"]


@pytest.mark.parametrize("writes", [True, False])
def test_a_bench_turn_that_ends_early_over_a_live_bench_books_the_benchs_result(tmp_path, monkeypatch, writes):
    """The agent's wait ran out and it ended its turn while the detached bench still ran. The harness waits for the
    bench, then books what it wrote; one that ends without its output is the "not found" it always was."""
    import time

    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit="x = 2", bench=None, bench_out="my wait ended; the bench still runs")])
    it = session / "iter_1"
    pid_file, out = it / "bench.pid", it / "bench_output.json"
    import os
    from arbor.execute import turns

    benches, stops, wired = [], [], []
    inner = claude_loop._run_claude

    async def run_claude(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        if label == "bench":  # step 1's line, as the agent runs it: the bench outlives the turn
            work = f"echo '{{\"tput\": 110.0}}' > {out}" if writes else "true"
            tag = turns.new_tag("bench")
            benches.append(
                subprocess.Popen(
                    ["setsid", "bash", "-c", f"echo $$ > {pid_file}; sleep 0.5; {work}"],
                    env={**os.environ, turns.TURN_ENV: tag},
                )
            )
            for _ in range(200):
                if pid_file.exists() and pid_file.read_text().strip():
                    break
                time.sleep(0.02)
            wired.append((turns.BENCH_PID_FILE, turns.BENCH_PATTERN))
            # The turn's own sweep, as _run_claude ends every turn: by what the loop set, it leaves the bench.
            wired.append(turns.end_turn(tag, "bench", grace=2))
        return await inner(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", run_claude)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", run_claude)
    monkeypatch.setattr(claude_loop.ruling, "_run_claude", run_claude)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", run_claude)
    real_stop = claude_loop._stop_detached_bench

    def stop(iter_dir):
        stops.append((Path(iter_dir), out.exists(), claude_loop._detached_bench_pid(iter_dir)))
        return real_stop(iter_dir)

    monkeypatch.setattr(claude_loop.bench, "_stop_detached_bench", stop)
    monkeypatch.setattr(claude_loop.measure, "_stop_detached_bench", stop)
    try:
        assert run(cfg, 1) == 0
        assert len(benches) == 1 and stops == [(it, writes, None)], "one stop, after the wait, of a bench that ended"
        assert wired == [(pid_file, None), ([], [])], "the loop names the bench for its turn's sweep, which left it"
        assert turns.BENCH_PID_FILE is None, "for the bench turn alone"
        row = rows(session, 1)[-1]
        if writes:
            assert Booked.of(session, ws, 1) == Booked("KEEP", "KEEP", "WIN", x="x = 2"), row["reason"]
            assert state(session)["best_metric"] == 110.0
        else:
            assert Booked.of(session, ws, 1) == Booked(**INVALID, intent="WIN")
            assert row["reason"].startswith("bench did not run (bench_output.json not found"), row["reason"]
    finally:
        for p in benches:
            p.kill()
            p.wait()


def test_a_bench_that_measured_nothing_on_a_server_that_stopped_answering_is_the_change_s_revert(tmp_path, monkeypatch):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(bench=None, bench_out="METRIC: 101", silent=True))
    assert got == Booked(**REVERT, intent="WIN") and row["reason"].startswith(LOST)


def test_a_cold_cache_whose_restart_does_not_come_back_is_not_measured(tmp_path, monkeypatch):
    """No flush endpoint, and the same tree started again for a cold cache does not come back: the harness's, not the
    change's."""
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(restart="lost"))
    assert got == Booked(**INVALID, intent="WIN") and row["bench_cache"] == "lost"
    assert row["reason"].startswith("the server did not come back after a restart for a cold cache"), row["reason"]


def test_a_cold_cache_restart_that_comes_back_is_measured(tmp_path, monkeypatch):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(restart="back", **WIN))
    assert got.decision == "KEEP" and row["bench_cache"] == "restarted"
    got, row, _ = after_a_clean_serve(tmp_path / "flushed", monkeypatch, Turn(**WIN))
    assert got.decision == "KEEP" and row["bench_cache"] == "flushed"


def test_a_server_the_bench_did_not_measure_is_not_measured(tmp_path, monkeypatch):
    fault = Turn(after_bench="the bench turn restarted the server as another arm")
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**INVALID, intent="WIN") and row["reason"] == fault.after_bench


# ── correctness, and the gate's not-measured branches ───────────────────────────────────────────────────────────────


def test_a_correctness_check_cut_by_its_cap_is_not_measured(tmp_path, monkeypatch):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(correctness={"passed": False, "capped": 600}))
    assert got == Booked(**INVALID, intent="WIN")
    assert row["reason"] == "correctness phase timed out after 600 s (its cap)"


@pytest.mark.parametrize("bound,says", BOUNDS)
def test_a_correctness_check_a_host_s_bound_cuts_is_not_measured_and_holds_the_streak(
    tmp_path, monkeypatch, bound, says
):
    monkeypatch.setattr(component, "bound_name", lambda config, phase, **k: bound if phase == "correctness" else None)
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(correctness={"passed": False, "capped": 40}))
    assert got == Booked(**HELD, intent="WIN") and (row["cause"], row["by"]) == (bound, "outside")
    assert row["reason"] == f"correctness phase timed out after 40 s ({says})"


def test_a_correctness_phase_with_no_time_left_is_not_measured(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    cur = stub(monkeypatch, ws, session, [CLEAN, Turn()])
    real = component.phase_seconds
    monkeypatch.setattr(
        component,
        "phase_seconds",
        lambda config, phase: 0 if phase == "correctness" and cur["n"] == 2 else real(config, phase),
    )

    assert run(cfg, 2) == 0

    assert Booked.of(session, ws, 2) == Booked(**HELD, intent="WIN")
    assert rows(session, 2)[-1]["reason"].startswith("correctness phase not started")


def test_a_deadline_leaves_the_streak_where_it_was(tmp_path, monkeypatch):
    """It neither adds to it nor clears it: two unmeasured iterations around one the deadline cut are still two."""
    cfg, session, ws = world(tmp_path)
    cut = Turn(server=component.PhaseTimeout("server", 900, by_deadline=True))
    stub(monkeypatch, ws, session, [Turn(lease=["GPU 0 holds 40 GB"]), cut, Turn(lease=["GPU 0 holds 40 GB"])])

    assert run(cfg, 3) == 0

    assert [rows(session, n)[-1]["verdict"] for n in (1, 2, 3)] == ["NOT_MEASURED"] * 3
    assert state(session)["invalid_streak"] == 2 and not (session / "ABORTED.md").exists()


@pytest.mark.parametrize("silent,want", BY_LIVENESS)
def test_a_check_that_could_not_reach_the_model_is_not_measured_unless_the_server_stopped_answering(
    tmp_path, monkeypatch, silent, want
):
    fault = Turn(correctness={"passed": False, "error": "HTTP 000 from /v1/completions"}, silent=silent)
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**want) and "correctness" in row["reason"] and (LOST in row["reason"]) == silent


def test_a_check_that_could_not_judge_is_not_measured(tmp_path, monkeypatch):
    fault = Turn(correctness={"passed": False, "error": "correctness inconclusive: the script wrote no output"})
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**INVALID, intent="WIN") and row["reason"].startswith("correctness could not reach the model")


def test_wrong_answers_are_the_change_s_revert(tmp_path, monkeypatch):
    fault = Turn(correctness={"passed": False, "error": "expected 4, got 5"}, **WIN)
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**REVERT, intent="WIN") and row["reason"] == "correctness failed: expected 4, got 5"


def test_a_moved_validator_is_not_measured_and_ends_the_run_at_once(tmp_path, monkeypatch):
    """It stays moved, so every later iteration would fail the same way: the first one ends the run, the streak not
    counted, and ABORTED.md names the file with its pinned digest and the one it has now."""
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [CLEAN, Turn(moved=True, **WIN), Turn(edit="x = 3")])

    assert run(cfg, 9) == 0

    row = rows(session, 2)[-1]
    assert Booked.of(session, ws, 2) == Booked(**HELD, intent="WIN")
    assert row["reason"].startswith("validator integrity check failed")
    assert (row["cause"], row["by"]) == ("instrument_moved", "harness")
    assert rows(session, 3) == [], "no third iteration"
    aborted = (session / "ABORTED.md").read_text()
    [path] = sorted(state(session)["validator_digests"])[:1]
    assert "a pinned validator file changed, so no iteration can be measured" in aborted
    assert f"{path}: pinned {state(session)['validator_digests'][path][:12]}, now " in aborted
    assert "\nCause: instrument_moved (harness)\n" in aborted
    exit_ = json.loads((session / "exit.json").read_text())
    assert (exit_["reason"], exit_["cause"], exit_["by"]) == ("aborted", "instrument_moved", "harness")
    assert "Cause:" not in exit_["detail"] and exit_["detail"].startswith("a pinned validator file changed")


# ── judged ──────────────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_measured_gain_is_kept_and_a_measured_loss_reverted(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit="x = 2", **WIN), Turn(edit="x = 3")])

    assert run(cfg, 2) == 0

    assert Booked.of(session, ws, 1).decision == "KEEP" and rows(session, 1)[-1]["metric"] == 110.0
    assert Booked.of(session, ws, 2) == Booked(**REVERT, intent="WIN", x="x = 2"), "back to the kept tree"
    assert state(session)["best_metric"] == 110.0


def test_a_served_learn_with_no_finding_is_a_revert(tmp_path, monkeypatch):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(says="INTENT: LEARN", **WIN))
    assert got == Booked(**REVERT, intent="LEARN") and row["reason"] == NOTHING_LEARNED


def test_the_critic_can_revert_a_keep(tmp_path, monkeypatch):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(critic="DECISION: REVERT\nREASON: gamed", **WIN))
    assert got == Booked(**REVERT, intent="WIN") and row["reason"] == "critic override: gamed"
    assert row["critic"] == {"decision": "REVERT", "reason": "gamed"}, "the row's reason quotes it; this is its source"


@pytest.mark.parametrize(
    "critic,decision,reason,booked",
    [
        (
            "DECISION: UPHOLD\nREASON: the diff is the flag the claim names",
            "UPHOLD",
            "the diff is the flag the claim names",
            "KEEP",
        ),
        ("**DECISION: RECHECK**\nREASON: most of the window failed", "RECHECK", "most of the window failed", "INVALID"),
        ("It looks plausible to me.", "unavailable", "the critic gave no DECISION line", "INVALID"),
        (RuntimeError("Prompt is too long"), "unavailable", "Prompt is too long", "INVALID"),
    ],
)
def test_the_row_keeps_what_the_critic_decided_and_why(tmp_path, monkeypatch, critic, decision, reason, booked):
    """An uphold's reason was printed and lost, and an override's was only inside the row's ``reason``: nothing in
    the session said what had reviewed a KEEP, or what it had answered."""
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(critic=critic, **WIN))
    assert got.decision == booked and row["critic"] == {"decision": decision, "reason": reason}


def test_a_row_the_critic_was_not_asked_about_has_no_critic(tmp_path, monkeypatch):
    """The gate reverted it: there was nothing left for a critic to take away."""
    _, row, session = after_a_clean_serve(tmp_path, monkeypatch, Turn(bench={"tput": 90.0}, bench_out="METRIC: 90"))
    assert row["decision"] == "REVERT" and "critic" not in row
    assert "critic" not in rows(session, 1)[-1], "the clean serve before it was a measured REVERT too"


def test_a_long_reason_is_bounded_on_the_row(tmp_path, monkeypatch):
    from arbor.policy import claude_loop

    long = "x" * 5000
    _, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(critic=f"DECISION: UPHOLD\nREASON: {long}", **WIN))
    assert row["critic"]["decision"] == "UPHOLD" and len(row["critic"]["reason"]) == claude_loop.CRITIC_REASON_CHARS


def test_a_credential_in_the_critic_s_reason_is_not_on_the_row(tmp_path, monkeypatch):
    """The reason is the critic's free text, and the row is collected and shared. Every uphold now puts one there."""
    from arbor import checkpoints

    key = "sk-ant-" + "a1B2c3D4" * 5
    assert checkpoints.redact(key) != key, "the redaction knows this shape"
    _, row, _ = after_a_clean_serve(
        tmp_path,
        monkeypatch,
        Turn(critic=f"DECISION: UPHOLD\nREASON: the server ran with the key {key} as the claim says", **WIN),
    )
    assert row["critic"]["decision"] == "UPHOLD" and key not in row["critic"]["reason"]
    assert row["critic"]["reason"].startswith("the server ran with ")


@pytest.mark.parametrize("key", ["hf_" + "aB3dE6gH9j" * 4, "ghp_" + "aB3dE6gH9j" * 4, "sk-ant-" + "a1B2c3D4" * 5])
def test_a_credential_that_crosses_the_reason_s_cut_is_not_left_in_part(key):
    """The reason was cut to its bound and then cleaned: a credential across the cut was too short for its pattern
    by then, and up to 29 of its characters stayed on the row. It is cleaned whole, and cut after."""
    from types import SimpleNamespace
    from arbor import checkpoints
    from arbor.policy import claude_loop

    assert checkpoints.redact(key) != key, "the redaction knows this shape"
    bound = claude_loop.CRITIC_REASON_CHARS
    for before in range(bound - len(key) - 4, bound + 2):  # the credential ends at, across and past the cut
        state = SimpleNamespace(iteration_notes={})
        claude_loop._note_critic(state, "UPHOLD", "p" * before + " " + key)
        kept = state.iteration_notes["critic"]["reason"]
        assert len(kept) <= bound and key[:8] not in kept, (before, kept[-40:])


def test_a_critic_that_raised_with_no_message_is_named_by_its_error(tmp_path, monkeypatch):
    """``unavailable`` says in its reason why the critic could not be run: an exception with no text left it empty."""
    from types import SimpleNamespace
    from arbor.policy import claude_loop

    state = SimpleNamespace(iteration_notes={})
    claude_loop._note_critic(state, claude_loop.CRITIC_UNAVAILABLE, TimeoutError())
    assert state.iteration_notes["critic"] == {"decision": "unavailable", "reason": "TimeoutError"}
    claude_loop._note_critic(state, claude_loop.CRITIC_UNAVAILABLE, RuntimeError("the gateway refused"))
    assert state.iteration_notes["critic"]["reason"] == "the gateway refused"


def test_a_reason_that_cannot_be_cleaned_is_not_kept_and_one_raw_line_says_where(monkeypatch, capfd):
    """When the cleaning itself fails, neither the reason nor the failure's own words are kept or said: the row holds
    a fixed text, and one unbuffered line on standard error says where the cleaning failed."""
    from types import SimpleNamespace
    from arbor import checkpoints
    from arbor.policy import claude_loop

    def broken(_text):
        raise RuntimeError("the pattern met secret-words")

    monkeypatch.setattr(checkpoints, "redact", broken)
    state = SimpleNamespace(iteration_notes={})
    claude_loop._note_critic(state, "UPHOLD", "a reason with words")

    assert state.iteration_notes["critic"]["reason"] == (
        "(the critic's reason could not be cleaned of credentials, and is not kept)"
    )
    out, err = capfd.readouterr()
    said = [line for line in err.splitlines() if "could not be cleaned" in line]
    assert out == "" and len(said) == 1 and " (at " in said[0], (out, err)
    assert "secret-words" not in err and "a reason with words" not in err


def test_an_agent_turn_that_fails_is_recorded_only_through_the_redaction(tmp_path, monkeypatch, caplog):
    """The proposing turn runs the agent's client, which is given a credential: the traceback of its failure reaches
    a log only through the engine's redaction, and never as it is."""
    import logging
    from arbor import checkpoints

    shaped = "api_key=" + "k" * 32
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit=None, agent=RuntimeError("the gateway refused " + shaped))])

    with caplog.at_level(logging.DEBUG, logger="arbor.policy.claude_loop"):
        assert run(cfg, 1) == 0

    records = [
        r
        for r in caplog.records
        if r.name == "arbor.policy.claude_loop" and "the agent's turn failed" in r.getMessage()
    ]
    assert len(records) == 1, [r.getMessage()[:80] for r in caplog.records]
    said = records[0].getMessage()
    assert "RuntimeError" in said and checkpoints.REDACTED in said and shaped not in said
    assert records[0].exc_info is None, "never the traceback as it is"


def test_a_finding_s_critic_with_a_reason_and_no_decision_says_there_was_none(tmp_path, monkeypatch):
    """A finding stands without its critic. Its row said `unavailable` with whatever REASON line the answer held."""
    probe = Turn(
        edit="notes",
        path="arbor/eval/notes.md",
        says=f"{FINDING}\nINTENT: LEARN",
        bench=None,
        critic="REASON: it reads fine to me",
    )
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, probe)
    assert (got.decision, got.verdict, got.intent) == ("PROBE", "KEEP", "LEARN")
    assert row["critic"] == {"decision": "unavailable", "reason": "the critic gave no DECISION line"}


@pytest.mark.parametrize(
    "critic,cause,by,want",
    [
        (RuntimeError("Prompt is too long"), "agent_failed", "agent", INVALID),
        ("It looks plausible to me.", "agent_failed", "agent", INVALID),  # an answer with no verdict in it
        (component.PhaseTimeout("critic", 1200), "agent_turn_cap", "agent", INVALID),
        (component.PhaseTimeout("critic", 0, by_deadline=True), "deadline", "outside", HELD),
        (component.PhaseTimeout("critic", 0, bound="handoff"), "handoff", "outside", HELD),
    ],
)
def test_a_keep_its_critic_could_not_review_does_not_land(tmp_path, monkeypatch, critic, cause, by, want):
    """The critic is what reads a KEEP's diff against its claim. Standalone, nothing gates the KEEP again, so one
    whose critic did not run was kept unreviewed. It is not measured yet: the change leaves the tree and waits for
    the revisit, which reviews it again."""
    got, row, session = after_a_clean_serve(tmp_path, monkeypatch, Turn(critic=critic, **WIN))
    assert got == Booked(**want, intent="WIN") and (row["cause"], row["by"]) == (cause, by)
    assert "the critic could not review this KEEP" in row["reason"] and "does not land unreviewed" in row["reason"]
    [entry] = _queue(session)
    assert (entry["iteration"], entry["change"], entry["revisit"]) == (2, "x = 2", None)


def test_under_a_host_a_keep_needs_its_critic_too_unless_the_host_says_it_is_advisory(tmp_path, monkeypatch):
    """A host decides: by default a KEEP its critic could not review does not land there either. One that gates every
    KEEP again says ``"critic": "advisory"``, and the gate's verdict stands."""
    got, row, session = after_a_clean_serve(
        tmp_path, monkeypatch, Turn(critic=RuntimeError("no model"), **WIN), component_mode=True
    )
    assert got == Booked(**INVALID, intent="WIN") and (row["cause"], row["by"]) == ("agent_failed", "agent")
    assert [e["iteration"] for e in _queue(session)] == [2]

    cfg, session, ws = world(tmp_path / "b", component_mode=True)
    doc = json.loads(cfg.read_text())
    doc["component"]["critic"] = "advisory"
    cfg.write_text(json.dumps(doc))
    stub(monkeypatch, ws, session, [CLEAN, Turn(critic=RuntimeError("no model"), **WIN)])
    assert run(cfg, 2) == 0
    assert Booked.of(session, ws, 2) == Booked("KEEP", "KEEP", "WIN", x="x = 2")
    # The KEEP stands, and its row says no critic reviewed it, and why.
    assert rows(session, 2)[-1]["critic"] == {"decision": "unavailable", "reason": "no model"}

    doc["component"]["critic"] = "optional"
    assert "component.critic is 'optional', not one of required, advisory" in component.config_errors(doc)


def test_a_finding_stands_when_its_critic_fails(tmp_path, monkeypatch):
    """A finding keeps nothing the server runs."""
    probe = Turn(
        edit="notes",
        path="arbor/eval/notes.md",
        says=f"{FINDING}\nINTENT: LEARN",
        bench=None,
        critic=RuntimeError("no model"),
    )
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, probe)
    assert (got.decision, got.verdict, got.intent) == ("PROBE", "KEEP", "LEARN")


def test_a_run_the_critic_finds_broken_is_not_measured(tmp_path, monkeypatch):
    fault = Turn(critic="**DECISION: RECHECK**\nREASON: 41% of the measured window failed", **WIN)
    got, row, session = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert got == Booked(**INVALID, intent="WIN"), "not the change's REVERT, and not a KEEP: its tree is not kept"
    assert row["reason"] == "critic: the measurement cannot be trusted: 41% of the measured window failed"
    assert (row["cause"], row["by"]) == ("measurement_broken", "harness")
    assert state(session)["best_metric"] == 100.0, "the number is not booked"


def test_the_critic_s_prompt_is_bounded_whatever_the_iteration_wrote(tmp_path):
    """A prompt the model cannot take fails the critic's turn. Each block of evidence has a bound, and says where
    the whole of it is."""
    from arbor.state import CampaignState

    diff = "\n".join(f"+line {n} of a generated table" for n in range(200_000))  # about five megabytes
    bench = {"tput": 110.0, "requests": [{"id": n, "latency_ms": 12.5} for n in range(60_000)]}
    answer = {"passed": True, "response": "4 " * 50_000}
    prompt = claude_loop._build_critic_prompt(
        CampaignState(),
        7,
        claude_loop._Shown(diff, bench, answer, out_of_tree_block="x" * 500_000, arm_block="y" * 500_000),
        claude_loop._Gated(True, "ok"),
        claude_loop._CriticForm(paths={"iteration": tmp_path / "iter_7", "session": tmp_path}),
    )
    assert len(prompt) < sum(claude_loop.CRITIC_BOUNDS.values()) + 30_000 < 250_000
    assert "+line 0 of a generated table" in prompt and "+line 199999 of a generated table" in prompt, "head and tail"
    assert f"the whole is `{tmp_path / 'iter_7'}/patch.diff`, or `git show` in the workspace" in prompt
    assert f"the whole is `{tmp_path / 'iter_7'}/bench_output.json`" in prompt and '"tput": 110.0' in prompt
    small = claude_loop._build_critic_prompt(
        CampaignState(),
        7,
        claude_loop._Shown("+x = 2", {"tput": 110.0}, {"passed": True}),
        claude_loop._Gated(True, "ok"),
    )
    assert "left out here" not in small and "+x = 2" in small and '"tput": 110.0' in small


def test_the_critic_is_told_a_broken_run_is_not_the_change_s_fault():
    from arbor.state import CampaignState

    prompt = claude_loop._build_critic_prompt(
        CampaignState(), 9, claude_loop._Shown("diff", {}, {"passed": True}), claude_loop._Gated(True, "ok")
    )
    assert "DECISION: UPHOLD|REVERT|RECHECK" in prompt and "Now decide: UPHOLD, REVERT or RECHECK." in prompt
    assert "A metric from a broken run is a RECHECK, not a REVERT" in " ".join(prompt.split())


@pytest.mark.parametrize(
    "unserved,cause,by,want",
    [
        (
            (oc.NODE_BUSY, "the tree could not be served with its switches on, its cards held: GPU 0 holds 40 GB"),
            "node_busy",
            "environment",
            INVALID,
        ),
        (
            (oc.DEADLINE, "the deadline cut the wait for the tree served with its switches on"),
            "deadline",
            "outside",
            HELD,
        ),
        (
            (oc.HANDOFF, "the hand-off time cut the wait for the tree served with its switches on"),
            "handoff",
            "outside",
            HELD,
        ),
    ],
)
def test_switches_that_could_not_be_served_for_no_fault_of_the_change_are_not_measured(
    tmp_path, monkeypatch, unserved, cause, by, want
):
    got, row, session = after_a_clean_serve(tmp_path, monkeypatch, Turn(unserved=unserved, **WIN))
    assert got == Booked(**want, intent="WIN") and row["reason"] == f"S4: {unserved[1]}"
    assert (row["cause"], row["by"]) == (cause, by) and state(session)["best_metric"] == 100.0


@pytest.mark.parametrize(
    "held,cut,want",
    [
        (
            "GPU 0 holds 40 GB",
            None,
            (
                "",
                (oc.NODE_BUSY, "the tree could not be served with its switches on, its cards held: GPU 0 holds 40 GB"),
            ),
        ),
        ("", "deadline", ("", (oc.DEADLINE, "the deadline cut the wait for the tree served with its switches on"))),
        ("", "handoff", ("", (oc.HANDOFF, "the hand-off time cut the wait for the tree served with its switches on"))),
        ("", None, ("the tree does not serve with HL_X=1: the server did not come up", None)),
    ],
)
def test_s4_reads_the_cards_and_the_deadline_before_it_blames_the_change(tmp_path, monkeypatch, held, cut, want):
    """The switch check itself: its serve did not come up. Cards another process holds, or a wait the deadline cut,
    are why; only without either is it the change's refusal."""
    from arbor.measure import switches
    from arbor.state import CampaignState

    did_not_serve = {
        "switches": {"HL_X": "1"},
        "verdict": "fail",
        "served": False,
        "reasons": ["the tree does not serve with HL_X=1: the server did not come up"],
    }
    monkeypatch.setattr(switches, "existed_in", lambda *a, **k: set())
    monkeypatch.setattr(switches, "landed", lambda *a, **k: ({"HL_X": "1"}, []))
    monkeypatch.setattr(switches, "default_on", lambda *a, **k: [])
    monkeypatch.setattr(switches, "check", lambda *a, **k: dict(did_not_serve, reasons=list(did_not_serve["reasons"])))
    monkeypatch.setattr(claude_loop.restarts, "_lease_held_after_stop", lambda config, container, gpu_ids: held)
    monkeypatch.setattr(claude_loop.server, "_own_server_processes", lambda config, container: [])  # as in stub()
    monkeypatch.setattr(component, "bound_name", lambda config, phase, **k: cut)
    state_ = CampaignState()
    iter_dir = tmp_path / "iter_4"
    iter_dir.mkdir()

    got = claude_loop._check_switches(
        claude_loop._Pass(state_, {"gpu_ids": "0,1"}, HOST, tmp_path, 4),
        claude_loop._Work(str(tmp_path), iter_dir, "SWITCH: HL_X"),
        "diff",
        ({}, {}),
    )

    assert got == want
    assert state_.iteration_notes["switches"]["verdict"] == ("fail" if want[0] else "not_run")
    assert not (tmp_path / "switches.json").exists(), "nothing is remembered as checked"


def test_switches_a_keep_may_not_land_are_the_change_s_revert(tmp_path, monkeypatch):
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(switches="HL_X lands on", **WIN))
    assert got == Booked(**REVERT, intent="WIN") and row["reason"] == "S4: HL_X lands on"


def test_a_short_prompt_defect_at_a_keep_is_the_change_s_revert_under_a_host(tmp_path, monkeypatch):
    fault = Turn(short={"verdict": "defect", "reason": "9 of 64 differ"}, **WIN)
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault, component_mode=True)
    assert got == Booked(**REVERT, intent="WIN") and row["reason"] == "short prompts: 9 of 64 differ"


# ── the node, and the control ───────────────────────────────────────────────────────────────────────────────────────

OOM = "SERVER_FAILED: OOM at load"
CONTROL_PASSED = "the kept tree served on this node when asked again (the control), so the change is what failed"
CONTROL_FAILED = "the kept tree did not serve on this node either (the control), so the node is what failed"


def _queue(session: Path) -> list[dict]:
    path = session / "invalids.json"
    return json.loads(path.read_text()) if path.exists() else []


def _subject(ws: Path, sha: str) -> str:
    return _git(ws, "log", "-1", "--format=%s", sha).strip()


def test_a_first_failure_after_a_clean_serve_is_the_change_s_with_no_control(tmp_path, monkeypatch):
    got, row, session = after_a_clean_serve(tmp_path, monkeypatch, Turn(server=OOM, healthy=False))
    assert got == Booked(**REVERT, intent="WIN") and "control" not in row
    assert state(session)["node"]["clean_gap"] == 1 and state(session)["node"]["clean_at"] == 1


def test_a_second_serving_failure_in_a_row_asks_the_node_and_a_node_that_serves_blames_the_change(
    tmp_path, monkeypatch
):
    cfg, session, ws = world(tmp_path)
    stub(
        monkeypatch,
        ws,
        session,
        [CLEAN, Turn(server=OOM, healthy=False), Turn(edit="x = 3", server=OOM, healthy=False), CLEAN],
    )

    assert run(cfg, 4) == 0

    assert [Booked.of(session, ws, n).decision for n in (2, 3, 4)] == ["REVERT"] * 3
    second, third = rows(session, 2)[-1], rows(session, 3)[-1]
    assert "control" not in second, "the node had just served: the change is what differs"
    assert third["control"]["result"] == "pass" and third["control"]["restored"]
    assert CONTROL_PASSED in third["reason"] and (third["cause"], third["by"]) == ("broke", "change")
    assert (ws / "serve.py").read_text() == "x = 1\n", "the control put the kept tree back, and nothing undid that"
    assert (session / "iter_3" / "control" / "server.log").exists()
    assert _queue(session) == [], "a REVERT is final: its note for the revisit, made before the control, is gone"
    assert state(session)["node"]["clean_gap"] == 0 and state(session)["node"]["clean_at"] == 4


def test_a_node_whose_kept_tree_fails_too_is_what_failed_and_the_earlier_revert_is_revisited(tmp_path, monkeypatch):
    """The device died: the first candidate after it was reverted as broken, the second asks the node, and the kept
    tree does not serve either. The second is NOT MEASURED, by the environment, and the first goes back to the
    revisit queue: it may have been the node's."""
    cfg, session, ws = world(tmp_path)
    dead = "SERVER_FAILED: HIP error: invalid device ordinal"
    stub(
        monkeypatch,
        ws,
        session,
        [CLEAN, Turn(server=dead, healthy=False), Turn(edit="x = 3", server=dead, healthy=False, node=False)],
    )

    assert run(cfg, 3) == 0

    assert rows(session, 2)[-1]["verdict"] == "REVERT", "booked as the change's, before the node was asked"
    assert Booked.of(session, ws, 3) == Booked(**INVALID, intent="WIN")
    row = rows(session, 3)[-1]
    assert (row["cause"], row["by"]) == ("environment", "environment") and row["control"]["result"] == "fail"
    assert CONTROL_FAILED in row["reason"] and row["alarm"] == [2]
    queue = {e["iteration"]: e for e in _queue(session)}
    assert sorted(queue) == [2, 3]
    assert _subject(ws, queue[3]["workspace"]).startswith("iter-3:"), "noted before the control restored the tree"
    assert _subject(ws, queue[2]["workspace"]).startswith("iter-2:") and queue[2]["reverted"]
    assert "the kept tree then failed on the same node" in queue[2]["reason"]
    assert queue[3]["reason"] == row["reason"], "the note carries the row's reason, not the control's placeholder"


def test_a_node_s_first_serve_that_fails_asks_the_node(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(server=OOM, healthy=False)])
    assert run(cfg, 1) == 0
    row = rows(session, 1)[-1]
    assert Booked.of(session, ws, 1) == Booked(**REVERT, intent="WIN") and row["control"]["result"] == "pass"

    cfg, session, ws = world(tmp_path / "b")
    stub(monkeypatch, ws, session, [Turn(server=OOM, healthy=False, node=False)])
    assert run(cfg, 1) == 0
    row = rows(session, 1)[-1]
    assert Booked.of(session, ws, 1) == Booked(**INVALID, intent="WIN")
    assert (row["cause"], row["by"]) == ("environment", "environment")


def test_three_changes_that_hang_the_server_are_each_the_change_s_and_the_run_goes_on(tmp_path, monkeypatch):
    """A fault under load: the control also runs the correctness check on the kept tree, and asks it again after."""
    cfg, session, ws = world(tmp_path)
    hang = [
        Turn(edit=f"x = {k}", bench=None, silent=True, bench_out=component.PhaseTimeout("bench", 5400))
        for k in (3, 4, 5)
    ]
    stub(monkeypatch, ws, session, [CLEAN, *hang, CLEAN])

    assert run(cfg, 5) == 0

    assert [Booked.of(session, ws, n).decision for n in (2, 3, 4, 5)] == ["REVERT"] * 4
    assert not (session / "ABORTED.md").exists() and state(session)["invalid_streak"] == 0
    assert ["control" in rows(session, n)[-1] for n in (2, 3, 4)] == [False, True, True], "from the second on"
    third = rows(session, 3)[-1]
    assert third["control"]["detail"].endswith("answered before and after the correctness check")
    assert LOST in third["reason"] and CONTROL_PASSED in third["reason"]
    assert (ws / "serve.py").read_text() == "x = 1\n"


@pytest.mark.parametrize(
    "node,want,cause",
    [(True, dict(REVERT, intent="WIN"), "broke"), (False, dict(INVALID, intent="WIN"), "environment")],
)
def test_a_check_that_found_the_server_gone_asks_the_node_at_the_second_failure(
    tmp_path, monkeypatch, node, want, cause
):
    """Through the gate: correctness could not reach the model and the server no longer answers."""
    cfg, session, ws = world(tmp_path)
    stub(
        monkeypatch,
        ws,
        session,
        [CLEAN, Turn(correctness=HANG, silent=True), Turn(edit="x = 3", correctness=HANG, silent=True, node=node)],
    )

    assert run(cfg, 3) == 0

    row = rows(session, 3)[-1]
    assert Booked.of(session, ws, 3) == Booked(**want) and row["cause"] == cause
    assert row["control"]["result"] == ("pass" if node else "fail")
    assert (CONTROL_PASSED if node else CONTROL_FAILED) in row["reason"] and row["reason"].count("(the control)") == 1
    assert (ws / "serve.py").read_text() == "x = 1\n"


def test_a_kept_tree_that_shows_the_failure_itself_is_an_unstable_base_and_costs_no_second_control(
    tmp_path, monkeypatch
):
    """Three hangs with the same watchdog line. The first is the change's (the node had just served). The second
    asks the node, and the kept tree hangs too. The third's log shows the line the kept tree's own serve showed:
    the base is unstable, and no control is spent."""
    cfg, session, ws = world(tmp_path)
    hang = [
        Turn(edit=f"x = {k}", bench=None, silent=True, node=k == 3, bench_out=component.PhaseTimeout("bench", 5400))
        for k in (3, 4, 5)
    ]
    stub(monkeypatch, ws, session, [CLEAN, *hang])
    watchdog = "[rank1]: Watchdog caught collective operation timeout: WorkNCCL(SeqNum=4)"
    monkeypatch.setattr(claude_loop.control, "_server_log_tail", lambda *a, **k: f"INFO step\n{watchdog}\n")
    monkeypatch.setattr(claude_loop.ruling, "_server_log_tail", lambda *a, **k: f"INFO step\n{watchdog}\n")
    controls: list = []
    real = claude_loop.control._control  # the stub's, where the reader looks it up: the entry holds the real one
    monkeypatch.setattr(claude_loop.control, "_control", lambda *a, **k: controls.append(1) or real(*a, **k))

    assert run(cfg, 4) == 0

    second, third, fourth = (rows(session, n)[-1] for n in (2, 3, 4))
    assert (second["verdict"], second["cause"]) == ("REVERT", "broke")
    assert (third["verdict"], third["cause"], third["control"]["result"]) == ("NOT_MEASURED", "environment", "fail")
    assert (fourth["verdict"], fourth["cause"], fourth["by"]) == ("NOT_MEASURED", "base_unstable", "environment")
    assert fourth["base_unstable"] == f"iter-3: {watchdog}" and "control" not in fourth and len(controls) == 1
    assert "the kept tree shows this failure too" in fourth["reason"] and "FIX-STABILITY" in fourth["reason"]
    assert LOST not in third["reason"] and LOST not in fourth["reason"], "nothing is blamed on these changes"
    assert sorted(e["iteration"] for e in _queue(session)) == [2, 3, 4]


STUCK = ["3758 /opt/python/bin/vllm serve /m", "4221 VLLM::EngineCore"]


def test_a_server_of_arbor_s_that_does_not_stop_ends_the_run_for_a_person(tmp_path, monkeypatch):
    """Arbor stops a server with SIGTERM and never kills it harder. A hung server that does not act on it keeps its
    cards. That is not another process, and no reason to blame the node: nothing more can be served, so the run ends
    at once and says what a person has to clear. Cleared, the same command goes on."""
    cfg, session, ws = world(tmp_path)
    hung = Turn(
        edit="x = 3",
        bench=None,
        silent=True,
        bench_out=component.PhaseTimeout("bench", 5400),
        lease=["", "GPU 0 holds 276 GB"],
    )  # free before its start; held after the control's stop
    stub(monkeypatch, ws, session, [CLEAN, Turn(server=OOM, healthy=False), hung, Turn(edit="x = 4"), CLEAN])
    running = {"now": list(STUCK), "held": "GPU 0 holds 276 GB"}
    monkeypatch.setattr(claude_loop.server, "_own_server_processes", lambda config, container: list(running["now"]))

    assert run(cfg, 9) == 0

    row = rows(session, 3)[-1]
    assert (row["verdict"], row["cause"], row["by"]) == ("NOT_MEASURED", "server_stuck", "undetermined")
    assert (row["control"]["result"], row["control"]["stuck"], row["control"]["restored"]) == (
        "unavailable",
        True,
        False,
    )
    assert "alarm" not in row and "another process" not in row["reason"]
    assert rows(session, 4) == [] and state(session)["invalid_streak"] == 0, "the run ended here, its streak held"
    aborted = (session / "ABORTED.md").read_text()
    assert claude_loop.STUCK_MARK in aborted and "(GPU 0 holds 276 GB)" in aborted
    assert "Arbor never sends SIGKILL" in aborted and "4221 VLLM::EngineCore" in aborted
    exit_ = json.loads((session / "exit.json").read_text())
    assert (exit_["reason"], exit_["cause"], exit_["by"]) == ("aborted", "server_stuck", "undetermined")
    assert "another_node" not in exit_
    queue = {e["iteration"]: e for e in _queue(session)}
    assert sorted(queue) == [3] and _subject(ws, queue[3]["workspace"]).startswith("iter-3:")
    assert (ws / "serve.py").read_text() == "x = 1\n", "the pass put the kept tree back"

    # Started again while the server still runs, or while the cards are still held: the same stop, nothing run.
    monkeypatch.setattr(claude_loop, "_lease_held", lambda config, container, gpu_ids: running["held"])
    assert run(cfg, 9) == 0
    assert rows(session, 4) == [] and (session / "ABORTED.md").exists()
    running["now"] = []
    assert run(cfg, 9) == 0
    assert rows(session, 4) == [] and (session / "ABORTED.md").exists(), "no server runs, and the cards are held"

    # A person has cleared it: the same command sets the stop aside and goes on.
    running["held"] = ""
    assert run(cfg, 4) == 0
    assert not (session / "ABORTED.md").exists() and len(list(session.glob("ABORTED-server-*.md"))) == 1
    assert rows(session, 4)[-1]["decision"] == "REVERT", "x = 4: served and measured"


def test_cards_held_by_arbor_s_own_server_at_a_start_are_not_another_process(tmp_path, monkeypatch):
    """At the iteration's own start: the server before it did not stop. Another process's cards are ``node_busy`` and
    the run goes on; Arbor's own server ends it."""
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [CLEAN, Turn(lease=["GPU 0 holds 276 GB"]), CLEAN])
    monkeypatch.setattr(claude_loop.server, "_own_server_processes", lambda config, container: list(STUCK))

    assert run(cfg, 9) == 0

    row = rows(session, 2)[-1]
    assert (row["verdict"], row["cause"], row["by"]) == ("NOT_MEASURED", "server_stuck", "undetermined")
    assert rows(session, 3) == [] and claude_loop.STUCK_MARK in (session / "ABORTED.md").read_text()
    assert "control" not in row, "no control was needed to know it"


def test_the_harness_knows_its_own_server_by_the_frameworks_stop_patterns(monkeypatch):
    from arbor.execute import workspace

    asked: list = []

    def run_in(container, argv, **kw):
        asked.append(argv)
        engine = argv[-1] == "[V]LLM::"
        return type(
            "R", (), {"returncode": 0 if engine else 1, "stdout": "4221 VLLM::EngineCore\n" if engine else ""}
        )()

    monkeypatch.setattr(workspace, "run_in", run_in)
    assert claude_loop._own_server_processes({}, "c") == ["4221 VLLM::EngineCore"] and claude_loop._own_server_runs(
        {}, "c"
    )
    assert [a[:2] for a in asked] == [["pgrep", "-af"]] * len(asked) and ["pgrep", "-af", "[v]llm serve"] in asked
    assert claude_loop._stuck({}, "c", "GPU 0 holds 276 GB").startswith(
        "a server Arbor started did not stop on SIGTERM and still holds its cards (GPU 0 holds 276 GB). Arbor never"
    )
    monkeypatch.setattr(
        workspace, "run_in", lambda container, argv, **kw: type("R", (), {"returncode": 1, "stdout": ""})()
    )
    assert claude_loop._own_server_runs({}, "c") is False and claude_loop._stuck({}, "c", "GPU 0 holds 1 GB") is None


@pytest.mark.skipif(not sys.platform.startswith("linux") or shutil.which("pgrep") is None, reason="pgrep and /proc")
def test_another_run_looking_for_its_server_is_not_this_run_s_server(monkeypatch):
    """Two standalone runs on one machine (``@host``) look for their own servers at the same moment. The other run's
    ``pgrep`` is a process whose command line holds the same pattern; read as a server of Arbor's that did not stop,
    it ended a healthy run ``server_stuck``. Here each look meets such a process, and none of them is found.

    The look is the real ``pgrep`` over the whole machine, which may run servers of its own: another test's stand-in
    server, in a parallel worker or another suite at the same time, or a real one. Those are servers, and are found;
    only this test's processes are judged."""
    from arbor.execute import workspace

    real, decoys = workspace.run_in, []

    def run_in(container, argv, **kw):
        if argv[:2] == ["pgrep", "-af"]:  # the other run's look, with the same words, running meanwhile
            decoys.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", *argv]))
            time.sleep(0.2)
        return real(container, argv, **kw)

    monkeypatch.setattr(workspace, "run_in", run_in)
    try:
        found = claude_loop._own_server_processes({}, HOST)
        mine = {str(d.pid) for d in decoys}
        assert [line for line in found if line.split(" ", 1)[0] in mine] == []
    finally:
        for d in decoys:
            d.terminate()
            d.wait(timeout=10)
    assert decoys, "each pattern was looked for"


def test_a_node_that_no_longer_serves_ends_the_run_and_says_so(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    dead = [Turn(edit=f"x = {k}", server=OOM, healthy=False, node=False) for k in (2, 3, 4)]
    stub(monkeypatch, ws, session, [*dead, CLEAN])

    assert run(cfg, 9) == 0

    assert [Booked.of(session, ws, n).decision for n in (1, 2, 3, 4)] == ["INVALID"] * 3 + ["(no row)"]
    exit_ = json.loads((session / "exit.json").read_text())
    assert (exit_["reason"], exit_["cause"], exit_["by"]) == ("aborted", "environment", "environment")
    assert exit_["another_node"] is True and exit_["resumable"] is False and exit_["outcome"] == "broken"
    assert exit_["clearable"] is True, "on this node, once it is put right, a `clear` goes on too"
    from arbor import interface

    assert interface.check_record("exit", exit_) == []
    aborted = (session / "ABORTED.md").read_text()
    assert "\nCause: environment (environment)\nNode: " in aborted and "Node:" not in exit_["detail"]

    # The same command on the same node ends the same way, and nothing more runs.
    assert run(cfg, 9) == 0
    assert Booked.of(session, ws, 4).decision == "(no row)" and (session / "ABORTED.md").exists()
    assert json.loads((session / "exit.json").read_text())["another_node"] is True

    # On another node the stop is set aside, the streak starts again, and the next iteration is measured.
    from arbor.execute import trees

    monkeypatch.setattr(trees, "node_id", lambda container: "another-host/@host")
    assert run(cfg, 4) == 0
    assert not (session / "ABORTED.md").exists() and len(list(session.glob("ABORTED-node-*.md"))) == 1
    assert Booked.of(session, ws, 4) == Booked(**REVERT, intent="WIN"), "CLEAN: served and measured on the new node"
    assert state(session)["node"]["container"] == "another-host/@host" and state(session)["node"]["clean_ever"]
    assert "another_node" not in json.loads((session / "exit.json").read_text())


def test_only_a_stop_that_is_the_node_s_says_another_node_may_serve(tmp_path, monkeypatch):
    """A harness that is broken is broken everywhere: no ``another_node``, and a start elsewhere ends the same way. So
    does a stop that names no node (one written before the line, or by a person)."""
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit=None, agent=RuntimeError("the CLI died"))] * 3 + [CLEAN])
    assert run(cfg, 9) == 0
    exit_ = json.loads((session / "exit.json").read_text())
    assert (exit_["reason"], exit_["cause"]) == ("aborted", "agent_failed") and "another_node" not in exit_
    from arbor.execute import trees

    monkeypatch.setattr(trees, "node_id", lambda container: "another-host/@host")
    assert run(cfg, 9) == 0
    assert (session / "ABORTED.md").exists() and rows(session, 4) == []

    text = (session / "ABORTED.md").read_text().replace("agent_failed (agent)", "environment (environment)")
    (session / "ABORTED.md").write_text("\n".join(l for l in text.splitlines() if not l.startswith("Node: ")) + "\n")
    assert component.another_node_may_serve(session) and component.aborted_node(session) is None
    assert component.clear_other_node(session, "another-host/@host") is None, "it does not say where it stopped"
    assert run(cfg, 9) == 0
    assert (session / "ABORTED.md").exists() and rows(session, 4) == []


def test_with_the_control_off_a_failure_the_node_cannot_explain_is_undetermined(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    config = json.loads(cfg.read_text())
    config["policy"] = {"control": "off"}
    cfg.write_text(json.dumps(config))
    stub(
        monkeypatch,
        ws,
        session,
        [Turn(server=OOM, healthy=False), CLEAN, Turn(edit="x = 3", server=OOM, healthy=False)],
    )

    assert run(cfg, 3) == 0

    first = rows(session, 1)[-1]
    assert (first["decision"], first["verdict"], first["intent"]) == ("INVALID", "NOT_MEASURED", "WIN")
    assert (first["cause"], first["by"]) == ("undetermined", "undetermined")
    assert first["control"] == {
        "result": "unavailable",
        "detail": "the policy's `control` is off",
        "seconds": 0.0,
        "restored": False,
    }
    assert "no control could be run" in first["reason"]
    assert Booked.of(session, ws, 3) == Booked(**REVERT, intent="WIN"), "after a clean serve it is the change's"
    assert "control" not in rows(session, 3)[-1] and (ws / "serve.py").read_text() == "x = 1\n"


def test_another_container_is_another_node():
    from arbor.state import CampaignState

    st = CampaignState()
    st.node_at("a", 1)
    st.node_note(clean=True)
    st.node_note(fault=True)
    assert st.node_evidence() == {"clean_ever": True, "clean_gap": 1}
    for _ in range(5):
        st.node_note(fault=True)
    assert st.node_evidence() == {"clean_ever": True, "clean_gap": 3}, "past three says no more than three"
    st.node_at("a", 9)
    assert st.node_evidence()["clean_ever"], "the same node"
    st.node_at("b", 10)
    assert st.node_evidence() == {"clean_ever": False, "clean_gap": 0} and st.node["since"] == 10


# ── a reading close under the bar ──────────────────────────────────────────────────────────────────────────────────────

NEAR = dict(bench={"tput": 100.4}, bench_out="METRIC: 100.4")  # +0.4 % against a 1 % bar and a 1 % band
DEAD = 'LEDGER: {"id": "d-quick", "type": "DEAD_END", "claim": "quick-reduce does not help at this size"}'


def _ledger(session: Path) -> dict:
    from arbor.knowledge import ledger

    return {f.id: f for f in ledger.current(ledger.load(ledger.ledger_path(session)))}


def test_a_win_short_of_its_bar_on_a_reading_close_under_it_settles_nothing(tmp_path, monkeypatch):
    """It is reverted, as it did not clear the bar. But one more sample this close under the bar could reach it:
    nobody's fault, no dead end, and a second sample at the revisit."""
    got, row, session = after_a_clean_serve(tmp_path, monkeypatch, Turn(says=f"{DEAD}\nINTENT: WIN", **NEAR))
    assert got == Booked(**REVERT, intent="WIN") and (row["cause"], row["by"]) == ("inconclusive", "nobody")
    assert row["inconclusive"] == {"delta_pct": 0.4, "band_pct": 1.0, "bands": 2.0, "bar_pct": 1.0}
    assert row["metric"] == 100.4
    assert "one sample settles nothing, and a second decides at the revisit" in row["reason"]
    [entry] = _queue(session)
    assert entry["iteration"] == 2 and entry["inconclusive"]["metric"] == 100.4 and entry["revisit"] is None
    ledger = _ledger(session)
    assert (ledger["d-quick"].type, ledger["d-quick"].status) == ("UNKNOWN", "open"), "the agent's dead end, open"
    assert ledger["d-quick"].claim.startswith("Tried once: +0.40% against a 1% bar and a 1% noise band.")
    assert ledger["d-quick"].claim.endswith("As recorded: quick-reduce does not help at this size")
    assert not [i for i in ledger if i.startswith("iter-2")], "and none of the harness's own"
    assert state(session)["null_streak"] == 2 and state(session)["invalid_streak"] == 0, "counted as a REVERT"


def test_a_clear_regression_is_still_evidence_and_owes_its_dead_end(tmp_path, monkeypatch):
    got, row, session = after_a_clean_serve(tmp_path, monkeypatch, Turn(edit="x = 5"))  # 90 against 100
    assert got == Booked(**REVERT, intent="WIN") and (row["cause"], row["by"]) == ("judged", "change")
    assert "inconclusive" not in row and _queue(session) == []
    assert [i for i in _ledger(session) if i.startswith("iter-2")], "the harness's dead end"


def test_a_reading_too_far_under_the_bar_closes_on_one_sample_and_says_what_it_showed(tmp_path, monkeypatch):
    """-1.5 % against a 1 % bar and a 1 % band: no second sample could lift the mean to the bar, so the idea closes.
    It is within two bands of the kept tree's reading, though, so its dead end says no gain, not harm."""
    low = Turn(edit="x = 5", bench={"tput": 98.5}, bench_out="METRIC: 98.5")
    got, row, session = after_a_clean_serve(tmp_path, monkeypatch, low)
    assert got == Booked(**REVERT, intent="WIN") and (row["cause"], row["by"]) == ("judged", "change")
    assert "inconclusive" not in row and _queue(session) == []
    [dead] = [f for i, f in _ledger(session).items() if i.startswith("iter-2")]
    assert "no gain at this bar, which is not evidence that the change hurts" in dead.claim


@pytest.mark.parametrize(
    "second,decision,cause,says",
    [
        (101.2, "REVERT", "judged", "the mean is +0.80%, short of the 1.00% bar"),  # clears alone; the mean does not
        (101.8, "KEEP", "judged", ""),  # the mean clears: +1.10 %
        (100.3, "REVERT", "judged", ""),  # inside the noise again: final
    ],
)
def test_a_second_sample_decides_by_the_mean_of_the_two(tmp_path, monkeypatch, second, decision, cause, says):
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [CLEAN, Turn(**NEAR), Turn(bench={"tput": second}, bench_out=f"METRIC: {second}")])
    assert run(cfg, 2) == 0
    [entry] = _queue(session)
    # The revisit armed for iteration 3, as the master arms it once the map has closed its directions.
    (session / "revisit.json").write_text(
        json.dumps(
            {
                "iteration": 3,
                "of": 2,
                "change": entry["change"],
                "intent": entry["intent"],
                "reason": entry["reason"],
                "attempts": 1,
                "accepted": True,
                "ts": 0,
                "inconclusive": entry["inconclusive"],
            }
        )
    )

    assert run(cfg, 3) == 0

    row = rows(session, 3)[-1]
    assert (row["decision"], row["cause"]) == (decision, cause) and "inconclusive" not in row
    assert row["samples"]["first_delta_pct"] == 0.4 and row["samples"]["bar_pct"] == 1.0
    assert row["samples"]["mean_delta_pct"] == round((0.4 + (second - 100.0)) / 2, 3)
    assert says in row.get("reason", "")
    assert (ws / "serve.py").read_text() == ("x = 2\n" if decision == "KEEP" else "x = 1\n")
    done = {e["iteration"]: e for e in _queue(session)}[2]["revisit"]
    assert done["iteration"] == 3 and done["decision"] == decision, "the change is revisited once, and closed"
    if decision == "REVERT":
        assert row["by"] == "change" and [i for i in _ledger(session) if i.startswith("iter-3")], "final: a dead end"


# ── a chapter's turn ────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "delivered,want", [(True, ("PROBE", "KEEP", "learned")), (False, ("REVERT", NOTHING, "no_change"))]
)
def test_a_chapter_s_turn_whose_skills_ran_is_its_deliverable_with_or_without_a_ledger_line(
    tmp_path, monkeypatch, delivered, want
):
    """A round's end ran its skill again while the map waited, and recorded no ledger line that time. It was booked
    as an agent that changed nothing: a REVERT in every tally, though nothing was measured, and a null for the pace.
    A chapter is not asked for a change. One whose skill left a file unwritten delivered nothing, and stays so."""
    from arbor import chapters

    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [])
    said = "INTENT: LEARN\nDONE: chapter round_end: dossier:update " + ("done" if delivered else "incomplete")
    monkeypatch.setattr(chapters, "turn_runs", lambda *a, **k: [chapters.Run("round_end", "dossier:update", (), ())])
    monkeypatch.setattr(chapters, "run_turns", lambda *a, **k: said)
    monkeypatch.setattr(chapters, "delivered", lambda *a, **k: delivered)

    assert run(cfg, 1) == 0

    row = rows(session, 1)[-1]
    assert (row["decision"], row["verdict"], row["cause"]) == want and row["by"] == "nobody"
    assert row["change"].startswith("chapter round_end: dossier:update")
    assert state(session)["null_streak"] == (0 if delivered else 1)
    if delivered:
        assert row["reason"] == "the chapter's skills ran — no workspace change"


# ── the revisit, where no map round closes ──────────────────────────────────────────────────────────────────────────


def test_a_session_with_no_map_measures_its_unmeasured_change_in_the_last_iterations_that_fit(tmp_path, monkeypatch):
    """Iteration 2's cards were held: NOT MEASURED, its change noted. This session has no map whose round would bring
    it back. A run that ends there says what waits; one with two more iterations spends the last on it."""
    cfg, session, ws = world(tmp_path)
    again = Turn(edit="x = 2", **WIN)  # the change again, measured at 110
    stub(
        monkeypatch,
        ws,
        session,
        [CLEAN, Turn(lease=["", "GPU 0 holds 40 GB"], server="SERVER_FAILED: OOM"), Turn(edit="x = 5"), again],
    )

    assert run(cfg, 2) == 0
    assert [e["iteration"] for e in _queue(session) if e["revisit"] is None] == [2]
    waiting = json.loads((session / "exit.json").read_text())["revisit"]
    assert waiting == [{"iteration": 2, "change": "x = 2", "why": "not_measured"}], "left for whoever takes it on"

    assert run(cfg, 4) == 0
    assert rows(session, 3)[-1]["change"] == "x = 5", "two iterations fit and one change waits: not the last yet"
    fourth = rows(session, 4)[-1]
    assert fourth["decision"] == "KEEP" and (ws / "serve.py").read_text() == "x = 2\n"
    done = {e["iteration"]: e for e in _queue(session)}[2]["revisit"]
    assert (done["iteration"], done["decision"]) == (4, "KEEP")
    assert "revisit" not in json.loads((session / "exit.json").read_text()), "nothing waits any more"


# ── no row ──────────────────────────────────────────────────────────────────────────────────────────────────────────


def _one_iteration(tmp_path, monkeypatch) -> tuple[Path, Path, Path]:
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [CLEAN, Turn(), Turn()])
    assert run(cfg, 1) == 0
    return cfg, session, ws


def test_a_stop_the_map_wrote_before_the_agent_ran_books_nothing(tmp_path, monkeypatch):
    cfg, session, _ws = _one_iteration(tmp_path, monkeypatch)
    from arbor.cli import iterate

    real = iterate.cmd_begin

    def begin(args):
        real(args)
        (session / "STOP").write_text("the map stopped the campaign\n")

    monkeypatch.setattr(iterate, "cmd_begin", begin)

    got = claude_loop.run_iteration(str(cfg), str(tmp_path / "arbor"), str(session), 2)

    assert (got["decision"], got["change"], rows(session, 2)) == ("STOPPED", "the map stopped the campaign", [])


def test_a_pending_round_end_books_nothing_standalone(tmp_path, monkeypatch):
    cfg, session, _ws = _one_iteration(tmp_path, monkeypatch)
    monkeypatch.setattr("arbor.launcher.rounds.pending", lambda root: {"detail": "target reached"})

    got = claude_loop.run_iteration(str(cfg), str(tmp_path / "arbor"), str(session), 2)

    assert (got["decision"], got["change"], rows(session, 2)) == ("ROUND_END", "target reached", [])


def test_a_host_s_share_that_is_worked_out_books_nothing(tmp_path, monkeypatch):
    cfg, session, _ws = _one_iteration(tmp_path, monkeypatch)
    monkeypatch.setattr("arbor.directions.hands_back", lambda doc: True)

    got = claude_loop.run_iteration(str(cfg), str(tmp_path / "arbor"), str(session), 2)

    assert (got["decision"], rows(session, 2)) == ("HANDED_BACK", [])


def test_a_revisit_that_no_longer_applies_books_nothing(tmp_path, monkeypatch):
    cfg, session, _ws = _one_iteration(tmp_path, monkeypatch)

    def gone(*a, **k):
        raise RuntimeError("the change no longer applies")

    monkeypatch.setattr("arbor.directions.revisit.apply", gone)

    got = claude_loop.run_iteration(str(cfg), str(tmp_path / "arbor"), str(session), 2)

    assert (got["decision"], got["change"], rows(session, 2)) == (
        "SKIPPED",
        "revisit: the change no longer applies",
        [],
    )


def test_an_iteration_whose_harness_raises_is_booked_at_once_and_its_number_never_runs_again(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(correctness=RuntimeError("the eval harness crashed")), Turn(edit="x = 3")])

    assert run(cfg, 2) == 0

    [first], [second] = rows(session, 1), rows(session, 2)
    assert (first["decision"], first["verdict"], first["intent"], first["change"]) == (
        "INVALID",
        "NOT_MEASURED",
        "WIN",
        "x = 2",
    )
    assert (first["cause"], first["by"]) == ("harness_error", "harness")
    assert first["reason"].startswith("Arbor's own code raised before iteration 1's verdict: RuntimeError: the eval")
    assert (second["decision"], second["change"]) == ("REVERT", "x = 3"), "the next attempt, under the next number"
    assert [e["iteration"] for e in _queue(session)] == [1], "its change waits for the revisit"
    assert (ws / "serve.py").read_text() == "x = 1\n" and not (session / "attempts").exists()


def test_a_host_s_sigterm_books_the_iteration_in_flight_and_holds_the_streak(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path, component_mode=True)
    stub(monkeypatch, ws, session, [Turn(says="INTENT: FIX", bench=None, bench_out=component.Terminated())])

    assert run(cfg, 1) == 0

    row = rows(session, 1)[-1]
    assert (row["decision"], row["verdict"], row["intent"]) == ("INVALID", "NOT_MEASURED", "FIX")
    assert state(session)["invalid_streak"] == 0, "a deliberate stop says nothing about the next iteration"
    assert json.loads((session / "exit.json").read_text())["reason"] == "sigterm"


# ── the cause, and whose fault ──────────────────────────────────────────────────────────────────────────────────────

HANG = {"passed": False, "error": "HTTP 000 from /v1/completions"}
CAUSES = [
    (Turn(agent=component.PhaseTimeout("agent", 5400)), "agent_turn_cap", "agent"),
    (Turn(agent=component.PhaseTimeout("agent", 900, by_deadline=True)), "deadline", "outside"),
    (Turn(agent=component.PhaseTimeout("agent", 900, bound="handoff")), "handoff", "outside"),
    (Turn(edit=None, agent=RuntimeError("the CLI died")), "agent_failed", "agent"),
    (Turn(edit=None), "no_change", "nobody"),
    (Turn(edit=None, says=f"{FINDING}\nINTENT: LEARN"), "learned", "nobody"),
    (Turn(rule={"weights": ["dtype fp8"]}), "rule", "change"),
    (Turn(edit="notes", path="arbor/eval/notes.md", bench=None), "no_served_change", "nobody"),
    (Turn(lease=["GPU 0 holds 40 GB"]), "node_busy", "environment"),
    (Turn(server=component.PhaseTimeout("server", 2700)), "turn_cap", "harness"),
    (Turn(server="SERVER_FAILED: OOM at load"), "broke", "change"),
    (Turn(server="SERVER_FAILED: OOM", lease=["", "GPU 0 holds 40 GB"]), "node_busy", "environment"),
    (Turn(healthy=False), "broke", "change"),
    (Turn(server=RuntimeError("the CLI died"), healthy=False), "agent_failed", "agent"),
    (Turn(bench=None, bench_out=component.PhaseTimeout("bench", 5400)), "bench_failed+answers", "harness"),
    (Turn(bench=None, bench_out=component.PhaseTimeout("bench", 5400), silent=True), "broke", "change"),
    (Turn(bench=None, bench_out="METRIC: 101"), "bench_failed+answers", "harness"),
    (Turn(bench=None, bench_out="METRIC: 101", silent=True), "broke", "change"),
    (Turn(bench={"other": 1.0}), "bench_failed+unasked", "harness"),
    (Turn(after_bench="the bench turn restarted the server as another arm"), "arm_changed", "harness"),
    (Turn(restart="lost"), "server_lost+unasked", "harness"),
    (Turn(restart="lost", lease=["", "GPU 0 holds 40 GB"]), "node_busy", "environment"),
    (Turn(correctness={"passed": False, "capped": 600}), "eval_timeout+unasked", "harness"),
    (Turn(correctness=HANG), "eval_unreachable+answers", "harness"),
    (Turn(correctness=HANG, silent=True), "broke", "change"),
    (Turn(correctness={"passed": False, "error": "expected 4, got 5"}, **WIN), "judged", "change"),
    (Turn(moved=True, **WIN), "instrument_moved", "harness"),
    (Turn(**WIN), "judged", "nobody"),
    (Turn(bench={"tput": 100.4}, bench_out="METRIC: 100.4"), "inconclusive", "nobody"),
    (Turn(), "judged", "change"),
    (Turn(critic="DECISION: REVERT\nREASON: gamed", **WIN), "rule", "change"),
    (Turn(critic="DECISION: RECHECK\nREASON: half the window failed", **WIN), "measurement_broken", "harness"),
    (Turn(critic=RuntimeError("no model"), **WIN), "agent_failed", "agent"),
    (Turn(switches="HL_X lands on", **WIN), "rule", "change"),
    (Turn(says="INTENT: LEARN", **WIN), "rule", "change"),
]


@pytest.mark.parametrize("fault,cause,by", CAUSES, ids=[f"{n}-{c}" for n, (_t, c, _b) in enumerate(CAUSES)])
def test_each_row_says_its_cause_and_whose_fault_it_is(tmp_path, monkeypatch, fault, cause, by):
    """The one classifier's reading (arbor/outcome.py), on the row beside the verdict: what was seen, refined, and
    whose fault. Only the change's fault is a REVERT, and what is nobody's is a KEEP or the agent's own empty turn."""
    _got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, fault)
    assert (row["cause"], row["by"]) == (cause, by)
    assert (row["verdict"] == "REVERT") == (by == "change" or cause == "inconclusive")
    # No candidate: the agent's turn raised or changed nothing (a LEARN's finding aside), or its commit serves nothing.
    nothing = fault.agent is not None or (fault.edit is None and "LEARN" not in fault.says) or fault.path != "serve.py"
    assert (row["verdict"] == NOTHING) == nothing
    assert row["decision"] in (("REVERT", "INVALID") if nothing else ("KEEP", "PROBE", "REVERT", "INVALID"))


def test_a_stop_and_a_death_say_their_cause_too(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path, component_mode=True)
    stub(monkeypatch, ws, session, [Turn(bench=None, bench_out=component.Terminated())])
    assert run(cfg, 1) == 0
    row = rows(session, 1)[-1]
    assert (row["cause"], row["by"], row["verdict"]) == ("stopped", "outside", "NOT_MEASURED")


# ── the one place ───────────────────────────────────────────────────────────────────────────────────────────────────


def test_no_exit_of_the_loop_books_a_verdict_of_its_own(loop_files):
    """A new way for an iteration to end reports what it saw (``_outcome``) and is booked by ``_settle``: none calls
    the recorder for a REVERT or a NOT MEASURED itself, which is how the same failure came to be booked eight ways.
    Every function of every file of the loop's package is read, so the callers come in the files' order: sorted."""
    import ast

    direct: dict[str, list[str]] = {}
    for text in loop_files.values():
        tree = ast.parse(text)
        for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            for call in [n for n in ast.walk(fn) if isinstance(n, ast.Call)]:
                name = getattr(call.func, "attr", None) or getattr(call.func, "id", None)
                if name in ("record_invalid", "record_revert", "_not_measured"):
                    direct.setdefault(name, []).append(fn.name)
    assert {name: sorted(callers) for name, callers in direct.items()} == {
        "_not_measured": ["_settle"],
        "record_invalid": ["_not_measured"],
        "record_revert": ["_judge_book_revert", "_lost_revert", "_settle"],
    }


# ── `arbor iterate gate`, the command line's own booking ────────────────────────────────────────────────────────────


def test_the_command_line_s_gate_books_through_the_same_classifier(tmp_path, monkeypatch):
    """``arbor iterate gate`` decides nothing of its own: its rows carry the classifier's cause and fault, and a patch
    that cannot be archived never overturns a KEEP, as in the loop."""
    import argparse

    from arbor.cli import iterate
    from arbor.measure.gate import Kept, Reading, run_gate

    cfg, session, ws = _one_iteration(tmp_path, monkeypatch)
    monkeypatch.setattr(iterate, "_trace_mark", lambda *a, **k: None)
    bench = {"n": {"status": "ok", "tput": 120.0}}
    monkeypatch.setattr(
        "arbor.measure.runner.run_full_gate",
        lambda campaign, state, sd, it, reported_metric=None: run_gate(
            campaign.pack.objective, Reading(bench["n"], {"passed": True}, True), Kept(state.best_metric)
        ),
    )

    def gate(n: int, change: str) -> dict:
        args = argparse.Namespace(
            config=str(cfg),
            session_dir=str(session),
            container=HOST,
            workspace=str(ws),
            iter=n,
            change=change,
            reported_metric=None,
        )
        assert iterate.cmd_gate(args) == 0
        return rows(session, n)[-1]

    row = gate(2, "nothing")
    assert (row["decision"], row["cause"], row["by"]) == ("REVERT", "no_change", "nobody")

    def no_archive(*a, **k):
        raise OSError("the disk is full")

    monkeypatch.setattr("arbor.execute.workspace.save_patch", no_archive)
    (ws / "serve.py").write_text("x = 5\n")
    row = gate(3, "x = 5")
    assert (row["decision"], row["cause"], row["by"]) == ("KEEP", "judged", "nobody"), "the KEEP stands"

    bench["n"] = {"status": "failed", "error": "the client crashed"}
    (ws / "serve.py").write_text("x = 6\n")
    row = gate(4, "x = 6")
    assert (row["decision"], row["cause"], row["by"]) == ("INVALID", "bench_failed+unasked", "harness")


def test_a_claim_the_gate_reverts_above_the_kept_tree_says_so_on_its_row(tmp_path, monkeypatch):
    """Through the loop: the gate's note reaches the row a kernel lane's booked stage reads."""
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(bench={"tput": 100.5}, bench_out="METRIC: 100.5"))
    assert got.decision == "REVERT" and row["under_bar"]["delta_pct"] == 0.5
    assert row["under_bar"]["bar_pct"] > 0.5 and row["under_bar"]["band_pct"] > 0
    _, below, _ = after_a_clean_serve(
        tmp_path / "below", monkeypatch, Turn(bench={"tput": 99.0}, bench_out="METRIC: 99")
    )
    assert below["decision"] == "REVERT" and "under_bar" not in below


# ── the unmeasured streak, and how far an iteration got ──────────────────────────────────────────────────────────────

#: A KEEP its critic could not review: not measured, at the gate.
UNREVIEWED = dict(critic=RuntimeError("no model"), **WIN)


def test_a_turn_that_stopped_before_the_step_that_failed_does_not_start_the_streak_again(tmp_path, monkeypatch):
    """A finding with no change and an empty turn stop in the agent's turn: neither says anything about a failure
    at the gate. Each started the count again, so a failure that repeated at every served iteration went on for as
    long as such turns lay between: seven lost iterations where the third should have ended the run."""
    cfg, session, ws = world(tmp_path)
    stub(
        monkeypatch,
        ws,
        session,
        [
            CLEAN,
            Turn(**UNREVIEWED),
            Turn(edit=None, says=f"{FINDING}\nINTENT: LEARN"),
            Turn(**UNREVIEWED),
            Turn(edit=None),
            Turn(**UNREVIEWED),
            CLEAN,
        ],
    )
    assert run(cfg, 9) == 0
    assert [rows(session, n)[-1]["decision"] for n in (2, 4, 6)] == ["INVALID"] * 3
    assert [rows(session, n)[-1]["decision"] for n in (3, 5)] != ["INVALID"] * 2, "the two between were not failures"
    assert rows(session, 7) == [], "the run ended at the third"
    st = state(session)
    assert (st["invalid_streak"], st["invalid_streak_step"]) == (3, 4)
    aborted = (session / "ABORTED.md").read_text()
    assert "They are iterations 2, 4, 6: of the 2 between them (3, 5) none got as far as the judge step" in aborted
    assert "Cause: agent_failed (agent)" in aborted, "its cause and whose it is are the last failure's, as before"


def test_an_iteration_that_got_as_far_starts_the_streak_again(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [CLEAN, Turn(**UNREVIEWED), Turn(**UNREVIEWED), CLEAN, Turn(**UNREVIEWED)])
    assert run(cfg, 5) == 0
    st = state(session)
    assert (st["invalid_streak"], st["invalid_streak_step"]) == (1, 4) and not (session / "ABORTED.md").exists()
    assert rows(session, 4)[-1]["decision"] == "REVERT", "measured: the gate judged it"


def test_a_failure_in_the_agent_s_turn_is_still_cleared_by_a_turn_that_ran(tmp_path, monkeypatch):
    """The step that failed is the agent's turn: any turn that runs gets through it, as before."""
    cfg, session, ws = world(tmp_path)
    died = Turn(edit=None, agent=RuntimeError("the CLI died"))
    stub(monkeypatch, ws, session, [died, died, Turn(edit=None), died])
    assert run(cfg, 4) == 0
    st = state(session)
    assert (st["invalid_streak"], st["invalid_streak_step"]) == (1, 0) and not (session / "ABORTED.md").exists()


#: A change whose accuracy check could not reach the server: not measured, at the measure step.
UNCHECKED = dict(correctness={"passed": False, "error": "HTTP 000 from /v1/completions"})


def test_an_accuracy_check_that_fails_at_every_served_iteration_ends_the_run_through_the_turns_between(
    tmp_path, monkeypatch
):
    """The case the rule is for, at the step the gate's own outcome takes: the check could not reach the server at
    each served iteration, and a finding and an empty turn lay between. The third such failure ends the run."""
    cfg, session, ws = world(tmp_path)
    stub(
        monkeypatch,
        ws,
        session,
        [
            CLEAN,
            Turn(**UNCHECKED),
            Turn(edit=None, says=f"{FINDING}\nINTENT: LEARN"),
            Turn(**UNCHECKED),
            Turn(edit=None),
            Turn(**UNCHECKED),
            CLEAN,
        ],
    )
    assert run(cfg, 9) == 0
    assert [rows(session, n)[-1]["decision"] for n in (2, 4, 6)] == ["INVALID"] * 3
    assert rows(session, 7) == [], "the run ended at the third"
    st = state(session)
    assert (st["invalid_streak"], st["invalid_streak_step"]) == (3, 3)
    assert "of the 2 between them (3, 5) none got as far as the measure step" in (session / "ABORTED.md").read_text()


def test_a_streak_whose_failures_are_at_two_steps_is_held_to_the_furthest(tmp_path, monkeypatch):
    """A critic that could not review (the judge step), then an accuracy check that could not reach the server (the
    measure step, one before): the streak's step stays the furthest, so what must be got through is the judge."""
    cfg, session, ws = world(tmp_path)
    stub(
        monkeypatch,
        ws,
        session,
        [
            CLEAN,
            Turn(**UNREVIEWED),
            Turn(**UNCHECKED),
            Turn(edit=None, says=f"{FINDING}\nINTENT: LEARN"),
            Turn(**UNCHECKED),
            CLEAN,
        ],
    )
    assert run(cfg, 8) == 0
    assert [rows(session, n)[-1]["decision"] for n in (2, 3, 5)] == ["INVALID"] * 3 and rows(session, 6) == []
    st = state(session)
    assert (st["invalid_streak"], st["invalid_streak_step"]) == (3, 4), "the furthest of the steps that failed"
    assert "none got as far as the judge step" in (session / "ABORTED.md").read_text()


def test_the_stop_names_the_iterations_that_counted_and_not_a_deliberate_stop_between(tmp_path, monkeypatch):
    """An agent's turn a host's deadline cut is not measured either, and holds the count: it is not one of the
    three. The stop named it as one, and left out the first."""
    cfg, session, ws = world(tmp_path)
    cut = Turn(agent=component.PhaseTimeout("agent", 900, bound="deadline"))
    learn = Turn(edit=None, says=f"{FINDING}\nINTENT: LEARN")
    stub(
        monkeypatch,
        ws,
        session,
        [CLEAN, Turn(**UNREVIEWED), cut, learn, Turn(**UNREVIEWED), learn, Turn(**UNREVIEWED), CLEAN],
    )
    assert run(cfg, 10) == 0
    assert rows(session, 3)[-1]["cause"] == "deadline" and rows(session, 8) == [], "the run ended at the third"
    assert state(session)["invalid_streak"] == 3
    aborted = (session / "ABORTED.md").read_text()
    assert "They are iterations 2, 5, 7: of the 2 between them (4, 6)" in aborted, aborted

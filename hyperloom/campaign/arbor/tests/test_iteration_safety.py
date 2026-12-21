# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What an iteration books, and what the tree keeps, when it ends without a clean verdict.

Driven through the real driver (``arbor.driver.main``) on a serving campaign over a host workspace, with only the seams
that need a GPU or a model stubbed: the agent's turns, the server's health, the card lease and the server's start and
stop. Each test names the fault and what is booked for it:

- a retried iteration reads only its own files (an earlier attempt's bench output was booked as the retry's number);
- an iteration the session never kept leaves the tree at the next pass's start, whatever stopped its restore (a
  SIGTERM, a crash between the verdict and the restore, a restore that failed), while what the harness committed
  between passes stays;
- a host's SIGTERM books the intent the iteration declared, so the revisit measures its change again;
- a correctness check that could not judge, and a server turn whose agent never ran, are NOT MEASURED: no evidence
  about the change.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

from arbor import component, driver
from arbor.execute import bench, kept, trees
from arbor.execute.workspace import HOST, recover_orphaned_commit
from arbor.measure import scope as _scope
from arbor.measure.gate import Claim, Evidence, Kept, Reading, run_gate
from arbor.measure.intents import NOT_MEASURED, REVERT
from arbor.policy import claude_loop
from arbor.tests.fake_agent import FakeAgent
from arbor.tests.test_kept import _session_and_config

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


@pytest.fixture(autouse=True)
def _identity(monkeypatch):
    for k, v in (
        ("GIT_AUTHOR_NAME", "t"),
        ("GIT_AUTHOR_EMAIL", "t@t"),
        ("GIT_COMMITTER_NAME", "t"),
        ("GIT_COMMITTER_EMAIL", "t@t"),
    ):
        monkeypatch.setenv(k, v)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def world(tmp_path: Path, component_mode: bool = False) -> tuple[Path, Path, Path]:
    """A serving campaign on a host workspace whose serve.py says x = 1: (config, session, workspace). The pack's
    correctness script exits 1, as one that crashes does."""
    root = tmp_path / "arbor"
    pack = root / "packs" / "serve-pack"
    (pack / "knowledge").mkdir(parents=True)
    (pack / "validator").mkdir()
    (pack / "pack.yaml").write_text(yaml.dump(PACK))
    (pack / "knowledge" / "how.md").write_text("# How\n")
    (pack / "validator" / "bench.sh").write_text("exit 1\n")
    (pack / "validator" / "correctness.sh").write_text(
        "echo 'ModuleNotFoundError: no module named lm_eval' >&2\nexit 1\n"
    )
    return _on_a_host_workspace(tmp_path, root, pack, component_mode)


def _on_a_host_workspace(tmp_path: Path, root: Path, pack: Path, component_mode: bool) -> tuple[Path, Path, Path]:
    """A host workspace whose serve.py says x = 1, at its template commit, and the config of a serving campaign on
    it that runs ``pack``'s validator scripts, written under ``root``: (config, session, workspace)."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "serve.py").write_text("x = 1\n")
    for args in (("init", "-q"), ("add", "-A"), ("commit", "-q", "-m", "template")):
        _git(ws, *args)
    config = {
        "pack": "serve-pack",
        "identity": "serve:test",
        "goal": "serve",
        "framework": "vllm",
        "docker_container": HOST,
        "workspace_root": str(ws),
        "model_path": "/m",
        "model_name": "m",
        "port": 8006,
        "server_env": {"VLLM_X": "1"},
        "server_flags": "--a 1",
        "bench_script": str(pack / "validator" / "bench.sh"),
        "correctness_script": str(pack / "validator" / "correctness.sh"),
        "session_root": str(tmp_path / "sessions" / "serve"),
        "baseline_record": {"mean": 100.0},
    }
    if component_mode:
        config.update(mode="component", component={"host": "probe", "seconds": 36000})
    cfg = root / "configs" / "serve.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps(config))
    return cfg, Path(config["session_root"]), ws


#: The pack's own correctness script runs (``world``'s, which exits 1), not a stub.
REAL = "the pack's script"


@dataclass
class Turn:
    """One iteration attempt: what each stubbed seam returns, or raises."""

    edit: str = "x = 2"  # the agent's serve.py
    server: object = "SERVER_READY"  # the server turn's output, or an exception
    healthy: bool = True  # the health check after the server turn
    bench: dict | None = field(default_factory=lambda: {"tput": 90.0})  # bench_output.json, or None
    bench_out: object = "METRIC: 90"  # the bench turn's output, or an exception
    correctness: object = field(default_factory=lambda: {"passed": True, "score": 1.0})
    files: dict = field(default_factory=dict)  # other files the agent writes, by workspace path


def stub(monkeypatch, ws: Path, session: Path, turns: list[Turn]) -> None:
    cur: dict = {"t": None, "n": None}
    real_run_iteration = claude_loop.run_iteration

    def run_iteration(config_path, arbor_root, session_dir, iteration):
        cur["n"] = iteration
        return real_run_iteration(config_path, arbor_root, session_dir, iteration)

    monkeypatch.setattr(driver, "run_iteration", run_iteration)

    def agent_turn(prompt, **kw):
        t = cur["t"] = turns.pop(0)
        (ws / "serve.py").write_text(t.edit + "\n")
        for rel, text in t.files.items():
            (ws / rel).parent.mkdir(parents=True, exist_ok=True)
            (ws / rel).write_text(text)
        return f"DONE: {t.edit}\nINTENT: WIN"

    def server_turn(prompt, **kw):
        if isinstance(cur["t"].server, BaseException):
            raise cur["t"].server
        return cur["t"].server

    def bench_turn(prompt, **kw):
        t = cur["t"]
        if t.bench is not None:
            (session / f"iter_{cur['n']}" / "bench_output.json").write_text(json.dumps(t.bench))
        if isinstance(t.bench_out, BaseException):
            raise t.bench_out
        return t.bench_out

    # The critic, and any turn of another label, upholds.
    FakeAgent(
        monkeypatch, agent=agent_turn, server=server_turn, bench=bench_turn, default="DECISION: UPHOLD\nREASON: ok"
    )
    # The loop is a package (arbor/policy/claude_loop), and a function looks a name up in the part it lives in: each
    # stand-in is set on every part whose functions read the name on these tests' paths.
    monkeypatch.setattr(claude_loop.bounds, "DONE_POLL_S", 0.01)

    def nothing(*a, **k):
        return None

    def no_log(*a, **k):
        return ""

    def healthy(config, timeout=600):
        return cur["t"].healthy

    for name, stand_in in (("_stop_server", nothing), ("_arm_check", nothing), ("_wait_healthy", healthy)):
        monkeypatch.setattr(claude_loop.restarts, name, stand_in)  # the cold cache, the checks after a bench
        monkeypatch.setattr(claude_loop.serve, name, stand_in)  # the iteration's own serve
    monkeypatch.setattr(claude_loop.propose, "_stop_server", nothing)  # Step 0's cleanup
    monkeypatch.setattr(claude_loop.restarts, "_start_server", lambda *a, **k: 0)
    for name in ("_arm_check", "_collect_kv_trace"):
        monkeypatch.setattr(claude_loop.checks, name, nothing)
    monkeypatch.setattr(claude_loop.control, "_server_log_tail", no_log)  # a server lost under load
    monkeypatch.setattr(claude_loop.ruling, "_server_log_tail", no_log)  # a stability claim's evidence
    monkeypatch.setattr(claude_loop.serve, "_server_log_tail", no_log)  # a server that is not healthy
    monkeypatch.setattr(claude_loop.judge, "_check_switches", lambda at, work, git_diff, pair: ("", None))
    monkeypatch.setattr(claude_loop.control, "LOST_GAP_S", 0)
    monkeypatch.setattr(claude_loop.server, "_lease_held", lambda config, container, gpu_ids: "")
    real_correctness = bench.run_correctness

    def correctness(config, d, extra_env=None, cap=None):
        c = cur["t"].correctness
        if c == REAL:
            return real_correctness(config, d, extra_env, cap)
        if isinstance(c, BaseException):
            raise c
        return dict(c)

    monkeypatch.setattr(bench, "run_correctness", correctness)
    monkeypatch.setattr(_scope, "image_of", lambda config, runner=None: "sha256:probe")
    monkeypatch.setattr("arbor.execute.watch.gpu_vram_used", lambda ids: {})
    monkeypatch.setattr("arbor.measure.short_prompts.check_keep", lambda *a, **k: {"verdict": "not_run"})
    monkeypatch.setattr("arbor.measure.short_prompts.probe_iteration", lambda *a, **k: {"answered": 0})
    monkeypatch.setattr("arbor.master._root_baseline", lambda *a, **k: None)


def run(cfg: Path, iters: int) -> int:
    return driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", str(iters)])


def booked(session: Path, n: int) -> list[dict]:
    """The gate rows of iteration n."""
    rows = json.loads((session / "session.json").read_text())["lessons"]
    return [r for r in rows if r.get("iteration") == n and r.get("verdict")]


def decision(session: Path, n: int) -> str:
    rows = booked(session, n)
    return rows[-1]["decision"] if rows else "(no row)"


def invalids(session: Path) -> list[dict]:
    path = session / kept.INVALIDS
    return json.loads(path.read_text()) if path.exists() else []


# ── a retried iteration ──────────────────────────────────────────────────────────────────────────────────────────────


def test_the_attempt_after_a_raise_reads_only_its_own_files(tmp_path, monkeypatch):
    """Attempt 1 benches x = 2 at 150, then the harness raises before the verdict. Attempt 2 commits x = 3, and its
    bench writes nothing: it was booked a KEEP at attempt 1's 150, read from the directory they shared. Now attempt 1
    is booked NOT MEASURED under its own number, and attempt 2 runs under the next, with its own directory."""
    cfg, session, ws = world(tmp_path)
    stub(
        monkeypatch,
        ws,
        session,
        [
            Turn(edit="x = 2", bench={"tput": 150.0}, correctness=RuntimeError("the eval harness crashed")),
            Turn(edit="x = 3", bench=None, bench_out="METRIC: 95"),
        ],
    )
    assert run(cfg, 2) == 0
    [first], [second] = booked(session, 1), booked(session, 2)
    assert (first["decision"], first["change"], first["cause"]) == ("INVALID", "x = 2", "harness_error")
    assert (second["decision"], second["change"]) == ("INVALID", "x = 3") and second["metric"] is None
    assert json.loads((session / "iter_1" / "bench_output.json").read_text()) == {"tput": 150.0}
    assert not (session / "iter_2" / "bench_output.json").exists()
    assert (ws / "serve.py").read_text() == "x = 1\n"


def test_a_set_aside_numbers_each_attempt_and_leaves_an_empty_directory(tmp_path):
    session = tmp_path / "s"
    iter_dir = session / "iter_4"
    iter_dir.mkdir(parents=True)
    assert claude_loop._set_aside_earlier_attempt(session, iter_dir, 4) is None  # nothing in it: nothing moved
    for k in (1, 2):
        iter_dir.mkdir(exist_ok=True)
        (iter_dir / "bench_output.json").write_text(json.dumps({"tput": k}))
        dest = claude_loop._set_aside_earlier_attempt(session, iter_dir, 4)
        assert dest == session / "attempts" / f"iter_4.{k}" and not iter_dir.exists()
    assert sorted(p.name for p in (session / "attempts").iterdir()) == ["iter_4.1", "iter_4.2"]
    assert not list(session.glob("iter_*"))  # no iter_* scan reads an attempt


# ── the kept tree across a stop, a crash and a failed restore ────────────────────────────────────────────────────────


def test_a_sigterm_after_the_commit_is_not_kept_and_waits_for_its_revisit(tmp_path, monkeypatch):
    """The host stops iteration 1 mid-bench, after its commit. It was booked a PROBE, its tree adopted as kept by the
    next start, and never revisited. Now it is booked with the intent it declared, the next start takes it out of the
    tree, and the revisit queue holds it."""
    cfg, session, ws = world(tmp_path, component_mode=True)
    stub(
        monkeypatch, ws, session, [Turn(edit="x = 2", bench=None, bench_out=component.Terminated()), Turn(edit="x = 3")]
    )
    assert run(cfg, 1) == 0 and decision(session, 1) == "INVALID"
    [row] = booked(session, 1)
    assert row["change"] == "x = 2" and row["claim_class"] != "PROBE" and "SIGTERM" in row["reason"]
    assert (ws / "serve.py").read_text() == "x = 2\n"  # the stop left it; the next start takes it out
    # Not the run's last iterations: with no map round to close, those would measure it again (arbor/directions/revisit.py).
    monkeypatch.setattr("arbor.master.passes._last_that_fit", lambda *a, **k: False)
    assert run(cfg, 2) == 0 and decision(session, 2) == "REVERT"
    assert (ws / "serve.py").read_text() == "x = 1\n"
    [entry] = invalids(session)
    assert (entry["iteration"], entry["change"], entry["revisit"]) == (1, "x = 2", None)
    assert entry["intent"] != "PROBE" and entry["workspace"]
    assert kept.load(session)["label"] == "the start"  # the kept point is the same tree, under its name


def test_a_crash_between_a_reverts_record_and_its_revert_does_not_keep_the_reverted_change(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit="x = 2"), Turn(edit="x = 3")])
    real = claude_loop._safe_revert
    calls: list = []

    def dies_once(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("killed between the record and the revert")
        return real(*a, **k)

    monkeypatch.setattr(claude_loop.judge, "_safe_revert", dies_once)
    assert run(cfg, 2) == 0
    assert [decision(session, n) for n in (1, 2)] == ["REVERT", "REVERT"]
    assert (ws / "serve.py").read_text() == "x = 1\n" and not invalids(session)


def test_a_restore_that_fails_once_does_not_keep_a_not_measured_change(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit="x = 2", bench=None, bench_out="METRIC: 101"), Turn(edit="x = 3")])
    real = kept.restore
    calls: list = []

    def fails_once(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("fatal: Unable to create '.git/index.lock': File exists")
        return real(*a, **k)

    monkeypatch.setattr(kept, "restore", fails_once)
    assert run(cfg, 2) == 0
    assert [decision(session, n) for n in (1, 2)] == ["INVALID", "REVERT"]
    assert (ws / "serve.py").read_text() == "x = 1\n"
    assert [e["iteration"] for e in invalids(session)] == [1]  # noted once, before the restore failed


# ── refresh: what the harness committed stays ────────────────────────────────────────────────────────────────────────


def _bare(tmp_path, aiter: bool = False):
    ws = tmp_path / "vllm"
    ws.mkdir()
    (ws / "serve.py").write_text("base\n")
    for args in (("init", "-q"), ("add", "-A"), ("commit", "-qm", "base")):
        _git(ws, *args)
    config, session = _session_and_config(tmp_path, ws, aiter)
    kept.ensure(HOST, config, session)
    return config, ws, session


def _commit(repo: Path, subject: str, files: dict[str, str | None]) -> str:
    for name, text in files.items():
        if text is None:
            (repo / name).unlink()
        else:
            (repo / name).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", subject)
    return _git(repo, "rev-parse", "HEAD")


def _rows(session: Path, *rows: tuple[int, str]) -> None:
    (session / "session.json").write_text(
        json.dumps(
            {
                "lessons": [
                    {
                        "iteration": n,
                        "decision": d,
                        "verdict": d,
                        "change": f"change {n}",
                        "claim_class": "B",
                        "reason": "r",
                    }
                    for n, d in rows
                ]
            }
        )
    )


def _files(repo: Path) -> dict[str, str]:
    return {p.name: p.read_text() for p in sorted(repo.iterdir()) if p.is_file()}


def test_an_unkept_iteration_goes_and_an_integration_after_it_stays(tmp_path):
    config, ws, session = _bare(tmp_path)
    sha = _commit(ws, "iter-1: fp8 o-proj", {"oproj.py": "fp8\n"})  # booked NOT MEASURED, never restored
    _commit(ws, "arbor integrate: order 3 (m-attn)", {"m_attn.py": "worker's\n"})
    _rows(session, (1, "INVALID"))
    doc = kept.refresh(HOST, config, session, 2)
    assert "iteration 1 was never kept" in doc["line"] and "noted for the revisit: iteration 1" in doc["line"]
    assert _files(ws) == {"m_attn.py": "worker's\n", "serve.py": "base\n"}
    assert doc["verdict"] == "carried" and doc["workspace"] == _git(ws, "rev-parse", "HEAD")
    [entry] = invalids(session)
    assert (entry["iteration"], entry["workspace"], entry["intent"]) == (1, sha, "B")
    assert kept.refresh(HOST, config, session, 2) is None  # settled: nothing moves again


def test_a_restored_revert_and_a_retraction_are_carried_as_before(tmp_path):
    config, ws, session = _bare(tmp_path)
    _commit(ws, "iter-1: a", {"a.py": "a\n"})
    kept.after_pass(HOST, config, session, 1, {"decision": "KEEP"})
    _commit(ws, "iter-2: b", {"b.py": "b\n"})
    kept.after_pass(HOST, config, session, 2, {"decision": "INVALID", "change": "b"})  # restored: x = kept
    _rows(session, (1, "KEEP"), (2, "INVALID"))
    doc = kept.refresh(HOST, config, session, 3)
    assert doc["line"] == "moved to the tree at this pass's start" and _files(ws) == {
        "a.py": "a\n",
        "serve.py": "base\n",
    }
    # Iteration 3 is reverted by its own commit's revert, and a retraction then takes iteration 1 back, with no record
    # of the point after it (its bookkeeping failed): the retraction is the harness's, and stays.
    _commit(ws, "iter-3: c", {"c.py": "c\n"})
    claude_loop._safe_revert(HOST, str(ws), config)
    _git(ws, "revert", "--no-edit", _git(ws, "log", "--format=%H", "--grep=^iter-1:", "-1"))
    _rows(session, (1, "KEEP"), (2, "INVALID"), (3, "REVERT"))
    doc = kept.refresh(HOST, config, session, 4)
    assert doc["line"] == "moved to the tree at this pass's start" and _files(ws) == {"serve.py": "base\n"}


def test_a_kept_iteration_whose_record_failed_is_adopted(tmp_path):
    config, ws, session = _bare(tmp_path)
    _commit(ws, "iter-1: a", {"a.py": "a\n"})
    _rows(session, (1, "KEEP"))  # booked; kept.json never moved
    doc = kept.refresh(HOST, config, session, 2)
    assert doc["line"] == "moved to the tree at this pass's start" and "a.py" in _files(ws)


def test_an_editable_trees_commit_of_an_iteration_never_booked_goes(tmp_path):
    """The orphan walk reverts the workspace's commit of an iteration that never got a row; an editable tree's stayed."""
    config, ws, session = _bare(tmp_path, aiter=True)
    aiter = tmp_path / "aiter"
    (aiter / "configs" / "tuned.csv").write_text("256,1\n")
    _commit(ws, "iter-1: tuned table", {})
    iter_dir = session / "iter_1"
    iter_dir.mkdir()
    trees.commit(HOST, [str(aiter)], "iter-1: tuned table", iter_dir)
    _rows(session)
    assert recover_orphaned_commit(HOST, str(ws), 0) is True
    doc = kept.refresh(HOST, config, session, 1)
    assert "iteration 1 was never kept" in doc["line"] and "noted" not in doc["line"]
    assert not (aiter / "configs" / "tuned.csv").exists() and not invalids(session)


def test_a_revert_that_does_not_apply_sets_the_kept_tree_back(tmp_path):
    config, ws, session = _bare(tmp_path)
    _commit(ws, "iter-1: tile", {"serve.py": "tile 256\n"})
    _commit(ws, "arbor integrate: order 4", {"serve.py": "tile 256, fused\n"})  # the same line: no clean revert
    _rows(session, (1, "REVERT"))
    doc = kept.refresh(HOST, config, session, 2)
    assert "a revert did not apply" in doc["line"] and _files(ws) == {"serve.py": "base\n"}
    assert _git(ws, "status", "--porcelain") == ""


# ── no evidence about the change ─────────────────────────────────────────────────────────────────────────────────────

OBJ = PACK["objective"]


@pytest.mark.parametrize(
    "script,want",
    [
        ("echo 'Traceback: ModuleNotFoundError' >&2; exit 1", "the correctness script exited 1: Traceback"),
        ("exit 0", "the correctness script wrote no output"),
        ("echo 'not json' > \"$CORRECTNESS_OUTPUT\"", "the correctness output is not JSON"),
        ("sleep 5", "the correctness script timed out after 1 s"),
    ],
)
def test_a_correctness_check_that_could_not_judge_is_inconclusive(tmp_path, script, want):
    path = tmp_path / "correctness.sh"
    path.write_text(script + "\n")
    got = bench.run_correctness(
        {"docker_container": HOST, "correctness_script": str(path), "bench_timeout": 1}, tmp_path / "iter_1"
    )
    assert got["passed"] is False and got["error"].startswith(f"{bench.INCONCLUSIVE}: {want}")
    g = run_gate(OBJ, Reading({"status": "ok", "tput": 110.0}, got, True), Kept(100.0), Claim(claim_class="B"))
    assert g.verdict == NOT_MEASURED
    lost = {"probe": [None], "alive": True}  # the server it saw healthy answers nothing now
    assert (
        run_gate(
            OBJ,
            Reading({"status": "ok", "tput": 110.0}, got, True),
            Kept(100.0),
            Claim(claim_class="B"),
            Evidence(lost=lost),
        ).verdict
        == REVERT
    )
    assert bench.run_correctness({"docker_container": HOST}, tmp_path / "iter_2")["error"].startswith(
        f"{bench.INCONCLUSIVE}: the config names no docker_container or correctness_script"
    )


def test_a_wrong_answer_is_still_the_changes_and_an_eval_without_a_score_is_not():
    bad = {"passed": False, "score": 0.41, "error": "gsm8k 0.41 below the floor 0.90"}
    assert (
        run_gate(OBJ, Reading({"status": "ok", "tput": 110.0}, bad, True), Kept(100.0), Claim(claim_class="B")).verdict
        == REVERT
    )
    none = {"passed": False, "score": 0.0, "error": "lm_eval produced no gsm8k score (see lm_eval.log)"}
    assert (
        run_gate(OBJ, Reading({"status": "ok", "tput": 110.0}, none, True), Kept(100.0), Claim(claim_class="B")).verdict
        == NOT_MEASURED
    )


def test_a_crashing_correctness_script_is_not_measured_through_the_driver(tmp_path, monkeypatch):
    """It was booked as the change's REVERT ("correctness failed"), bench +10 % and all."""
    cfg, session, ws = world(tmp_path)
    stub(
        monkeypatch, ws, session, [Turn(edit="x = 2", bench={"tput": 110.0}, bench_out="METRIC: 110", correctness=REAL)]
    )
    assert run(cfg, 1) == 0
    [row] = booked(session, 1)
    assert row["decision"] == "INVALID" and "the correctness script exited 1" in row["reason"]
    assert (ws / "serve.py").read_text() == "x = 1\n" and [e["iteration"] for e in invalids(session)] == [1]


def test_a_server_turn_whose_agent_never_ran_is_not_measured(tmp_path, monkeypatch):
    """Its model unreachable, the server turn never ran and no server came up: it was booked the change's REVERT."""
    cfg, session, ws = world(tmp_path)
    outage = claude_loop.AgentLaunchError("API Error: Couldn't connect through your proxy")
    stub(
        monkeypatch,
        ws,
        session,
        [
            Turn(edit="x = 9"),  # the node serves and measures: a REVERT (90 < 100)
            Turn(edit="x = 2", server=outage, healthy=False),
            Turn(edit="x = 3", server="SERVER_FAILED: OOM at load", healthy=False),
        ],
    )
    assert run(cfg, 3) == 0
    second = booked(session, 2)[-1]
    assert second["decision"] == "INVALID" and "the server turn's agent did not run" in second["reason"]
    assert decision(session, 3) == "REVERT"  # a server that fails on its own is still the change's
    assert (ws / "serve.py").read_text() == "x = 1\n"


# ── an iteration that changes nothing the server runs ────────────────────────────────────────────────────────────────


def _bench_turns(monkeypatch) -> list[int]:
    """The iterations whose bench turn ran."""
    benched: list[int] = []
    inner = claude_loop._run_claude

    async def counting(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        if label == "bench":
            benched.append(1)
        return await inner(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", counting)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", counting)
    monkeypatch.setattr(claude_loop.ruling, "_run_claude", counting)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", counting)
    return benched


def test_a_win_that_changes_nothing_served_is_reverted_without_a_bench(tmp_path, monkeypatch):
    """A WIN whose commit only touches the agent's scratch (eval/) would bench the kept tree again, a full bench for a
    number already known. It is booked REVERT, with no server and no bench."""
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit="x = 1", files={"eval/probe.py": "print(1)\n"})])
    benched = _bench_turns(monkeypatch)
    assert run(cfg, 1) == 0
    row = booked(session, 1)[-1]
    assert row["decision"] == "REVERT" and row["reason"].startswith("no served change"), row
    assert benched == []


def test_a_served_file_or_the_live_flags_still_get_their_bench(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit="x = 2"), Turn(edit="x = 1", files={"eval/probe.py": "print(2)\n"})])
    benched = _bench_turns(monkeypatch)
    assert run(cfg, 2) == 0
    assert not booked(session, 1)[-1]["reason"].startswith("no served change"), "serve.py changed: benched"
    assert len(benched) >= 1
    assert booked(session, 2)[-1]["reason"].startswith("no served change")
    assert (
        claude_loop._served_change(HOST, str(ws), json.loads(cfg.read_text()), ["aiter"])
        == "the editable tree(s) aiter"
    )


# ── the pinned validators ────────────────────────────────────────────────────────────────────────────────────────────


def test_the_bench_turn_is_told_the_validators_are_pinned(tmp_path, monkeypatch):
    cfg, session, ws = world(tmp_path)
    prompts: list[str] = []
    stub(monkeypatch, ws, session, [Turn(edit="x = 2")])
    inner = claude_loop._run_claude

    async def record(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        if label == "bench":
            prompts.append(prompt)
        return await inner(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", record)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", record)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", record)
    assert run(cfg, 1) == 0
    [bench_prompt] = prompts
    assert claude_loop.PINNED_VALIDATOR_RULE in bench_prompt
    assert bench_prompt.index(claude_loop.PINNED_VALIDATOR_RULE) < bench_prompt.index("## What to do")
    assert not (session / "ABORTED.md").exists()
    # A server the bench turn starts again is waited for with the harness's script, as the server turn's was:
    # "wait healthy" with no script is where a turn's own polling loop began.
    restart = next(line for line in bench_prompt.splitlines() if "Restart the server" in line)
    after = bench_prompt[bench_prompt.index(restart) :][:600]
    assert "wait healthy" not in bench_prompt and "wait until healthy" not in bench_prompt
    assert "wait_server.sh" in after and "never a loop of your own" in after

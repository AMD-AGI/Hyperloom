# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The adapter for the published KernelForge (arbor/forge_adapters/kernelforge.py), run as it runs in a campaign: a
script of its own. KernelForge here is a stand-in package on PYTHONPATH that writes the files the real one writes."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from arbor import forge
from arbor.execute.workspace import HOST

ADAPTER = Path(forge.ADAPTER)

FAKE_CLI = r"""
import json, os, subprocess, sys, time
from pathlib import Path


def main():
    a = sys.argv[1:]
    assert a[0] == "forge-loop", a
    get = lambda k: a[a.index(k) + 1] if k in a else None
    ws = Path(get("--workspace"))
    with open(ws.parent / "calls.log", "a") as f:
        f.write(" ".join(a) + "\n")
    mode = os.environ.get("FAKE_KF", "keep")
    if mode == "fail":
        sys.exit(1)
    if mode == "lock":          # a start that fails after KernelForge took its lock, as an unknown backend does
        (ws / "forge_experiments").mkdir(exist_ok=True)
        (ws / "forge_experiments" / "workspace.lock").write_text(str(os.getpid()))
        sys.exit(1)
    tracked = subprocess.run(["git", "ls-files", "forge_experiments"], cwd=ws, capture_output=True, text=True).stdout
    changed = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ws, capture_output=True,
                             text=True).stdout
    if tracked.strip() or changed.strip():   # KernelForge refuses a workspace with a change to a tracked file,
        print("Error: workspace has uncommitted tracked changes")           # its own files among them
        sys.exit(1)
    if get("--program-md-file"):             # what this campaign is told of the task
        (ws.parent / "program.given").write_text(Path(get("--program-md-file")).read_text())
    if mode == "sleep":
        (ws.parent / "kf.pid").write_text(str(os.getpid()))
        time.sleep(600)
    exp = ws / "forge_experiments"
    exp.mkdir(exist_ok=True)
    (exp / ".gitignore").write_text("*\n")
    keep = mode == "keep"
    # A session runs the task's Python in the workspace, which leaves bytecode there, and KernelForge rejects a
    # session that leaves a new file git does not ignore: nothing it found is kept.
    (ws / "__pycache__").mkdir(exist_ok=True)
    (ws / "__pycache__" / "attn_kernel.cpython-314.pyc").write_bytes(b"x")
    new = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ws, capture_output=True,
                         text=True).stdout
    if "__pycache__" in new:
        print("WorkspaceSafetyError: new non-ignored files are unsupported: __pycache__/attn_kernel.cpython-314.pyc")
        keep = False
    # FAKE_KF_TIMES: this campaign's baseline and best time (a later attempt starts from an earlier one's kernel).
    base, fast = (float(x) for x in os.environ.get("FAKE_KF_TIMES", "4.0,2.0").split(","))
    best = fast if keep else base
    (exp / "run_state.json").write_text(json.dumps({"baseline_case_times": {"M8": base}, "best_case_times": {"M8": best}}))
    result = {"baseline_ms": base, "best_ms": best, "improved": keep}
    if os.environ.get("FAKE_KF_SCORE"):
        result["mean_case_speedup"] = float(os.environ["FAKE_KF_SCORE"])
    Path(get("--result-json")).write_text(json.dumps(result))
    if os.environ.get("FAKE_KF_USAGE"):
        (exp / "llm_usage.json").write_text(os.environ["FAKE_KF_USAGE"])
    if keep:
        kernel = Path(get("--kernel")) if get("--kernel") else next(ws.glob("*_kernel.py"))
        kernel.write_text(kernel.read_text() + "# forged\n")
        subprocess.run(["git", "checkout", "-q", "-B", get("--git-branch") or "arbor-forge"], cwd=ws, check=True)
        subprocess.run(["git", "commit", "-qam", "iter-1: forged"], cwd=ws, check=True)
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ws, capture_output=True, text=True).stdout.strip()
        (exp / "best_result.json").write_text(json.dumps({
            "iteration": 1, "commit_hash": head, "snr_db": 41.0, "correctness_passed": True,
            "baseline_wall_ms": 4.0, "best_wall_ms": 2.0, "changed_files": [kernel.name]}))
        if os.environ.get("FAKE_KF_LATER"):     # the session ends on a later candidate than the one it kept
            kernel.write_text(kernel.read_text() + "# later\n")
            subprocess.run(["git", "commit", "-qam", "iter-2: slower"], cwd=ws, check=True)


if __name__ == "__main__":
    main()
"""

DRIVER = """import sys
if "--negative-control" in sys.argv:
    print("allclose: False")
    print("SNR: 3.0 dB")
else:
    print("SNR: 45.0 dB")
"""


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A task as the reference stage leaves it, and the stand-in KernelForge. ``run(stage, **env)`` runs the adapter:
    (exit code, the report or None, KernelForge's calls)."""
    fake = tmp_path / "fake" / "kernelforge"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("")
    (fake / "cli.py").write_text(FAKE_CLI)
    task = tmp_path / "task"
    task.mkdir()
    (task / "attn_kernel.py").write_text("def kernel(): ...\n")
    (task / "driver.py").write_text(DRIVER)
    (task / "program.md").write_text("# the region\n")
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "fake")}
    for k, v in (("NAME", "t"), ("EMAIL", "t@t")):
        env[f"GIT_AUTHOR_{k}"] = env[f"GIT_COMMITTER_{k}"] = v
    ws, report = tmp_path / "home" / "workspace", tmp_path / "report.json"
    ws.parent.mkdir()

    def argv(stage, gate=None):
        item = tmp_path / f"{stage}.json"
        item.write_text(
            json.dumps(
                {
                    "id": f"m-attn.{stage.lower()}",
                    "stage": stage,
                    "gate": gate or {"measure": "snr_db", "min": 30, "require": ["negative_control_fired"]},
                }
            )
        )
        return [
            sys.executable,
            str(ADAPTER),
            "--task",
            str(task),
            "--workspace",
            str(ws),
            "--item",
            str(item),
            "--report",
            str(report),
            "--minutes",
            "90",
        ]

    def run(stage, gate=None, **more):
        report.unlink(missing_ok=True)
        done = subprocess.run(argv(stage, gate), env={**env, **more}, capture_output=True, text=True, timeout=120)
        calls = (ws.parent / "calls.log").read_text().splitlines() if (ws.parent / "calls.log").exists() else []
        return done.returncode, (json.loads(report.read_text()) if report.exists() else None), calls

    return types.SimpleNamespace(run=run, argv=argv, env=env, ws=ws, task=task, tmp=tmp_path, fake=tmp_path / "fake")


def test_the_module_looks_for_the_adapter_s_mark_where_the_adapter_writes_it():
    import importlib.util

    spec = importlib.util.spec_from_file_location("kernelforge_adapter", ADAPTER)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)

    assert forge.ADAPTER_MARK == (adapter.EXPERIMENTS, adapter.MARK)


def test_the_module_and_the_adapter_agree_on_what_a_task_is(world):
    """``forge.startable`` says before a forge what the adapter would refuse in it (exit 2)."""
    cite = lambda: {"dir": str(world.task), "artifacts": sorted(p.name for p in world.task.iterdir())}  # noqa: E731

    assert forge.startable({}, world.tmp, cite()) is None and world.run("S2")[0] == 0
    changes = (
        (lambda: (world.task / "driver.py").unlink(), "no `driver.py`"),
        (lambda: [(world.task / n).write_text(DRIVER) for n in ("driver.py", "mlp_kernel.py")], "one kernel file"),
    )
    for change, why in changes:
        change()
        shutil.rmtree(world.ws)  # a fresh workspace: the adapter starts from the task again
        assert why in forge.startable({}, world.tmp, cite()) and world.run("S2")[0] == 2


def test_a_first_call_forges_and_reports_in_the_gate_s_terms(world):
    rc, report, calls = world.run("S2")

    assert rc == 0 and report["stage"] == "S2"
    assert report["measured"] == {
        "improved": True,
        "baseline_ms": 4.0,
        "best_ms": 2.0,
        "speedup": 2.0,
        "saved_pct": 50.0,
        "case_ms.M8": 2.0,
        "case_speedup.M8": 2.0,
        "speedup_total": 2.0,
        "case_speedup_total.M8": 2.0,
        "correct": True,
        "snr_db": 41.0,
        "negative_control_fired": True,
    }
    assert str(world.ws / "attn_kernel.py") in report["artifacts"] and "kept iteration 1" in report["summary"]
    # One campaign: a fresh one, on a branch of its own, bounded, one lane, with the gate's own threshold.
    (call,) = calls
    for part in (
        "--kernel",
        "--driver",
        "--git-branch arbor-forge",
        "--snr-threshold 30",
        "--lanes 1",
        "--no-kb-warmstart",
        "--no-experience-kb",
        "--no-profiling",
        "--max-hours 1.50",
        "--deadline-unix",
        "--session-timeout-sec 3600",
        "--program-md-file",
    ):
        assert part in call, part
    assert "--resume" not in call and "# forged" in (world.ws / "attn_kernel.py").read_text()


def test_the_rewrite_s_next_stage_reads_the_same_result_and_a_stage_asked_again_forges_again(world):
    world.run("S2")
    rc, report, calls = world.run("S3", gate={"measure": "speedup", "min": 1.5})

    assert rc == 0 and report["stage"] == "S3" and report["measured"]["speedup"] == 2.0 and len(calls) == 1
    assert "negative_control_fired" not in report["measured"]

    assert report["measured"]["speedup_total"] == report["measured"]["speedup"] == 2.0  # a first campaign's are
    assert report["measured"]["case_speedup_total.M8"] == report["measured"]["case_speedup.M8"]

    # A new attempt of S3: a new campaign, from the kernel the first one kept (2.0 ms), which it takes to 1.6 ms.
    rc, report, calls = world.run("S3", gate={"measure": "speedup", "min": 3.0}, FAKE_KF_TIMES="2.0,1.6")

    assert rc == 0 and len(calls) == 2 and (world.ws / "forge_experiments.attempt1" / "best_result.json").exists()
    assert "--kernel" in calls[1] and "--resume" not in calls[1]
    # Its own speedup is against the first attempt's kernel; the totals are against the reference stage's (4.0 ms).
    got = report["measured"]
    assert got["speedup"] == 1.25 and got["case_speedup.M8"] == 1.25
    assert got["speedup_total"] == 2.5 and got["case_speedup_total.M8"] == 2.5

    # A third attempt that keeps nothing: the kernel is still the second's, and the totals still say what it is
    # worth against the reference stage's kernel.
    rc, report, _ = world.run("S3", gate={"measure": "speedup", "min": 3.0}, FAKE_KF="nokeep", FAKE_KF_TIMES="1.6,1.5")
    got = report["measured"]
    assert rc == 0 and got["improved"] is False and got["speedup_total"] == 2.5 and got["case_speedup_total.M8"] == 2.5


def test_every_campaign_of_a_rewrite_keeps_to_the_first_gate_s_snr_threshold(world):
    """S2's gate sets the SNR a kept kernel must reach. A new attempt of S3 has a gate on speed: its campaign is
    still held to S2's threshold, and not to KernelForge's own default."""
    world.run("S2", gate={"measure": "snr_db", "min": 45, "require": ["negative_control_fired"]})
    rc, _, calls = world.run("S3", gate={"measure": "speedup", "min": 3.0})  # reads S2's campaign
    assert rc == 0 and len(calls) == 1 and "--snr-threshold 45.0 " in calls[0] + " ", calls[0]

    rc, _, calls = world.run("S3", gate={"measure": "speedup", "min": 3.0}, FAKE_KF_TIMES="2.0,1.6")
    assert rc == 0 and len(calls) == 2 and "--snr-threshold 45" in calls[1], calls[1]
    # A later gate that measures SNR itself is the one that counts from then on. (The first S2 call after the
    # S3 campaign reads that campaign's result; the one after it is a new attempt of S2.)
    tighter = {"measure": "snr_db", "min": 50, "require": ["negative_control_fired"]}
    assert world.run("S2", gate=tighter)[0] == 0
    rc, _, calls = world.run("S2", gate=tighter, FAKE_KF_TIMES="1.6,1.5")
    assert rc == 0 and len(calls) == 3 and "--snr-threshold 50" in calls[2]
    rc, _, calls = world.run("S3", gate={"measure": "speedup", "min": 3.0})  # reads it
    rc, _, calls = world.run("S3", gate={"measure": "speedup", "min": 3.0}, FAKE_KF_TIMES="1.5,1.4")
    assert rc == 0 and len(calls) == 4 and "--snr-threshold 50" in calls[3]
    # The minimum is passed as it was given, not rounded to six digits (41.2345678 would go as 41.2346, and a
    # kernel at 41.23459 dB would pass a bar it is under).
    exact = {"measure": "snr_db", "min": 41.2345678, "require": ["negative_control_fired"]}
    assert world.run("S2", gate=exact)[0] == 0  # reads the campaign before it
    rc, _, calls = world.run("S2", gate=exact, FAKE_KF_TIMES="1.4,1.3")
    assert rc == 0 and "--snr-threshold 41.2345678 " in calls[-1] + " ", calls[-1]
    # And a rewrite whose gates never named one runs on KernelForge's own.
    fresh = world.tmp / "other"
    argv = [a if a != str(world.ws) else str(fresh) for a in world.argv("S3", gate={"measure": "speedup", "min": 1})]
    assert subprocess.run(argv, env=world.env, capture_output=True, text=True, timeout=120).returncode == 0
    assert "--snr-threshold" not in (fresh.parent / "calls.log").read_text().splitlines()[-1]


def test_a_new_attempt_whose_call_died_before_kernelforge_began_starts_again_from_the_forge_s_kernel(world):
    """The finished campaign is set aside before the new one starts. A call that died between the two left no
    campaign and no mark, and the next call took the first-call path: the reference stage's kernel copied over the
    forge's best one."""
    world.run("S2")
    best = (world.ws / "attn_kernel.py").read_text()
    assert best.count("# forged") == 1
    world.run("S3", gate={"measure": "speedup", "min": 3.0})  # reads S2's campaign

    rc, report, calls = world.run("S3", gate={"measure": "speedup", "min": 3.0}, FAKE_KF="fail")
    assert rc == 1 and report is None and (world.ws / "attn_kernel.py").read_text() == best
    assert not (world.ws / "forge_experiments").exists() and (world.ws / "forge_experiments.attempt1").is_dir()

    rc, report, calls = world.run("S3", gate={"measure": "speedup", "min": 3.0}, FAKE_KF_TIMES="2.0,1.6")
    assert rc == 0 and "--kernel" in calls[-1] and "--resume" not in calls[-1]
    assert (world.ws / "attn_kernel.py").read_text().count("# forged") == 2, "forged on from the forge's own kernel"
    got = report["measured"]
    assert got["speedup"] == 1.25 and got["speedup_total"] == 2.5, "and the totals are still against S1's kernel"
    assert len(list(world.ws.glob("forge_experiments.attempt*"))) == 1, "nothing was set aside twice"


def test_the_default_command_with_the_adapter_s_flags_is_still_the_default_forge(world):
    """A campaign that adds ``--profiling`` gives its own ``forge.command``. It is still Arbor's adapter, so what
    Arbor checks of that forge's task before it spends a forge holds; any other command is taken at its word."""
    flagged = {"forge": {"command": forge.DEFAULT_COMMAND + " --profiling --kb-warmstart"}}
    other = {"forge": {"command": "bash my_forge.sh {task} {report}"}}
    assert forge.default_adapter({}) and forge.default_adapter(flagged) and not forge.default_adapter(other)
    assert not forge.default_adapter({"forge": {"command": forge.DEFAULT_COMMAND + "-mine"}})

    (world.task / "driver.py").unlink()
    cite = {"dir": str(world.task), "artifacts": sorted(p.name for p in world.task.iterdir())}
    for config in ({}, flagged):
        assert "no `driver.py`" in forge.startable(config, world.tmp, cite)
    assert forge.startable(other, world.tmp, cite) is None


def test_kernelforge_s_profiler_and_knowledge_bases_are_off_unless_the_call_names_them(world):
    rc, _, calls = world.run("S2")
    assert rc == 0
    for flag in ("--no-kb-warmstart", "--no-experience-kb", "--no-profiling"):
        assert flag in calls[0]

    fresh = world.tmp / "profiled"
    argv = [a if a != str(world.ws) else str(fresh) for a in world.argv("S2")] + ["--profiling", "--kb-warmstart"]
    assert subprocess.run(argv, env=world.env, capture_output=True, text=True, timeout=120).returncode == 0
    call = (fresh.parent / "calls.log").read_text().splitlines()[-1]
    assert "--no-profiling" not in call and "--no-kb-warmstart" not in call and "--no-experience-kb" in call


def test_a_new_attempt_is_given_the_task_s_program_as_it_is_then(world):
    """What a turn wrote into the task's ``program.md`` after a forge (why it lost) reaches the next attempt's
    campaign, in a commit: KernelForge reads the workspace's file, and refuses an uncommitted change to it."""
    given = lambda: (world.ws.parent / "program.given").read_text()  # noqa: E731

    def commits():
        return subprocess.run(
            ["git", "log", "--format=%s", "--", "program.md"], cwd=world.ws, capture_output=True, text=True
        ).stdout.splitlines()

    world.run("S2")
    assert given() == "# the region\n" and len(commits()) == 1

    review = "# the region\n\n## What the last attempt found\nslower than the served path at M8\n"
    (world.task / "program.md").write_text(review)
    # S3 reads the campaign S2 ran: nothing runs, and the workspace is as that campaign left it.
    rc, _, calls = world.run("S3", gate={"measure": "speedup", "min": 3.0})
    assert rc == 0 and len(calls) == 1 and (world.ws / "program.md").read_text() == "# the region\n"

    # A new attempt of S3: its campaign is given the review, committed.
    rc, report, calls = world.run("S3", gate={"measure": "speedup", "min": 3.0}, FAKE_KF_TIMES="2.0,1.6")
    assert rc == 0 and len(calls) == 2 and report["measured"]["speedup_total"] == 2.5
    assert given() == review and (world.ws / "program.md").read_text() == review
    assert commits()[0] == "forge task: program.md as the reference stage has it now" and len(commits()) == 2

    # A third attempt with the same program, and one whose task has lost it: the workspace's stays, with no commit.
    assert world.run("S3", gate={"measure": "speedup", "min": 3.0}, FAKE_KF_TIMES="1.6,1.5")[0] == 0
    (world.task / "program.md").unlink()
    assert world.run("S3", gate={"measure": "speedup", "min": 3.0}, FAKE_KF_TIMES="1.5,1.4")[0] == 0
    assert given() == review and len(commits()) == 2


def test_a_note_a_turn_wrote_into_the_workspace_s_program_reaches_the_next_attempt(world):
    """Where a real S3 turn wrote why its forge lost: into the workspace's ``program.md``, the file KernelForge
    reads, in a commit of its own. The task's file had not changed, and an adapter that replaced the workspace's
    whenever the two differed wrote the note away with the older text before the next campaign began."""
    given = lambda: (world.ws.parent / "program.given").read_text()  # noqa: E731

    def commits():
        return subprocess.run(
            ["git", "log", "--format=%s", "--", "program.md"], cwd=world.ws, capture_output=True, text=True
        ).stdout.splitlines()

    again = {"measure": "speedup", "min": 3.0}
    world.run("S2")
    world.run("S3", gate=again)  # reads the campaign S2 ran

    # Committed by the turn, in the workspace.
    note = "# the region\n\n## S3 attempt 1: what the second forge starts from\nslower at M8\n"
    (world.ws / "program.md").write_text(note)
    subprocess.run(
        ["git", "commit", "-qam", "S3 attempt 1: leads for attempt 2"], cwd=world.ws, env=world.env, check=True
    )
    rc, _, calls = world.run("S3", gate=again, FAKE_KF_TIMES="2.0,1.6")
    assert rc == 0 and len(calls) == 2 and given() == note and (world.ws / "program.md").read_text() == note
    assert not [c for c in commits() if c.startswith("forge task: program.md")], "the task's was not put over it"

    # Left uncommitted by a turn: kept in a commit of its own; anything else a turn changed there is put back.
    more = note + "and at M16\n"
    (world.ws / "program.md").write_text(more)
    (world.ws / "attn_kernel.py").write_text("what a turn left in the forge's kernel\n")
    rc, _, _ = world.run("S3", gate=again, FAKE_KF_TIMES="1.6,1.5")
    assert rc == 0 and given() == more
    assert commits()[0] == "forge note: what a turn wrote into the workspace's program.md"
    assert "what a turn left" not in (world.ws / "attn_kernel.py").read_text()

    # The task's own file changed since it was last taken: it is the one the skill names, and it wins.
    (world.task / "program.md").write_text("# the region, as its reference stage rewrote it\n")
    rc, _, _ = world.run("S3", gate=again, FAKE_KF_TIMES="1.5,1.4")
    assert rc == 0 and given() == "# the region, as its reference stage rewrote it\n"
    assert commits()[0] == "forge task: program.md as the reference stage has it now"


def test_a_program_that_cannot_be_committed_does_not_end_the_attempt_or_lose_the_kernel(world):
    """The program is renewed after the finished campaign was set aside. A commit that fails there (a hook, a full
    disk) must leave the attempt running on the earlier text: a call that died would leave no mark, and the next one
    would start over from the reference stage's kernel."""
    world.run("S2")
    best = (world.ws / "attn_kernel.py").read_text()
    assert "# forged" in best
    hook = world.ws / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text("#!/bin/sh\necho no commits here >&2\nexit 1\n")
    hook.chmod(0o755)
    (world.task / "program.md").write_text("# the region\n\n## What the last attempt found\nlost at M8\n")
    world.run("S3", gate={"measure": "speedup", "min": 3.0})  # reads the campaign S2 ran

    # A new attempt of S3, whose campaign keeps nothing (so the stand-in commits nothing itself).
    rc, report, calls = world.run(
        "S3", gate={"measure": "speedup", "min": 3.0}, FAKE_KF="nokeep", FAKE_KF_TIMES="2.0,1.9"
    )

    assert rc == 0 and len(calls) == 2 and "--kernel" in calls[1], "the attempt ran, from the forge's kernel"
    assert (world.ws.parent / "program.given").read_text() == "# the region\n", "on the earlier text"
    assert (world.ws / "attn_kernel.py").read_text() == best and report["measured"]["speedup_total"] == 2.0
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=world.ws, capture_output=True, text=True
    ).stdout
    assert changed == "", "nothing is left staged or changed for KernelForge to refuse"

    # The commit failed once. With what stopped it gone, the next attempt is given the task's text: the failed
    # attempt did not count as having taken it.
    hook.unlink()
    rc, report, calls = world.run(
        "S3", gate={"measure": "speedup", "min": 3.0}, FAKE_KF="nokeep", FAKE_KF_TIMES="2.0,1.9"
    )
    assert rc == 0 and len(calls) == 3
    assert "lost at M8" in (world.ws.parent / "program.given").read_text(), "the note reached the next attempt"


def test_a_call_that_ran_a_campaign_says_what_it_cost_and_a_call_that_read_one_does_not(world):
    usage = {
        "input_tokens": 1000,
        "output_tokens": 20000,
        "cache_creation_input_tokens": 50000,
        "cache_read_input_tokens": 200000,
        "total_cost_usd": 1.234567,
        "calls": 5,
        "cost_available": True,
        "cost_source": "provider",
        "by_role": {"implementer": {"calls": 2}},
        "updated_at": "2026-01-01",
    }
    rc, report, _ = world.run("S2", FAKE_KF_USAGE=json.dumps(usage))

    assert rc == 0 and report["cost"] == {
        "calls": 5,
        "input_tokens": 1000,
        "output_tokens": 20000,
        "cache_creation_input_tokens": 50000,
        "cache_read_input_tokens": 200000,
        "usd": 1.2346,
        "source": "provider",
    }
    assert "read" not in report  # this call ran the campaign

    rc, report, calls = world.run("S3", gate={"measure": "speedup", "min": 1.5})  # reads the campaign S2 ran

    assert rc == 0 and len(calls) == 1 and "cost" not in report
    assert report["read"] is True  # and says so: it forged nothing


def test_a_cost_kernelforge_does_not_know_is_not_a_dollar_figure_and_no_usage_file_is_no_cost(world):
    rc, report, _ = world.run(
        "S2",
        FAKE_KF_USAGE=json.dumps(
            {"calls": 4, "output_tokens": 900, "total_cost_usd": 0.0, "cost_available": False, "input_tokens": True}
        ),
    )

    assert rc == 0 and report["cost"] == {"calls": 4, "output_tokens": 900}

    rc, report, _ = world.run("S2")  # a new attempt, whose campaign wrote no usage file

    assert rc == 0 and "cost" not in report


def test_the_task_s_program_names_the_backend_and_the_environment_s_wins(world):
    (world.task / "program.md").write_text("# the region\n\n**GPU**: gfx950 · **Backend**: Triton · SNR 40 dB\n")
    _, _, calls = world.run("S2")
    assert "--kernel-backend triton" in calls[0]

    shutil.rmtree(world.ws.parent)
    world.ws.parent.mkdir()
    _, _, calls = world.run("S2", FORGE_KERNEL_BACKEND="flydsl")  # the variable's value goes on as the flag:
    assert "--kernel-backend flydsl" in calls[0]  # not every KernelForge reads the variable
    assert "triton" not in calls[0]

    shutil.rmtree(world.ws.parent)
    world.ws.parent.mkdir()
    _, _, calls = world.run("S2", FORGE_KERNEL_BACKEND="  ")  # a blank variable names none: the task's
    assert "--kernel-backend triton" in calls[0]

    shutil.rmtree(world.ws.parent)
    world.ws.parent.mkdir()
    (world.task / "program.md").write_text("# the region\n")  # none named: KernelForge infers it
    _, _, calls = world.run("S2")
    assert "--kernel-backend" not in calls[0]

    shutil.rmtree(world.ws.parent)
    world.ws.parent.mkdir()
    _, _, calls = world.run("S2", FORGE_KERNEL_BACKEND="flydsl")  # the variable alone, with none in the task
    assert "--kernel-backend flydsl" in calls[0]

    shutil.rmtree(world.ws.parent)
    world.ws.parent.mkdir()
    _, _, calls = world.run("S2", FORGE_KERNEL_BACKEND=" Triton ")  # lower-cased and stripped, as the task's is
    assert "--kernel-backend triton" in calls[0] and "Triton" not in calls[0]


def test_a_start_that_failed_does_not_leave_kernelforge_s_lock_in_the_task_s_commit(world):
    rc, report, _ = world.run("S2", FAKE_KF="lock")
    assert rc == 1 and report is None and (world.ws / "forge_experiments" / "workspace.lock").exists()

    rc, report, calls = world.run("S2")  # the lane's second forge of the item

    assert rc == 0 and report["measured"]["snr_db"] == 41.0 and len(calls) == 2
    tracked = subprocess.run(["git", "ls-files"], cwd=world.ws, capture_output=True, text=True).stdout.split()
    assert "attn_kernel.py" in tracked and not [f for f in tracked if f.startswith("forge_experiments")]


def test_a_campaign_that_was_cut_is_resumed(world):
    exp = world.ws / "forge_experiments"
    exp.mkdir(parents=True)
    (exp / "run_state.json").write_text("{}")
    (exp / ".gitignore").write_text("*\n")  # KernelForge keeps its own directory out of the workspace's git
    (world.ws / "attn_kernel.py").write_text("def kernel(): ...\n")
    for args in (("init", "-q"), ("add", "-A"), ("commit", "-qm", "task")):
        subprocess.run(["git", *args], cwd=world.ws, env=world.env, check=True)

    (world.ws / "program.md").write_text("# the region\n")
    for args in (("add", "program.md"), ("commit", "-qm", "program")):
        subprocess.run(["git", *args], cwd=world.ws, env=world.env, check=True)
    (world.task / "program.md").write_text("# the region, written again\n")

    rc, report, calls = world.run("S2")

    assert rc == 0 and "--resume" in calls[0] and "--kernel" not in calls[0] and report["measured"]["snr_db"] == 41.0
    # It goes on with what it was started with: the task's newer program is for a new attempt, not for this one.
    assert (world.ws / "program.md").read_text() == "# the region\n"


def test_nothing_kept_is_still_a_report_which_the_gate_then_fails(world):
    rc, report, calls = world.run("S2", FAKE_KF="nokeep")

    assert rc == 0 and report["measured"]["improved"] is False and "snr_db" not in report["measured"]
    assert report["measured"]["speedup"] == 1.0 and "kept no kernel" in report["summary"]
    # The gate's `snr_db` is the kept kernel's: with none kept it has no value, which is not a name nobody fills.
    assert "`snr_db` has no value" in report["summary"] and "not one this adapter fills" not in report["summary"]


def test_a_driver_that_does_not_know_the_negative_control_did_not_fire_it(world):
    (world.task / "driver.py").write_text(
        "\n".join(("import sys", "if len(sys.argv) > 1:", "    sys.exit(2)", "print('SNR: 45.0 dB')", ""))
    )

    rc, report, _ = world.run("S2")

    assert rc == 0 and report["measured"]["negative_control_fired"] is False


def test_the_speedup_is_kernelforge_s_own_score_not_the_ratio_of_the_raw_times(world):
    rc, report, _ = world.run("S3", gate={"measure": "saved_pct", "min": 5}, FAKE_KF_SCORE="1.25")

    assert rc == 0 and report["measured"]["speedup"] == 1.25 and report["measured"]["saved_pct"] == 20.0
    assert report["measured"]["baseline_ms"] == 4.0 and report["measured"]["best_ms"] == 2.0  # still said


def test_a_gate_measure_the_adapter_cannot_fill_is_said(world):
    rc, report, _ = world.run("S3", gate={"measure": "gap_share", "min": 0.5})

    assert rc == 0 and "`gap_share` is not one this adapter fills" in report["summary"]


def test_every_name_a_report_holds_is_one_the_adapter_declares(world):
    """``FLAGS``, ``MEASURES`` and ``CASE_MEASURES`` are what arbor.stages reads: a name the report holds and they
    leave out would be taken for the turn's own measure, or for a flag the driver must print."""
    from arbor.forge_adapters import kernelforge as kf

    world.run("S2")
    world.run("S3", gate={"measure": "speedup", "min": 3.0})  # reads S2's campaign
    _, report, _ = world.run("S3", gate={"measure": "speedup", "min": 3.0}, FAKE_KF_TIMES="2.0,1.6")
    got = report["measured"]
    assert "speedup_total" in got and "case_ms.M8" in got
    assert [k for k in got if k not in kf.FLAGS and not kf.fills(k)] == []


CHECKING = (
    DRIVER
    + """    from pathlib import Path
    kept = "# forged" in Path("attn_kernel.py").read_text() and "# later" not in Path("attn_kernel.py").read_text()
    print("check: topk_identical", kept)
    print("check: topk_identical True")
"""
)


def test_a_required_flag_beyond_the_adapter_s_is_the_driver_s_named_check_on_the_kept_kernel(world):
    (world.task / "driver.py").write_text(CHECKING)
    topk = {"require": ["correct", "negative_control_fired", "topk_identical"]}

    # The session ends on a later candidate: the check runs on the kernel it kept, and every case's line is AND-ed.
    rc, report, _ = world.run("S2", gate=topk, FAKE_KF_LATER="1")
    assert rc == 0 and report["measured"]["topk_identical"] is True and "driver" not in report["summary"]
    assert not (world.ws.parent / "workspace.checks").exists()

    shutil.rmtree(world.ws)
    (world.task / "driver.py").write_text(CHECKING.replace("kept = ", "kept = not "))
    assert world.run("S2", gate=topk)[1]["measured"]["topk_identical"] is False

    shutil.rmtree(world.ws)
    (world.task / "driver.py").write_text(DRIVER)
    rc, report, _ = world.run("S2", gate=topk)
    assert rc == 0 and "topk_identical" not in report["measured"]
    assert "printed no `check: <name> True|False` line for `topk_identical`" in report["summary"]

    # True for the first case, then the driver fails: the cases after it were never checked.
    shutil.rmtree(world.ws)
    (world.task / "driver.py").write_text(CHECKING + "    raise SystemExit(3)\n")
    rc, report, _ = world.run("S2", gate=topk)
    assert rc == 0 and "topk_identical" not in report["measured"]
    assert "the task driver ended with status 3 on the kept kernel" in report["summary"]
    assert not (world.ws.parent / "workspace.checks").exists()

    # An exception in the driver after a True line: status 1.
    shutil.rmtree(world.ws)
    (world.task / "driver.py").write_text(CHECKING + "    raise RuntimeError('the second case')\n")
    rc, report, _ = world.run("S2", gate=topk)
    assert rc == 0 and "topk_identical" not in report["measured"]
    assert "the task driver ended with status 1 on the kept kernel" in report["summary"]


def test_a_gate_that_requires_only_the_adapter_s_flags_never_runs_the_driver_s_checks(world):
    ran = world.tmp / "checked"
    (world.task / "driver.py").write_text(CHECKING + f"    Path({str(ran)!r}).touch()\n")

    _, report, _ = world.run("S2")
    assert "topk_identical" not in report["measured"] and not ran.exists()
    shutil.rmtree(world.ws)
    world.run("S2", gate={"require": ["correct", "negative_control_fired", "topk_identical"]})
    assert ran.exists(), "the same driver, when a gate needs its checks"


def test_kernelforge_s_failure_and_a_task_it_cannot_start_from_leave_no_report(world):
    rc, report, _ = world.run("S2", FAKE_KF="fail")
    assert rc == 1 and report is None

    (world.task / "driver.py").unlink()
    rc, report, _ = world.run("S2")
    assert rc == 2 and report is None


def test_sigterm_ends_kernelforge_too(world):
    proc = subprocess.Popen(
        world.argv("S2"), env={**world.env, "FAKE_KF": "sleep"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    pid_file = world.ws.parent / "kf.pid"
    # The stand-in makes the file and then writes its PID into it: a file that is there may still be empty (it was,
    # once, on a loaded machine). So the wait is for the PID, not for the file.
    written, end = "", time.time() + 30
    while not written and time.time() < end:
        time.sleep(0.1)
        written = pid_file.read_text().strip() if pid_file.exists() else ""
    child = int(written)

    proc.send_signal(signal.SIGTERM)

    assert proc.wait(timeout=90) == 143 and (world.ws / ".stop").exists()
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


def test_the_default_command_runs_the_adapter_through_arbor_s_forge(world, monkeypatch, tmp_path):
    session = tmp_path / "sessions" / "s"
    (session / "iter_3").mkdir(parents=True)
    for name in ("attn_kernel.py", "driver.py"):
        (session / "iter_3" / name).write_text((world.task / name).read_text())
    for k, v in world.env.items():
        if k.startswith("GIT_") or k == "PYTHONPATH":
            monkeypatch.setenv(k, v)
    monkeypatch.setattr(forge, "POLL_S", 0.05)
    config = {"docker_container": HOST}
    item = {
        "id": "m-attn.s2",
        "stage": "S2",
        "gate": {"measure": "snr_db", "min": 30, "require": ["negative_control_fired"]},
        "forge_task": {
            "reference": "m-attn.s1",
            "iteration": 3,
            "artifacts": ["iter_3/attn_kernel.py", "iter_3/driver.py"],
        },
    }

    assert forge.usable(config) is None
    out = forge.run(forge.Pass(config, session, 4), item, card=0, bound_s=120)

    assert out["status"] == "done", out
    assert out["measured"]["snr_db"] == 41.0 and out["measured"]["negative_control_fired"] is True
    assert "read" not in out and "read" not in forge.record(session, "m-attn.s2")
    # The rewrite's S3 would only read that campaign; its S2 again would forge; a command of the config's own may too.
    s3 = {**item, "id": "m-attn.s3", "stage": "S3"}
    assert forge.reads(config, session, s3) and not forge.reads(config, session, item)
    assert not forge.reads({**config, "forge": {"command": "x {report}"}}, session, s3)
    # The default command with the adapter's flags is still Arbor's adapter: a profiled campaign's S3 reads too,
    # and the forge is asked for where the campaign's work runs.
    flagged = {**config, "forge": {"command": forge.DEFAULT_COMMAND + " --kb-warmstart"}}
    assert forge.reads(flagged, session, s3) and not forge.reads(flagged, session, item)
    monkeypatch.setattr(forge, "quiet", lambda *_a, **_k: 1)
    assert "KernelForge is not installed" in forge.usable(flagged)
    assert forge.usable({**config, "forge": {"command": "x {report}"}}) is None
    assert not forge.reads(config, session, {**s3, "forge_task": {"reference": "m-other.s1"}})
    # Asked with the map's item alone, before any task is built (the estimate, the lane's rule for a forge that
    # waits): the rewrite's directory is found through the item it comes after, whose forge's record names it.
    bare = {"id": "m-attn.s3", "stage": "S3", "after": ["m-attn.s2"]}
    assert forge.reads(config, session, bare)
    assert not forge.reads(config, session, {**bare, "after": ["m-attn.s1"]})  # no forge of that item
    assert not forge.reads(config, session, {**bare, "after": []})
    assert not forge.reads(config, session, {"id": "m-attn.s2", "stage": "S2", "after": ["m-attn.s1"]})
    # And when that S3 is run, the result and the record say that it read: no forge worked in that call.
    read = forge.run(
        forge.Pass(config, session, 5), {**s3, "gate": {"measure": "speedup", "min": 1.5}}, card=0, bound_s=120
    )
    assert read["status"] == "done" and read["read"] is True and forge.record(session, "m-attn.s3")["read"] is True
    assert not forge.reads(config, session, bare)  # it is reported now: asked again, it would forge
    monkeypatch.delenv("PYTHONPATH")
    assert "KernelForge is not installed" in forge.usable(config)


def _stdout(world, argv, **more):
    done = subprocess.run(argv, env={**world.env, **more}, capture_output=True, text=True, timeout=120)
    log = Path(argv[argv.index("--workspace") + 1]).parent / "calls.log"  # the stand-in writes it beside the workspace
    return done.returncode, done.stdout, (log.read_text().splitlines() if log.exists() else [])


def test_a_start_refuses_a_flag_the_adapter_does_not_take_and_a_profile_that_cannot_run():
    """KernelForge profiles only a call of MORE than two hours, and the adapter is told ten minutes less than
    ``forge.minutes``: at 130 it gets exactly two, and ran static-only without a word. The start says so."""
    cmd = forge.DEFAULT_COMMAND
    assert forge.refusals({"forge": {"command": cmd + " --profiling", "minutes": 131}}) == []
    assert forge.refusals({"forge": {"command": cmd + " --kb-warmstart --experience-kb"}}) == []
    for minutes in ({"minutes": 130}, {}):
        [why] = forge.refusals({"forge": {"command": cmd + " --profiling", **minutes}})
        assert "--profiling" in why and "131 or more" in why, why
    [why] = forge.refusals({"forge": {"command": cmd + " --profilng", "minutes": 200}})
    assert "'--profilng'" in why and "does not take" in why
    assert forge.refusals({"forge": {"command": "bash my_forge.sh {report} --anything"}}) == [], "its own command"


def test_a_profiled_call_of_two_hours_or_less_says_it_runs_static_only(world):
    def fresh(name, minutes):
        swapped = {str(world.ws): str(world.tmp / name), "90": minutes}
        return [swapped.get(a, a) for a in world.argv("S2")] + ["--profiling"]

    rc, out, calls = _stdout(world, fresh("two", "120"))
    assert rc == 0 and "runs static-only" in out and "--max-hours 2.00" in calls[-1]
    assert "--no-profiling" not in calls[-1], "the flag is still passed on: KernelForge decides"
    rc, out, calls = _stdout(world, fresh("more", "121"))
    assert rc == 0 and "static-only" not in out and "--max-hours 2.02" in calls[-1]
    rc, out, _ = _stdout(world, world.argv("S2"))
    assert rc == 0 and "static-only" not in out, "without the flag there is nothing to say"
    # An abbreviation of a flag is refused like a typo, before the workspace is made.
    abbr = [{str(world.ws): str(world.tmp / "abbr")}.get(a, a) for a in world.argv("S2")]
    assert "--report" in abbr and "--workspace" in abbr, "a whole argv: only the abbreviation is wrong with it"
    done = subprocess.run(abbr + ["--prof"], env=world.env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 2 and "--prof" in done.stderr and not (world.tmp / "abbr").exists(), done.stderr


def test_the_negative_control_of_a_later_attempt_is_held_to_s2_s_bar(world):
    """A control whose SNR sits between 30 and S2's minimum fires only against S2's bar. An S3 that forges again
    has a gate on speed: its control is still judged at S2's."""
    (world.task / "driver.py").write_text(
        DRIVER.replace('    print("allclose: False")\n', "").replace("SNR: 3.0 dB", "SNR: 38.0 dB")
    )
    speed = {"measure": "speedup", "min": 3.0, "require": ["negative_control_fired"]}
    world.run("S2", gate={"measure": "snr_db", "min": 45, "require": ["negative_control_fired"]})
    rc, report, _ = world.run("S3", gate=speed)  # reads S2's campaign
    assert rc == 0 and report["measured"]["negative_control_fired"] is True
    rc, report, calls = world.run("S3", gate=speed, FAKE_KF_TIMES="2.0,1.6")
    assert rc == 0 and len(calls) == 2 and report["measured"]["negative_control_fired"] is True


def test_every_campaign_says_its_threshold_and_a_memo_that_holds_none_is_not_used(world):
    """The bar of a later campaign comes from a file in the workspace, which a turn and KernelForge's agent can
    reach. What is no threshold there (a string, NaN, a negative number) is said and not passed on."""
    speed = {"measure": "speedup", "min": 3.0}
    world.run("S2", gate={"measure": "snr_db", "min": 45.5, "require": ["negative_control_fired"]})
    world.run("S3", gate=speed)
    memo = world.ws / ".git" / "arbor_forge_task.json"
    rc, out, calls = _stdout(world, world.argv("S3", gate=speed), FAKE_KF_TIMES="2.0,1.9")
    assert rc == 0 and "--snr-threshold 45.5 " in calls[-1] + " ", calls[-1]
    assert "the SNR threshold of this campaign is 45.5: the rewrite's earlier gate" in out
    for n, bad in enumerate(('"45"', "NaN", "-1e9", "0", "true")):
        kept = json.loads(memo.read_text())
        memo.write_text('{"kernel": %s, "snr_threshold": %s}' % (json.dumps(kept["kernel"]), bad))
        rc, out, calls = _stdout(world, world.argv("S3", gate=speed), FAKE_KF_TIMES=f"1.{8 - n},1.{7 - n}")
        assert rc == 0 and "--snr-threshold" not in calls[-1], (bad, calls[-1])
        assert "which is no threshold" in out and "KernelForge's own SNR threshold" in out, (bad, out)
    kept = json.loads(memo.read_text())
    memo.write_text(json.dumps({"kernel": kept["kernel"]}))
    rc, out, calls = _stdout(world, world.argv("S3", gate=speed), FAKE_KF_TIMES="1.2,1.1")
    assert rc == 0 and "--snr-threshold" not in calls[-1] and "no gate of this rewrite has set one" in out


def _adapter(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, ADAPTER)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    return adapter


def test_the_plan_s_first_snr_bar_handed_over_with_the_item_goes_ahead_of_the_memo(world):
    """The memo is a file of the forge's workspace, where a turn and KernelForge's agent can write. The lane reads
    the rewrite's first SNR gate from the pinned plan and hands it over with the item (``rewrite_snr_db``): a memo
    altered to 10 runs at 45, and holds 45 again after."""
    speed = {"measure": "speedup", "min": 3.0}
    world.run("S2", gate={"measure": "snr_db", "min": 45, "require": ["negative_control_fired"]})
    world.run("S3", gate=speed)
    memo = world.ws / ".git" / "arbor_forge_task.json"

    def later(times, **carried):
        argv = world.argv("S3", gate=speed)
        item = Path(argv[argv.index("--item") + 1])
        item.write_text(json.dumps({**json.loads(item.read_text()), **carried}))
        memo.write_text(json.dumps({**json.loads(memo.read_text()), "snr_threshold": 10}))
        return _stdout(world, argv, FAKE_KF_TIMES=times)

    rc, out, calls = later("2.0,1.9", rewrite_snr_db=45)
    assert rc == 0 and "--snr-threshold 45.0 " in calls[-1] + " ", calls[-1]
    assert "the SNR threshold of this campaign is 45.0: the rewrite's first SNR gate, in the pinned plan" in out
    assert json.loads(memo.read_text())["snr_threshold"] == 45.0, "and the memo is set right"
    # What is no bar in the item is not used, and an item without one runs as before: on the memo's.
    for n, bad in enumerate(("45", float("nan"), -1, True)):
        rc, out, calls = later(f"1.{8 - n},1.{7 - n}", rewrite_snr_db=bad)
        assert rc == 0 and "--snr-threshold 10.0 " in calls[-1] + " ", (bad, calls[-1])
        assert "the rewrite's earlier gate, kept in the workspace's memo" in out
    rc, out, calls = later("1.2,1.1")
    assert rc == 0 and "--snr-threshold 10.0 " in calls[-1] + " "
    # An item whose own gate measures SNR is held to that gate, as it always was.
    own = {"gate": {"measure": "snr_db", "min": 50}, "rewrite_snr_db": 45}
    assert _adapter("kernelforge_adapter_bar").threshold_from(world.ws, own) == (50.0, "the item's own gate")


def test_a_later_stage_whose_own_snr_gate_is_lower_is_held_to_the_plan_s_first(world):
    """A stage after the first may ask for more than it did, and not for less. With S2 at 45 and an S3 whose own
    gate is an SNR of 30, that S3 ran at 30 and could keep a kernel S2 would have failed. The greater of the two
    is the threshold, the negative control is judged at it, and the memo records it."""
    (world.task / "driver.py").write_text(
        DRIVER.replace('    print("allclose: False")\n', "").replace("SNR: 3.0 dB", "SNR: 38.0 dB")
    )
    world.run("S2", gate={"measure": "snr_db", "min": 45, "require": ["negative_control_fired"]})
    world.run("S3", gate={"measure": "speedup", "min": 3.0})
    argv = world.argv("S3", gate={"measure": "snr_db", "min": 30, "require": ["negative_control_fired"]})
    item = Path(argv[argv.index("--item") + 1])
    item.write_text(json.dumps({**json.loads(item.read_text()), "rewrite_snr_db": 45}))
    rc, out, calls = _stdout(world, argv, FAKE_KF_TIMES="2.0,1.6")
    assert rc == 0 and "--snr-threshold 45.0 " in calls[-1] + " ", calls[-1]
    assert (
        "the SNR threshold of this campaign is 45.0: the rewrite's first SNR gate, in the pinned plan, which "
        "is above the item's own"
    ) in out
    report = json.loads(Path(argv[argv.index("--report") + 1]).read_text())
    assert report["measured"]["negative_control_fired"] is True, "a control at 38 dB fires against 45, not against 30"
    assert json.loads((world.ws / ".git" / "arbor_forge_task.json").read_text())["snr_threshold"] == 45.0
    adapter = _adapter("kernelforge_adapter_larger")
    assert adapter.threshold_from(world.ws, {"gate": {"measure": "snr_db", "min": 50}, "rewrite_snr_db": 45}) == (
        50.0,
        "the item's own gate",
    ), "a stage may ask for more"
    assert adapter.threshold_from(world.ws, {"gate": {"measure": "snr_db", "min": 45}, "rewrite_snr_db": 45}) == (
        45.0,
        "the item's own gate",
    )


def test_the_module_and_the_adapter_state_the_same_least_and_the_same_profile_floor():
    adapter = _adapter("kernelforge_adapter_least")
    assert forge.ADAPTER_LEAST_MINUTES == adapter.LEAST_MINUTES
    assert forge.PROFILE_OVER_HOURS == adapter.PROFILE_OVER_HOURS
    assert (
        forge.least_minutes({"forge": {"command": forge.DEFAULT_COMMAND + " --profiling", "minutes": 200}})
        == adapter.PROFILE_OVER_HOURS * 60 + 1
    )


def test_a_program_deleted_in_the_workspace_is_put_back_and_not_kept_as_a_note(world):
    again = {"measure": "speedup", "min": 3.0}
    world.run("S2")
    world.run("S3", gate=again)
    (world.ws / "program.md").unlink()
    rc, _, calls = world.run("S3", gate=again, FAKE_KF_TIMES="2.0,1.6")
    assert rc == 0 and (world.ws / "program.md").read_text() == "# the region\n"
    assert "--program-md-file" in calls[-1]
    log = subprocess.run(
        ["git", "log", "--format=%s", "--", "program.md"], cwd=world.ws, capture_output=True, text=True
    ).stdout
    assert "forge note" not in log, "a deletion is not what a turn wrote"


def test_a_note_in_both_files_and_then_in_the_workspace_s_only_reaches_the_next_attempt(world):
    """A turn that writes one note into both files leaves them equal, with no commit of the task's. A note the
    next turn adds to the workspace's only must not be taken for a change of the task's and written away."""
    given = lambda: (world.ws.parent / "program.given").read_text()  # noqa: E731
    again = {"measure": "speedup", "min": 3.0}
    world.run("S2")
    world.run("S3", gate=again)
    both = "# the region\n\nnote one\n"
    for path in (world.task / "program.md", world.ws / "program.md"):
        path.write_text(both)
    subprocess.run(["git", "commit", "-qam", "S3 attempt 1: a note"], cwd=world.ws, env=world.env, check=True)
    assert world.run("S3", gate=again, FAKE_KF_TIMES="2.0,1.8")[0] == 0 and given() == both
    more = both + "note two\n"
    (world.ws / "program.md").write_text(more)
    assert world.run("S3", gate=again, FAKE_KF_TIMES="1.8,1.6")[0] == 0 and given() == more


def test_a_note_left_before_a_call_that_died_reaches_the_attempt_that_follows(world):
    """The call that set the finished campaign aside died before KernelForge began. A note a turn had left
    uncommitted in the workspace's program.md is kept before the workspace's files are put back."""
    given = lambda: (world.ws.parent / "program.given").read_text()  # noqa: E731
    again = {"measure": "speedup", "min": 3.0}
    world.run("S2")
    world.run("S3", gate=again)
    (world.ws / "forge_experiments").rename(world.ws / "forge_experiments.attempt1")
    note = "# the region\n\nwhy the first forge lost\n"
    (world.ws / "program.md").write_text(note)
    rc, _, calls = world.run("S3", gate=again, FAKE_KF_TIMES="2.0,1.6")
    assert rc == 0 and len(calls) == 2 and given() == note

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The Arbor launcher's own contract: the workspace it lays out, the root measured once for the reference and Arbor's
bar, the time it leaves Arbor, what it tells Arbor, the spend it reads back and the session it runs in."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hyperloom_multibranch.training.arbor import (
    FINAL_MARGIN_SECONDS,
    SPEND_FILE,
    arbor_config,
    arbor_seconds,
    arbor_spend,
    flatten_checkout,
    measure_root,
)
from hyperloom_multibranch.training.backends import MEGATRON
from hyperloom_multibranch.training.runner import LAUNCH_FILE, Runner, RunnerConfig, transport_of

FAKE_BENCH = Path(__file__).with_name("fake_bench.sh")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _repo(path: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    _git(path, "init", "-q")
    _git(path, "add", "-A")
    _git(path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c")


def test_the_workspace_holds_every_repository_s_tracked_files_and_nothing_else(tmp_path):
    checkout = tmp_path / "checkout"
    _repo(checkout, {"primus/step.py": "x = 1\n", ".gitignore": "output/\n"})
    _repo(checkout / "third_party" / "Megatron-LM", {"megatron/core.py": "y = 1\n"})
    (checkout / "output").mkdir()
    (checkout / "output" / "log.txt").write_text("ignored\n")
    (checkout / ".rgpu.yaml").write_text("name: p\n")
    root = flatten_checkout(checkout, tmp_path / "ws", ["third_party/Megatron-LM"])
    ws = tmp_path / "ws"
    assert _git(ws, "rev-parse", "HEAD") == root
    assert sorted(_git(ws, "ls-files").splitlines()) == [
        ".gitignore",
        LAUNCH_FILE,
        "primus/step.py",
        "third_party/Megatron-LM/megatron/core.py",
    ]
    assert (ws / ".rgpu.yaml").is_file() and not _git(ws, "status", "--short")
    assert json.loads((ws / LAUNCH_FILE).read_text()) == {"overrides": "", "envs": {}}


def test_the_root_is_measured_once_for_the_reference_and_the_bar(tmp_path, monkeypatch):
    for key in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(key, "t")
    for key in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(key, "t@t")
    tree = tmp_path / "tree"
    _repo(tree, {"primus/step.py": "x = 1\n"})
    bench = tmp_path / "bench"
    bench.mkdir()
    shutil.copy(FAKE_BENCH, bench / "bench.sh")
    config = RunnerConfig("primus", "", "", "s", str(bench), _git(tree, "rev-parse", "HEAD"))
    reference, measured = measure_root(
        Runner(config, transport_of(config, tmp_path), tmp_path), tree, tmp_path / "root"
    )
    assert measured["runs"] == [17584.0] * 3 and measured["mean"] == 17584.0
    assert measured["bar_pct"] == 2.0, "no spread: the training rule's floor"
    assert measured["perf_seconds"] > 0 and measured["loss_seconds"] > 0
    assert reference.curve[1] == pytest.approx(12.28918) and set(reference.spread.values()) == {0.0}


def test_arbor_gets_what_the_budget_leaves_after_the_setup_and_the_final_check():
    root = {"perf_seconds": 500.0, "loss_seconds": 700.0}
    final = 6 * 500 + 700 + FINAL_MARGIN_SECONDS
    assert arbor_seconds(7 * 3600, 7200, root) == 7 * 3600 - 7200 - final
    with pytest.raises(ValueError, match="leaves Arbor no time"):
        arbor_seconds(2 * 3600, 7200, root)


def test_arbor_is_given_the_root_s_baseline_and_bar_and_measures_no_root_of_its_own(tmp_path):
    root = {"mean": 6498.0, "runs": [6497.0, 6499.0, 6498.0], "bar_pct": 2.0, "perf_seconds": 1, "loss_seconds": 1}
    cfg = arbor_config(
        workspace=tmp_path / "ws",
        session=tmp_path / "arbor",
        root="abc",
        seconds=3600,
        backend=MEGATRON,
        validators=tmp_path / "v",
        profile=None,
        goal="g",
        root_measure=root,
    )
    assert cfg["baseline_record"] == {"mean": 6498.0, "runs": [6497.0, 6499.0, 6498.0]}
    assert cfg["opt_objective"] == {"metric": "tokens_per_sec_per_gpu", "direction": "max", "bar_pct": 2.0}
    assert "bar" not in cfg and cfg["component"]["seconds"] == 3600
    assert [d["id"] for d in cfg["component"]["plan"]][:2] == ["m-memory-and-batch", "m-parallel-layout"]


def test_the_spend_is_arbor_s_turns_summed(tmp_path):
    assert arbor_spend(tmp_path) == 0.0
    (tmp_path / SPEND_FILE).write_text(json.dumps({"usd": 1.25}) + "\n" + json.dumps({"usd": 0.5}) + "\n\n")
    assert arbor_spend(tmp_path) == 1.75


def test_the_launcher_detaches_into_a_session_of_its_own(tmp_path):
    log = tmp_path / "s" / "launcher.log"
    script = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "from hyperloom_multibranch.training.arbor import detach\n"
        "caller = os.getsid(0)\n"
        f"if detach(Path({str(log)!r})):\n"
        "    print('detached', os.getsid(0) != caller, flush=True)\n"
    )
    said = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=True)
    assert json.loads(said.stdout)["log"] == str(log)
    deadline = time.monotonic() + 30
    while "detached" not in (log.read_text() if log.is_file() else "") and time.monotonic() < deadline:
        time.sleep(0.1)
    assert log.read_text().strip() == "detached True"
    assert log.with_name("launcher.pid").read_text().strip().isdigit()


def _arbor_session(path: Path, *, reason: str, exhausted: bool, keeps: int) -> Path:
    path.mkdir(parents=True)
    (path / "exit.json").write_text(json.dumps({"reason": reason, "keeps": keeps, "map": {"exhausted": exhausted}}))
    lessons = [
        {"decision": "BASELINE", "metric": 100.0},
        {"decision": "KEEP", "change": "m-fusions: TE fused RoPE", "metric": 103.4},
        {"decision": "REVERT", "change": "m-moe-dispatch: autotune", "metric": 103.0},
    ]
    (path / "session.json").write_text(json.dumps({"lessons": lessons}))
    ledger = [
        {"type": "FACT", "claim": "RoPE runs unfused", "status": "closed"},
        {"type": "DEAD_END", "claim": "Turbo qk-norm RoPE is gfx950 only", "revisit_if": "it gains gfx942"},
        {"type": "UNKNOWN", "claim": "whether the wgrad GEMM is wave-quantized", "status": "open"},
        {"type": "ASSUMPTION", "claim": "split-K pays at S=3", "status": "closed"},
    ]
    (path / "ledger.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in ledger))
    return path


def test_a_round_that_closed_its_plan_says_so_with_its_keeps(tmp_path):
    from hyperloom_multibranch.training.arbor import plan_exhausted

    assert plan_exhausted(_arbor_session(tmp_path / "a", reason="done", exhausted=True, keeps=6)) == (True, 6)
    assert plan_exhausted(_arbor_session(tmp_path / "b", reason="deadline", exhausted=False, keeps=2)) == (False, 2)
    assert plan_exhausted(tmp_path / "none") == (False, 0)


def test_the_next_round_s_notes_carry_the_keeps_the_dead_ends_and_the_open_leads(tmp_path):
    from hyperloom_multibranch.training.arbor import round_notes

    notes = round_notes([_arbor_session(tmp_path / "r1", reason="done", exhausted=True, keeps=1)])
    assert "- m-fusions: TE fused RoPE (103.4)" in notes and "autotune" not in notes
    assert "- Turbo qk-norm RoPE is gfx950 only (revisit if: it gains gfx942)" in notes
    assert "- whether the wgrad GEMM is wave-quantized" in notes
    assert "RoPE runs unfused" not in notes and "split-K pays" not in notes

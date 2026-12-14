# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A cluster for multi-node tests: the fake rgpu on PATH, running the fake bench script on each node in turn, a root
tree and a kept tree beside it (20000 tokens/s/GPU against the fake's 17584), and a runner config naming them."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from hyperloom_multibranch.training.runner import RunnerConfig
from hyperloom_multibranch.training.windows import WindowState

HERE = Path(__file__).parent


def _git(tree: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(tree), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def cluster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    for key, value in (("GIT_AUTHOR_NAME", "t"), ("GIT_AUTHOR_EMAIL", "t@t"), ("GIT_COMMITTER_NAME", "t")):
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "t@t")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rgpu").symlink_to(HERE / "fake_rgpu.py")
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("RGPU_HOME", str(tmp_path / "rgpu"))
    monkeypatch.setenv("FAKE_RGPU_EXEC", "1")
    monkeypatch.setenv("FAKE_FIXTURES", str(HERE / "fixtures"))
    monkeypatch.setenv("HL_ROOT", str(tmp_path / "hl-root"))
    monkeypatch.setattr("hyperloom_multibranch.training.transport.RELEASE_PAUSE", 0)
    monkeypatch.setattr("hyperloom_multibranch.training.windows.RETRY_PAUSE", 0)
    monkeypatch.setattr("hyperloom_multibranch.training.runner.RETRY_PAUSE", 0)
    root = tmp_path / "root"
    (root / "primus").mkdir(parents=True)
    (root / "primus" / "step.py").write_text("x = 1\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "root")
    kept = tmp_path / "kept"
    _git(tmp_path, "clone", "-q", str(root), str(kept))
    (kept / "primus" / "step.py").write_text("x = 2\n")
    (kept / "tps.txt").write_text("20000\n")
    _git(kept, "commit", "-qam", "kept")
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "bench.sh").symlink_to(HERE / "fake_bench.sh")
    config = RunnerConfig("primus", "cluster-b", "", "hyperloom-w1", str(bench), _git(root, "rev-parse", "HEAD"))
    return {
        "root": root,
        "kept": kept,
        "config": config,
        "state": WindowState.at(tmp_path / "state"),
        "home": tmp_path / "rgpu",
    }


@pytest.fixture(autouse=True)
def no_registries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests read no image registry and no pull requests: the prior-art report asks neither."""

    monkeypatch.setattr("hyperloom_multibranch.training.prior.newest_tag", lambda image: "")
    monkeypatch.setattr("hyperloom_multibranch.training.prior.open_prs", lambda repository, files: [])

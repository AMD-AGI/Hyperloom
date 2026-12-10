# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A patch authored against a file an earlier KEEP has since changed is merged in, not refused."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from hyperloom.orchestrator.actions.executors.patching import patch_conflict_merge
from hyperloom.orchestrator.actions.executors.integrate._integrate_apply import _apply_patch_series
from hyperloom.orchestrator.actions.executors._integrate_attempt import IntegrateAttempt
from hyperloom.orchestrator.delivery.change import LANDED_FUZZY, open_window
from hyperloom.orchestrator.actions.executors.patching.patch_conflict_merge import STRATEGY_THREE_WAY

_GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "merge-test",
    "GIT_AUTHOR_EMAIL": "merge-test@local",
    "GIT_COMMITTER_NAME": "merge-test",
    "GIT_COMMITTER_EMAIL": "merge-test@local",
}

_MODULE = "serving_base.py"

_BASE = """def alpha():
    return 1

def beta():
    return 2
"""


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=repo, env={**os.environ, **_GIT_IDENTITY}, capture_output=True, text=True, check=True
    )
    return result.stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "framework"
    repo.mkdir()
    _git(repo, "init", "--initial-branch=main")
    _git(repo, "config", "core.autocrlf", "false")
    (repo / _MODULE).write_text(_BASE, encoding="utf-8")
    _git(repo, "add", _MODULE)
    _git(repo, "commit", "-m", "base")
    return repo


def _authored(repo: Path, name: str, text: str) -> Path:
    """Diff ``text`` against the original file, as a specialist on its own worktree would."""
    (repo / _MODULE).write_text(text, encoding="utf-8")
    patch = repo.parent / f"{name}.patch"
    patch.write_text(_git(repo, "diff"), encoding="utf-8")
    _git(repo, "checkout", "--", _MODULE)
    return patch


def _keep(repo: Path, patch: Path) -> None:
    _git(repo, "apply", str(patch))
    _git(repo, "commit", "-am", f"keep {patch.stem}")


async def _series(tree: Path, patch: Path) -> tuple[IntegrateAttempt, object]:
    attempt = IntegrateAttempt(task_id="integrate-b", specialist_task_id="spec-b", framework_root=tree)
    attempt.window = open_window(patch.parent / "session", "integrate_patch", attempt.task_id)
    series = await _apply_patch_series(attempt, [patch])
    return attempt, series


def _resolver_returning(text: str):
    async def resolve(*_: object) -> str:
        return text

    return lambda: resolve


async def test_a_patch_staled_by_a_kept_neighbour_lands_by_three_way(repo: Path) -> None:
    landed = _authored(repo, "a", _BASE.replace("return 1", "return 10"))
    incoming = _authored(repo, "b", _BASE.replace("return 2", "return 20"))
    _keep(repo, landed)
    assert subprocess.run(["git", "-C", str(repo), "apply", "--check", str(incoming)], check=False).returncode != 0

    attempt, series = await _series(repo, incoming)

    assert series.errors == []
    assert attempt.applied == [incoming]
    assert [(row["patch"], row["strategy"]) for row in attempt.merged_patches] == [(str(incoming), STRATEGY_THREE_WAY)]
    merged = (repo / _MODULE).read_text(encoding="utf-8")
    assert "return 10" in merged and "return 20" in merged
    assert [(write.path, write.op, write.landing) for write in attempt.window.written(repo)] == [
        (_MODULE, "modify", STRATEGY_THREE_WAY)
    ]


async def test_an_overlapping_edit_goes_back_to_its_author(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    landed = _authored(repo, "a", _BASE.replace("return 1", "return alpha_landed()"))
    incoming = _authored(repo, "b", _BASE.replace("return 1", "return alpha_incoming()"))
    _keep(repo, landed)
    kept = (repo / _MODULE).read_text(encoding="utf-8")
    (repo / "operator.py").write_text("STAGED = 1\n", encoding="utf-8")
    _git(repo, "add", "operator.py")
    index = _git(repo, "ls-files", "--stage")
    calls: list[object] = []

    def resolver() -> object:
        calls.append("resolver")
        return _resolver_returning("    return alpha_incoming()\n    return alpha_landed()\n")()

    monkeypatch.setattr(patch_conflict_merge, "deployment_resolver", resolver)

    attempt, series = await _series(repo, incoming)

    assert calls == []
    assert attempt.applied == []
    assert attempt.merged_patches == []
    assert [row["patch"] for row in series.errors] == [str(incoming)]
    stderr = series.errors[0]["stderr"]
    assert "patch does not apply" in stderr
    assert "three-way left conflicts" in stderr
    assert [(item.channel, item.tried_levels[0]) for item in series.feedback] == [("git", 1)]
    assert attempt.window.written() == ()
    assert "no resolver available" in stderr
    assert (repo / _MODULE).read_text(encoding="utf-8") == kept
    assert _git(repo, "status", "--porcelain") == "A  operator.py\n"
    assert _git(repo, "ls-files", "--stage") == index


async def test_a_merged_patch_is_written_to_the_tree_and_not_to_the_index(repo: Path) -> None:
    landed = _authored(repo, "a", _BASE.replace("return 1", "return 10"))
    incoming = _authored(repo, "b", _BASE.replace("return 2", "return 20"))
    _keep(repo, landed)
    index = _git(repo, "ls-files", "--stage")

    await _series(repo, incoming)

    assert _git(repo, "status", "--porcelain") == f" M {_MODULE}\n"
    assert _git(repo, "ls-files", "--stage") == index


async def test_a_tree_no_repository_tracks_has_no_merge_step(repo: Path) -> None:
    """A directory git ignores inside a repository is a plain tree: the stale patch lands there with fuzz, as it
    does on any tree without a checkout, and the repository around it is neither asked for a base nor written."""
    landed = _authored(repo, "a", _BASE.replace("return 1", "return 10"))
    incoming = _authored(repo, "b", _BASE.replace("return 2", "return 20"))
    _keep(repo, landed)
    (repo / ".gitignore").write_text("vendored/\n", encoding="utf-8")
    vendored = repo / "vendored"
    vendored.mkdir()
    (vendored / _MODULE).write_text((repo / _MODULE).read_text(encoding="utf-8"), encoding="utf-8")
    around = (_git(repo, "status", "--porcelain", "--ignored"), _git(repo, "ls-files", "--stage"))

    attempt, series = await _series(vendored, incoming)

    assert series.errors == []
    assert attempt.merged_patches == []
    assert [write.landing for write in attempt.window.written(vendored)] == [LANDED_FUZZY]
    assert "return 10" in (vendored / _MODULE).read_text(encoding="utf-8")
    assert "return 20" in (vendored / _MODULE).read_text(encoding="utf-8")
    assert (_git(repo, "status", "--porcelain", "--ignored"), _git(repo, "ls-files", "--stage")) == around

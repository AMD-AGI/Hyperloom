# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What the suite's own fixtures give every test (conftest.py): a git identity where the account has none, and
the pass's variables put back."""

from __future__ import annotations

import os
import subprocess

from arbor.knowledge import search
from arbor.tests import conftest


def test_a_test_gains_a_git_identity_only_where_git_has_none_and_keeps_one_it_names() -> None:
    assert conftest.git_identity({}, known=False) == conftest._GIT_IDENTITY
    named = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t"}
    assert conftest.git_identity(named, known=False) == {
        "GIT_COMMITTER_NAME": "arbor-tests",
        "GIT_COMMITTER_EMAIL": "arbor-tests@localhost",
    }
    assert conftest.git_identity({}, known=True) == {}, "an account git knows commits as itself"


def _commit(repo, env: dict) -> subprocess.CompletedProcess:
    # No configuration of the account or the machine, and no guess from the account's own name: what a fresh
    # runner's account has, whoever runs this.
    env = {**env, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    subprocess.run(["git", "init", "-q", str(repo)], env=env, check=True, capture_output=True)
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.useConfigOnly=true", "commit", "-q", "--allow-empty", "-m", "one"],
        env=env,
        capture_output=True,
        text=True,
    )


def test_a_repository_of_an_account_with_no_identity_commits_with_what_the_suite_gives(tmp_path) -> None:
    bare = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_AUTHOR_", "GIT_COMMITTER_"))}
    refused = _commit(tmp_path / "none", bare)
    assert refused.returncode != 0 and "auto-detection is disabled" in refused.stderr, refused.stderr
    made = _commit(tmp_path / "given", {**bare, **conftest.git_identity(bare, known=False)})
    assert made.returncode == 0, made.stderr


def test_the_chapter_and_the_turn_of_a_knowledge_call_are_among_what_a_test_puts_back() -> None:
    """The pass clears them and the loop says them for each turn, through this process's environment, for the
    agents' shells. A test that runs a pass or a turn would leave them set for every test after it."""
    assert {search.ENV_CHAPTER, search.ENV_TURN} <= set(conftest._PASS_ENV)

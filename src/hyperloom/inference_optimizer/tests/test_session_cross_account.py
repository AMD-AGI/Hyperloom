# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session another account of the group can resume: what a leg creates under a strict umask is ``2775`` / ``664``
whichever account made it, so the next leg (on shared storage, often another host account of one group) can lock it,
read and replace its state, open its database and write beside it. A file the operator's credentials may be in is the
one exception and stays owner-only."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import hyperloom
from hyperloom.inference_optimizer.session import optimization_journal, paths
from hyperloom.inference_optimizer.session.resume_guard import ResumeBlocked, ensure_resume_safe
from hyperloom_common.tests.shared_accounts import other_accounts
from hyperloom_common.tests.fs_modes import setgid_dir

_SRC = str(Path(hyperloom.__file__).parents[1])


def _as_this_account(code: str, *, umask: int, workspace: Path, **env: str) -> str:
    """Run ``code`` in a process of its own, as this account, under ``umask`` (this process's is never changed)."""
    preamble = f"import os, sys\nos.umask({umask:#o})\nsys.path.insert(0, {_SRC!r})\n"
    # Nothing of the test process's environment: what an earlier test left there decides what a leg writes.
    clean = {"PATH": os.environ["PATH"], "HOME": str(workspace.parent), "USER_DATA_PATH": str(workspace), **env}
    done = subprocess.run(
        [sys.executable, "-I", "-c", preamble + code], capture_output=True, text=True, timeout=120, env=clean
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)








def test_a_session_made_below_a_parent_with_group_write_is_2775_all_the_way_up(tmp_path):
    workspace = setgid_dir(tmp_path / "claw")
    code = "from hyperloom.inference_optimizer.session import paths\nprint(paths.make_session_dir('DeepSeek-V4.1-Flash'))\n"
    session = Path(_as_this_account(code, umask=0o077, workspace=workspace).splitlines()[-1])
    assert (session.parent.parent, session.parent, session) == (workspace, workspace / session.parent.name, session)
    assert {_mode(session.parent), _mode(session), _mode(workspace / "logs")} == {0o2775}
    assert _mode(workspace / "runtime") == 0o2755


def test_a_workspace_the_app_makes_itself_is_2755_and_shares_nothing_below_it(tmp_path):
    """A workspace root made by ``make_session_dir`` (not set up by ops) is not shared storage: it is ``2755``, and what
    is made below it is as private as the umask leaves it."""
    parent = setgid_dir(tmp_path / "shared")
    workspace = parent / "claw"
    code = "from hyperloom.inference_optimizer.session import paths\nprint(paths.make_session_dir('m'))\n"
    session = Path(_as_this_account(code, umask=0o077, workspace=workspace).splitlines()[-1])
    assert _mode(workspace) == 0o2755
    assert {_mode(workspace / "runtime"), _mode(workspace / "logs"), _mode(session.parent), _mode(session)} == {0o2700}
    assert not any(_mode(path) & (stat.S_IWGRP | stat.S_IWOTH) for path in [workspace, *workspace.rglob("*")])













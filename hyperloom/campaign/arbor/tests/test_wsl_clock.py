# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A clock that steps back, and git: the suite's guard (conftest.py, _git_reads_recent_files) and Arbor's warning
under WSL (arbor/execute/preflight.py, warn_wsl).

Git keeps a snapshot of each tracked file and does not read a file whose snapshot still matches; it compares the
times to the second. Under WSL2 the clock can step back, so an edit of the same size made within a second of git's last
look at the file can match. Reproduced here without moving the clock and without waiting on it: the index is dated a
second after the snapshot, the edit's time is put back into the snapshot's second, and the repository ignores ctime,
which a step back would have put into that second too.

Also here, as the suite's other guard for git: no git of the suite starts git's own maintenance (conftest.py,
_git_runs_no_maintenance).
"""

from __future__ import annotations

import os
import subprocess

import pytest

from arbor import driver
from arbor.execute import preflight, workspace
from arbor.execute.preflight import wsl_kernel as REAL_WSL_KERNEL

WSL_RELEASE = "6.6.87.2-microsoft-standard-WSL2"


def _git(ws, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=ws, check=True,
                          capture_output=True, text=True).stdout


def test_an_edit_in_the_second_of_gits_last_look_is_seen(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    serve = ws / "serve.py"
    serve.write_text("x = 1\n")
    _git(ws, "init", "-q")
    _git(ws, "config", "core.trustctime", "false")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-qm", "template")
    seen = serve.stat()
    second = seen.st_mtime_ns - seen.st_mtime_ns % 10**9
    # The index dated a second after the snapshot, so git trusts the snapshot. Dated by hand and not by waiting a
    # second and writing it again: a wait is measured by the clock this test is about, and when that clock stepped
    # back during it the index fell in the snapshot's own second, where git reads the file. The time set is up to
    # 1.3 s ahead of the clock, which is harmless: git only compares it with the snapshot's, and the suite's guard
    # dates the index back from wherever it stands.
    later = second + 13 * 10**8
    os.utime(ws / ".git" / "index", ns=(later, later))
    serve.write_text("x = 2\n")                     # the same size, in the same file
    back = second + (seen.st_mtime_ns + 4 * 10**8) % 10**9
    os.utime(serve, ns=(back, back))                # in the snapshot's second, as after a step back of the clock
    assert _git(ws, "status", "--porcelain") == ""                  # git on its own misses the edit
    assert workspace.has_changes(workspace.HOST, str(ws)) is True    # Arbor's git, under the suite's guard, sees it


def test_no_git_of_the_suite_starts_its_own_maintenance(tmp_path):
    """A repository that says nothing of them reads both settings from the suite's guard, in the test's own git and
    in Arbor's: a commit then starts no maintenance, whose lock a copy of the repository could trip on."""
    _git(tmp_path, "init", "-q")
    assert _git(tmp_path, "config", "--get", "maintenance.auto").strip() == "false"
    assert _git(tmp_path, "config", "--get", "gc.auto").strip() == "0"
    assert _git(tmp_path, "config", "--local", "--list").count("maintenance.auto") == 0     # nothing written to it
    arbors = workspace.run_in(workspace.HOST, ["git", "config", "--get", "maintenance.auto"], str(tmp_path),
                              capture_output=True, text=True)
    assert arbors.returncode == 0 and arbors.stdout.strip() == "false"


def test_the_guard_keeps_the_settings_an_environment_already_holds(tmp_path):
    """The guard's two settings come after the ones an environment already makes through ``GIT_CONFIG_COUNT``, and
    take none away; a count that is no number is read as none."""
    from arbor.tests.conftest import git_maintenance_off
    own = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.abbrev", "GIT_CONFIG_VALUE_0": "11"}
    added = git_maintenance_off(own)
    assert added == {"GIT_CONFIG_COUNT": "3", "GIT_CONFIG_KEY_1": "maintenance.auto", "GIT_CONFIG_VALUE_1": "false",
                     "GIT_CONFIG_KEY_2": "gc.auto", "GIT_CONFIG_VALUE_2": "0"}
    assert git_maintenance_off({"GIT_CONFIG_COUNT": "many"})["GIT_CONFIG_COUNT"] == "2"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_CONFIG_")} | own | added
    _git(tmp_path, "init", "-q")

    def reads(key):
        return subprocess.run(["git", "config", "--get", key], cwd=tmp_path, env=env, check=True,
                              capture_output=True, text=True).stdout.strip()
    assert (reads("core.abbrev"), reads("maintenance.auto"), reads("gc.auto")) == ("11", "false", "0")


class _Uname:
    def __init__(self, release: str):
        self.release = release


def test_arbor_warns_under_wsl_in_one_line_and_only_there(monkeypatch, capsys):
    monkeypatch.setattr(preflight, "wsl_kernel", REAL_WSL_KERNEL)
    monkeypatch.setattr(preflight.platform, "uname", lambda: _Uname(WSL_RELEASE))
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    assert preflight.warn_wsl() is True
    out = capsys.readouterr().out
    assert out.startswith(f"[arbor] WARNING: running under WSL ({WSL_RELEASE})") and out.count("\n") == 1
    assert "\033[" not in out and "native Linux" in out           # not a terminal here: no color
    monkeypatch.setenv("FORCE_COLOR", "1")
    preflight.warn_wsl()
    out = capsys.readouterr().out
    assert out.startswith(preflight.YELLOW + "[arbor] WARNING") and out.rstrip("\n").endswith(preflight.RESET)
    monkeypatch.setenv("NO_COLOR", "1")
    preflight.warn_wsl()
    assert "\033[" not in capsys.readouterr().out
    monkeypatch.setattr(preflight.platform, "uname", lambda: _Uname("6.8.0-48-generic"))
    assert preflight.warn_wsl() is False and capsys.readouterr().out == ""


def test_a_worker_warns_before_anything_else(monkeypatch, capsys):
    monkeypatch.setattr(preflight, "wsl_kernel", lambda: WSL_RELEASE)
    with pytest.raises(SystemExit):
        driver.main_worker(["--help"])
    out = capsys.readouterr().out
    assert out.startswith("[arbor] WARNING: running under WSL") and "usage:" in out

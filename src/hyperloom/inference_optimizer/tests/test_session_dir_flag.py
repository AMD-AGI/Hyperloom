# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``make_session_dir`` and the session skeleton."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom.inference_optimizer.session import paths
from hyperloom.common.workspace import ENV_CURRENT_SESSION_DIR, ENV_USER_DATA_PATH


_SRC = str(Path(paths.__file__).parents[3])


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_USER_DATA_PATH, str(tmp_path))
    monkeypatch.delenv(ENV_CURRENT_SESSION_DIR, raising=False)
    return tmp_path


def test_make_session_dir_creates_exactly_the_target_and_its_skeleton(workspace):
    target = workspace / "model" / "run-1"
    made = paths.make_session_dir("model", target=target)
    assert made == target
    assert (target / "storage").is_dir() and (workspace / "logs").is_dir()
    assert sorted(p.name for p in (workspace / "model").iterdir()) == ["run-1"]
    assert os.environ[ENV_CURRENT_SESSION_DIR] == str(target)


def test_make_session_dir_refuses_a_target_outside_the_workspace(workspace, tmp_path_factory):
    with pytest.raises(ValueError, match="not below the workspace"):
        paths.make_session_dir("m", target=tmp_path_factory.mktemp("other") / "s")


def test_make_session_dir_without_a_target_still_generates_a_name(workspace):
    made = paths.make_session_dir("Some/Model:X")
    assert made.parent == workspace / "Model_X"
    assert made.name.count("-") == 1


def _mode(path):
    return stat.S_IMODE(os.lstat(path).st_mode)


def test_the_session_skeleton_is_group_shared_whatever_the_umask(workspace):
    workspace.chmod(0o2775)  # storage set up to be shared: setgid, group-writable, closed to others
    code = (
        "import os, sys\nos.umask(0o077)\nsys.path.insert(0, sys.argv[1])\n"
        "from hyperloom.inference_optimizer.session import paths\n"
        "paths.ensure_session_skeleton(paths.Path(sys.argv[2]))"
    )
    session = workspace / "m" / "s1"
    subprocess.run([sys.executable, "-I", "-c", code, _SRC, str(session)], check=True, timeout=120)
    made = [session.parent, session, *session.rglob("*")]
    assert all((session / sub).is_dir() for sub in paths._SESSION_SKELETON)
    assert {path: _mode(path) for path in made} == dict.fromkeys(made, 0o2775)

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``optimize --session-dir`` and the session skeleton."""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom.inference_optimizer.cli import session_resume
from hyperloom.inference_optimizer.cli.parser import _build_parser
from hyperloom.inference_optimizer.session import paths
from hyperloom.common.workspace import ENV_CURRENT_SESSION_DIR, ENV_USER_DATA_PATH
from hyperloom.inference_optimizer.session.manifest import manifest_path
from hyperloom.launch.session_base import BASE_LAUNCH_DIGEST_FILE
from hyperloom.launch.tests._session_base import freeze_session_base
from hyperloom.orchestrator.state.shared_state import SharedState


_SRC = str(Path(paths.__file__).parents[3])


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_USER_DATA_PATH, str(tmp_path))
    monkeypatch.delenv(ENV_CURRENT_SESSION_DIR, raising=False)
    return tmp_path


def _parse(*argv):
    return _build_parser().parse_args(["optimize", "--model", "/tmp/m", *argv])


def test_a_session_dir_below_the_workspace_is_accepted(workspace):
    assert _parse("--session-dir", str(workspace / "m" / "s1")).session_dir == workspace / "m" / "s1"


@pytest.mark.parametrize("value", ["relative/dir", "/elsewhere/entirely", "WORKSPACE", "WORKSPACE/../out"])
def test_a_session_dir_that_is_not_below_the_workspace_is_refused(workspace, value, capsys):
    value = value.replace("WORKSPACE", str(workspace))
    with pytest.raises(SystemExit) as raised:
        _parse("--session-dir", value)
    assert raised.value.code == 2
    assert "--session-dir" in capsys.readouterr().err


@pytest.mark.parametrize("present", [["manifest.json"], ["state.json"], ["manifest.json", "state.json"]])
def test_a_directory_that_already_holds_a_session_is_refused_at_parse_time(workspace, present, capsys):
    target = workspace / "m" / "s"
    target.mkdir(parents=True)
    for name in present:
        (target / name).write_text("{}")
    with pytest.raises(SystemExit) as raised:
        _parse("--session-dir", str(target))
    assert raised.value.code == 2 and "resume it with --resume-from" in capsys.readouterr().err
    with pytest.raises(ValueError, match="already holds a session"):
        paths.make_session_dir("m", target=target)


def test_a_directory_with_only_the_launchers_files_is_accepted(workspace):
    target = workspace / "m" / "s"
    (target / "archive").mkdir(parents=True)
    assert _parse("--session-dir", str(target)).session_dir == target
    assert paths.make_session_dir("m", target=target) == target


def test_recover_keeps_its_own_session_dir_flag(workspace, tmp_path):
    args = _build_parser().parse_args(["recover", "--session-dir", "/anywhere/at/all"])
    assert str(args.session_dir) == "/anywhere/at/all"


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


def test_resume_refuses_a_session_dir_flag(workspace, capsys):
    args = argparse.Namespace(resume_from=str(workspace / "m" / "s"), session_dir=workspace / "m" / "t")
    with pytest.raises(SystemExit) as raised:
        session_resume._open_resumed_session(args)
    assert raised.value.code == 2
    assert "cannot be combined with --resume-from" in capsys.readouterr().err


def _resumable(workspace, monkeypatch) -> argparse.Namespace:
    """A session ``--resume-from`` admits: its manifest, its state and a frozen base."""
    session = workspace / "m" / "s"
    session.mkdir(parents=True)
    manifest_path(session).write_text("{}", encoding="utf-8")
    SharedState(session_id="s").save(session)
    freeze_session_base(session)
    monkeypatch.setattr(session_resume, "_persist_install_event", lambda *_: None)
    return argparse.Namespace(resume_from=str(session), session_dir=None)


def test_resume_admits_a_session_whose_frozen_base_is_the_one_it_recorded(workspace, monkeypatch):
    args = _resumable(workspace, monkeypatch)

    started = session_resume._open_resumed_session(args)

    started.session_lock.release()
    assert started.session_dir == Path(args.resume_from)


def test_resume_refuses_a_session_another_tree_wrote_before_anything_runs(workspace, monkeypatch, capsys):
    args = _resumable(workspace, monkeypatch)
    (Path(args.resume_from) / BASE_LAUNCH_DIGEST_FILE).unlink()  # as a tree that kept the digest in state.json

    with pytest.raises(SystemExit) as raised:
        session_resume._open_resumed_session(args)

    assert raised.value.code == 2
    assert "another Hyperloom release or tree wrote this session" in capsys.readouterr().err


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

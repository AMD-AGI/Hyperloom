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


def test_the_database_files_sqlite_makes_beside_a_664_database_are_664_too(tmp_path):
    workspace = setgid_dir(tmp_path / "claw")
    storage = workspace / "storage"
    code = textwrap.dedent(
        f"""
        import json, os, stat
        from pathlib import Path
        from hyperloom.orchestrator.bus.storage.connection import SqliteConnection
        connection = SqliteConnection(Path({str(storage / "coordinator.db")!r}))
        modes = {{p.name: stat.S_IMODE(p.stat().st_mode) for p in Path({str(storage)!r}).iterdir()}}
        print(json.dumps(modes))
        """
    )
    modes = json.loads(_as_this_account(code, umask=0o077, workspace=workspace).splitlines()[-1])
    assert modes == {"coordinator.db": 0o664, "coordinator.db-shm": 0o664, "coordinator.db-wal": 0o664}


@pytest.mark.parametrize(
    ("pins", "mode"),
    [
        ({}, 0o664),
        ({"operator_extra_env": {"SGLANG_USE_AITER": "1", "MAX_NUM_BATCHED_TOKENS": "8192"}}, 0o664),
        ({"operator_server_args": "--tp 8 --max-total-tokens 120000 --tokenizer-path /models/m"}, 0o664),
        ({"operator_extra_env": {"HF_TOKEN": "hf_live_value_123"}}, 0o600),
        ({"operator_extra_env": {"NOTES": "Authorization: Bearer abcdefghijklmnop"}}, 0o600),
        ({"operator_extra_env": {"HF_ENDPOINT": "https://alice:s3cret-tok3n@hf-mirror"}}, 0o600),
        ({"operator_extra_env": {"HF_ENDPOINT": "https://hf-mirror.example/models"}}, 0o664),
        ({"operator_server_args": "--tp 8 --api-key not-a-pattern"}, 0o600),
        ({"operator_server_args": "--tp 8 --admin-api-key=not-a-pattern"}, 0o600),
    ],
    ids=[
        "no-pins",
        "env-knobs",
        "server-args-knobs",
        "env-token",
        "env-bearer",
        "env-url-userinfo",
        "env-url-without-userinfo",
        "flag-api-key",
        "flag-admin-api-key",
    ],
)
def test_state_json_is_664_unless_the_operators_pins_hold_a_credential(tmp_path, pins, mode):
    workspace = setgid_dir(tmp_path / "claw")
    code = textwrap.dedent(
        f"""
        from pathlib import Path
        from hyperloom.orchestrator.state.shared_state import SharedState
        state = SharedState()
        for name, value in {pins!r}.items():
            setattr(state, name, value)
        state.save(Path({str(workspace / "a" / "b")!r}))
        """
    )
    _as_this_account(code, umask=0o077, workspace=workspace)
    assert _mode(workspace / "a" / "b" / "state.json") == mode
    assert (_mode(workspace / "a"), _mode(workspace / "a" / "b")) == (0o2775, 0o2775), "a private file, shared parents"


def test_a_parent_this_account_cannot_create_in_is_named_with_its_owner_and_mode(tmp_path):
    """``<workspace>/<model>`` made by ops without group write: the refusal says which directory and what it needs."""
    if os.geteuid() == 0:
        with other_accounts() as accounts:
            workspace = accounts.shared_dir("claw")
            model = workspace / "DeepSeek-V4.1-Flash"
            model.mkdir()
            os.chown(model, 0, accounts.group)
            model.chmod(0o2755)
            accounts.add_module(Path(paths.__file__), "claw_paths")
            code = (
                f"import os\nos.environ['USER_DATA_PATH'] = {str(workspace)!r}\nimport claw_paths\n"
                "try:\n    claw_paths.make_session_dir('DeepSeek-V4.1-Flash')\n"
                "except PermissionError as exc:\n    print(exc)\n"
            )
            said = accounts.run(accounts.first, code).strip()
            assert said.startswith(f"[Errno 13] cannot create {model}/")
            assert f"the directory {model} (owner 0:{accounts.group} 2755) is not writable by this account" in said
            assert "chmod 2775" in said
            assert sorted(path.name for path in model.iterdir()) == []
        return
    workspace = setgid_dir(tmp_path / "claw")
    model = workspace / "DeepSeek-V4.1-Flash"
    model.mkdir()
    model.chmod(0o555)
    os.environ["USER_DATA_PATH"] = str(workspace)
    try:
        with pytest.raises(PermissionError) as raised:
            paths.make_session_dir("DeepSeek-V4.1-Flash")
    finally:
        del os.environ["USER_DATA_PATH"]
    info = model.stat()
    assert f"the directory {model} (owner {info.st_uid}:{info.st_gid} 0555) is not writable by this account" in str(
        raised.value
    )
    assert sorted(path.name for path in model.iterdir()) == []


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


_OWNER_ONLY_FILES = [
    "manifest.json",
    "state.json",
    "reports/optimization_journal.json",
    "storage/coordinator.db",
]


@pytest.mark.parametrize("name", _OWNER_ONLY_FILES)
def test_a_resume_by_an_account_that_cannot_read_an_owner_only_file_is_refused_naming_it(tmp_path, monkeypatch, name):
    for each in _OWNER_ONLY_FILES:
        (tmp_path / each).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / each).write_text("{}")
    target = tmp_path / name
    target.chmod(0o600)
    real_open = Path.open

    def as_another_account(self, *args, **kwargs):
        if self == target:
            raise PermissionError(13, "Permission denied", str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", as_another_account)
    with pytest.raises(ResumeBlocked) as raised:
        ensure_resume_safe(tmp_path, owner_scope="host:1")
    info = target.stat()
    assert str(raised.value) == (
        f"cannot read {target} (owner {info.st_uid}:{info.st_gid} 0600). A session that holds a credential keeps its "
        "state, manifest and optimization journal where only the account that made it can read them: resume it as "
        "that account, or start a new session."
    )


def _a_journal_with_a_credential(session: Path) -> tuple[Path, bytes]:
    """The journal of a session two settled decisions in, one of which holds a credential: owner-only, as it is written."""
    fresh = optimization_journal.Journal(session_id="s", model="m", hardware="h", framework="f")
    journal = optimization_journal.Journal.load_or_create(session, fresh)
    for iteration, change in enumerate(("--tp 8", "--tp 8 --api-key sk-live-secret-value-1234"), start=1):
        journal.append_entry(
            optimization_journal.JournalEntry(
                phase="OPTIMIZE", iter=iteration, kind="param", change=change, outcome="KEEP"
            )
        )
    path = optimization_journal.journal_path(session)
    return path, path.read_bytes()


def test_a_journal_that_holds_a_credential_is_owner_only_and_the_next_account_cannot_read_it(tmp_path):
    with other_accounts() as accounts:
        workspace = accounts.shared_dir("claw")
        session = workspace / "s"
        path, _ = _a_journal_with_a_credential(session)
        assert _mode(path) == 0o600
        out = accounts.run(
            accounts.second,
            f"import errno\ntry:\n    open({str(path)!r}, 'rb').read()\nexcept PermissionError as e:\n"
            "    print(errno.errorcode[e.errno])\n",
        )
        assert out.strip() == "EACCES"


@pytest.mark.parametrize("call", ["read_text", "stat"], ids=["file-unreadable", "directory-not-enterable"])
def test_a_journal_this_account_cannot_read_is_refused_and_never_replaced_by_a_fresh_one(tmp_path, monkeypatch, call):
    """The next account of the group meets the journal owner-only: its history is not reset, and the leg stops."""
    session = tmp_path / "s"
    path, before = _a_journal_with_a_credential(session)
    real = getattr(Path, call)

    def as_another_account(self, *args, **kwargs):
        if self == path:
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, call, as_another_account)
    fresh = optimization_journal.Journal(session_id="next", model="m", hardware="h", framework="f")
    with pytest.raises(optimization_journal.JournalNotReadable) as raised:
        optimization_journal.Journal.load_or_create(session, fresh)
    assert isinstance(raised.value, PermissionError)
    assert str(raised.value).startswith(f"{path}") and "would replace it and lose its history" in str(raised.value)
    assert optimization_journal.read_journal_entries(session) == [], "reporting without a journal stays read-only"
    monkeypatch.undo()
    assert path.read_bytes() == before, "the journal was not reset"
    resumed = optimization_journal.Journal.load_or_create(session, fresh)
    assert [entry.iter for entry in resumed.entries] == [1, 2], "as the account that made it, the history is intact"


def test_a_journal_that_is_not_json_is_still_recreated_fresh(tmp_path):
    path = optimization_journal.journal_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{ not json")
    fresh = optimization_journal.Journal(session_id="s", model="m", hardware="h", framework="f")
    assert optimization_journal.Journal.load_or_create(tmp_path, fresh).entries == []

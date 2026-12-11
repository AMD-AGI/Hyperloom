# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Two real accounts of one group take turns writing a repository the first made as the app makes it below shared
storage (:func:`hyperloom_common.git_safety.share_objects_and_refs`): the second commits, and cannot touch the config,
``info`` or hooks git reads. Root only, through :mod:`hyperloom_common.tests.shared_accounts`."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

import hyperloom_common
try:
    from hyperloom.common.env_safety import RunAs
except ImportError:  # the 2.0 tree: the host's module is not carried, and the test that needs it is skipped

    def RunAs(*_args, **_kwargs):
        pytest.skip("Hyperloom 1.x's host reads this through a module of its own, which 2.0 does not have (hyperloom.common.env_safety)")


from hyperloom_common.tests.shared_accounts import Accounts, other_accounts

_PRELUDE = """
import json, os, subprocess
from pathlib import Path
from hyperloom_common import git_safety
ENV = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
       "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t.local", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t.local"}
EXCLUDES = ("-c", "core.excludesFile=/dev/null")
def git(*args, umask=-1, **env):
    done = subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args], env={**ENV, **env}, umask=umask,
                          capture_output=True, text=True, check=False)
    return done.returncode, done.stdout.strip() + done.stderr.strip()
def ok(*args, **kwargs):
    code, out = git(*args, **kwargs)
    assert code == 0, (args, out)
    return out
def errno_of(action):
    try:
        action()
    except OSError as error:
        return error.errno
    return 0
"""

_FIRST = """
session = Path({session!r})
os.mkdir(session); os.chmod(session, 0o2775)
base = session / "source"
os.mkdir(base, 0o755); os.chmod(base, 0o2755)
(base / "mod.py").write_text("old = 1\\n")
ok("init", "-q", "--template=", "--shared=group", str(base), umask=git_safety.git_dir_umask())
common = base / ".git"
git_safety.share_objects_and_refs(common)
(common / "info" / "exclude").write_text("")
ok("-C", str(base), "add", "-A"); ok("-C", str(base), "commit", "-qm", "base")
ok("-C", str(base), "worktree", "add", "-q", "-b", "first", str(session / "first"), umask=0o002, GIT_COMMON_DIR=str(common))
repo = session / "repo"
os.mkdir(repo, 0o755)
ok("init", "-q", "--bare", "--template=", "--shared=group", "--initial-branch=main", str(repo), umask=git_safety.git_dir_umask())
git_safety.share_objects_and_refs(repo)
blob = ok("hash-object", "-w", "--stdin", GIT_DIR=str(repo))
tree = subprocess.run(["git", "mktree"], input="", env={{**ENV, "GIT_DIR": str(repo)}}, capture_output=True, text=True).stdout.strip()
root = ok("commit-tree", "-m", "root", tree, GIT_DIR=str(repo))
ok("update-ref", "refs/heads/main", root, GIT_DIR=str(repo))
print(json.dumps({{"group": git_safety.check_shared_repository(common), "root": root}}))
"""

_SECOND = """
session = Path({session!r})
base, repo = session / "source", session / "repo"
common = base / ".git"
found = {{"group": git_safety.check_shared_repository(common), "bare_group": git_safety.check_shared_repository(repo)}}
ok("-c", f"safe.directory={{base}}", "-C", str(base), "worktree", "add", "-q", "-b", "second", str(session / "second"), umask=0o002, GIT_COMMON_DIR=str(common))
for name in ("second", "first"):
    worktree = session / name
    (worktree / f"{{name}}.py").write_text("by the second account\\n")
    admin = git_safety.trusted_admin_dir(worktree, common)
    added = git_safety.app_git(worktree, *EXCLUDES, "add", "-A", admin=admin, env={{"HOME": str(session)}})
    made = git_safety.app_git(worktree, *EXCLUDES, "commit", "-qm", "second", admin=admin, env={{**ENV, "HOME": str(session)}})
    found[name] = [added.returncode, made.returncode, made.stderr]
bare = {{"GIT_DIR": str(repo), "GIT_COMMON_DIR": str(repo)}}
blob = ok("hash-object", "-w", "--stdin", **bare)
head = ok("rev-parse", "refs/heads/main", **bare)
tree = subprocess.run(["git", "mktree"], input="", env={{**ENV, **bare}}, capture_output=True, text=True).stdout.strip()
moved = ok("commit-tree", "-p", head, "-m", "second", tree, **bare)
found["move_head_s_branch"] = git("update-ref", "refs/heads/main", moved, head, **bare)
found["create"] = git("update-ref", "refs/heads/made", moved, **bare)
found["delete"] = git("update-ref", "-d", "refs/heads/made", **bare)
mine = common / "mine"
mine.write_text("[filter \\"own\\"]\\n")
found["append_config"] = errno_of(lambda: open(common / "config", "a").close())
found["replace_config"] = errno_of(lambda: os.replace(mine, common / "config"))
found["replace_bare_config"] = errno_of(lambda: os.replace(mine, repo / "config"))
found["plant_attributes"] = errno_of(lambda: (common / "info" / "attributes").write_text("* filter=own\\n"))
found["rename_git_dir"] = errno_of(lambda: os.rename(common, base / "moved"))
os.unlink(mine)
found["make_hooks"] = errno_of(lambda: os.mkdir(common / "hooks"))
found["plant_commondir"] = errno_of(lambda: (common / "commondir").write_text(str(session / "elsewhere")))
print(json.dumps(found))
"""

_THIRD = """
common = Path({session!r}) / "source" / ".git"
print(json.dumps({{"refused": errno_of(lambda: git_safety.check_shared_repository(common))}}))
"""


def _lib(accounts: Accounts) -> None:
    here = Path(hyperloom_common.__file__).parent
    for name in ("fs_utils.py", "git_safety.py"):
        shutil.copyfile(here / name, accounts.lib / "hyperloom_common" / name)


def test_the_next_account_of_the_group_commits_but_writes_none_of_git_s_own_state():
    with other_accounts() as accounts:
        _lib(accounts)
        session = str(accounts.shared_dir("work") / "session")

        first = json.loads(accounts.run(accounts.first, _PRELUDE + _FIRST.format(session=session)))
        second = json.loads(accounts.run(accounts.second, _PRELUDE + _SECOND.format(session=session)))
        third = json.loads(accounts.run(accounts.first, _PRELUDE + _THIRD.format(session=session)))

    assert first["group"] == accounts.group
    assert second["group"] == second["bare_group"] == accounts.group
    assert second["second"] == [0, 0, ""], "the second account commits in a worktree of its own"
    assert second["first"] == [0, 0, ""], "and in the first account's, whose admin directory is the group's"
    assert second["move_head_s_branch"][0] == 0, "HEAD.lock is made in the sticky git directory"
    assert second["create"][0] == 0 and second["delete"][0] == 0, "packed-refs.lock too"
    denied = {13, 1}  # EACCES, EPERM
    assert {second[key] for key in ("append_config", "replace_config", "replace_bare_config")} <= denied
    assert second["plant_attributes"] in denied and second["rename_git_dir"] in denied
    assert second["make_hooks"] == 17, "the first account made an empty hooks directory (EEXIST)"
    assert second["plant_commondir"] == 0, "the sticky git directory still lets the group make a name of its own"
    assert third["refused"] == 1, "which the first account's next git refuses (EPERM)"


_SWAP = """
session = Path({session!r})
for name in ("MB-repo", "MB-source"):
    os.rename(session / name, session / f"{{name}}.moved")
ok("init", "-q", "--bare", "--template=", str(session / "MB-repo"))
ok("init", "-q", "--template=", str(session / "MB-source"))
print(json.dumps({{"unshared": [git_safety.shared_group(session / "MB-repo"), git_safety.shared_group(session / "MB-source" / ".git")]}}))
"""

_SESSION_CHECK = """
session = Path({session!r})
found = {{}}
for name, common in (("MB-repo", session / "MB-repo"), ("MB-source", session / "MB-source" / ".git")):
    found[name] = errno_of(lambda: git_safety.check_session_repository(common))
    found[name + "-owner"] = (session / name).stat().st_uid
print(json.dumps(found))
"""


def test_an_unshared_repository_another_account_put_in_the_session_is_refused():
    """Another account of the group renames the session's repositories away and puts unshared ones of its own in their
    place: the first account's check refuses both, as they lie below shared storage, though their own objects and refs
    say they are not shared."""
    first_layout = _FIRST.replace('"source"', '"MB-source"').replace('"repo"', '"MB-repo"')
    with other_accounts() as accounts:
        _lib(accounts)
        session = str(accounts.shared_dir("work") / "session")

        accounts.run(accounts.first, _PRELUDE + first_layout.format(session=session))
        before = json.loads(accounts.run(accounts.first, _PRELUDE + _SESSION_CHECK.format(session=session)))
        swapped = json.loads(accounts.run(accounts.second, _PRELUDE + _SWAP.format(session=session)))
        after = json.loads(accounts.run(accounts.first, _PRELUDE + _SESSION_CHECK.format(session=session)))

    assert before["MB-repo"] == before["MB-source"] == 0, "the session's own repositories pass"
    assert swapped["unshared"] == [None, None]
    assert after["MB-repo-owner"] == after["MB-source-owner"] == accounts.second
    assert after["MB-repo"] == after["MB-source"] == 1, "both substitutes are refused (EPERM)"


_SPECIALIST_GIT = """
env = {{**ENV, **json.loads({env!r})}}
worktree = Path({worktree!r})
(worktree / "mod.py").write_text("new = 2\\n")
found = {{}}
for name, argv in (("status", ["status", "--porcelain"]), ("diff", ["diff"]), ("log", ["log", "-1", "--format=%s"])):
    done = subprocess.run(["git", *argv], cwd=worktree, env=env, capture_output=True, text=True, check=False)
    found[name] = [done.returncode, done.stdout, done.stderr]
print(json.dumps(found))
"""


@contextmanager
def _as(uid: int, groups: tuple[int, ...]) -> Iterator[None]:
    """This process acting as ``uid`` holding ``groups``, as the app's account that launches a specialist is."""
    held = os.getgroups()
    os.setgroups(list(groups))
    os.setegid(groups[0])
    os.seteuid(uid)
    try:
        yield
    finally:
        os.seteuid(0)
        os.setegid(0)
        os.setgroups(held)


def test_a_demoted_specialist_runs_git_in_its_own_worktree_of_a_shared_base():
    """The launch shares a branch worktree of a base laid out shared with a specialist account that is in none of the
    session's groups, as it shares any worktree (``RunAs``); that account's git status, diff and log run there."""
    with other_accounts() as accounts:
        _lib(accounts)
        session = accounts.shared_dir("work") / "session"
        accounts.run(accounts.first, _PRELUDE + _FIRST.format(session=str(session)))
        worktree = session / "first"
        specialist = RunAs("specialist", accounts.outsider, accounts.outsider, (accounts.outsider,), str(accounts.root))
        with _as(accounts.first, (accounts.group, accounts.outsider)):
            specialist.share_tree(worktree)
            specialist.share_worktree_git(worktree)
        env: dict[str, str] = {}
        specialist.apply_env(env, safe_dirs=[worktree])
        code = _SPECIALIST_GIT.format(env=json.dumps(env), worktree=str(worktree))
        found = json.loads(accounts.run(accounts.outsider, _PRELUDE + code))

    assert [found[name][0] for name in ("status", "diff", "log")] == [0, 0, 0], found
    assert found["status"][1].strip() == "M mod.py"
    assert "+new = 2" in found["diff"][1]
    assert found["log"][1].strip() == "base"

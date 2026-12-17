# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The served framework's tree: the source the campaign changes.

The engine commits each change it keeps, in the tree it is given, and makes no repository itself. So the tree is
found (``--framework-path``, else the directory of the framework's installed package) and, when it is no git
repository, made one: ``git init`` and one commit of the tree as it stands, without what a build makes. A tree
that is a repository already and holds uncommitted changes gets one commit of them, so that the campaign begins
on a commit of the tree as it stands (``commit_as_it_stands``).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

from hyperloom.frontdoor import Refused

#: Left out of the first commit: what an import or a build writes into an installed package.
EXCLUDES = ("__pycache__/", "*.pyc", "*.so")
FIRST_COMMIT = "The tree as it was before the campaign"
#: The commit of what a tree that was a repository already held uncommitted.
STOOD_COMMIT = "The tree as it stood before the campaign, with what was not committed"
#: The identity of the commits in a tree whose git has none.
IDENTITY = {
    "GIT_AUTHOR_NAME": "Hyperloom",
    "GIT_AUTHOR_EMAIL": "hyperloom@localhost",
    "GIT_COMMITTER_NAME": "Hyperloom",
    "GIT_COMMITTER_EMAIL": "hyperloom@localhost",
}
#: In the repository made for a resume in a new container: the campaign's tree is still to be laid in. A start
#: that finds it takes the repository for unfinished and makes it again.
OWED = "hyperloom-tree-owed"


def find(framework: str, framework_path: str | None) -> Path:
    """The tree to serve from: ``framework_path``; else the repository the installed ``framework`` package is in;
    else the package's own directory."""
    if framework_path:
        tree = Path(framework_path).expanduser()
        if not tree.is_dir():
            raise Refused(f"--framework-path {tree} is not a directory")
        return tree.resolve()
    try:
        spec = importlib.util.find_spec(framework)
    except (ImportError, ValueError):
        spec = None
    places = list(spec.submodule_search_locations or []) if spec is not None else []
    if not places:
        raise Refused(f"{framework} is not installed in this Python; give its source tree with --framework-path")
    package = Path(places[0]).resolve()
    # A package installed from a source checkout sits inside that checkout's repository: the tree is the repository.
    top = _git(package, "rev-parse", "--show-toplevel")
    if top.returncode == 0 and top.stdout.strip():
        return Path(top.stdout.strip()).resolve()
    return package


def writable(tree: Path) -> None:
    """Refuse a tree this account cannot change: the campaign edits the framework's files there and commits them."""
    if not os.access(tree, os.W_OK | os.X_OK):
        raise Refused(
            f"{tree} is not writable by this account, and a campaign changes the framework's files there",
            "make the tree writable, or give a source tree of your own with --framework-path",
        )


def _git(tree: Path, *args: str, env: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, env=env, check=False)


def identity(tree: Path, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The variables to add to a git command's environment so its commits in ``tree`` have an author: empty when git
    is configured with one, or the environment already names one."""
    environ = os.environ if environ is None else environ
    out = {}
    for who in ("AUTHOR", "COMMITTER"):
        for what, key in (("NAME", "user.name"), ("EMAIL", "user.email")):
            variable = f"GIT_{who}_{what}"
            if environ.get(variable) or _git(tree, "config", "--get", key).stdout.strip():
                continue
            out[variable] = IDENTITY[variable]
    return out


def head(tree: Path) -> str:
    """The commit ``tree`` is at, or "" when it is in no repository or has no commit."""
    done = _git(tree, "rev-parse", "--verify", "--quiet", "HEAD")
    return done.stdout.strip() if done.returncode == 0 else ""


def tree_hash(tree: Path, commit: str = "HEAD") -> str:
    """The hash of the files ``commit`` holds in ``tree``'s repository, or "" with no such commit. A commit's id
    is new in every repository that is made; this hash is the same wherever the same files are."""
    done = _git(tree, "rev-parse", "--verify", "--quiet", f"{commit}^{{tree}}")
    return done.stdout.strip() if done.returncode == 0 else ""


def first_commit(tree: Path) -> str:
    """The first commit of the history ``tree`` is at, or "" with none. The engine measures a campaign's changes
    against this commit unless it is told another."""
    done = _git(tree, "rev-list", "--max-parents=0", "HEAD")
    found = done.stdout.split() if done.returncode == 0 else []
    return found[-1] if found else ""


def has_commit(tree: Path, commit: str) -> bool:
    """Whether ``commit`` is a commit of the repository ``tree`` is in."""
    if not commit:
        return False
    done = _git(tree, "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}")
    return done.returncode == 0 and bool(done.stdout.strip())


def is_repository(tree: Path) -> bool:
    """Whether ``tree`` is inside a git work tree."""
    done = _git(tree, "rev-parse", "--is-inside-work-tree")
    return done.returncode == 0 and done.stdout.strip() == "true"


def make_repository(tree: Path, environ: Mapping[str, str] | None = None, *, owed: bool = False) -> bool:
    """Make ``tree`` a git repository with one commit of what it holds, when it is in none. Returns whether it did.
    ``owed`` marks it as one the campaign's tree is still to be laid into (``settle`` takes the mark off)."""
    environ = os.environ if environ is None else environ
    if is_repository(tree):
        return False
    done = _git(tree, "init", "-q")
    if done.returncode != 0:
        raise Refused(f"cannot make {tree} a git repository: {done.stderr.strip() or done.stdout.strip()}")
    if owed:
        (tree / ".git" / OWED).write_text("", encoding="utf-8")
    exclude = tree / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    with exclude.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(EXCLUDES) + "\n")
    env = {**environ, **identity(tree, environ)}
    for step in (("add", "-A"), ("commit", "-q", "--allow-empty", "-m", FIRST_COMMIT)):
        done = _git(tree, *step, env=env)
        if done.returncode != 0:
            raise Refused(f"cannot commit {tree} as it stands: {done.stderr.strip() or done.stdout.strip()}")
    if owed:
        # The mark names the commit the repository was made with: a tree at another commit has been laid in.
        (tree / ".git" / OWED).write_text(head(tree) + "\n", encoding="utf-8")
    return True


def uncommitted(tree: Path) -> int:
    """How many paths ``git status`` names in the repository ``tree`` is in: changed, staged, or new and not
    ignored. 0 when git cannot say."""
    done = _git(tree, "status", "--porcelain")
    return sum(1 for line in done.stdout.splitlines() if line.strip()) if done.returncode == 0 else 0


def commit_as_it_stands(tree: Path, environ: Mapping[str, str] | None = None) -> tuple[int, int]:
    """Commit what the repository ``tree`` is in holds uncommitted, so that the campaign begins on a commit of the
    tree as it stands. A framework installed from a checkout that its image then changed is such a tree: without
    this the campaign's first kept change would take those changes in, and a revert could take them away, and the
    server would run other code than the one that was installed. Hyperloom 1.x commits such a tree too.

    Returns how many paths it committed, and how many are uncommitted after it: a submodule's own changes are not
    this repository's to commit. A clean tree is left alone. What an import or a build writes is left out, as in a
    tree the front door makes a repository: ``EXCLUDES`` go into the repository's local excludes, which no commit
    carries. The commit runs none of the repository's hooks: it is a record of the tree, not a contribution to it."""
    environ = os.environ if environ is None else environ
    if not uncommitted(tree):
        return 0, 0
    where = _git(tree, "rev-parse", "--git-path", "info/exclude").stdout.strip()
    if where:
        exclude = Path(where) if Path(where).is_absolute() else tree / where
        held = exclude.read_text(encoding="utf-8").splitlines() if exclude.is_file() else []
        missing = [line for line in EXCLUDES if line not in held]
        if missing:
            exclude.parent.mkdir(parents=True, exist_ok=True)
            with exclude.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(missing) + "\n")
    before = uncommitted(tree)
    if not before:
        return 0, 0
    env = {**environ, **identity(tree, environ)}
    for step in (("add", "-A"), ("commit", "-q", "--no-verify", "-m", STOOD_COMMIT)):
        if step[0] == "commit" and _git(tree, "diff", "--cached", "--quiet").returncode == 0:
            return 0, before  # nothing of this repository's own to commit
        done = _git(tree, *step, env=env)
        if done.returncode != 0:
            raise Refused(
                f"cannot commit {tree} as it stands: {done.stderr.strip() or done.stdout.strip()}",
                "commit what is uncommitted there, or give another source tree with --framework-path",
            )
    after = uncommitted(tree)
    return before - after, after


def unfinished(tree: Path) -> bool:
    """Whether ``tree`` holds a repository the front door made and did not finish: one the campaign's tree is still
    owed to, or one with no commit."""
    return (tree / ".git").is_dir() and ((tree / ".git" / OWED).exists() or not head(tree))


def laid_in(tree: Path) -> bool:
    """Whether a repository made for a resume has had the campaign's tree laid into it: the mark names the commit
    the repository was made with, and the tree is at another. A repository with no mark owes nothing."""
    mark = tree / ".git" / OWED
    if not mark.exists():
        return True
    try:
        made = mark.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    return bool(made) and head(tree) not in ("", made)


def settle(tree: Path) -> None:
    """The campaign's tree is laid into ``tree``: take the mark off."""
    (tree / ".git" / OWED).unlink(missing_ok=True)


def unmake(tree: Path) -> None:
    """Take away the repository the front door made of ``tree``, so that the tree is as it was found: the files of the
    tree are put back to the repository's first commit, which is the tree as it was found."""
    first = _git(tree, "rev-list", "--max-parents=0", "HEAD").stdout.split()
    if first:
        _git(tree, "reset", "-q", "--hard", first[-1])
        _git(tree, "clean", "-qfd")
    shutil.rmtree(tree / ".git", ignore_errors=True)


__all__ = [
    "EXCLUDES",
    "FIRST_COMMIT",
    "IDENTITY",
    "OWED",
    "STOOD_COMMIT",
    "commit_as_it_stands",
    "find",
    "first_commit",
    "has_commit",
    "head",
    "identity",
    "is_repository",
    "laid_in",
    "make_repository",
    "settle",
    "uncommitted",
    "unfinished",
    "unmake",
    "writable",
]

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Arbor's dossiers and maps as files, for its adapter (:mod:`~hyperloom.specialist.arbor_adapter`).

Where Arbor keeps a dossier in its checkout and what it names the directory; the dossier a run wrote, told from the
ones Arbor ships; the copy a branch is given of the session's dossier, and the note when there is none to copy; and
the map a run set and did not start. Each reads or writes files of an agent's checkout or session, which the agent
writes: git is asked with no program the checkout's config names run (:func:`pinned_git`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath

from hyperloom.repo.isolated_git import blank_driver_programs, trusting
from hyperloom.specialist.component_agent import ENCODING, MB_DIR
from hyperloom_common.git_safety import git_argv, git_env
from hyperloom_common.shared_storage import copy_shared_tree, make_shared_dirs, write_shared_text

#: The file of a dossier pass's map, in its session.
MAP_FILE = "directions.json"
#: Where a map Arbor set and did not start is written as a map of its own, beside :data:`MAP_FILE` (:func:`set_map`).
SET_MAP_FILE = "directions.set.json"
#: What Arbor turns into one ``-`` when it makes a directory name of a campaign's identity (its ``chapters.slug``).
_NOT_NAMED = re.compile(r"[^a-z0-9.]+")
#: Where Arbor's dossier skill writes a dossier in its checkout and looks one up: a directory per dossier, with its
#: index. Arbor ships dossiers of its own there, which git tracks.
DOSSIER_DIR = "docs/dossier"
DOSSIER_INDEX = "README.md"
#: Where its agent writes a dossier when it works from its session: under :data:`DOSSIER_DIR` there, or under this.
#: Which of the two is the agent's own choice, so a dossier is looked for in both.
SESSION_DOSSIER_DIRS = (DOSSIER_DIR, "dossier")
#: Where a dossier is copied before it gets its name in the checkout: outside :data:`DOSSIER_DIR`, where a copy cut short
#: would pass for a dossier.
_COPYING = f"{MB_DIR}/dossier-copying"
#: How long a git command in an agent's checkout or workspace may take: it reads the index or one object.
_GIT_TIMEOUT_S = 60.0


def directory_name(identity: str) -> str:
    """The directory under :data:`DOSSIER_DIR` Arbor gives the dossier of the campaign named ``identity``: the name
    as Arbor makes a directory name of it (lower case, each run of characters other than letters, digits and the dot
    as one ``-``, none at either end). Arbor looks for a run's dossier there alone, and tells its agent whether one
    is."""

    return _NOT_NAMED.sub("-", identity.lower()).strip("-.") or "campaign"


def carry_dossier(checkout: Path, dossier: Path, name: str = "") -> None:
    """Copy ``dossier``, the one the session's dossier pass wrote, into ``checkout``'s :data:`DOSSIER_DIR` as
    ``name``, the directory Arbor looks the branch's dossier up in (:func:`directory_name`), or under its own name
    without one: a branch run on a share of the pass's map has no bootstrap round to write its own. The agent that
    wrote it named its directory as it chose, and under that name Arbor tells the branch's agent no dossier is there
    yet. One already there stays: it is whole, since a copy gets that name only once it is made. A link in the dossier is
    copied as the link."""

    target = checkout / DOSSIER_DIR / (name or dossier.name)
    if not dossier.is_dir() or target.exists():
        return
    copying = checkout / _COPYING
    shutil.rmtree(copying, ignore_errors=True)  # what a start that was killed left
    try:
        copy_shared_tree(dossier, copying)
        make_shared_dirs(target.parent)
        os.rename(copying, target)
    finally:
        shutil.rmtree(copying, ignore_errors=True)


def dossier_notes(checkout: Path, dossier: str | None) -> tuple[str, ...]:
    """A note for the branch when ``dossier``, the session's dossier pass's, is named but neither there nor already in
    ``checkout``, as a copy an earlier start carried: :func:`carry_dossier` copies nothing then, and the branch runs
    on its share with no dossier. A copy is a dossier git does not track there; when git cannot list the ones it
    tracks (:func:`shipped`), no dossier can be told for a copy, and the note is given."""

    if not dossier or Path(dossier).is_dir():
        return ()
    ships = shipped(checkout)
    if ships is not None and _written(checkout / DOSSIER_DIR, ships):
        return ()
    return (f"the dossier pass's dossier {dossier} is not there: started without a dossier",)


def pass_dossier(checkout: Path, session: Path) -> Path | None:
    """The dossier a run in ``checkout`` wrote, a dossier pass's or a branch's: the newest directory with an index
    under :data:`DOSSIER_DIR` of the checkout, where git does not track it (the ones it tracks are Arbor's own), or
    in the run's ``session``, where its agent writes it when it works from there (:data:`SESSION_DOSSIER_DIRS`);
    ``None`` when it wrote none."""

    written = _written(checkout / DOSSIER_DIR, shipped(checkout) or frozenset())
    for directory in SESSION_DOSSIER_DIRS:
        written.extend(_written(session / directory, frozenset()))
    return max(written, key=lambda path: (path / DOSSIER_INDEX).stat().st_mtime, default=None)


def shipped(checkout: Path) -> frozenset[str] | None:
    """The dossiers ``checkout`` ships, the ones git tracks under :data:`DOSSIER_DIR`, read with no program the
    checkout's config names run (:func:`pinned_git`): Arbor writes it. ``None`` when git could not list them."""

    try:
        listed = pinned_git(checkout, "ls-files", "--", DOSSIER_DIR)
    except (OSError, subprocess.SubprocessError):
        return None
    if listed.returncode != 0:
        return None
    depth = len(PurePosixPath(DOSSIER_DIR).parts)
    tracked = (PurePosixPath(line).parts for line in listed.stdout.splitlines())
    return frozenset(parts[depth] for parts in tracked if len(parts) > depth)


def pinned_git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """``git <args>`` in the repository at ``cwd``, an agent's checkout or workspace, which the agent writes: used
    whoever owns it, with no program its config names run, its driver programs among them, no transport and no object
    fetched behind the command (:mod:`~hyperloom.repo.isolated_git`).

    Raises:
        OSError: The config could not be read to blank its driver programs (nothing was run).
        subprocess.SubprocessError: As ``subprocess.run``.
    """

    env = git_env()
    trusted = trusting(cwd)
    blanked = blank_driver_programs(cwd, env, *trusted)
    return subprocess.run(
        git_argv(*trusted, *blanked, *args),
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=_GIT_TIMEOUT_S,
        check=False,
    )


def _written(root: Path, ships: frozenset[str]) -> list[Path]:
    """The directories of ``root`` with a dossier index, but for the ones it ``ships``."""

    if not root.is_dir():
        return []
    return [path for path in root.iterdir() if path.name not in ships and (path / DOSSIER_INDEX).is_file()]


def set_map(session: Path) -> Path | None:
    """The map a run in ``session`` set and did not start, written beside its map file as a map of its own that
    the adapter's split takes; ``None`` when the session holds none.

    Arbor keeps a map its agent has written apart from the active one (``pending`` in its map file) until its next
    iteration starts it, and a dossier pass exits ``mapped`` only then. A pass whose time ends between the two, or
    that waits there for a profile, has written its map whole all the same: its directions are these."""

    try:
        document = json.loads((session / MAP_FILE).read_text(encoding=ENCODING))
    except (OSError, ValueError):
        return None
    waiting = document.get("pending") if isinstance(document, dict) else None
    directions = waiting.get("directions") if isinstance(waiting, dict) else None
    if not isinstance(directions, list) or not directions:
        return None
    written = session / SET_MAP_FILE
    write_shared_text(written, json.dumps({"directions": directions}, indent=1) + "\n")
    return written


__all__ = [
    "DOSSIER_DIR",
    "DOSSIER_INDEX",
    "MAP_FILE",
    "SESSION_DOSSIER_DIRS",
    "SET_MAP_FILE",
    "carry_dossier",
    "directory_name",
    "dossier_notes",
    "pass_dossier",
    "pinned_git",
    "set_map",
    "shipped",
]

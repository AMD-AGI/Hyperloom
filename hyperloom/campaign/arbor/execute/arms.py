# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""An A/B's arm is every tree the server runs, not the workspace alone.

Arbor's own A/B (arbor/ab.py) switched the workspace between two commits and left the editable packages as they
were. Both arms then served the campaign's current packages, so a campaign whose KEEPs are in one (a kernel's sources
and tables) read no gain against its base, and its round end did not confirm.

Here an arm also names a commit for each editable tree (arbor/execute/trees.py), and what a compiled package's
sources were built into goes with them (arbor/execute/builds.py):

- ``begin`` notes where each tree stands and links its libraries (the snapshot ``start``).
- ``enter`` sets each tree to the arm's commit. For a tree whose libraries were built from other sources than the
  arm's, the arm's own snapshot is put in place when it has one; the first time, the libraries are removed, so the
  package builds the arm's at its first use, as at a revisit. An arm whose trees are where the A/B started uses the
  ``start`` snapshot: the kept point's own binaries, byte for byte.
- ``leave`` links the arm's libraries as its server left them, so its next round builds nothing.
- ``restore`` puts every tree and its libraries back where ``begin`` found them, and removes the snapshots.

``<session>/arms.json`` holds this while an A/B runs. A start that finds it (the A/B's process was killed) calls
``restore`` before anything else reads the trees (``pending``).

What an arm's first start costs is the package's own build of what the server loads; every later switch is a
listing and a link for each library. A base commit that is no longer in its repository (a new container, whose trees
start from what a launcher laid down) leaves that tree as it is for the arm and is reported (``missing``): the A/B
then measures nothing of that package's gain, and says so. Under a host nothing here runs: the trees are the host's.
"""

from __future__ import annotations

import json
import logging
import shlex
import time
from pathlib import Path

from arbor.execute import builds
from arbor.execute import trees as _trees
from arbor.execute.trees import _git

log = logging.getLogger(__name__)

FILE = "arms.json"
#: The arms' libraries, linked under each library tree's git directory: ``arbor-arms/<snapshot>/``.
DIR = "arbor-arms"
START = "start"
_REV_PARSE, _HEAD = "rev-parse", "HEAD"


def _load(session_dir) -> dict:
    try:
        doc = json.loads((Path(session_dir) / FILE).read_text())
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _save(session_dir, doc: dict) -> None:
    part = Path(session_dir) / f".{FILE}.tmp"
    part.write_text(json.dumps(doc, indent=1) + "\n")
    part.replace(Path(session_dir) / FILE)


def pending(session_dir) -> bool:
    """Whether an A/B's arms are noted as in place: its process was killed before it put the trees back."""
    return bool(_load(session_dir).get("start"))


def base(session_dir) -> dict[str, str]:
    """Each editable tree's commit at the campaign's start in this container (``<session>/trees.json``)."""
    return dict(_trees.baselines(session_dir))


def _library_trees(config: dict) -> dict[str, list[str]]:
    """``{library tree: the trees whose sources are built into it}`` (a tree feeds itself unless its entry names
    another, ``builds.library_tree``)."""
    out: dict[str, list[str]] = {}
    for tree in _trees.paths(config):
        out.setdefault(builds.library_tree(config, tree), []).append(tree)
    return {lib: sorted(feeds) for lib, feeds in out.items() if lib in _trees.paths(config)}


def _tree_of(container: str, tree: str, sha: str) -> str:
    return _git(container, tree, _REV_PARSE, f"{sha}^{{tree}}")


def _exists(container: str, tree: str, sha: str) -> bool:
    try:
        _git(container, tree, "cat-file", "-e", f"{sha}^{{commit}}")
        return True
    except RuntimeError:
        return False


def _name(label: str) -> str:
    """An arm's label as a directory's name."""
    import re

    return re.sub(r"[^A-Za-z0-9_.-]", "-", str(label))[:60] or "arm"


def _snapshot(container: str, tree: str, name: str) -> dict[str, str]:
    """Link ``tree``'s libraries under its git directory as the snapshot ``name``, replacing one of that name; the
    list, as ``builds.built`` gives it."""
    where = shlex.quote(f"{DIR}/{name}")
    script = (
        f'd="$(git rev-parse --absolute-git-dir)/"{where}; rm -rf "$d.new"; mkdir -p "$d.new"; '
        f"{builds._LIST} | while IFS= read -r -d '' f; do "
        f'mkdir -p "$d.new/$(dirname "$f")"; ln "$f" "$d.new/$f" 2>/dev/null || cp -p "$f" "$d.new/$f"; '
        f'{builds._STAT} "$f"; done; rm -rf "$d"; mv "$d.new" "$d"'
    )
    return builds._parse(builds._bash(container, tree, script))


def _copies(container: str, tree: str, name: str) -> dict[str, str]:
    where = shlex.quote(f"{DIR}/{name}")
    return builds._parse(
        builds._bash(
            container,
            tree,
            f'd="$(git rev-parse --absolute-git-dir)/"{where}; [ -d "$d" ] || exit 0; cd "$d"; '
            f"find . -type f -print0 | sed -z 's|^\\./||' | xargs -0 -r {builds._STAT}",
        )
    )


def _place(container: str, tree: str, name: str, listed: dict[str, str]) -> tuple[int, int]:
    """Make ``tree``'s libraries the snapshot ``name``'s (``listed``, as it was taken): each put in place from its
    link, and every other library removed. A link that no longer reads as listed (a build rewrote the file where it
    stood) is not used: that library is removed and built again. How many were put in place, and how many removed."""
    now, copies = builds.built(container, tree), _copies(container, tree, name)
    good = [p for p, stat in listed.items() if builds._same_bytes(copies.get(p), stat)]
    back = [p for p in good if now.get(p) != listed[p]]
    remove = [p for p in now if p not in good]
    where = shlex.quote(f"{DIR}/{name}")
    script = (
        f'd="$(git rev-parse --absolute-git-dir)/"{where}; '
        "while IFS= read -r -d '' op && IFS= read -r -d '' f; do "
        'if [ "$op" = back ]; then mkdir -p "$(dirname "$f")"; '
        'ln -f "$d/$f" "$f" 2>/dev/null || cp -p "$d/$f" "$f"; else rm -f -- "$f"; fi; done'
    )
    builds._bash(
        container, tree, script, "".join(f"back\0{p}\0" for p in back) + "".join(f"remove\0{p}\0" for p in remove)
    )
    return len(back), len(remove)


def _clear(container: str, tree: str) -> int:
    """Remove every library of ``tree``: its package builds what the server loads at its first use."""
    had = len(builds.built(container, tree))
    builds._bash(container, tree, f"{builds._LIST} | xargs -0 -r rm -f --")
    return had


def begin(container: str, config: dict, session_dir) -> dict:
    """Note where every editable tree stands and link its libraries, once for an A/B; the record. ``{}`` when there
    are no editable trees (under a host, or a campaign with none). RuntimeError for a tree with uncommitted changes:
    a checkout would lose them."""
    trees = _trees.paths(config)
    if not container or not trees:
        return {}
    doc = _load(session_dir)
    cid = _trees._container_id(container)
    if doc.get("start") and doc.get("container") == cid:
        return doc
    from arbor.execute.workspace import has_changes

    refs, commits = {}, {}
    for tree in trees:
        if has_changes(container, tree):
            raise RuntimeError(f"{tree} has uncommitted changes, which a checkout would lose")
        commits[tree] = _git(container, tree, _REV_PARSE, _HEAD)
        refs[tree] = _git(container, tree, "symbolic-ref", "-q", "--short", _HEAD, check=False) or commits[tree]
    libs = _library_trees(config)
    doc = {
        "container": cid,
        "ts": time.time(),
        "start": {"refs": refs, "commits": commits},
        "arms": {},
        "snaps": {START: {lib: _snapshot(container, lib, START) for lib in libs}},
        "in_place": dict.fromkeys(libs, START),
    }
    _save(session_dir, doc)
    return doc


def enter(container: str, config: dict, session_dir, label: str, commits: dict[str, str] | None) -> dict:
    """Set every editable tree to the arm ``label``'s commit (``commits``: ``{tree: sha}``; a tree it does not name
    stays where the A/B started), with the libraries its sources are built into.

    ``{"trees": {tree: sha}, "missing": [trees whose commit is not in the repository, left as they are], "rebased":
    [trees set to a baseline that is a later container's than the campaign's first, so not the campaign's start],
    "built_anew": [library trees whose libraries were removed for the arm to build; one that held none is not
    named], "placed": [library trees given
    the arm's snapshot]}``; ``{}`` without editable trees. An arm with a tree in ``missing`` or ``rebased`` does not
    measure that package's gain."""
    doc = begin(container, config, session_dir)
    if not doc:
        return {}
    start = doc["start"]["commits"]
    at: dict[str, str] = {}
    missing: list[str] = []
    for tree in _trees.paths(config):
        sha = (commits or {}).get(tree) or start[tree]
        if not _exists(container, tree, sha):
            missing.append(tree)
            sha = _git(container, tree, _REV_PARSE, _HEAD)
        else:
            _git(container, tree, "checkout", "-q", "-f", sha)
        at[tree] = sha
    # A tree set to its baseline, where the baselines are a later container's than the campaign's first: the commit
    # is there and is not the campaign's start, so the arm holds the package's earlier KEEPs without a sign of it.
    marks = base(session_dir)
    moved = [
        t
        for t in at
        if t not in missing and (commits or {}).get(t) and marks.get(t) == at[t] and _trees.rebased(session_dir)
    ]
    out = {"trees": at, "missing": missing, "rebased": moved, "built_anew": [], "placed": []}
    snap_of: dict[str, str] = {}
    for lib, feeds in _library_trees(config).items():
        same = all(_tree_of(container, t, at[t]) == _tree_of(container, t, start[t]) for t in feeds)
        name = START if same else _name(label)
        snap_of[lib] = name
        if doc["in_place"].get(lib, START) == name:
            continue
        listed = (doc["snaps"].get(name) or {}).get(lib)
        if listed is None:
            # A tree that held no library has nothing to build anew: a package of Python alone was named here, and
            # read as a build that never happened.
            if _clear(container, lib):
                out["built_anew"].append(lib)
        else:
            _place(container, lib, name, listed)
            out["placed"].append(lib)
        doc["in_place"][lib] = name
    doc["arms"][label] = {"commits": at, "snaps": snap_of, "missing": missing}
    _save(session_dir, doc)
    return out


def leave(container: str, config: dict, session_dir, label: str) -> None:
    """After the arm ``label``'s server has stopped: link its libraries as they are now, so its next round puts them
    in place and builds nothing. Never raises: an arm that could not be linked builds again."""
    doc = _load(session_dir)
    arm = (doc.get("arms") or {}).get(label)
    if not arm:
        return
    for lib, name in (arm.get("snaps") or {}).items():
        if doc["in_place"].get(lib) != name:
            continue
        try:
            doc["snaps"].setdefault(name, {})[lib] = _snapshot(container, lib, name)
        except Exception as exc:  # the arm is entered with what could be linked, and the log says what could not
            log.debug("leave: a library tree could not be linked for the arm", exc_info=True)
            doc["snaps"].get(name, {}).pop(lib, None)
            print(
                f"[arbor] arms: {lib}'s libraries could not be linked for the arm {label} ({str(exc)[:160]}): "
                f"its next round builds them again"
            )
    _save(session_dir, doc)


def restore(container: str, config: dict, session_dir) -> list[str]:
    """Put every editable tree and its libraries back where ``begin`` found them, and forget the arms; what could not
    be put back, each as a line (``[]`` when all is as it was, and when no A/B's arms were noted)."""
    doc = _load(session_dir)
    if not doc.get("start"):
        return []
    failed: list[str] = []
    for tree, ref in (doc["start"].get("refs") or {}).items():
        try:
            _git(container, tree, "checkout", "-q", "-f", ref)
        except RuntimeError as exc:
            failed.append(f"{tree}: not back at {ref} ({str(exc).strip().splitlines()[-1][:160]})")
    for lib, listed in ((doc.get("snaps") or {}).get(START) or {}).items():
        try:
            _place(container, lib, START, listed)
            builds._bash(container, lib, f'rm -rf "$(git rev-parse --absolute-git-dir)/"{shlex.quote(DIR)}')
        except Exception as exc:  # every library tree is tried; what failed is returned
            log.debug("restore: a library tree could not be put back", exc_info=True)
            failed.append(f"{lib}: its libraries are not the ones the A/B started with ({str(exc)[:160]})")
    if not failed:
        (Path(session_dir) / FILE).unlink(missing_ok=True)
        builds.note(container, config, session_dir)
    return failed

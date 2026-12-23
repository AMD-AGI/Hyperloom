# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What an editable tree's sources were built into, and how it goes back with them.

A restore sets a tree's sources back to the kept point (arbor/execute/kept.py). What was built from them stayed: the
shared libraries are kept out of every commit (arbor/execute/trees.py ``EXCLUDES``), and ``git clean`` leaves ignored
files. A package that builds a library only when it is missing then went on loading the one built from a change the
session had taken back. The tree said the kept sources, the server ran the reverted change's binary, and the next
KEEP was measured on it.

So the libraries go back with the sources:

- **At every kept point** (``note``, from ``kept.record``) each tree's built libraries are listed in
  ``<session>/builds.json`` with their size and time, and linked into the tree's git directory (``arbor-builds/``).
  A link costs no space, and a build that replaces a library leaves the linked one as it was. What the tree's
  sources were when its list was made is recorded with the list (``sources``: the tree of its HEAD).
- **When a change to a tree is taken back** (``sweep``, from ``kept.restore`` and ``kept.refresh``), each library of
  that tree that is new or different since the kept point is dealt with: one the kept point had is put back from its
  link; one it did not have is removed, and so is one that was rewritten in place (its link changed with it). A
  removed library is built again from the kept sources when the package next needs it.
- **A tree whose sources did not change keeps the libraries its list has.** Unchanged is told by content: the
  tree's sources, and those of every package built into it, are the ones recorded with the list. A tree with none
  recorded, or other ones, is listed as it stands. What was built in an unchanged tree meanwhile joins the list
  when the list did not have it: its sources are the kept ones, so that library is theirs. A library the list had
  that is another file now, or is gone, is not what a change to the tree built (a package's own tool built it
  again, say). At a kept point that is not a KEEP, and after a sweep, it goes back from its link (``note`` with
  ``same``). One that was rewritten where it stood cannot go back, its link having changed with it: it is left,
  the list keeps its own entry and so refuses the file, and the log and the record (``put_back``, ``refused``)
  say so, once for as long as it is the same file.
- **A KEEP keeps what it measured.** Its gate measured the server on the libraries as they stand, so at a KEEP
  nothing goes back and the list takes them. One that was built again with no change to its sources is said in
  the log and recorded (``put_back``, under ``kept``). This holds only for the kept point a gate has just
  measured (``kept.record`` at an iteration's end). A KEEP's point that is recorded again at a pass's start, or
  moved by an integration (``kept.move``), is treated as any other kept point: what was built again or
  rewritten since the gate ran is not what it measured.
- **What a KEEP kept that way is carried to another container.** A session that goes on in a new container (a
  hand-over, a restore) has the image's libraries there, or ones built from the kept sources, and no source says
  how the kept one was built. The list and the links are the old container's and are not taken; the ``kept``
  entries of ``put_back`` are, into the new container's record, and its first note says each: which iteration's
  KEEP was measured on which libraries that are not here. A later container says it again. The kept bar is not
  measured again by this: it still holds what that KEEP measured.
- **A package whose libraries are in another package's tree** says so in the config (an editable package's
  ``built_into``): an installed wheel may keep its sources in one directory and what they are built into in
  another. A change to the first is then a change that touched the second's libraries.
- **When a taken-back change is put back for a revisit** (``again``, from ``revisit.apply``), the libraries that were
  taken back with it are removed, so they are built from its sources and not served from the kept point's.

The same list answers a second question (``unbuilt``): whether an iteration that changed a library's sources
built anything. One that did not was served on the kept point's binaries, and its bench reads the kept tree.

What this does not see: why a library that was built again with no change to its sources differs. One built with a
compile flag that a change set in the server's environment reads like one a tool built again: it is put back at any
kept point that is not a KEEP, and kept and said at a KEEP. Nor does it see sources that moved forward without a
build (a commit the harness made between passes: ``kept.refresh`` says so in the log). Under a host nothing here
runs: the trees are the host's.
"""

from __future__ import annotations

import json
import logging
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from arbor.execute import trees as _trees
from arbor.execute.workspace import run_in

_logger = logging.getLogger(__name__)

FILE = "builds.json"
#: What counts as built: the shared libraries git ignores in the tree. Objects and build directories are not served.
BUILT = "*.so"
#: The kept point's libraries, linked under the tree's git directory.
KEPT_DIR = "arbor-builds"
#: How many taken-back iterations keep their list of libraries, for a revisit.
TAKEN_KEEP = 200
#: How many libraries a line of the log names before it says there are more.
_NAMED = 4

_LIST = "git ls-files -z --others --ignored --exclude-standard -- " + shlex.quote(BUILT)
#: A library's size, its time to the nanosecond, and its inode: a build that replaces it gives it a new inode, and
#: one that rewrites it where it stands a new time.
_STAT = "stat --printf='%s %.9Y %i %n\\0'"


def _bash(container: str, tree: str, script: str, data: str | None = None) -> str:
    extra = {"input": data} if data is not None else {}
    r = run_in(
        container,
        ["bash", "-c", f"set -e; cd {shlex.quote(tree)}; {script}"],
        capture_output=True,
        text=True,
        timeout=900,
        **extra,
    )
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "").strip()[-300:] or f"exit {r.returncode}")
    return r.stdout


def _parse(out: str) -> dict[str, str]:
    """``{path: "<size> <mtime> <inode>"}`` from ``_STAT``'s records."""
    found: dict[str, str] = {}
    for record in out.split("\0"):
        fields = record.split(" ", 3)
        if len(fields) == 4 and fields[3]:
            found[fields[3]] = " ".join(fields[:3])
    return found


def _same_bytes(a: str | None, b: str | None) -> bool:
    """Whether two records are of the same content as far as size and time say: a copy has an inode of its own."""
    return bool(a and b) and a.split(" ")[:2] == b.split(" ")[:2]


def built(container: str, tree: str) -> dict[str, str]:
    """The tree's built libraries as they are now: ``{path: "<size> <mtime> <inode>"}``."""
    return _parse(_bash(container, tree, f"{_LIST} | xargs -0 -r {_STAT}"))


def _kept_copies(container: str, tree: str) -> dict[str, str]:
    """The kept point's libraries as their links are now, by the same paths."""
    return _parse(
        _bash(
            container,
            tree,
            f'd="$(git rev-parse --absolute-git-dir)/{KEPT_DIR}"; [ -d "$d" ] || exit 0; cd "$d"; '
            f"find . -type f -print0 | sed -z 's|^\\./||' | xargs -0 -r {_STAT}",
        )
    )


def _link(container: str, tree: str) -> dict[str, str]:
    """Link the tree's libraries into its git directory, replacing the links of the kept point before; the list."""
    script = (
        f'd="$(git rev-parse --absolute-git-dir)/{KEPT_DIR}"; rm -rf "$d.new"; mkdir -p "$d.new"; '
        f"{_LIST} | while IFS= read -r -d '' f; do "
        f'mkdir -p "$d.new/$(dirname "$f")"; ln "$f" "$d.new/$f" 2>/dev/null || cp -p "$f" "$d.new/$f"; '
        f'{_STAT} "$f"; done; rm -rf "$d"; mv "$d.new" "$d"'
    )
    return _parse(_bash(container, tree, script))


def load(session_dir: str | Path) -> dict:
    try:
        doc = json.loads((Path(session_dir) / FILE).read_text())
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _save(session_dir: str | Path, doc: dict) -> None:
    part = Path(session_dir) / f".{FILE}.tmp"
    part.write_text(json.dumps(doc, indent=1) + "\n")
    part.replace(Path(session_dir) / FILE)


def _mine(container: str, session_dir: str | Path) -> dict:
    """The session's record when it is this container's; a new container's trees have libraries of their own."""
    doc = load(session_dir)
    return doc if doc.get("container") == _trees._container_id(container) else {}


def _names(paths: list[str]) -> str:
    """Up to four of ``paths`` for a line of the log, and that there are more."""
    return ", ".join(paths[:_NAMED]) + (", ..." if len(paths) > _NAMED else "")


@dataclass(frozen=True)
class Same:
    """What a kept point asks of ``note`` for each tree whose sources did not change since its list was made: the
    libraries the list had that are other files now go back. ``iteration``: whose end this is (0 at a start).
    ``keep``: the kept point is a KEEP whose gate has just measured the server on the libraries as they stand:
    nothing goes back, the list takes them, and the ones that were built again are said. Never set for a point
    recorded again later, whatever its verdict was."""

    iteration: int = 0
    keep: bool = False


@dataclass(frozen=True)
class _Noted:
    """One tree as ``note`` leaves it: its list, the libraries refused in it as they stand now, and what the log
    and the record say of it (``back``, ``refused`` and, at a KEEP, ``kept``: nothing to say when all are empty)."""

    listed: dict[str, str]
    refused: dict[str, str]
    said: dict[str, list[str]]


#: What ``_differing`` finds in a tree that nobody asked about, or whose sources changed.
_NOTHING: dict[str, list[str]] = {"back": [], "refused": []}


def _source_id(container: str, tree: str) -> str | None:
    """``tree``'s committed sources as one id: the tree of its HEAD. None when it cannot be read; a list made then
    does not say what it was built from."""
    try:
        return _bash(container, tree, "git rev-parse 'HEAD^{tree}'").strip() or None
    except (RuntimeError, OSError, subprocess.SubprocessError):
        return None


def _unchanged(config: dict, recorded: dict, now: dict) -> set[str]:
    """The trees whose libraries were built from sources that did not change since their list was made: the
    tree's own and those of every package built into it (``library_tree``) have now (``now``) the id that was
    recorded with the list (``recorded``). A tree with no recorded id is not one: nothing says what its list was
    built from, and the list takes what stands."""
    still = {t for t, sources in now.items() if sources and recorded.get(t) == sources}
    return {t for t in still if all(s in still for s in now if library_tree(config, s) == t)}


def _differing(container: str, tree: str, was: dict[str, str]) -> dict[str, list[str]]:
    """In a tree whose sources did not change: the libraries its list had (``was``) that are other files now, or
    are gone. ``{"back": [...], "refused": [...]}``: the first are the ones whose link still holds the listed
    bytes, which can go back; the second were rewritten where they stood, their link with them, and cannot. It
    changes nothing: ``note`` acts on what it finds, or at a KEEP does not."""
    now, copies = built(container, tree), _kept_copies(container, tree)
    differ = [p for p, stat in was.items() if now.get(p) != stat]
    return {
        "back": sorted(p for p in differ if _same_bytes(copies.get(p), was[p])),
        "refused": sorted(p for p in differ if p in now and not _same_bytes(copies.get(p), was[p])),
    }


def _at_keep(found: dict[str, list[str]]) -> dict[str, list[str]]:
    """What ``_differing`` found, as a KEEP takes it: nothing goes back and nothing is refused. The gate measured
    the server on these libraries as they stand, so they are the KEEP's, and are said (``kept``)."""
    return {"back": [], "refused": [], "kept": sorted(found["back"] + found["refused"])}


def _note_tree(container: str, tree: str, was: dict[str, str], same: Same | None, refused: dict[str, str]) -> _Noted:
    """One tree of ``note``: what is to go back does, and the tree is linked and listed. ``same`` is the kept
    point's ask where the tree's sources did not change since its list (``was``) was made; None for any other
    tree, whose list takes what stands. A library that was rewritten where it stood is not taken: the list keeps
    what it had there. ``refused``: the ones refused before, as they stood then; one that is the same file still
    is not said again."""
    found = _differing(container, tree, was) if same and was else _NOTHING
    did = _at_keep(found) if same and same.keep else found
    if did["back"]:
        _act(container, tree, did["back"], [])
    listed = _link(container, tree)
    held = {p: listed[p] for p in did["refused"]}
    said = {**did, "refused": [p for p in held if refused.get(p) != held[p]]}
    return _Noted({**listed, **{p: was[p] for p in held}}, held, said)


def _said_as_kept(tree: str, did: dict[str, list[str]], iteration: int) -> str:
    """The log's line for a tree whose sources did not change and whose libraries did, at the kept point of
    ``iteration`` (0: a start): what went back, what was refused, what a KEEP kept (``_note_tree``'s ``said``)."""
    back, refused, kept = did["back"], did["refused"], did.get("kept", [])
    said = [
        f"{len(back)} put back as the kept point had {'it' if len(back) == 1 else 'them'}" if back else "",
        (
            f"{len(refused)} rewritten in place and left as {'it is' if len(refused) == 1 else 'they are'} (no "
            f"link holds the kept one, so the kept point's list keeps its own entry)"
        )
        if refused
        else "",
        (
            f"{len(kept)} kept as {'it is' if len(kept) == 1 else 'they are'} with this KEEP, which was "
            f"measured on the libraries as they stand"
        )
        if kept
        else "",
    ]
    return (
        f"[arbor] builds: {tree}'s sources are the kept point's still "
        f"({f'iteration {iteration}' if iteration else 'the start'}), and what they were built into was built "
        f"again or removed with no change to them: {'; '.join(s for s in said if s)} "
        f"({_names(back + refused + kept)})"
    )


def _filled(record: dict) -> dict:
    """``record`` without its empty entries."""
    return {key: value for key, value in record.items() if value}


def _said_so_far(doc: dict, put: dict[str, dict], held: dict[str, dict], same: Same | None) -> dict:
    """The record's two keys that are written only when they hold something. ``put_back``: what kept points put
    back, refused or kept with a KEEP, the record's own (``doc``) with this one's (``put``, by tree) under its
    iteration, the last ``TAKEN_KEEP`` iterations. ``refused``: the refused libraries of each tree as they stand
    (``held``), by which a later kept point knows one it has said already.

    The record is read as it is found: an entry that is not in the shape this module writes (a file edited by
    hand) is passed over, not raised on, since ``note`` never raises."""
    was = (
        {k: v for k, v in doc["put_back"].items() if str(k).isdigit()} if isinstance(doc.get("put_back"), dict) else {}
    )
    if put:
        iteration = str(same.iteration if same else 0)
        before = was.get(iteration) if isinstance(was.get(iteration), dict) else {}
        was[iteration] = {**before, **{tree: _with_kept(before.get(tree), did) for tree, did in put.items()}}
    return _filled(
        {"put_back": dict(sorted(was.items(), key=lambda kv: int(kv[0]))[-TAKEN_KEEP:]), "refused": _filled(held)}
    )


def _with_kept(before: dict | None, did: dict[str, list[str]]) -> dict[str, list[str]]:
    """One tree's entry of this note (``did``), with what the record already says a KEEP kept in that tree under
    the same iteration (``before``). A kept point is noted again under its own iteration (a pass's start, a
    carry into another container), and what that note puts back or refuses then must not take the KEEP's
    ``kept`` list out of the record: it is what a later container is told."""
    listed = before.get("kept") if isinstance(before, dict) else None
    held = [p for p in listed if isinstance(p, str)] if isinstance(listed, list) else []
    if not held:
        return did
    return {**did, "kept": sorted({*held, *(did.get("kept") or [])})}


def _kept_elsewhere(other: dict) -> dict[str, dict]:
    """What the KEEPs of another container's record (``other``) kept: its ``put_back`` entries that have a
    ``kept`` list, by iteration and tree, with nothing put back or refused (those were that container's own).
    They are by iteration and not by container: the libraries such a KEEP was measured on were built again there
    with no change to their sources, and no source says how, so a container that starts from the kept sources
    does not have them. Its record takes these entries and its first note says them (``note``)."""
    found: dict[str, dict] = {}
    was = other.get("put_back")
    for iteration, trees in was.items() if isinstance(was, dict) else ():
        kept = {}
        for tree, did in trees.items() if isinstance(trees, dict) else ():
            listed = did.get("kept") if isinstance(did, dict) else None
            names = [p for p in listed if isinstance(p, str)] if isinstance(listed, list) else []
            if names:  # an entry that names no library says nothing: not carried
                kept[tree] = {"back": [], "refused": [], "kept": names}
        if kept and str(iteration).isdigit():
            found[str(iteration)] = kept
    return found


def _said_elsewhere(iteration: str, trees: dict[str, dict]) -> str:
    """The log's line, in a new container, for a KEEP that kept libraries built again in another one."""
    named = "; ".join(f"{tree}: {_names(did['kept'])}" for tree, did in trees.items())
    return (
        f"[arbor] builds: iteration {iteration}'s KEEP was measured, in another container, on libraries that "
        f"were built again with no change to their sources ({named}). They are not in this container, whose "
        f"libraries are the image's or are built from the kept sources: what that KEEP measured may not be "
        f"what the kept tree gives here"
    )


def note(
    container: str, config: dict, session_dir: str | Path, only: list[str] | None = None, same: Same | None = None
) -> dict[str, dict]:
    """Record each tree's libraries as the kept point's, with what its sources are now, and link them (``only``:
    these trees, the others' records kept). ``same``: a kept point's ask, for the trees whose sources did not
    change since their list was made (``_unchanged``): a library the list had goes back first, one that cannot
    keeps the list's entry, and at a KEEP nothing goes back (``_note_tree``); the log and the record's
    ``put_back`` say which. Without it every list takes what stands. Never raises: a tree that cannot be listed
    keeps no list, and nothing of it is taken back."""
    trees = [t for t in _trees.paths(config) if only is None or t in only]
    if not container or not trees:
        return {}
    doc = _mine(container, session_dir)
    other = {} if doc else load(session_dir)  # another container's record, where this one has none yet
    if other.get("trees"):
        # A list made in another container: its links are in that container's trees. Here the libraries are the
        # image's, under whatever sources a launcher laid down, and nothing says they were built from them.
        print(
            "[arbor] builds: this is another container than the one the kept point's libraries were listed in: "
            "the ones here are taken as they are, and were not built from the kept sources by anything Arbor saw"
        )
    # What a KEEP kept there crosses: this container's record takes it, and it is said once here, at the hand-over.
    carried = _kept_elsewhere(other)
    for iteration, kept_there in carried.items():
        print(_said_elsewhere(iteration, kept_there))
    ids = {t: _source_id(container, t) for t in _trees.paths(config)}
    lists, sources = dict(doc.get("trees") or {}), dict(doc.get("sources") or {})
    unchanged = _unchanged(config, sources, ids) if same else set()  # by the ids as they were recorded
    held, put = dict(doc.get("refused") or {}), {}
    for tree in trees:
        try:
            noted = _note_tree(
                container, tree, lists.get(tree, {}), same if tree in unchanged else None, held.get(tree, {})
            )
            lists[tree], sources[tree], held[tree] = noted.listed, ids[tree], noted.refused
            if any(noted.said.values()):
                put[tree] = noted.said
                print(_said_as_kept(tree, noted.said, same.iteration))
        except Exception as exc:  # a kept point is recorded whether or not its libraries could be
            _logger.debug("note: a tree's libraries could not be listed", exc_info=True)
            lists.pop(tree, None)
            sources.pop(tree, None)
            held.pop(tree, None)
            print(
                f"[arbor] builds: could not list what {tree} was built into ({str(exc)[:160]}): a restore of it "
                f"sets its sources back only"
            )
    _save(
        session_dir,
        {
            "container": _trees._container_id(container),
            "trees": lists,
            "taken": doc.get("taken") or {},
            "sources": _filled(sources),
            **_said_so_far(doc or {"put_back": carried}, put, held, same),
            "ts": time.time(),
        },
    )
    return lists


def _act(container: str, tree: str, back: list[str], remove: list[str]) -> None:
    script = (
        f'd="$(git rev-parse --absolute-git-dir)/{KEPT_DIR}"; '
        "while IFS= read -r -d '' op && IFS= read -r -d '' f; do "
        'if [ "$op" = back ]; then mkdir -p "$(dirname "$f")"; '
        'ln -f "$d/$f" "$f" 2>/dev/null || cp -p "$d/$f" "$f"; else rm -f -- "$f"; fi; done'
    )
    data = "".join(f"back\0{p}\0" for p in back) + "".join(f"remove\0{p}\0" for p in remove)
    _bash(container, tree, script, data)


@dataclass(frozen=True)
class TakenBack:
    """A change whose sources went back to the kept point: the trees it ``touched``; the ``iterations`` whose change
    it was, kept with the libraries' paths for a revisit (``again``); and ``why`` it went back, for the log."""

    touched: list[str]
    iterations: list[int] | None = None
    why: str = ""


def _put_back(container: str, tree: str, was: dict) -> tuple[list[str], list[str], list[str]] | None:
    """Put back or remove every library of ``tree`` that is not the kept point's (``was``, its list): the ones put
    back, the ones rewritten in place and the ones built since, each in the order found; None when all are the
    kept point's."""
    now, copies = built(container, tree), _kept_copies(container, tree)
    back = [p for p, stat in was.items() if now.get(p) != stat and _same_bytes(copies.get(p), stat)]
    rewritten = [p for p, stat in was.items() if now.get(p) != stat and not _same_bytes(copies.get(p), stat)]
    new = [p for p in now if p not in was]
    if not (back or rewritten or new):
        return None
    _act(container, tree, back, [*new, *[p for p in rewritten if p in now]])
    return back, rewritten, new


def _said(tree: str, found: tuple[list[str], list[str], list[str]], others: list[str], change: TakenBack) -> str:
    """The log's line for ``tree``, whose libraries went back with the sources: its own, or those of the packages
    built into it (``others``)."""
    back, rewritten, new = found
    touched, why = change.touched, change.why
    said = [
        f"{len(back)} put back as the kept point had {'it' if len(back) == 1 else 'them'}" if back else "",
        f"{len(new)} built since removed" if new else "",
        (
            f"{len(rewritten)} rewritten in place and removed (the kept one could not be put back; it is "
            f"built again when next needed)"
        )
        if rewritten
        else "",
    ]
    names = _names(back + new + rewritten)
    what = (
        f"{tree}'s sources went back{f' ({why})' if why else ''}, and its libraries with them"
        if tree in touched or not others
        else f"the sources of {', '.join(others)} went back{f' ({why})' if why else ''}, and the libraries "
        f"built from them in {tree} with them"
    )
    return f"[arbor] builds: {what}: {'; '.join(s for s in said if s)} ({names})"


def _note_taken(container: str, session_dir: str | Path, done: dict[str, dict], iterations: list[int]) -> None:
    """Keep, for each of ``iterations``, the libraries of the trees a sweep acted in (``done``)."""
    doc = load(session_dir)
    taken = doc.get("taken") or {}
    # For a revisit (``again``): every library of the tree, not only the ones that differed. A package's
    # libraries are a set: one built alone from the returning change may not load beside the kept point's
    # (seen on a serving image, whose prebuilt set did not take one library rebuilt among it), so the revisit
    # has the package build all that the server loads.
    after = _mine(container, session_dir).get("trees") or {}
    for n in iterations:
        taken[str(n)] = {
            tree: sorted({*d["back"], *d["rewritten"], *d["removed"], *(after.get(tree) or {})})
            for tree, d in done.items()
        }
    doc["taken"] = dict(sorted(taken.items(), key=lambda kv: int(kv[0]))[-TAKEN_KEEP:])
    _save(session_dir, doc)


def sweep(container: str, config: dict, session_dir: str | Path, change: TakenBack) -> dict[str, dict]:
    """After the trees' sources went back to the kept point: in each tree the taken-back ``change`` touched, put
    back or remove every library that is not the kept point's; then note all trees as they are.

    What was done, ``{tree: {"back": [...], "removed": [...], "rewritten": [...]}}``, each line of it in the log.
    Never raises."""
    touched = change.touched
    trees = _trees.paths(config)
    if not container or not trees:
        return {}
    kept_lists = _mine(container, session_dir).get("trees") or {}
    done: dict[str, dict] = {}
    # A tree whose sources the change touched has its libraries where its entry says: its own tree, or another
    # package's (``library_tree``).
    hit = {library_tree(config, t) for t in touched}
    # Whose sources went back, for the log: a tree's own, or those of the packages built into it.
    whose = {tree: [t for t in touched if library_tree(config, t) == tree and t != tree] for tree in hit}
    for tree in [t for t in trees if t in hit and t in kept_lists]:
        try:
            found = _put_back(container, tree, kept_lists[tree])
            if found is None:
                continue
            back, rewritten, new = found
            done[tree] = {"back": sorted(back), "removed": sorted(new), "rewritten": sorted(rewritten)}
            print(_said(tree, found, whose.get(tree) or [], change))
        except Exception as exc:  # the sources are back either way, and the log says what is not
            _logger.debug("sweep: a tree's libraries could not be put back", exc_info=True)
            print(
                f"[arbor] builds: WARNING: {tree}'s sources went back and its libraries could not be "
                f"({str(exc)[:200]}): the server may load one built from the change that was taken back"
            )
    # A tree the change did not touch has the sources its list was made from: a library built again there
    # meanwhile goes back, and is not taken as the kept point's. One the harness's own commit moved since has
    # not, and is listed as it stands; one that was just restored has, and is as the kept point had it already.
    note(container, config, session_dir, same=Same((change.iterations or [0])[0]))
    if done and change.iterations:
        _note_taken(container, session_dir, done, change.iterations)
    return done


#: A package's files that are compiled into its libraries, when its config names none (``sources``): by suffix.
#: Good enough for a note; a campaign that wants the check to count names the package's own.
SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu", ".h", ".hpp", ".hip", ".s", ".S")


#: An editable package's key that names the files its libraries are built from: a list of path patterns, as
#: ``fnmatch`` takes them (``*`` crosses directories), beside its ``name`` and ``path``.
SOURCES = "sources"


#: An editable package's key for a package whose libraries are built into another package's tree (an installed
#: wheel that keeps its sources in one directory and what they are built into in another): that package's ``name``
#: or ``path``, one of the config's editable packages.
LIBRARIES = "built_into"


def library_tree(config: dict, tree: str) -> str:
    """The tree that holds the libraries built from ``tree``'s sources: ``tree`` itself, or the editable package
    its entry names (``built_into``). A name that is no editable package's reads as the tree itself
    (``config_errors`` says so)."""
    packages = _trees.editable(config or {})
    for package in packages:
        if str(package["path"]).rstrip("/") != tree:
            continue
        named = str(package.get(LIBRARIES) or "").strip().rstrip("/")
        for other in packages if named else []:
            if named in (other.get("name"), str(other["path"]).rstrip("/")):
                return str(other["path"]).rstrip("/")
    return tree


#: How long a question to a package's tree may take when it is asked for a note alone (a start's, a check's).
NOTE_CALL_S = 30


def inside_repository(container: str, config: dict) -> list[str]:
    """The editable packages whose path is a directory inside a larger git repository (a checkout installed with
    ``pip install -e``, its Python package named as the path): one line for each, for a start's log and for
    ``arbor check``. Such a path is tracked half one way and half the other. A commit and a revert there take the
    whole repository, the kernels' sources beside the package among them; what is uncommitted is put back, and the
    built libraries are listed, for that directory alone; and with no ``sources`` named the never-built check does
    not count a change to them. Naming the repository's root, with ``sources``, makes every step cover the same
    tree. Said, and nothing is refused: it worked as far as it went. Never raises."""
    said: list[str] = []
    try:
        for package in _trees.editable(config or {}):
            tree = str(package["path"]).rstrip("/")
            if tree not in _trees.paths(config or {}):
                continue
            prefix = _trees._git(container, tree, "rev-parse", "--show-prefix", check=False, timeout=NOTE_CALL_S)
            if not prefix.strip():
                continue  # the repository's root, or not a repository yet
            top = _trees._git(container, tree, "rev-parse", "--show-toplevel", check=False, timeout=NOTE_CALL_S)
            name = package.get("name") or tree
            said.append(
                f"{name} ({tree}) is a directory inside the git repository {top or 'above it'}: a commit and "
                f"a revert there take the whole repository, while uncommitted files are put back and built "
                f"libraries are listed for {tree} alone"
                + (
                    ""
                    if package.get(SOURCES)
                    else f", and with no `{SOURCES}` named the never-built check "
                    f"does not count a change to what its libraries are "
                    f"built from"
                )
                + ". Name the repository's root as the package's path"
                + ("" if package.get(SOURCES) else f", with `{SOURCES}` for the files its libraries are built from")
            )
    except Exception:  # a start is not held back by a note that could not be made
        _logger.debug("inside_repository: the note could not be made", exc_info=True)
        return said
    return said


def notes(container: str, config: dict) -> list[str]:
    """What a start says of the campaign's editable packages, and ``arbor check`` before it: a path inside a larger
    repository (``inside_repository``), libraries whose sources are somewhere untracked (``sources_elsewhere``)."""
    return [*inside_repository(container, config), *sources_elsewhere(container, config)]


def sources_elsewhere(container: str, config: dict) -> list[str]:
    """At a start: the editable packages that hold built libraries and fewer source files than libraries in their
    own tree, and that no other package names as where its libraries are built into. What such a package is built
    from is somewhere Arbor does not track (an installed wheel keeps it in a directory beside the package), so a
    change there is neither kept at a KEEP nor taken back at a restore. One line for each, for the log; a guess
    from file names, so it is said and nothing is refused. Never raises."""
    said: list[str] = []
    try:
        packages = _trees.editable(config or {})
        tracked = set(_trees.paths(config or {}))
        fed = {
            library_tree(config, str(p["path"]).rstrip("/"))
            for p in packages
            if library_tree(config, str(p["path"]).rstrip("/")) != str(p["path"]).rstrip("/")
        }
        for package in packages:
            tree = str(package["path"]).rstrip("/")
            if tree not in tracked or tree in fed:
                continue
            libraries = built(container, tree)
            if not libraries:
                continue
            files = _trees._git(container, tree, "ls-files").splitlines()
            sources = [f for f in files if f.endswith(SOURCE_SUFFIXES)]
            if len(sources) < len(libraries):
                name = package.get("name") or tree
                said.append(
                    f"{name} holds {len(libraries)} built libraries and {len(sources)} source files of the "
                    f"kind they are built from ({tree}): their sources are somewhere Arbor does not track, "
                    f"so a change there is neither kept nor taken back. If they are in another directory of "
                    f'the install, add it to editable_packages with `{LIBRARIES}: "{name}"`'
                )
    except Exception:  # a start is not held back by a guess that could not be made
        _logger.debug("sources_elsewhere: the guess could not be made", exc_info=True)
        return said
    return said


def source_patterns(package: dict) -> list[str]:
    """A package's named sources: its ``sources`` as a list of patterns. ``[]`` when it names none, or when the
    value is not a list of strings (``config_errors`` says so): one written as a single string is not read letter
    by letter, where a ``*`` would have named every file."""
    value = package.get(SOURCES) if isinstance(package, dict) else None
    if not isinstance(value, list):
        return []
    return [x.strip() for x in value if isinstance(x, str) and x.strip()]


def prompt_rule(config: dict | None) -> str:
    """What the proposing turn is told where an editable package names its sources: a change to them is built in
    the same turn. ``""`` when no package names any, or under a host."""
    try:
        named = [
            (p.get("name") or p.get("path"), source_patterns(p))
            for p in _trees.editable(config or {})
            if str(p.get("path", "")).rstrip("/") in _trees.paths(config or {})
        ]
    except Exception:  # a prompt is not held back by a config that does not read
        _logger.debug("prompt_rule: the config's packages could not be read", exc_info=True)
        return ""
    named = [(name, patterns) for name, patterns in named if patterns]
    if not named:
        return ""
    which = "; ".join(f"`{name}` ({', '.join(f'`{pat}`' for pat in patterns[:6])})" for name, patterns in named)
    return (
        f"**Build what you change.** These packages are compiled, and their libraries are built from: {which}. "
        "A change to one of those files is built in this turn, and your DONE line says what was built: run "
        "the package's own build, or remove the package's built libraries so that it builds what the server "
        "loads at its next start. Remove all of them, not the one your change feeds: a library built alone "
        "may not load beside ones built before it (the server then fails at its first call, and the iteration "
        "is booked against your change). A change that is not built is served on the old binaries: the "
        "harness sees that no library differs, and the iteration is not measured.\n"
    )


def _package_errors(package: dict, known: set[str]) -> list[str]:
    """Why one editable package's ``sources`` and ``built_into`` are refused; ``known`` names every package."""
    errors = []
    name = package.get("name") or package.get("path") or "?"
    if SOURCES in package:
        value = package[SOURCES]
        if not isinstance(value, list) or not all(isinstance(x, str) and x.strip() for x in value):
            errors.append(
                f"editable_packages: {name}: `{SOURCES}` is a list of path patterns (the files its "
                f'libraries are built from, such as ["csrc/*"]), not {value!r}'
            )
    if LIBRARIES in package:
        value = package[LIBRARIES]
        own = {str(package.get("name")), str(package.get("path") or "").rstrip("/")}
        if not isinstance(value, str) or value.strip().rstrip("/") not in known - own:
            errors.append(
                f"editable_packages: {name}: `{LIBRARIES}` names another editable package (its name or "
                f"path), the one whose tree this package's libraries are built into, not {value!r}"
            )
    return errors


def config_errors(config: dict | None) -> list[str]:
    """Why the config's editable packages' ``sources`` and ``built_into`` are refused: ``sources`` is a list of
    path patterns, non-empty strings; ``built_into`` names another editable package. A package without them is
    fine."""
    errors = []
    packages = (config or {}).get("editable_packages")
    packages = [x for x in packages if isinstance(x, dict)] if isinstance(packages, list) else []
    known = {str(x.get("name")) for x in packages if x.get("name")} | {
        str(x.get("path")).rstrip("/") for x in packages if x.get("path")
    }
    for package in packages:
        errors.extend(_package_errors(package, known))
    return errors


def unbuilt(container: str, config: dict, session_dir: str | Path, kept_trees: dict, committed: dict) -> list[dict]:
    """The editable trees whose library sources this iteration's change touched, and none of whose libraries
    differs from the kept point's: the change was not built, so the server loaded the kept point's binaries and a
    bench of it reads the kept tree.

    ``kept_trees``: each tree's kept commit (``kept.json``); ``committed``: the commits this iteration made
    (``iter_N/trees.json``). ``[{"tree", "files", "named"}]``: the changed source files (at most 20), and whether the
    package's config names its sources (an editable package's ``sources``, path patterns as ``fnmatch`` takes them);
    with ``libraries``, the other tree its libraries are in, when its entry names one (``library_tree``).
    Without names the sources are told by suffix, which is for a note only. Asked after the iteration's bench: a
    package may build a library at its first use, so before the bench a change that will be built reads as unbuilt.
    A tree with no library at the kept point and none now is left out. Never raises: a tree that cannot be read is
    left out."""
    from fnmatch import fnmatch

    out: list[dict] = []
    try:
        lists = _mine(container, session_dir).get("trees") or {}
    except Exception:  # with no list of what is built, nothing is said to be unbuilt
        _logger.debug("unbuilt: the list of what is built could not be read", exc_info=True)
        return out
    for package in _trees.editable(config):
        tree = str(package["path"]).rstrip("/")
        into = library_tree(config, tree)  # where this package's libraries are: its own tree, or another's
        sha, was = committed.get(tree), kept_trees.get(tree)
        if tree not in _trees.paths(config) or not sha or not was or into not in lists:
            continue
        try:
            changed = _trees._git(container, tree, "diff", "--name-only", was, sha).splitlines()
            patterns = source_patterns(package)
            hit = [
                f
                for f in changed
                if (any(fnmatch(f, pat) for pat in patterns) if patterns else f.endswith(SOURCE_SUFFIXES))
            ]
            # A package with no library at the kept point and none now has nothing the server could have loaded
            # in the change's place: there is nothing to compare, and it is not checked.
            now = built(container, into)
            if hit and (lists[into] or now) and now == lists[into]:
                out.append(
                    {
                        "tree": tree,
                        "files": hit[:20],
                        "named": bool(patterns),
                        **({"libraries": into} if into != tree else {}),
                    }
                )
        except Exception:  # what cannot be read is not said
            _logger.debug("unbuilt: a tree's changed sources could not be read", exc_info=True)
            continue
    return out


def build_at_revisit(container: str, session_dir: str | Path, iteration: int, trees: list[str]) -> None:
    """An iteration's change was not built in ``trees`` (``unbuilt``): note every library of each as standing where
    the change's own would, so that its revisit removes them (``again``) and the change is built there. Which of a
    package's libraries a source file feeds is not known, so it is all of them. Never raises."""
    try:
        doc = _mine(container, session_dir)
        lists = doc.get("trees") or {}
        taken = dict(doc.get("taken") or {})
        entry = dict(taken.get(str(iteration)) or {})
        for tree in trees:
            if tree in lists:
                entry[tree] = sorted(lists[tree])
        if entry:
            taken[str(iteration)] = entry
            _save(session_dir, {**doc, "taken": taken})
    except Exception as exc:  # a revisit is not held back by a note that could not be written
        _logger.debug("build_at_revisit: the note could not be written", exc_info=True)
        print(f"[arbor] builds: could not note what iteration {iteration}'s revisit must build ({str(exc)[:160]})")


def again(container: str, config: dict, session_dir: str | Path, iteration: int) -> dict[str, list[str]]:
    """A taken-back change of ``iteration`` is in the trees again (a revisit): remove the libraries of each tree it
    had built in (every one, as noted when it was taken back: a library built alone may not load beside the rest),
    so the package builds what the server loads from the change's sources. ``{tree: [paths]}``; never raises."""
    taken = (_mine(container, session_dir).get("taken") or {}).get(str(iteration)) or {}
    done: dict[str, list[str]] = {}
    for tree, paths in taken.items():
        if tree not in _trees.paths(config) or not paths:
            continue
        try:
            _act(container, tree, [], list(paths))
            done[tree] = list(paths)
            print(
                f"[arbor] builds: iteration {iteration}'s change is in {tree} again: {len(paths)} of the kept "
                f"point's libraries removed, to be built from it ({_names(list(paths))})"
            )
        except Exception as exc:  # the revisit goes on, and the log says what was not removed
            _logger.debug("again: the kept point's libraries could not be removed", exc_info=True)
            print(
                f"[arbor] builds: WARNING: could not remove the kept point's libraries in {tree} "
                f"({str(exc)[:200]}): the change may be measured on them"
            )
    return done

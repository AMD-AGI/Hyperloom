# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The master's integration: a drained round's additions stacked onto the master's tree, each with a same-node A/B
against the tree integrated so far: on the master's own workspace on this node, with arbor/ab.py.

For each addition, in the order given (the caller's: by rank):
1. **Merge** it onto the workspace's HEAD: its patch by ``git apply --3way`` (the image's blobs are in every workspace,
   so the base it was made on is the ancestor), its server flags and env per key (``merge_flag_sets``). A conflict
   drops it, with its paths or keys.
2. **Commit** the merge (``arbor integrate: ...``).
3. **Measure:** ``arbor.ab`` serves the tree before and after on this node. Confirmed: kept. Not confirmed: the
   workspace goes back to the tree before, and the addition is dropped with the A/B's verdict; the next map may bring
   it back. Incomplete (too few pairs, no accuracy result): the A/B judged nothing, so the addition is neither: the
   workspace goes back, the addition is ``unmeasured``, and its directions are marked unsettled for the next map.
4. **Book** it in the master's session as an iteration: a KEEP with the A/B's current mean, a REVERT saying why, or
   NOT MEASURED for an A/B that could not judge, citing the order's directions, so the round's record counts what
   landed (``directions.reconcile``, ``_close_round``).

``<session>/integrate/round-<n>/integration.json`` holds each addition's outcome, and each A/B has its own directory.
Run again, it skips the additions it decided.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

from arbor.execute import workspace as ws
from arbor.execute.flagsets import FlagConflict, flags_from_workspace, flags_to_workspace, merge_flag_sets
from arbor.state import CampaignState, Recorded

log = logging.getLogger(__name__)
_UTF8 = "utf-8"
_REPLACE = "replace"
_UPDATE_REF = "update-ref"
_INCOMPLETE = "incomplete"
#: Git's commands this module runs more than once, as their arguments.
_HARD_RESET = ("reset", "-q", "--hard")
_CLEAN = ("clean", "-fdq")
_HEAD = ("rev-parse", "HEAD")
_APPLY = ("git", "apply", "--3way", "--binary", "-")
_UNMERGED = ("git", "diff", "--name-only", "--diff-filter=U")

KEPT, DROPPED, CONFLICT, UNMEASURED = "kept", "dropped", "conflict", "unmeasured"
#: An addition with a package's change, before the master could integrate one: its patches are on the record, and
#: nothing here applies them. Measured without them it would be half a change, kept or dropped on half's numbers.
NOT_INTEGRATED = "not_integrated"
NOT_INTEGRATED_WHY = "a KEEP in a package does not cross to the master yet"  # what 2.82 and 2.83 wrote
#: Why the master cannot integrate an addition's package at all (the entry's ``because``): nothing here builds its
#: libraries; the worker's patch starts from another tree than this round's kept tree for the package; or the
#: master's config tracks no such package.
NO_BUILDER, OTHER_TREE, UNTRACKED = "no_builder", "other_tree", "untracked"
#: And a fourth: the addition's record or the round's base record has no tree to hold the change to (one written
#: before 2.83), so nothing says the patch was made against this round's base.
UNCHECKED = "unchecked"
#: Why the master cannot integrate an addition for a pinned source it read (the entry's ``because``, with ``source``
#: in place of ``package``): the source has no commit where the worker read it; its tracked files were not as that
#: commit has them; the round's base recorded no such source; or it stood at another commit than the round's base
#: recorded. In each the candidate arm would be measured on something no record names.
SOURCE_UNPINNED, SOURCE_CHANGED = "source_unpinned", "source_changed"
SOURCE_UNRECORDED, SOURCE_MOVED = "source_unrecorded", "source_moved"
#: Where a package's candidate commit is held in its tree while the trees stand at the kept point for the A/B.
REF = "refs/arbor/integrate"
PREFIX = "arbor integrate:"


def where(session_dir, round_no) -> Path:
    return Path(session_dir) / "integrate" / f"round-{round_no}"


def load(session_dir, round_no) -> dict | None:
    try:
        return json.loads((where(session_dir, round_no) / "integration.json").read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None


def _save(session_dir, round_no, doc: dict) -> None:
    d = where(session_dir, round_no)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "integration.json.tmp"
    tmp.write_text(json.dumps(doc, indent=2, default=str) + "\n", encoding=_UTF8)
    os.replace(tmp, d / "integration.json")


def _back(container: str, root: str, sha: str) -> None:
    ws.git(container, root, *_HARD_RESET, sha)
    ws.git(container, root, *_CLEAN)


def merge(container: str, root: str, add: dict, message: str) -> str | dict:
    """``add`` onto the workspace's HEAD and committed: the commit; or ``{"paths"|"keys", "detail"}`` on a conflict,
    the workspace left as it was."""

    before = ws.git(container, root, *_HEAD)
    patch = Path(add["patch"]).read_bytes() if add.get("patch") else b""
    if patch.strip():
        r = ws.run_in(container, list(_APPLY), workdir=root, input=patch, capture_output=True)
        if r.returncode != 0:
            unmerged = ws.run_in(
                container, list(_UNMERGED), workdir=root, capture_output=True, text=True
            ).stdout.split()
            _back(container, root, before)
            detail = (r.stderr or r.stdout or b"").decode(errors=_REPLACE).strip().splitlines()
            return {"paths": unmerged, "detail": " | ".join(detail[-3:])[:400]}
    flags = merge_flag_sets(
        flags_from_workspace(add.get("base_config") or {}),
        flags_from_workspace(ws.read_workspace_config(container, root)),
        flags_from_workspace(add.get("config") or {}),
    )
    if isinstance(flags, FlagConflict):
        _back(container, root, before)
        return {"keys": list(flags.keys), "detail": "the server flags or env clash"}
    merged = flags_to_workspace(flags)
    ws.write_workspace_config(container, root, merged["server_env"], merged["server_flags"])
    return ws.commit(container, root, message)


def _changed(patch: bytes) -> list[str]:
    """The files a git patch changes, as it names them."""
    out = []
    for line in patch.decode(_UTF8, errors=_REPLACE).splitlines():
        if line.startswith("diff --git a/") and " b/" in line:
            out.append(line.split(" b/", 1)[1].strip())
    return sorted(set(out))


def _patch_of(entry: dict) -> bytes | None:
    """A package entry's patch; b"" when it names none, None when the file cannot be read."""
    if not entry.get("patch"):
        return b""
    try:
        return Path(entry["patch"]).read_bytes()
    except OSError:
        return None


def _read_wrong(source: dict, where_: str) -> tuple[str, str] | None:
    """Why a pinned source cannot be measured, by what the worker itself read: no commit, or tracked files that
    differ from it. (the cause, the reason)"""
    got = source.get("commit")
    if not got:
        return SOURCE_UNPINNED, (
            f"{where_} is no git checkout where the worker read it, so nothing says which "
            f"content its candidate was made on. Make it a checkout at a commit, or take it out "
            f"of the config's `pinned_sources`"
        )
    if source.get("clean") is not True:
        how = (
            "had tracked files that differ from its commit"
            if source.get("clean") is False
            else "could not be compared with its commit"
        )
        return SOURCE_CHANGED, (
            f"{where_} {how} ({str(got)[:10]}) where "
            f"the worker read it: its candidate was made on content that is in no commit. "
            f"Commit it there, or put the checkout back at its commit, and deal the round again"
        )
    return None


def _base_wrong(source: dict, where_: str, recorded: dict) -> tuple[str, str] | None:
    """Why a pinned source cannot be measured, by the round's base (``recorded``, its record of that source): it
    recorded no commit, another one, or changed files. (the cause, the reason)"""
    got, want = source.get("commit"), recorded.get("commit")
    if not want:
        return SOURCE_UNRECORDED, (
            f"the round's base recorded no commit for {where_}: the master's config and the "
            f"slot's disagree about the pinned sources, or the master's copy is no checkout. "
            f"Name it in the campaign's config and deal the round again"
        )
    if want != got:
        return SOURCE_MOVED, (
            f"{where_} stood at {str(got)[:10]} where the worker read it, and at "
            f"{str(want)[:10]} in the round's base: the candidate was made on another commit "
            f"than the master would measure it on. Bring the two to one commit and deal the "
            f"round again"
        )
    if recorded.get("clean") is False:
        return SOURCE_CHANGED, (
            f"{where_} had tracked files that differ from its commit ({str(want)[:10]}) in the "
            f"round's base: the master's copy held content that is in no commit. Commit it "
            f"there, or put the checkout back at its commit, and deal the round again"
        )
    return None


def _now_wrong(source: dict, where_: str, stands: dict) -> tuple[str, str] | None:
    """Why a pinned source cannot be measured, by how the master's container holds it now (``stands``): at another
    commit, or with changed files. (the cause, the reason)"""
    got = source.get("commit")
    if stands.get("commit") != got:
        at = str(stands["commit"])[:10] if stands.get("commit") else "no commit"
        return SOURCE_MOVED, (
            f"{where_} stood at {str(got)[:10]} where the worker read it, and stands at {at} "
            f"in the master's container now, as the addition would be measured: the A/B would "
            f"serve another commit than the candidate was made on. Put the checkout back at "
            f"{str(got)[:10]} and start the integration again, or deal the round again"
        )
    if stands.get("clean") is not True:
        return SOURCE_CHANGED, (
            f"{where_} has tracked files that differ from its commit ({str(got)[:10]}) in the "
            f"master's container now, or cannot be compared with it: the A/B would serve "
            f"content that is in no commit. Put the checkout back at its commit and start the "
            f"integration again"
        )
    return None


def cannot_for_sources(base: dict, add: dict, now: dict | None = None) -> dict | None:
    """Why the master cannot integrate ``add`` for a pinned source its candidate read:
    ``{"because", "source", "reason"}``; None when every source it names stands where the round's base (``base``,
    its ``base.json``) recorded it and, with ``now``, where the master's container holds it as the addition is
    measured; and None for an addition that names none.

    A pinned source is a checkout the served stack reads and no patch carries. An addition says the commit of each
    as its worker's container held it; the round's base says the commit the master's held. Measured with the two
    apart, the A/B's candidate arm is not the worker's candidate, and a KEEP would name a commit it never ran
    on.

    ``now``: the master's reading of its pinned sources just before this addition is merged (``{name: {commit,
    clean}}``, :func:`_sources_now`). The two records are both of the past: a checkout its owner moved after the
    worker read it would pass them, be served at the new commit in the A/B, and be kept under the old one."""
    recorded = {str(s.get("name")): s for s in base.get("sources") or [] if isinstance(s, dict)}
    for source in add.get("sources") or []:
        name = str(source.get("name"))
        where_ = f"the pinned source {name!r} ({source.get('path')})"
        wrong = (
            _read_wrong(source, where_)
            or _base_wrong(source, where_, recorded.get(name) or {})
            or (_now_wrong(source, where_, now.get(name) or {}) if now is not None else None)
        )
        if wrong:
            return {"because": wrong[0], "source": name, "reason": wrong[1]}
    return None


def _sources_now(config: dict, container: str) -> dict:
    """The master's pinned sources as its container holds them at this moment: ``{name: {name, path, commit,
    clean}}`` (arbor/slots/ ``sources``)."""
    from arbor import slots

    return {str(s.get("name")): s for s in slots.sources(config, container)}


def _moved_since(read: list[dict], now: dict) -> dict | None:
    """The first source of ``read`` (an entry's ``sources``) that ``now`` no longer holds at that commit, clean."""
    for source in read or []:
        stands = now.get(str(source.get("name"))) or {}
        if stands.get("commit") != source.get("commit") or stands.get("clean") is not True:
            return {
                "name": source.get("name"),
                "was": source.get("commit"),
                "is": stands.get("commit"),
                "clean": stands.get("clean"),
            }
    return None


def cannot(config: dict, session_dir, round_no: int, add: dict, now: dict | None = None) -> dict | None:
    """Why the master cannot integrate ``add``'s change to a package at all: ``{"because", "package", "reason"}``,
    the reason saying what a person does next; None when it can.

    ``other_tree``: the worker's patch starts from another tree than this round's kept tree for the package (the
    entry's ``base_tree`` against the round's base record, ``packages[].kept_tree``: both are tree hashes, the same
    in any container that holds the same files). ``untracked``: the master's config tracks no such package, so
    the master's and the slot's configs disagree about which packages there are. ``no_builder``: the package
    has a ``rebuild`` command and the patch changes what its libraries are built from. Nothing in Arbor runs that
    command, so the candidate arm would serve libraries built from the kept sources and be measured as the
    change.

    A pinned source the addition read (its ``sources``, arbor/slots/ ``sources``) is held to the round's base the
    same way and, with ``now``, to where the master's container holds it at this moment; the answer then names it
    as ``source``: :func:`cannot_for_sources`."""
    from arbor import slots

    base = slots._read(where(session_dir, round_no) / "base" / "base.json") or {}
    unable = cannot_for_sources(base, add, now)
    if unable:
        return unable
    if not add.get("packages"):
        return None
    tracked = {str(p["name"]): p for p in slots.tracked(config)}
    kept_trees = {str(p.get("name")): p.get("kept_tree") for p in base.get("packages") or [] if isinstance(p, dict)}
    for entry in add.get("packages") or []:
        name = str(entry.get("name"))
        package = tracked.get(name)
        if package is None:
            return {
                "because": UNTRACKED,
                "package": name,
                "reason": f"the worker kept a change in the package {name!r}, and the master's config tracks no "
                f"such package. The master's `editable_packages` and the slot's disagree: name the "
                f"package in the campaign's config, or take it out of the slots'",
            }
        want, got = kept_trees.get(name), entry.get("base_tree")
        if not want or not got:
            # A record from before the check existed. A three-way merge that applies is no proof of the base it
            # was made against, and a kept patch cannot be taken back by a later round: not integrated, once.
            return {
                "because": UNCHECKED,
                "package": name,
                "reason": f"the worker's change to the package {name!r} cannot be held to this round's base: "
                + (
                    "the addition's record has no `base_tree`"
                    if not got
                    else "the round's base record has no `kept_tree` for it"
                )
                + ", so it was written before `arbor.host` 2.83. Deal the round again with this "
                "version on both sides",
            }
        if want != got:
            return {
                "because": OTHER_TREE,
                "package": name,
                "reason": f"the worker's change to the package {name!r} starts from another tree "
                f"({str(got)[:10]}) than this round's kept tree for it ({str(want)[:10]}): it was "
                f"made against another base than this round's. Deal the round again from this base",
            }
        if package.get("rebuild"):
            built_from = slots._compiled(package, _changed(_patch_of(entry) or b""))
            if built_from:
                return {
                    "because": NO_BUILDER,
                    "package": name,
                    "reason": f"the package {name!r} has a `rebuild` command, and the worker's change touches "
                    f"what its libraries are built from ({', '.join(built_from[:3])}"
                    f"{', ...' if len(built_from) > 3 else ''}): nothing in Arbor runs that command, "
                    f"so the change would be measured on the kept libraries. State the package's "
                    f"`sources` and `built_into` and drop `rebuild`, if it builds what is missing "
                    f"at its first use; or run this package's work without dealt workers",
                }
    return None


def merge_packages(container: str, config: dict, add: dict, message: str) -> dict:
    """Each of ``add``'s package patches applied three-way on its tree and committed, the tree then put back at
    the commit it stood on (the kept point: the A/B starts there, with the libraries built from it) and the new
    commit held under a ref. ``{"trees": {path: {"name", "before", "commit"}}}``; or, when a patch does not apply,
    ``{"paths", "tree", "detail"}`` with every tree as it was."""
    from arbor import slots
    from arbor.execute.trees import _git

    tracked = {str(p["name"]): str(p["path"]).rstrip("/") for p in slots.tracked(config)}
    done: dict[str, dict] = {}

    def undo() -> None:
        for path, made in done.items():
            _git(container, path, *_HARD_RESET, made["before"])

    for entry in add.get("packages") or []:
        name, path = str(entry["name"]), tracked[str(entry["name"])]
        before = _git(container, path, *_HEAD)
        patch = _patch_of(entry)
        if patch is None:
            # Never a crash: a master that dies here is started again into the same file. The addition does not
            # merge, and says which patch it could not read.
            undo()
            return {"paths": [], "tree": name, "detail": f"its patch cannot be read ({entry.get('patch')})"}
        if not patch.strip():
            continue
        r = ws.run_in(container, list(_APPLY), workdir=path, input=patch, capture_output=True)
        if r.returncode != 0:
            unmerged = ws.run_in(
                container, list(_UNMERGED), workdir=path, capture_output=True, text=True
            ).stdout.split()
            _git(container, path, *_HARD_RESET, before)
            _git(container, path, *_CLEAN)
            undo()
            detail = (r.stderr or r.stdout or b"").decode(errors=_REPLACE).strip().splitlines()
            return {"paths": unmerged, "tree": name, "detail": " | ".join(detail[-3:])[:400]}
        _git(container, path, "add", "-A")
        _git(container, path, "commit", "-q", "--allow-empty", "-m", message)
        made = _git(container, path, *_HEAD)
        _git(container, path, _UPDATE_REF, f"{REF}/{add['order']}", made)
        _git(container, path, *_HARD_RESET, before)
        done[path] = {"name": name, "before": before, "commit": made}
    return {"trees": done}


def _settle_packages(container: str, config: dict, order: str, made: dict, keep: bool) -> str | None:
    """After the A/B, with every tree back at the kept point: a kept addition's package trees move to its commits,
    and the libraries built from the sources it changed are removed, so the next server builds them from the kept
    sources. The refs go either way. None when it is done.

    A keep whose libraries cannot be removed is not a keep: the package's sources would be the addition's and its
    libraries the earlier sources', which every later server would load. The package's trees are then put back at
    the commits they stood on, where sources and libraries agree, and what failed is returned: the caller takes
    the workspace's part off and stops the run for a person, as it does when a tree cannot be put back."""
    from arbor.execute import arms, builds
    from arbor.execute.trees import _git

    touched = set()
    for path, at in made.items():
        if keep:
            _git(container, path, *_HARD_RESET, at["commit"])
            touched.add(builds.library_tree(config, path))
        _git(container, path, _UPDATE_REF, "-d", f"{REF}/{order}", check=False)
    for lib in sorted(touched):
        try:
            arms._clear(container, lib)
        except Exception as exc:  # the keep comes off, and the run stops
            log.debug("a kept package's libraries could not be removed", exc_info=True)
            for path, at in made.items():
                _git(container, path, *_HARD_RESET, at["before"], check=False)
            return (
                f"the libraries of {lib} could not be removed ({str(exc)[:160]}): they are built from the "
                f"earlier sources"
            )
    return None


def _packages_back(container: str, config: dict, session_dir) -> None:
    """Every tracked package's tree at the session's kept point, with nothing uncommitted and no candidate ref:
    for a run that was cut inside an addition's merge. The kept record is where each tree stood before the
    addition (it moves at each keep, ``_move_kept``); without one the trees are left as they are."""
    from arbor import slots
    from arbor.execute import kept as _kept
    from arbor.execute.trees import _git

    point = (_kept.load(session_dir) or {}).get("trees") or {}
    for package in slots.tracked(config):
        path = str(package["path"]).rstrip("/")
        sha = point.get(path)
        if not sha:
            continue
        try:
            _git(container, path, *_HARD_RESET, sha)
            _git(container, path, *_CLEAN)
            for ref in _git(container, path, "for-each-ref", "--format=%(refname)", REF, check=False).split():
                _git(container, path, _UPDATE_REF, "-d", ref, check=False)
        except RuntimeError as exc:
            print(f"[arbor] Integrate: {path} could not be put back at the kept point ({str(exc)[:160]})")


def _move_kept(container: str, config: dict, session_dir, round_no: int, entry: dict) -> None:
    """What a KEEP's own pass leaves, at a kept addition with a package's change: the session's kept record at
    its commits, so a restore and the next round's base take the trees with it; then the packages' files that
    differ from the image (``landed_packages``), for the next container.

    Safe to do twice, and done again when a round is taken up after a kill (``run`` meets the entry as done): a
    kill between the two leaves the trees and the kept record at the keep and the captured files one keep behind,
    and a container lost in that state would restore the package without it. Only a kept record that exists
    moves (``kept.ensure`` makes it). Neither failing undoes the keep, as for a pass that cannot capture."""
    from arbor.execute import kept as _kept
    from arbor.execute import packages as _packages

    try:
        if _kept.load(session_dir) is not None:
            # Moved, not recorded as a gate's verdict: the A/B's arms are put back by now, and this is done
            # again when a round is taken up after a kill, so no gate has just measured what stands here.
            _kept.move(
                container,
                config,
                session_dir,
                _kept.Point(
                    int(entry.get("iteration") or 0), "KEEP", f"integrate round {round_no}, order {entry['order']}"
                ),
            )
    except Exception as exc:  # the next pass's refresh moves it
        log.debug("the kept record could not be moved to an integrated order's commits", exc_info=True)
        print(
            f"[arbor] Integrate: the kept record could not be moved to order {entry['order']}'s commits "
            f"({str(exc)[:160]}): the master's next pass moves it"
        )
    try:
        _packages.capture(container, config, session_dir)
    except Exception as exc:  # the keep stands; the next capture takes it
        log.debug("the kept packages' files could not be captured for the next container", exc_info=True)
        print(
            f"[arbor] Integrate: the kept packages' files could not be captured for the next container "
            f"({str(exc)[:200]}): the next KEEP's capture takes them"
        )


def _unsettle(session_dir, add: dict, why: str) -> list[str]:
    """The directions an addition's order closed, marked unsettled in the master's map: what the worker kept for them
    was not measured at the integration, so the next map may deal them again. The ids marked."""
    from arbor import directions

    doc, _ = directions.load(session_dir)
    if not doc:
        return []
    marked = []
    for d in doc.get("directions") or []:
        if (
            d.get("id") in (add.get("directions") or [])
            and d.get("status") != directions.OPEN
            and d.get("closed_by") == add.get("order")
        ):
            d["unsettled"] = True
            d["why"] = (
                f"{d.get('why') or ''} [its addition was not measured at the integration ({why}): the next "
                f"map may deal it again]"
            ).strip()
            marked.append(d["id"])
    if marked:
        directions.save(session_dir, doc)
    return marked


def _book(session_dir, entry: dict, add: dict) -> None:
    """The addition in the master's session: a measured one as an iteration (a KEEP, or a REVERT with its numbers), one
    that never merged as a NOTE."""

    path = Path(session_dir) / "session.json"
    state = CampaignState.load(path)
    # Booked once. A run can stop between the record's outcome and this row, or between this row and the record's
    # iteration: either way the next run finds the outcome and comes here again, and the row that is there stands.
    was = next(
        (r for r in state.lessons if isinstance(r, dict) and (r.get("integration") or {}).get("order") == add["order"]),
        None,
    )
    if was is not None:
        if was.get("decision") != "NOTE":
            entry["iteration"] = was.get("iteration")
        return
    n = state.iteration + 1
    cites = ", ".join(add.get("directions") or [])
    change = (
        f"integrate order {add['order']} ({cites})" + (f": {'; '.join(add['keeps'])}" if add.get("keeps") else "")
    )[:400]
    note = {
        k: entry.get(k)
        for k in ("order", "outcome", "commit", "verdict", "ab", "because", "package", "source")
        if entry.get(k) is not None
    }
    said = Recorded(iteration=n, change=change, tier=state.tier)
    if entry["outcome"] == KEPT:
        state.iteration_notes = {"integration": note}
        # A confirmed A/B whose summary holds no mean was booked at 0.0, as a KEEP given no reading always was.
        read = 0.0 if entry["metric"] is None else entry["metric"]
        state.record_keep(replace(said, metric=read, findings=[f"same-node A/B: {entry['reason']}"]))
        entry["iteration"] = n
    elif entry["outcome"] == UNMEASURED:
        # The measurement failed, not the addition (arbor/outcome.py): nothing is booked against it.
        from arbor import outcome

        out = outcome.classify(outcome.Obs("measure", outcome.BENCH_FAILED, liveness=outcome.UNASKED))
        state.iteration_notes = {"integration": note, "cause": out.cause, "by": out.by}
        state.record_invalid(replace(said, reason=f"{entry['outcome']}: {entry['reason']}"))
        entry["iteration"] = n
    elif entry.get("metric") is not None:
        state.iteration_notes = {"integration": note}
        state.record_revert(replace(said, metric=entry["metric"], reason=f"{entry['outcome']}: {entry['reason']}"))
        entry["iteration"] = n
    else:
        state.lessons.append(
            {
                "iteration": state.iteration,
                "decision": "NOTE",
                "change": change,
                "reason": f"{entry['outcome']}: {entry['reason']}",
                "integration": note,
                "ts": time.time(),
            }
        )
    state.save(path)


@dataclass(frozen=True)
class Measuring:
    """How a round's additions are measured: ``deadline``, by when; ``ab_run``, what stands in for ``arbor.ab.run``
    (its signature: the config's path, the folder it writes to, the deadline, and one ``arbor.ab.Asked``);
    ``rounds``, the measured pairs of each A/B, its default when None."""

    deadline: float
    ab_run: object = None
    rounds: int | None = None


@dataclass(frozen=True)
class _Round:
    """One integration as its steps see it: the config and where it was read from, the master's session, the
    round, the record being written (``doc``, changed in place) and how the additions are measured."""

    config_path: object
    config: dict
    session_dir: object
    round_no: int
    doc: dict
    measuring: Measuring

    @property
    def container(self) -> str:
        return self.config.get("docker_container", "")

    @property
    def root(self) -> str:
        return self.config.get("workspace_root", "")


@dataclass(frozen=True)
class _Merged:
    """What merging an addition gave: the workspace's commit (``made``: a dict says why it does not merge, None
    that it was not tried), each package's tree it went on (``in_trees``), the pinned sources as the master's
    container held them just before (``now``), and why the master cannot integrate it at all (``unable``)."""

    made: object
    in_trees: dict
    now: dict | None
    unable: dict | None


def _booked_before(r: _Round, entry: dict, add: dict) -> None:
    """An addition whose outcome is on the record: it is not measured again and its tree is not touched. Its row is
    booked now if a stop came between the two."""
    _book(r.session_dir, entry, add)
    if entry.get("outcome") == KEPT and entry.get("packages"):
        _move_kept(r.container, r.config, r.session_dir, r.round_no, entry)  # cut before it was
    _save(r.session_dir, r.round_no, r.doc)


def _entry_of(r: _Round, add: dict) -> dict:
    """The addition's entry, put on the record: its order, its directions and the tree before it."""
    before = ws.git(r.container, r.root, *_HEAD)
    entry = {"order": add["order"], "directions": add.get("directions") or [], "before": before}
    stale = next((e for e in r.doc["additions"] if e["order"] == add["order"]), None)
    if stale and stale.get("commit") == before:  # a run that stopped mid-A/B: from the tree before it
        _back(r.container, r.root, stale["before"])
        if add.get("packages"):
            _packages_back(r.container, r.config, r.session_dir)  # or inside the packages' merge
        entry["before"] = stale["before"]
    r.doc["additions"] = [e for e in r.doc["additions"] if e["order"] != add["order"]] + [entry]
    return entry


def _as_the_one_before(r: _Round, entry: dict, add: dict, same_end: str) -> None:
    """An earlier addition's A/B found the bench dividing by another GPU count than its server ran on. That is the
    config's, not an addition's: this one's A/B would boot, replay and end the same. Its reason says so; the
    record's entry keeps its fields (its schema is the contract's)."""
    entry.update(outcome=UNMEASURED, metric=None, reason=f"not measured, as the addition before it: {same_end}")
    _unsettle(r.session_dir, add, entry["reason"])
    _save(r.session_dir, r.round_no, r.doc)
    _book(r.session_dir, entry, add)
    print(f"[arbor] Integrate: order {add['order']} {entry['outcome']} ({entry['reason']})")


def _merged(r: _Round, add: dict, entry: dict) -> _Merged:
    """The addition merged onto the master's trees, or why not. An addition is one unit: its workspace's patch and
    each package's go on together for the candidate arm and come off together. One the master cannot integrate
    at all is not applied or measured, the workspace's part included, and its directions are marked unsettled
    for the next map."""
    message = f"{PREFIX} order {add['order']} ({', '.join(entry['directions'])})"
    # A pinned source is read again here, in the master's container, just before the merge: the base's record
    # and the addition's are both of the past, and the A/B serves whatever the checkout holds now.
    now = _sources_now(r.config, r.container) if add.get("sources") else None
    unable = (
        cannot(r.config, r.session_dir, r.round_no, add, now) if add.get("packages") or add.get("sources") else None
    )
    made = None if unable else merge(r.container, r.root, add, message)
    in_trees: dict = {}
    if made is not None and not isinstance(made, dict) and add.get("packages"):
        # The workspace's commit goes on the record before a package is touched: a run cut inside the
        # packages' merge is then taken up from the trees before the addition (the stale entry), and
        # not merged a second time on top of itself.
        entry["commit"] = made
        _save(r.session_dir, r.round_no, r.doc)
        got = merge_packages(r.container, r.config, add, message)
        if "trees" in got:
            in_trees = got["trees"]
        else:
            _back(r.container, r.root, entry["before"])  # the workspace's part comes off with it
            entry.pop("commit", None)
            made = got
    return _Merged(made, in_trees, now, unable)


def _not_measured(r: _Round, add: dict, entry: dict, merged: _Merged) -> None:
    """The entry of an addition that never reached an A/B: one the master cannot integrate, or one that does not
    merge."""
    unable, made = merged.unable, merged.made
    if unable:
        entry.update(
            outcome=NOT_INTEGRATED,
            metric=None,
            reason=unable["reason"],
            because=unable["because"],
            **{k: unable[k] for k in ("package", "source") if k in unable},
        )
        _unsettle(r.session_dir, add, entry["reason"])
    else:
        entry.update(
            outcome=CONFLICT,
            conflict=made,
            metric=None,
            reason=f"does not merge{' in the package ' + made['tree'] if made.get('tree') else ''}: "
            f"{', '.join(made.get('paths') or made.get('keys') or [])} ({made['detail']})",
        )


def _ab_of(r: _Round, k: int, add: dict, entry: dict, merged: _Merged) -> tuple[dict, int]:
    """The addition's A/B against the tree before it: its summary and its exit code. The entry gains its commit,
    its packages and its sources before, and its A/B's folder, verdict, metric and reason after."""
    from arbor import ab

    made, in_trees, now = merged.made, merged.in_trees, merged.now
    entry["commit"] = made
    if in_trees:
        entry["packages"] = [
            {"name": at["name"], "path": path, "before": at["before"], "commit": at["commit"]}
            for path, at in in_trees.items()
        ]
    if add.get("sources"):
        # What the candidate read and no patch carries: the commit of each as the master's container held
        # it just before the merge, which the check above held to the worker's and to the round's base.
        entry["sources"] = [
            {"name": s["name"], "path": s.get("path"), "commit": (now.get(str(s["name"])) or {}).get("commit")}
            for s in add["sources"]
        ]
    _save(r.session_dir, r.round_no, r.doc)
    out = where(r.session_dir, r.round_no) / f"{k:02d}-{add['order']}"
    # Each arm is the workspace's commit and every package's: the base arm at the kept point, with the
    # libraries built from it; the candidate arm at the addition's commits, built once (execute/arms.py).
    arms = (
        {
            "arms": {
                "base": {path: at["before"] for path, at in in_trees.items()},
                "current": {path: at["commit"] for path, at in in_trees.items()},
            }
        }
        if in_trees
        else {}
    )
    rounds = r.measuring.rounds
    summary, rc = (r.measuring.ab_run or ab.run)(
        str(r.config_path),
        out,
        r.measuring.deadline,
        ab.Asked(base=entry["before"], current=made, **({"rounds": int(rounds)} if rounds else {}), **arms),
    )
    entry.update(
        ab=str(out),
        verdict=summary.get("verdict"),
        metric=summary.get("current_mean"),
        reason=f"{summary.get('verdict')}, gain {summary.get('gain')} ({summary.get('reason', '')})".replace(" ()", ""),
    )
    return summary, rc


def _stopped(r: _Round, entry: dict, why: str) -> None:
    """The run stops here for a person: the entry has no outcome, and the record says a tree could not be put
    back."""
    entry.update(outcome=None, reason=why)
    r.doc["restore_failed"] = True
    _save(r.session_dir, r.round_no, r.doc)


def _moved_while(r: _Round, entry: dict, summary: dict) -> dict:
    """The A/B's summary, made ``incomplete`` when a pinned source moved while it ran: its arms did not all serve
    the commit the entry names, so the verdict is of no one tree. The addition is not measured, whatever the A/B
    said."""
    moved = (
        _moved_since(entry.get("sources"), _sources_now(r.config, r.container))
        if entry.get("sources") and summary.get("verdict") != _INCOMPLETE
        else None
    )
    if not moved:
        return summary
    at = str(moved["is"])[:10] if moved.get("is") else "no commit"
    said = (
        f"the pinned source {moved['name']!r} moved while the A/B ran (from {str(moved['was'])[:10]} "
        f"to {at}{'' if moved.get('clean') is not False else ', with changed tracked files'}): its "
        f"verdict ({summary.get('verdict')}) is of no one tree"
    )
    entry.update(verdict=_INCOMPLETE, reason=f"incomplete ({said})")
    return {**summary, "verdict": _INCOMPLETE, "reason": said}


def _outcome(r: _Round, add: dict, entry: dict, summary: dict) -> str | None:
    """The entry's outcome by the A/B's verdict; what was not kept comes off the tree. Why every later A/B of this
    run ends the same, when this one said so (a bench's GPU count); else None."""
    from arbor import ab

    if summary.get("verdict") == "confirmed":
        entry["outcome"] = KEPT
        return None
    if summary.get("verdict") != _INCOMPLETE:
        entry["outcome"] = DROPPED
        _back(r.container, r.root, entry["before"])
        return None
    entry["outcome"] = UNMEASURED
    _back(r.container, r.root, entry["before"])
    _unsettle(r.session_dir, add, entry["reason"])
    if summary.get("cause") == ab.DIVISOR:
        return str(summary.get("reason") or "the bench's GPU count is not the server's")
    return None


def _measured(r: _Round, k: int, add: dict, entry: dict, merged: _Merged) -> tuple[bool, str | None]:
    """A merged addition measured and settled. (whether the run stops here, with the record saying a tree could
    not be put back; why every later A/B of this run ends the same, or None)"""
    from arbor import ab

    summary, rc = _ab_of(r, k, add, entry, merged)
    if rc == ab.EXIT_RESTORE:
        _stopped(r, entry, f"the A/B could not put the tree back: {summary.get('reason')}")
        return True, None
    summary = _moved_while(r, entry, summary)
    if merged.in_trees:
        broken = _settle_packages(
            r.container, r.config, add["order"], merged.in_trees, keep=summary.get("verdict") == "confirmed"
        )
        if broken:
            # The A/B confirmed it and the keep could not be completed: nothing of it stays, and the run
            # stops, as when a tree cannot be put back. Measuring on would be on that package's old
            # libraries.
            _back(r.container, r.root, entry["before"])
            _stopped(
                r,
                entry,
                f"confirmed by the A/B, and the keep could not be completed: "
                f"{broken}. The addition was taken off again",
            )
            return True, None
    return False, _outcome(r, add, entry, summary)


def _settled(r: _Round, entry: dict, add: dict) -> None:
    """The outcome first, then its row, then the row's iteration on the record. Booked before the record said
    the outcome, a stop between the two had the addition measured again and booked twice."""
    _save(r.session_dir, r.round_no, r.doc)
    _book(r.session_dir, entry, add)
    if entry.get("outcome") == KEPT and entry.get("packages"):
        _move_kept(r.container, r.config, r.session_dir, r.round_no, entry)
    print(f"[arbor] Integrate: order {add['order']} {entry['outcome']} ({entry['reason']})")
    _save(r.session_dir, r.round_no, r.doc)


def run(config_path, session_dir, round_no: int, additions: list[dict], measuring: Measuring) -> dict:
    """Integrate ``additions`` (``slots.addition``'s, each with its ``order``, ``directions`` and ``keeps``) into the
    master's workspace, in order; the record. ``measuring`` (``Measuring``): the deadline of its A/Bs, what stands
    in for ``arbor.ab.run``, and the measured pairs of each A/B."""
    config = json.loads(Path(config_path).read_text(encoding=_UTF8))
    container, root = config.get("docker_container", ""), config.get("workspace_root", "")
    doc = load(session_dir, round_no) or {"round": round_no, "base": ws.git(container, root, *_HEAD), "additions": []}
    r = _Round(config_path, config, session_dir, round_no, doc, measuring)
    done = {e["order"]: e for e in doc["additions"] if e.get("outcome")}
    same_end = None  # why every A/B of this run ends the same, once one has said so (a bench's GPU count)
    for k, add in enumerate(additions, 1):
        if add["order"] in done:
            _booked_before(r, done[add["order"]], add)
            continue
        entry = _entry_of(r, add)
        if same_end:
            _as_the_one_before(r, entry, add, same_end)
            continue
        merged = _merged(r, add, entry)
        if merged.unable or isinstance(merged.made, dict):
            _not_measured(r, add, entry, merged)
        else:
            stopped, same_end = _measured(r, k, add, entry, merged)
            if stopped:
                return doc
        _settled(r, entry, add)
    doc["head"] = ws.git(container, root, *_HEAD)
    doc["kept"] = [e["order"] for e in doc["additions"] if e.get("outcome") == KEPT]
    doc["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if doc["kept"]:
        ws.save_landed_patch(container, root, Path(session_dir) / "landed.patch", config)
    _save(session_dir, round_no, doc)
    return doc

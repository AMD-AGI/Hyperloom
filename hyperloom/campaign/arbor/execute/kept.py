# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The tree the campaign last kept, and how a REVERT or a NOT MEASURED iteration goes back to it.

A REVERT used to undo only its own commit (``git revert HEAD``), and a NOT MEASURED iteration kept its tree, so the tree
could drift from what the session records:
- an INVALID iteration's change stayed in, unmeasured, under every later change;
- a REVERT of a later commit that only re-measured it (an empty marker) left the change in;
- reverting a control that had removed an earlier change put that change back.

Later KEEPs were measured with these leftovers and credited with their effect, and an unmeasured change could ship in
``landed.patch``.

So ``<session>/kept.json`` records the commit of the tree the campaign last kept: the start (``ensure``), then every
KEEP and PROBE (``record``), and any commit the harness made between passes (``refresh``, at each pass's start), with
each editable tree's commit beside the workspace's (arbor/execute/trees.py). After every REVERT and
every NOT MEASURED iteration, the driver restores that tree (``restore``): one commit per repository, made only when the
tree differs, that sets it to the kept commit's tree. History stays. An INVALID iteration's committed change is noted
in ``<session>/invalids.json`` first (``note_invalid``), for the revisit phase (arbor/directions/revisit.py).

A note names the change's commits, and keeps the change itself as patches under ``<session>/revisit/`` (``PATCHES``):
a commit lasts only as long as its repository, and an editable tree's is made again in a new container.

A standalone session that starts again in another container must find its kept tree there (``foreign``): a workspace
whose served files are neither the latest checkpoint's nor ``landed.patch``'s is refused, not taken as the kept tree.

What an editable tree's sources were built into goes back with them (arbor/execute/builds.py): its shared libraries
are in no commit, so each kept point notes them, and a restore of a tree the change touched puts them back.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from arbor.execute import builds as _builds
from arbor.execute import trees as _trees
from arbor.execute.trees import _git

_logger = logging.getLogger(__name__)

FILE = "kept.json"
INVALIDS = "invalids.json"
#: The verdict and the label of the record a start makes, before any iteration.
AT_START, _START_LABEL = "start", "the start"
_DIFF, _REV_PARSE, _LOG, _COMMIT = "diff", "rev-parse", "log", "commit"
#: git's format for a commit's id, a tab and its subject.
_SHA_SUBJECT = "--format=%H%x09%s"
#: ``<session>/revisit/<iteration>/<n>.patch``: a noted change's own patches, one per repository it changed.
PATCHES = "revisit"
_MB = 1024 * 1024
#: A patch larger than this is not kept in the session, which is often on shared storage: its note has the commit only.
MAX_PATCH_BYTES = 64 * _MB


def change_patch(container: str, repo: str, sha: str, config: dict | None = None) -> bytes:
    """The commit's own change in ``repo``, as ``git apply`` takes it: its bytes as git wrote them, binary files
    included. Bytecode stays out, and from the workspace the agent's scratch too: neither is the change, and a baseline
    that tracks ``__pycache__`` puts a ``.pyc`` in every commit, which no later tree accepts. RuntimeError when the
    commit cannot be read."""
    from arbor.execute.workspace import BYTECODE_EXCLUDES, run_in, scratch_paths

    scratch = scratch_paths(config) if config and repo == config.get("workspace_root") else ()
    spec = [".", *(f":(exclude){p}" for p in scratch), *BYTECODE_EXCLUDES]
    r = run_in(container, ["git", _DIFF, "--binary", f"{sha}~1", sha, "--", *spec], workdir=repo, capture_output=True)
    if r.returncode != 0:
        said = (r.stderr or r.stdout or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{sha[:12]} in {repo}: {said[-200:]}")
    return r.stdout or b""


def _save_patches(container: str, config: dict, session_dir: str | Path, entry: dict) -> dict[str, str]:
    """Keep ``entry``'s change in the session: ``{repository: its patch's path under the session}``, for each of its
    commits that can be read now and changes something. A commit that cannot be read leaves no patch, and the revisit
    reads the commit then, as it did before."""
    commits = [(config.get("workspace_root", ""), entry.get("workspace")), *(entry.get("trees") or {}).items()]
    where = Path(PATCHES) / f"{int(entry['iteration']):04d}"
    out: dict[str, str] = {}
    for k, (repo, sha) in enumerate((repo, sha) for repo, sha in commits if repo and sha):
        try:
            patch = change_patch(container, repo, sha, config)
            if not patch.strip():
                continue
            if len(patch) > MAX_PATCH_BYTES:
                raise RuntimeError(
                    f"its patch is {len(patch) // _MB} MB, over the {MAX_PATCH_BYTES // _MB} MB a session keeps"
                )
            (Path(session_dir) / where).mkdir(parents=True, exist_ok=True)
            (Path(session_dir) / where / f"{k}.patch").write_bytes(patch)
            out[repo] = (where / f"{k}.patch").as_posix()
        except (RuntimeError, OSError) as exc:
            print(
                f"[arbor] kept tree: iteration {entry['iteration']}'s change in {repo} is noted by its commit only "
                f"({str(exc)[:160]})"
            )
    return out


def _head(container: str, repo: str) -> str | None:
    try:
        return _git(container, repo, _REV_PARSE, "HEAD") or None
    except RuntimeError:
        return None


def load(session_dir: str | Path) -> dict | None:
    """The kept point, or None."""
    try:
        doc = json.loads((Path(session_dir) / FILE).read_text())
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get("workspace") else None


def _heads(container: str, config: dict) -> tuple[str | None, dict[str, str]]:
    workspace = config.get("workspace_root", "")
    head = _head(container, workspace) if container and workspace else None
    return head, {t: h for t in _trees.paths(config) if (h := _head(container, t))}


@dataclass(frozen=True)
class Point:
    """The kept point's name: the ``iteration`` it stands after (0 at the start), the ``verdict`` that made it, and
    its ``label`` (the iteration's own, or the start's, when empty)."""

    iteration: int = 0
    verdict: str = AT_START
    label: str = ""


#: The kept point of a session's start.
FIRST = Point()


def _write(container: str, config: dict, session_dir: str | Path, point: Point) -> dict | None:
    """Write the tree as it is now to ``kept.json`` under ``point``'s name: the workspace's HEAD and each
    editable tree's. The record; None, and nothing written, where the workspace has no commit."""
    head, tree_heads = _heads(container, config)
    if not head:
        return None
    iteration, verdict, label = point.iteration, point.verdict, point.label
    doc = {
        "workspace": head,
        "trees": tree_heads,
        "iteration": iteration,
        "verdict": verdict,
        "label": label or (f"iter-{iteration}" if iteration else _START_LABEL),
        "container": _trees._container_id(container),
        "ts": time.time(),
    }
    part = Path(session_dir) / f".{FILE}.tmp"
    part.write_text(json.dumps(doc, indent=1) + "\n")
    part.replace(Path(session_dir) / FILE)
    return doc


def record(container: str, config: dict, session_dir: str | Path, point: Point = FIRST) -> dict | None:
    """Record the tree as it is now as the kept point, under ``point``'s name: the workspace's HEAD and each
    editable tree's. For a verdict at an iteration's end, and for a start. A point no gate has just measured goes
    through ``move``."""
    doc = _write(container, config, session_dir, point)
    if doc:
        # What the kept sources are built into, as it is now. In a tree whose sources did not change since its
        # list was made, a library that was built again goes back first; at a KEEP it stays, as the gate has
        # just measured the server on it (arbor/execute/builds.py).
        _builds.note(
            container, config, session_dir, same=_builds.Same(point.iteration, keep=point.verdict.lower() == "keep")
        )
    return doc


def move(container: str, config: dict, session_dir: str | Path, point: Point) -> dict | None:
    """Record the tree as it is now under a kept point's name (``point``) where no gate has just measured it: a point recorded again at a pass's start, with the verdict it
    had (``refresh``), and one moved to the commits of an integration's keep (arbor/launcher/integrate.py). The record is
    the one ``record`` writes. Its libraries are held to their list as at any kept point that is not a KEEP,
    whatever the verdict says: what a KEEP's gate measured is what stood then, and not what was built again or
    rewritten since."""
    doc = _write(container, config, session_dir, point)
    if doc:
        _builds.note(container, config, session_dir, same=_builds.Same(point.iteration))
    return doc


def _say_unbuilt(container: str, doc: dict, tree_heads: dict[str, str]) -> None:
    """Say which trees' sources moved forward between passes with nothing built from them."""
    # By content, not by commit: a restore's own commit moves a tree's HEAD and leaves its files the kept ones.
    was = doc.get("trees") or {}
    ahead = [t for t, h in tree_heads.items() if was.get(t) not in (None, h) and not _same_tree(container, t, was[t])]
    if ahead:
        # Sources that moved forward without a build: nothing here builds them, so the log says it.
        print(
            f"[arbor] builds: the sources of {', '.join(ahead)} moved between passes (a commit the harness "
            f"made) and nothing was built from them: a library a package builds only when it is missing is "
            f"still the one built before"
        )


def _never_kept(live: dict[str, list[tuple[int, str, str]]]) -> list[int]:
    """The iterations whose commits ``live`` holds, in order: in the trees still, and never kept."""
    return sorted({n for found in live.values() for n, _, _ in found})


def refresh(container: str, config: dict, session_dir: str | Path, iteration: int) -> dict | None:
    """At a pass's start, before the agent's turn: the tree is the kept one then (the last verdict applied, orphans
    reverted), so a commit the harness made between passes (the master's integration of its workers' KEEPs, a
    retraction) moves the point too. Only a record that exists moves (``ensure`` makes it).

    An iteration the session never kept never moves it. Its commits are still in the tree when its restore never ran (a
    SIGTERM after its commit, a crash between its verdict and the restore, a restore that failed), and an editable
    tree keeps the commit of an iteration never booked, which the orphan walk (the workspace's only) leaves. Adopting
    them put an unmeasured or reverted change under every later KEEP. So they are reverted (``_live``, ``_undo``), a NOT
    MEASURED one noted for the revisit first, and what the harness committed between passes stays.

    The new record, with ``line`` for the log; or None when nothing moved."""
    # An A/B whose process was killed left the editable trees at one of its arms (arbor/execute/arms.py): they go
    # back to where it started before anything here reads them.
    from arbor.execute import arms as _arms

    if _arms.pending(session_dir):
        failed = _arms.restore(container, config, session_dir)
        print(
            "[arbor] kept tree: an A/B's arms were still in the editable trees (its process ended before it put "
            "them back): " + ("put back" if not failed else "NOT all put back: " + "; ".join(failed))
        )
    doc = load(session_dir)
    if not doc:
        return None
    head, tree_heads = _heads(container, config)
    if not head or (head == doc["workspace"] and tree_heads == (doc.get("trees") or {})):
        return None
    live = _live(container, config, session_dir, doc)
    carried = Point(iteration - 1, "carried", f"iteration {iteration}'s start")
    if not live:
        _say_unbuilt(container, doc, tree_heads)
        new = record(container, config, session_dir, carried)
        return {**new, "line": "moved to the tree at this pass's start"} if new else None
    never = _never_kept(live)
    names = ", ".join(str(n) for n in never)
    noted = _note_live(config, session_dir, live)
    label = doc.get("label") or (f"iter-{doc['iteration']}" if doc.get("iteration") else _START_LABEL)
    message = f"Restore the kept tree of {label} after iteration {iteration - 1} (iteration {names} never kept)"
    kept_shas = dict(_pairs(config, doc))
    done = [f"{_undo(container, repo, found, kept_shas[repo], message)} in {repo}" for repo, found in live.items()]
    _builds.sweep(container, config, session_dir, _builds.TakenBack(list(live), never, f"iteration {names} never kept"))
    # The same tree as the kept point's: the point keeps its name, and is recorded again with no gate having
    # measured it since (``move``). A tree the harness also committed to since: carried.
    same = Point(doc.get("iteration", 0), doc.get("verdict", AT_START), label)
    new = (
        move(container, config, session_dir, same)
        if not _moved(container, config, doc)
        else record(container, config, session_dir, carried)
    )
    line = (
        f"iteration {names} was never kept, yet its commits were still in the tree (its restore never ran): "
        f"{'; '.join(done)}" + (f"; noted for the revisit: iteration {', '.join(map(str, noted))}" if noted else "")
    )
    return {**(new or {}), "line": line}


_KEEP, _PROBE, _REVERT, _INVALID = "KEEP", "PROBE", "REVERT", "INVALID"
#: A gate row's decisions (arbor/measure/intents.py, ``legacy_decision``), and the two that keep a tree. Every other
#: decision is an annotation (arbor/directions/, ``ANNOTATIONS``).
GATE_DECISIONS = (_KEEP, _PROBE, _REVERT, _INVALID)
KEPT_DECISIONS = (_KEEP, _PROBE)

_ITER = re.compile(r"iter-(\d+):")
_REVERT_OF = re.compile(r'Revert "iter-(\d+):')
#: How ``restore``'s commit begins: it set the tree back to the kept point, undoing every commit before it.
_RESTORE = "Restore the kept tree of "


def _pairs(config: dict, doc: dict) -> list[tuple[str, str]]:
    """``(repository, kept commit)``: the workspace's, then each editable tree's the config still names."""
    pairs = [(config.get("workspace_root", ""), doc["workspace"])]
    return pairs + [(t, sha) for t, sha in (doc.get("trees") or {}).items() if t in _trees.paths(config)]


def _verdicts(session_dir: str | Path) -> dict[int, dict]:
    """Each iteration's last gate row (``directions.verdict_row``'s rule), from ``session.json``."""
    try:
        lessons = json.loads((Path(session_dir) / "session.json").read_text()).get("lessons") or []
    except (OSError, ValueError, AttributeError):
        return {}
    return {
        row["iteration"]: row
        for row in lessons
        if isinstance(row, dict) and isinstance(row.get("iteration"), int) and row.get("decision") in GATE_DECISIONS
    }


def _same_tree(container: str, repo: str, sha: str) -> bool:
    try:
        return _git(container, repo, _REV_PARSE, f"{sha}^{{tree}}") == _git(container, repo, _REV_PARSE, "HEAD^{tree}")
    except RuntimeError:
        return False


def _moved(container: str, config: dict, doc: dict) -> bool:
    """Whether any repository's tree differs from the kept point's."""
    return not all(_same_tree(container, repo, sha) for repo, sha in _pairs(config, doc))


def _live(container: str, config: dict, session_dir: str | Path, doc: dict) -> dict[str, list[tuple[int, str, str]]]:
    """Per repository whose tree differs from the kept point's, the commits since that point of iterations the session
    never kept that nothing has undone: ``{repo: [(iteration, sha, subject), ...]}``, oldest first.

    The walk follows the repository's own line (``--first-parent``): a merged branch's commits are another session's.
    A ``Revert "iter-N: ..."`` undoes N's commits, and ``restore``'s commit undoes every one before it. An iteration is
    kept when its last gate row is a KEEP or a PROBE; one with no row was never booked."""
    verdicts = _verdicts(session_dir)
    found: dict[str, list[tuple[int, str, str]]] = {}
    for repo, sha in _pairs(config, doc):
        if _same_tree(container, repo, sha):
            continue
        try:
            log = _git(container, repo, _LOG, "--reverse", "--first-parent", _SHA_SUBJECT, f"{sha}..HEAD")
        except RuntimeError:
            continue
        live: list[tuple[int, str, str]] = []
        for line in log.splitlines():
            commit, _, subject = line.partition("\t")
            if subject.startswith(_RESTORE):
                live = []
            elif m := _REVERT_OF.match(subject):
                live = [c for c in live if c[0] != int(m.group(1))]
            elif (m := _ITER.match(subject)) and (verdicts.get(int(m.group(1))) or {}).get(
                "decision"
            ) not in KEPT_DECISIONS:
                live.append((int(m.group(1)), commit, subject))
        if live:
            found[repo] = live
    return found


def _undo(container: str, repo: str, live: list[tuple[int, str, str]], kept_sha: str, message: str) -> str:
    """Revert ``live``'s commits in ``repo``, newest first, as the orphan walk does; what was done. A revert that does
    not apply (a later commit touched the same lines) sets the whole tree back to the kept point instead, as
    ``restore`` would: what the harness committed since goes too, and the log says so."""
    _git(container, repo, "checkout", "--", ".", check=False)
    _git(container, repo, "clean", "-fdq", check=False)
    try:
        for _, sha, subject in reversed(live):
            if _git(container, repo, _DIFF, "--name-only", f"{sha}~1", sha):
                _git(container, repo, "revert", "--no-edit", sha)
            else:
                _git(container, repo, _COMMIT, "-q", "--allow-empty", "-m", f'Revert "{subject}"')
        return f"reverted {', '.join(sha[:12] for _, sha, _ in live)}"
    except RuntimeError as exc:
        _git(container, repo, "revert", "--abort", check=False)
        _restore_repo(container, repo, kept_sha, message)
        why = (str(exc).strip().splitlines() or [repr(exc)])[-1][:160]
        return f"a revert did not apply ({why}): the kept tree is back, and what the harness committed since went too"


def _note_live(config: dict, session_dir: str | Path, live: dict[str, list[tuple[int, str, str]]]) -> list[int]:
    """Note each NOT MEASURED iteration among ``live`` that ``invalids.json`` lacks, for the revisit, as
    ``note_invalid`` would have; the iterations noted."""
    verdicts = _verdicts(session_dir)
    path = Path(session_dir) / INVALIDS
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        doc = []
    have = {e.get("iteration") for e in doc if isinstance(e, dict)}
    workspace = config.get("workspace_root", "")
    commits: dict[int, dict[str, str]] = {}
    for repo, found in live.items():
        for n, sha, _ in found:
            commits.setdefault(n, {})[repo] = sha  # the newest: a retried iteration's last attempt
    noted = []
    for n, by_repo in sorted(commits.items()):
        row = verdicts.get(n)
        if not row or row.get("decision") != _INVALID or n in have:
            continue
        entry = {
            "iteration": n,
            "change": row.get("change", ""),
            "intent": row.get("claim_class", "B"),
            "reason": row.get("reason", ""),
            "workspace": by_repo.get(workspace),
            "trees": {r: s for r, s in by_repo.items() if r != workspace},
            "revisit": None,
        }
        entry["patches"] = _save_patches(str(config.get("docker_container") or ""), config, session_dir, entry)
        doc.append(entry)
        noted.append(n)
    if noted:
        path.write_text(json.dumps(doc, indent=1) + "\n")
    return noted


START = "arbor: the tree at this start"


class Foreign(RuntimeError):
    """The workspace is not the session's kept tree (``foreign``): the start is refused."""


def foreign(container: str, config: dict, session_dir: str | Path) -> str | None:
    """Why a start must not take this workspace as the session's kept tree, or None.

    A session that starts again in another container (a new job, a container made again) has no commit to compare:
    the kept commit went with the old repository. It used to take the tree as it stood, so a workspace nobody restored
    became the kept tree, under a best that had been measured on another. The served files can be compared: the
    workspace's patch against its root (``save_landed_patch``) is, byte for byte, the latest checkpoint's (what ``arbor
    restore`` lays down) or the session's ``landed.patch`` (the last KEEP's, which a launcher may apply itself).

    None when it is the kept tree, and when that cannot be told: under a host that gates every KEEP and so owns the
    tree (``component.host_gates``); in the container
    the kept record names, where the tree moves only by the harness's own commits (``refresh``); in a session with
    neither a checkpoint's tree nor a ``landed.patch``; and when the workspace's patch cannot be made. Committed work
    only: a caller with a dirty workspace commits it first (``ensure``)."""
    from arbor import checkpoints, component
    from arbor.execute.workspace import save_landed_patch

    workspace = config.get("workspace_root", "")
    if not container or not workspace or component.host_gates(config):
        return None
    doc = load(session_dir)
    if doc and doc.get("container") == _trees._container_id(container):
        return None
    known: dict[str, str] = {}
    found = checkpoints.load(session_dir)
    sha = (((found[1].get("tree") or {}).get("files") or {}).get("tree.patch")) if found else None
    if sha:
        known[f"checkpoint {found[0]:04d}"] = sha
    landed = Path(session_dir) / "landed.patch"
    if landed.is_file():
        known["landed.patch"] = hashlib.sha256(landed.read_bytes()).hexdigest()
    if not known:
        return None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            save_landed_patch(container, workspace, Path(tmp) / "tree.patch", config)
            have = hashlib.sha256((Path(tmp) / "tree.patch").read_bytes()).hexdigest()
    except Exception:  # it cannot be told: the start goes on as it did
        _logger.debug("foreign: the tree's patch could not be read", exc_info=True)
        return None
    if have in known.values():
        return None
    return (
        f"the workspace {workspace} does not hold the tree this session kept: its served files are neither "
        f"{' nor '.join(known)}'s. The session last ran in another container, and a start here would take this "
        f"tree as the kept one, under a best measured on another. Restore the tree first (python3 -m arbor "
        f"restore, with this config), then start again"
    )


def ensure(container: str, config: dict, session_dir: str | Path) -> dict | None:
    """At a start: keep the record when it is this container's, else record the tree as it stands (a fresh session's
    start, or a resume in a new container, whose launcher restored the kept tree).

    What the workspace holds uncommitted then (a launcher's restore) is committed first, so the kept point has it and a
    restore cannot clean it away. Under a host the workspace is the host's to commit: a dirty one records nothing, and
    a REVERT there undoes its own commit only, as before.

    A resume in a new container whose tree is not the kept one raises ``Foreign`` and records nothing (``foreign``)."""
    from arbor import component
    from arbor.execute.workspace import has_changes

    doc = load(session_dir)
    if doc and doc.get("container") == _trees._container_id(container):
        return doc
    workspace = config.get("workspace_root", "")
    if not container or not workspace or not _head(container, workspace):
        return None
    try:
        dirty = has_changes(container, workspace)
    except RuntimeError:
        return None
    if dirty:
        if component.server_on_host(config):
            print("[arbor] kept tree: the host's workspace has uncommitted changes at the start; none recorded")
            return None
        _git(container, workspace, "add", "-A")
        _git(container, workspace, _COMMIT, "-q", "-m", START)
    why = foreign(container, config, session_dir)
    if why:
        raise Foreign(why)
    for line in _builds.notes(container, config):
        print(f"[arbor] builds: {line}")
    return record(container, config, session_dir, Point(verdict=AT_START))


def _exists(container: str, repo: str, sha: str) -> bool:
    try:
        _git(container, repo, "cat-file", "-e", f"{sha}^{{commit}}")
        return True
    except RuntimeError:
        return False


def _restore_repo(container: str, repo: str, sha: str, message: str) -> bool:
    """Set ``repo``'s tree to ``sha``'s in one commit; False when it already is. Untracked files go too, ignored ones
    stay: what ``changed`` would count as a change (a table the turn left uncommitted) is not part of the kept tree,
    while bytecode, builds and JIT outputs (``.gitignore``, ``trees.EXCLUDES``) are not changes."""
    _git(container, repo, "checkout", "--", ".", check=False)
    _git(container, repo, "clean", "-fdq", check=False)
    _git(container, repo, "restore", f"--source={sha}", "--staged", "--worktree", "--", ".")
    if not _git(container, repo, _DIFF, "--cached", "--name-only"):
        return False
    _git(container, repo, _COMMIT, "-q", "-m", message)
    return True


def restore(container: str, config: dict, session_dir: str | Path, iteration: int, why: str) -> list[str]:
    """Set the workspace and each editable tree back to the kept point, after a REVERT or a NOT MEASURED iteration;
    the repositories that changed. Nothing when there is no kept point (an older session), or its commit is gone."""
    doc = load(session_dir)
    workspace = config.get("workspace_root", "")
    if not doc or not container or not workspace:
        return []
    label = doc.get("label") or (f"iter-{doc['iteration']}" if doc.get("iteration") else _START_LABEL)
    message = f"Restore the kept tree of {label} after iteration {iteration} ({why})"
    from arbor.execute.workspace import has_changes

    changed, touched = [], []
    pairs = [(workspace, doc["workspace"])]
    pairs += [(t, sha) for t, sha in (doc.get("trees") or {}).items() if t in _trees.paths(config)]
    for repo, sha in pairs:
        if not _exists(container, repo, sha):
            print(f"[arbor] kept tree: {sha[:12]} is not a commit of {repo}; left as it is")
            continue
        try:
            try:
                dirty = has_changes(container, repo)  # what the turn left uncommitted is the change's too
            except RuntimeError:
                dirty = True
            if _restore_repo(container, repo, sha, message):
                changed.append(repo)
                dirty = True
            if dirty:
                touched.append(repo)
        except RuntimeError as exc:
            touched.append(repo)
            print(f"[arbor] kept tree: could not restore {repo}: {exc}")
    # What the trees were built into goes back with them: only where the change that went touched the tree. A
    # REVERT has reverted the iteration's own commits before this runs, so the trees it committed count too.
    touched += [t for t in _trees.committed(Path(session_dir) / f"iter_{iteration}") if t not in touched]
    _builds.sweep(
        container, config, session_dir, _builds.TakenBack(touched, [iteration], f"iteration {iteration}: {why}")
    )
    return changed


@dataclass(frozen=True)
class Invalid:
    """An iteration to note for the revisit: its number; its ``result`` (the change, the intent and the reason); and
    ``extra``, what else the note carries (``inconclusive``: a reverted change whose one reading settled nothing, with
    that reading, which is measured once more after the NOT MEASURED ones: arbor/directions/revisit.py)."""

    iteration: int
    result: dict
    extra: dict | None = None


def _own_commit(container: str, workspace: str, iteration: int) -> str | None:
    """The workspace's HEAD when it is the iteration's own commit (``iter-N:``); None when it is not, or cannot be
    asked."""
    sha = None
    if container and workspace:
        try:
            head = _git(container, workspace, _LOG, "-1", _SHA_SUBJECT)
            h, _, subject = head.partition("\t")
            if subject.startswith(f"iter-{iteration}:"):
                sha = h
        except RuntimeError:  # git cannot be asked: no commit is named
            pass
    return sha


def note_invalid(container: str, config: dict, session_dir: str | Path, invalid: Invalid) -> dict | None:
    """Note a NOT MEASURED iteration's committed change in ``<session>/invalids.json``, before the restore takes it out
    of the tree: its commits (the workspace's ``iter-N:`` HEAD and the editable trees' from ``iter_N/trees.json``), its
    change, intent and reason. None when it committed nothing (the agent did not run, a phase timed out first)."""
    iteration, result, extra = invalid.iteration, invalid.result, invalid.extra
    sha = _own_commit(container, config.get("workspace_root", ""), iteration)
    tree_shas = _trees.committed(Path(session_dir) / f"iter_{iteration}")
    path = Path(session_dir) / INVALIDS
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        doc = []
    # Noted once already, before a control restored the kept tree (the workspace's HEAD is the restore's now): its
    # commits are the ones noted then.
    old = next(
        (e for e in doc if isinstance(e, dict) and e.get("iteration") == iteration and e.get("revisit") is None), None
    )
    if old and not sha:
        sha, tree_shas = old.get("workspace"), tree_shas or old.get("trees") or {}
    if not sha and not tree_shas:
        return None
    entry = {
        "iteration": iteration,
        "change": result.get("change", ""),
        "intent": result.get("claim_class", "B"),
        "reason": result.get("reason", ""),
        "workspace": sha,
        "trees": tree_shas,
        "revisit": None,
        **(extra or {}),
    }
    # Kept now, while its commits are certain to be there; a note made again after a control keeps what it had.
    entry["patches"] = {**((old or {}).get("patches") or {}), **_save_patches(container, config, session_dir, entry)}
    doc = [e for e in doc if e.get("iteration") != iteration] + [entry]
    path.write_text(json.dumps(doc, indent=1) + "\n")
    return entry


def unnote(session_dir: str | Path, iteration: int) -> bool:
    """Take an iteration's unrevisited note out of ``invalids.json``: it was noted before a control, and the control
    showed the change was at fault (a REVERT is final). True when one went."""
    path = Path(session_dir) / INVALIDS
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    left = [
        e
        for e in doc
        if not (
            isinstance(e, dict)
            and e.get("iteration") == iteration
            and e.get("revisit") is None
            and not e.get("inconclusive")
        )
    ]
    if len(left) == len(doc):
        return False
    path.write_text(json.dumps(left, indent=1) + "\n")
    shutil.rmtree(Path(session_dir) / PATCHES / f"{int(iteration):04d}", ignore_errors=True)
    return True


def note_reverted(container: str, config: dict, session_dir: str | Path, row: dict, why: str) -> dict | None:
    """Put a reverted iteration's change back in the revisit queue (``invalids.json``): it was reverted as the
    change's serving failure, and the kept tree then failed on the same node, so the failure may have been the
    node's. Its commits are found as its row names it (the workspace's ``iter-N:`` commit, the editable trees' from
    ``iter_N/trees.json``). None when it is noted already or its commits cannot be found."""
    n = row.get("iteration")
    workspace = config.get("workspace_root", "")
    path = Path(session_dir) / INVALIDS
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        doc = []
    if not isinstance(n, int) or any(isinstance(e, dict) and e.get("iteration") == n for e in doc):
        return None
    sha = None
    if container and workspace:
        try:
            log = _git(container, workspace, _LOG, "-400", _SHA_SUBJECT)
        except RuntimeError:
            log = ""
        sha = next(
            (line.split("\t", 1)[0] for line in log.splitlines() if line.split("\t", 1)[-1].startswith(f"iter-{n}:")),
            None,
        )
    tree_shas = _trees.committed(Path(session_dir) / f"iter_{n}")
    if not sha and not tree_shas:
        return None
    entry = {
        "iteration": n,
        "change": row.get("change", ""),
        "intent": row.get("claim_class", "B"),
        "reason": why,
        "workspace": sha,
        "trees": tree_shas,
        "revisit": None,
        "reverted": True,
    }
    entry["patches"] = _save_patches(container, config, session_dir, entry)
    path.write_text(json.dumps(doc + [entry], indent=1) + "\n")
    return entry


def after_pass(container: str, config: dict, session_dir: str | Path, iteration: int, result: dict) -> str:
    """What the driver does to the tree after an iteration, by its decision; a line for the log, or ""."""
    decision = str(result.get("decision") or "").upper()
    if not container or not config.get("workspace_root"):
        return ""
    if decision in KEPT_DECISIONS or result.get("retracted"):
        # A KEEP or PROBE keeps its tree; a retraction rewrote the tree after the verdict, so the tree it left is
        # the one kept now, whatever the iteration's own verdict.
        record(container, config, session_dir, Point(iteration, decision.lower() or "retraction"))
        return ""
    if decision not in (_REVERT, _INVALID):
        return ""
    noted = note_invalid(container, config, session_dir, Invalid(iteration, result)) if decision == _INVALID else None
    if decision == _REVERT:
        unnote(session_dir, iteration)  # noted before its control, which showed the change at fault
    changed = restore(container, config, session_dir, iteration, "not measured" if decision == _INVALID else "reverted")
    parts = []
    if noted:
        parts.append(f"iteration {iteration}'s change noted for a revisit")
    if changed:
        parts.append(f"restored the kept tree in {', '.join(changed)}")
    return "; ".join(parts)

# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The editable trees outside the workspace (AITER under site-packages), committed and reverted with each iteration.

The workspace is a git repository the harness commits, reverts and patches every iteration. The other
``editable_packages`` were touched only at a KEEP (arbor/execute/packages.py copies their changed ``.py`` files). So a
change confined to one of them was booked "REVERT: no changes" and stayed in place, and one beside a workspace change was
measured with it but outlived the REVERT, credited to whatever came next. A tuned MoE table an agent wrote into AITER's
``configs/model_configs/``, which AITER scans at load, did both.

Each of those trees is a git repository from the campaign's start (``ensure``), with a baseline commit of what the tree
held then, bytecode and JIT outputs kept out (``EXCLUDES``), and the baseline recorded in ``<session>/trees.json``. Every
iteration then:

- **sees** a change in any tree, untracked files included (``changed``);
- **commits** each changed tree with the workspace's message (``commit``), recorded in ``iter_N/trees.json``;
- **shows** those commits to the critic beside the workspace's diff (``diff``);
- **reverts** them with the workspace (``revert``, by the iteration's commit subject).

A KEEP's capture takes every file a tree changed since its baseline, not only ``.py`` (packages.py).

**A submodule's own content is not tracked.** A tree that is a clone may carry submodules, and an image may ship one
with files changed inside it. No commit of the tree can hold a submodule's content, so it is not the tree's change
(arbor/execute/workspace.py ``STATUS``): counted, it made the tree read as changed at every look, and its commit failed
with nothing staged, three iterations in a row. What that leaves untracked is said, never hidden:

- **at a start** (``ensure``), each submodule whose content differs from its commit is named, with what follows from
  it: that content is in no commit, no revert takes it out, and no KEEP carries it to another container;
- **at each iteration** (``submodule_moves``), a submodule whose content is not what the start recorded ends the run
  at that iteration, before anything is committed or measured (the loop books the cause ``change_uncarried`` and
  writes ``submodule_stop``'s words). It is reported at every look until it is settled (``submodule_settle``) or is
  back to what the record holds: content that is in the tree and in no commit would be served under every later
  iteration, and credited to whatever came next;
- **at the next start** the record is the one the run stopped with (``ensure``'s ``hold_submodules``), never a fresh
  look: a fresh look would take the content that stopped the run for content the image shipped. The stop is set aside
  there once no submodule holds other content than recorded (arbor/master/ ``clear_uncarried``).

A submodule whose commit moved is the tree's change, as any other. A campaign that means to work in such a library
gives it a checkout of its own that no outer repository tracks as a submodule, named as an editable package. Naming a
tracked submodule's directory as a package does not do it: each commit there moves the outer tree's pointer, and the
outer tree then reads as changed at every iteration. Tracking a submodule's content as a tree is not built.

Under a host (component mode) nothing here runs: the trees are the host's.
"""

from __future__ import annotations

import json
import logging
import shlex
from pathlib import Path

from arbor.execute.workspace import GIT_EXCLUDE_PATTERNS, HOST, has_changes, run_in

_logger = logging.getLogger(__name__)

FILE = "trees.json"  # <session>/: each tree's baseline, for the container it was taken in
ITER_FILE = "trees.json"  # iter_N/: the trees this iteration committed, {path: sha}
# A pattern with a slash inside matches from the repository's root only; ``**/`` matches it under a package
# directory too (AITER's tree is /sgl-workspace/aiter/aiter, its repository /sgl-workspace/aiter).
EXCLUDES = (*GIT_EXCLUDE_PATTERNS, "*.so", "*.o", "**/jit/build/", "**/jit/flydsl_cache/")
_IDENTITY = ("-c", "user.name=arbor", "-c", "user.email=arbor@localhost")
_REV_PARSE, _HEAD, _SHOW_TOPLEVEL, _DIFF = "rev-parse", "HEAD", "--show-toplevel", "diff"


def editable(config: dict) -> list[dict]:
    """The config's editable packages other than the workspace (which landed.patch carries). Here rather than in
    arbor/execute/packages.py, which imports this module, so the two do not import each other."""
    ws = str(config.get("workspace_root") or "").rstrip("/")
    return [
        p
        for p in config.get("editable_packages") or []
        if p.get("name") and p.get("path") and str(p["path"]).rstrip("/") != ws
    ]


def paths(config: dict) -> list[str]:
    """The editable packages other than the workspace, which this module tracks: none under a host."""
    from arbor import component

    if component.server_on_host(config):
        return []
    return [str(p["path"]).rstrip("/") for p in editable(config)]


def _git(container: str, tree: str, *args: str, check: bool = True, timeout: int = 900) -> str:
    r = run_in(container, ["git", *_IDENTITY, "-C", tree, *args], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} in {tree}: {(r.stderr or r.stdout).strip()[-300:]}")
    return r.stdout.strip()


def _container_id(container: str) -> str:
    if container == HOST:
        return HOST
    try:
        import subprocess

        r = subprocess.run(
            ["docker", "inspect", "--format", "{{.Id}}", container], capture_output=True, text=True, timeout=60
        )
        return r.stdout.strip() or container
    except (OSError, ValueError):
        return container


def node_id(container: str) -> str:
    """What tells one node from another: the host's name with the container's id. A container of the same name on
    another host is another node, and so is the host itself, which a component run uses as its container."""
    import socket

    return f"{socket.gethostname()}/{_container_id(container)}"


def _baseline(container: str, tree: str, known: dict[str, str]) -> str | None:
    """Make ``tree`` a git repository with a baseline commit, and give the baseline: ``known``'s where it has one.
    None where the tree is no directory of the container."""
    if run_in(container, ["test", "-d", tree], capture_output=True).returncode != 0:
        return None
    if _git(container, tree, _REV_PARSE, "--git-dir", check=False) == "":
        _git(container, tree, "init", "-q")
    _excludes(container, tree)
    head = _git(container, tree, _REV_PARSE, "--verify", "-q", _HEAD, check=False)
    if not head or has_changes(container, tree):
        _git(container, tree, "add", "-A")
        _git(container, tree, "commit", "-q", "--allow-empty", "-m", f"arbor: baseline of {Path(tree).name}")
    return known.get(tree) or _git(container, tree, _REV_PARSE, _HEAD)


def _submodules_at_start(
    container: str, record: dict, baselines: dict[str, str], taken: dict | None
) -> dict[str, dict[str, str]]:
    """Each tree's submodules whose own content differs from their commit, said: the kept record's (``taken``) for a
    tree it knew, a fresh look otherwise."""
    subs: dict[str, dict[str, str]] = {}
    for tree in baselines:
        if taken is not None and tree in (record.get("trees") or {}):
            found = dict(taken.get(tree) or {})
        else:
            found = submodules(container, tree)
        if found:
            subs[tree] = found
    for tree, found in subs.items():
        for path in found:
            print(
                f"[arbor] trees: {tree}: the submodule {path} holds content its commit does not (the image's, or an "
                f"earlier run's). Arbor tracks no submodule's content: it is in no commit, no revert takes it out "
                f"and no KEEP carries it to another container. A change of it during an iteration ends the run "
                f"at that iteration",
                flush=True,
            )
    return subs


def ensure(container: str, config: dict, session_dir: str | Path, hold_submodules: bool = False) -> dict[str, str]:
    """Make each tree a git repository with a baseline commit, at every start; ``{path: baseline}``.

    A tree that is not a repository is initialized; one that is (a clone, a launcher's) is kept, its uncommitted state
    committed as the baseline. A baseline taken in this container is kept on a resume; a new container gets new ones,
    which hold what a launcher restored of earlier KEEPs. Recorded in ``<session>/trees.json``.

    ``hold_submodules``: the run stopped on a submodule's content (``change_uncarried``), so the record of the
    submodules is kept as it is, in a new container too.
    """
    trees = paths(config)
    if not container or not trees:
        return {}
    session_dir = Path(session_dir)
    record_path = session_dir / FILE
    try:
        record = json.loads(record_path.read_text())
    except (OSError, ValueError):
        record = {}
    cid = _container_id(container)
    known = record.get("trees", {}) if record.get("container") == cid else {}
    baselines: dict[str, str] = {}
    for tree in trees:
        baseline = _baseline(container, tree, known)
        if baseline is not None:
            baselines[tree] = baseline
    # The container the campaign's trees were first made repositories in, kept across later ones: a baseline taken
    # in another container is not the campaign's start (``rebased``). A record written before this was kept says
    # nothing of its own container, and only a move from it can be told.
    earlier = record.get("container")
    started = record.get(STARTED_IN) or (earlier if earlier not in (None, cid) else None) or (None if record else cid)
    # Each submodule whose own content differs from its commit: said, and what the iterations' looks compare with
    # (``submodule_moves``). A record an earlier start took in this container is kept, and any record is while the
    # run is stopped on a submodule's content (``hold_submodules``): a fresh look would take the content that stopped
    # the run for content the image shipped, and it would go quiet. Otherwise a new container gets a fresh look, and
    # so does a tree the record did not know.
    taken = (
        record.get(SUBMODULES) if SUBMODULES in record and (record.get("container") == cid or hold_submodules) else None
    )
    subs = _submodules_at_start(container, record, baselines, taken)
    # The key is written when empty too: a start reads from it that the submodules were looked at.
    record_path.write_text(
        json.dumps(
            {"container": cid, "trees": baselines, **({STARTED_IN: started} if started else {}), SUBMODULES: subs},
            indent=1,
        )
        + "\n"
    )
    return baselines


#: ``<session>/trees.json``: ``{tree: {submodule's path from the repository's top: a fingerprint of its content}}``, for
#: the submodules whose content differs from their commit, as the last look found them.
SUBMODULES = "submodules"
#: Untracked files in a submodule that a build or an import leaves: not an edit.
_BUILT = (".pyc", ".pyo", ".o", ".so", ".a", ".d")
#: The fingerprint of an empty diff (sha256 of nothing, as ``submodules`` cuts it).
_NO_DIFF = "e3b0c44298fc1c14"
#: What a look found of a submodule's content, against the look before.
_NEW, _CLEAN, _EDITED = "new", "clean", "edited"


def submodules(container: str, tree: str, strict: bool = False) -> dict[str, str]:
    """The submodules of ``tree``'s repository whose own content differs from their commit: ``{path from the
    repository's top: fingerprint}``. The fingerprint is of the tracked files' diff and the names of the untracked
    files a build does not leave, so it moves when a source is edited or added and not when something is compiled.
    {} where the tree is no repository or git cannot be asked.

    ``strict``: raise where git cannot be asked, for a caller that must not take "could not look" for "nothing
    differs"."""
    import hashlib

    try:
        top = _git(container, tree, _REV_PARSE, _SHOW_TOPLEVEL)
        # Asked at the top: a status prints its paths from where it is asked, and a tree may be a directory inside.
        status = _git(container, top, "status", "--porcelain=v2", "--ignore-submodules=none")
    except (RuntimeError, OSError):
        if strict:
            raise
        return {}
    out: dict[str, str] = {}
    for line in status.splitlines():
        parts = line.split(" ", 8)
        # "1 XY <sub> ...  <path>": <sub> is S<c><m><u> for a submodule; m: tracked files modified, u: untracked ones.
        if len(parts) < 9 or parts[0] != "1" or not parts[2].startswith("S") or parts[2][2:4] == "..":
            continue
        path = parts[8]
        where = f"{top}/{path}"
        try:
            diff = run_in(
                container,
                ["bash", "-c", "git diff HEAD | sha256sum | cut -c1-16"],
                workdir=where,
                capture_output=True,
                text=True,
                timeout=900,
            ).stdout.strip()
            names = [
                n
                for n in _git(container, where, "ls-files", "--others", "--exclude-standard").splitlines()
                if not n.endswith(_BUILT) and "__pycache__/" not in n
            ]
        except (RuntimeError, OSError):
            if strict:
                raise
            continue
        if strict and not diff:
            raise RuntimeError(f"the content of the submodule {path} of {tree} could not be read")
        if diff == _NO_DIFF and not names:
            continue  # only what a build left: its content is its commit's
        out[path] = hashlib.sha256((diff + "\n" + "\n".join(sorted(names))).encode()).hexdigest()[:16]
    return out


def submodule_files(container: str, tree: str, path: str, limit: int = 8) -> list[str]:
    """Some of the files that make a submodule's content differ from its commit: the tracked ones changed, then the
    untracked ones the fingerprint counts. For the log: a campaign sees at once whether it was an edit or something a
    build left that ``_BUILT`` does not name. [] when it cannot be asked."""
    try:
        where = f"{_git(container, tree, _REV_PARSE, _SHOW_TOPLEVEL)}/{path}"
        changed_ = _git(container, where, _DIFF, _HEAD, "--name-only").splitlines()
        added = [
            n
            for n in _git(container, where, "ls-files", "--others", "--exclude-standard").splitlines()
            if not n.endswith(_BUILT) and "__pycache__/" not in n
        ]
        return (sorted(changed_) + sorted(added))[:limit]
    except (RuntimeError, OSError):
        return []


def submodule_moves(container: str, config: dict, session_dir: str | Path) -> list[dict]:
    """The submodules whose content is not what the record holds (a start's look, or the last settled one): ``[{tree,
    submodule, change}]``, ``change`` one of ``edited`` (its content differs from its commit, and differently than
    recorded), ``new`` (it differs now and the record has none) and ``clean`` (the record has one and it no longer
    differs). An ``edited`` or ``new`` one carries ``files``, some of the files that differ (``submodule_files``).

    **An ``edited`` or ``new`` one is reported at every look until it is settled** (``submodule_settle``), or goes
    back to what the record holds: such content is in the tree, in no commit, and nothing of Arbor's takes it out, so
    it must not go quiet after the look that found it. A ``clean`` one settles by itself. Never raises: [] when it
    cannot look, and the record is then left as it is (a look that failed is not a submodule gone clean)."""
    try:
        if not (Path(session_dir) / FILE).is_file():
            return []  # no record: a session with no editable tree writes none, and has nothing to look at
        return submodule_look(container, config, session_dir)
    except Exception:  # a look that fails must not end an iteration
        _logger.debug("submodule_moves: the look failed", exc_info=True)
        return []


def _tree_moves(container: str, tree: str, before: dict[str, str], found: dict[str, str]) -> list[dict]:
    """One move for each submodule of ``tree`` whose content, as a look ``found`` it, is not what the record held
    ``before``."""
    moves = []
    for path in sorted(set(found) | set(before)):
        if found.get(path) == before.get(path):
            continue
        change = _NEW if path not in before else _CLEAN if path not in found else _EDITED
        moves.append(
            {
                "tree": tree,
                "submodule": path,
                "change": change,
                **({"files": submodule_files(container, tree, path)} if change != _CLEAN else {}),
            }
        )
    return moves


def submodule_look(container: str, config: dict, session_dir: str | Path) -> list[dict]:
    """``submodule_moves``, raising where it cannot look: for the start that decides whether a run stopped on a
    submodule's content may go on, which must not read "could not look" as "nothing differs"."""
    record_path = Path(session_dir) / FILE
    record = json.loads(record_path.read_text())
    was = record.get(SUBMODULES) or {}
    moves, after = [], {tree: dict(found) for tree, found in was.items()}
    for tree in paths(config):
        if tree not in (record.get("trees") or {}):
            continue
        before = was.get(tree) or {}
        found = submodules(container, tree, strict=True) if before or _has_submodules(container, tree) else {}
        here = _tree_moves(container, tree, before, found)
        moves.extend(here)
        for move in here:
            if move["change"] == _CLEAN:
                after[tree].pop(move["submodule"], None)
    after = {tree: found for tree, found in after.items() if found}
    if after != was:
        record_path.write_text(json.dumps({**record, SUBMODULES: after}, indent=1) + "\n")
    return moves


def _has_submodules(container: str, tree: str) -> bool:
    """Whether ``tree``'s repository has any submodule: one cheap question before a status that looks inside them."""
    try:
        top = _git(container, tree, _REV_PARSE, _SHOW_TOPLEVEL)
        return run_in(container, ["test", "-f", f"{top}/.gitmodules"], capture_output=True).returncode == 0
    except (RuntimeError, OSError):
        return False


def submodule_settle(container: str, config: dict, session_dir: str | Path) -> dict[str, dict[str, str]]:
    """Take the submodules' content as it is now for the record: what a person does who has put a submodule back, or
    who accepts what it holds. The record written, ``{tree: {submodule: fingerprint}}``."""
    record_path = Path(session_dir) / FILE
    record = json.loads(record_path.read_text())
    now = {
        tree: found
        for tree in paths(config)
        if tree in (record.get("trees") or {}) and (found := submodules(container, tree))
    }
    record_path.write_text(json.dumps({**record, SUBMODULES: now}, indent=1) + "\n")
    return now


def submodule_said(move: dict) -> str:
    """One move, in a sentence that is the same at every look (no iteration in it): a failure that repeats is counted
    as the same failure by its words."""
    what = {
        "edited": "holds other content than Arbor recorded",
        "new": "holds content its commit does not",
        "clean": "no longer holds content its commit does not",
    }[move["change"]]
    files = move.get("files") or []
    return (
        f"the submodule {move['submodule']} of {move['tree']} {what}"
        + (f" (among its files: {', '.join(files)})" if files else "")
        + ". Arbor tracks no submodule's content: it is in no commit, no verdict keeps it or takes it out, and it "
        "stays under every later iteration"
    )


def submodule_refusal(moves: list[dict]) -> str | None:
    """Why an iteration cannot go on, when a look found content in a submodule that no commit can hold (``edited``,
    ``new``); None when it found none. The words are the same at every look."""
    held = [m for m in moves if m["change"] in (_EDITED, _NEW)]
    if not held:
        return None
    where = "; ".join(f"{m['submodule']} of {m['tree']}" for m in held)
    return (
        f"the content of a submodule of an editable tree changed ({where}), which no commit can hold: it cannot "
        f"be kept, and Arbor cannot take it out. Put the submodule back as it was and remove what was built from "
        f"it; or, to work in that library, give the campaign a checkout of its own that no outer repository "
        f"tracks as a submodule, named as an editable package of its own"
    )


def submodule_stop(moves: list[dict]) -> str | None:
    """ABORTED.md's words for a run that ends on a submodule's content (``submodule_refusal``'s, and the way on);
    None when ``moves`` holds no ``edited`` or ``new`` one."""
    why = submodule_refusal(moves)
    if not why:
        return None
    files = sorted({name for m in moves if m["change"] in (_EDITED, _NEW) for name in m.get("files") or []})
    return (
        f"{why}. The run ends at this iteration: served on, that content would be under every later reading and "
        f"credited to whatever was measured next"
        + (f". Among the files that differ: {', '.join(files[:8])}" if files else "")
        + ". Start the same command when it is done: the stop is set aside by itself once no submodule holds "
        "other content than Arbor recorded, and a `clear` message is refused. If the files are what a build "
        "leaves and no edit, that is a list Arbor is missing: report them"
    )


#: ``<session>/trees.json``: the container the trees' first baselines were taken in.
STARTED_IN = "started_in"


def rebased(session_dir: str | Path) -> bool | None:
    """Whether the trees' baselines are another container's than the campaign's first: they then hold what a
    launcher laid down of earlier KEEPs, and are not the campaign's start. None when the record does not say (it
    predates ``started_in`` and the container has not changed since)."""
    try:
        record = json.loads((Path(session_dir) / FILE).read_text())
    except (OSError, ValueError):
        return None
    started = record.get(STARTED_IN) if isinstance(record, dict) else None
    return None if not started else started != record.get("container")


def _excludes(container: str, tree: str) -> None:
    """Bytecode and JIT outputs stay out of every commit (``.git/info/exclude``, beside the tree's own ignores)."""
    script = (
        f'cd {shlex.quote(tree)} && f=$(git rev-parse --git-path info/exclude) && mkdir -p "$(dirname "$f")" '
        f'&& touch "$f" && for p in {" ".join(shlex.quote(p) for p in EXCLUDES)}; do '
        f'grep -qxF "$p" "$f" || printf \'%s\\n\' "$p" >> "$f"; done'
    )
    run_in(container, ["bash", "-c", script], capture_output=True)


def baselines(session_dir: str | Path) -> dict[str, str]:
    """``{path: baseline}`` from ``<session>/trees.json``, or {}."""
    try:
        return json.loads((Path(session_dir) / FILE).read_text()).get("trees", {})
    except (OSError, ValueError):
        return {}


def changed(container: str, config: dict) -> list[str]:
    """The trees with uncommitted changes, untracked files included (bytecode and JIT outputs excluded)."""
    out = []
    for tree in paths(config):
        try:
            if has_changes(container, tree):
                out.append(tree)
        except RuntimeError:
            continue  # not a repository (not ensured): nothing to commit there
    return out


def commit(container: str, trees: list[str], message: str, iter_dir: str | Path | None = None) -> dict[str, str]:
    """Commit each tree with the iteration's message; ``{path: sha}``, also written to ``iter_N/trees.json``. A tree
    with nothing to stage is passed over and said: a commit of nothing fails, and a failed commit ends the iteration
    as the harness's own fault."""
    done: dict[str, str] = {}
    for tree in trees:
        _git(container, tree, "add", "-A")
        if run_in(container, ["git", "-C", tree, _DIFF, "--cached", "--quiet"], capture_output=True).returncode == 0:
            print(
                f"[arbor] trees: {tree} has nothing a commit can hold; no commit there for this iteration", flush=True
            )
            continue
        _git(container, tree, "commit", "-q", "-m", message)
        done[tree] = _git(container, tree, _REV_PARSE, _HEAD)
    if iter_dir is not None and done:
        (Path(iter_dir) / ITER_FILE).write_text(json.dumps(done, indent=1) + "\n")
    return done


def committed(iter_dir: str | Path) -> dict[str, str]:
    """The trees an iteration committed, from ``iter_N/trees.json``."""
    try:
        return json.loads((Path(iter_dir) / ITER_FILE).read_text())
    except (OSError, ValueError):
        return {}


def diff(container: str, iter_dir: str | Path) -> str:
    """The iteration's commits in the trees, as one diff whose paths start with each tree's name."""
    parts = []
    for tree, sha in committed(iter_dir).items():
        name = Path(tree).name
        try:
            parts.append(
                _git(container, tree, _DIFF, f"--src-prefix=a/{name}/", f"--dst-prefix=b/{name}/", f"{sha}~1", sha)
            )
        except RuntimeError:
            parts.append(f"(could not read the diff of {tree})")
    return "\n".join(p for p in parts if p)


def revert(container: str, trees: list[str], subject: str) -> list[str]:
    """Revert, in each tree, a HEAD commit whose subject is the iteration's (``iter-N: ...``); the trees reverted.
    Tracked files a server run touched since are restored first. Untracked files are left: the commit took the turn's,
    and what appears after it is a server's own output, not the change."""
    out = []
    for tree in trees:
        try:
            _git(container, tree, "checkout", "--", ".", check=False)
            if subject and _git(container, tree, "log", "-1", "--format=%s", check=False) == subject:
                _git(container, tree, "revert", "--no-edit", _HEAD)
                out.append(tree)
        except RuntimeError as exc:
            print(f"[arbor] revert failed in {tree}: {exc}")
    return out

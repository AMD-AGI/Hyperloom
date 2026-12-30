# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: a KEEP's snapshot for the host.

A part of ``arbor.component`` (``arbor/component.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from arbor.interface import KEEP_SCHEMA
from arbor.version import provenance

from arbor.component_parts.names import (
    HOST,
    KEEP_FILE,
    LATEST,
    OUTBOX,
    TABLE_MAX_BYTES,
    _CONFIG_ATTR,
    _MIB,
    _OUTSIDE_FILE,
    _SESSION_FILE,
    _TWO_MINUTES_S,
)
from arbor.component_parts.config import _read_json, _tmp_ids, block, iso, log
from arbor.component_parts.blocks import strip_masks


# ── the KEEP snapshot ──────────────────────────────────────────────────────────

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def keep_count(lessons) -> int:
    """The keep signal a host polls: session.json's lessons whose decision is KEEP."""
    return sum(1 for l in lessons or [] if isinstance(l, dict) and l.get("decision") == "KEEP")


def outbox(config, session_dir) -> Path:
    """Where each KEEP's snapshot goes: ``component.outbox`` (default "keeps"), in the session."""
    return Path(session_dir) / (block(config).get("outbox") or OUTBOX)


def keep_name(number: int) -> str:
    """A snapshot's directory, and what LATEST holds: its number in four digits ("0007")."""
    return f"{int(number):04d}"


def _snapshots(out: Path) -> list[tuple[int, Path]]:
    """The outbox's finished snapshots, oldest first: the directories named by digits only."""
    try:
        found = [(int(p.name), p) for p in Path(out).iterdir() if p.name.isdigit() and p.is_dir()]
    except OSError:
        return []
    return sorted(found)


def _write_latest(out: Path, name: str | None) -> None:
    """LATEST: the four digits and no newline, replaced atomically. None removes it."""
    path = Path(out) / LATEST
    if name is None:
        path.unlink(missing_ok=True)
        return
    tmp = path.with_name(f".{LATEST}.{os.getpid()}.{next(_tmp_ids)}.tmp")
    tmp.write_text(name)
    os.replace(tmp, path)


@dataclass(frozen=True)
class _CopyTo:
    """Where a snapshot's table copies go, and how a line about one is said: the folder being built, what says a
    line, the label each line starts with, and the container the files are read in (``HOST``: this host)."""

    dest: Path
    say: object = log
    label: str = ""
    container: str = HOST


def _copy_tables(server_env: dict, workspace: str, to: _CopyTo) -> tuple[dict, dict]:
    """Every file an env var points at, copied to ``to.dest/tables/<VAR>/<basename>``. With a named container the
    paths are the container's: each file is read there and copied out with ``docker cp``.

    A file is an absolute path to an existing regular file; anything else an env var
    holds (a number, a directory, a relative path) is not a table, nor is a file a variable
    of the correctness check names (``accuracy.EVAL_KEYS``). Returns
    (``tables``: {VAR: {path, file, sha256, bytes}}, ``tables_outside_workspace``:
    {VAR: path}). A host uploads tables/ as kernel artifacts, so a table need not sit
    in the worktree; one outside it (symlinks resolved) is still flagged, since a host
    that loads only the worktree does not find it. A file over
    TABLE_MAX_BYTES is listed with ``skipped``, not copied.

    A value that is a ``:``-separated list (aiter's tables: MB gives the start's as its
    private default copies, then the start's rows; the agent appends its own) is
    {path: the whole value, files: [...]} (``_copy_list``). A list with no file is not a table.
    """
    from arbor.measure.accuracy import EVAL_KEYS

    tables: dict = {}
    outside: dict = {}
    there = bool(to.container) and to.container != HOST
    ws = (os.path.normpath(workspace) if there else os.path.realpath(workspace)) if workspace else ""
    (to.dest / "tables").mkdir(parents=True, exist_ok=True)
    for var in sorted(server_env.keys() - set(EVAL_KEYS)):
        value = server_env[var]
        if not isinstance(value, str) or not _ENV_NAME.match(str(var)):
            continue
        if os.pathsep in value.strip():
            files, strays = _copy_list(var, value.strip(), ws, to)
            if strays:
                outside[var] = value.strip()
            if files:
                tables[var] = {"path": value.strip(), "files": files}
            continue
        entry = _copy_table(var, Path(value.strip()), f"tables/{var}/", to)
        if entry is None:
            continue
        if not _within(entry["path"], ws, there):
            outside[var] = entry["path"]
        tables[var] = entry
    return tables, outside


def _copy_list(var: str, value: str, ws: str, to: _CopyTo) -> tuple[list, bool]:
    """A value that is a ``:``-separated list: each part that is a file copied to
    ``tables/<VAR>/<k>-<basename>`` (k its place in the list) and listed in order; and whether one of them is
    outside the workspace ``ws``. Parts that are not files stay in the value only."""
    files, strays = [], False
    there = bool(to.container) and to.container != HOST
    for k, part in enumerate(value.split(os.pathsep), 1):
        entry = _copy_table(var, Path(part.strip()), f"tables/{var}/{k}-", to)
        if entry is not None:
            files.append(entry)
            if not _within(entry["path"], ws, there):
                strays = True
    return files, strays


def _within(path: str, ws: str, there: bool = False) -> bool:
    """``path`` (symlinks resolved) is inside the workspace ``ws``, itself resolved. ``there``: both are a
    container's paths, compared as written (this host cannot resolve the container's symlinks)."""
    return bool(ws) and os.path.commonpath([os.path.normpath(path) if there else os.path.realpath(path), ws]) == ws


def _size_there(container: str, path: Path) -> int | None:
    """The bytes of the regular file ``path`` in the container (symlinks followed); None when it is not one there,
    or the container does not answer."""
    from arbor.execute.workspace import CallTimeout, run_in

    try:
        r = run_in(
            container, ["stat", "-L", "-c", "%F|%s", str(path)], capture_output=True, text=True, timeout=_TWO_MINUTES_S
        )
    except (OSError, subprocess.TimeoutExpired, CallTimeout):
        return None
    kind, _, size = r.stdout.strip().rpartition("|")
    return int(size) if r.returncode == 0 and kind.startswith("regular") and size.isdigit() else None


def _copy_table(var: str, path: Path, prefix: str, to: _CopyTo) -> dict | None:
    """One table file copied to ``to.dest/<prefix><basename>``: {path, file, sha256, bytes}, or
    None when ``path`` is not an absolute path to a regular file. In a named container the file is the
    container's, copied out with ``docker cp``; one that cannot be copied out is listed with ``skipped``."""
    if not path.is_absolute():
        return None
    dest, say, label, container = to.dest, to.say, to.label, to.container
    there = bool(container) and container != HOST
    if there:
        size = _size_there(container, path)
        if size is None:
            return None
    else:
        try:
            if not path.is_file():
                return None
            size = path.stat().st_size
        except OSError:
            return None
    entry = {"path": str(path), "file": None, "sha256": None, "bytes": size}
    if size > TABLE_MAX_BYTES:
        entry["skipped"] = f"over {TABLE_MAX_BYTES // _MIB} MiB: not copied"
        say(f"{label}{var}={path} is {size} bytes, over {TABLE_MAX_BYTES // _MIB} MiB: listed in keep.json, not copied")
        return entry
    rel = f"{prefix}{path.name}"
    (dest / rel).parent.mkdir(parents=True, exist_ok=True)
    digest, n = hashlib.sha256(), 0
    if there:
        try:
            r = subprocess.run(
                ["docker", "cp", "-L", f"{container}:{path}", str(dest / rel)],
                capture_output=True,
                text=True,
                timeout=600,
            )
            why = "" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["docker cp failed"])[-1]
        except (OSError, subprocess.TimeoutExpired) as exc:
            why = str(exc)
        if why or not (dest / rel).is_file():
            shutil.rmtree(dest / rel, ignore_errors=True)  # a directory, if the path became one
            (dest / rel).unlink(missing_ok=True)  # a half-written copy is not the table
            entry["skipped"] = f"not copied out of the container {container}: {why or 'no file came out'}"[:300]
            say(
                f"{label}{var}={path} was not copied out of the container {container} ({why or 'no file came out'}): "
                "listed in keep.json, not copied"
            )
            return entry
        with open(dest / rel, "rb") as src:
            for chunk in iter(lambda: src.read(_MIB), b""):
                digest.update(chunk)
                n += len(chunk)
    else:
        with open(path, "rb") as src, open(dest / rel, "wb") as dst:
            for chunk in iter(lambda: src.read(_MIB), b""):
                digest.update(chunk)
                dst.write(chunk)
                n += len(chunk)
    entry.update(file=rel, sha256=digest.hexdigest(), bytes=n)
    return entry


_ITER_SUBJECT = re.compile(r"iter-(\d+): ")


@dataclass(frozen=True)
class _Cut:
    """What a KEEP's snapshot is cut from: where the served tree is, the commits it is cut between, the snapshot
    before it, what was noted on the way, and the snapshot's time."""

    container: str
    workspace: str
    root: str
    parent: str
    commit: str
    previous: int | None = None
    notes: tuple = ()
    ts: str | None = None


def carried_changes(cut: _Cut, iteration: int, lessons, spec) -> list[dict]:
    """The earlier iterations' changes a KEEP's tree carries since its parent, oldest first.

    Every ``iter-N:`` commit in ``parent..commit`` other than this KEEP's own, that no
    ``Revert "iter-N: ..."`` undoes, and that changes what is served: the served pathspec,
    or arbor/config.json (flags and env, which the patches leave out). A NOT_MEASURED
    iteration keeps its tree, so its change rides into the next KEEP, whose gate judges
    only the two together (an earlier iteration's quick-reduce env rode into a later KEEP, for one).
    Each is named with its own verdict from session.json, for the host to see.
    """
    from arbor.execute.workspace import git

    container, workspace = cut.container, cut.workspace
    subjects = [
        line.split("\t", 1)
        for line in git(container, workspace, "log", "--format=%H%x09%s", f"{cut.parent}..{cut.commit}").splitlines()
        if "\t" in line
    ]
    reverted = {s[len('Revert "') : -1] for _, s in subjects if s.startswith('Revert "') and s.endswith('"')}
    rows = {}
    for row in lessons or []:
        if isinstance(row, dict) and isinstance(row.get("iteration"), int):
            rows[row["iteration"]] = row  # the last row of each iteration
    out = []
    for sha, subject in reversed(subjects):
        m = _ITER_SUBJECT.match(subject)
        if not m or int(m.group(1)) == iteration or subject in reverted:
            continue
        # Two calls: the served pathspec excludes arbor/config.json, and an exclusion wins
        # over any path named beside it.
        served = "".join(
            git(container, workspace, "diff-tree", "--no-commit-id", "--name-only", "-r", sha, "--", *paths).strip()
            for paths in (spec, ["arbor/config.json"])
        )
        if not served:
            continue  # a probe's eval/ or ledger files only
        n = int(m.group(1))
        row = rows.get(n, {})
        out.append(
            {
                "iteration": n,
                "change": subject[m.end() :],
                "commit": sha,
                "verdict": row.get("verdict") or row.get("decision") or "unknown",
                "reason": str(row.get("reason") or "")[:300],
            }
        )
    return out


@dataclass(frozen=True)
class Keep:
    """What a KEEP's snapshot is told of its KEEP: its ``number`` (the count a host polls, with this KEEP), its
    ``iteration``, ``metric``, ``change`` and ``intent``, and the snapshot's time (``now``).

    ``retracts`` (``{iteration, keep, finding}``) makes it a retraction's snapshot (arbor/records/retraction.py): the
    tree with an earlier KEEP's change reverted, which no gate measured. It goes into keep.json, and the
    iteration's own check records stay out: they are of the iteration's candidate, not of this tree."""

    number: int
    iteration: int
    metric: object
    change: str
    intent: str
    retracts: dict | None = None
    now: float | None = None


def _recorded_before(out: Path, number: int, label: str) -> tuple[int | None, dict | None]:
    """The newest snapshot numbered below ``number`` that holds a commit: (its number, its keep.json), or
    (None, None) for the first. One numbered at or above ``number`` was written for a KEEP session.json never
    recorded (the run stopped between the two): it is moved aside first and never chained to, so a change it
    left in the tree reaches the host in the next change.patch."""
    unrecorded = [d for n, d in _snapshots(out) if n >= number]
    for d in unrecorded:
        aside = out / f".{d.name}.unrecorded.{os.getpid()}.{next(_tmp_ids)}"
        os.rename(d, aside)
        log(
            f"{label}{d.name} was never recorded in session.json (the run stopped between the "
            f"snapshot and the record): moved aside to {aside.name}"
        )
    previous, prev = None, None
    for n, d in reversed(_snapshots(out)):
        doc = _read_json(d / KEEP_FILE)
        if doc and isinstance(doc.get("commit"), str) and doc["commit"]:
            previous, prev = n, doc
            break
    if unrecorded:  # LATEST named one of them: name the newest recorded one until ours is done
        _write_latest(out, keep_name(previous) if previous is not None else None)
    return previous, prev


def _parent_of(container: str, workspace: str, root: str, before: tuple, label: str) -> tuple[str, list]:
    """The commit change.patch is against, and what is noted of it: the snapshot before's commit (``before``:
    its number and its keep.json), else ``root``; ``root`` too, with a note, when that commit is not in the
    workspace's repository."""
    from arbor.execute.workspace import git

    previous, prev = before
    parent, notes = root, []
    if prev is not None:
        parent = prev["commit"]
        try:
            git(container, workspace, "cat-file", "-e", f"{parent}^{{commit}}")
        except RuntimeError:
            notes.append(
                f"KEEP {keep_name(previous)}'s commit {parent} is not in the workspace's "
                f"repository: change.patch is against root"
            )
            log(label + notes[-1])
            parent = root
    return parent, notes


def _links_of(session_dir, commit: str, tmp: Path) -> dict:
    """The links the served tree makes outside itself, and how they are rebuilt (arbor/execute/outside.py), when
    the driver recorded some for this commit: the record copied into the snapshot, and its counts for keep.json."""
    links = _read_json(Path(session_dir) / _OUTSIDE_FILE) or {}
    if links.get("head") == commit and (links.get("counts") or {}).get("links"):
        shutil.copyfile(Path(session_dir) / _OUTSIDE_FILE, tmp / _OUTSIDE_FILE)
        return {"outside": links.get("counts")}
    return {}


def _checks_of(session_dir, iteration: int, tmp: Path) -> dict:
    """What the iteration's checks say of this KEEP, for keep.json: the short-prompt check
    (arbor/measure/short_prompts.py: its brief always, why it did not run included; its record copied when it ran),
    the full GSM8K the KEEP was held to (arbor/measure/accuracy.py), and the switches it lands, served on
    (arbor/measure/switches.py): what a host that turns one on later needs to know."""
    out = {}
    sp = Path(session_dir) / f"iter_{iteration}" / "short_prompts_check.json"
    if sp.is_file():
        from arbor.measure.short_prompts import brief

        rec = json.loads(sp.read_text())
        out["short_prompts"] = brief(rec)
        if rec.get("verdict") in ("floor", "ok"):
            shutil.copyfile(sp, tmp / "short_prompts.json")
    acc = _read_json(Path(session_dir) / f"iter_{iteration}" / "accuracy" / "accuracy.json")
    if acc:
        from arbor.measure.accuracy import brief as accuracy_brief

        out["accuracy"] = accuracy_brief(acc)
    sw = _read_json(Path(session_dir) / f"iter_{iteration}" / "switches" / "switches.json")
    if sw:
        from arbor.measure.switches import brief as switches_brief

        out["switches"] = switches_brief(sw)
    return out


def _write_patches(tmp: Path, cut: _Cut, config) -> tuple[list, list]:
    """The snapshot's two patches; the pathspec they were written by, and what was left out of them.

    - Both patches use the served pathspec (no probes, logs, bytecode or arbor/config.json),
      byte for byte as git wrote them (``workspace._write_diff``).
    - ``left_out``: a file over ``workspace.OVERSIZE_BYTES`` stays out of both patches and
      is named in keep.json, with its size (a GPU core dump, for example)."""
    from arbor.execute.workspace import _write_diff, landed_pathspec, oversize, without

    container, workspace = cut.container, cut.workspace
    spec = landed_pathspec(getattr(config, _CONFIG_ATTR, config))
    left_out = oversize(container, workspace, cut.root, cut.commit, spec)
    spec = without(spec, left_out)
    _write_diff(container, workspace, tmp / "change.patch", "--binary", cut.parent, cut.commit, "--", *spec)
    _write_diff(container, workspace, tmp / "served.patch", "--binary", cut.root, cut.commit, "--", *spec)
    return spec, left_out


def _keep_doc(tmp: Path, cut: _Cut, keep: Keep, served: tuple, session_dir) -> dict:
    """keep.json's keys that every snapshot has, with the tables copied into ``tmp``. ``served``: the live
    config's environment without its masks, and the patches' pathspec.

    ``carries``: the earlier iterations' changes the tree holds since its parent that
    no gate judged on their own, such as a NOT_MEASURED iteration's (carried_changes)."""
    env, spec = served
    label = f"KEEP {keep_name(keep.number)}: "
    tables, outside = _copy_tables(env, cut.workspace, _CopyTo(tmp, label=label, container=cut.container))
    lessons = (_read_json(Path(session_dir) / _SESSION_FILE) or {}).get("lessons")
    carries = carried_changes(cut, keep.iteration, lessons, spec)
    doc = {
        "schema": KEEP_SCHEMA,
        "number": keep.number,
        "previous": cut.previous,
        "iteration": keep.iteration,
        "metric": keep.metric,
        "change": keep.change,
        "intent": keep.intent,
        "root": cut.root,
        "parent": cut.parent,
        "commit": cut.commit,
        "carries": carries,
        "ts": cut.ts,
        "tables": tables,
        "tables_outside_workspace": outside,
        "arbor": provenance(),
    }
    if keep.retracts is not None:
        doc["retracts"] = dict(keep.retracts)
    return doc


def _say_snapshot(label: str, doc: dict, workspace: str, where: Path) -> None:
    """The lines a written snapshot says: what it carries, a table outside the workspace, a file left out of the
    patches, and where it is."""
    carries, previous = doc["carries"], doc["previous"]
    if carries:
        log(
            f"{label}carries {len(carries)} earlier change(s) no gate judged on its own: "
            + "; ".join(f"iteration {c['iteration']} ({c['verdict']}): {c['change']}"[:200] for c in carries)
        )
    for var, path in doc["tables_outside_workspace"].items():
        log(
            f"{label}{var}={path} is outside the workspace ({workspace}): copied into tables/, "
            "but a host that loads only the worktree does not find it"
        )
    for f in doc.get("left_out") or []:
        log(
            f"{label}{f['path']} ({f['bytes']} bytes) is too large for a patch: left out of both, "
            "named in keep.json's left_out"
        )
    log(
        f"{label}{where} (previous {keep_name(previous) if previous is not None else 'none'}, "
        f"parent {doc['parent'][:12]}, commit {doc['commit'][:12]}, {len(doc['tables'])} table(s))"
    )


def snapshot_keep(config, session_dir, keep: Keep, *, container: str, workspace: str) -> dict:
    """The KEEP's snapshot (design §4): ``<outbox>/NNNN/``, then LATEST. Returns keep.json.

    ``keep`` is what the snapshot is told of its KEEP (``Keep``). The driver calls it before session.json
    records the KEEP, so the snapshot is whole before the count a host polls moves; ``keep.number`` is that
    count with this KEEP. Built in ``.NNNN.tmp`` and renamed, so a host never reads half of one.
    Raises on any failure: the caller logs it and keeps its verdict (bookkeeping, as
    landed.patch is), and the next snapshot's ``previous`` shows the gap.

    ``previous`` and ``parent``: the newest snapshot numbered below this one and its commit; ``null`` and ``root``
    for the first (``_recorded_before``, ``_parent_of``). config.json is the live arbor/config.json, what was
    measured (the server and bench agents may edit it after the commit), without the GPU masks the launch drops.
    What a retraction's snapshot is, ``Keep`` says.
    """
    from arbor.execute.workspace import base_commit, git, read_workspace_config

    ts = iso(time.time() if keep.now is None else keep.now)
    out = outbox(config, session_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = keep_name(keep.number)
    label = f"KEEP {name}: "
    previous, prev = _recorded_before(out, keep.number, label)
    root = base_commit(
        container, workspace, getattr(config, _CONFIG_ATTR, config)
    )  # component.root, else the first commit
    commit = git(container, workspace, "rev-parse", "HEAD")
    parent, notes = _parent_of(container, workspace, root, (previous, prev), label)
    cut = _Cut(container, workspace, root, parent, commit, previous, tuple(notes), ts)

    tmp = out / f".{name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        spec, left_out = _write_patches(tmp, cut, config)
        # Read in this frame, as it was: the live config is what the server's and the bench's agents edit.
        live = read_workspace_config(container, workspace)
        env = strip_masks(live.get("server_env") if isinstance(live.get("server_env"), dict) else {})
        (tmp / "config.json").write_text(
            json.dumps({"server_flags": live.get("server_flags", ""), "server_env": env}, indent=2) + "\n"
        )
        doc = _keep_doc(tmp, cut, keep, (env, spec), session_dir)
        doc.update(_links_of(session_dir, commit, tmp))
        if keep.retracts is None:  # a retraction's tree is not the one the iteration's checks checked
            doc.update(_checks_of(session_dir, keep.iteration, tmp))
        if left_out:
            doc["left_out"] = left_out
        if notes:
            doc["notes"] = notes
        (tmp / KEEP_FILE).write_text(json.dumps(doc, indent=1) + "\n")
        os.rename(tmp, out / name)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _write_latest(out, name)
    _say_snapshot(label, doc, workspace, out / name)
    return doc

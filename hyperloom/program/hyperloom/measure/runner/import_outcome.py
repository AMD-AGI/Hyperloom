# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whether every process of a test's server ran the farm's copy of each package the test rebuilt.

The farm is first on the server's ``PYTHONPATH`` and :func:`~hyperloom.measure.farm.verify_farm` checks that a fresh
interpreter finds it there, but that is the start of the server only: a worker starts from its parent's ``sys.path``,
which the framework may have changed by then (aiter puts its meta directory first). A worker that imported the image's
copy runs none of the patch, and the test would report the image's numbers as the candidate's.

Each process notes where it imported every rebuilt package from (:mod:`.import_origin_hook`, which
:func:`install_import_watch` puts in the farm's ``site`` directory as its ``sitecustomize``). A
test where one of them came from anywhere but the farm ends as an infrastructure failure, ``inert_patch``, naming the file
that was loaded: it is a ``measurement_failed`` that no negative result is written for, whatever the run itself ended
with. A test that ended well although no process imported a rebuilt package at all, or whose processes noted nothing,
ends the same way: the patch never ran, or whether it ran cannot be told.

A test of the operator's own checkout (a farm with a ``tree``) ends the same way when one of its processes opened a
file of the checkout or of the session's snapshot of it rather than of the test's copy: what it ran there is not the
patch. A confined runner cannot read the checkout at all; an unconfined one could, through a path the script names
itself. Such a test that ended well must also show it ran the copy, the baseline too, or it ends so as well: when no
process loaded the watch (a script that set its own ``PYTHONPATH``, or ran Python with ``-I``, ``-E`` or ``-S``) nothing
can be told; a test whose patch writes files must have opened one of them in some process, since a process may run one
file of the copy and import the patched module from elsewhere, or not at all; a baseline,
or a patch that only deletes files, must have opened some file of the copy. A baseline that fails so stops the session
in its prelude, rather than every candidate failing later.

A native server loads its model package without Python. Its evidence is the launch every round records: the model
flag must name the test's copy, or the deployment document in it, including on the round that boots a sweep.

The notes are read after the run rather than polled at readiness: the processes write them when they import, which is
before the server answers, and the file read is the same. The runner's own processes write them too (its check of the
farm imports each native module the farm laid, and with it the module's package), so the runner clears them with
:func:`clear_import_notes` just before the server starts: only the server's processes are counted.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.contracts.measurement import FailureClass
from hyperloom.measure.farm import Farm, TreeCopy
from hyperloom.measure.runner import import_origin_hook
from hyperloom.measure.runner.import_origin_hook import (
    COPY_READ,
    FORBIDDEN_READ,
    ORIGIN_FIELD,
    PACKAGE_FIELD,
    PATCH_READ,
    WATCHED,
)
from hyperloom.measure.runner.jit_outcome import failed_outcome
from hyperloom.rounds.grid.grid_base import grid_run_dirs
from hyperloom.rounds.round_folder import read_round_launch
from hyperloom_common.fs_utils import path_aliases
from inference_suite.frameworks import framework_facts

__all__ = [
    "INERT_PATCH",
    "ImportNote",
    "clear_import_notes",
    "import_notes",
    "install_import_watch",
    "read_import_notes",
    "refine_imports",
]

INERT_PATCH = "inert_patch"
_NOTES_DIR = "imports"
_HOOK_FILE = "sitecustomize.py"
_SHOWN = 3


@dataclass(frozen=True)
class ImportNote:
    """One process's import of one rebuilt package: the process, the package and the file it was executed from."""

    pid: int
    package: str
    origin: str


def import_notes(farm: Farm) -> Path:
    """The directory the server's processes note the copy of each rebuilt package they imported in, beside ``site``."""
    return farm.site.parent / _NOTES_DIR


def install_import_watch(farm: Farm) -> None:
    """Make every Python process started with the farm on its path note where it imports each rebuilt package from,
    and, when the farm lays a copy of the operator's checkout, the first file it opens of the checkout or its snapshot
    and the first of the copy."""
    tree = farm.watched_tree
    if not farm.packages and tree is None:
        return
    farm.site.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(import_origin_hook.__file__), farm.site / _HOOK_FILE)
    watch = {
        import_origin_hook.PACKAGES_KEY: list(farm.packages),
        import_origin_hook.NOTES_KEY: str(import_notes(farm)),
        **({} if tree is None else _watched(tree)),
    }
    (farm.site / import_origin_hook.WATCH_FILE).write_text(json.dumps(watch), encoding="utf-8")


def _watched(tree: TreeCopy) -> dict[str, Any]:
    """The checkout and the snapshot, the snapshot's files the copy links to, the copy, and the files the patch writes
    in it, each by both of its names."""
    snapshot = tree.snapshot
    roots = {str(alias) for root in (snapshot.origin, snapshot.path) for alias in path_aliases(root)}
    return {
        import_origin_hook.PATCHED_KEY: sorted(
            str(alias) for path in tree.upserted for alias in path_aliases(tree.path / path)
        ),
        import_origin_hook.FORBIDDEN_KEY: sorted(roots),
        import_origin_hook.EXEMPT_KEY: sorted(
            str(base / path) for base in path_aliases(snapshot.path) for path in snapshot.linked
        ),
        import_origin_hook.COPY_KEY: [str(alias) for alias in path_aliases(tree.path)],
    }


def clear_import_notes(farm: Farm | None) -> None:
    """Remove the notes left so far, so that only processes started after this are counted: the runner calls it just
    before the server starts, after its own processes (the check of the farm, the evaluator's installation) ran."""
    notes = None if farm is None else import_notes(farm)
    if notes is not None and notes.is_dir():
        shutil.rmtree(notes)


def read_import_notes(farm: Farm) -> list[ImportNote]:
    """The notes the server's processes left; an unreadable note counts as an import from an unknown place."""
    notes = []
    directory = import_notes(farm)
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
            notes.append(ImportNote(int(document["pid"]), str(document[PACKAGE_FIELD]), str(document[ORIGIN_FIELD])))
        except (OSError, ValueError, KeyError, TypeError):
            notes.append(ImportNote(0, path.stem.partition("-")[2], f"an unreadable note {path.name}"))
    return notes


def _shown(found: list[str]) -> str:
    more = f" and {len(found) - _SHOWN} more" if len(found) > _SHOWN else ""
    return "; ".join(found[:_SHOWN]) + more


def _misplaced(farm: Farm, notes: list[ImportNote]) -> str | None:
    wrong = [
        n for n in notes if n.package in farm.packages and not Path(n.origin).is_relative_to(farm.site / n.package)
    ]
    if not wrong:
        return None
    shown = _shown([f"process {n.pid} imported {n.package} from {n.origin}" for n in wrong])
    return f"{INERT_PATCH}: {shown}, not from the farm at {farm.site}, so the patch did not run there"


def _read_beside_copy(tree: TreeCopy | None, notes: list[ImportNote]) -> str | None:
    if tree is None:
        return None
    read = [f"process {n.pid} read {n.origin}" for n in notes if n.package == FORBIDDEN_READ]
    if not read:
        return None
    return (
        f"{INERT_PATCH}: {_shown(read)}, of the operator's checkout or of the session's snapshot of it, not of the "
        f"test's copy at {tree.path}, so what ran there is not the patch"
    )


def _unserved_model(tree: TreeCopy, files: Path) -> str | None:
    """A successful native round must have launched on the package the farm laid."""
    facts = framework_facts(tree.framework)
    assert facts.server_flags is not None
    flag = facts.server_flags.model
    expected = facts.served_model(str(tree.path))
    runs = grid_run_dirs(files)
    if not runs:
        return f"{INERT_PATCH}: no round recorded a launch on {expected}"
    for run in runs:
        try:
            launch = read_round_launch(run)
        except (OSError, ValueError) as exc:
            return f"{INERT_PATCH}: cannot read the launch in {run}: {exc}"
        models = [arg.values for arg in launch.args if arg.flag == flag] if launch else []
        if models != [(expected,)]:
            return f"{INERT_PATCH}: {run} recorded {flag} {models}, expected {expected}"
    return None


def _never_read(farm: Farm, notes: list[ImportNote], files: Path) -> str | None:
    tree = farm.tree
    if tree is None:
        return None
    if tree.is_model:
        return _unserved_model(tree, files)
    read = {n.package for n in notes}
    ran = "the patch never ran" if tree.patched else "the test did not measure the operator's checkout"
    if WATCHED not in read:
        return (
            f"{INERT_PATCH}: no process of the server loaded the watch the runner puts first on its PYTHONPATH "
            f"({farm.site}): the script sets its own PYTHONPATH or runs Python with -I, -E or -S, so whether it ran the "
            f"test's copy of the operator's checkout at {tree.path} cannot be told; keep the runner's PYTHONPATH in front"
        )
    if tree.upserted and PATCH_READ not in read:
        return (
            f"{INERT_PATCH}: no process of the server opened a file the patch writes ({_shown(list(tree.upserted))}) in "
            f"the test's copy of the operator's checkout at {tree.path} (they were imported from elsewhere, not imported "
            f"at all, or read by a process that is not Python), so {ran}"
        )
    if COPY_READ not in read:
        return (
            f"{INERT_PATCH}: no process of the server opened a file of the test's copy of the operator's checkout at "
            f"{tree.path} (the framework was imported from elsewhere, or the copy read only by a process that is not "
            f"Python), so {ran}"
        )
    return None


def _never_imported(farm: Farm, notes: list[ImportNote]) -> str | None:
    missing = [package for package in farm.packages if all(n.package != package for n in notes)]
    if not missing:
        return None
    return (
        f"{INERT_PATCH}: no process of the server noted importing {', '.join(missing)} from the farm at {farm.site}, so "
        "the patch to it never ran, or whether it ran cannot be told"
    )


def refine_imports(document: dict[str, Any], farm: Farm | None, files: Path) -> dict[str, Any]:
    """``document`` (the outcome the runner reports) as an ``inert_patch`` infrastructure failure when the patch did not
    run in the server, or as it was. A package no process imported, or a copy of the operator's checkout no process
    shows it ran (:func:`_never_read`), counts only for a test that otherwise ended well: a server that failed may have
    failed before it imported anything."""
    if farm is None or not (farm.packages or farm.tree):
        return document
    notes = read_import_notes(farm)
    reason = _misplaced(farm, notes) or _read_beside_copy(farm.watched_tree, notes)
    if reason is None and document["failure_class"] is None and document["returncode"] == 0:
        reason = _never_imported(farm, notes) or _never_read(farm, notes, files)
    return document if reason is None else failed_outcome(document, FailureClass.INFRA, reason)

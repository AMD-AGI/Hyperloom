# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Start-up hook of a test's server: every process notes where it imported each package the test rebuilt from.

A farm (``hyperloom.measure.farm``) puts the rebuilt packages first on the server's ``PYTHONPATH``, but a process can
still import the image's copy: a worker inherits its parent's ``sys.path``, and anything that put a directory holding the
image's package ahead of the farm in the parent (aiter puts its meta directory first) sends every worker to the image. The
patch is then inert in the processes that run the model, and the test measures the image.

The runner copies this file as ``sitecustomize.py`` into the farm's ``site`` directory, beside a ``WATCH_FILE`` naming the packages
and the directory the notes go to. In every Python process started with that ``PYTHONPATH``, the first time one of the
packages is executed the hook writes ``<pid>-<package>.json`` with the file it was loaded from. It changes nothing the
import does; what it cannot do it leaves undone, and it never stops a process from starting.

A test of the operator's own checkout runs a copy of it, which no import name tells apart from the checkout. The watch
file then also names the directories no file the test runs may come from (the checkout and the session's snapshot of
it), the snapshot's files the copy links to, the copy, and the files of the copy the test's patch writes, each by both
of its names: a process that changed into the copy opens its files by the path the copy resolves to. The hook notes
``<pid>-watched.json`` as it starts, ``<pid>-forbidden-read.json`` with the first other file below one of those
directories the process opens, ``<pid>-copy-read.json`` with the first file below the copy it opens, and
``<pid>-patch-read.json`` with the first file the patch writes it opens. Every source file Python executes is opened
through ``io.open_code``, which raises the ``open`` audit event as ``open`` does; a module whose cached byte code is
current is read from that instead, which the hook takes for its source file. A process that ran a file of the copy, or
a file of the patch, so left the note of it.

The file is standalone (standard library only) and runs in every Python process of the server, which need not have
Hyperloom installed: it names a path by both of its names (as named and as it resolves) itself.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

WATCH_FILE = "hyperloom-import-watch.json"
PACKAGES_KEY = "packages"
NOTES_KEY = "notes"
FORBIDDEN_KEY = "forbidden"
EXEMPT_KEY = "exempt"
COPY_KEY = "copy"
PATCHED_KEY = "patched"
#: What a note of a file opened below a forbidden directory names in place of a package.
FORBIDDEN_READ = "forbidden-read"
#: What a note of a file opened below the test's copy of the operator's checkout names in place of a package.
COPY_READ = "copy-read"
#: What a note of a file opened that the test's patch writes in the copy names in place of a package.
PATCH_READ = "patch-read"
#: What the note a process writes as it loads the watch of a copy names in place of a package.
WATCHED = "watched"
PACKAGE_FIELD = "package"
ORIGIN_FIELD = "origin"
_HERE = os.path.dirname(os.path.realpath(__file__))


def note_import(notes: str, package: str, origin: object) -> None:
    """Write the note of ``package`` for this process; one that exists or cannot be written is left as it is."""
    try:
        os.makedirs(notes, exist_ok=True)
        handle = open(os.path.join(notes, f"{os.getpid()}-{package}.json"), "x", encoding="utf-8")
    except OSError:
        return
    with handle:
        json.dump({"pid": os.getpid(), PACKAGE_FIELD: package, ORIGIN_FIELD: origin}, handle)


class OriginFinder:
    """Finds a watched package as the other finders do, and notes the file it is executed from."""

    def __init__(self, packages: frozenset[str], notes: str) -> None:
        self._packages = packages
        self._notes = notes

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self._packages:
            return None
        spec = next((found for found in self._others(fullname, path, target) if found is not None), None)
        execute = getattr(getattr(spec, "loader", None), "exec_module", None)
        if execute is None:
            return spec
        notes = self._notes

        def exec_module(module):
            note_import(notes, fullname, getattr(module, "__file__", None))
            execute(module)

        try:
            spec.loader.exec_module = exec_module
        except (AttributeError, TypeError):
            note_import(notes, fullname, spec.origin)
        return spec

    def _others(self, fullname, path, target):
        for finder in list(sys.meta_path):
            find = getattr(finder, "find_spec", None)
            if finder is not self and find is not None:
                yield find(fullname, path, target)


def watch_reads(
    notes: str, forbidden: list[str], exempt: frozenset[str], copy: list[str], patched: frozenset[str] = frozenset()
) -> None:
    """Note the first file this process opens below one of the ``forbidden`` directories, an ``exempt`` one aside, the
    first it opens below one of the names of the ``copy``, and the first of ``patched`` it opens, each by the path it
    names or the one that resolves to; cached byte code counts as its source file."""
    below_forbidden = tuple(os.path.join(root, "") for root in forbidden)
    below_copy = tuple(os.path.join(root, "") for root in copy)
    pending = {
        FORBIDDEN_READ: lambda path: path.startswith(below_forbidden) and path not in exempt,
        COPY_READ: lambda path: path.startswith(below_copy),
        **({PATCH_READ: patched.__contains__} if patched else {}),
    }

    def audit(event, args):
        if event != "open" or not pending or isinstance(args[0], int):
            return
        try:
            named = os.path.abspath(os.fsdecode(args[0]))
            paths = [source for path in dict.fromkeys((named, os.path.realpath(named))) for source in _sources(path)]
        except (TypeError, ValueError, OSError):
            return
        for note, matches in list(pending.items()):
            read = next((path for path in paths if matches(path)), None)
            if read is not None:
                del pending[note]
                note_import(notes, note, read)

    sys.addaudithook(audit)


def _sources(path: str) -> tuple[str, ...]:
    """``path``, and the source file it caches when it is byte code this interpreter wrote."""
    if not path.endswith(".pyc"):
        return (path,)
    try:
        return (path, importlib.util.source_from_cache(path))
    except (ValueError, NotImplementedError):
        return (path,)


def _chain() -> None:
    """Run the ``sitecustomize`` this file shadows: the first one on ``sys.path`` after the directory of this one."""
    folders = [os.path.realpath(entry) for entry in sys.path if entry]
    after = folders[folders.index(_HERE) + 1 :] if _HERE in folders else folders
    for folder in after:
        candidate = os.path.join(folder, "sitecustomize.py")
        if os.path.isfile(candidate):
            with open(candidate, "rb") as handle:
                code = compile(handle.read(), candidate, "exec")
            exec(code, {"__name__": "sitecustomize", "__file__": candidate})
            return


def _install() -> None:
    try:
        with open(os.path.join(_HERE, WATCH_FILE), encoding="utf-8") as handle:
            watch = json.load(handle)
        packages, notes = frozenset(watch[PACKAGES_KEY]), str(watch[NOTES_KEY])
        forbidden, exempt = list(watch.get(FORBIDDEN_KEY, ())), frozenset(watch.get(EXEMPT_KEY, ()))
        copy, patched = [str(root) for root in watch.get(COPY_KEY, ())], frozenset(watch.get(PATCHED_KEY, ()))
    except (OSError, ValueError, KeyError, TypeError):
        return
    if copy:
        watch_reads(notes, forbidden, exempt, copy, patched)
        note_import(notes, WATCHED, sys.executable)
    for package in packages & set(sys.modules):
        note_import(notes, package, getattr(sys.modules[package], "__file__", None))
    sys.meta_path.insert(0, OriginFinder(packages, notes))


if __name__ == "sitecustomize":
    _install()
    _chain()

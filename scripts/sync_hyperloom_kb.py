#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Replace ``src/hyperloom_kb`` with a commit of the standalone Hyperloom-KB repository, and pin it.

Hyperloom-KB is where the Experience KB package changes. This repository carries a verbatim copy, pinned in
``scripts/hyperloom_kb_upstream.toml`` by the source commit and a digest of the copied files, which
``scripts/tests/test_hyperloom_kb_pin.py`` checks. The pin's ``overlay`` names the files under ``src/hyperloom_kb``
this repository owns: a sync keeps them, and refuses a source commit that ships a file at one of their paths.

Usage, from this repository's checkout, with a Hyperloom-KB checkout whose ``origin/main`` is fetched:

    python scripts/sync_hyperloom_kb.py --source ../Hyperloom-KB [--ref origin/main]

It prints the Hyperloom-KB commits that touched the package since the previous pin, for the pull request.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

PACKAGE = "src/hyperloom_kb"
PIN = Path("scripts") / "hyperloom_kb_upstream.toml"
UPSTREAM_BRANCH = "origin/main"
_EXECUTABLE = 0o100

_PIN_TEMPLATE = """\
# Written by scripts/sync_hyperloom_kb.py: src/hyperloom_kb is a copy of this commit of the repository.
repository = "{repository}"
commit = "{commit}"
# SHA-256 of the copied files' "<mode> <blob> <path>" lines, sorted by path, the overlay left out.
listing = "{listing}"
# Files under src/hyperloom_kb this repository owns; a sync keeps them. The KernelForge schema stays here until it
# moves to the kernelforge package or into Hyperloom-KB.
overlay = [
{overlay}]
"""


class SyncError(Exception):
    """A sync that cannot proceed; nothing under ``src/hyperloom_kb`` has changed when it is raised before the copy."""


@dataclass(frozen=True)
class Pin:
    repository: str
    commit: str
    listing: str
    overlay: frozenset[str]


@dataclass(frozen=True)
class SyncResult:
    pin: Pin
    #: ``<short hash> <subject>`` of each source commit that touched the package since the previous pin, newest first.
    changes: tuple[str, ...]


def _git(cwd: Path, *args: str, stdin: bytes | None = None) -> bytes:
    completed = subprocess.run(["git", "-C", str(cwd), *args], input=stdin, capture_output=True)
    if completed.returncode != 0:
        raise SyncError(f"git {' '.join(args)} in {cwd}: {completed.stderr.decode(errors='replace').strip()}")
    return completed.stdout


def read_pin(root: Path) -> Pin:
    data = tomllib.loads((root / PIN).read_text(encoding="utf-8"))
    return Pin(data["repository"], data["commit"], data["listing"], frozenset(data["overlay"]))


def write_pin(root: Path, pin: Pin) -> None:
    overlay = "".join(f'  "{path}",\n' for path in sorted(pin.overlay))
    text = _PIN_TEMPLATE.format(repository=pin.repository, commit=pin.commit, listing=pin.listing, overlay=overlay)
    (root / PIN).write_text(text, encoding="utf-8")


def source_listing(source: Path, commit: str) -> dict[str, str]:
    """``path -> "<mode> <blob>"`` for every file under the package in ``commit`` of ``source``."""

    listing = {}
    for record in filter(None, _git(source, "ls-tree", "-r", "-z", commit, "--", PACKAGE).decode().split("\0")):
        meta, path = record.split("\t", 1)
        mode, _kind, blob = meta.split()
        listing[path] = f"{mode} {blob}"
    return listing


def tree_listing(root: Path) -> dict[str, str]:
    """The same listing for the package's files in ``root``'s working tree, untracked files that git does not ignore
    included, so an edit is caught before it is committed."""

    named = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", PACKAGE).decode()
    paths = [path for path in named.split("\0") if path and (root / path).is_file()]
    blobs = _git(root, "hash-object", "--stdin-paths", stdin="".join(f"{path}\n" for path in paths).encode())
    modes = ["100755" if (root / path).stat().st_mode & _EXECUTABLE else "100644" for path in paths]
    return {path: f"{mode} {blob}" for path, mode, blob in zip(paths, modes, blobs.decode().split())}


def digest(listing: dict[str, str], overlay: frozenset[str]) -> str:
    lines = (f"{meta} {path}\n" for path, meta in sorted(listing.items()) if path not in overlay)
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def _resolve(source: Path, ref: str) -> str:
    commit = _git(source, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()
    on_main = subprocess.run(["git", "-C", str(source), "merge-base", "--is-ancestor", commit, UPSTREAM_BRANCH])
    if on_main.returncode != 0:
        raise SyncError(
            f"{ref} ({commit[:12]}) is not on {UPSTREAM_BRANCH} of {source}: sync only a commit Hyperloom-KB merged, "
            f"after fetching {UPSTREAM_BRANCH}"
        )
    return commit


def _changes(source: Path, previous: str, commit: str) -> tuple[str, ...]:
    if not previous or previous == commit:
        return ()
    log = _git(source, "log", "--format=%h %s", f"{previous}..{commit}", "--", PACKAGE).decode()
    return tuple(line for line in log.splitlines() if line)


def _replace_package(root: Path, source: Path, commit: str, overlay: frozenset[str]) -> None:
    tracked = _git(root, "ls-files", "-z", "--", PACKAGE).decode().split("\0")
    for path in tracked:
        if path and path not in overlay:
            (root / path).unlink(missing_ok=True)
    archive = _git(source, "archive", "--format=tar", commit, "--", PACKAGE)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(root, filter="data")


def sync(root: Path, pin: Pin, source: Path, ref: str) -> SyncResult:
    """Make ``root``'s package the copy of ``ref`` in ``source``, keep the overlay, and write the new pin."""

    commit = _resolve(source, ref)
    wanted = source_listing(source, commit)
    shipped = sorted(pin.overlay & wanted.keys())
    if shipped:
        raise SyncError(f"Hyperloom-KB now ships {', '.join(shipped)}: drop it from the overlay in {PIN}, then sync")
    changes = _changes(source, pin.commit, commit)
    _replace_package(root, source, commit, pin.overlay)
    copied = tree_listing(root)
    differing = sorted(
        path for path in (copied.keys() | wanted.keys()) - pin.overlay if copied.get(path) != wanted.get(path)
    )
    if differing:
        raise SyncError(f"after the copy these files differ from {commit[:12]}: {', '.join(differing)}")
    synced = Pin(pin.repository, commit, digest(wanted, pin.overlay), pin.overlay)
    write_pin(root, synced)
    return SyncResult(synced, changes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replace src/hyperloom_kb with a Hyperloom-KB commit, and pin it.")
    parser.add_argument("--source", type=Path, required=True, help="A Hyperloom-KB checkout.")
    parser.add_argument("--ref", default=UPSTREAM_BRANCH, help=f"The commit to copy; it must be on {UPSTREAM_BRANCH}.")
    args = parser.parse_args(argv)
    try:
        root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").decode().strip())
        result = sync(root, read_pin(root), args.source.resolve(), args.ref)
    except SyncError as exc:
        print(f"sync_hyperloom_kb: {exc}", file=sys.stderr)
        return 1
    print(f"{PACKAGE} is now {result.pin.repository} {result.pin.commit}")
    if result.changes:
        print("Hyperloom-KB commits that touched it since the previous pin:")
        print("\n".join(f"  {line}" for line in result.changes))
    return 0


if __name__ == "__main__":
    sys.exit(main())

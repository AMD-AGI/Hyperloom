# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The runner cache: what the sealed runner installs from, and the one check of it that the builder and the runner share.

A measurement sandbox has no network. Its source and its Python wheels come from a cache directory on shared storage
that the sandbox mounts; :mod:`hyperloom.measure.runner.cache_build` fills it on a machine that has egress and the
start-up script (:mod:`hyperloom.measure.runner.bootstrap`) installs from it with no index. One commit's entry is::

    <cache>/<sha>/source.tar   the repository tree at that commit, the ``git archive`` the builder makes with fixed
                               settings and none of its own attributes (the commit decides the bytes), its runner
                               locks included
    <cache>/<sha>/source/      that archive unpacked; the builder reads it, the sandbox never does
    <cache>/<sha>/wheels/      one wheel per pin of the lock of the entry's Python (:func:`lock_file`)
    <cache>/<sha>/sdists/      the source distribution of each wheel the builder built from one, which the builder
                               builds again before it reuses the entry; the sandbox never reads it
    <cache>/<sha>/bootstrap.sh the start-up script (``BOOTSTRAP_SCRIPT``) of the builder that made the entry, mode 0755;
                               a template step runs it with ``sh``
    <cache>/<sha>/manifest     JSON, written last: the commit and its tree, the size and SHA-256 of ``source.tar``, the
                               digest of ``source``, the SHA-256 of ``bootstrap.sh`` and, for each wheel, its pin, file,
                               size and SHA-256, and the source distribution it was built from (see :class:`WheelEntry`)

The sandbox runs nothing from the cache itself (:func:`stage_entry`). It reads the manifest once; it reads
``source.tar`` once, hashing the bytes as it reads them, and unpacks those same bytes below its own scratch directory
only when they are the archive the manifest records; it reads the lock from that copy, copies every wheel the manifest
lists next to it, hashing each as it copies, and writes the requirements pip installs from the manifest it read. A file
of the cache that changes after that check never reaches the runner or pip, whoever can write the cache. An entry whose
manifest records no ``source.tar`` (an older builder made it) is refused.

A sandbox writes nothing in the cache, which it may mount read-only. Beside the entries, ``<cache>/tools/InferenceX.git``
is a bare repository the builder fills with the InferenceX commit of the staging it publishes
(:func:`hyperloom.measure.runner.tools.fill_inferencex_store`); :mod:`hyperloom.measure.runner.tools` fetches a test's
InferenceX commit from it, reading only, and otherwise from ``INFERENCEX_REPO`` or upstream into the test's own scratch.

The sandbox installs exactly the wheels the manifest lists, each pinned to the hash the manifest records
(:func:`requirements_text`). The check the builder and the sandbox share (:func:`_wheels_problems`) passes a manifest
only when it lists one wheel for each pin of the lock and nothing else, each a file the lock lists for its pin or
recorded as built from one: a manifest that lists a pin twice is refused, so every wheel installed is one the check
read. An entry without a manifest is an unfinished build, and nothing uses it. ``<cache>`` is the directory
``HYPERLOOM_RUNNER_CACHE`` names, on the builder's machine as well as inside the sandbox (the mount point may differ).

One lock per Python. A pin has wheels for the Python versions its release supports, so no one set of pins installs on
every interpreter a framework image ships (``numpy==2.2.6`` has no CPython 3.14 wheel, and the release that has one has
none for 3.10). A Python version with a lock of its own has it as ``runner-cpXY.lock`` in the suite's directory (``cp314``
for 3.14); every other version uses ``runner.lock`` there. The entry's lock is the one of the Python its manifest's
``target`` names, read from the entry's own source (the builder's ``source/``, the sandbox's checked copy of
``source.tar``), which the manifest pins, so the builder and the sandbox always pick the same file. The sandbox also
refuses an entry whose wheels are for another Python than its own interpreter.

Where a source keeps its packages is read from that source. A commit's tree keeps each package in ``src``, in
``examples/multi-run`` or in a directory one or two levels below ``hyperloom``, and the locks are in the suite's own
directory wherever that is (:func:`lock_file`); the paths above are those of a tree that keeps the suite in ``src``.
The directories the runner imports the app from are the ones the unpacked source keeps packages in
(:func:`source_packages`), so an entry is read by the layout of its own commit, whatever the layout of the commit that
reads it.

This module is the script's checker as well: the start-up script embeds this file's text and runs it with the sandbox's
own interpreter before it does anything else, so it uses nothing but the standard library and runs on every Python a
framework image has (3.10 to 3.14). That interpreter must have tarfile's extraction filters (Python 3.10.12, 3.11.4, 3.12
or newer): on an older one the check refuses every entry and says so (:func:`_filter_problems`).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

__all__ = [
    "BOOTSTRAP_NAME",
    "CACHE_ENV",
    "DEFAULT_CACHE_DIR",
    "EXAMPLE_DIR",
    "FRAME_DIR",
    "LOCAL_SOURCE_DIR",
    "LOCAL_WHEELS_DIR",
    "LOCK_FILE",
    "MANIFEST_NAME",
    "MANIFEST_PIN_ENV",
    "PACKAGES",
    "PACKAGES_DIR",
    "REQUIREMENTS_FILE",
    "SDISTS_DIR",
    "SOURCE_ARCHIVE",
    "SOURCE_DIR",
    "WHEELS_DIR",
    "CacheError",
    "FileDigest",
    "LockPin",
    "Manifest",
    "TreeDigest",
    "WheelEntry",
    "canonical_name",
    "check_cache",
    "check_entry",
    "file_sha256",
    "is_full_commit",
    "lock_file",
    "manifest_from_json",
    "manifest_to_json",
    "parse_lock",
    "requirement_line",
    "requirements_text",
    "source_packages",
    "stage_entry",
    "tree_digest",
]

#: The directory of the cache, on the builder's machine and in the sandbox.
CACHE_ENV = "HYPERLOOM_RUNNER_CACHE"
#: Where the sandbox expects the cache when the template does not set :data:`CACHE_ENV`.
DEFAULT_CACHE_DIR = "/runner-cache"
#: Optional: the SHA-256 of the manifest file the host got from the builder. When set, the runner accepts only that one.
MANIFEST_PIN_ENV = "HYPERLOOM_RUNNER_CACHE_MANIFEST_SHA256"
MANIFEST_NAME = "manifest"
#: The start-up script in an entry, which the manifest pins by its SHA-256.
BOOTSTRAP_NAME = "bootstrap.sh"
#: The hash-pinned requirements the sandbox installs from, written below its scratch directory.
REQUIREMENTS_FILE = "runner-wheels.lock"
SOURCE_ARCHIVE = "source.tar"
SOURCE_DIR = "source"
#: Below the sandbox's scratch directory: the source unpacked from the checked archive, and the checked wheels.
LOCAL_SOURCE_DIR = "hl-source"
LOCAL_WHEELS_DIR = "hl-wheels"
WHEELS_DIR = "wheels"
#: The source distributions of the wheels the builder built, below an entry; only the builder reads them.
SDISTS_DIR = "sdists"
#: The lock of every Python version that has none of its own, in a source tree that keeps the suite in ``src`` (see
#: :func:`lock_file`).
LOCK_FILE = "src/inference_suite/runner.lock"
_RUNNER_LOCK = "runner.lock"
_VERSION_LOCK = "runner-cp{digits}.lock"
#: The app's packages, and where a source tree keeps a package: in :data:`PACKAGES_DIR`, in :data:`EXAMPLE_DIR`, or
#: one or two directories below :data:`FRAME_DIR`. :data:`EXAMPLE_DIR` is asked by its name: no other directory of
#: ``examples`` holds packages. The rule of ``hyperloom_common.checkout``, which this file cannot import: it is run
#: alone. The start-up script follows the same rule for the source it unpacked, and takes the four from here.
PACKAGES = ("hyperloom", "hyperloom_common", "inference_suite")
PACKAGES_DIR = "src"
EXAMPLE_DIR = "examples/multi-run"
FRAME_DIR = "hyperloom"
_SUITE = "inference_suite"
#: The file that makes a directory a package.
_PACKAGE_FILE = "__init__.py"
_SCHEMA = 1
_UTF8 = "utf-8"
_SHOWN = 5
_CHUNK = 1 << 20
#: The Pythons whose tarfile has the ``data`` extraction filter that :func:`_unpack` needs.
_FILTER_PYTHONS = "3.10.12, 3.11.4, 3.12 or newer"
_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_PIN = re.compile(r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[^\s;\\]+)(?: \\)?")
_HASH = re.compile(r"\s+--hash=sha256:(?P<digest>[0-9a-f]{64})(?: \\)?")


class CacheError(Exception):
    """A cache, a manifest or a lock that cannot be read as what it must be; the message names what is wrong."""


@dataclass(frozen=True)
class LockPin:
    """One ``name==version`` entry of a hash lock: the canonical name and the SHA-256 of every file the lock allows."""

    name: str
    version: str
    hashes: frozenset[str]


@dataclass(frozen=True)
class TreeDigest:
    """What a directory tree holds: the count and bytes of its files and one hash over their paths and contents."""

    files: int
    size: int
    sha256: str


@dataclass(frozen=True)
class FileDigest:
    """The size and SHA-256 of one file's bytes."""

    size: int
    sha256: str


@dataclass(frozen=True)
class WheelEntry:
    """One wheel of the cache: the pin it satisfies and the file that does.

    A pin that the index serves only as a source distribution is built into a wheel by the builder; ``sdist_sha256`` is
    the hash of that source distribution, which the lock lists, ``sdist_file`` its file in ``<entry>/sdists``, and
    ``sha256`` is the built wheel's. The lock cannot tell a source distribution's hash from a wheel's, so the builder
    reuses an entry with such a wheel only when that file is there with that hash and building it again makes a wheel of
    the same content (:mod:`hyperloom.measure.runner.cache_build`). Both are empty for a wheel that was downloaded, whose
    own hash the lock lists.
    """

    name: str
    version: str
    file: str
    size: int
    sha256: str
    sdist_sha256: str = ""
    sdist_file: str = ""


@dataclass(frozen=True)
class Manifest:
    """What a finished build records. ``git_tree`` is the commit's tree object, ``target`` what the wheels are for,
    ``bootstrap_sha256`` the hash of the entry's ``bootstrap.sh`` (empty in a manifest written before entries had one)
    and ``source_archive`` the size and hash of its ``source.tar`` (``None`` in one written before entries had that)."""

    sha: str
    git_tree: str
    source: TreeDigest
    wheels: tuple[WheelEntry, ...]
    target: dict[str, Any]
    bootstrap_sha256: str = ""
    source_archive: FileDigest | None = None


def canonical_name(name: str) -> str:
    """The PEP 503 form of a distribution name, the one a lock's pins and the manifest compare by."""
    return re.sub(r"[-_.]+", "-", name).lower()


def is_full_commit(sha: str) -> bool:
    """Whether ``sha`` is a full lowercase commit hash (SHA-1 or SHA-256 object format)."""
    return _COMMIT.fullmatch(sha) is not None


def file_sha256(path: Path) -> str:
    """The SHA-256 of a file's bytes, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_hashed(path: Path, sink: BinaryIO) -> FileDigest:
    """Copy the file ``path`` into ``sink`` in chunks; the size and SHA-256 of the bytes copied, which are read once."""
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
            sink.write(chunk)
            size += len(chunk)
    return FileDigest(size, digest.hexdigest())


def _directories(parent: Path) -> list[Path]:
    """The directories in ``parent`` that may hold packages, by name. A directory that is a package itself is not
    one, and ``parent`` has none when it is a package or no directory: what is inside a package is never taken for a
    package of its own."""
    if (parent / _PACKAGE_FILE).is_file():
        return []
    try:
        return sorted(entry for entry in parent.iterdir() if entry.is_dir() and not (entry / _PACKAGE_FILE).is_file())
    except OSError:
        return []


def _package_dir(source: Path, name: str) -> Path | None:
    """The directory of the package ``name`` in the source tree ``source``: ``src/<name>``, else
    ``examples/multi-run/<name>``, else the first ``hyperloom/<directory>/<name>``, else the first
    ``hyperloom/<directory>/<directory>/<name>``; ``None`` when the tree has no such package. Only a directory with an
    ``__init__.py`` is a package, so the directory ``hyperloom`` at a tree's root is none."""
    below = _directories(source / FRAME_DIR)
    deeper = (directory for parent in below for directory in _directories(parent))
    for directory in (source / PACKAGES_DIR, source / EXAMPLE_DIR, *below, *deeper):
        if (directory / name / _PACKAGE_FILE).is_file():
            return directory / name
    return None


def source_packages(source: Path) -> list[str]:
    """The directories the source tree ``source`` keeps the app's packages in, as paths in the tree, in the order of
    the packages and each once: what a process puts on its import path to run that source. ``src`` for a tree in
    which none is found, as for one that keeps them all there."""
    found = (_package_dir(source, name) for name in PACKAGES)
    names = dict.fromkeys(package.parent.relative_to(source).as_posix() for package in found if package is not None)
    return list(names) or [PACKAGES_DIR]


def lock_file(source: Path, python_version: str | None) -> str:
    """The lock, as a path in the source tree ``source``, whose pins are the wheels of Python ``python_version``
    (``"3.14"``, as a wheel target records it): ``runner-cpXY.lock`` in the suite's directory when the tree has one for
    that version, ``runner.lock`` there otherwise and when no version is named. The suite's directory is where the
    tree keeps the package (:func:`_package_dir`), and ``src/inference_suite`` in a tree that has no such package, so
    for a tree that keeps the suite in ``src`` the second is :data:`LOCK_FILE`."""
    suite = _package_dir(source, _SUITE)
    where = f"{PACKAGES_DIR}/{_SUITE}" if suite is None else suite.relative_to(source).as_posix()
    digits = (python_version or "").replace(".", "")
    own = f"{where}/{_VERSION_LOCK.format(digits=digits)}"
    return own if digits.isdigit() and (source / own).is_file() else f"{where}/{_RUNNER_LOCK}"


def _python_problems(manifest: Manifest, python_version: str) -> list[str]:
    """Why the wheels of ``manifest`` are not for the interpreter ``python_version`` (empty when either is unnamed)."""
    wanted = manifest.target.get("python_version")
    if not python_version or not wanted or str(wanted).replace(".", "") == python_version.replace(".", ""):
        return []
    return [
        f"the cache entry's wheels are for Python {wanted}, but this interpreter is Python {python_version}: "
        "build the cache for this interpreter (HYPERLOOM_RUNNER_WHEEL_TARGET)"
    ]


def parse_lock(text: str, name: str = LOCK_FILE) -> list[LockPin]:
    """The pins of a ``pip-compile --generate-hashes`` file; ``name`` is what an error calls it.

    Raises:
        CacheError: For a line that is neither a pin, one of its hashes, a comment nor blank.
    """
    entries: list[tuple[str, str, set[str]]] = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        pin, digest = _PIN.fullmatch(line), _HASH.fullmatch(line)
        if pin:
            entries.append((canonical_name(pin["name"]), pin["version"], set()))
        elif digest and entries:
            entries[-1][2].add(digest["digest"])
        else:
            raise CacheError(f"{name} line {number} is not a pin or a hash")
    return [LockPin(name, version, frozenset(hashes)) for name, version, hashes in entries]


def _entries(directory: Path) -> Iterator[os.DirEntry[str]]:
    """Every file and symbolic link below ``directory``, each directory's entries in name order."""
    for entry in sorted(os.scandir(directory), key=lambda item: item.name):
        if entry.is_dir(follow_symlinks=False):
            yield from _entries(Path(entry.path))
        else:
            yield entry


def _row(root: Path, entry: os.DirEntry[str]) -> tuple[str, int]:
    """The line one entry adds to a tree's hash, and its size."""
    path = Path(entry.path)
    info = entry.stat(follow_symlinks=False)
    if entry.is_symlink():
        target = os.readlink(path)
        kind, content, size = "l", hashlib.sha256(target.encode()).hexdigest(), len(target)
    else:
        kind, content, size = "x" if info.st_mode & 0o111 else "f", file_sha256(path), info.st_size
    return f"{kind}\t{size}\t{content}\t{path.relative_to(root).as_posix()}\n", size


def tree_digest(root: Path) -> TreeDigest:
    """The count, bytes and one SHA-256 of every file and symbolic link below ``root``.

    The hash covers each entry's path, its size, whether it is a link or executable and its content (a link's target),
    so a file that is missing, added, changed or made executable changes it.
    """
    outer = hashlib.sha256()
    files = size = 0
    for entry in _entries(root):
        row, length = _row(root, entry)
        outer.update(row.encode())
        files, size = files + 1, size + length
    return TreeDigest(files, size, outer.hexdigest())


def manifest_to_json(manifest: Manifest) -> str:
    """The text of the manifest file."""
    return json.dumps({"schema": _SCHEMA, **asdict(manifest)}, indent=2, sort_keys=True) + "\n"


def manifest_from_json(text: str | bytes) -> Manifest:
    """Read the manifest file's content.

    Raises:
        CacheError: When it is not JSON, has another schema or lacks a field.
    """
    try:
        data = json.loads(text)
        if data["schema"] != _SCHEMA:
            raise CacheError(f"the manifest has schema {data['schema']!r}, this reader knows {_SCHEMA}")
        archive = data.get("source_archive")
        return Manifest(
            data["sha"],
            data["git_tree"],
            TreeDigest(**data["source"]),
            tuple(WheelEntry(**wheel) for wheel in data["wheels"]),
            dict(data["target"]),
            str(data.get("bootstrap_sha256", "")),
            None if archive is None else FileDigest(**archive),
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise CacheError(f"the manifest cannot be read: {type(exc).__name__}: {exc}") from exc


def _source_problems(source: Path, manifest: Manifest) -> list[str]:
    found = tree_digest(source)
    if found == manifest.source:
        return []
    return [
        f"the source in {source} is not what the manifest recorded: {found.files} files and {found.size} bytes, "
        f"the manifest has {manifest.source.files} and {manifest.source.size}"
    ]


def _wheel_problems(wheels: Path, wheel: WheelEntry, pin: LockPin, verify_hash: bool) -> list[str]:
    label = f"{pin.name}=={pin.version}"
    path = wheels / wheel.file
    if not path.is_file():
        return [f"missing wheel {wheel.file} for {label} in {wheels}"]
    if (wheel.sdist_sha256 or wheel.sha256) not in pin.hashes:
        return [f"{wheel.file} for {label} is not, or was not built from, a file the lock lists for it"]
    if path.stat().st_size != wheel.size:
        return [f"wheel {wheel.file} for {label} is {path.stat().st_size} bytes, the manifest says {wheel.size}"]
    if verify_hash and file_sha256(path) != wheel.sha256:
        return [f"wheel {wheel.file} for {label} does not match the hash in the manifest"]
    return []


def _wheels_problems(wheels: Path, manifest: Manifest, pins: list[LockPin], verify_hash: bool) -> list[str]:
    """Why the manifest's wheels are not one per pin of the lock, each a file the lock lists for that pin
    (:func:`_wheel_problems`). The sandbox stages and pip installs every entry the manifest lists, so a pin listed twice
    is refused like a pin with no entry and an entry of no pin: only then is every entry one this check read."""
    counted = Counter((wheel.name, wheel.version) for wheel in manifest.wheels)
    problems = [
        f"the manifest lists {name}=={version} {count} times, and a pin has one wheel"
        for (name, version), count in counted.items()
        if count > 1
    ]
    listed = {(wheel.name, wheel.version): wheel for wheel in manifest.wheels}
    for pin in pins:
        wheel = listed.pop((pin.name, pin.version), None)
        if wheel is None:
            problems.append(f"no wheel for {pin.name}=={pin.version} in the manifest")
        else:
            problems += _wheel_problems(wheels, wheel, pin, verify_hash)
    return problems + [f"the manifest lists {name}=={version}, which the lock does not pin" for name, version in listed]


def _bootstrap_problems(entry: Path, manifest: Manifest) -> list[str]:
    script = entry / BOOTSTRAP_NAME
    if not manifest.bootstrap_sha256:
        return []
    if not script.is_file() or file_sha256(script) != manifest.bootstrap_sha256:
        return [f"{script} is missing or does not match the hash in the manifest"]
    return []


def _older_builder(entry: Path) -> str:
    return (
        f"the manifest of {entry} records no {SOURCE_ARCHIVE}: an older Hyperloom built this entry, and the runner now "
        f"runs only from a checked archive; build the commit again with this Hyperloom, into a {CACHE_ENV} directory of "
        "its own"
    )


def _archive_problems(entry: Path, manifest: Manifest, verify_hash: bool) -> list[str]:
    archive, recorded = entry / SOURCE_ARCHIVE, manifest.source_archive
    if recorded is None:
        return [_older_builder(entry)]
    if not archive.is_file() or archive.stat().st_size != recorded.size:
        return [f"{archive} is missing or is not the size the manifest records"]
    if verify_hash and file_sha256(archive) != recorded.sha256:
        return [f"{archive} does not match the hash in the manifest"]
    return []


def _entry_pins(source: Path, manifest: Manifest) -> list[LockPin]:
    """The pins of the entry's lock, the one of the manifest's Python (:func:`lock_file`), in the source tree ``source``.

    Raises:
        CacheError: When the tree has no such lock, or it is not a lock.
    """
    name = lock_file(source, manifest.target.get("python_version"))
    if not (source / name).is_file():
        raise CacheError(f"the source in {source} has no {name}")
    return parse_lock((source / name).read_text(encoding=_UTF8), name)


def _entry_problems(entry: Path, manifest: Manifest, verify_hash: bool, python_version: str) -> list[str]:
    source, wheels = entry / SOURCE_DIR, entry / WHEELS_DIR
    if not source.is_dir() or not wheels.is_dir():
        return [f"the cache entry {entry} lacks its {SOURCE_DIR} or {WHEELS_DIR} directory"]
    wrong_python = _python_problems(manifest, python_version)
    if wrong_python:
        return wrong_python
    pins = _entry_pins(source, manifest)
    problems = _archive_problems(entry, manifest, verify_hash) + _source_problems(source, manifest)
    problems += _wheels_problems(wheels, manifest, pins, verify_hash)
    return problems + (_bootstrap_problems(entry, manifest) if verify_hash else [])


def check_entry(
    entry: Path, sha: str, manifest_pin: str = "", verify_hash: bool = False, python_version: str = ""
) -> list[str]:
    """Every reason the cache entry directory ``entry`` is not a whole build of ``sha``, as it lies in the cache; empty
    when it is. This is the builder's check; the sandbox's is :func:`stage_entry`.

    Every wheel the lock pins must be there with its recorded size and listed once (:func:`_wheels_problems`),
    ``source.tar`` must be there with its recorded size, the source must be the tree the manifest recorded and the lock
    (the one of the manifest's Python, :func:`lock_file`) the one the wheels were chosen from. With ``python_version``
    (``"3.14"``, the interpreter that is to install them), wheels the manifest records for another Python are refused.
    The content of the wheels and of ``source.tar`` is not read unless ``verify_hash``, and ``bootstrap.sh`` is read
    only then: the script that runs the sandbox's check cannot vouch for itself (see
    :mod:`hyperloom.measure.runner.bootstrap`).
    """
    problems, manifest = _pinned_manifest(entry, sha, manifest_pin)
    if manifest is None:
        return problems
    try:
        return _entry_problems(entry, manifest, verify_hash, python_version)
    except (CacheError, ValueError) as exc:
        return [str(exc)]


def _pinned_manifest(entry: Path, sha: str, manifest_pin: str) -> tuple[list[str], Manifest | None]:
    """The entry's manifest, read once, when it is there, is the one ``manifest_pin`` names (if it names one) and is of
    commit ``sha``; otherwise the reasons it is not, and ``None``. What a caller checks and uses is this object, never
    the file as it is later."""
    manifest_file = entry / MANIFEST_NAME
    if not manifest_file.is_file():
        return [f"the cache entry {entry} has no {MANIFEST_NAME}: an unfinished build"], None
    raw = manifest_file.read_bytes()
    if manifest_pin and hashlib.sha256(raw).hexdigest() != manifest_pin:
        return [f"the manifest of {entry} is not the one pinned by {MANIFEST_PIN_ENV}"], None
    try:
        manifest = manifest_from_json(raw)
    except CacheError as exc:
        return [str(exc)], None
    if manifest.sha != sha:
        return [f"the manifest of {entry} is for commit {manifest.sha}, not {sha}"], None
    return [], manifest


def requirement_line(name: str, version: str, digests: Iterable[str]) -> str:
    """One pin of a requirements file that checks hashes: ``name==version`` and a ``--hash`` for each of ``digests``."""
    return f"{name}=={version}" + "".join(f" \\\n    --hash=sha256:{digest}" for digest in digests) + "\n"


def requirements_text(manifest: Manifest) -> str:
    """The requirements file the sandbox installs from: each listed wheel pinned to the hash the manifest records."""
    return "".join(requirement_line(wheel.name, wheel.version, [wheel.sha256]) for wheel in manifest.wheels)


def _entry_dir_problems(root: Path, sha: str) -> list[str]:
    if not is_full_commit(sha):
        return [f"the source commit {sha!r} is not a full lowercase commit hash"]
    if not root.is_dir():
        return [f"the runner cache {root} does not exist: {CACHE_ENV} names the directory the template mounts"]
    if not (root / sha).is_dir():
        return [f"the runner cache {root} has no entry for commit {sha}"]
    return []


def check_cache(root: Path, sha: str, manifest_pin: str = "", python_version: str = "") -> list[str]:
    """Every reason the cache below ``root`` has no whole entry of the commit ``sha``, for the interpreter
    ``python_version`` when it is named; empty when it has (:func:`check_entry`)."""
    return _entry_dir_problems(root, sha) or check_entry(root / sha, sha, manifest_pin, python_version=python_version)


def _filter_problems() -> list[str]:
    """Why this interpreter cannot unpack ``source.tar`` safely: its tarfile has no ``data`` filter (Python before
    3.10.12, 3.11.4 or 3.12), where ``extractall(filter=...)`` would fail with a ``TypeError``; empty when it has one."""
    if hasattr(tarfile, "data_filter"):
        return []
    version = ".".join(map(str, sys.version_info[:3]))
    return [
        f"this Python is {version}, whose tarfile has no data filter, and {SOURCE_ARCHIVE} is unpacked only with it: "
        f"the runner needs Python {_FILTER_PYTHONS} (HYPERLOOM_BASE_PYTHON)"
    ]


def _unpack(archive: io.BytesIO, destination: Path) -> None:
    """Unpack the archive's bytes into the new directory ``destination`` with tarfile's ``data`` filter, which refuses a
    member or a link that would land outside it and strips the leading ``/`` of an absolute member name (the filter is
    in Python 3.10.12, 3.11.4, 3.12 and newer; :func:`_staged_source` refuses before this on an older one)."""
    destination.mkdir(parents=True)
    archive.seek(0)
    with tarfile.open(fileobj=archive, mode="r:") as tar:
        tar.extractall(destination, filter="data")


def _staged_source(entry: Path, manifest: Manifest, destination: Path) -> list[str]:
    """Unpack the entry's ``source.tar`` into ``destination`` when its bytes, read once, are the archive the manifest
    records; the reasons they are not."""
    archive, recorded = entry / SOURCE_ARCHIVE, manifest.source_archive
    if recorded is None:
        return [_older_builder(entry)]
    if not archive.is_file():
        return [f"the cache entry {entry} has no {SOURCE_ARCHIVE}"]
    unsafe = _filter_problems()
    if unsafe:
        return unsafe
    copy = io.BytesIO()
    found = _copy_hashed(archive, copy)
    if found != recorded:
        return [
            f"{archive} is not the archive the manifest records: {found.size} bytes with SHA-256 {found.sha256}, "
            f"the manifest has {recorded.size} bytes with {recorded.sha256}"
        ]
    _unpack(copy, destination)
    return []


def _staged_wheels(wheels: Path, manifest: Manifest, destination: Path) -> list[str]:
    """Copy every wheel the manifest lists from ``wheels`` into ``destination``, each hashed as it is copied; the ones
    whose bytes are not what the manifest records."""
    destination.mkdir(parents=True)
    problems: list[str] = []
    for wheel in manifest.wheels:
        with (destination / Path(wheel.file).name).open("wb") as sink:
            found = _copy_hashed(wheels / wheel.file, sink)
        if found != FileDigest(wheel.size, wheel.sha256):
            problems.append(
                f"wheel {wheel.file} for {wheel.name}=={wheel.version} does not match the hash in the manifest"
            )
    return problems


def _stage(entry: Path, manifest: Manifest, scratch: Path, python_version: str) -> list[str]:
    wheels, source = entry / WHEELS_DIR, scratch / LOCAL_SOURCE_DIR
    if not wheels.is_dir():
        return [f"the cache entry {entry} lacks its {WHEELS_DIR} directory"]
    problems = _python_problems(manifest, python_version) or _staged_source(entry, manifest, source)
    if problems:
        return problems
    pins = _entry_pins(source, manifest)
    problems = _wheels_problems(wheels, manifest, pins, verify_hash=False)
    problems = problems or _staged_wheels(wheels, manifest, scratch / LOCAL_WHEELS_DIR)
    if not problems:
        (scratch / REQUIREMENTS_FILE).write_text(requirements_text(manifest), encoding=_UTF8)
    return problems


def _remove(paths: Iterable[Path]) -> None:
    for path in paths:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def stage_entry(root: Path, sha: str, scratch: Path, manifest_pin: str = "", python_version: str = "") -> list[str]:
    """Check the cache entry of ``sha`` below ``root`` on the sandbox's own disk, and stage what the runner runs from it
    below ``scratch``; every reason it cannot, empty when it did.

    The manifest is read once (:func:`_pinned_manifest`) and its wheels must be for ``python_version`` when it is named
    (the interpreter that is to install them); ``source.tar`` is read once and unpacked into
    :data:`LOCAL_SOURCE_DIR` only when those bytes are the archive the manifest records; the lock is read from that copy;
    every wheel the manifest lists is copied into :data:`LOCAL_WHEELS_DIR`, hashed as it is copied; and
    :data:`REQUIREMENTS_FILE` pins those wheels to the hashes of the manifest that was read. Nothing of the cache is read
    after that, so what the runner imports and pip installs is what was checked. When anything is wrong, none of the
    three is left below ``scratch``.
    """
    made = [scratch / LOCAL_SOURCE_DIR, scratch / LOCAL_WHEELS_DIR, scratch / REQUIREMENTS_FILE]
    _remove(made)
    staged = False
    try:
        problems = _entry_dir_problems(root, sha)
        if not problems:
            problems, manifest = _pinned_manifest(root / sha, sha, manifest_pin)
            if manifest is not None:
                problems = _stage(root / sha, manifest, scratch, python_version)
        staged = not problems
        return problems
    except (CacheError, ValueError, tarfile.TarError) as exc:
        return [str(exc)]
    finally:
        if not staged:
            _remove(made)


def _checked(root: str, sha: str, scratch: str) -> list[str]:
    """What is wrong with the cache: the sandbox's check, which also stages what the runner runs (:func:`stage_entry`),
    when ``scratch`` is given, else the check of the entry as it lies in the cache (:func:`check_cache`)."""
    pin, running = os.environ.get(MANIFEST_PIN_ENV, ""), f"{sys.version_info[0]}.{sys.version_info[1]}"
    if scratch:
        return stage_entry(Path(root), sha, Path(scratch), pin, running)
    return check_cache(Path(root), sha, pin, running)


def main(argv: Sequence[str]) -> int:
    """``python - <cache> <sha> [<scratch>]``: print what is wrong with the cache (at most a few lines) and exit 1; when
    nothing is, stage what the runner runs below ``scratch`` if it is given (:func:`stage_entry`) and exit 0."""
    root, sha, *scratch = argv
    try:
        problems = _checked(root, sha, "".join(scratch))
    except OSError as exc:
        problems = [f"the runner cache could not be read: {exc}"]
    for problem in problems[:_SHOWN]:
        print(problem)
    if len(problems) > _SHOWN:
        print(f"... and {len(problems) - _SHOWN} more")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

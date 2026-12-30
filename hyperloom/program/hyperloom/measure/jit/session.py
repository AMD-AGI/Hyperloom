# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One test's use of the shared compiled-code cache.

Before the server starts, :meth:`JitCacheSession.seed` copies the verified snapshot of each kind into a directory of the
test's own and :meth:`~JitCacheSession.environment` names those directories for the server; no two tests ever share a
writable cache directory. After a successful test, :meth:`~JitCacheSession.collect` stages what the compilers added: the
files the kind admits that the snapshot did not have, as content-addressed blobs and a list of the whole snapshot they
extend. A file the test changed under a name the snapshot already holds, judged by its content and not by its time, is not
contributed (a stored name never changes), and a symlink is not followed or taken (the test's own directory holds links to
the image's prebuilt modules). A compiler's index of the files it made names the directory it was written in, so it is
staged without that directory and given the test's own at seed time (:mod:`hyperloom.measure.jit.locations`).

A test that carries patched files a kind's key does not cover reads the key of its own patch tree first and the shared key
after it, and adds what it compiled under its own (``KindPlan.extended``): code in its server could have written any file
there, and only a test carrying the same files reads that key.

The session never fails a test: whatever goes wrong with the cache is a note (:mod:`hyperloom.measure.jit.notes`) and a
state in the report, and the test builds what it lacks itself. The staged contribution is published by the host after it
has verified the signed result (:meth:`hyperloom.measure.jit.store.DirJitStore.publish`), never by the code that runs next
to the server.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hyperloom.measure import fsafe
from hyperloom.measure.jit.builds import BuildLog
from hyperloom.measure.jit.locations import NotPortable, portable, read_located
from hyperloom.measure.jit.notes import LISTED, SessionNotes, listed
from hyperloom.measure.jit.store import (
    BLOBS_DIR,
    MANIFEST_NAME,
    MAX_SNAPSHOT_BYTES,
    DirJitStore,
    JitStoreError,
    Snapshot,
    StoredFile,
)
from hyperloom.measure.jit_kinds import DISABLED, HIT, MISS, VERIFY_FAILED, CacheKind
from hyperloom.measure.manifest import JitContribution, JitKindFacts

__all__ = [
    "GivenModules",
    "JitCacheReport",
    "JitCacheSession",
    "KindPlan",
    "files_below",
    "link_prebuilt",
    "link_prebuilt_admitted",
]

_TMP = ".tmp-"
_MODE = 0o600
_DIR_MODE = 0o700
_PREBUILT_SUFFIX = ".so"
_CHANGED = "changed by the test; the stored bytes stay"
_NOT_PORTABLE = "not contributed: they name files the cache does not hold"


@dataclass(frozen=True)
class GivenModules:
    """aiter modules a CPU build made for this test before it started: their ``names`` and ``lay``,
    which copies their files, each proven against the signed build, into a directory."""

    names: frozenset[str]
    lay: Callable[[Path], None]


@dataclass(frozen=True)
class KindPlan:
    """A kind this test uses and the key it is stored under; ``prebuilt`` is a directory of compiled modules the image
    ships, which the test's own directory links to so the redirected cache does not hide them.

    ``read_only`` is the reason a test may be given the cache and not add to it: it runs code the key does not cover, and
    code in the server can write any file into the directory the compiler uses, which no test sharing the key may load.

    ``touched`` are the modules a patch to aiter's sources, a tuned table they are generated from, or a build variable
    their config entry reads makes stale: the test's directory does not link the image's copy of them, so the server
    builds each when it first calls it, unless ``given`` (a CPU build of them) puts it there first.

    ``extended`` is the key of this test's own patch tree, for a test whose patched files ``key`` does not cover: it is
    read before ``key``, and what the test adds goes under it, where only a test carrying the same files finds it
    (:func:`~hyperloom.measure.jit.key.extended_key`)."""

    kind: CacheKind
    key: str
    prebuilt: Path | None = None
    read_only: str | None = None
    touched: frozenset[str] = frozenset()
    given: GivenModules | None = None
    extended: str | None = None

    @property
    def keys(self) -> tuple[str, ...]:
        """The keys this test reads, in the order it tries them."""
        return (self.key,) if self.extended is None else (self.extended, self.key)


@dataclass(frozen=True)
class JitCacheReport:
    """What the test did with the cache: for each kind its state, what aiter built while the server ran and the seconds
    spent compiling before it was ready (aiter's builds and the monokernel plugin's FlyDSL build)."""

    kinds: tuple[JitKindFacts, ...]
    builds_seen: int
    compile_seconds: float
    notes: tuple[str, ...] = ()

    def document(self) -> dict[str, object]:
        return {
            "kinds": [kind.to_document() for kind in self.kinds],
            "builds_seen": self.builds_seen,
            "jit_compile_sec": self.compile_seconds,
        }


@dataclass
class _Seeded:
    """A kind as the test uses it: the directory its compiler's products are in, and what seeding gave it."""

    plan: KindPlan
    content: Path
    state: str = MISS
    #: The key of the snapshot the test was given, ``None`` when it was given none.
    found: str | None = None
    snapshot: Snapshot | None = None
    seed_bytes: int = 0
    contribution: JitContribution | None = None
    given: frozenset[str] = frozenset()

    @property
    def files(self) -> Mapping[str, StoredFile]:
        return {} if self.snapshot is None else self.snapshot.files

    def stored_chunks(self, source: int, relative: str) -> Iterator[bytes]:
        """The bytes of the open file ``relative`` as the cache stores them: as they are, or, for a compiler's index
        of its files, without the directory it names."""
        kind = self.plan.kind
        if not kind.locates(relative):
            return fsafe.stream(source)
        return iter((portable(read_located(source), self.content, kind, relative),))


class JitCacheSession:
    """The cache as one test uses it: a private directory per kind, seeded before and harvested after."""

    def __init__(
        self,
        store: DirJitStore,
        plans: Sequence[KindPlan],
        *,
        private_root: Path,
        staging: Path,
        disabled: Mapping[str, str] | None = None,
    ) -> None:
        self._store = store
        self._private = Path(private_root)
        self._staging = Path(staging)
        self._kinds = [_Seeded(plan, self._private / plan.kind.name / plan.kind.content) for plan in plans]
        self._disabled = dict(disabled or {})
        self._notes = SessionNotes()
        for name, why in sorted(self._disabled.items()):
            self._notes.fact(f"jit cache: {name} is not used: {why}")
        for plan in plans:
            if plan.read_only is not None:
                self._notes.problem(f"jit cache: {plan.kind.name} is read only in this test: {plan.read_only}")
            if plan.touched:
                self._notes.fact(
                    f"jit cache: {plan.kind.name}: the patch, the tuned tables or the build variables touch "
                    f"{len(plan.touched)} aiter modules, built when first called ({listed(sorted(plan.touched))})"
                )
        extended = [plan.kind.name for plan in plans if plan.extended is not None]
        if extended:
            self._notes.fact(
                f"jit cache: {', '.join(extended)} add to keys of this patch tree's own: the test carries patched code "
                "that their shared keys do not cover"
            )

    @property
    def touched(self) -> frozenset[str]:
        """The aiter modules this test's patch makes stale, which the server builds itself."""
        return frozenset().union(*(seeded.plan.touched for seeded in self._kinds))

    @property
    def built_by_server(self) -> frozenset[str]:
        """The touched modules no CPU build gives the test: its server builds each when it first calls it."""
        given = [seeded.plan.given.names for seeded in self._kinds if seeded.plan.given is not None]
        return self.touched - frozenset().union(*given)

    def environment(self) -> dict[str, str]:
        """The variables that point each compiler at this test's own directory for its kind."""
        return {seeded.plan.kind.env_var: str(self._private / seeded.plan.kind.name) for seeded in self._kinds}

    # -- before the server starts ------------------------------------------------------------------------------------

    def seed(self) -> None:
        """Copy the verified snapshot of every kind into the test's directories; a snapshot that fails is dropped."""
        shutil.rmtree(self._private, ignore_errors=True)
        for seeded in self._kinds:
            plan = seeded.plan
            os.makedirs(seeded.content, mode=_DIR_MODE, exist_ok=True)
            self._seed_kind(seeded)
            if plan.given is not None:
                self._seed_given(seeded, plan.given)
            if plan.prebuilt is not None and plan.kind.nested_prebuilt:
                link_prebuilt_admitted(plan.prebuilt, seeded.content, plan.kind)
            elif plan.prebuilt is not None:
                link_prebuilt(plan.prebuilt, seeded.content, plan.touched)

    def _seed_kind(self, seeded: _Seeded) -> None:
        """Copy the snapshot of the first of the kind's keys that has one that verifies."""
        kind, problems = seeded.plan.kind, 0
        for key in seeded.plan.keys:
            try:
                fetched = self._store.fetch(kind, key, seeded.content)
            except (JitStoreError, OSError) as exc:
                shutil.rmtree(seeded.content, ignore_errors=True)
                os.makedirs(seeded.content, mode=_DIR_MODE, exist_ok=True)
                seeded.state = VERIFY_FAILED
                self._notes.problem(f"jit cache: {kind.name} could not be read ({type(exc).__name__}); it builds cold")
                return
            for problem in fetched.problems[:LISTED]:
                self._notes.problem(f"jit cache: {problem}; ignored")
            if len(fetched.problems) > LISTED:
                self._notes.problem(
                    f"jit cache: {kind.name}: {len(fetched.problems) - LISTED} more snapshots were ignored"
                )
            problems += len(fetched.problems)
            if fetched.snapshot is not None:
                seeded.state, seeded.found = HIT, key
                seeded.snapshot, seeded.seed_bytes = fetched.snapshot, fetched.bytes
                return
        seeded.state = VERIFY_FAILED if problems else MISS

    def _seed_given(self, seeded: _Seeded, given: GivenModules) -> None:
        """Put each module the CPU build made, that the snapshot did not give already, into the kind's directory."""
        kind = seeded.plan.kind.name
        landing = self._private / f".given-{kind}"
        try:
            given.lay(landing)
            for name in sorted(given.names):
                target = seeded.content / f"{name}{_PREBUILT_SUFFIX}"
                if not os.path.lexists(target):
                    os.replace(landing / target.name, target)
        except (OSError, ValueError) as exc:
            self._notes.problem(
                f"jit cache: {kind}: the modules of their CPU build could not be laid "
                f"({type(exc).__name__}); the server builds them"
            )
            return
        finally:
            shutil.rmtree(landing, ignore_errors=True)
        seeded.given = given.names
        self._notes.fact(
            f"jit cache: {kind}: {len(given.names)} touched aiter modules come from their CPU build "
            f"({listed(sorted(given.names))})"
        )

    # -- after a successful test ------------------------------------------------------------------------------------

    def collect(self) -> None:
        """Stage what the compilers added in each kind's directory; call it once the server has stopped."""
        for seeded in self._kinds:
            if seeded.plan.read_only is not None:
                continue
            kind = seeded.plan.kind.name
            try:
                seeded.contribution = self._stage(seeded, self._staging / kind)
            except (JitStoreError, OSError, fsafe.UnsafeEntry, fsafe.MissingEntry) as exc:
                self._notes.problem(f"jit cache: {kind} was not contributed ({type(exc).__name__}: {exc})")
                shutil.rmtree(self._staging / kind, ignore_errors=True)

    def _stage(self, seeded: _Seeded, directory: Path) -> JitContribution | None:
        """Stage the kind's new files in ``directory`` with the list of the whole snapshot they extend; ``None``, and
        nothing staged, when there are none or the snapshot would be over the size one may have."""
        kind = seeded.plan.kind.name
        new = self._stage_new_files(seeded, directory) if seeded.content.is_dir() else {}
        if not new:
            shutil.rmtree(directory, ignore_errors=True)
            return None
        parent = None if seeded.snapshot is None else seeded.snapshot.sha256()
        snapshot = Snapshot(kind, seeded.plan.extended or seeded.plan.key, parent, {**seeded.files, **new})
        if snapshot.total_bytes > MAX_SNAPSHOT_BYTES:
            shutil.rmtree(directory, ignore_errors=True)
            self._notes.fact(f"jit cache: {kind} is over the size a snapshot may have; not contributed")
            return None
        with open(directory / MANIFEST_NAME, "xb") as out:
            out.write(snapshot.to_bytes())
        return JitContribution(snapshot.sha256(), len(new), sum(entry.size for entry in new.values()))

    def _stage_new_files(self, seeded: _Seeded, directory: Path) -> dict[str, StoredFile]:
        """Stage, as blobs below ``directory``, the regular files the kind admits that the snapshot did not have
        (symlinks left out), in a stable order; one the test changed, or that cannot be stored, is tallied."""
        kind, content = seeded.plan.kind, seeded.content
        new: dict[str, StoredFile] = {}
        shutil.rmtree(directory, ignore_errors=True)
        os.makedirs(directory / BLOBS_DIR, mode=_DIR_MODE)
        root_fd = fsafe.open_root(content)
        try:
            for relative in files_below(content):
                path = content / relative
                if not kind.admits(relative) or path.is_symlink() or not path.is_file():
                    continue
                stored = seeded.files.get(relative)
                if stored is not None:
                    if _differs(root_fd, relative, stored, seeded):
                        self._notes.tally(kind.name, _CHANGED, relative)
                    continue
                try:
                    new[relative] = _stage_file(root_fd, relative, directory / BLOBS_DIR, seeded)
                except NotPortable:
                    self._notes.tally(kind.name, _NOT_PORTABLE, relative)
        finally:
            os.close(root_fd)
        return new

    def gave(self, module: str) -> bool:
        """Whether the cache gave this test the compiled ``module``: built under this test's key, which covers the tuned
        tables the module is generated from."""
        return any(f"{module}{_PREBUILT_SUFFIX}" in seeded.files or module in seeded.given for seeded in self._kinds)

    def stale_modules(self, built: BuildLog) -> list[str]:
        """The touched modules the test ran from a stale copy; call it once the server has stopped.

        A touched module has no copy of the image's in the directory, so one the server called is there as a file it built
        (the log names it), one the cache gave (the snapshot names it) or one its CPU build made (``given``). A module
        that is there as anything else, or that
        is there when the log of what was built is not, ran as the image built it, or cannot be told from that: either way
        its numbers are not the patch's. A module the server never called is not there, and nothing of it was measured.
        """
        stale: list[str] = []
        for seeded in self._kinds:
            for name in sorted(seeded.plan.touched):
                path = seeded.content / f"{name}{_PREBUILT_SUFFIX}"
                if not os.path.lexists(path):
                    continue
                fresh = not path.is_symlink() and (
                    name in built.started or path.name in seeded.files or name in seeded.given
                )
                if not fresh:
                    stale.append(name)
        return stale

    # -- the report --------------------------------------------------------------------------------------------------

    def report(self, built: BuildLog) -> JitCacheReport:
        """The states, the contributions and what the server's logs say was built (``built``)."""
        kinds = [
            JitKindFacts(
                seeded.plan.kind.name,
                seeded.found or seeded.plan.key,
                seeded.state,
                len(seeded.files),
                seeded.seed_bytes,
                None if seeded.snapshot is None else seeded.snapshot.sha256(),
                seeded.contribution,
            )
            for seeded in self._kinds
        ]
        kinds += [JitKindFacts(name, None, DISABLED) for name in sorted(self._disabled)]
        return JitCacheReport(tuple(kinds), built.builds_seen, round(built.compile_seconds, 3), self._notes.lines())


def link_prebuilt(prebuilt: Path, content: Path, skip: frozenset[str]) -> None:
    """Link each compiled module the image ships into ``content`` unless the cache already gave one of that name, or the
    module is one in ``skip`` (stale: the patch changed what it is built from)."""
    try:
        names = sorted(
            path.name
            for path in Path(prebuilt).iterdir()
            if path.name.endswith(_PREBUILT_SUFFIX) and path.name[: -len(_PREBUILT_SUFFIX)] not in skip
        )
    except OSError:
        return
    for name in names:
        source = Path(os.path.realpath(Path(prebuilt) / name))
        if source.is_file() and not (content / name).exists():
            os.symlink(source, content / name)


def link_prebuilt_admitted(prebuilt: Path, content: Path, kind: CacheKind) -> None:
    """Link each file below ``prebuilt`` that ``kind`` admits into the same place below ``content``, unless the cache
    already gave one there. The directories on the way are made, not linked: a compiler that adds a file beside a prebuilt
    one (FlyDSL keeps a launch's calls in one directory) adds it to the test's own directory, never to the image's."""
    for relative in files_below(Path(prebuilt)):
        if not kind.admits(relative):
            continue
        target = content / relative
        source = Path(os.path.realpath(Path(prebuilt) / relative))
        if os.path.lexists(target) or not source.is_file():
            continue
        try:
            os.makedirs(target.parent, mode=_DIR_MODE, exist_ok=True)
            os.symlink(source, target)
        except OSError:
            continue


def files_below(root: Path) -> list[str]:
    """The paths of the files below ``root``, relative to it, in a stable order; none when it cannot be read."""
    found = []
    for directory, subdirs, names in os.walk(root, followlinks=False):
        subdirs.sort()
        found += [(Path(directory) / name).relative_to(root).as_posix() for name in sorted(names)]
    return found


def _differs(root_fd: int, relative: str, stored: StoredFile, seeded: _Seeded) -> bool:
    """Whether the file holds other bytes than the stored one: a compiler that writes the same bytes again, as Triton does
    for what it found, has changed nothing."""
    source = fsafe.open_beneath(root_fd, relative)
    try:
        if not seeded.plan.kind.locates(relative) and os.fstat(source).st_size != stored.size:
            return True
        digest = hashlib.sha256()
        for chunk in seeded.stored_chunks(source, relative):
            digest.update(chunk)
        return digest.hexdigest() != stored.sha256
    except NotPortable:
        return True
    finally:
        os.close(source)


def _stage_file(root_fd: int, relative: str, blobs: Path, seeded: _Seeded) -> StoredFile:
    """Copy one file into ``blobs`` in the form the cache stores it, under the hash of the bytes that were copied, so a
    byte that changes meanwhile is not taken for the one that was hashed."""
    source = fsafe.open_beneath(root_fd, relative)
    digest, size = hashlib.sha256(), 0
    pending = blobs / f"{_TMP}{uuid.uuid4().hex}"
    try:
        chunks = seeded.stored_chunks(source, relative)
        with os.fdopen(os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, _MODE), "wb") as out:
            for chunk in chunks:
                digest.update(chunk)
                size += len(chunk)
                out.write(chunk)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    finally:
        os.close(source)
    sha = digest.hexdigest()
    final = blobs / sha
    if final.exists():
        pending.unlink()
    else:
        os.rename(pending, final)
    return StoredFile(sha, size)

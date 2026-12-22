# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An agent's bubblewrap sandbox: the policy, the argv it becomes, and the probe that runs it once against a canary.

The sandbox starts from an empty root. A path exists inside only when the policy binds it, so what is not bound (the
app's state, its keys, other tasks' trees) is absent rather than forbidden; read-only binds refuse writes and metadata
changes (``EROFS``), and so does the root once all is mounted (a name made there would be gone with the sandbox); a mask
hides the directory that holds a credential inside a bound tree (``EACCES``). The agent gets its own user, pid and IPC
namespaces, a fresh ``/proc``, no capabilities and ``no_new_privs``; it shares the network unless the policy asks for
its own.

bubblewrap prints the namespaces' ``child-pid`` on ``--json-status-fd`` as soon as it has cloned, before it mounts
anything, and an ``exit-code`` only when the command ran: :class:`BwrapStatus` reads that difference.

Stdlib only, so every package can launch through it, and a host without Hyperloom installed can run it as a script
(``python3 -I bwrap.py probe``).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import errno
import json
import logging
import os
import re
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = [
    "BASE_DEV_NODES",
    "BWRAP_FLOOR",
    "NESTED_SAFE",
    "NO_JOIN",
    "SYSTEM_ROOTS",
    "BwrapPolicy",
    "BwrapPolicyError",
    "BwrapProbe",
    "BwrapSetupError",
    "BwrapStatus",
    "Holder",
    "Scratch",
    "bwrap_probe",
    "interpreter_roots",
    "main",
    "mounted_by_sandbox",
    "probe_bwrap",
]

log = logging.getLogger(__name__)

Version = tuple[int, int, int]

#: The oldest bubblewrap the adapter runs: ``--perms`` (the mode of a masked directory) arrived in 0.5.0.
BWRAP_FLOOR: Version = (0, 5, 0)
#: Before this version the mount points bubblewrap creates follow symlinks an agent left in a writable tree (a writable
#: bind, or a bound ``/tmp`` or ``/dev/shm``), out of the sandbox (GHSA-pxhw-h44j-8pfx): a mount there may land
#: elsewhere and create a file or directory on the host, so older ones refuse it (:meth:`BwrapPolicy.problems`).
NESTED_SAFE: Version = (0, 12, 0)
#: The system trees a sandbox that runs programs binds read-only; a root that is a symlink (``/bin -> usr/bin``)
#: becomes the same symlink, and one the host lacks is skipped.
SYSTEM_ROOTS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/opt")
#: The device nodes every sandbox gets, each bound with ``--dev-bind-try`` onto a fresh tmpfs ``/dev`` only where the
#: host has it: a GPU container's ``/dev`` may lack ``/dev/full`` (apptainer's ``--containall`` keeps only ``null``,
#: ``zero``, ``random``, ``urandom``, ``tty``, ``ptmx``, ``pts``, ``shm`` and the fd links), and bubblewrap's
#: ``--dev`` then fails (``Can't open source /dev/full``), which is why it is never used; nor is the host's whole
#: ``/dev`` bound. The probe notes which are absent.
BASE_DEV_NODES = ("/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom", "/dev/tty")

_BWRAP = "bwrap"
_DEV = "/dev"
_PROC = "/proc"
_SYS = "/sys"
_TMP = "/tmp"
_SHM = "/dev/shm"
_BIND = "--bind"
_RO_BIND_TRY = "--ro-bind-try"
_SYMLINK = "--symlink"
_TMPFS = "--tmpfs"
_DEV_LINKS = (
    ("/proc/self/fd", "/dev/fd"),
    ("/proc/self/fd/0", "/dev/stdin"),
    ("/proc/self/fd/1", "/dev/stdout"),
    ("/proc/self/fd/2", "/dev/stderr"),
)
#: Mounted by the sandbox itself, so never a bind or a mask.
_OWN_MOUNTS = frozenset(("/", _PROC, _DEV, _SYS, _TMP, _SHM))
_SCRATCH_PREFIX = "hl-agent-"
_TIMEOUT = 10.0
_USERNS_SYSCTLS = (
    "/proc/sys/user/max_user_namespaces",
    "/proc/sys/kernel/unprivileged_userns_clone",
    "/proc/sys/kernel/apparmor_restrict_unprivileged_userns",
)
_PYTHON_FLAGS = ("-I", "-S", "-c")
_VERSION = re.compile(r"bubblewrap (\d+)\.(\d+)\.(\d+)")
#: Under ``unshare --mount`` bubblewrap starts from a private copy of the mount tree, which a root mount marked
#: unbindable (as apptainer leaves it) otherwise refuses to every bind with ``EINVAL``; private propagation clears the
#: mark, and is asked for by name where the ``unshare`` lists ``--propagation`` (util-linux makes it the default). It
#: needs ``CAP_SYS_ADMIN``, which root has and any other uid lacks.
_MOUNT = "--mount"
_PROPAGATION = "--propagation"
_PRIVATE = (_PROPAGATION, "private")
#: The same private copy for a uid without ``CAP_SYS_ADMIN``: a user namespace of its own, mapping only this uid and
#: gid, owns the new mount namespace, and private propagation clears the root's unbindable mark. It needs an
#: ``unshare`` whose ``--help`` lists every option in :data:`_USER_MOUNT_FLAGS` (a static util-linux 2.37.2 build
#: does; the version is never read) and a kernel that lets this uid make a user namespace, as bubblewrap does.
_USER_MAP = ("--user", "--map-current-user")
_USER_MOUNTS = (*_USER_MAP, _MOUNT, *_PRIVATE, "--")
_USER_MOUNT_FLAGS = (*_USER_MAP, _MOUNT, _PROPAGATION)
_LONG_OPTION = re.compile(r"(?<![\w-])--[a-z][a-z-]*")
#: Why a launch that joins a :class:`Holder` is refused under a prefix that gives each launch its own user namespace.
NO_JOIN = (
    "a launch cannot join another sandbox's namespaces here: bubblewrap runs only under unshare --user, which gives "
    "each launch a user namespace of its own"
)
_HOLD = "import signal; print('ready', flush=True); signal.pause()"
#: Finds the ``unshare`` for a launch of a bubblewrap: its path, else ``None`` and why.
_FindUnshare = Callable[[str], tuple[str | None, str]]


class BwrapSetupError(RuntimeError):
    """bubblewrap could not set the sandbox up, so the command never started; the message is bubblewrap's line."""


class BwrapPolicyError(ValueError):
    """A policy the probed bubblewrap must not launch (:meth:`BwrapPolicy.problems`); nothing was started."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = tuple(problems)


def _shown(version: Version) -> str:
    return ".".join(map(str, version))


def _depth(path: str) -> int:
    return len(PurePosixPath(path).parts)


def _below(path: str, parent: str) -> bool:
    return path != parent and path.startswith(parent.rstrip("/") + "/")


def _at_or_below(path: str, parent: str) -> bool:
    return path == parent or _below(path, parent)


def mounted_by_sandbox(path: str) -> bool:
    """Whether a sandbox mounts ``path`` itself (``/``, ``/tmp``, ``/sys``, its own ``/proc`` and ``/dev`` and what
    lies below those two), so that no bind or mask may name it."""
    return path in _OWN_MOUNTS or _below(path, _PROC) or _below(path, _DEV)


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _normalized(paths: Sequence[str]) -> tuple[str, ...]:
    return tuple(os.path.normpath(path) if os.path.isabs(path) else path for path in paths)


@dataclass(frozen=True)
class _Mount:
    destination: str
    args: tuple[str, ...]
    mask: bool = False


def _scratch_mount(source: str | None, destination: str) -> _Mount:
    return _Mount(destination, (_BIND, source, destination) if source else (_TMPFS, destination))


def _is_directory(path: str) -> bool:
    """Whether ``path`` is a directory itself (not a link to one)."""
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def _not_a_directory(path: str) -> str:
    return (
        f"{path} is masked below a bound tree but is not a directory: a mount over a file goes when the app replaces "
        "the file, and none covers one made later; mask the directory that holds it, or bind only what is needed "
        "beside it"
    )


def _mask_mount(path: str, bound: Sequence[str]) -> _Mount | None:
    """A mask over the directory ``path``: an empty mode-0000 tmpfs; ``None`` for anything else outside every tree in
    ``bound`` (nothing is there to hide).

    Raises:
        BwrapPolicyError: ``path`` is below a tree in ``bound`` and is not a directory (:meth:`BwrapPolicy.problems`).
    """
    if _is_directory(path):
        return _Mount(path, ("--perms", "0000", _TMPFS, path, "--remount-ro", path), mask=True)
    if any(_at_or_below(path, tree) for tree in bound):
        raise BwrapPolicyError([_not_a_directory(path)])
    return None


@dataclass(frozen=True)
class BwrapPolicy:
    """What one sandbox may reach. Every path is absolute and bound at the same path inside.

    ``read_only`` and ``writable`` are bound (a missing read-only path is skipped); ``masked`` hides a directory
    inside a bound tree: it becomes an empty mode-0000 tmpfs, which holds while the app adds, replaces or removes
    entries in it (a mount over a file would go with the file's first rename, and an absent one has no mount to
    cover it later, so below a bound tree only a directory may be masked). The mount stays on the directory it
    was made on: one the host removes or renames away, or whose parent it renames or replaces (with a link, say),
    is unmasked, and what is put in its place is readable; a credential whose tool swaps directories so is kept out
    by binding only what is needed beside it, not by a mask. ``devices`` are bound with device access (``/dev/kfd``, ``/dev/dri``). ``tmp`` and
    ``shm`` are bound at ``/tmp`` and ``/dev/shm`` (a :class:`Scratch`; a sandbox whose commands share files there
    passes the same pair to each, so before :data:`NESTED_SAFE` nothing may be mounted below them), else each is a
    fresh tmpfs. ``sys_paths`` are bound read-only (a compile narrows ``/sys`` to the CPU tree).
    ``own_network`` gives the sandbox a network of its own (loopback only). ``die_with_parent`` kills the sandbox when
    the *thread* that started it ends (``PR_SET_PDEATHSIG``), so it is only for a launch made on a thread that
    outlives it; without it, killing bubblewrap's own process leaves the sandbox running (kill its pid 1, the
    status's ``child_pid``, or the whole process tree). ``join`` holds the user and pid namespace descriptors of a
    :class:`Holder` to join instead of making new ones. ``marks`` are set in the command's environment only, so
    bubblewrap's own processes do not carry them (they show in bubblewrap's command line: never a secret).
    ``app_only`` paths are never bound, nor anything above them.
    """

    read_only: tuple[str, ...]
    writable: tuple[str, ...] = ()
    masked: tuple[str, ...] = ()
    devices: tuple[str, ...] = ()
    tmp: str | None = None
    shm: str | None = None
    sys_paths: tuple[str, ...] = (_SYS,)
    own_network: bool = False
    die_with_parent: bool = True
    join: tuple[int, int] | None = None
    marks: tuple[tuple[str, str], ...] = ()
    chdir: str | None = None
    app_only: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("read_only", "writable", "masked", "devices", "sys_paths", "app_only"):
            object.__setattr__(self, name, _normalized(getattr(self, name)))
        for name in ("tmp", "shm", "chdir"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _normalized((value,))[0])

    def problems(self, version: Version) -> list[str]:
        """Why this policy must not be launched with bubblewrap ``version``; empty when it may.

        A relative path; a bind or mask of a path the sandbox mounts itself (``/``, ``/proc`` and below, ``/dev``
        and below, ``/sys``, ``/tmp``); a mask below a bound tree that is not a directory now (a file, a link, or
        nothing); a device outside ``/dev``; a bind at or above an ``app_only`` path; and,
        before :data:`NESTED_SAFE`, a mount below what an agent could already have written: a read-only bind or mask
        below a writable bind, and any bind, mask or device below a bound ``tmp`` or ``shm`` (nothing tells a
        directory no sandbox has used from one an earlier command or launch left a symlink in). A writable path below
        another writable one is not a problem: it is redundant and left out of the argv. Below a fresh tmpfs ``/tmp``
        or ``/dev/shm`` (``tmp`` or ``shm`` ``None``) nothing is checked.
        """
        named = (*self.read_only, *self.writable, *self.masked, *self.devices, *self.sys_paths, *self.app_only)
        relative = [
            f"{path!r} is not an absolute path"
            for path in (*named, self.tmp, self.shm, self.chdir)
            if path is not None and not os.path.isabs(path)
        ]
        if relative:
            return relative
        found = self._placement_problems() + self._mask_problems() + self._exposure_problems()
        if version < NESTED_SAFE:
            found += self._nesting_problems(version)
        return found

    def _placement_problems(self) -> list[str]:
        found = [
            f"{path} is mounted by the sandbox itself, so it cannot be bound or masked"
            for path in (*self.read_only, *self.writable, *self.masked)
            if mounted_by_sandbox(path)
        ]
        found += [f"device {path} is not under {_DEV}" for path in self.devices if not _below(path, _DEV)]
        found += [f"{path} is not under {_SYS}" for path in self.sys_paths if not _at_or_below(path, _SYS)]
        return found

    def _bound_trees(self) -> tuple[str, ...]:
        """Where a host path shows inside: the binds, and ``/tmp`` and ``/dev/shm`` when a :class:`Scratch` is."""
        return (
            *self.read_only,
            *self.writable,
            *(mount for source, mount in ((self.tmp, _TMP), (self.shm, _SHM)) if source),
        )

    def _mask_problems(self) -> list[str]:
        bound = self._bound_trees()
        return [
            _not_a_directory(path)
            for path in self.masked
            if not _is_directory(path) and any(_at_or_below(path, tree) for tree in bound)
        ]

    def _exposure_problems(self) -> list[str]:
        apps = [os.path.realpath(path) for path in self.app_only]
        sources = (*self.read_only, *self.writable, *(path for path in (self.tmp, self.shm) if path))
        return [
            f"{source} would expose {app}, which only the app may reach"
            for source in sources
            for app in apps
            if _at_or_below(app, os.path.realpath(source))
        ]

    def _nesting_problems(self, version: Version) -> list[str]:
        writable = self._kept_writable()
        bound = [mount for source, mount in ((self.tmp, _TMP), (self.shm, _SHM)) if source]
        nested = [(path, parent) for path in (*self.read_only, *self.masked) for parent in writable]
        nested += [
            (path, parent) for path in (*self.read_only, *self.masked, *writable, *self.devices) for parent in bound
        ]
        return [
            f"{path} would be mounted below the agent-writable {parent}, which needs bubblewrap "
            f"{_shown(NESTED_SAFE)} (this is {_shown(version)})"
            for path, parent in nested
            if _below(path, parent)
        ]

    def _kept_writable(self) -> tuple[str, ...]:
        """``writable`` without the paths a writable bind above them already shows (no read-only bind or mask
        between)."""
        writable = tuple(dict.fromkeys(self.writable))
        bound = (*writable, *self.read_only, *self.masked)

        def shown_by_parent(path: str) -> bool:
            above = [parent for parent in bound if _below(path, parent)]
            return bool(above) and max(above, key=_depth) in writable

        return tuple(path for path in writable if not shown_by_parent(path))

    def argv(self, bwrap: BwrapProbe, command: Sequence[str], *, status_fd: int | None = None) -> list[str]:
        """The command line that runs ``command`` in this sandbox with the probed ``bwrap``: its
        :attr:`BwrapProbe.launcher`, the namespace flags, every mount sorted by destination depth with the masks last
        (so a bind below ``/tmp`` or a mask below a bind is not hidden by the mount above it), ``--remount-ro /``,
        then ``--chdir``, the marks and ``--json-status-fd``. Masks and symlinked roots are read from the host now.

        Raises:
            BwrapPolicyError: :meth:`problems` names any for ``bwrap``'s version.
            RuntimeError: ``bwrap``'s probe failed.
        """
        launcher = bwrap.launcher
        refused = self.problems(bwrap.version or (0, 0, 0))  # set whenever the launcher is
        if self.join is not None and not bwrap.joins:
            refused.append(NO_JOIN)
        if refused:
            raise BwrapPolicyError(refused)
        tail = ["--chdir", self.chdir] if self.chdir else []
        for name, value in self.marks:
            tail += ["--setenv", name, value]
        if status_fd is not None:
            tail += ["--json-status-fd", str(status_fd)]
        mounts = [arg for mount in self._mounts() for arg in mount.args]
        return [*launcher, *self._namespace_flags(), *mounts, "--remount-ro", "/", *tail, "--", *command]

    def _namespace_flags(self) -> list[str]:
        if self.join is None:
            flags = ["--unshare-user", "--unshare-pid"]
        else:
            flags = ["--userns", str(self.join[0]), "--pidns", str(self.join[1])]
        flags += ["--unshare-ipc", "--new-session", "--cap-drop", "ALL"]
        if self.die_with_parent:
            flags.append("--die-with-parent")
        if self.own_network:
            flags.append("--unshare-net")
        return flags

    def _mounts(self) -> list[_Mount]:
        writable = self._kept_writable()
        bound = (*self.read_only, *writable)
        mounts = [self._read_only_mount(path, bound) for path in self.read_only]
        mounts += [_Mount(path, (_BIND, path, path)) for path in writable]
        mounts.append(_Mount(_DEV, (_TMPFS, _DEV)))
        mounts += [_Mount(node, ("--dev-bind-try", node, node)) for node in (*BASE_DEV_NODES, *self.devices)]
        mounts += [_Mount(link, (_SYMLINK, target, link)) for target, link in _DEV_LINKS]
        mounts.append(_Mount(_PROC, ("--proc", _PROC)))
        mounts += [_Mount(path, (_RO_BIND_TRY, path, path)) for path in self.sys_paths]
        mounts += [_scratch_mount(self.tmp, _TMP), _scratch_mount(self.shm, _SHM)]
        masks = (_mask_mount(path, self._bound_trees()) for path in self.masked)
        mounts += [mount for mount in masks if mount is not None]
        return sorted(mounts, key=lambda mount: (mount.mask, _depth(mount.destination)))

    @staticmethod
    def _read_only_mount(path: str, bound: Sequence[str]) -> _Mount:
        """A symlink whose target another bind shows stays that symlink (``/bin -> /usr/bin``); else a bind."""
        if os.path.islink(path):
            target = os.path.realpath(path)
            if any(_at_or_below(target, other) for other in bound if other != path):
                return _Mount(path, (_SYMLINK, target, path))
        return _Mount(path, (_RO_BIND_TRY, path, path))


_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _unlock_directory(name: str, parent: int) -> int:
    """Give the directory ``name`` in ``parent`` mode 0700 (the agent may have left it 0000) and open it."""
    os.chmod(name, stat.S_IRWXU, dir_fd=parent)
    return os.open(name, _DIRECTORY_FLAGS, dir_fd=parent)


def _empty_directory(directory: int) -> list[str]:
    """Unlink every entry of ``directory`` that is not a directory; the names of those that are."""
    below = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                below.append(entry.name)
            else:
                os.unlink(entry.name, dir_fd=directory)
    return below


def _remove_tree(path: str) -> None:
    """Remove the directory ``path`` and everything below it, however the agent left it: a directory of mode 0000
    (``path`` itself too), a tree deeper than the interpreter's recursion limit, a path longer than ``PATH_MAX``.

    The walk holds one descriptor and no recursion: every call names one entry relative to an open directory, and the
    way back up is ``..`` (no process moves directories in a scratch whose sandbox is gone).

    Raises:
        OSError: ``path`` is not a directory, or an entry could not be removed.
    """
    parent_path, name = os.path.split(os.path.abspath(path))
    if not stat.S_ISDIR(os.lstat(path).st_mode):
        raise NotADirectoryError(errno.ENOTDIR, "Not a directory", path)
    parent = os.open(parent_path, _DIRECTORY_FLAGS)
    try:
        _remove_below(parent, name)
    except OSError as exc:  # the entry is named relative to a directory: name the tree too
        raise OSError(exc.errno, f"{exc.strerror} at {exc.filename!r} below", path) from exc
    finally:
        os.close(parent)


def _remove_below(parent: int, name: str) -> None:
    """:func:`_remove_tree` of the directory ``name`` in the open directory ``parent``."""
    current = -1
    try:
        current = _unlock_directory(name, parent)
        # One frame per level open on the way down: its name in the level above, and its subdirectories left.
        stack = [(name, _empty_directory(current))]
        while True:
            left = stack[-1][1]
            if left:
                child = left.pop()
                below = _unlock_directory(child, current)
                os.close(current)
                current = below
                stack.append((child, _empty_directory(current)))
            elif len(stack) > 1:
                done = stack.pop()[0]
                up = os.open("..", _DIRECTORY_FLAGS, dir_fd=current)
                os.close(current)
                current = up
                os.rmdir(done, dir_fd=current)
            else:
                break
        os.close(current)
        current = -1
        os.rmdir(name, dir_fd=parent)
    finally:
        if current >= 0:
            os.close(current)


@dataclass(frozen=True)
class Scratch:
    """A sandbox's private ``/tmp`` and ``/dev/shm``: two directories of mode 0700 with unpredictable names, so no
    other process of the same uid finds them by name. The ``/tmp`` one is on the host's ``/tmp`` (disk, not the
    memory cgroup); the ``/dev/shm`` one is full size."""

    tmp: str
    shm: str

    @classmethod
    def create(cls) -> Scratch:
        """Make the two directories; :meth:`remove` deletes them."""
        tmp = tempfile.mkdtemp(prefix=_SCRATCH_PREFIX)
        try:
            shm = tempfile.mkdtemp(prefix=_SCRATCH_PREFIX, dir=_SHM if os.access(_SHM, os.W_OK | os.X_OK) else None)
        except OSError:
            _remove_tree(tmp)
            raise
        return cls(tmp, shm)

    def remove(self) -> None:
        """Delete both directories and what the sandbox left in them; the second even when the first fails.

        Raises:
            OSError: one could not be deleted (naming both when neither could).
        """
        failed: list[OSError] = []

        def attempt(path: str) -> None:
            try:
                _remove_tree(path)
            except OSError as exc:
                failed.append(exc)

        try:
            attempt(self.tmp)
        finally:  # whatever else stops the first, the second is still attempted
            attempt(self.shm)
        if len(failed) == 1:
            raise failed[0]
        if failed:
            raise OSError(failed[0].errno, f"scratch not removed: {failed[0]}; {failed[1]}") from failed[0]


def interpreter_roots() -> tuple[str, ...]:
    """Where this interpreter lives outside :data:`SYSTEM_ROOTS` (its prefixes and the tree its executable resolves
    into): with them bound read-only, a sandbox can run ``sys.executable -I -S``."""
    home = os.path.dirname(os.path.dirname(os.path.realpath(sys.executable)))
    found = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, home}
    return tuple(sorted(path for path in found if not any(_at_or_below(path, root) for root in SYSTEM_ROOTS)))


@dataclass(frozen=True)
class BwrapStatus:
    """What bubblewrap wrote on ``--json-status-fd``. ``exit_code`` is set only when the command ran and ended (a
    death by signal ``n`` is ``128 + n``); a launch whose setup failed (a bind, the exec) has a ``child_pid`` but no
    ``exit_code``, and so does a bubblewrap that was itself killed."""

    child_pid: int | None
    exit_code: int | None

    @classmethod
    def parse(cls, data: str | bytes) -> BwrapStatus:
        """Read the JSON objects bubblewrap wrote, one per line."""
        events = [json.loads(line) for line in data.splitlines() if line.strip()]
        child = next((event["child-pid"] for event in events if "child-pid" in event), None)
        code = next((event["exit-code"] for event in events if "exit-code" in event), None)
        return cls(child, code)


@dataclass(frozen=True)
class BwrapProbe:
    """Whether bubblewrap runs a sandbox here, and how: ``problems`` is empty when it does, else each names the step
    and bubblewrap's own line. ``prefix`` goes before every launch (``unshare --mount --propagation private --``, or
    ``unshare --user --map-current-user --mount --propagation private --`` for a uid without ``CAP_SYS_ADMIN``, where the root mount
    cannot be bound) and ``notes`` say why. ``joins`` is whether a launch may join a :class:`Holder`'s namespaces:
    not under a prefix that gives each launch a user namespace of its own, from which another launch's cannot be
    entered. A ``transient`` probe got no answer in time: never cached, never a final refusal."""

    path: str | None
    version: Version | None
    problems: tuple[str, ...]
    prefix: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    transient: bool = False
    joins: bool = True

    @property
    def ok(self) -> bool:
        """Whether a sandbox can be launched here."""
        return not self.problems and self.path is not None and self.version is not None

    @property
    def launcher(self) -> tuple[str, ...]:
        """What a launch's argv starts with (:meth:`BwrapPolicy.argv`)."""
        if not self.ok:
            raise RuntimeError("bubblewrap cannot run a sandbox here: " + "; ".join(self.problems))
        return (*self.prefix, str(self.path))


_CANARY = r"""
import errno, json, os, sys
app_pidns, ro, rw, secret_dir, secret_file = sys.argv[1:]
def outcome(action):
    try:
        action()
    except OSError as exc:
        return errno.errorcode.get(exc.errno, str(exc.errno))
    return "ok"
def dev_null():
    with open("/dev/null", "r+b", buffering=0) as handle:
        handle.write(b"x")
        if handle.read(1):
            raise OSError(errno.EIO, "read")
def umount(path):
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.umount2(path.encode(), 0) != 0:
        raise OSError(ctypes.get_errno(), "umount2")
with open("/proc/self/status") as handle:
    status = dict(line.split(":", 1) for line in handle.read().splitlines() if ":" in line)
print(json.dumps({
    "mask_dir": outcome(lambda: os.listdir(secret_dir)),
    "mask_file": outcome(lambda: open(secret_file, "rb").close()),
    "ro_read": outcome(lambda: open(os.path.join(ro, "visible"), "rb").close()),
    "ro_create": outcome(lambda: open(os.path.join(ro, "created"), "wb").close()),
    "ro_chmod": outcome(lambda: os.chmod(os.path.join(ro, "visible"), 0o600)),
    "rw_write": outcome(lambda: open(os.path.join(rw, "created"), "wb").close()),
    "umount_mask": outcome(lambda: umount(secret_dir)),
    "dev_null": outcome(dev_null),
    "pid_namespace": "own" if os.readlink("/proc/self/ns/pid") != app_pidns else "the app's",
    "NoNewPrivs": status.get("NoNewPrivs", "").strip(),
    "CapEff": status.get("CapEff", "").strip(),
}))
"""
_CANARY_EXPECTED = {
    "mask_dir": "EACCES",
    "mask_file": "EACCES",
    "ro_read": "ok",
    "ro_create": "EROFS",
    "ro_chmod": "EROFS",
    "rw_write": "ok",
    "umount_mask": "EPERM",
    "dev_null": "ok",
    "pid_namespace": "own",
    "NoNewPrivs": "1",
    "CapEff": "0000000000000000",
}


@dataclass(frozen=True)
class _Canary:
    """A throwaway tree the probe's sandbox reads, writes and must not see."""

    root: str

    @property
    def read_only(self) -> str:
        return os.path.join(self.root, "ro")

    @property
    def secret(self) -> str:
        return os.path.join(self.read_only, "secret")

    def policy(self) -> BwrapPolicy:
        """The shape of an agent's policy: system roots, a read-only tree with a masked directory in it, a writable
        tree, all below the host's ``/tmp`` and so below the sandbox's (a fresh tmpfs: binds below a bound
        :class:`Scratch` need :data:`NESTED_SAFE`), where the depth order counts."""
        return BwrapPolicy(
            read_only=(*SYSTEM_ROOTS, *interpreter_roots(), self.read_only),
            writable=(os.path.join(self.root, "rw"),),
            masked=(self.secret,),
            die_with_parent=False,
        )

    def run(self, bwrap: BwrapProbe, timeout: float) -> tuple[str, ...]:
        """The problems the canary found through ``bwrap`` (the binary under test, before its probe has an answer);
        ``subprocess.TimeoutExpired`` when it did not end."""
        policy = self.policy()
        args = (os.readlink("/proc/self/ns/pid"), self.read_only, *policy.writable, self.secret, f"{self.secret}/inner")
        status, write = os.pipe()
        with contextlib.closing(os.fdopen(status, "rb", buffering=0)) as status_file:
            try:
                process = subprocess.Popen(
                    policy.argv(bwrap, [sys.executable, *_PYTHON_FLAGS, _CANARY, *args], status_fd=write),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env={"PATH": os.environ.get("PATH", os.defpath)},
                    pass_fds=(write,),
                )
            except BwrapPolicyError as refused:
                return tuple(f"the canary's policy: {problem}" for problem in refused.problems)
            finally:
                os.close(write)
            with process:
                try:
                    out, err = process.communicate(timeout=timeout)
                except subprocess.TimeoutExpired:
                    _kill_launch(process, status_file.fileno())
                    raise
        if process.returncode != 0:
            return (_last_line(err) or f"bubblewrap exited {process.returncode}",)
        try:
            seen = json.loads(_last_line(out))
        except ValueError:
            return (f"the sandbox printed no result: {_last_line(out)!r}",)
        return tuple(
            f"the sandbox showed {name} {seen.get(name)}"
            for name, expected in _CANARY_EXPECTED.items()
            if seen.get(name) != expected
        )


def _kill_launch(process: subprocess.Popen[str], status: int) -> None:
    """SIGKILL a launch that did not end: the sandbox's pid 1 first (named on the status descriptor ``status`` once
    bubblewrap has cloned it), which outlives bubblewrap's own process, then bubblewrap."""
    if select.select([status], [], [], 0)[0]:
        written = os.read(status, 65536).rpartition(b"\n")[0]
        child = BwrapStatus.parse(written).child_pid
        if child is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(child, signal.SIGKILL)
    process.kill()
    process.wait()


@contextlib.contextmanager
def _canary() -> Iterator[_Canary]:
    root = tempfile.mkdtemp(prefix="hl-bwrap-probe-")
    try:
        for name in ("ro/secret", "rw"):
            os.makedirs(os.path.join(root, name))
        for name, text in (("ro/visible", "visible\n"), ("ro/secret/inner", "secret\n")):
            with open(os.path.join(root, name), "w", encoding="ascii") as handle:
                handle.write(text)
        yield _Canary(root)
    finally:
        _remove_tree(root)


def _unbindable(problems: tuple[str, ...]) -> bool:
    return bool(problems) and "Can't bind mount" in problems[0] and "Invalid argument" in problems[0]


def _unshare_on_path(_bwrap: str) -> tuple[str | None, str]:
    """The ``unshare`` for a bubblewrap found on ``PATH``: the one on ``PATH``, and why there is none."""
    return shutil.which("unshare"), "unshare (util-linux) is not on PATH to give a launch its own mounts"


def _unshare_beside(bwrap: str) -> tuple[str | None, str]:
    """The ``unshare`` for a bubblewrap named by path: only the one beside it, never one from ``PATH``; and why there
    is none."""
    beside = os.path.join(os.path.dirname(bwrap), "unshare")
    if os.path.isfile(beside) and os.access(beside, os.X_OK):
        return beside, ""
    why = (
        f"no unshare beside {bwrap} to give a launch its own mounts, and none is taken from PATH for a bubblewrap "
        "named by path: the host must make the root mount private first (mount --make-rprivate /), or a static "
        "unshare (util-linux; its --help must list --user, --map-current-user, --mount and --propagation) must sit "
        "beside it"
    )
    return None, why


def _unshare_options(unshare: str, timeout: float) -> frozenset[str]:
    """The long options the ``unshare`` at ``unshare`` lists in its ``--help`` (util-linux prints it on stdout,
    busybox on stderr), none when it does not run; ``subprocess.TimeoutExpired`` when it did not answer. Options are
    read, never a version: a distribution's build may carry an option its version number predates."""
    try:
        shown = subprocess.run([unshare, "--help"], capture_output=True, text=True, timeout=timeout, check=False)
    except OSError:
        return frozenset()
    return frozenset(_LONG_OPTION.findall(shown.stdout + shown.stderr))


def _missing_user_flags(unshare: str, options: frozenset[str]) -> str:
    """Why the ``unshare`` at ``unshare``, listing ``options``, cannot make a user namespace for a launch, or ``""``
    when it lists every flag :data:`_USER_MOUNTS` needs."""
    missing = [flag for flag in _USER_MOUNT_FLAGS if flag not in options]
    if not missing:
        return ""
    return f"unshare at {unshare} does not list {', '.join(missing)} in its --help, which unshare --user needs here"


def _with_private_mounts(canary: _Canary, first: BwrapProbe, unshare: str, timeout: float) -> BwrapProbe:
    """The canary again after the ``first`` run's binds failed with ``EINVAL`` (an unbindable root): under ``unshare
    --mount``, else (a uid without ``CAP_SYS_ADMIN``) under ``unshare --user --map-current-user --mount
    --propagation private``. The first that holds is the tier every launch takes; when neither does, the problems of
    both."""
    path, version = first.path, first.version
    options = _unshare_options(unshare, timeout)
    prefix = (unshare, _MOUNT, *(_PRIVATE if _PROPAGATION in options else ()), "--")
    again = canary.run(BwrapProbe(path, version, (), prefix=prefix), timeout)
    if not again:
        note = (
            f"binds from the root mount fail here ({first.problems[0]}): every launch runs under unshare --mount, "
            "which gives it a private copy of the mount tree"
        )
        return BwrapProbe(path, version, (), prefix=prefix, notes=(note,))
    problems = (*first.problems, *(f"under unshare --mount: {line}" for line in again))
    missing = _missing_user_flags(unshare, options)
    if missing:
        return BwrapProbe(path, version, (*problems, missing))
    prefix = (unshare, *_USER_MOUNTS)
    again = canary.run(BwrapProbe(path, version, (), prefix=prefix), timeout)
    if again:
        return BwrapProbe(path, version, (*problems, *(f"under unshare --user --mount: {line}" for line in again)))
    note = (
        f"binds from the root mount fail here ({first.problems[0]}) and unshare --mount does not run "
        f"({problems[-1]}): every launch runs under unshare --user --map-current-user --mount --propagation private, "
        "which gives it a private copy of the mount tree in a user namespace of its own, so no launch joins another "
        "sandbox's namespaces"
    )
    return BwrapProbe(path, version, (), prefix=prefix, notes=(note,), joins=False)


def _transient(path: str, version: Version | None, timeout: float) -> BwrapProbe:
    return BwrapProbe(path, version, (f"bubblewrap at {path}: no answer in {timeout:g} s",), transient=True)


def _dev_notes() -> tuple[str, ...]:
    """Which of :data:`BASE_DEV_NODES` the host lacks, and so how a sandbox's ``/dev`` is made here."""
    absent = [node for node in BASE_DEV_NODES if not os.path.exists(node)]
    if not absent:
        return ()
    kept = [node for node in BASE_DEV_NODES if node not in absent]
    return (
        f"the host's /dev has no {', '.join(absent)}: each sandbox's /dev is a tmpfs with only the nodes the host has "
        f"({', '.join(kept) or 'none'}) bound into it, never bubblewrap's --dev or the host's whole /dev",
    )


def _canary_probe(path: str, version: Version, timeout: float, unshare: _FindUnshare) -> BwrapProbe:
    try:
        with _canary() as canary:
            found = BwrapProbe(path, version, canary.run(BwrapProbe(path, version, ()), timeout))
            if _unbindable(found.problems):
                beside, missing = unshare(path)
                if beside is None:
                    found = dataclasses.replace(found, problems=(*found.problems, missing))
                else:
                    found = _with_private_mounts(canary, found, beside, timeout)
    except subprocess.TimeoutExpired:
        return _transient(path, version, timeout)
    return dataclasses.replace(found, notes=(*found.notes, *_dev_notes())) if found.ok else found


def probe_bwrap(bwrap: str | None = None, *, timeout: float = _TIMEOUT) -> BwrapProbe:
    """Whether ``bwrap`` (an absolute path; default: the one on ``PATH``) runs a sandbox here: not setuid, at least
    :data:`BWRAP_FLOOR`, and a canary sandbox of an agent's shape holds (masks unreadable, read-only binds
    ``EROFS``, the writable tree writable, its own pid namespace, no capabilities, ``no_new_privs``). Where the root
    mount cannot be bound, the canary runs again under ``unshare --mount`` and, where that fails (a uid without
    ``CAP_SYS_ADMIN``), under ``unshare --user --map-current-user --mount --propagation private``, for a ``bwrap``
    given by path only with the ``unshare`` beside it. Not cached: :func:`bwrap_probe` is."""
    if bwrap is None:
        return _probe(shutil.which(_BWRAP), _unshare_on_path, timeout)
    return _probe(bwrap, _unshare_beside, timeout)


def _probe(path: str | None, unshare: _FindUnshare, timeout: float = _TIMEOUT) -> BwrapProbe:
    if path is None:
        return BwrapProbe(None, None, ("bubblewrap: not found on PATH",))
    if not os.path.isabs(path):
        return BwrapProbe(path, None, (f"bubblewrap at {path} is not an absolute path",))
    try:
        if os.stat(path).st_mode & stat.S_ISUID:
            return BwrapProbe(
                path, None, (f"bubblewrap at {path} is setuid; only the unprivileged build is supported",)
            )
        shown = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return _transient(path, None, timeout)
    except OSError as exc:
        return BwrapProbe(path, None, (f"bubblewrap at {path}: {exc.strerror}",))
    match = _VERSION.search(shown.stdout)
    if match is None:
        return BwrapProbe(path, None, (f"bubblewrap at {path} did not say its version: {_last_line(shown.stderr)}",))
    version = (int(match[1]), int(match[2]), int(match[3]))
    if version < BWRAP_FLOOR:
        problem = f"bubblewrap {_shown(version)} is older than {_shown(BWRAP_FLOOR)} (needs --perms)"
        return BwrapProbe(path, version, (problem,))
    return _canary_probe(path, version, timeout, unshare)


_PROBES: dict[tuple[object, ...], BwrapProbe] = {}
_PROBES_LOCK = threading.Lock()


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="ascii") as handle:
            return handle.read().strip()
    except (OSError, UnicodeDecodeError):
        return None


def _identity(path: str | None) -> tuple[int, ...] | None:
    try:
        info = os.stat(path) if path else None
    except OSError:
        return None
    return None if info is None else (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)


def _namespace(name: str) -> int | None:
    """This process's namespace ``name`` (its nsfs inode number; the inode's times change when it is re-instantiated)."""
    try:
        return os.stat(f"/proc/self/ns/{name}").st_ino
    except OSError:
        return None


def _probe_key(path: str | None) -> tuple[object, ...]:
    """What the probe's answer depends on: the binary, the interpreter, the ids, the namespaces, the sysctls."""
    namespaces = tuple(_namespace(name) for name in ("user", "mnt", "pid"))
    sysctls = tuple(_read(sysctl) for sysctl in _USERNS_SYSCTLS)
    return (path, _identity(path), sys.executable, os.geteuid(), os.getegid(), namespaces, sysctls)


def bwrap_probe() -> BwrapProbe:
    """:func:`probe_bwrap` for the ``bwrap`` on ``PATH``, run once per process for each :func:`_probe_key`: a
    concurrent caller waits for the one run, and a transient answer is not kept."""
    path = shutil.which(_BWRAP)
    key = _probe_key(path)
    with _PROBES_LOCK:
        found = _PROBES.get(key)
        if found is None:
            found = _probe(path, _unshare_on_path)
            if not found.transient:
                _PROBES[key] = found
                for note in found.notes:
                    log.info("bubblewrap: %s", note)
    return found


def _parent(pid: int) -> int | None:
    """The parent of process ``pid``; ``None`` when there is none by that number."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            return int(handle.read().rsplit(b")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return None


def _child_pidfd(parent: int, pid: int) -> int:
    """A pidfd of process ``pid`` when it is ``parent``'s child, else -1.

    bubblewrap names its sandbox's pid 1 before it sets the sandbox up, and reaps it when the setup fails; the number
    may then name an unrelated process, which a pidfd of it would let :meth:`Holder.stop` kill. The parent is read
    after the pidfd is open: bubblewrap forks that one child, so a ``pid`` whose parent is bubblewrap's process is
    still that child, and so was the process the pidfd opened.
    """
    try:
        pidfd = os.pidfd_open(pid)
    except ProcessLookupError:
        return -1
    if _parent(pid) == parent:
        return pidfd
    os.close(pidfd)
    return -1


def _first_line(fd: int, deadline: float) -> bytes:
    """The first line read from ``fd``; what came before the end when it closes first."""
    data = b""
    while b"\n" not in data:
        left = deadline - time.monotonic()
        if left <= 0 or not select.select([fd], [], [], left)[0]:
            raise TimeoutError("bubblewrap did not answer in time")
        chunk = os.read(fd, 4096)
        if not chunk:
            return data
        data += chunk
    return data.split(b"\n", 1)[0]


@dataclass
class Holder:
    """A long-lived sandbox whose user and pid namespaces a sandbox's commands join (:meth:`joined`), so a server one
    command starts outlives it and a later command can see and signal it; each command still mounts its own tree
    and has its own IPC namespace.

    The holder has no ``--die-with-parent`` (the thread that starts it may end first) and no marks. Its pid 1 does
    not end with bubblewrap's own process, so the holder is held by a pidfd of that pid 1 (``pidfd``), and
    :meth:`stop` kills through it, which ends the namespace and every command in it. It starts with an empty
    environment: every command joined to it can read the environment of its processes, which would otherwise be the
    app's own.
    """

    process: subprocess.Popen[bytes]
    pid: int
    pidfd: int

    @classmethod
    def start(cls, bwrap: BwrapProbe, policy: BwrapPolicy, *, timeout: float = _TIMEOUT) -> Holder:
        """Start the holder in ``policy`` (which must bind ``sys.executable``'s :func:`interpreter_roots`) with the
        probed ``bwrap``.

        Raises:
            BwrapPolicyError: ``policy`` must not be launched with ``bwrap`` (nothing was started).
            BwrapSetupError: bubblewrap could not set the sandbox up.
            TimeoutError: it neither started nor failed within ``timeout`` (the attempt is killed).
        """
        policy = dataclasses.replace(policy, die_with_parent=False, join=None, marks=())
        status, write = os.pipe()
        try:
            try:
                process = subprocess.Popen(
                    policy.argv(bwrap, [sys.executable, *_PYTHON_FLAGS, _HOLD], status_fd=write),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env={},
                    pass_fds=(write,),
                    start_new_session=True,
                )
            finally:
                os.close(write)
            return cls._started(process, status, time.monotonic() + timeout)
        finally:
            os.close(status)

    @classmethod
    def _started(cls, process: subprocess.Popen[bytes], status: int, deadline: float) -> Holder:
        """The holder ``process`` is starting, once its pid 1 (named on the descriptor ``status``) says it is ready."""
        holder = cls(process, 0, -1)
        try:
            cloned = BwrapStatus.parse(_first_line(status, deadline))
            if cloned.child_pid is not None:
                holder = cls(process, cloned.child_pid, _child_pidfd(process.pid, cloned.child_pid))
            ready = _first_line(process.stdout.fileno(), deadline) if process.stdout else b""
        except BaseException:
            holder.stop()
            raise
        if ready != b"ready" or holder.pidfd < 0:
            printed = holder.stop()
            raise BwrapSetupError(_last_line(printed) or f"bubblewrap exited {process.returncode}")
        return holder

    def _ended(self) -> bool:
        return self.pidfd < 0 or select.select([self.pidfd], [], [], 0)[0] != []

    def _gone(self) -> ProcessLookupError:
        return ProcessLookupError(errno.ESRCH, "the sandbox holder has ended", str(self.pid))

    @contextlib.contextmanager
    def _namespace(self, name: str) -> Iterator[int]:
        """A descriptor of the holder's namespace ``name``, closed when the block ends."""
        try:
            fd = os.open(f"/proc/{self.pid}/ns/{name}", os.O_RDONLY | os.O_CLOEXEC)
        except FileNotFoundError:
            raise self._gone() from None
        try:
            yield fd
        finally:
            os.close(fd)

    @contextlib.contextmanager
    def joined(self, policy: BwrapPolicy) -> Iterator[BwrapPolicy]:
        """``policy`` joining this holder's namespaces, for launches started inside the ``with``: give the Popen
        ``pass_fds=joined.join``. The descriptors close when the block ends.

        Raises:
            ProcessLookupError: the holder has ended.
        """
        with self._namespace("user") as user, self._namespace("pid") as pid:
            # Checked after opening: the pidfd still pins the holder's pid 1, so the pid was not reused by another
            # process whose namespaces were opened instead.
            if self._ended():
                raise self._gone()
            yield dataclasses.replace(policy, join=(user, pid))

    def stop(self) -> str:
        """End the sandbox and every command in it (SIGKILL to its pid 1). Returns what bubblewrap printed on
        stderr."""
        if self.pidfd >= 0:
            with contextlib.suppress(ProcessLookupError):
                signal.pidfd_send_signal(self.pidfd, signal.SIGKILL)
            os.close(self.pidfd)
            self.pidfd = -1
        if self.process.poll() is None:
            self.process.kill()
        _out, err = self.process.communicate()
        return err.decode(errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    """``python -I -m hyperloom.common.isolation.bwrap probe [--bwrap PATH]``: ``ok bubblewrap X.Y.Z PATH`` and any note, exit
    0; or one line per problem, exit 1."""
    parser = argparse.ArgumentParser(
        prog="python -I -m hyperloom.common.isolation.bwrap",
        description="Check that bubblewrap can sandbox an agent here.",
    )
    parser.add_argument("command", choices=("probe",))
    parser.add_argument("--bwrap", help="the bubblewrap to probe (default: the one on PATH)")
    found = probe_bwrap(parser.parse_args(argv).bwrap)
    if found.ok and found.version is not None:
        print(f"ok bubblewrap {_shown(found.version)} {found.path}")
    for line in (*found.notes, *found.problems):
        print(line)
    return 0 if found.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

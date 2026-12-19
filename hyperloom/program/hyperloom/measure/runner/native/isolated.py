# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The CPU build runner of a native build: the compile runs out of the process that holds the signing key.

A compile runs code the candidate controls (its sources, and the build's own scripts over them), so it must not share a
process, a user or a network with the build service, which signs what the store holds. :class:`IsolatedBuilds` lays the
tree in this process (nothing of the candidate runs then), hands it to a child process (:mod:`.child`) that runs under
:class:`Isolation`, with none of this process's variables but ``PATH``, the library search path ``LD_LIBRARY_PATH``
(whose absolute directories bubblewrap binds read-only) and the ROCm root variables ``ROCM_HOME``, ``CUDA_HOME``,
``ROCM_PATH`` and ``HIP_PATH`` (:data:`~hyperloom.measure.runner.native.recipes.CHILD_PASSED_ENV_NAMES`; they are read,
not bound, and resolve under the image's system roots), and reads back only what the child staged: its record, as untrusted data, and its output files, which the
store copies by hash. The service then signs (:func:`~hyperloom.measure.
runner.native.service.ensure_build`).

:func:`local_isolation` is the minimal local isolation, the first of two tiers that works on this host:

1. The unprivileged user 65534, to whom the scratch directory is given, so the compile can read neither the signing key
   nor any credential of this user, in a network namespace of its own (no egress) where the host lets this process make
   one (``unshare --net`` needs a capability many pods do not have) (:data:`ISOLATION_UID_NETNS`, else
   :data:`ISOLATION_UID`). A host whose user namespace does not map 65534 (one that maps only its root) cannot take
   this tier: ``setpriv`` cannot become 65534 there, and under a fakeroot preload it would seem to while the compile ran
   as root (:func:`account_problem`).
2. Else a bubblewrap sandbox (:func:`compile_policy`, :data:`ISOLATION_BWRAP_NETNS`) as this process's own user, which
   starts from an empty root: only the work directory is writable, the toolchain, the image's packages and the tree the
   child imports from are read-only, the signing key and this user's credential locations do not exist inside (a
   directory a bound tree holds is masked, a file left out of it), and it has a network of its own (loopback only).
   This tier is offered where bubblewrap's probe passes and it also starts a sandbox with a network of its own
   (:func:`compile_bwrap`).

Which one a build got is the ``isolation`` entry of its record's toolchain, written by this process, never by the
child. A host where neither works builds nothing: the build fails as the machine's (``BuildInfraError``), naming both
reasons (:class:`Unisolated`). A remote build pool is another
:class:`~hyperloom.measure.runner.native.service.Build` behind the same ``runner(inputs)`` seam.

A compile also must not slow a measurement running on the same host: every compile runs at the lowest CPU priority
(``nice -n 19``), and, where the site names the CPUs compiles may use (``HYPERLOOM_BUILD_CPUS``, :func:`build_cpus`),
only on those (``taskset``), which the record's ``build_cpus`` entry names (:class:`ChildInterpreter`).

The child imports the builder from the tree this process runs from (``source``), not from whatever ``hyperloom`` the
interpreter's environment has installed, so an environment installed from an older tree cannot compile with old code; a
child that resolves the builder elsewhere refuses to run.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

from hyperloom.common.isolation.bwrap import SYSTEM_ROOTS, BwrapPolicy, BwrapPolicyError
from hyperloom_common.checkout import import_roots
from hyperloom_common.cpu_list import cpu_list, runnable_cpus

from hyperloom.common.isolation.agent_isolation import BwrapIsolation, NoIsolation, bwrap_isolation
from hyperloom.common.isolation.confinement import (
    Confinement,
    credential_paths,
    is_credential_location,
    toolchain_paths,
)
from hyperloom.common.id_map import unmapped_ids
from hyperloom.measure import fsafe
from hyperloom.measure.compile import BlobStore
from hyperloom.measure.docs import DocumentError, Reader, parse_json_object, string_map
from hyperloom.measure.jit.native.config import BuildStoreConfigError
from hyperloom.measure.jit.native.key import BuildInputs
from hyperloom.measure.jit.native.record import COMPILE_ENV_PREFIX, FAILED, READY, OutputFile
from hyperloom.measure.jit.native.store import BuildInfraError
from hyperloom.measure.jit.store import SnapshotInvalid, read_bounded
from hyperloom.measure.runner.native.builder import LaidTree, children_cpu_seconds
from hyperloom.measure.runner.native.planning import NativePlanner, PlannedBuild
from hyperloom.measure.runner.native.process_group import run_in_group
from hyperloom.measure.runner.native.recipes import confined_environment
from hyperloom.measure.runner.native.service import Build, Staged

__all__ = [
    "BESIDE_SOURCE",
    "BUILD_CPUS_ENV",
    "BUILD_CPUS_KEY",
    "ChildInterpreter",
    "ISOLATION_BWRAP_NETNS",
    "ISOLATION_KEY",
    "ISOLATION_UID",
    "ISOLATION_UID_NETNS",
    "JOB_FILE",
    "SOURCE_ROOT",
    "STAGED_FILE",
    "IsolatedBuilds",
    "Isolation",
    "Unisolated",
    "account_problem",
    "build_cpus",
    "compile_bwrap",
    "compile_policy",
    "job_document",
    "local_isolation",
    "staged_record",
    "unisolated",
]

JOB_FILE = "job.json"
STAGED_FILE = "staged.json"
NOBODY = 65534
#: The toolchain entry of a build's record that says how its compile was isolated, and the levels it names.
ISOLATION_KEY = "isolation"
ISOLATION_UID_NETNS = "uid+netns"
ISOLATION_UID = "uid"
ISOLATION_BWRAP_NETNS = "bwrap+netns"
#: The CPUs every compile is pinned to, as ``taskset -c`` takes them (``0-31``, ``0-15,64-79``); unset: any.
BUILD_CPUS_ENV = "HYPERLOOM_BUILD_CPUS"
#: The toolchain entry of a build's record that names the CPUs its compile was pinned to.
BUILD_CPUS_KEY = "build_cpus"
_LOWEST_PRIORITY = "19"
#: The level of a stand-in that runs the compile as this process's own user (a test's; never a deployment's).
_NOT_ISOLATED = "none"
#: The directory this process imports ``hyperloom`` from: the child imports the builder from the same tree. It is
#: told by this file's own place, which is this package's whatever importing the package's name gives.
SOURCE_ROOT = Path(__file__).resolve().parents[4]
#: The other directories this process imports the app's packages from: the builder imports from them too. None
#: where the packages are side by side.
BESIDE_SOURCE = import_roots(Path(__file__).resolve().parents[3])[1:]
_PROBE_TIMEOUT_SEC = 10
#: What the child runs under ``python -I``: the builder of ``argv[1]``'s tree, refused if it resolves anywhere else.
_CHILD_BOOTSTRAP = """\
import sys
from pathlib import Path
source = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(source))
from hyperloom.measure.runner.native import child
if not Path(child.__file__).resolve().is_relative_to(source):
    sys.exit(f"the build child resolved the builder to {child.__file__}, not to the tree under test {source}")
sys.exit(child.main(sys.argv[2:]))
"""
#: The same for a tree that keeps what the builder imports in other directories too: ``argv[2]`` names them, joined
#: as an import path is, and they follow the builder's own.
_CHILD_BOOTSTRAP_BESIDE = """\
import os
import sys
from pathlib import Path
source = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(source), *sys.argv[2].split(os.pathsep)]
from hyperloom.measure.runner.native import child
if not Path(child.__file__).resolve().is_relative_to(source):
    sys.exit(f"the build child resolved the builder to {child.__file__}, not to the tree under test {source}")
sys.exit(child.main(sys.argv[3:]))
"""
_WORK = "work"
_MARGIN_SEC = 300
_STDERR_TAIL = 500
_INFRA = "infra"
#: The job is read by the compile alone, which owns it once the work directory is given to it (:func:`_give`).
_JOB_MODE = 0o600
#: The permission another user needs to reach a directory below one: search, not read.
_PASS_THROUGH = stat.S_IXOTH
#: All of ``/sys`` a compile reads under bubblewrap: the CPU tree (how many CPUs it may use), nothing of the GPUs.
_COMPILE_SYS = (Path("/sys/devices/system/cpu"),)


@dataclass(frozen=True)
class Isolation:
    """How a compile is cut off from this process: ``prefix`` starts it, as ``uid`` (``None``: this process's own, which
    a test's stand-in may use and a deployment must not, unless ``bwrap`` sandboxes it); ``level`` is what its record
    says of it (:data:`ISOLATION_KEY`). With ``bwrap`` the compile runs in that bubblewrap's sandbox
    (:func:`compile_policy`) instead of under ``prefix``."""

    prefix: tuple[str, ...]
    uid: int | None
    level: str = _NOT_ISOLATED
    bwrap: BwrapIsolation | None = None


@dataclass(frozen=True)
class Unisolated:
    """No tier can isolate a compile on this host: ``why`` names both tiers' reasons, as the choice found them."""

    why: str


def build_cpus(environ: Mapping[str, str]) -> str:
    """The CPUs ``HYPERLOOM_BUILD_CPUS`` pins every compile to; ``""`` when it names none.

    Raises:
        BuildStoreConfigError: It names something other than a CPU list ``taskset -c`` takes, or a CPU a compile
            cannot run on here.
    """
    named = environ.get(BUILD_CPUS_ENV, "").strip()
    if not named:
        return ""
    try:
        cpus = cpu_list(named)
    except ValueError as exc:
        raise BuildStoreConfigError(f"{BUILD_CPUS_ENV}: {exc}") from None
    absent = sorted(set(cpus) - runnable_cpus(cpus))
    if absent:
        raise BuildStoreConfigError(
            f"{BUILD_CPUS_ENV}: {named!r} names {len(absent)} CPU(s) a compile cannot run on here, the lowest "
            f"CPU {absent[0]}"
        )
    return named


def private_network(unshare: str) -> bool:
    """Whether this process can start a process in a network namespace of its own: ``unshare --net true`` is run once."""
    try:
        done = subprocess.run(
            [unshare, "--net", "--", "true"], capture_output=True, timeout=_PROBE_TIMEOUT_SEC, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def account_problem() -> str | None:
    """Why this host cannot run a compile as user 65534: this process is not root, has no ``setpriv``, or its user
    namespace does not map 65534 (``setpriv`` would fail there, or under a fakeroot preload seem to succeed and leave the
    compile running as root); ``None`` when it can."""
    euid = os.geteuid()
    if euid != 0:
        return f"it runs as uid {euid}, not root, and only root can compile as user {NOBODY}"
    if shutil.which("setpriv") is None:
        return f"setpriv (util-linux) is not on PATH, and the compile runs as user {NOBODY} through it"
    unmapped = unmapped_ids((NOBODY,), (NOBODY,))
    if unmapped is not None:
        return (
            f"{unmapped}: setpriv cannot become user {NOBODY} there, and under a fakeroot preload it would seem to "
            "while the compile ran as root"
        )
    return None


def unisolated(account: str, bwrap: NoIsolation) -> str:
    """The reasons a compile can be isolated neither as user 65534 (``account``) nor under bubblewrap (``bwrap``)."""
    return f"it can compile neither as user {NOBODY} ({account}) nor under bubblewrap ({bwrap.why})"


def own_network_problem(found: BwrapIsolation) -> NoIsolation | None:
    """Why ``found`` cannot start a sandbox with a network of its own, which every compile has (its probe's canary
    keeps the host's network, so a host that allows no new network namespace passes it); ``None`` when it can.
    ``transient`` where it gave no answer in time."""
    policy = BwrapPolicy(read_only=SYSTEM_ROOTS, own_network=True, die_with_parent=True)
    said = f"bubblewrap ({found.shown}) with a network of its own"
    try:
        done = subprocess.run(
            policy.argv(found.probe, ["true"]),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env={"PATH": os.environ.get("PATH", os.defpath)},
            timeout=_PROBE_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return NoIsolation((f"{said}: no answer in {_PROBE_TIMEOUT_SEC} s",), transient=True)
    except (OSError, BwrapPolicyError) as exc:
        return NoIsolation((f"{said}: {exc}",))
    if done.returncode == 0:
        return None
    lines = [line.strip() for line in done.stderr.splitlines() if line.strip()]
    return NoIsolation((f"{said}: {lines[-1] if lines else f'bubblewrap exited {done.returncode}'}",))


def compile_bwrap() -> BwrapIsolation | NoIsolation:
    """The compile's bubblewrap: :func:`~hyperloom.common.isolation.agent_isolation.bwrap_isolation`, where it also starts a
    sandbox with a network of its own (:func:`own_network_problem`); else :class:`NoIsolation` naming why,
    ``transient`` where a probe gave no answer in time."""
    found = bwrap_isolation()
    if isinstance(found, NoIsolation):
        return found
    return own_network_problem(found) or found


def local_isolation(network_probe: Callable[[str], bool] = private_network) -> Isolation | Unisolated:
    """User 65534 (``setpriv``), in a network namespace of its own (``unshare --net``) where ``network_probe`` finds the
    host lets this process make one; else, where this host cannot change the user (:func:`account_problem`), a
    bubblewrap sandbox with a network of its own where :func:`compile_bwrap` finds one (its ``notes`` say why not as
    65534); :class:`Unisolated` naming both reasons when neither works."""
    setpriv = shutil.which("setpriv")
    account = account_problem()
    if setpriv is None or account is not None:
        found = compile_bwrap()
        if isinstance(found, NoIsolation):
            return Unisolated(unisolated(account or "setpriv (util-linux) is not on PATH", found))
        noted = replace(found, notes=(f"compiling as user {NOBODY}: {account}",))
        return Isolation((), None, ISOLATION_BWRAP_NETNS, noted)
    drop = (setpriv, f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups", "--no-new-privs", "--")
    unshare = shutil.which("unshare")
    if unshare is not None and network_probe(unshare):
        return Isolation((unshare, "--net", "--", *drop), NOBODY, ISOLATION_UID_NETNS)
    return Isolation(drop, NOBODY, ISOLATION_UID)


@dataclass(frozen=True)
class ChildInterpreter:
    """What runs the build child: ``python`` under ``-I``, importing the builder from ``source`` (by default this process's
    own interpreter and the tree it runs from), at the lowest CPU priority and, when ``cpus`` names any (the site's
    build CPUs, :func:`build_cpus`), only on those. ``beside`` names the other directories the builder imports from,
    after its own (by default this process's; none where the app's packages are side by side)."""

    python: str = sys.executable
    source: Path = SOURCE_ROOT
    cpus: str = ""
    beside: tuple[Path, ...] = BESIDE_SOURCE

    def command(self, work: Path) -> list[str]:
        """The child's command line for the laid tree in ``work``.

        Raises:
            BuildInfraError: ``nice``, or ``taskset`` where there are CPUs to pin to, is not on ``PATH``.
        """
        program = [_CHILD_BOOTSTRAP, str(self.source)]
        if self.beside:
            program = [_CHILD_BOOTSTRAP_BESIDE, str(self.source), os.pathsep.join(map(str, self.beside))]
        return [*_cpu_prefix(self.cpus), self.python, "-I", "-c", *program, str(work)]


def compile_policy(work: Path, child: ChildInterpreter, laid: LaidTree, environ: Mapping[str, str]) -> BwrapPolicy:
    """The bubblewrap sandbox of the compile of ``laid`` in ``work`` by ``child``, whose environment is ``environ``.

    Writable: ``work`` alone. Read-only: what running the child's interpreter and the image's (which runs the build)
    needs under ``environ`` (:func:`~hyperloom.common.isolation.confinement.toolchain_paths`: the system roots, this process's
    interpreter's prefixes (the child's by default), the import path of the first ``python3`` on ``PATH``, every
    ``PATH`` entry, and each interpreter's own directory), the tree the child imports the builder from, the image's
    packages and the upstream build directory where they are not laid in ``work`` (:func:`_laid_in`: a farm's are,
    and the bind of ``work`` shows them), the image's directories the laid tree links into (``laid.linked``), and the
    operator's directories the recipe names (``laid.recipe.reads``).
    ``/sys`` is only the CPU tree, ``/dev`` only the base nodes (``/dev/null`` and the like, no GPU), and the network is
    its own (loopback only). Every credential location of this process and the files it registers (the signing key
    among them) is absent: where a bound tree holds it, a directory is masked and a file left out of the tree, bound
    entry by entry (:func:`~hyperloom.common.isolation.confinement.credential_paths`).

    ``--die-with-parent`` is kept on whatever thread starts the compile: that thread waits for it, so it cannot end
    first, and only that flag lets a timeout's kill of bubblewrap end the sandbox, which runs in a session of its own.

    Raises:
        BwrapPolicyError: A path the compile reads is reached through ``work``, which the compile writes (one named
            below ``work`` that a link there points elsewhere is such a path), or a directory the recipe names is a
            credential location itself (a home, ``~/.ssh``), which no mask could hide.
    """
    logins = [path for path in laid.recipe.reads if is_credential_location(path, environ)]
    if logins:
        raise BwrapPolicyError([f"{path} is a credential location, which its bind would show whole" for path in logins])
    writable = (work,)
    readable = (
        *toolchain_paths(environ, child.python, writable=writable),
        *toolchain_paths(environ, laid.machine.python, writable=writable),
        child.source,
        *child.beside,
        *(path for path in (laid.image_root, laid.tracked) if not _laid_in(work, path)),
        *laid.linked,
        *laid.recipe.reads,
    )
    masked = credential_paths(environ, allowed=(*readable, *writable), writable=writable)
    confinement = Confinement(
        writable=writable, readable=readable, masked=masked, sys_paths=_COMPILE_SYS, own_network=True
    )
    return replace(confinement.policy(chdir=work), die_with_parent=True)


def _laid_in(work: Path, path: Path) -> bool:
    """Whether ``path`` is part of the tree laid in ``work``: named below it and resolving below it, so the writable bind
    of ``work`` shows it as it is. Resolving it follows only what this process laid (nothing of the candidate has run in
    ``work`` yet), and binds nothing either way: one that resolves elsewhere stays in the read-only set, which refuses
    it."""
    named, real = Path(os.path.normpath(path)), Path(os.path.realpath(path))
    return named.is_relative_to(os.path.normpath(work)) and real.is_relative_to(os.path.realpath(work))


def job_document(laid: LaidTree, factory: str) -> dict[str, Any]:
    """What the child needs to compile ``laid``: the recipe by the factory that makes it and the operator's configure arguments
    it carries, and the laid tree's facts."""
    machine = laid.machine
    return {
        "factory": factory,
        "configure_args": list(laid.recipe.configure_args),
        "machine": {
            "image_digest": machine.image_digest,
            "builder_image_digest": machine.builder_image_digest,
            "gfx_arch": machine.gfx_arch,
            "python": machine.python,
        },
        "tracked": str(laid.tracked),
        "image_root": str(laid.image_root),
        "laid": sorted(laid.laid),
        "environment": dict(laid.environment),
        "upstream_ref": laid.upstream_ref,
    }


class IsolatedBuilds:
    """``runner(inputs) -> Build`` for :class:`~hyperloom.toolbox.store_builds.StoreBuildDriver` (see the
    module). ``isolation`` is how every compile is isolated, or what chooses it at each build (such as
    :func:`local_isolation` for a session that found none at its start: a bubblewrap whose probe gave no answer in time
    may answer later); :class:`Unisolated` refuses every build, naming its reasons; ``factories`` name each component's recipe factory as ``module:function``; ``child`` says what
    runs the child."""

    def __init__(
        self,
        planner: NativePlanner,
        blobs: BlobStore,
        isolation: Isolation | Unisolated | Callable[[], Isolation | Unisolated],
        factories: Mapping[str, str],
        child: ChildInterpreter = ChildInterpreter(),
    ) -> None:
        self._planner, self._blobs, self._isolation = planner, blobs, isolation
        self._factories, self._child = factories, child

    def __call__(self, inputs: BuildInputs) -> Build:
        return partial(self._build, self._planner.planned(inputs))

    def _build(self, planned: PlannedBuild, scratch: Path) -> Staged:
        isolation = self._isolation() if callable(self._isolation) else self._isolation
        if isinstance(isolation, Unisolated):
            raise BuildInfraError(f"this host cannot isolate a native build: {isolation.why}; nothing was compiled")
        work = Path(scratch) / _WORK
        work.mkdir()
        laid = planned.lay(self._blobs, work)
        _write_job(work, job_document(laid, self._factories[laid.recipe.component]))
        command, env = self._command(isolation, work, laid)
        started, cpu_before = time.monotonic(), children_cpu_seconds()
        try:
            done = run_in_group(
                command, cwd=work, env=env, capture_output=True, text=True, timeout=laid.recipe.budget_sec + _MARGIN_SEC
            )
        except subprocess.TimeoutExpired:
            raise BuildInfraError(f"the build runner of {laid.recipe.component} did not end in time") from None
        timing = (children_cpu_seconds() - cpu_before, time.monotonic() - started)
        if done.returncode != 0:
            tail = done.stderr.strip()[-_STDERR_TAIL:]
            raise BuildInfraError(f"the build runner exited {done.returncode}: {tail}")
        staged = staged_record(work, timing)
        toolchain = _service_toolchain(staged.toolchain, laid, isolation.level, self._child.cpus)
        return replace(staged, toolchain=toolchain)

    def _command(self, isolation: Isolation, work: Path, laid: LaidTree) -> tuple[list[str], dict[str, str]]:
        """The child's command line under ``isolation`` and its environment; the work directory is given to the
        compile's user first, when it has one of its own."""
        env, command = confined_environment(work), self._child.command(work)
        if isolation.bwrap is None:
            if isolation.uid is not None:
                _give(work, isolation.uid)
            return [*isolation.prefix, *command], env
        try:
            return compile_policy(work, self._child, laid, env).argv(isolation.bwrap.probe, command), env
        except BwrapPolicyError as refused:
            raise BuildInfraError(f"bubblewrap cannot sandbox this compile: {refused}; nothing was compiled") from None


def _cpu_prefix(cpus: str) -> list[str]:
    """``nice`` to the lowest priority, behind ``taskset`` to ``cpus`` when there are any; the machine's failure when
    either tool is missing, since the compile would contend with the measurement it must not slow."""
    tools = ("taskset", "nice") if cpus else ("nice",)
    found = {tool: shutil.which(tool) for tool in tools}
    missing = [tool for tool, path in found.items() if path is None]
    if missing:
        raise BuildInfraError(f"{', '.join(missing)} is not on PATH, and a compile runs under it; nothing was compiled")
    prefix = [str(found["nice"]), "-n", _LOWEST_PRIORITY]
    return [str(found["taskset"]), "-c", cpus, *prefix] if cpus else prefix


def _service_toolchain(child: Mapping[str, str], laid: LaidTree, level: str, cpus: str) -> dict[str, str]:
    """The record's toolchain: the child's facts, less any it wrote under the names this process writes (the variables of
    the compile, its isolation and the CPUs it was pinned to), which a compile running candidate code must not be able
    to claim."""
    own = {f"{COMPILE_ENV_PREFIX}{name}": value for name, value in laid.environment.items()}
    kept = {
        name: value
        for name, value in child.items()
        if not name.startswith(COMPILE_ENV_PREFIX) and name not in (ISOLATION_KEY, BUILD_CPUS_KEY)
    }
    return {**kept, **own, ISOLATION_KEY: level, **({BUILD_CPUS_KEY: cpus} if cpus else {})}


def _write_job(work: Path, job: Mapping[str, Any]) -> None:
    descriptor = os.open(work / JOB_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, _JOB_MODE)
    with os.fdopen(descriptor, "w", encoding="utf-8") as out:
        json.dump(job, out)


def _give(work: Path, uid: int) -> None:
    """Make ``work`` and everything below it the compile user's, links included (never followed), and let that user pass
    through the scratch directory above it (which the service made private to itself) without listing or reading it."""
    scratch = work.parent
    os.chmod(scratch, stat.S_IMODE(os.stat(scratch).st_mode) | _PASS_THROUGH)
    os.lchown(work, uid, uid)
    for directory, names, files in os.walk(work):
        for name in (*names, *files):
            os.lchown(os.path.join(directory, name), uid, uid)


def staged_record(work: Path, timing: tuple[float, float]) -> Staged:
    """What the child staged, read as untrusted data: a record in the schema, never a link; the time is this process's
    own measurement of the child, not the child's word."""
    root_fd = fsafe.open_root(work)
    try:
        document = parse_json_object(read_bounded(root_fd, STAGED_FILE), what="staged build")
    except (SnapshotInvalid, DocumentError) as exc:
        raise BuildInfraError(f"the build runner staged nothing readable: {exc}") from None
    finally:
        os.close(root_fd)
    reader = Reader(document, "staged")
    try:
        infra = reader.optional(_INFRA)
        if infra is not None:
            raise BuildInfraError(f"the build runner failed: {str(infra)[:_STDERR_TAIL]}")
        status = str(reader.choice("status", (READY, FAILED)))
        staged = Staged(
            status=status,
            outputs=reader.sequence("outputs", OutputFile.from_document),
            toolchain=dict(reader.section("toolchain", string_map)),
            cpu_seconds=timing[0],
            wall_seconds=timing[1],
            log=reader.string("log"),
            staging=work,
            failure=reader.string("failure"),
        )
        reader.done()
    except DocumentError as exc:
        raise BuildInfraError(f"the build runner staged a record outside the schema: {exc}") from None
    return staged

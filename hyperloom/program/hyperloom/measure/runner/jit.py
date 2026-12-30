# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The runner's side of the shared compiled-code cache: from the instruction sheet to what the test's servers compile with.

The sheet fixes what the compilers build from: the image, the GPU, the patch laid over the framework, the tuned tables
and the environment of the server. :func:`jit_setup` reads those facts once for the test: the environment of each
point's server, the aiter those servers import with the prebuilt modules of the image they may not be given
(:class:`ServerAiter`), and, where a cache is configured, the key of each kind (:mod:`hyperloom.measure.jit.key`) and
the :class:`~hyperloom.measure.jit.session.JitCacheSession` the backend seeds and harvests. The test's own aiter JIT
directory (``own_jit``) and the watchdog of a server that rebuilds modules (``rebuild_watchdog``) are decided from the
same facts, so the three never disagree on which modules are stale.

Nothing of the cache is a reason for a test to fail: a fact that cannot be read switches the kind that needs it off,
with a note, and the test builds cold. The one refusal is a test that patches aiter's ``csrc`` or ``hsa`` and cannot be
given a JIT directory of its own, because the image's prebuilt modules would be what it measures.

``HYPERLOOM_JIT_CACHE`` names the store the runner reads directly, on the store's own machine (the local toolbox).
Without it there is no cache.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

from hyperloom.common.aiter_layout import image_aiter_meta
from hyperloom.common.outside_facts import AITER_META_DIR_ENV, AITER_META_WHEEL_DIR
from hyperloom.measure.failures import PREFLIGHT_MISMATCH, SPEC_REJECTED
from hyperloom.measure.farm import (
    Farm,
    FarmError,
    load_point,
    locate_package,
    patches_aiter_sources,
    server_environment,
    server_python,
)
from hyperloom.measure.framework.table_modules import file_identity, stale_table_modules
from hyperloom.measure.framework.tables import AITER_VARIABLE_PREFIX
from hyperloom.measure.jit.builds import BuildLog, scan_builds, server_logs
from hyperloom.measure.jit.key import (
    AITER_PACKAGE,
    REBUILD_VARIABLE,
    Machine,
    aiter_key,
    build_surface,
    extended_key,
    flydsl_covers,
    flydsl_key,
    scan_env_names,
    touches_build_surface,
    tree_identity,
    triton_key,
    without_card_arch,
)
from hyperloom.measure.jit.modules import (
    SourceTree,
    Touched,
    build_env_names,
    config_path,
    env_touched_entries,
    prebuilt_names,
    read_config,
    touched_entries,
    touched_modules,
)
from hyperloom.measure.jit.native.config import BuildStoreConfigError, store_from_environment
from hyperloom.measure.jit.native.laying import NativeLayError, SheetBuilds, sheet_builds
from hyperloom.measure.jit.native.needs import PACKAGE_ROOT
from hyperloom.measure.jit.native.record import COMPILE_ENV_PREFIX, BuildRecord
from hyperloom.measure.jit.prewarmed import unlike_prewarmed
from hyperloom.measure.jit.session import GivenModules, JitCacheSession, KindPlan, files_below
from hyperloom.measure.jit.store import DirJitStore
from hyperloom.measure.jit_kinds import AITER_CPP, AITER_JIT, FLYDSL, TRITON, CacheKind
from hyperloom.measure.runner.hardware import GpuFacts
from hyperloom.measure.runner.service import RunnerFailure
from hyperloom.measure.spec import EnvRoot, MeasurementSpec
from hyperloom.rounds.runtime_environment import FRAMEWORK_PYTHON_ENV

__all__ = [
    "JIT_CACHE_ENV",
    "STAGING_DIR",
    "JitSetup",
    "ServerAiter",
    "Surroundings",
    "card_arch",
    "interpreter_identity",
    "jit_setup",
    "server_aiter",
    "server_builds",
    "server_environments",
]

JIT_CACHE_ENV = "HYPERLOOM_JIT_CACHE"
STAGING_DIR = "jit-cache"
_PYTHONPATH = "PYTHONPATH"
_DIRECTORY = "dir"
_MODULE_SUFFIX = ".so"
#: The directory of the aiter package that holds its builder, its module config and its prebuilt modules.
_JIT = "jit"
#: Where below aiter's package the image keeps FlyDSL's compiled launches of aiter's own kernels: aiter points FlyDSL there
#: when nothing else names a directory (``aiter/__init__.py``).
_FLYDSL_PREBUILT = (_JIT, "flydsl_cache")
#: How a note names the cache of each kind.
_CACHE_OF = {
    TRITON.name: "Triton's cache",
    FLYDSL.name: "FlyDSL's cache",
    AITER_JIT.name: "aiter's caches",
    AITER_CPP.name: "aiter's caches",
}
_NEEDS_JIT_DIR = (
    "the patch changes aiter's csrc or hsa, which is measured only by building the modules it touches in the test's own "
    "aiter JIT directory, and this runner cannot give one: {why}"
)


@dataclass(frozen=True)
class Surroundings:
    """What the runner has besides the sheet: its environment, where a test's own cache directories and its staged
    contribution go, how to read a blob of the sheet, and where to leave notes."""

    environ: Mapping[str, str]
    private_root: Path
    staging: Path
    read_blob: Callable[[str], bytes]
    notes: list[str]


@dataclass(frozen=True)
class ServerAiter:
    """The aiter the test's servers import, and the prebuilt modules of the image they may not be given.

    ``servers`` is the environment of each point's server, ``image`` the aiter package the image ships and ``package``
    the one the servers import: the farm's when it rebuilds aiter, else the image's. ``config`` is the module config of
    ``package``, ``None`` when it cannot be read. ``stale`` are its entries whose module a server would build otherwise
    than the image's prebuilt one: its tuned tables differ from the image's
    (:func:`~hyperloom.measure.framework.table_modules.stale_table_modules`), it sets a build variable the entry reads
    otherwise than the runner has it (:func:`~hyperloom.measure.jit.modules.env_touched_entries`), or hyperloom's
    prewarm built the module under other variables (:func:`~hyperloom.measure.jit.prewarmed.unlike_prewarmed`). None is
    stale when the config cannot be read: the image's modules are then what the server would have loaded anyway.
    """

    servers: tuple[Mapping[str, str], ...]
    image: Path
    package: Path
    config: Mapping[str, Any] | None
    stale: frozenset[str]

    def stale_prebuilt(self) -> frozenset[str]:
        """The stale entries with the image's prebuilt modules that follow them: the names a JIT directory of the test
        must not link from the image."""
        if not self.stale:
            return frozenset()
        return touched_entries(self.stale, self.config or {}, prebuilt_names(self.image)).names


@dataclass(frozen=True)
class JitSetup:
    """What one test's servers compile with: its use of the shared cache (``None`` when none is configured or usable)
    and the aiter they import (``None`` when the server's interpreter has none)."""

    session: JitCacheSession | None
    aiter: ServerAiter | None

    @property
    def rebuilt(self) -> frozenset[str]:
        """The aiter modules a server of the test builds when it first calls them: the entries its tuned tables or
        build variables make stale, and the modules the patch touches that no CPU build gives the test."""
        stale = self.aiter.stale if self.aiter is not None else frozenset()
        built = self.session.built_by_server if self.session is not None else frozenset()
        return stale | built


@dataclass(frozen=True)
class _ModuleBuild:
    """The signed record of a CPU build of aiter's modules, and how to copy its files out of the store."""

    record: BuildRecord
    lay: Callable[[Path], None]


@dataclass(frozen=True)
class _Test:
    """The facts the plans of a test's kinds are made of, read once."""

    spec: MeasurementSpec
    machine: Machine
    servers: tuple[Mapping[str, str], ...]
    farm: Farm | None
    python: str
    around: Surroundings
    aiter: ServerAiter | None
    #: The CPU build of aiter's touched modules the sheet names, proven.
    modules: _ModuleBuild | None


def card_arch(spec: MeasurementSpec, gpu: GpuFacts | None) -> str | None:
    """The architecture of the card the test runs on: the one the card reports, else that of the sheet's card."""
    if gpu is not None:
        return gpu.card.gfx
    return spec.hardware.card.gfx if spec.hardware.card is not None else None


def server_environments(
    configs: Iterable[Mapping[str, Any]], environ: Mapping[str, str], unset: Collection[str], sheet: Mapping[str, str]
) -> list[dict[str, str]]:
    """The environment the server of each point (``configs``, the points' YAML) is launched with: ``environ`` without
    what the sheet unsets, then the sheet's process variables (``sheet``), then the point's own server environment."""
    inherited = {name: value for name, value in environ.items() if name not in unset}
    return [
        {**inherited, **sheet, **{str(name): str(value) for name, value in server_environment(config).items()}}
        for config in configs
    ]


def server_aiter(
    servers: tuple[Mapping[str, str], ...],
    farm: Farm | None,
    around: Surroundings,
    python: str,
    gfx_arch: str | None,
) -> ServerAiter | None:
    """The aiter the servers with the environments ``servers`` import through ``python``, with the modules of the
    image that are stale for them; ``None`` when ``python`` has no aiter.

    The runner's environment (``around.environ``) is what the servers inherit, before the sheet's own variables: the
    environment the image's prebuilt modules stand for. ``gfx_arch`` is the card's architecture, when known
    (``GPU_ARCHS`` naming it makes nothing stale).
    """
    environ = around.environ
    try:
        image = locate_package(AITER_PACKAGE, python, around.private_root.parent)
    except FarmError:
        return None
    package = farm.site / AITER_PACKAGE if farm is not None and AITER_PACKAGE in farm.packages else image
    try:
        config = read_config(config_path(package))
    except (OSError, ValueError):
        return ServerAiter(servers, image, package, None, frozenset())
    stale = (
        stale_table_modules(config, image, package, servers)
        | env_touched_entries(config, servers, environ, gfx_arch)
        | unlike_prewarmed(image / _JIT, servers, gfx_arch)
    )
    return ServerAiter(servers, image, package, config, stale)


def jit_setup(
    spec: MeasurementSpec, points: list[Path], farm: Farm | None, gpu: GpuFacts | None, around: Surroundings
) -> JitSetup:
    """What this test's servers compile with; its session is ``None`` when no cache is configured or the card's
    architecture is not known (a note says so when a cache is configured).

    A test that patches aiter's ``csrc`` or ``hsa`` cannot run without the aiter kind: the image's prebuilt modules would
    be what runs. It is refused (``preflight_mismatch``) when this runner cannot give the test its own JIT directory,
    unless the test rebuilds every module itself (``AITER_REBUILD``).
    """
    needs_jit_dir = patches_aiter_sources(spec.environment.roots)
    root = around.environ.get(JIT_CACHE_ENV, "").strip()
    arch = card_arch(spec, gpu)
    if needs_jit_dir and (not root or arch is None):
        why = f"{JIT_CACHE_ENV} is not set" if not root else "the GPU architecture is not known"
        raise RunnerFailure(PREFLIGHT_MISMATCH, _NEEDS_JIT_DIR.format(why=why))
    configs = [load_point(path) for path in points]
    servers = tuple(server_environments(configs, around.environ, spec.unset_envs, spec.process_env))
    python = server_python(configs[0])
    if not root or arch is None:
        if root:
            around.notes.append("jit cache: the GPU architecture is not known, so the compiled-code cache is not used")
        return JitSetup(None, server_aiter(servers, farm, around, python, arch))
    modules = _module_build(spec, around)
    aiter = server_aiter(servers, farm, around, python, arch)
    machine = Machine(spec.image.digest, arch, spec.hardware.gpu_type, None)
    test = _Test(spec, machine, servers, farm, python, around, aiter, modules)
    plans, disabled = _plans(test, {*spec.process_env, *map(str, server_environment(configs[0]))})
    if (
        needs_jit_dir
        and not any(plan.kind is AITER_JIT for plan in plans)
        and not build_surface((), servers[0], {}).rebuild
    ):
        raise RunnerFailure(PREFLIGHT_MISMATCH, _NEEDS_JIT_DIR.format(why=disabled[AITER_JIT.name]))
    store = DirJitStore(Path(root))
    return JitSetup(
        JitCacheSession(store, plans, private_root=around.private_root, staging=around.staging, disabled=disabled),
        aiter,
    )


def _module_build(spec: MeasurementSpec, around: Surroundings) -> _ModuleBuild | None:
    """The CPU build of aiter's modules the sheet names for its aiter package root, proven; ``None`` when it names none.

    Raises:
        RunnerFailure: ``spec_rejected`` when it names one for another package, or one this runner cannot prove.
    """
    roots = {root.id: root for root in spec.environment.roots}
    named = [ref for ref in spec.environment.builds if roots[ref.root_id].kind == PACKAGE_ROOT]
    if not named:
        return None
    foreign = [ref.root_id for ref in named if roots[ref.root_id].import_name != AITER_PACKAGE]
    if foreign:
        raise RunnerFailure(SPEC_REJECTED, f"{foreign[0]}: a package root whose modules no CPU build makes")
    try:
        store = store_from_environment(around.environ)
        builds = sheet_builds(tuple(named), store, spec.image.digest)
        record = builds.module_record(named[0].root_id)  # type: ignore[union-attr]  # sheet_builds refused None
    except (BuildStoreConfigError, NativeLayError) as exc:
        raise RunnerFailure(SPEC_REJECTED, str(exc)) from None
    return _ModuleBuild(record, partial(_fetch, builds, record))


def _fetch(builds: SheetBuilds, record: BuildRecord, directory: Path) -> None:
    try:
        builds.fetch(record, directory)
    except NativeLayError as exc:
        raise ValueError(str(exc)) from None


def _plans(test: _Test, sheet_sets: Collection[str]) -> tuple[list[KindPlan], dict[str, str]]:
    """The plan of each kind the test uses, and why each of the others is not used. ``sheet_sets`` are the variables the
    sheet sets in the first point's server: a kind whose directory it names itself keeps that directory."""
    disabled = {
        kind.name: f"the sheet sets {kind.env_var} itself"
        for kind in (TRITON, AITER_JIT, AITER_CPP, FLYDSL)
        if kind.env_var in sheet_sets
    }
    plans: list[KindPlan] = []
    if TRITON.name not in disabled:
        uncovered = _patched_files(test.spec.environment.roots)
        plans.append(_plan(test, TRITON, triton_key(test.machine), uncovered))
    if FLYDSL.name not in disabled:
        flydsl = _flydsl_plan(test)
        if isinstance(flydsl, str):
            disabled[FLYDSL.name] = flydsl
        else:
            plans.append(flydsl)
    aiter_kinds = [kind for kind in (AITER_JIT, AITER_CPP) if kind.name not in disabled]
    if aiter_kinds:
        found = _aiter_plans(test, aiter_kinds)
        if isinstance(found, str):
            disabled.update(dict.fromkeys((kind.name for kind in aiter_kinds), found))
        else:
            plans.extend(found)
    return plans, disabled


def _plan(test: _Test, kind: CacheKind, key: str, uncovered: list[tuple[str, str, str]], **own: Any) -> KindPlan:
    """The plan of ``kind`` under ``key``, with what only that kind has (``own``).

    Patched code ``key`` does not cover (``uncovered``: a file of a framework, aiter, Triton or FlyDSL package) runs in
    the server and can write files that other tests would then load, so what the test adds goes under a key of its own
    patch tree (:func:`~hyperloom.measure.jit.key.extended_key`), which only a test carrying the same files reads. A
    file the sheet deletes (blob ``""``) is part of the tree too: a test that deletes one ``key`` does not cover adds
    under its tree's key, never under ``key``. A directory attachment can hold code too (unlike a table), and no key
    names it: a test that carries one reads the cache and adds nothing.
    """
    if any(attachment.kind == _DIRECTORY for attachment in test.spec.attachments):
        reason = f"the test carries patched code that the key of {_CACHE_OF[kind.name]} does not cover"
        return KindPlan(kind, key, read_only=reason, **own)
    return KindPlan(kind, key, extended=extended_key(key, uncovered) if uncovered else None, **own)


def _patched_files(roots: Iterable[EnvRoot]) -> list[tuple[str, str, str]]:
    """The (package, path, blob) of every file the sheet lays over a package or deletes from it (blob ``""``)."""
    return [(root.import_name, e.path, e.blob or "") for root in roots for e in root.entries]


def _flydsl_plan(test: _Test) -> KindPlan | str:
    """FlyDSL's kind: keyed by the machine, the patches to what a launch is built from and the FlyDSL variables of every
    server. A launch is stored as a pickle, which runs code when it is loaded, so a test that runs any patched code adds
    its launches under a key of its own, as for Triton. The image's prebuilt launches of aiter's kernels are linked into
    the test's directory, which the redirected cache would hide.

    The reason the kind is not used when the image ships prebuilt launches none of which is in a layout the kind admits
    (a FlyDSL release whose layout this version does not know): redirecting the cache would hide them from the server, and
    nothing it compiled would be stored either, so aiter's own directory is left in place."""
    shipped = None if test.aiter is None else test.aiter.image.joinpath(*_FLYDSL_PREBUILT)
    prebuilt = shipped if shipped is not None and shipped.is_dir() else None
    launches = files_below(prebuilt) if prebuilt is not None else []
    if launches and not any(FLYDSL.admits(relative) for relative in launches):
        return (
            f"none of the {len(launches)} files of aiter's prebuilt FlyDSL launches (jit/flydsl_cache) is in a layout "
            f"this runner knows (FlyDSL 0.4.x or 0.5.x), so {FLYDSL.env_var} is left to aiter's default"
        )
    roots = test.spec.environment.roots
    covered = [
        (root.import_name, e.path, e.op, e.blob or "", e.mode or "")
        for root in roots
        for e in root.entries
        if flydsl_covers(root.import_name, e.path)
    ]
    key = flydsl_key(test.machine, tree_identity(covered, ()), test.servers)
    return _plan(test, FLYDSL, key, _patched_files(roots), prebuilt=prebuilt)


def _aiter_plans(test: _Test, kinds: list[CacheKind]) -> list[KindPlan] | str:
    """The plans of the aiter kinds, or the reason they cannot be used."""
    aiter, farm = test.aiter, test.farm
    if aiter is None:
        return "aiter cannot be imported by the server's interpreter"
    meta_dirs = [farm.aiter_meta] if farm is not None and farm.meta_patched and farm.aiter_meta else []
    names = scan_env_names([aiter.package, aiter.image], meta_dirs)
    if not names:
        return "no aiter build path was found in the package"
    environment = _build_environment(test.servers[0], farm)
    surface = build_surface(
        {*names, _PYTHONPATH, FRAMEWORK_PYTHON_ENV}, environment, _table_content(names, environment)
    )
    if surface.rebuild:
        return f"{REBUILD_VARIABLE} is set, so the test rebuilds what the cache would give"
    identity, uncovered = _tree(test, names)
    key = aiter_key(test.machine, identity, surface)
    touched = _touched(test, aiter)
    if isinstance(touched, str):
        return touched
    given = _given(test, aiter, environment, touched.names)
    modules = {"prebuilt": aiter.package / _JIT, "touched": touched.names, "given": given}
    return [_plan(test, kind, key, uncovered, **(modules if kind is AITER_JIT else {})) for kind in kinds]


def _build_environment(environment: Mapping[str, str], farm: Farm | None) -> dict[str, str]:
    """The server's environment with the places of the test's own farm left out, its place on ``PYTHONPATH`` and its copy
    of the meta directory: a path of this test's own is no input (the patched tree is, and the key holds that)."""
    result = dict(environment)
    own = {str(farm.site)} if farm is not None else set()
    if own and _PYTHONPATH in result:
        parts = [part for part in result.pop(_PYTHONPATH).split(os.pathsep) if part and part not in own]
        if parts:
            result[_PYTHONPATH] = os.pathsep.join(parts)
    if farm is not None and farm.aiter_meta is not None and result.get(AITER_META_DIR_ENV) == str(farm.aiter_meta):
        del result[AITER_META_DIR_ENV]
    return result


def _table_content(names: Iterable[str], environment: Mapping[str, str]) -> dict[str, str]:
    """For each tuned-table variable the server sets, the content of the files it names: what a code generator reads."""
    content = {}
    for name in sorted(name for name in names if name.startswith(AITER_VARIABLE_PREFIX) and environment.get(name)):
        content[name] = ":".join(file_identity(part) for part in environment[name].split(os.pathsep) if part)
    return content


def _tree(test: _Test, names: frozenset[str]) -> tuple[str, list[tuple[str, str, str]]]:
    """The identity of the aiter source tree the test builds from, and the patched files of other packages that it does
    not cover, deleted files among them (blob ``""``), each as (package, path, blob).

    The identity holds every entry the sheet lays over the aiter package and its meta directory, and the patched files
    of other packages that can change what aiter builds from inside the server
    (:func:`~hyperloom.measure.jit.key.touches_build_surface`). The rest cannot change the build, but the code in them
    runs in the server and can write into the cache.
    """
    overlay: list[tuple[str, ...]] = []
    touching: list[tuple[str, ...]] = []
    uncovered: list[tuple[str, str, str]] = []
    for root in test.spec.environment.roots:
        for entry in root.entries:
            laid = (entry.path, entry.op, entry.blob or "", entry.mode or "")
            if root.import_name == AITER_PACKAGE:
                overlay.append(laid)
            elif root.import_name == AITER_META_WHEEL_DIR:
                overlay.append((root.id, *laid))
            elif entry.op == "upsert" and entry.blob is not None and _touches_build(test, entry.blob, names):
                touching.append((root.import_name, entry.path, entry.blob))
            else:
                uncovered.append((root.import_name, entry.path, entry.blob or ""))
    return tree_identity(overlay, touching), uncovered


def _touches_build(test: _Test, blob: str, names: frozenset[str]) -> bool:
    return touches_build_surface(test.around.read_blob(blob).decode("utf-8", errors="replace"), names)


def _touched(test: _Test, aiter: ServerAiter) -> Touched | str:
    """The prebuilt modules the sheet's patch to aiter's sources or module config makes stale, with the ones the
    servers' tuned tables or build variables do (``aiter.stale``), or why that cannot be told. A table reaches the
    server through a variable it sets or through a rebuilt aiter package (its ``configs``); such a package is also how
    a patched module config reaches it."""
    patched = [
        entry.path
        for root in test.spec.environment.roots
        if root.import_name == AITER_META_WHEEL_DIR
        for entry in root.entries
    ]
    try:
        before = read_config(config_path(aiter.image))
        after = before if aiter.package == aiter.image else read_config(config_path(aiter.package))
    except (OSError, ValueError) as exc:
        tables = aiter.package != aiter.image or any(
            name.startswith(AITER_VARIABLE_PREFIX) and value.strip()
            for server in test.servers
            for name, value in server.items()
        )
        if not patched and not tables:
            return Touched()
        return f"the module config of aiter cannot be read ({type(exc).__name__}), so which modules the patch or the tables touch is not known"
    prebuilt = prebuilt_names(aiter.image)
    found = touched_modules(before, after, SourceTree(_meta_dir(test.farm, aiter.image)), patched, prebuilt)
    return found | touched_entries(aiter.stale, after, prebuilt)


def _meta_dir(farm: Farm | None, image: Path) -> Path:
    """The meta directory the test's aiter builds from: the farm's copy, else the image's."""
    return farm.aiter_meta if farm is not None and farm.aiter_meta else image_aiter_meta(image)


def _given(
    test: _Test, aiter: ServerAiter, environment: Mapping[str, str], touched: frozenset[str]
) -> GivenModules | None:
    """The touched modules the sheet's CPU build made that this server may load: built for this GPU, under the variables
    this server's build of them would read, from tables none of its variables change. Whatever is left out the server
    builds."""
    built = test.modules
    if built is None:
        return None
    names = frozenset(PurePosixPath(o.path).name.removesuffix(_MODULE_SUFFIX) for o in built.record.outputs) & touched
    config = aiter.config or {}
    variables = build_env_names(aiter.package, _meta_dir(test.farm, aiter.image), config, names)
    read = build_surface(variables, environment, {}).environment
    problem = _build_differs(built.record, test.machine.gfx_arch, read, test.python)
    if problem is not None:
        test.around.notes.append(f"jit cache: the CPU build of aiter's modules is not used: {problem}")
        return None
    try:
        tabled = stale_table_modules(config, aiter.package, aiter.package, test.servers) if config else names
    except (OSError, ValueError):
        tabled = names
    if names & tabled:
        test.around.notes.append(
            f"jit cache: {', '.join(sorted(names & tabled))} not taken from their CPU build: the server's tuned tables differ"
        )
    names -= tabled
    return GivenModules(names, built.lay) if names else None


def interpreter_identity(python: str) -> str:
    """The interpreter ``python`` names, as the file it runs: the same Python, torch and HIP build on both sides of a
    CPU build of aiter's modules is the same file in the same image."""
    return os.path.realpath(shutil.which(python) or python)


def _build_differs(record: BuildRecord, gfx_arch: str, read: Mapping[str, str], python: str) -> str | None:
    """How the CPU build's target, interpreter and variables differ from what this server's build would have, ``None``
    when not. ``read`` is the server's value of each variable the build of the modules reads (``build_env_names``)."""
    if record.inputs.gfx_arch != gfx_arch:
        return f"it was built for {record.inputs.gfx_arch} and this GPU is {gfx_arch}"
    built = {
        name.removeprefix(COMPILE_ENV_PREFIX): value
        for name, value in record.toolchain.items()
        if name.startswith(COMPILE_ENV_PREFIX)
    }
    # The import path is the image's on both sides; what a patch could change on it is in the farm.
    server = without_card_arch({k: v for k, v in read.items() if k != _PYTHONPATH}, gfx_arch)
    server[FRAMEWORK_PYTHON_ENV] = interpreter_identity(python)
    differing = sorted(name for name in set(built) | set(server) if built.get(name) != server.get(name))
    if differing:
        return f"the server's {', '.join(differing)} differ from its build's"
    return None


def server_builds(files: Path) -> BuildLog:
    """What the server logs under ``files`` say aiter built while the server started and ran."""
    return scan_builds(server_logs(files))

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The key a compiled-code cache is stored under: exactly the inputs that decide what the compiler produces.

Each kind of cache is keyed by what its own compiler contract leaves uncovered, and nothing else, so two candidates that
differ only in server arguments, in a framework patch that does not touch the build, or in the environment of the
request share one cache:

* **Triton** names a kernel's directory by the hash of its source, signature, options, target and its own compiler, so
  an entry is content-addressed already; the key is the image (which fixes Triton and the toolchain) and the GPU
  architecture.
* **FlyDSL** names a launch's directory by a hash of FlyDSL's own compiler sources and libraries, the function's source,
  the sources of the helpers it calls from its own directory and its scalar closure values, and the file by a hash of the
  argument signatures; it leaves out code in other directories that a launch traces (a helper module of a monokernel
  plugin, aiter's FlyDSL kernels, SGLang's side of the plugin), and the variables of the plugin that change its code
  generation. The key is the machine, every patch to those sources (:data:`FLYDSL_SOURCES`) and the value of every
  variable of FlyDSL, of the plugin and of aiter's FlyDSL kernels (:func:`flydsl_environment`).
* **aiter** names a module only by ``md_name`` and builds nothing when ``<md_name>.so`` exists, whatever changed under
  it. The name does encode what a call asks for (``gen_func`` puts dtype, bias, mask and the like into ``md_name`` and
  the code generator command; a cpp_itfs library's directory is ``md_name`` plus the hash of every template argument),
  so calls only choose among entries. What the name does not cover is the build context, and the key states all of it:
  the image, the GPU, the aiter source tree (the patch laid over the image's), the content of the tuned tables the code
  generators read, and the value of every environment variable the build path reads.

Which variables the build path reads is found in the source the test will run (:func:`scan_env_names`), not listed here:
its Python, and the module config ``jit/optCompilerConfig.json``, whose string values aiter evaluates as Python when it
builds a module (``get_args_of_build``), so a flag such as ``-DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT={os.environ.get(...)}`` or
a ``hip_clang_path`` of ``os.environ.get('FLATMM_HIP_CLANG_PATH')`` reads the server's environment (:func:`entry_env_names`).
A framework patch can change the build context from inside the server (set a variable, patch aiter's builder); that is
not visible in the sheet, so a patch whose text shows such a thing is made part of the key (:func:`touches_build_surface`).
That test errs toward fewer shared entries, never toward a leak.

Variables that only name a location are found by that scan and left out of the key (:func:`build_surface`), because what
they name is where something is kept or made, never an input of what is made:

* ``AITER_JIT_DIR``, ``AITER_ROOT_DIR``, ``TRITON_CACHE_DIR`` and ``FLYDSL_RUNTIME_CACHE_DIR`` are the cache directories
  themselves (and ``SGLANG_AMD_MONO_CACHE_DIR`` the monokernel plugin's own); the session sets
  each of them to the test's own for every kind it caches, so the value the sheet or the runner had never reaches the server.
* ``HOME`` and ``USERPROFILE`` are read by aiter for one purpose: to default ``AITER_ROOT_DIR`` to ``$HOME/.aiter``
  (``csrc/cpp_itfs/utils.py``) and the user's ``jit`` directory to ``~/.aiter/jit`` (``aiter/jit/core.py``), the roots of
  the two caches above. Every local sandbox has a home of its own, so keeping them made every test a different key and the
  cache never hit.
* ``TMPDIR``, ``TEMP`` and ``TMP`` are where the compiler and ninja put scratch files that are gone when the build is done,
  and the ``XDG_*`` variables are the base directories under which a tool keeps its own per-user cache, configuration and state.

What a build compiles is decided by the source, the flags and the variables that select them, all of which stay in the key.
A tool of the image that read its configuration from one of these directories would be reading a per-sandbox accident that
no test is meant to depend on; the key already fixes the image, and code the candidate itself can run that a key does not
cover adds only under a key of that candidate's own patch tree (:func:`extended_key`, ``KindPlan.extended``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from hyperloom.common.outside_facts import AITER_LOG_TUNED_CONFIG_ENV, AITER_META_MARKER_DIR
from hyperloom_common.jsonio import canonical_json

__all__ = [
    "AITER_PACKAGE",
    "CONFIG_FILE",
    "FLYDSL_SOURCES",
    "BuildSurface",
    "Machine",
    "aiter_key",
    "build_surface",
    "entry_env_names",
    "env_names_in",
    "extended_key",
    "flydsl_covers",
    "flydsl_environment",
    "flydsl_key",
    "plain_build_names",
    "scan_env_names",
    "touches_build_surface",
    "tree_identity",
    "triton_key",
    "without_card_arch",
]

#: 2: Triton's group files are stored with paths relative to the cache directory, so a snapshot of schema 1 is not read.
SCHEMA = 2
#: The aiter key's own revision. 3: the surface holds the variables the module config reads too; an entry made before could
#: hold a module built under a value of one of them that its key did not name, so none of them is read.
_AITER_SCHEMA = 3
AITER_PACKAGE = "aiter"
#: aiter's module config, below the package's ``jit`` directory: what each module is built from, as Python expressions.
CONFIG_FILE = "optCompilerConfig.json"
#: Variables that only name a location, one that differs between sandboxes; the scan finds them, the surface leaves them out.
_LOCATIONS = frozenset(
    {
        "AITER_JIT_DIR",
        "AITER_ROOT_DIR",
        "TRITON_CACHE_DIR",
        "FLYDSL_RUNTIME_CACHE_DIR",
        "SGLANG_AMD_MONO_CACHE_DIR",
        "HOME",
        "USERPROFILE",
        "TMPDIR",
        "TEMP",
        "TMP",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "XDG_RUNTIME_DIR",
    }
)
#: Variables that change how fast or how loudly aiter builds, not what it builds.
_NEUTRAL = frozenset(
    {"MAX_JOBS", "PREBUILD_THREAD_NUM", "AITER_JIT_VERBOSE", "AITER_LOG_MORE", AITER_LOG_TUNED_CONFIG_ENV}
)
#: ``AITER_REBUILD`` discards what is cached and builds again: a test that sets it has no cache to use or to add to.
REBUILD_VARIABLE = "AITER_REBUILD"
#: The variable that names the architectures aiter's build targets (``jit/core.py``, ``jit/utils/chip_info.py``), and the
#: value that says the card's own: a module built for either is the same module (:func:`without_card_arch`).
_GPU_ARCHS = "GPU_ARCHS"
_NATIVE_ARCH = "native"
#: Variables the tuned tables are named by; their files' content, not their paths, is what a code generator reads.
_TABLE_PREFIX = "AITER_CONFIG_"
_ENV_READ = re.compile(
    r"""(?:os\.environ\.get|os\.getenv|os\.environ\.setdefault)\(\s*["']([A-Za-z_][A-Za-z0-9_]*)["']"""
    r"""|os\.environ\[\s*["']([A-Za-z_][A-Za-z0-9_]*)["']\s*\]"""
    # ``"X" in os.environ``, but not ``"gfx950" in os.environ.get("GPU_ARCHS", "")``: that tests a value, and a match
    # there would swallow the read of ``GPU_ARCHS`` after it.
    r"""|["']([A-Za-z_][A-Za-z0-9_]*)["']\s+(?:not\s+)?in\s+os\.environ\b(?!\s*(?:\[|\.\s*(?:get|pop|setdefault)\s*\())"""
)
#: Where, below the aiter package and the checkout around it, the code that builds and generates code is.
_BUILD_PATH = ("jit", "../csrc", "../hsa", "../aiter_meta")
#: The same, below a meta directory itself (the farm's copy, which holds the patched ``csrc`` and ``hsa``).
_META_BUILD_PATH = (AITER_META_MARKER_DIR, "hsa")
_MAX_SCANNED_BYTES = 2 * 1024**2
_MAX_CONFIG_BYTES = 16 * 1024**2
_JIT_DIR = "jit"
_PYTHON_SUFFIX = ".py"
#: Text of a patch that can change what aiter builds from inside the server process, other than by naming a variable.
_BUILD_SURFACE_WORDS = ("AITER_", "aiter.jit", "build_module", "compile_ops", "putenv", "unsetenv")
#: The FlyDSL key's own revision.
_FLYDSL_SCHEMA = 1
#: The sources a FlyDSL launch is built from beyond what FlyDSL's own key hashes, as (package, path prefix below it): FlyDSL
#: itself, aiter's FlyDSL kernels, SGLang's side of the monokernel plugin interface and the model files the plugin's specs
#: are built for. A patch to any of them is part of the key. The plugin's own package is not listed: the rule pack has no
#: layout for it, so no sheet carries a root of it; its prefix joins this list with such a layout.
_SGLANG = "sglang"
FLYDSL_SOURCES = (
    ("flydsl", ""),
    (AITER_PACKAGE, "ops/flydsl/"),
    (_SGLANG, "kernels/plugin_kernels/amd/"),
    (_SGLANG, "srt/kernel_plugins/amd/"),
    (_SGLANG, "srt/monokernels/"),
    (_SGLANG, "srt/models/"),
)
#: The families of variables FlyDSL, the monokernel plugin and aiter's FlyDSL kernels read: FlyDSL's options
#: (``flydsl/utils/env.py``), the plugin's code generation, width and guard switches, and the switches of aiter's FlyDSL
#: kernels (``aiter/ops/flydsl/``: ``AITER_FLYDSL_*`` and the ``MXFP4_*`` tuning of its MXFP4 MoE). A kernel may read one
#: while it traces, where FlyDSL's own key does not see it.
_FLYDSL_PREFIXES = ("FLYDSL_", "SGLANG_AMD_MONO_", "AITER_FLYDSL_", "MXFP4_")
#: Variables FlyDSL reads outside its family: ``ARCH`` overrides the target and ``COMPILE_ONLY`` skips the launch
#: (``CompileEnvManager``), and the one FlyDSL adds to the key of one target only (``_TARGET_CACHE_INVALIDATING_ENV_VARS``);
#: and the two aiter's own FlyDSL cache hashes beside its families (``_ENV_EXTRA`` in ``aiter/ops/flydsl/aot_cache.py``).
_FLYDSL_NAMES = frozenset(
    {"ARCH", "COMPILE_ONLY", "LLVM_GFX1250_ANY_XNACK_CODEGEN", "HSA_OVERRIDE_GFX_VERSION", "COMPILE_OPT_LEVEL"}
)
_ENV_WRITE = re.compile(
    r"environ\s*\.\s*(?:update|setdefault|pop|clear)\b"  # a mapping call that writes
    r"|environ\s*\[\s*[^\s'\"\]][^\]]*\]\s*=(?!=)"  # a store under a name that is not a literal
)


@dataclass(frozen=True)
class Machine:
    """What the compiled code is for: the image (toolchain, torch, Triton, aiter's base tree) and the GPU it targets.

    ``partition_mode`` stands for ``cu_num``, which aiter reads from the card and which follows from the board and how
    it is partitioned.
    """

    image_digest: str
    gfx_arch: str
    gpu_type: str
    partition_mode: str | None

    def document(self) -> dict[str, object]:
        return {
            "image": self.image_digest,
            "gfx": self.gfx_arch,
            "gpu_type": self.gpu_type,
            "partition": self.partition_mode,
        }


@dataclass(frozen=True)
class BuildSurface:
    """What the aiter build path reads of the server's environment: tuned-table content and plain variable values."""

    tables: Mapping[str, str] = field(default_factory=dict)
    environment: Mapping[str, str] = field(default_factory=dict)
    rebuild: bool = False


def _hash(document: dict[str, object]) -> str:
    return hashlib.sha256(canonical_json(document).encode("utf-8")).hexdigest()


def triton_key(machine: Machine) -> str:
    """Triton's own hashing makes an entry content-addressed; the key only fixes the compiler and the target."""
    return _hash({"schema": SCHEMA, "kind": "triton", "image": machine.image_digest, "gfx": machine.gfx_arch})


def aiter_key(machine: Machine, tree: str, surface: BuildSurface) -> str:
    """The key of the aiter caches: the machine, the source tree's identity and what the build path reads."""
    return _hash(
        {
            "schema": _AITER_SCHEMA,
            "kind": AITER_PACKAGE,
            "machine": machine.document(),
            "tree": tree,
            "tables": dict(sorted(surface.tables.items())),
            "environment": dict(sorted(surface.environment.items())),
        }
    )


def flydsl_key(machine: Machine, tree: str, environments: Iterable[Mapping[str, str]]) -> str:
    """The key of FlyDSL's cache: the machine, the identity of the sources it traces beyond its own key
    (:data:`FLYDSL_SOURCES`) and the FlyDSL variables of each server of the test (:func:`flydsl_environment`)."""
    servers = sorted({canonical_json(flydsl_environment(environment)) for environment in environments})
    return _hash(
        {
            "schema": _FLYDSL_SCHEMA,
            "kind": "flydsl",
            "machine": machine.document(),
            "tree": tree,
            "environments": [json.loads(server) for server in servers],
        }
    )


def extended_key(key: str, patches: Iterable[tuple[str, str, str]]) -> str:
    """The key of one patch tree's own snapshots of a kind keyed by ``key``: ``key`` and the (package, path, blob) of each
    patched file it does not cover, in no particular order. A test that carries such files adds what its compilers made
    under this key, never under ``key``, which every tree without them shares (``KindPlan.extended``)."""
    return _hash({"key": key, "patches": sorted({tuple(patch) for patch in patches})})


def flydsl_covers(package: str, path: str) -> bool:
    """Whether ``path`` below the package imported as ``package`` is a source of a FlyDSL launch (:data:`FLYDSL_SOURCES`)."""
    return any(package == name and path.startswith(prefix) for name, prefix in FLYDSL_SOURCES)


def flydsl_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """The variables of ``environment`` that FlyDSL, the monokernel plugin or aiter's FlyDSL kernels read, but for the ones
    naming a location."""
    return {
        name: value
        for name, value in sorted(environment.items())
        if (name.startswith(_FLYDSL_PREFIXES) or name in _FLYDSL_NAMES) and name not in _LOCATIONS
    }


def tree_identity(overlay: Iterable[tuple[str, ...]], framework: Iterable[tuple[str, ...]]) -> str:
    """The identity of the aiter source tree the test builds from, beyond the image's own.

    ``overlay`` is every entry the sheet lays over the aiter package (path, operation, blob, mode); ``framework`` the
    (package, path, blob) of each framework patch that touches the build surface. The hashed document keeps a null
    ``runtime`` so that keys stay the ones earlier releases computed.
    """
    return _hash(
        {
            "overlay": sorted(list(entry) for entry in overlay),
            "runtime": None,
            "framework": sorted(list(entry) for entry in framework),
        }
    )


def scan_env_names(package_dirs: Iterable[Path], meta_dirs: Iterable[Path] = ()) -> frozenset[str]:
    """The environment variables the aiter build path reads, found in the source a test will run.

    Reads the Python files of the build path below each aiter package directory: the package's ``jit`` directory, the
    ``csrc`` code generators, ``hsa/codegen.py`` and the ``aiter_meta`` copy of a wheel install; and every entry of the
    package's module config (:func:`entry_env_names`). A variable is named when the code reads it with ``os.getenv``,
    ``os.environ.get``, ``os.environ[...]`` or ``in os.environ``; a name found there that the build never reads only makes
    the key finer. ``meta_dirs`` are meta directories to read the same ``csrc`` and ``hsa`` code of, for a test that
    carries patches to them.
    """
    package_dirs = [Path(package) for package in package_dirs]
    places = [(package, _BUILD_PATH) for package in package_dirs] + [
        (Path(meta), _META_BUILD_PATH) for meta in meta_dirs
    ]
    names = env_names_in(directory / relative for directory, relatives in places for relative in relatives)
    return names | frozenset(name for package in package_dirs for name in _config_env_names(package))


def entry_env_names(entry: object) -> frozenset[str]:
    """The environment variables one entry of aiter's module config reads when its module is built.

    aiter evaluates every string of an entry as Python (``get_args_of_build`` in ``aiter/jit/core.py``), so a flag
    written ``f'-DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT={os.environ.get("CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT", 2)}'`` or a
    ``hip_clang_path`` of ``os.environ.get('FLATMM_HIP_CLANG_PATH')`` reads the server's environment then. Every string is
    read, nested lists and mappings included: one that aiter passes through unevaluated only makes the key finer.
    """
    return frozenset(name for text in _strings(entry) for name in _names_in_text(text))


def _strings(value: object) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _config_env_names(package: Path) -> frozenset[str]:
    """The variables every entry of the module config of the aiter package at ``package`` reads; none when it has no
    config that can be read (aiter cannot read it either, so it builds nothing from it)."""
    try:
        with open(package.resolve() / _JIT_DIR / CONFIG_FILE, "rb") as handle:
            document = json.loads(handle.read(_MAX_CONFIG_BYTES))
    except (OSError, ValueError):
        return frozenset()
    if not isinstance(document, Mapping):
        return frozenset()
    return frozenset(name for entry in document.values() for name in entry_env_names(entry))


def env_names_in(paths: Iterable[Path]) -> frozenset[str]:
    """The environment variables the Python code at ``paths`` reads: a ``.py`` file's own, every ``.py`` file's below a
    directory; a path that is neither adds none.

    A directory below is read through a symbolic link too: a test's farm mirrors every directory a patch leaves alone as
    one link to the image's, so a walk that stopped at links would read less of the farm than of the image."""
    names: set[str] = set()
    for path in paths:
        for found in _python_files(Path(path).resolve()):
            names.update(_names_in(found))
    return frozenset(names)


def _python_files(path: Path) -> Iterable[Path]:
    if path.is_file():
        return (path,) if path.suffix == _PYTHON_SUFFIX else ()
    if not path.is_dir():
        return ()
    return _python_files_below(path)


def _python_files_below(directory: Path) -> Iterable[Path]:
    """The ``.py`` files below ``directory``, links to directories followed, each directory read once (a link that
    points back above itself ends there)."""
    seen: set[str] = set()
    for current, directories, files in os.walk(directory, followlinks=True):
        real = os.path.realpath(current)
        if real in seen:
            directories.clear()
            continue
        seen.add(real)
        for name in files:
            found = Path(current, name)
            if name.endswith(_PYTHON_SUFFIX) and found.is_file():
                yield found


def _names_in(path: Path) -> set[str]:
    try:
        with open(path, "rb") as handle:
            text = handle.read(_MAX_SCANNED_BYTES).decode("utf-8", errors="replace")
    except OSError:
        return set()
    return _names_in_text(text)


def _names_in_text(text: str) -> set[str]:
    return {name for match in _ENV_READ.finditer(text) for name in match.groups() if name}


def build_surface(
    names: Iterable[str], environment: Mapping[str, str], table_content: Mapping[str, str]
) -> BuildSurface:
    """The part of ``environment`` the build reads: a table variable by the content ``table_content`` gives for it, any
    other variable by its value, minus the variables that only name a location or change only speed or noise (``names`` is
    what :func:`scan_env_names` found, which still has them)."""
    named = _read_names(names)
    tables = {
        name: table_content[name] for name in sorted(named) if name.startswith(_TABLE_PREFIX) and name in table_content
    }
    plain = {name: environment[name] for name in sorted(plain_build_names(names)) if name in environment}
    return BuildSurface(tables, plain, rebuild=_rebuilds(environment))


def plain_build_names(names: Iterable[str]) -> frozenset[str]:
    """The variables of ``names`` :func:`build_surface` takes by their value: neither a location, nor one that changes
    only speed or noise, nor ``AITER_REBUILD``, nor a tuned table (taken by its content)."""
    return frozenset(name for name in _read_names(names) if not name.startswith(_TABLE_PREFIX))


def _read_names(names: Iterable[str]) -> set[str]:
    return set(names) - _LOCATIONS - _NEUTRAL - {REBUILD_VARIABLE}


def without_card_arch(environment: Mapping[str, str], gfx_arch: str | None) -> dict[str, str]:
    """``environment`` without ``GPU_ARCHS`` when it only names the card the build is for: ``native`` or ``gfx_arch`` (the
    card's own architecture; ``None`` when it is not known, which leaves ``native`` alone).

    A module built with the variable unset, ``native`` or the card's architecture is built for the same target, so two
    environments' build variables are compared without it: the CPU build of aiter's modules sets the target itself
    (``runner.jit._build_differs``), and a module config entry that reads it is compared the same way
    (:func:`~hyperloom.measure.jit.modules.env_touched_entries`). Any other value (several architectures, another card)
    stays."""
    found = dict(environment)
    value = found.get(_GPU_ARCHS)
    if value is not None and value in (_NATIVE_ARCH, gfx_arch):
        del found[_GPU_ARCHS]
    return found


def _rebuilds(environment: Mapping[str, str]) -> bool:
    value = (environment.get(REBUILD_VARIABLE) or "0").strip()
    return value.lstrip("+-").isdigit() and int(value) > 0


def touches_build_surface(text: str, names: Iterable[str]) -> bool:
    """Whether a framework patch's text can change what aiter builds from inside the server process.

    It does when it mentions a variable the build reads (or the ``AITER_`` family), aiter's builder, or writes the
    environment other than by a store under a literal name (``environ.update``, ``setdefault``, ``pop``, ``putenv``, a
    store under a computed name). Reading some other variable, or storing under a named one, does not.
    """
    if any(word in text for word in _BUILD_SURFACE_WORDS):
        return True
    if any(re.search(rf"\b{re.escape(name)}\b", text) for name in names):
        return True
    return _ENV_WRITE.search(text) is not None

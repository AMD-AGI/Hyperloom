# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Framework source-root resolution.

Centralises probe order across container layouts (``/sgl-workspace/...``,
``/app/ATOM/atom``, ``/app/xDiT``, site/dist-packages) so navigation hints,
AST discovery, install.sh, and ``apply_kernel_patch`` all agree. First-class
frameworks: atom, sglang, vllm, xdit (``xfuser`` package); aiter is discovered
as a shared kernel library.

Two resolvers, two questions, not interchangeable.
:func:`resolve_kernel_search_roots` lists the trees worth searching, filtered to
what exists here. :func:`resolve_known_source_prefixes` matches a path string
against every layout that could hold source, including those absent from this
host. Neither is a permission set: what may be written is decided by the
integration step that applies the patch.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from hyperloom_common.aiter_jit_cache import resolved_vllm_venv
from hyperloom.frameworks import framework_registry as _reg

log = logging.getLogger(__name__)

#: Framework-agnostic way to name the source tree a session may patch. Accepted in
#: addition to ``<FRAMEWORK>_REPO_PATH`` / ``<FRAMEWORK>_DIR``, which keep
#: precedence; see :func:`_discover_explicit_framework_root`.
GENERIC_FRAMEWORK_ROOT_ENV: str = "FRAMEWORK_REPO_PATH"

#: aiter is a shared kernel library, not a registered framework, so its facts live here.
_KERNEL_LIBRARY: str = "aiter"
_KERNEL_LIBRARY_SOURCE_ROOT: str = "/sgl-workspace/aiter/"

_DEFAULT_SOURCE_ROOTS: tuple[str, ...] = (
    _KERNEL_LIBRARY_SOURCE_ROOT,
    *(root for name in _reg.names() if (root := _reg.source_root(name))),
)

#: The kernel libraries a server imports beside its framework: every round asks the serving interpreter where it
#: imports them from, and a kernel rewrite is written against those trees.
KERNEL_LIBRARY_PACKAGES: tuple[str, ...] = (_KERNEL_LIBRARY, "aiter_meta", "sgl_kernel")

#: Every package whose installed tree counts as framework source: the kernel
#: libraries, then each registered framework's ``python_package``. The single
#: authoritative list: importlib discovery, the ``$VIRTUAL_ENV`` glob and the
#: install-parent glob all derive their patterns from it, so a package named
#: here reaches all three. Naming one in only some of them is how a standalone
#: ``sgl_kernel`` wheel stayed invisible to root discovery while the tool that
#: greps for kernel source listed it -- and a root that is never searched reads
#: downstream exactly like a kernel whose source is not on this host.
FRAMEWORK_SOURCE_PACKAGES: tuple[str, ...] = (
    *KERNEL_LIBRARY_PACKAGES,
    *(package for name in _reg.names() if (package := _reg.python_package(name))),
)

#: Packages an isolated vLLM venv may hold. Deliberately narrower than
#: :data:`FRAMEWORK_SOURCE_PACKAGES`: that tree exists because vLLM needs its
#: own interpreter, so only vLLM and the kernel library it links against are
#: expected to live there.
_VLLM_VENV_PACKAGES: tuple[str, ...] = ("vllm", "aiter", "aiter_meta")

# Parents scanned for ``python*/{site,dist}-packages/<pkg>`` wheel layouts.
_INSTALL_GLOB_PARENTS: tuple[Path, ...] = (
    Path("/usr/local/lib"),
    Path("/opt/venv/lib"),
)


def _site_packages_patterns(packages: Sequence[str], *, flavours: Sequence[str]) -> tuple[str, ...]:
    """Build ``python*/<flavour>-packages/<pkg>`` globs for each package.

    Args:
        packages: Package names to match.
        flavours: ``site`` / ``dist`` -- both spellings exist depending on how
            the interpreter was built.

    Returns:
        One pattern per (flavour, package) pair, in that order.
    """
    return tuple(f"python*/{flavour}-packages/{package}" for flavour in flavours for package in packages)


# FlyDSL checkout roots. Env overrides come first, then the image defaults.
_FLYDSL_ROOT_ENV_KEYS: tuple[str, ...] = ("FLYDSL_ROOT",)
_FLYDSL_DEFAULT_ROOTS: tuple[str, ...] = ("/opt/flydsl/", "/sgl-workspace/flydsl/")


def resolve_flydsl_source_roots() -> tuple[str, ...]:
    """Return the FlyDSL checkout roots for patch-target matching.

    FlyDSL is a rewrite target for the kernel agent, so its roots join the
    search roots rather than being discovered as a framework package.

    An env-supplied root is emitted both case-preserved and lower-cased,
    because the patchability and apply gates match a lower-cased path against
    these roots verbatim while path-resolving consumers need the real case.

    Returns:
        tuple[str, ...]: The de-duplicated FlyDSL roots.
    """
    out: list[str] = []
    for key in _FLYDSL_ROOT_ENV_KEYS:
        root = _normalize_root(os.environ.get(key, ""))
        if root:
            out.extend((root, root.lower()))
    out.extend(_FLYDSL_DEFAULT_ROOTS)
    return _merge_roots(tuple(out))


#: FlyDSL hashes every ``.py`` under these dirs into its JIT cache key.
ENV_FLYDSL_EXTRA_SOURCE_DIRS = "FLYDSL_EXTRA_SOURCE_DIRS"


def flydsl_extra_source_dirs() -> str:
    """Value for ``$FLYDSL_EXTRA_SOURCE_DIRS``: the FlyDSL roots that exist.

    FlyDSL's cache key covers the traced function and same-directory helpers
    only, so an edited helper in a sibling directory does not invalidate it and
    the stale binary is reused. Listing the roots here folds their sources into
    the key, re-compiling only the kernels that actually changed.

    Any operator-supplied value is preserved and comes first.

    Returns:
        str: Existing roots joined by ``:`` (empty when none exist).
    """
    found: list[str] = []
    preset = os.environ.get(ENV_FLYDSL_EXTRA_SOURCE_DIRS, "").strip()
    if preset:
        found.extend(p for p in preset.split(":") if p.strip())
    for root in resolve_flydsl_source_roots():
        path = Path(root.rstrip("/"))
        if path.is_dir() and str(path) not in found:
            found.append(str(path))
    return ":".join(found)


def _normalize_root(path: str) -> str:
    """Normalise a root path to a trailing-slash form.

    Args:
        path (str): Raw path string (may be empty / whitespace).

    Returns:
        str: The stripped path with a guaranteed trailing ``/``, or an
            empty string when the input was blank.
    """
    p = str(path or "").strip()
    if not p:
        return ""
    return p if p.endswith("/") else f"{p}/"


def _merge_roots(*groups: tuple[str, ...]) -> tuple[str, ...]:
    """Concatenate root groups, dropping blanks and duplicates.

    Args:
        *groups (tuple[str, ...]): One or more ordered groups of root
            strings to merge.

    Returns:
        tuple[str, ...]: The merged roots in first-seen order with
            duplicates and empty strings removed.
    """
    seen: set[str] = set()
    out: list[str] = []
    for group in groups:
        for root in group:
            if root and root not in seen:
                seen.add(root)
                out.append(root)
    return tuple(out)


def _find_spec_origin(module_name: str) -> Path | None:
    """Return the package directory for an importable module.

    Args:
        module_name (str): Importable module / package name to locate.

    Returns:
        Path | None: The directory containing the module's origin (its
            parent dir, whether or not it's a package ``__init__.py``), or
            None when the module cannot be found / has no origin.
    """
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    origin = Path(spec.origin)
    return origin.parent


def _glob_install_package_roots() -> tuple[str, ...]:
    """Discover framework package dirs under common lib layouts.

    Globs ``python*/{site,dist}-packages/<pkg>`` under the known install
    parents plus ``sys.prefix/lib``.

    Returns:
        tuple[str, ...]: Normalised, de-duplicated package root paths.
    """
    patterns = _site_packages_patterns(FRAMEWORK_SOURCE_PACKAGES, flavours=("dist", "site"))
    found: list[str] = []
    seen: set[str] = set()
    parents: list[Path] = list(_INSTALL_GLOB_PARENTS)
    prefix_lib = Path(sys.prefix) / "lib"
    if prefix_lib.is_dir() and prefix_lib not in parents:
        parents.append(prefix_lib)
    for parent in parents:
        if not parent.is_dir():
            continue
        for pattern in patterns:
            for match in sorted(parent.glob(pattern)):
                if not match.is_dir():
                    continue
                root = _normalize_root(str(match))
                if root and root not in seen:
                    seen.add(root)
                    found.append(root)
    return tuple(found)


def _venv_package_dirs(venv_root: str, packages: Sequence[str]) -> list[Path]:
    """Return the ``packages`` dirs found under a venv's ``lib/python*/site-packages``."""
    site = Path(venv_root) / "lib"
    if not site.is_dir():
        return []
    return [
        match
        for pattern in _site_packages_patterns(packages, flavours=("site",))
        for match in sorted(site.glob(pattern))
        if match.is_dir()
    ]


def _discover_installed_framework_roots() -> tuple[str, ...]:
    """Runtime discovery via importlib and filesystem globs.

    Combines the isolated vLLM venv preflight resolved, ``importlib`` spec origins for each framework package, a
    ``$VIRTUAL_ENV`` site-packages glob, and the common install-parent globs.

    Returns:
        tuple[str, ...]: Normalised, de-duplicated discovered root paths.
    """
    found: list[str] = []
    seen: set[str] = set()

    def add(path: str | Path) -> None:
        """Append a normalised root to ``found`` if new and non-empty.

        Args:
            path (str | Path): Candidate root path to record.
        """
        root = _normalize_root(str(path))
        if root and root not in seen:
            seen.add(root)
            found.append(root)

    # The isolated vLLM venv preflight resolved serves the session; it lives outside $VIRTUAL_ENV.
    vllm_venv = resolved_vllm_venv()
    if vllm_venv is not None:
        for match in _venv_package_dirs(str(vllm_venv), _VLLM_VENV_PACKAGES):
            add(match)

    for mod in FRAMEWORK_SOURCE_PACKAGES:
        origin = _find_spec_origin(mod)
        if origin is not None:
            add(origin)

    venv = os.environ.get("VIRTUAL_ENV", "").strip()
    if venv:
        for match in _venv_package_dirs(venv, FRAMEWORK_SOURCE_PACKAGES):
            add(match)

    for root in _glob_install_package_roots():
        add(root)

    return tuple(found)


def _scriptable_frameworks() -> tuple[str, ...]:
    """Return the registered scriptable framework names."""
    return tuple(name for name in _reg.names() if _reg.is_scriptable(name))


def _source_dirnames(owner: str) -> frozenset[str]:
    """Directory names a tree of ``owner`` is installed or checked out under.

    ``owner`` is a registered framework or the kernel library. A framework's
    names are its installed package and its default checkout's directory, so a
    tree is recognised from either layout. Names are lower-cased: a checkout's
    directory is named by whoever cloned it (``xdit``, ``xDiT``).

    Args:
        owner (str): Registered framework name, or ``"aiter"``.

    Returns:
        frozenset[str]: The directory names; empty for a framework with no tree.
    """
    if owner == _KERNEL_LIBRARY:
        return frozenset({_KERNEL_LIBRARY})
    checkout = _reg.source_root(owner)
    return frozenset(d.lower() for d in (_reg.python_package(owner), Path(checkout).name if checkout else None) if d)


def _root_belongs_to(owner: str, root: str) -> bool:
    """Return whether the tree at ``root`` is ``owner``'s source.

    Args:
        owner (str): Registered framework name, or ``"aiter"``.
        root (str): A source root (may carry a trailing slash).

    Returns:
        bool: True when the root's own directory is one ``owner`` installs or
            checks out under, ignoring case; a name merely containing it does
            not count.
    """
    return Path(root.strip().rstrip("/")).name.lower() in _source_dirnames(owner)


def _discover_scriptable_repo_roots() -> tuple[str, ...]:
    """Discover git-checkout roots for scriptable frameworks.

    A scriptable framework runs out of a repo checkout
    instead of a pip-installed package, so importlib spec origins and the
    site-packages globs never see them. Materialization exports the resolved
    checkout as ``<FRAMEWORK>_REPO_PATH`` / ``<FRAMEWORK>_DIR``; without those
    roots the framework's own source is invisible to search and to patch
    grounding, and framework-agent cannot touch the code it is meant to optimize.

    Returns:
        tuple[str, ...]: Normalised, de-duplicated checkout roots that exist.
    """
    found: list[str] = []
    seen: set[str] = set()
    for framework in _scriptable_frameworks():
        prefix = framework.upper()
        for var in (f"{prefix}_REPO_PATH", f"{prefix}_DIR"):
            candidate = os.environ.get(var, "").strip()
            if not candidate or not Path(candidate).is_dir():
                continue
            root = _normalize_root(candidate)
            if root and root not in seen:
                seen.add(root)
                found.append(root)
    return tuple(found)


def _env_named_root(env_var: str) -> tuple[str, ...]:
    """The checkout ``env_var`` names, or empty when unset or absent."""
    candidate = os.environ.get(env_var, "").strip()
    if not candidate or not Path(candidate).is_dir():
        return ()
    root = _normalize_root(candidate)
    return (root,) if root else ()


def _discover_explicit_framework_root() -> tuple[str, ...]:
    """Discover the framework checkout named by the framework-agnostic env var.

    ``<FRAMEWORK>_REPO_PATH`` requires the operator to know the framework name
    before the right variable can be set, and to change variable names when
    switching frameworks — for a value that cannot collide, since a session is
    single-framework by construction (the CLI locks ``$FRAMEWORK``). This accepts
    the same thing without the prefix, and unlike the scriptable discovery it is
    not restricted to registered scriptable frameworks: an editable checkout of a
    normally pip-installed framework is invisible to both importlib and the
    site-packages scan, and this is how it gets pointed at.

    A prefixed value keeps precedence, because it is the more specific statement.

    Returns:
        tuple[str, ...]: The normalised checkout root, or empty when unset or absent.
    """
    return _env_named_root(GENERIC_FRAMEWORK_ROOT_ENV)


def _env_source_roots() -> tuple[str, ...]:
    """Roots named by ``$INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS``.

    Written by install.sh's ``_probe_framework_source_roots`` so an operator can
    point a session at a tree that neither importlib nor the site-packages globs
    would find.

    Returns:
        tuple[str, ...]: Normalised absolute roots; non-absolute entries are
            dropped with a warning.
    """
    env = os.environ.get("INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS", "").strip()
    kept: list[str] = []
    for raw in env.split(":") if env else ():
        entry = raw.strip()
        if not entry:
            continue
        if not Path(entry).is_absolute():
            log.warning("ignoring non-absolute framework source root: %r", entry)
            continue
        kept.append(_normalize_root(entry))
    return tuple(kept)


#: The directory an operator's benchmark scripts are in (``--benchmark-scripts-dir``).
OPERATOR_SCRIPTS_DIR_ENV: str = "HYPERLOOM_BYPASS_SCRIPTS_DIR"


def operator_benchmark_script(framework: str, runner_type: str) -> str | None:
    """The operator's entrypoint for ``framework`` in :data:`OPERATOR_SCRIPTS_DIR_ENV`, ``None`` when it names none
    (:func:`benchmark_script_in`)."""
    raw = os.environ.get(OPERATOR_SCRIPTS_DIR_ENV, "").strip()
    return benchmark_script_in(Path(raw), framework, runner_type) if raw else None


def benchmark_script_in(scripts_dir: Path, framework: str, runner_type: str) -> str | None:
    """The entrypoint for ``framework`` in ``scripts_dir``, ``None`` when it names none.

    ``<framework>_<runner_type>.sh`` first, then the directory's only ``.sh``: an operator who wrote one script for
    one machine has just that.
    """
    if not scripts_dir.is_dir():
        return None
    preferred = scripts_dir / f"{framework}_{runner_type}.sh"
    if preferred.is_file():
        return str(preferred)
    candidates = sorted(path for path in scripts_dir.glob("*.sh") if path.is_file())
    return str(candidates[0]) if len(candidates) == 1 else None


def framework_root_env_names(framework: str) -> tuple[str, ...]:
    """The env names that point at ``framework``'s checkout, most specific first: ``<FW>_REPO_PATH``,
    ``<FW>_DIR``, then :data:`GENERIC_FRAMEWORK_ROOT_ENV`."""
    prefix = framework.strip().upper()
    return (f"{prefix}_REPO_PATH", f"{prefix}_DIR", GENERIC_FRAMEWORK_ROOT_ENV)


def point_session_framework_root(root: str, framework: str) -> None:
    """Make ``root`` this session's explicit ``framework`` checkout.

    Writes every :func:`framework_root_env_names` name, so the prefixed ones outrank any earlier pin and every
    resolver, the generic-only readers included, names ``root``.
    """
    for key in framework_root_env_names(framework):
        os.environ[key] = root


#: Wheel layouts on the serving images that the orchestrator process cannot
#: import, so discovery never finds them. String prefixes, not directories.
_STATIC_SOURCE_LAYOUTS: tuple[str, ...] = (
    "/opt/venv/lib/python3.10/site-packages/aiter/",
    "/opt/venv/lib/python3.10/site-packages/sglang/",
    "/opt/venv/lib/python3.10/site-packages/vllm/",
    "/opt/venv/lib/python3.10/site-packages/atom/",
    "/opt/venv/lib/python3.12/site-packages/aiter/",
    "/opt/venv/lib/python3.12/site-packages/sglang/",
    "/opt/venv/lib/python3.12/site-packages/vllm/",
    "/opt/venv/lib/python3.12/site-packages/atom/",
    "/usr/local/lib/python3.12/dist-packages/aiter/",
    "/usr/local/lib/python3.12/dist-packages/sglang/",
    "/usr/local/lib/python3.12/dist-packages/vllm/",
    "/usr/local/lib/python3.12/dist-packages/atom/",
    "/usr/local/lib/python3.10/dist-packages/aiter/",
    "/usr/local/lib/python3.10/dist-packages/sglang/",
    "/usr/local/lib/python3.10/dist-packages/vllm/",
    "/usr/local/lib/python3.10/dist-packages/atom/",
    # aiter device sources often live in the sibling ``aiter_meta`` package.
    "/aiter_meta/csrc/",
)


def _discovered_source_roots() -> tuple[str, ...]:
    """Installed, editable, explicit, env-supplied and image-default roots, in that order."""
    return _merge_roots(
        _discover_installed_framework_roots(),
        _discover_scriptable_repo_roots(),
        _discover_explicit_framework_root(),
        _env_source_roots(),
        _DEFAULT_SOURCE_ROOTS,
    )


def resolve_known_source_prefixes() -> tuple[str, ...]:
    """Root prefixes for recognising a path *string* as framework source.

    Not existence-filtered, unlike :func:`resolve_kernel_search_roots`: the paths
    classified here come from traces and patch manifests produced on a serving
    pod, so a root absent from this host still names real source on that one.

    Membership permits nothing; a path that matches no prefix is reported as
    unrecognised.

    Returns:
        tuple[str, ...]: Discovered roots, image defaults, static wheel layouts
            and FlyDSL roots, de-duplicated in that order.
    """
    return _merge_roots(_discovered_source_roots(), _STATIC_SOURCE_LAYOUTS, resolve_flydsl_source_roots())


def resolve_kernel_search_roots() -> tuple[str, ...]:
    """Roots to grep when locating the source that defines a GPU kernel.

    Named framework trees only: the bare site/dist-packages parents would pull
    in every installed package, torch included, on each keyword.

    Only roots that exist on this host are returned. An empty result therefore
    means "there is nothing here to search", which a caller must surface as a
    misconfiguration -- grepping absent directories yields no hits and is
    indistinguishable from a kernel whose source genuinely is not present.

    Returns:
        tuple[str, ...]: Existing framework package dirs, editable checkouts,
            env-supplied and FlyDSL roots, de-duplicated in discovery order.
    """
    merged = _merge_roots(_discovered_source_roots(), resolve_flydsl_source_roots())
    return tuple(root for root in merged if Path(root.rstrip("/")).is_dir())


def probe_framework_source_roots_for_env() -> str:
    """Colon-separated roots for ``INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS``.

    Returns:
        str: The search roots joined by ``:`` (empty string when none exist).
    """
    return ":".join(resolve_kernel_search_roots())


def summarise_framework_root_discovery(roots: str) -> str:
    """Return ``"sglang=ok atom=missing ..."``-style one-line summary.

    Input is the colon-separated string from
    ``probe_framework_source_roots_for_env``. One entry per registered framework
    that has a source tree, in registry order, then aiter.

    Args:
        roots: Colon-separated source roots to summarise.

    Returns:
        A one-line ``fw=ok``/``fw=missing`` summary.
    """
    items = [p for p in roots.split(":") if p.strip()]
    owners = [name for name in _reg.names() if _source_dirnames(name)] + [_KERNEL_LIBRARY]
    return " ".join(
        f"{owner}={'ok' if any(_root_belongs_to(owner, item) for item in items) else 'missing'}" for owner in owners
    )


__all__ = [
    "FRAMEWORK_SOURCE_PACKAGES",
    "KERNEL_LIBRARY_PACKAGES",
    "OPERATOR_SCRIPTS_DIR_ENV",
    "benchmark_script_in",
    "operator_benchmark_script",
    "framework_root_env_names",
    "point_session_framework_root",
    "probe_framework_source_roots_for_env",
    "resolve_kernel_search_roots",
    "resolve_known_source_prefixes",
    "summarise_framework_root_discovery",
]

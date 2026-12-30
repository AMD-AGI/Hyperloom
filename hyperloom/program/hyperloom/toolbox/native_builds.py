# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Native builds for a toolbox, when its host configures them; nothing changes when it does not.

A host turns them on with the build store and its trust, which the runners read too (``HYPERLOOM_BUILD_STORE`` and
``HYPERLOOM_BUILD_TRUST``, :mod:`hyperloom.measure.jit.native.config`). This process is then the build service: it plans
each stack's build at acceptance, drives it while the test waits without a card, and signs what the build runner staged.
It also builds the aiter modules a stack touches before its test
(:mod:`hyperloom.measure.runner.native.aiter_modules`), with the variables of its own environment that aiter's build
reads. So it also needs:

- ``HYPERLOOM_BUILD_SIGNING_KEY``: the service's Ed25519 private key, a file of this user with mode 0600 (the compile
  must not be able to read it: as another user it cannot, and under bubblewrap the key is not there); its
  public key must be in the trust file;
- ``HYPERLOOM_BUILD_SOURCES``: the upstream checkouts, ``<dir>/<component>/<upstream_ref>`` (``<dir>/sgl_kernel/<ref>``
  is the SGLang repository, ``<dir>/vllm/<ref>`` vLLM's, ``<dir>/llamacpp/<ref>`` a worktree of the framework checkout
  ``FRAMEWORK_REPO_PATH`` at its ``HEAD``, for a component built from the checkout the operator pinned);
- ``HYPERLOOM_BUILD_IMAGE_ROOT``: the image's directory of installed packages (``site-packages``);
- ``HYPERLOOM_BUILD_GFX``: the GPU architecture the outputs are built for;
- ``HYPERLOOM_BUILD_PYTHON`` (``python3`` when unset): the image's interpreter, which runs the compile;
- ``HYPERLOOM_BUILDER_IMAGE`` (the active image when unset): the digest of the image the build runs in;
- ``HYPERLOOM_BUILD_SGLANG_REF`` (unset when the image names its own): the image's sglang commit, a full commit id, for
  an image that names none (``build_setup --sglang-ref`` records it);
- ``HYPERLOOM_BUILD_CMAKE_ARGS`` (none when unset): arguments, shell-quoted, that llama.cpp's CMake configure step is
  given after the runner's own, so one that repeats a ``-D`` name overrides the runner's value (``build_setup
  --cmake-arg`` records them); they are part of the build's key;
- ``HYPERLOOM_BUILD_DEP_PREFIX`` (none when unset): a directory outside the system roots that llama.cpp's build and
  the measured server read (``build_setup --dep-prefix`` records it), read-only in the bubblewrap sandbox of the
  compile and in a local test sandbox; its files are not part of the build's key;
- ``HYPERLOOM_BUILD_CPUS`` (any when unset): the CPUs every compile is pinned to, kept apart from the ones the measured
  servers run on (:func:`~hyperloom.measure.runner.native.isolated.build_cpus`).

A store and trust given without any of the four required ones refuse the build of the toolbox, naming the variable, and
so does a host that is not ready for them (:func:`~hyperloom.toolbox.build_preflight.build_preflight`;
``python -m hyperloom.toolbox.build_setup`` sets one up). The builds themselves are a
:class:`~hyperloom.measure.runner.native.session.NativeBuildSession`; this module reads its configuration from the
environment and gives the queue its driver, :class:`StoreBuildDriver`. The compile runs out of this process; a host
that cannot isolate it fails each build as the machine's, never compiles in-process. The signing key and the trust file
are registered as the app's private paths (:data:`~hyperloom.common.isolation.confinement.PRIVATE_PATHS`), so a
compile's bubblewrap sandbox (:func:`~hyperloom.measure.runner.native.isolated.compile_policy`) does not show them
where a bound tree holds them.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shlex
import statistics
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from hyperloom.common.isolation import confinement
from hyperloom.contracts.measurement import TestRequest
from hyperloom.frameworks.traits import image_components
from hyperloom.measure.compile import BlobStore
from hyperloom.measure.farm import BASE_BINS_ENV, FarmError
from hyperloom.measure.jit.native.config import (
    BUILD_STORE_ENV,
    BUILD_TRUST_ENV,
    BuildStoreConfigError,
    store_from_environment,
)
from hyperloom.measure.jit.native.key import BuildInputs
from hyperloom.measure.jit.native.laying import NativeLayError
from hyperloom.measure.jit.native.record import BuildRecord
from hyperloom.measure.jit.native.store import BuildStore
from hyperloom.measure.jit.native.trust import BuildRefused, Signer
from hyperloom.measure.points import AcceptedMeasurement
from hyperloom.measure.runner.native.aiter_modules import AITER_COMPONENT, aiter_module_recipe
from hyperloom.measure.runner.native.builder import BUILD_PYTHON_ENV, BuildMachine
from hyperloom.measure.runner.native.isolated import Isolation, Unisolated, build_cpus, local_isolation
from hyperloom.measure.runner.native.planning import NativeSite
from hyperloom.measure.runner.native.recipes import CommitSource, NativeRecipe, native_recipes
from hyperloom.measure.runner.native.service import Build, Ensured, ensure_build
from hyperloom.measure.runner.native.session import BuildStatus, NativeBuildSession, open_session, pinned_checkouts
from hyperloom.measure.runner.native.session_builds import lay_executables
from hyperloom.toolbox.acceptance import AcceptanceSetup
from hyperloom.toolbox.build_preflight import (
    FULL_COMMIT,
    PreflightSite,
    build_preflight,
    signing_key_problem,
)

__all__ = [
    "BUILD_CMAKE_ARGS_ENV",
    "BUILD_DEP_PREFIX_ENV",
    "BUILD_GFX_ENV",
    "BUILD_IMAGE_ROOT_ENV",
    "BUILD_SIGNING_KEY_ENV",
    "BUILD_SOURCES_ENV",
    "BUILDER_IMAGE_ENV",
    "HIPBLASLT_KERNELS_ENV",
    "ROCBLAS_KERNELS_ENV",
    "NativeBuilds",
    "StoreBuildDriver",
    "base_bins_env",
    "base_executables",
    "blas_kernel_envs",
    "compiled_needs",
    "named_commits",
    "native_builds",
    "with_native_plan",
]

logger = logging.getLogger(__name__)

BUILD_SIGNING_KEY_ENV = "HYPERLOOM_BUILD_SIGNING_KEY"
BUILD_SOURCES_ENV = "HYPERLOOM_BUILD_SOURCES"
BUILD_IMAGE_ROOT_ENV = "HYPERLOOM_BUILD_IMAGE_ROOT"
BUILD_GFX_ENV = "HYPERLOOM_BUILD_GFX"
BUILDER_IMAGE_ENV = "HYPERLOOM_BUILDER_IMAGE"
BUILD_CMAKE_ARGS_ENV = "HYPERLOOM_BUILD_CMAKE_ARGS"
BUILD_DEP_PREFIX_ENV = "HYPERLOOM_BUILD_DEP_PREFIX"
_DEFAULT_PYTHON = "python3"
#: A ROCm installed as Python packages keeps the per-architecture BLAS kernels apart from the libraries a native build
#: links: here, below the image's ``site-packages``, where a server built against it is told to look.
_ROCM_SDK_LIBRARIES = "_rocm_sdk_libraries"
ROCBLAS_KERNELS_ENV = "ROCBLAS_TENSILE_LIBPATH"
HIPBLASLT_KERNELS_ENV = "HIPBLASLT_TENSILE_LIBPATH"


def compiled_needs(accepted: AcceptedMeasurement) -> tuple[BuildInputs, ...]:
    """The inputs of each build acceptance compiled for ``accepted``: their hash is the key the build runner builds (a
    pinned checkout's commit is part of its recipe version there,
    :meth:`~hyperloom.measure.runner.native.recipes.NativeRecipe.build_version`), so nothing keys a build again."""
    return tuple(need.inputs for need in accepted.environment.builds)


class StoreBuildDriver:
    """The queue's :class:`~hyperloom.toolbox.pending_builds.BuildDriver` over the native build store ``store``.

    ``recipes`` is the recipe of each component a session can build. ``runner`` gives the build of one key: it hands
    the compile to the CPU build runner (a sandbox with no key and no view of this process) and returns what that
    staged, which :func:`~hyperloom.measure.runner.native.service.ensure_build` publishes under the key's lock, signed
    with ``signer`` in this process. The compile is never run here.
    """

    def __init__(
        self,
        store: BuildStore,
        signer: Signer,
        recipes: Mapping[str, NativeRecipe],
        runner: Callable[[BuildInputs], Build],
    ) -> None:
        self._store, self._signer, self._recipes, self._runner = store, signer, recipes, runner

    def needs(self, request: TestRequest, environment: AcceptedMeasurement) -> tuple[BuildInputs, ...]:
        """The inputs of each build the stack needs, as acceptance planned them (:func:`compiled_needs`)."""
        return compiled_needs(environment)

    def lookup(self, inputs: BuildInputs) -> BuildRecord | None:
        """The verified entry of ``inputs``; ``None`` also for an entry that fails a check, which ``ensure`` then
        refuses by name."""
        try:
            return self._store.read(inputs)
        except BuildRefused as exc:
            logger.warning("the stored build of %s %s is refused: %s", inputs.component, inputs.key, exc)
            return None

    def eta_seconds(self, inputs: BuildInputs) -> float:
        """The median wall time of the verified ready builds of ``inputs``' component on its image, else the recipe
        budget."""
        walls = [record.wall_seconds for record in self._store.ready_records(inputs.component, inputs.image_digest)]
        return float(statistics.median(walls)) if walls else float(self._recipes[inputs.component].budget_sec)

    async def ensure(self, inputs: BuildInputs) -> Ensured:
        build = self._runner(inputs)
        return await asyncio.to_thread(ensure_build, self._store, inputs, build, self._signer)


@dataclass(frozen=True)
class NativeBuilds:
    """A toolbox's native builds: the queue's driver, the session it builds through (whose planner and module plan
    acceptance compiles with), what its runners are told, and the operator's directories outside the system roots that
    its builds read, which a server of one reads too."""

    driver: StoreBuildDriver
    session: NativeBuildSession
    runner_envs: Mapping[str, str]
    reads: tuple[Path, ...] = ()


def _required(environ: Mapping[str, str], name: str) -> str:
    value = environ.get(name, "").strip()
    if not value:
        raise BuildStoreConfigError(f"the native build store is configured and {name} is not set")
    return value


def named_commits(environ: Mapping[str, str]) -> dict[str, str]:
    """The upstream commit of each component no image names, by component: the one ``environ`` names in its
    framework's variable (``HYPERLOOM_BUILD_SGLANG_REF`` for sgl_kernel) for a component an image installs, and the
    ``HEAD`` of the framework checkout it names for a component built from its pinned checkout
    (:func:`~hyperloom.measure.runner.native.session.pinned_checkouts`).

    Raises:
        BuildStoreConfigError: A framework's variable is set to something other than a full commit id, or the
            pinned checkout's ``HEAD`` cannot be read or differs from its tracked files.
    """
    named = {}
    for component, framework in image_components().items():
        ref = environ.get(framework.commit_env, "").strip() if framework.commit_env else ""
        if ref and not FULL_COMMIT.fullmatch(ref):
            raise BuildStoreConfigError(f"{framework.commit_env} must be a full lowercase commit id")
        if ref:
            named[component] = ref
    pinned = {found.component: found.commit for found in pinned_checkouts(native_recipes(), environ)}
    return {**named, **pinned}


def _cmake_args(environ: Mapping[str, str]) -> list[str]:
    try:
        return shlex.split(environ.get(BUILD_CMAKE_ARGS_ENV, ""))
    except ValueError as exc:
        raise BuildStoreConfigError(f"{BUILD_CMAKE_ARGS_ENV}: {exc}") from None


def _signer(path: Path) -> Signer:
    """The service's key, from a file only this user can read: a key the compile could read is a key it could forge
    records with.

    Raises:
        BuildStoreConfigError: The file is not there, is a link, is not this user's, or can be read by anyone else.
        SigningError: The file holds no unencrypted Ed25519 private key.
    """
    problem = signing_key_problem(path, os.geteuid())
    if problem is not None:
        raise BuildStoreConfigError(f"{BUILD_SIGNING_KEY_ENV} {problem}")
    return Signer.from_file(path)


def blas_kernel_envs(image_root: Path, gfx_arch: str, recipes: Iterable[NativeRecipe]) -> dict[str, str]:
    """The rocBLAS and hipBLASLt kernel directories the executables of the session's builds need, when one of their
    ``recipes`` links the image's ROCm BLAS (``NativeRecipe.image_blas_kernels``) and that ROCm is installed as Python
    packages; none otherwise.

    Such an image's ROCm root (``_rocm_sdk_devel``) holds the libraries the build links but none of their kernels, so
    without these every GEMM such a server runs fails (``Cannot read ... TensileLibrary.dat``). A directory the image
    does not have is left out.
    """
    if not any(recipe.image_blas_kernels for recipe in recipes):
        return {}
    libraries = image_root / _ROCM_SDK_LIBRARIES / "lib"
    found = {
        ROCBLAS_KERNELS_ENV: libraries / "rocblas" / "library",
        HIPBLASLT_KERNELS_ENV: libraries / "hipblaslt" / "library" / gfx_arch,
    }
    return {name: str(path) for name, path in found.items() if path.is_dir()}


def native_builds(
    environ: Mapping[str, str],
    blobs: BlobStore,
    image_digest: str,
    *,
    isolation: Callable[[], Isolation | Unisolated] = local_isolation,
) -> NativeBuilds | None:
    """The native builds ``environ`` configures for a session on ``image_digest`` (see the module); ``None`` for none.

    Raises:
        BuildStoreConfigError: The store is half configured, its trust or signing key cannot be read, a variable the
            service needs is not set, the sglang commit it names is not a full commit id, the build CPUs it names are
            not a CPU list, or the CMake arguments it names are not shell words.
    """
    store = store_from_environment(environ)
    if store is None:
        return None
    key = Path(_required(environ, BUILD_SIGNING_KEY_ENV))
    signer = _signer(key)
    confinement.PRIVATE_PATHS.add(key, "the native build service's signing key")
    image = image_digest.rsplit("@", 1)[-1]
    machine = BuildMachine(
        image,
        environ.get(BUILDER_IMAGE_ENV, "").strip() or image,
        _required(environ, BUILD_GFX_ENV),
        environ.get(BUILD_PYTHON_ENV, "").strip() or _DEFAULT_PYTHON,
    )
    sources, image_root = Path(_required(environ, BUILD_SOURCES_ENV)), Path(_required(environ, BUILD_IMAGE_ROOT_ENV))
    runner_envs = {BUILD_STORE_ENV: environ[BUILD_STORE_ENV].strip(), BUILD_TRUST_ENV: environ[BUILD_TRUST_ENV].strip()}
    shared = (Path(runner_envs[BUILD_STORE_ENV]), Path(runner_envs[BUILD_TRUST_ENV]))
    confinement.PRIVATE_PATHS.add(shared[1], "the native build store's trust file")
    preflight = PreflightSite(*shared, key, sources, image_root, machine.python, named_commits(environ))
    commits = {up.component: up.ref for up in build_preflight(preflight)}
    prefix = environ.get(BUILD_DEP_PREFIX_ENV, "").strip()
    reads = (Path(prefix),) if prefix else ()
    recipes = native_recipes(_cmake_args(environ), reads)
    built_here = [recipes[component] for component in commits if component in recipes]
    runner_envs.update(blas_kernel_envs(image_root, machine.gfx_arch, built_here))
    site = NativeSite(machine, recipes, sources, image_root, commits, build_cpus(environ))
    session = open_session(store, signer, site, blobs, isolation)
    built = {**recipes, AITER_COMPONENT: aiter_module_recipe()}
    return NativeBuilds(StoreBuildDriver(store, signer, built, session.runner), session, runner_envs, reads)


def base_executables(session: NativeBuildSession, farms: Path) -> tuple[Path, ...]:
    """The directory of the executables of each component the site builds from its pinned checkout as it is, built
    when the store has no such build and laid once below ``farms``: a test whose recipe does not change the component
    runs these, as a candidate runs its own build, never whatever ``PATH`` finds.

    Raises:
        BuildStoreConfigError: A base did not build, or its executables cannot be laid.
    """
    site = session.planner.site
    laid = []
    for component in sorted(site.commits):
        recipe = site.recipes.get(component)
        if recipe is None or recipe.commit_source is not CommitSource.PINNED_CHECKOUT or not recipe.executables:
            continue
        outcome = session.base(component)
        if outcome.status is not BuildStatus.BUILT:
            raise BuildStoreConfigError(
                f"the {component} base at {site.commits[component]} did not build ({outcome.status.value}): "
                f"{outcome.detail}"
            )
        environment = session.base_environment(component)
        try:
            laid.append(lay_executables(session, component, outcome.inputs.key, environment, farms))
        except (FarmError, NativeLayError, OSError) as unlaid:
            raise BuildStoreConfigError(f"the {component} base build cannot be laid: {unlaid}") from None
    return tuple(laid)


def base_bins_env(native: NativeBuilds | None, farms: Path) -> dict[str, str]:
    """The runner variable naming the directories of the base builds' executables (:func:`base_executables`, laid
    below ``farms``), which a runner puts ahead of its own ``PATH``; none without native builds or such a component.

    Raises:
        BuildStoreConfigError: As :func:`base_executables`.
    """
    bins = base_executables(native.session, farms) if native is not None else ()
    return {BASE_BINS_ENV: os.pathsep.join(map(str, bins))} if bins else {}


def with_native_plan(acceptance: AcceptanceSetup, native: NativeBuilds | None) -> AcceptanceSetup:
    """``acceptance`` whose planner compiles with ``native``'s plans; as it is without one, or with a planner that takes
    no plan (its native stacks stay refused by their layouts, and aiter's touched modules are built on the card)."""
    with_native = getattr(acceptance.planner, "with_native", None)
    if native is None or with_native is None:
        return acceptance
    return replace(acceptance, planner=with_native(native.session.planner, native.session.modules))

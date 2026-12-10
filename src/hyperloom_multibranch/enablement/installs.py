# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Carry out a round's request for another version or a compiled build: tried where nothing depends on it, then
installed into this environment.

A request is first tried in a throwaway venv laid over this interpreter's packages and held to the ROCm stack they
pin (:meth:`Installer.try_out`): another version of the framework or of a dependency is installed there, a compiled
component is built there in its own tree. A request that does not resolve, build or import, or that would swap a ROCm
build for an index's, is refused with this environment as it was. What the trial resolved is then installed into the
interpreter the server runs (:meth:`Installer.install`): the wheels built from the checkout or the build tree by
name from their own directory, and each requested package at the version the trial resolved. Nothing undoes that
install.

No test is measured on the venv. A test's server runs in the interpreter its files were compiled over and takes no
search path from a recipe, so the round's test is measured on this environment after the install.
"""

from __future__ import annotations

import importlib.metadata
import logging
import os
import subprocess  # nosec B404 - argv-only installs and builds, no shell.
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename

from hyperloom.bringup.credentials import classify_credential_value
from hyperloom.bringup.environment_closure import probe_environment_closure
from hyperloom.measure.compile import COMPONENT_LAYOUTS
from hyperloom.orchestrator.enablement.runtime.adapters import BaseAdapter, get_adapter
from hyperloom.orchestrator.enablement.runtime.build_actions import TargetedBuildAction, resolve_build_ref
from hyperloom.orchestrator.enablement.runtime.build_utils import UNLABELLED_ROCM_DISTRIBUTIONS, WheelBuild
from hyperloom.orchestrator.enablement.runtime.stack_actions import RuntimeRequest
from hyperloom.orchestrator.enablement.runtime.targeted_build import BUILD_COMPONENTS, build_wheels
from hyperloom_common import gpu_card
from hyperloom_multibranch.enablement.deliverable import RUNTIME, InstallRequest

log = logging.getLogger(__name__)

_EDITABLE_REF = "editable_ref"
_STEP_TIMEOUT_SEC = 1800


class InstallRefused(ValueError):
    """A request was not installed, and this environment is as it was; the message says why. ``unsupported`` says no
    round of this framework carries such a request out."""

    def __init__(self, why: str, *, unsupported: bool = False) -> None:
        super().__init__(why)
        self.unsupported = unsupported


class EnvironmentChanged(RuntimeError):
    """An install into this environment did not complete, or left it without its ROCm stack; what it replaced is
    gone."""


@dataclass(frozen=True)
class Tried:
    """A request as its trial resolved it. ``directory`` holds the ROCm constraints the trial ran under and its log;
    ``wheels`` are the wheels it built, ``extras`` the extra a wheel's tree was installed with in the trial, by the
    wheel's file name, ``requirements`` the requested packages at the versions it resolved, ``replaces`` the
    distributions the install changes by name, and ``resolved`` what the request named as the trial found it (a
    commit, versions)."""

    request: InstallRequest
    directory: Path
    wheels: tuple[Path, ...] = ()
    requirements: tuple[str, ...] = ()
    index_url: str = ""
    resolved: Mapping[str, object] = field(default_factory=dict)
    extras: Mapping[str, str] = field(default_factory=dict)

    @property
    def built(self) -> tuple[str, ...]:
        """Each wheel as ``name==version``, which installs it from its directory and no index."""
        parsed = (parse_wheel_filename(wheel.name) for wheel in self.wheels)
        return tuple(f"{name}=={version}" for name, version, _build, _tags in parsed)

    @property
    def built_with_extras(self) -> tuple[str, ...]:
        """Each wheel as the trial installed its tree, ``name[extra]==version`` where it was with an extra: what
        brings in the dependencies the extra holds."""
        return tuple(
            requirement.replace("==", f"[{self.extras[wheel.name]}]==") if wheel.name in self.extras else requirement
            for wheel, requirement in zip(self.wheels, self.built)
        )

    @property
    def direct(self) -> Mapping[str, str]:
        """The requested packages that name their own file or URL, by distribution: no index serves them by
        version."""
        return {_name(requirement): requirement for requirement in self.requirements if _names_a_url(requirement)}

    @property
    def replaces(self) -> frozenset[str]:
        return frozenset(_name(requirement) for requirement in (*self.built, *self.requirements))


@dataclass(frozen=True)
class Installed:
    """An install this environment holds: what was tried, and each distribution it installed with its version."""

    tried: Tried
    changed: Mapping[str, str]


def _name(requirement: str) -> str:
    try:
        return canonicalize_name(Requirement(requirement).name)
    except InvalidRequirement:
        return requirement


def _names_a_url(requirement: str) -> bool:
    try:
        return bool(Requirement(requirement).url)
    except InvalidRequirement:
        return False


def _by_file_name(extras: Mapping[str, str]) -> dict[str, str]:
    return {Path(wheel).name: extra for wheel, extra in extras.items()}


def _providers(component: str) -> frozenset[str]:
    """The installed distributions that provide ``component``'s import name, by name."""
    names = importlib.metadata.packages_distributions().get(COMPONENT_LAYOUTS[component].import_name, ())
    return frozenset(canonicalize_name(name) for name in names)


def _exact(requirement: str, resolved: Mapping[str, Mapping[str, str]]) -> str:
    """``requirement`` at the version the trial installed; one that names its own file or URL stays as written."""
    try:
        wanted = Requirement(requirement)
    except InvalidRequirement:
        return requirement
    versions = {canonicalize_name(name): entry.get("version", "") for name, entry in resolved.items()}
    version = versions.get(canonicalize_name(wanted.name), "")
    if wanted.url or not version:
        return requirement
    extras = f"[{','.join(sorted(wanted.extras))}]" if wanted.extras else ""
    return f"{wanted.name}{extras}=={version}"


@dataclass
class Installer:
    """Tries and installs the requests of a run of ``framework``; ``directory`` holds each round's trial, ``run``
    runs every command (as ``subprocess.run`` does), and ``python`` is the interpreter whose packages the server
    runs on, this one. ``touched`` says an install into that interpreter was started, whether or not it ended."""

    framework: str
    directory: Path
    run: Callable[..., Any] = subprocess.run
    python: str = sys.executable
    touched: bool = False

    def try_out(self, round_number: int, request: InstallRequest, patched: Sequence[str]) -> Tried:
        """Try ``request`` in a throwaway venv; ``patched`` are the components the accepted recipe patches. Blocks.

        Raises:
            InstallRefused: The framework carries no such request out, the trial failed, or the install would replace
                a component the accepted patches are cut against.
        """
        directory = self.directory / f"round-{round_number:03d}" / "install"
        tried = self._runtime(request, directory) if request.kind == RUNTIME else self._build(request, directory)
        held = [component for component in patched if tried.replaces & _providers(component)]
        if held:
            raise InstallRefused(
                f"the install replaces {', '.join(held)}, which a kept patch is cut against; "
                "ask for an install before patching what it replaces"
            )
        return tried

    def install(self, tried: Tried) -> Installed:
        """Install what ``tried`` resolved into the interpreter the server runs. Blocks.

        Raises:
            InstallRefused: This interpreter's distributions cannot be read; nothing was installed.
            EnvironmentChanged: The install failed part-way, or the interpreter no longer runs its ROCm stack.
        """
        before = self._distributions()
        if not before:
            raise InstallRefused(f"the distributions of {self.python} cannot be read, so nothing was installed")
        adapter = self._adapter()
        self.touched = True
        log.warning("enablement: installing into %s: %s", self.python, ", ".join((*tried.built, *tried.requirements)))
        failure = ""
        if tried.wheels:
            source = ["--no-index", "--no-deps", "--force-reinstall", "--find-links", str(tried.wheels[0].parent)]
            failure = adapter.install_in_place(self.python, [*source, *tried.built], tried.directory)
        resolved = [*tried.built_with_extras, *tried.requirements]
        failure = failure or adapter.install_in_place(self.python, resolved, tried.directory, index_url=tried.index_url)
        failure = failure or adapter.rocm_failure(self.python)
        after = self._distributions()
        rebuilt = {_name(requirement) for requirement in tried.built}
        changed = {
            name: version
            for name, version in sorted(after.items())
            if before.get(name) != version or canonicalize_name(name) in rebuilt
        }
        if failure or not after:
            raise EnvironmentChanged(failure or f"the distributions of {self.python} cannot be read after the install")
        return Installed(tried, changed)

    def _adapter(self) -> BaseAdapter:
        def run(argv: list[str], env: dict[str, str], cwd: str | None) -> subprocess.CompletedProcess:
            return self.run(
                argv, env=env, cwd=cwd, capture_output=True, text=True, timeout=_STEP_TIMEOUT_SEC, check=False
            )

        return get_adapter(self.framework, run=run)

    def _distributions(self) -> dict[str, str]:
        closure, _assertions = probe_environment_closure(self.python, env=dict(os.environ))
        return dict(closure.get("distributions") or {})

    def _runtime(self, request: InstallRequest, directory: Path) -> Tried:
        adapter = self._adapter()
        wanted = RuntimeRequest.from_payload(request.document)
        action = adapter.build_stack_action(wanted) if wanted is not None else None
        if action is None:
            raise InstallRefused(f"{self.framework} takes no such {RUNTIME} request", unsupported=True)
        if classify_credential_value(action.index_url, option="--extra-index-url"):
            raise InstallRefused("index_url holds a credential; name an index that needs none")
        result = adapter.provision(action, directory)
        if not result.ok:
            raise InstallRefused(f"the trial install failed: {result.error} (log: {result.log_path})")
        venv = result.runtime.python_path
        ours, theirs = (
            adapter.resolved_packages(python, list(UNLABELLED_ROCM_DISTRIBUTIONS)) for python in (self.python, venv)
        )
        swapped = sorted(name for name in ours.keys() | theirs.keys() if theirs.get(name) != ours.get(name))
        if swapped:
            raise InstallRefused(
                f"the install would bring in an index's build of {', '.join(swapped)}, which is not a ROCm one; "
                "pick a version that runs on what is installed, or ask for a build of it"
            )
        built = adapter.checkout_wheel(directory) if action.acquisition_method == _EDITABLE_REF else WheelBuild()
        if built.error:
            raise InstallRefused(f"the checkout of {action.ref} did not build: {built.error}")
        return Tried(
            request,
            directory,
            tuple(Path(wheel) for wheel in built.wheels),
            tuple(_exact(requirement, result.resolved_packages) for requirement in action.packages),
            action.index_url,
            {"ref": result.resolved_ref, "packages": {k: dict(v) for k, v in result.resolved_packages.items()}},
            _by_file_name(built.extras),
        )

    def _build(self, request: InstallRequest, directory: Path) -> Tried:
        document = request.document
        component = str(document.get("component") or "").strip().lower()
        if component not in BUILD_COMPONENTS:
            raise InstallRefused(
                f"no build of {component!r}: a build is one of {', '.join(BUILD_COMPONENTS)}", unsupported=True
            )
        repo_url, ref, source_pr = (
            str(document.get("repo_url") or "").strip(),
            str(document.get("ref") or "").strip(),
            "",
        )
        if ref or repo_url:
            named_repo, ref, source_pr = resolve_build_ref(ref or repo_url, repo_url)
            repo_url = named_repo or repo_url
        action = TargetedBuildAction(
            framework=self.framework,
            component=component,
            capability=str(document.get("capability") or component),
            reason=str(document.get("reason") or ""),
            repo_url=repo_url,
            ref=ref,
            gpu_arch=gpu_card.session_gfx(),
            source_pr_url=source_pr,
        )
        built = build_wheels(action, str(directory), run=self.run)
        if not built.build.ok:
            build = built.build
            raise InstallRefused(
                f"the build of {component} failed ({build.failure_class}): {build.failure_summary} "
                f"(log: {build.build_log_path})"
            )
        return Tried(
            request,
            directory,
            tuple(Path(wheel) for wheel in built.wheels),
            resolved={"versions": dict(built.build.installed_versions)},
            extras=_by_file_name(built.extras),
        )


__all__ = ["EnvironmentChanged", "InstallRefused", "Installed", "Installer", "Tried"]

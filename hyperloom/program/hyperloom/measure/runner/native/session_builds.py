# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The builds a kernel-knob sweep times: patches over a component's pinned commit, built through the
:class:`~hyperloom.measure.runner.native.session.NativeBuildSession` the toolbox builds through, each build's
executables laid once under ``<root>/farms/<key>`` (:func:`lay_executables`, which the toolbox's base build is laid
with too).
"""

from __future__ import annotations

import logging
import shutil
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from hyperloom.contracts.recipe import PATCH_ROOT, PatchRef
from hyperloom.measure.compile import CompileError, CompiledEnvironment
from hyperloom.measure.farm import FarmError, build_farm, built_roots
from hyperloom.measure.jit.native.laying import NativeLayError, sheet_builds
from hyperloom.measure.runner.native.session import BuildStatus, NativeBuildSession
from hyperloom.measure.spec import EnvRoot as SpecEnvRoot

__all__ = ["SessionNativeBuilds", "TreeBuild", "lay_executables"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TreeBuild:
    """One build of a tree: what it came to, its key (none for a tree no build may take), the compile's failure or the
    machine's reason, and the directory of its executables once it is built."""

    status: BuildStatus
    key: str = ""
    detail: str = ""
    bin: Path | None = None


class SessionNativeBuilds:
    """The builds of patches over one component's pinned commit, laid below ``root`` (see the module)."""

    def __init__(self, root: Path, component: str, session: NativeBuildSession) -> None:
        self.root, self.component, self.session = root, component, session

    @property
    def base_commit(self) -> str:
        return self.session.planner.site.commits[self.component]

    def build_patch(self, patch: bytes) -> TreeBuild:
        """The build of ``patch``, a git patch over the base commit (empty for the base as it is), its executables laid
        below ``root``. A patch no build may take is its compile error, with no key; a build whose executables cannot
        be laid is the machine's failure."""
        session, component = self.session, self.component
        stack = session.planner.base_stack(component)
        if patch:
            sha256 = session.compiler.blobs.put(patch)
            stack = replace(stack, patches=(PatchRef(f"{PATCH_ROOT}/{component}/{sha256}.patch", sha256),))
        try:
            outcome = session.build(stack) if patch else session.base(component)
        except CompileError as refused:
            return TreeBuild(BuildStatus.COMPILE_ERROR, detail=str(refused))
        found = TreeBuild(outcome.status, outcome.inputs.key, outcome.detail)
        if found.status is not BuildStatus.BUILT:
            return found
        environment = session.environment(stack) if patch else session.base_environment(component)
        try:
            laid = lay_executables(session, component, found.key, environment, self.root / "farms")
        except (FarmError, NativeLayError, OSError) as unlaid:
            logger.warning("the %s build %s cannot be laid: %s", component, found.key, unlaid)
            return replace(found, status=BuildStatus.INFRA, detail=f"the build cannot be laid: {unlaid}")
        return replace(found, bin=laid)

    def read_upstream(self, path: str) -> str:
        """The text of ``path`` (a path in the upstream tree) at the base commit."""
        sources = self.session.planner.site.sources
        return (sources / self.component / self.base_commit / path).read_text(encoding="utf-8")


def lay_executables(
    session: NativeBuildSession, component: str, key: str, environment: CompiledEnvironment, farms: Path
) -> Path:
    """The directory of the executables of ``component``'s ready build ``key``, compiled to run as ``environment``, laid
    once below ``farms/<key>`` from ``session``'s store.

    Raises:
        FarmError: The build laid no executables of its own.
        NativeLayError: Its outputs in the store are not the ones its environment names.
    """
    farm_dir = farms / key
    laid = farm_dir / component / "bin"
    if laid.is_dir():
        return laid
    builds = sheet_builds(environment.build_refs, session.store, session.planner.site.machine.image_digest)
    roots = [SpecEnvRoot.parse(root.to_document(), "environment.roots") for root in environment.roots]
    farms.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=f".{key[:16]}.", dir=farms))
    farm = build_farm(built_roots(roots, builds), staged, python=sys.executable, read_blob=_no_blob)
    if farm is None or farm.bin != (staged / component / "bin",):
        raise FarmError(f"the {component} build {key} laid no executables of its own")
    try:
        staged.rename(farm_dir)
    except OSError:
        # Another caller laid the same key since the check above: its copy is this build's.
        if not laid.is_dir():
            raise
        shutil.rmtree(staged)
    return laid


def _no_blob(address: str) -> bytes:
    raise FileNotFoundError(f"an executable build lays no recipe file, and {address} was asked for")

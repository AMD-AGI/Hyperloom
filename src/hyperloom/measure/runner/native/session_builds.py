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
from enum import Enum
from pathlib import Path

from hyperloom.contracts.recipe import PATCH_ROOT, ComponentPatches, PatchRef
from hyperloom.measure.compile import CompileError, CompiledEnvironment
from hyperloom.measure.farm import FarmError, build_farm, built_roots
from hyperloom.measure.jit.native.laying import NativeLayError, sheet_builds
from hyperloom.measure.runner.native.session import NativeBuildSession
from hyperloom.measure.spec import EnvRoot as SpecEnvRoot

__all__ = ["SessionNativeBuilds", "TreeBuild", "TreeBuildStatus", "lay_executables"]

logger = logging.getLogger(__name__)

_UTF8 = "utf-8"


class TreeBuildStatus(Enum):
    """What a build of a tree came to: built, the candidate's compile error, or the machine's failure."""

    BUILT = "built"
    COMPILE_ERROR = "compile_error"
    INFRA = "infra"


@dataclass(frozen=True)
class TreeBuild:
    """One build of a tree: what it came to, its key (none for a tree no build may take), whether another request built
    it first, the compile's failure or the machine's reason, and the directory of its executables once it is built."""

    status: TreeBuildStatus
    key: str = ""
    reused: bool = False
    detail: str = ""
    bin: Path | None = None

    def to_record(self) -> dict[str, object]:
        """The build as a round's record names it."""
        return {"status": self.status.value, "key": self.key, "reused": self.reused, "detail": self.detail[-2000:]}


class SessionNativeBuilds:
    """The builds of patches over one component's pinned commit, laid below ``root`` (see the module)."""

    def __init__(self, root: Path, component: str, session: NativeBuildSession) -> None:
        self.root, self.component, self.session = root, component, session

    @property
    def base_commit(self) -> str:
        return self.session.planner.site.commits[self.component]

    def build_patch(self, patch: bytes) -> TreeBuild:
        """The build of ``patch``, a git patch over the base commit (empty for the base as it is), its executables laid
        below ``root``; a build whose executables cannot be laid is the machine's failure."""
        stack = self._stack(patch)
        return self._laid(self._build(stack), stack)

    def read_upstream(self, path: str) -> str:
        """The text of ``path`` (a path in the upstream tree) at the base commit."""
        sources = self.session.planner.site.sources
        return (sources / self.component / self.base_commit / path).read_text(encoding=_UTF8)

    def _laid(self, found: TreeBuild, stack: ComponentPatches) -> TreeBuild:
        if found.status is not TreeBuildStatus.BUILT:
            return found
        environment = (
            self.session.environment(stack) if stack.patches else self.session.base_environment(self.component)
        )
        try:
            return replace(found, bin=self._lay(found.key, environment))
        except (FarmError, NativeLayError, OSError) as unlaid:
            logger.warning("the %s build %s cannot be laid: %s", self.component, found.key, unlaid)
            return replace(found, status=TreeBuildStatus.INFRA, detail=f"the build cannot be laid: {unlaid}")

    def _stack(self, patch: bytes) -> ComponentPatches:
        base = self.session.planner.base_stack(self.component)
        if not patch:
            return base
        sha256 = self.session.compiler.blobs.put(patch)
        return replace(base, patches=(PatchRef(f"{PATCH_ROOT}/{self.component}/{sha256}.patch", sha256),))

    def _build(self, stack: ComponentPatches) -> TreeBuild:
        try:
            outcome = self.session.build(stack) if stack.patches else self.session.base(self.component)
        except CompileError as refused:
            return TreeBuild(TreeBuildStatus.COMPILE_ERROR, detail=str(refused))
        return TreeBuild(TreeBuildStatus(outcome.status.value), outcome.inputs.key, outcome.reused, outcome.detail)

    def _lay(self, key: str, environment: CompiledEnvironment) -> Path:
        return lay_executables(self.session, self.component, key, environment, self.root / "farms")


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
    staged = Path(tempfile.mkdtemp(prefix=f".{key[:16]}.", dir=_directory(farms)))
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


def _directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

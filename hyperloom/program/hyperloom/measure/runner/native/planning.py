# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which stacks need a native build, and the key of each: the compile's side of native builds.

:class:`NativePlanner` is the :class:`~hyperloom.measure.jit.native.needs.NativePlan` an environment compiler is given when
native builds are configured. A stack of a component that has a native recipe and changes a native file of its package
layout (one its ``native`` patterns name: a ``.cu`` or a header where the component's build compiles it, vLLM's
``csrc``; one inside the package is an ordinary file) is planned like a build runner plans it
(:func:`~hyperloom.measure.runner.native.builder.plan`): applied over the checkout of the component's pinned upstream
commit, which yields the key, and its files inside the installed package, which the farm lays like a package root's. A
stack that changes only Python is left to the package layout, as before. A recipe that makes executables (and no
package) compiles to an executable root, which lays no file. The planner keeps how to lay what it planned by key
(:data:`Lay`), so the build runner of a key can build it. :meth:`NativePlanner.base` plans the build of a component's
upstream commit as it is, the empty stack, at the commit the site pins for it.

Refused here, at submission, naming the path: a change to the build definition (``CMakeLists.txt``, ``setup.py`` and the
other files of :data:`~hyperloom.measure.runner.native.recipes.NATIVE_BUILD_REFUSE`, and anything below a ``cmake/``
directory), which would run arbitrary code at build time; a change to a build product (a compiled file, which the
layout's ``refuse`` patterns name), naming the pattern; where the component is built from a checkout, a file its
layout neither places nor names native, which no measurement takes (a checkout's layout names every file it lets in
native); and a stack whose upstream commit has no checkout here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from functools import partial
from pathlib import Path, PurePosixPath

from hyperloom.common.outside_facts.component_layout import CHECKOUT_BASE
from hyperloom.contracts.recipe import ComponentPatches
from hyperloom.measure.compile import (
    COMPONENT_LAYOUTS,
    BlobStore,
    PatchApplyError,
    UnsupportedComponentError,
    patch_targets,
)
from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.measure.jit.native.needs import EXECUTABLE_ROOT, EnvEntry, EnvRoot, NativeStack
from hyperloom.measure.jit.native.key import BuildInputs
from hyperloom.measure.jit.native.store import BuildInfraError
from hyperloom.measure.runner.native.builder import BuildMachine, BuildRequest, LaidTree, lay_tree, plan
from hyperloom.measure.runner.native.recipes import NATIVE_BUILD_REFUSE, NativeRecipe

__all__ = ["Lay", "NativePlanner", "NativeSite"]

#: A directory whose files are build definition, whatever their names.
_BUILD_DEFINITION_DIRS = frozenset({"cmake"})
#: A planned build as a build runner takes it: it lays the build's tree below a work directory, its files read from
#: the blob store (nothing of the candidate runs then), for the child that compiles it.
Lay = Callable[[BlobStore, Path], LaidTree]


@dataclass(frozen=True)
class NativeSite:
    """What every build of a session shares: where the outputs run (``machine``), the recipe of each component that can
    be built, the directory of upstream checkouts (``<sources>/<component>/<upstream_ref>``), the image's directory
    of installed packages (``site-packages``), which outputs equal to the image's are left out against, the
    upstream commit of each component the session builds from as it is (``commits``), and the CPUs every compile is
    pinned to (``build_cpus``, ``""`` for any: :func:`~hyperloom.measure.runner.native.isolated.build_cpus`)."""

    machine: BuildMachine
    recipes: Mapping[str, NativeRecipe]
    sources: Path
    image_root: Path
    commits: Mapping[str, str] = field(default_factory=dict)
    build_cpus: str = ""


class NativePlanner:
    """The native build each stack needs (see the module), on ``site``; ``layouts`` are the package layouts that say
    which files are native (their ``native`` patterns) and which no build takes (their ``refuse`` patterns)."""

    def __init__(
        self, site: NativeSite, blobs: BlobStore, layouts: Mapping[str, ComponentLayoutSpec] = COMPONENT_LAYOUTS
    ) -> None:
        self.site, self._blobs, self._layouts = site, blobs, layouts
        self._planned: dict[str, Lay] = {}

    def __call__(self, component: ComponentPatches) -> NativeStack | None:
        recipe = self.site.recipes.get(component.component)
        layout = self._layouts.get(component.component)
        if recipe is None or layout is None or not self._changes_native(component, recipe, layout):
            return None
        return self._plan(component, recipe)

    def base(self, component: str) -> NativeStack:
        """The build of ``component``'s upstream commit as the site pins it, no patch laid over it (:meth:`base_stack`).

        Raises:
            UnsupportedComponentError: As :meth:`base_stack`.
        """
        return self._plan(self.base_stack(component), self.site.recipes[component])

    def base_stack(self, component: str) -> ComponentPatches:
        """``component`` at the upstream commit the site pins, with no patch.

        Raises:
            UnsupportedComponentError: The commit the site pins has no checkout.
        """
        commit = self.site.commits.get(component)
        return ComponentPatches(component, str(self._upstream(component, commit)), commit)

    def _upstream(self, component: str, upstream_ref: str) -> Path:
        upstream = self.site.sources / component / upstream_ref
        if not upstream.is_dir():
            raise UnsupportedComponentError(
                f"{component} at {upstream_ref} has no upstream checkout to build from; its native files cannot be "
                "measured until one is staged"
            )
        return upstream

    def _plan(self, component: ComponentPatches, recipe: NativeRecipe) -> NativeStack:
        upstream = self._upstream(component.component, component.upstream_ref)
        request = BuildRequest(recipe, component, upstream, self.site.image_root, self.site.machine)
        inputs, root = plan(request, self._blobs)
        self.remember(inputs, partial(lay_tree, request, root))
        if recipe.executables:
            return NativeStack(inputs, (), EXECUTABLE_ROOT)
        return NativeStack(inputs, _package_entries(root, recipe))

    def remember(self, inputs: BuildInputs, lay: Lay) -> None:
        """Keep how to lay the build of ``inputs``' key, for the build runner of the key (:meth:`planned`)."""
        self._planned[inputs.key] = lay

    def planned(self, inputs: BuildInputs) -> Lay:
        """What lays the build planned under ``inputs``' key.

        Raises:
            BuildInfraError: Nothing was planned under it in this process (a restart since): the build is retried once
                the request is planned again, never built from nothing.
        """
        found = self._planned.get(inputs.key)
        if found is None:
            raise BuildInfraError(f"no stack of {inputs.component} was planned under {inputs.key} in this process")
        return found

    def _changes_native(self, component: ComponentPatches, recipe: NativeRecipe, layout: ComponentLayoutSpec) -> bool:
        """Whether the stack changes a native file of the package layout; a change no native build takes is refused."""
        native = False
        for ref in component.patches:
            text = self._blobs.get(ref.sha256).decode("utf-8", errors="replace")
            for relative in patch_targets(text, recipe.source_dir, ref.path):
                path = PurePosixPath(recipe.source_dir, relative).as_posix()
                refusal = _refusal(relative, path, component.component, layout)
                if refusal is not None:
                    raise PatchApplyError(f"{ref.path}: {path!r} is {refusal}")
                native = native or layout.native_by(path) is not None
        return native


def _refusal(relative: str, path: str, component: str, layout: ComponentLayoutSpec) -> str | None:
    """What the upstream path ``path`` (``relative`` to the component's build directory) is, when no native build of
    ``component`` takes a change to it: its build definition, a build product, or a file a checkout's layout neither
    places nor names native; ``None`` for any other file."""
    parts = PurePosixPath(relative).parts
    named = next((pattern for pattern in NATIVE_BUILD_REFUSE if fnmatchcase(parts[-1], pattern)), None)
    directory = next((part for part in parts[:-1] if part in _BUILD_DEFINITION_DIRS), None)
    if named is not None or directory is not None:
        what = f"a build definition ({named})" if named else f"below the build definition directory {directory}/"
        return f"{what} of {component}; a native build does not take a change to how it is built"
    if (pattern := layout.refused_by(path)) is not None:
        return f"a build product of {component} ({pattern}), never a source a native build takes from a patch"
    if layout.native_by(path) is None and layout.source_base == CHECKOUT_BASE:
        prefixes = ", ".join(f"{section.prefix}/" for section in layout.sections)
        return (
            f"outside the checkout's sections ({prefixes}) and no native source of {component}'s build; no "
            "measurement takes a change to it"
        )
    return None


def _package_entries(root: EnvRoot, recipe: NativeRecipe) -> tuple[EnvEntry, ...]:
    """The stack's files inside the installed package, package-relative: the farm lays them over the image's package."""
    package = PurePosixPath(recipe.package_dir, recipe.import_name).parts
    return tuple(
        replace(entry, path=PurePosixPath(*parts[len(package) :]).as_posix())
        for entry in root.entries
        if (parts := PurePosixPath(entry.path).parts)[: len(package)] == package and len(parts) > len(package)
    )

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The enablement handover a session starts from, and the environment it has to find.

``hyperloom enablement`` repairs a combo whose baseline cannot serve and leaves a handover directory
(:mod:`hyperloom.contracts.enablement_handover`): the launch the repaired baseline was measured with, the source
patches it kept, what it changed in the environment in place, and its verdict. A session given one
(:data:`HANDOVER_OPTION`) takes it over in three steps, each owned here:

* :func:`accept_handover` reads it once, where the command line is checked, and refuses one no session can start
  from: a combo that was not enabled, a runtime or a native build provisioned beside the image's, patches that are not
  applied in the environment, or another image than the one this host declares;
* :func:`keep_handover` copies it into the session directory, so every later run over that directory (a resume,
  ``final-only``, a conc sweep) reads the session's own copy (:func:`kept_handover`);
* :func:`require_environment` refuses to measure anywhere but in the environment that was handed over.

The repairs stay where the enablement made them, in the environment: the session's recipes do not carry them, and the
root recipe names each one as unexpressed instead (:meth:`SessionHandover.unexpressed`).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from hyperloom.common.provenance import probe_environment_closure
from hyperloom.contracts.enablement_handover import (
    BASE_LAUNCH_FILE,
    HANDOVER_FILE,
    Handover,
    HandoverComponent,
    HandoverError,
    Inventory,
    file_sha256,
    read_handover,
)
from hyperloom.contracts.recipe import PATCH_ROOT
from hyperloom.measure.compile import COMPONENT_LAYOUTS, CompileError, PackageBase, component_bases
from hyperloom_common.shared_storage import make_shared_dirs

HANDOVER_OPTION = "--enablement-handover"
#: What a recipe says of a source patch the environment holds and it does not.
_PATCH = "patch"
_ACTIVE_RUNTIME = "active_runtime"
_DIFF_HEADER = re.compile(r"^diff --git a/(?P<old>\S+) b/(?P<new>\S+)$", re.MULTILINE)
_GIT_TIMEOUT_SECONDS = 120


class HandoverRefused(ValueError):
    """No session can start from the handover; the message says why."""


class EnvironmentMismatch(RuntimeError):
    """The environment is not the one the session's handover was written in; the message lists each difference."""


def _detail(text: str) -> str:
    return "_".join(text.split())


@dataclass(frozen=True)
class SessionHandover:
    """A handover a session starts from, in ``directory``."""

    directory: Path
    handover: Handover

    @property
    def base_launch(self) -> Path:
        """The launch the repaired baseline was measured with, the session's base."""
        return self.directory / BASE_LAUNCH_FILE

    def unexpressed(self) -> tuple[str, ...]:
        """What the environment holds that no recipe of the session carries: what the handover names, each source
        patch applied in place, the setup commands that ran, each whole file that was installed, and the distributions
        whose versions the setup changed."""

        environment = self.handover.environment
        entries = {
            *self.handover.unexpressed,
            *(
                f"{_PATCH}:{_detail(patch.path.removeprefix(f'{PATCH_ROOT}/'))}"
                for component in self.handover.components
                for patch in component.patches
            ),
            *(f"kept_artifacts:{_detail(installed.target)}" for installed in environment.files),
        }
        if environment.setup is not None:
            entries.add("setup_commands")
        if environment.inventory is not None and environment.inventory.changed:
            entries.add("environment_closure")
        return tuple(sorted(entries))

    def upstream_commit(self, component: str) -> str:
        """The commit ``component``'s source sat at before the enablement patched it, ``""`` when the handover names
        none: a checkout the enablement committed its repairs to has no upstream commit at its ``HEAD``."""

        found = next((entry for entry in self.handover.components if entry.component == component), None)
        return "" if found is None else found.base_commit

    def summary(self) -> dict[str, object]:
        """What a session records of the handover it started from: the enablement session, the sha256 of
        ``handover.json``, the session's copy, and what its recipes leave unexpressed."""

        return {
            "session_id": self.handover.identity.session_id,
            "sha256": file_sha256(self.directory / HANDOVER_FILE),
            "directory": str(self.directory),
            "unexpressed": list(self.unexpressed()),
        }


def _read(directory: Path) -> Handover:
    try:
        return read_handover(directory)
    except (OSError, HandoverError) as exc:
        raise HandoverRefused(f"{HANDOVER_OPTION} {directory} is no handover a session can read: {exc}") from exc


def accept_handover(directory: Path, image_digest: str) -> SessionHandover:
    """The handover in ``directory``, for a session on the image ``image_digest`` (``""`` when the host declares none).

    Raises:
        HandoverRefused: The directory holds no readable handover, or one no session can start from.
    """

    handover = _read(directory)
    where = f"{HANDOVER_OPTION} {directory}"
    if not handover.verdict.enabled:
        raise HandoverRefused(
            f"{where} hands over a combo the enablement did not enable ({handover.verdict.stop_reason}); there is no "
            "baseline to start from"
        )
    if any(entry.split(":")[0] == _ACTIVE_RUNTIME for entry in handover.unexpressed):
        raise HandoverRefused(
            f"{where} was measured on a runtime or a native build the enablement provisioned beside the image's, which"
            " a multi-branch session cannot take over; optimize this combo with `hyperloom optimize`"
        )
    apart = [entry.component for entry in handover.components if not entry.applied_in_place]
    if apart:
        raise HandoverRefused(
            f"{where} names patches of {', '.join(apart)} that are not applied in the environment; a session takes"
            " over the patches an enablement left applied in place"
        )
    handed = handover.identity.image_digest
    if handed and handed != image_digest:
        raise HandoverRefused(
            f"{where} was written on the image {handed}, and this host declares {image_digest or 'none'}; a handover"
            " is taken over in the environment it was written in"
        )
    return SessionHandover(directory, handover)


def kept_handover(kept: Path) -> SessionHandover | None:
    """The handover a session keeps in ``kept``; ``None`` for a session that started from none.

    Raises:
        HandoverError: The copy is no longer the handover it names.
    """

    if not (kept / HANDOVER_FILE).is_file():
        return None
    return SessionHandover(kept, read_handover(kept))


def keep_handover(source: Path, kept: Path) -> SessionHandover:
    """The session's copy, in ``kept``, of the handover in ``source``, made unless the session keeps one already.

    Raises:
        HandoverRefused: ``source`` cannot be read as a handover any more.
        OSError: The copy cannot be written.
    """

    if not (kept / HANDOVER_FILE).is_file():
        handover = _read(source)
        for name in (*(ref.path for ref in handover.files()), BASE_LAUNCH_FILE, HANDOVER_FILE):
            make_shared_dirs((kept / name).parent)
            shutil.copyfile(source / name, kept / name)
    return SessionHandover(kept, read_handover(kept))


def _file_differences(handover: Handover) -> list[str]:
    differences = []
    for installed in handover.environment.files:
        try:
            found = file_sha256(Path(installed.target))
        except OSError:
            found = "missing"
        if found != installed.copy.sha256:
            differences.append(
                f"{installed.target} is not the file the enablement installed there (sha256 {found}, handed over as "
                f"{installed.copy.path} with {installed.copy.sha256})"
            )
    return differences


def _reverts(tree: Path, patch: Path) -> bool:
    """Whether ``patch`` reverts in ``tree``, which then holds the files as they were before it."""

    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(tree.parent), "LC_ALL": "C"}
    command = ["git", "apply", "--reverse", "-p1", "--whitespace=nowarn", str(patch)]
    try:
        done = subprocess.run(
            command, cwd=tree, env=env, capture_output=True, timeout=_GIT_TIMEOUT_SECONDS, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def _stage(tree: Path, text: str, component: HandoverComponent, bases: dict[str, PackageBase]) -> None:
    """Copy the installed files the patch ``text`` names into ``tree``, at their upstream paths, each the first time."""

    layout = COMPONENT_LAYOUTS[component.component]
    for header in _DIFF_HEADER.finditer(text):
        for upstream in {header["old"], header["new"]}:
            placed = layout.spec.place(upstream)
            base = None if placed is None else bases.get(placed[0].base)
            staged = tree / upstream
            if base is None or staged.exists() or not (base.path / placed[1]).is_file():
                continue
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base.path / placed[1], staged)


def _unapplied(directory: Path, component: HandoverComponent) -> str | None:
    """The first patch of ``component``, from the last one back, that the installed source does not hold; ``None``
    when its whole stack reverts from the files as they are installed."""

    if component.component not in COMPONENT_LAYOUTS:
        return f"{component.component} has no package layout to find its patched files by"
    try:
        bases = component_bases(COMPONENT_LAYOUTS[component.component])
    except CompileError as exc:
        return f"the source of {component.component} cannot be found: {exc}"
    with tempfile.TemporaryDirectory(prefix="hl-handover-") as scratch:
        tree = Path(scratch) / "tree"
        tree.mkdir()
        for ref in reversed(component.patches):
            _stage(tree, (directory / ref.path).read_text(encoding="utf-8", errors="replace"), component, bases)
            if not _reverts(tree, directory / ref.path):
                return f"{ref.path} is not applied to the installed {component.component}"
    return None


def _inventory_differences(inventory: Inventory, python: str) -> list[str]:
    closure, _ = probe_environment_closure(python, env=os.environ)
    if not closure:
        return [f"the interpreter {python} the server runs with cannot be read"]
    differences = []
    if closure["interpreter_tag"] != inventory.interpreter_tag:
        differences.append(
            f"the server runs Python {closure['interpreter_tag']} ({python}), the handover was measured on "
            f"{inventory.interpreter_tag}"
        )
    installed = closure["distributions"]
    for name in sorted(inventory.changed):
        found, handed = installed.get(name, ""), inventory.distributions.get(name, "")
        if found != handed:
            differences.append(
                f"{name} is {found or 'not installed'}, the handover was measured with {handed or 'it removed'}"
            )
    return differences


def environment_differences(session: SessionHandover, python: str) -> list[str]:
    """How the environment differs from the one ``session``'s handover was written in: an installed file with other
    content, a patch the installed source does not hold, and, read with ``python``, the interpreter the session's
    server runs with, another interpreter version or another version of a distribution the setup changed."""

    handover = session.handover
    differences = _file_differences(handover)
    differences += filter(None, (_unapplied(session.directory, component) for component in handover.components))
    if handover.environment.inventory is not None:
        differences += _inventory_differences(handover.environment.inventory, python)
    return differences


def require_environment(session: SessionHandover, python: str) -> None:
    """Refuse an environment that is not the one ``session``'s handover was written in.

    Raises:
        EnvironmentMismatch: Naming each difference, and what the handover carries to rebuild the environment from.
    """

    differences = environment_differences(session, python)
    if not differences:
        return
    setup = session.handover.environment.setup
    rebuild = [] if setup is None else [f"run {session.directory / setup.script.path}"]
    if session.handover.components:
        rebuild.append(f"apply the patches under {session.directory / PATCH_ROOT} to the installed packages, in order")
    if session.handover.environment.files:
        rebuild.append("install the files handover.json lists at their targets")
    raise EnvironmentMismatch(
        "the environment is not the one the enablement handover was written in: "
        + "; ".join(differences)
        + ". A repair made in place is gone once its container restarts; the session does not rebuild it. To rebuild"
        f" it: {'; '.join(rebuild) or 'start from the image the handover names'}."
    )


__all__ = [
    "HANDOVER_OPTION",
    "EnvironmentMismatch",
    "HandoverRefused",
    "SessionHandover",
    "accept_handover",
    "environment_differences",
    "keep_handover",
    "kept_handover",
    "require_environment",
]

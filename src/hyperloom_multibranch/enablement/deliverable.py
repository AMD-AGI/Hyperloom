# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What one specialist session delivers: a change to the launch, patches, setup commands and whole files.

The specialist writes ``specialist_done.json`` as the mandate names its fields. The launch changes of its
``proposal_set`` are laid one over the other, in order, into the one change the round is tested with. The patches are
not read from that file: they are its worktree's change, which the bench adds.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from hyperloom.contracts.recipe import ComponentChange, ConfigDelta, RecipeDelta, RecipeError

#: The requests of the mandate's Rung 3 and Rung 5, which no round of this command carries out.
UNSUPPORTED_REQUESTS = ("needs_runtime", "needs_targeted_build")


class DeliverableError(ValueError):
    """``specialist_done.json`` does not hold what the mandate asks for; the message names the field."""


@dataclass(frozen=True)
class ArtifactRequest:
    """A whole file to install: ``source`` in the specialist's worktree or workspace, written to ``target``."""

    source: str
    target: str


@dataclass(frozen=True)
class Deliverable:
    """One session's result. ``unsupported`` holds each request of :data:`UNSUPPORTED_REQUESTS` it made, with the
    request's name under ``kind``; ``refusal`` says why the result cannot be taken, empty when it can; ``sources``
    are the trees its whole files may come from, the session's worktree and workspace."""

    config: ConfigDelta = field(default_factory=ConfigDelta)
    patches: tuple[ComponentChange, ...] = ()
    setup_commands: tuple[str, ...] = ()
    artifacts: tuple[ArtifactRequest, ...] = ()
    unsupported: tuple[Mapping[str, object], ...] = ()
    summary: str = ""
    refusal: str = ""
    sources: tuple[Path, ...] = ()

    @property
    def change(self) -> RecipeDelta:
        """What the round's test adds to the accepted recipe."""
        return RecipeDelta(config=self.config, components=self.patches)

    @property
    def changes_nothing(self) -> bool:
        unchanged = self.change.fingerprint() == RecipeDelta().fingerprint()
        return unchanged and not self.setup_commands and not self.artifacts


def _strings(value: object, what: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise DeliverableError(f"{what} must be a list of strings")
    return tuple(item.strip() for item in value if item.strip())


def _launch_change(proposals: object) -> ConfigDelta:
    """The launch changes of ``proposal_set``, a later entry over an earlier one."""
    if proposals is None:
        return ConfigDelta()
    if not isinstance(proposals, list) or not all(isinstance(entry, Mapping) for entry in proposals):
        raise DeliverableError("proposal_set must be a list of objects")
    args: list[str] = []
    removed: list[str] = []
    envs: dict[str, str] = {}
    unset: list[str] = []
    for entry in proposals:
        added = entry.get("extra_server_args") or ""
        set_envs = entry.get("extra_envs") or {}
        if not isinstance(added, str) or not isinstance(set_envs, Mapping):
            raise DeliverableError("extra_server_args must be a string and extra_envs an object")
        args += [added.strip()] if added.strip() else []
        removed += _strings(entry.get("remove_server_args"), "remove_server_args")
        envs.update({str(name): str(value) for name, value in set_envs.items()})
        unset += _strings(entry.get("unset_envs"), "unset_envs")
    try:
        return ConfigDelta(
            server_args=" ".join(args),
            remove_args=tuple(dict.fromkeys(removed)),
            envs=envs,
            unset_envs=tuple(name for name in dict.fromkeys(unset) if name not in envs),
        )
    except RecipeError as exc:
        raise DeliverableError(f"proposal_set does not form a launch change: {exc}") from exc


def _artifacts(value: object) -> tuple[ArtifactRequest, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(entry, Mapping) for entry in value):
        raise DeliverableError("artifacts_written must be a list of objects")
    found = []
    for entry in value:
        source, target = entry.get("source"), entry.get("target")
        if not isinstance(source, str) or not isinstance(target, str) or not source.strip() or not target.strip():
            raise DeliverableError("an artifact names its source and its target")
        found.append(ArtifactRequest(source.strip(), target.strip()))
    return tuple(found)


def read_deliverable(document: object) -> Deliverable:
    """The deliverable ``specialist_done.json`` holds, without its patches.

    Raises:
        DeliverableError: The document is not an object, or a field is not what the mandate asks for.
    """
    if not isinstance(document, Mapping):
        raise DeliverableError("specialist_done.json must hold an object")
    unsupported = tuple(
        {"kind": name, **(request if isinstance(request, Mapping) else {"request": request})}
        for name in UNSUPPORTED_REQUESTS
        if (request := document.get(name))
    )
    return Deliverable(
        config=_launch_change(document.get("proposal_set")),
        setup_commands=_strings(document.get("setup_commands"), "setup_commands"),
        artifacts=_artifacts(document.get("artifacts_written")),
        unsupported=unsupported,
        summary=str(document.get("summary") or "").strip(),
    )


__all__ = ["UNSUPPORTED_REQUESTS", "ArtifactRequest", "Deliverable", "DeliverableError", "read_deliverable"]

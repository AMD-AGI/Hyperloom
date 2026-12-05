# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The handover an enablement leaves for the session that continues from it.

A handover is a directory. ``handover.json`` (:class:`Handover`) names every other file in it by content hash:

* ``base_launch.json``: the launch the repaired baseline was measured with, as a ``hyperloom-base-launch/1`` record a
  later session takes as its ``--reference-script``;
* ``patch/<component>/``: per component, the ordered source patches, relative to the component's upstream repository;
* ``setup.sh`` and ``files/``: the setup commands that ran in place and the whole files that were installed, each with
  the file it replaced when one was kept;
* the verdict: whether the combo was enabled, what the baseline measured, and whether the image, the patches and the
  launch rebuild the environment.

``unexpressed`` names what the measured environment had that the handover does not carry, in the vocabulary a recipe
uses (:data:`~hyperloom.contracts.recipe.UNEXPRESSED_KINDS`), so a reader copies the entries into its recipe as they
are. A handover of an enablement that did not succeed carries its verdict alone.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import TypeVar

from hyperloom_common.contract_fields import ContractFields, field_names
from hyperloom_common.io import atomic_write_json
from inference_suite.contracts import BaseLaunch

from .recipe import DIGEST_PREFIX, PatchRef, RecipeError, check_unexpressed

HANDOVER_SCHEMA = "hyperloom-enablement-handover/1"
HANDOVER_FILE = "handover.json"
BASE_LAUNCH_FILE = "base_launch.json"
SETUP_SCRIPT_FILE = "setup.sh"
FILES_ROOT = "files"
#: The parts every handover document holds, the failed one's empty.
HANDOVER_PARTS = ("identity", "launch", "components", "environment", "unexpressed", "verdict")

#: What a verdict may name as its origin; the last is a session whose lane never opened.
ORIGIN_NONE = "none"
ORIGINS = ("boot", "eval", ORIGIN_NONE)

_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_COMMIT = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_LAUNCH_DIGEST = re.compile(rf"{DIGEST_PREFIX}[0-9a-f]{{64}}")
_IMAGE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


class HandoverError(ValueError):
    """A handover, its document or a file of its directory breaks the contract."""


_FIELDS = ContractFields(HandoverError)
_T = TypeVar("_T")


class Rebuild(str, Enum):
    """Whether the image, the patches and the launch of a handover rebuild the environment it was measured in."""

    #: Nothing ran in place and nothing is left unexpressed.
    FROM_HANDOVER = "from_handover"
    #: Setup commands ran or whole files were installed; the handover carries them, and no clean host has replayed them.
    UNVERIFIED = "unverified"
    #: The environment holds something the handover does not carry.
    NO = "no"


def _from_fields(kind: type[_T], fields: Mapping[str, object], what: str) -> _T:
    try:
        return kind(**fields)
    except TypeError as exc:
        raise HandoverError(f"{what} lacks a field: {exc}") from exc


def _optional_text(value: object, what: str) -> str:
    return _FIELDS.text(value, what) if value != "" else ""


def _file_path(value: object, what: str) -> str:
    path = _FIELDS.text(value, what)
    parts = PurePosixPath(path).parts
    if "\\" in path or str(PurePosixPath(path)) != path or PurePosixPath(path).is_absolute() or ".." in parts:
        raise HandoverError(f"{what} must be a relative path inside the handover directory, got {path!r}")
    return path


@dataclass(frozen=True)
class FileRef:
    """One file of the handover directory and its content hash."""

    path: str
    sha256: str

    def __post_init__(self) -> None:
        _file_path(self.path, "a handover file")
        _FIELDS.sha256(self.sha256, f"the sha256 of {self.path}")

    def to_document(self) -> dict[str, object]:
        return {"path": self.path, "sha256": self.sha256}

    @classmethod
    def from_document(cls, document: object) -> FileRef:
        fields = _FIELDS.known(document, ("path", "sha256"), "a handover file")
        return cls(path=fields.get("path"), sha256=fields.get("sha256"))


@dataclass(frozen=True)
class HandoverIdentity:
    """Which session wrote the handover, with which release, and what it enabled.

    ``image_ref`` and ``image_digest`` are the image the writing host declared; both are ``""`` when it declared none.
    """

    session_id: str
    writer_version: str
    model: str
    framework: str
    board: str
    workload: str
    tp: int
    ep: int
    image_ref: str = ""
    image_digest: str = ""

    def __post_init__(self) -> None:
        for name in ("session_id", "writer_version", "model", "framework", "board", "workload"):
            _FIELDS.text(getattr(self, name), f"the handover's {name}")
        _FIELDS.integer(self.tp, "the handover's tp", minimum=1)
        _FIELDS.integer(self.ep, "the handover's ep", minimum=1)
        _optional_text(self.image_ref, "the handover's image ref")
        if self.image_digest:
            _FIELDS.matching(_IMAGE_DIGEST, self.image_digest, "the handover's image digest")

    def to_document(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in field_names(type(self))}

    @classmethod
    def from_document(cls, document: object) -> HandoverIdentity:
        what = "the handover's identity"
        return _from_fields(cls, _FIELDS.known(document, field_names(cls), what), what)


@dataclass(frozen=True)
class HandoverComponent:
    """One component's source patches, in the order they were applied.

    The patches are relative to the component's upstream repository. ``base_commit`` is the commit the component's
    source tree sat at when the session started (``""`` for a tree that is no git checkout), and ``dist_version`` the
    version of its installed distribution (``""`` when none was read); a reader resolves the upstream commit from them.
    ``applied_in_place`` says the environment the handover was written in already holds the patches, so a reader that
    stays in that environment must not apply them again.
    """

    component: str
    patches: tuple[PatchRef, ...]
    applied_in_place: bool
    base_commit: str = ""
    dist_version: str = ""

    def __post_init__(self) -> None:
        _FIELDS.matching(_COMPONENT, self.component, "a component name")
        if not self.patches:
            raise HandoverError(f"the component {self.component} names no patch")
        _FIELDS.unique([patch.path for patch in self.patches], f"patches of {self.component}")
        _FIELDS.boolean(self.applied_in_place, f"applied_in_place of {self.component}")
        if self.base_commit:
            _FIELDS.matching(_COMMIT, self.base_commit, f"the base commit of {self.component}")
        _optional_text(self.dist_version, f"the distribution version of {self.component}")

    def to_document(self) -> dict[str, object]:
        return {
            "component": self.component,
            "patches": [patch.to_document() for patch in self.patches],
            "applied_in_place": self.applied_in_place,
            "base_commit": self.base_commit,
            "dist_version": self.dist_version,
        }

    @classmethod
    def from_document(cls, document: object) -> HandoverComponent:
        what = "a handover component"
        fields = _FIELDS.known(document, field_names(cls), what)
        try:
            patches = tuple(map(PatchRef.from_document, _FIELDS.items(fields.get("patches"), "patches")))
        except RecipeError as exc:
            raise HandoverError(str(exc)) from exc
        return _from_fields(cls, {**fields, "patches": patches}, what)


@dataclass(frozen=True)
class SetupScript:
    """The setup commands that ran in place, as one script, and the sha256 of each command as it ran."""

    script: FileRef
    commands: tuple[str, ...]

    def __post_init__(self) -> None:
        for digest in _FIELDS.string_tuple(self.commands, "the setup commands"):
            _FIELDS.sha256(digest, "a setup command's sha256")
        if not self.commands:
            raise HandoverError("a setup script holds at least one command")

    def to_document(self) -> dict[str, object]:
        return {"script": self.script.to_document(), "commands": list(self.commands)}

    @classmethod
    def from_document(cls, document: object) -> SetupScript:
        fields = _FIELDS.known(document, ("script", "commands"), "the setup script")
        return cls(
            script=FileRef.from_document(fields.get("script")),
            commands=_FIELDS.strings(fields.get("commands"), "the setup commands"),
        )


@dataclass(frozen=True)
class InstalledFile:
    """A whole file installed at ``target``: its copy in the handover, and the file it replaced when one was kept."""

    target: str
    copy: FileRef
    original: FileRef | None = None

    def __post_init__(self) -> None:
        _FIELDS.text(self.target, "an installed file's target")

    def to_document(self) -> dict[str, object]:
        return {
            "target": self.target,
            "copy": self.copy.to_document(),
            "original": None if self.original is None else self.original.to_document(),
        }

    @classmethod
    def from_document(cls, document: object) -> InstalledFile:
        fields = _FIELDS.known(document, ("target", "copy", "original"), "an installed file")
        original = fields.get("original")
        return cls(
            target=fields.get("target"),
            copy=FileRef.from_document(fields.get("copy")),
            original=None if original is None else FileRef.from_document(original),
        )


@dataclass(frozen=True)
class Inventory:
    """The interpreter the repaired server ran and every distribution it saw.

    ``changed`` names each distribution whose version differs from the one read before the first setup command, with
    that earlier version (``""`` for one the setup installed); one the setup removed is in ``changed`` alone.
    """

    interpreter: str
    interpreter_tag: str
    distributions: Mapping[str, str]
    changed: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _FIELDS.text(self.interpreter, "the inventory's interpreter")
        _FIELDS.text(self.interpreter_tag, "the inventory's interpreter tag")
        if not _FIELDS.string_map(self.distributions, "the inventory's distributions"):
            raise HandoverError("an inventory names at least one distribution")
        _FIELDS.string_map(self.changed, "the inventory's changed distributions")

    def to_document(self) -> dict[str, object]:
        return {
            "interpreter": self.interpreter,
            "interpreter_tag": self.interpreter_tag,
            "distributions": dict(sorted(self.distributions.items())),
            "changed": dict(sorted(self.changed.items())),
        }

    @classmethod
    def from_document(cls, document: object) -> Inventory:
        return _from_fields(cls, _FIELDS.known(document, field_names(cls), "the inventory"), "the inventory")


@dataclass(frozen=True)
class HandoverEnvironment:
    """What changed the environment in place, and what it holds; ``setup`` and ``inventory`` are ``None`` when no
    command ran and when no interpreter could be read."""

    setup: SetupScript | None = None
    files: tuple[InstalledFile, ...] = ()
    inventory: Inventory | None = None

    def __post_init__(self) -> None:
        _FIELDS.unique([installed.target for installed in self.files], "installed file targets")

    def to_document(self) -> dict[str, object]:
        return {
            "setup": None if self.setup is None else self.setup.to_document(),
            "files": [installed.to_document() for installed in self.files],
            "inventory": None if self.inventory is None else self.inventory.to_document(),
        }

    @classmethod
    def from_document(cls, document: object) -> HandoverEnvironment:
        fields = _FIELDS.known(document, ("setup", "files", "inventory"), "the handover's environment")
        setup, inventory = fields.get("setup"), fields.get("inventory")
        return cls(
            setup=None if setup is None else SetupScript.from_document(setup),
            files=tuple(map(InstalledFile.from_document, _FIELDS.items(fields.get("files"), "the installed files"))),
            inventory=None if inventory is None else Inventory.from_document(inventory),
        )


@dataclass(frozen=True)
class Verdict:
    """How the enablement ended.

    ``origin`` is what opened the lane: a baseline that could not boot (``boot``) or one below its accuracy floor
    (``eval``); ``none`` says the lane never opened, so nothing was repaired. An enabled combo names the throughput
    its baseline measured, and its accuracy and floor when the baseline was graded; one that was not enabled names
    the reason the session stopped.
    """

    enabled: bool
    origin: str
    rebuild: Rebuild
    rebuild_reason: str
    baseline_throughput: float | None = None
    accuracy: float | None = None
    accuracy_floor: float | None = None
    stop_reason: str = ""

    def __post_init__(self) -> None:
        _FIELDS.boolean(self.enabled, "the verdict's enabled")
        if self.origin not in ORIGINS:
            raise HandoverError(f"the verdict's origin is one of {', '.join(ORIGINS)}, got {self.origin!r}")
        object.__setattr__(self, "rebuild", _FIELDS.enum(Rebuild, self.rebuild, "the verdict's rebuild"))
        _FIELDS.text(self.rebuild_reason, "the verdict's rebuild reason")
        for name in ("baseline_throughput", "accuracy", "accuracy_floor"):
            _FIELDS.optional_number(getattr(self, name), f"the verdict's {name}")
        _optional_text(self.stop_reason, "the verdict's stop reason")
        if self.enabled != (self.baseline_throughput is not None) or self.enabled == bool(self.stop_reason):
            raise HandoverError(
                "an enabled combo names its baseline throughput and no stop reason, any other its stop reason alone"
            )

    def to_document(self) -> dict[str, object]:
        return {**{name: getattr(self, name) for name in field_names(type(self))}, "rebuild": self.rebuild.value}

    @classmethod
    def from_document(cls, document: object) -> Verdict:
        what = "the handover's verdict"
        return _from_fields(cls, _FIELDS.known(document, field_names(cls), what), what)


@dataclass(frozen=True)
class Handover:
    """One enablement's handover; ``launch`` is the digest of the directory's ``base_launch.json``.

    A handover of a combo that was not enabled holds its identity and verdict alone.
    """

    identity: HandoverIdentity
    verdict: Verdict
    launch: str | None = None
    components: tuple[HandoverComponent, ...] = ()
    environment: HandoverEnvironment = field(default_factory=HandoverEnvironment)
    unexpressed: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.launch is not None:
            _FIELDS.matching(_LAUNCH_DIGEST, self.launch, "the handover's launch digest")
        _FIELDS.unique([entry.component for entry in self.components], "handover components")
        try:
            check_unexpressed(_FIELDS.string_tuple(self.unexpressed, "the unexpressed entries"))
        except RecipeError as exc:
            raise HandoverError(str(exc)) from exc
        if self.verdict.enabled != (self.launch is not None):
            raise HandoverError("a handover names its launch exactly when its combo was enabled")
        if not self.verdict.enabled and (self.components or self.environment != HandoverEnvironment()):
            raise HandoverError("a handover of a combo that was not enabled holds its verdict alone")

    def files(self) -> tuple[FileRef, ...]:
        """Every file the handover names beside its launch, each with the hash its content must have."""
        refs = [FileRef(patch.path, patch.sha256) for entry in self.components for patch in entry.patches]
        if self.environment.setup is not None:
            refs.append(self.environment.setup.script)
        for installed in self.environment.files:
            refs += [installed.copy, *([] if installed.original is None else [installed.original])]
        return tuple(refs)

    def to_document(self) -> dict[str, object]:
        return {
            "schema": HANDOVER_SCHEMA,
            "identity": self.identity.to_document(),
            "launch": self.launch,
            "components": [entry.to_document() for entry in self.components],
            "environment": self.environment.to_document(),
            "unexpressed": list(self.unexpressed),
            "verdict": self.verdict.to_document(),
        }

    @classmethod
    def from_document(cls, document: object) -> Handover:
        """The handover a document records; refuses another schema and a document that lacks one of its parts."""
        fields = _FIELDS.known(document, ("schema", *HANDOVER_PARTS), "a handover")
        if fields.get("schema") != HANDOVER_SCHEMA:
            raise HandoverError(f"handover schema {fields.get('schema')!r} is not {HANDOVER_SCHEMA}")
        missing = [part for part in HANDOVER_PARTS if part not in fields]
        if missing:
            raise HandoverError(f"a handover holds {', '.join(HANDOVER_PARTS)}; this one lacks {', '.join(missing)}")
        return cls(
            identity=HandoverIdentity.from_document(fields["identity"]),
            verdict=Verdict.from_document(fields["verdict"]),
            launch=fields["launch"],
            components=tuple(
                map(HandoverComponent.from_document, _FIELDS.items(fields["components"], "the handover's components"))
            ),
            environment=HandoverEnvironment.from_document(fields["environment"]),
            unexpressed=_FIELDS.strings(fields["unexpressed"], "the unexpressed entries"),
        )


def file_sha256(path: Path) -> str:
    """The sha256 of the file at ``path``."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_handover(directory: Path, handover: Handover) -> Path:
    """Write ``handover`` as the ``handover.json`` of ``directory``, whose other files are already in place; returns
    the file written.

    Raises:
        HandoverError: A file the handover names is absent from ``directory`` or has other content.
        OSError: The directory cannot be read or written.
    """
    check_files(directory, handover)
    path = directory / HANDOVER_FILE
    atomic_write_json(path, handover.to_document())
    return path


def read_handover(directory: Path) -> Handover:
    """The handover ``directory`` holds, every file it names checked against its hash.

    Raises:
        HandoverError: ``handover.json`` is off contract, or a file it names is absent or has other content.
        OSError: ``handover.json`` cannot be read.
    """
    try:
        document = json.loads((directory / HANDOVER_FILE).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise HandoverError(f"{HANDOVER_FILE} is not JSON: {exc}") from exc
    handover = Handover.from_document(document)
    check_files(directory, handover)
    return handover


def read_base_launch(directory: Path) -> BaseLaunch:
    """The launch of the handover in ``directory``.

    Raises:
        OSError: ``base_launch.json`` cannot be read.
        ValueError: It is no base launch, or its content does not match its own digest.
    """
    return BaseLaunch.from_document(json.loads((directory / BASE_LAUNCH_FILE).read_text(encoding="utf-8")))


def check_files(directory: Path, handover: Handover) -> None:
    """Refuse a ``directory`` whose files are not the ones ``handover`` names.

    Raises:
        HandoverError: A named file is absent or has other content, or ``base_launch.json`` is not the named launch.
    """
    for ref in handover.files():
        try:
            found = file_sha256(directory / ref.path)
        except OSError as exc:
            raise HandoverError(f"the handover names {ref.path}, which cannot be read: {exc}") from exc
        if found != ref.sha256:
            raise HandoverError(f"{ref.path} has sha256 {found}, the handover names {ref.sha256}")
    if handover.launch is None:
        return
    try:
        digest = read_base_launch(directory).digest()
    except (OSError, ValueError) as exc:
        raise HandoverError(f"the handover's {BASE_LAUNCH_FILE} cannot be read as a base launch: {exc}") from exc
    if digest != handover.launch:
        raise HandoverError(f"{BASE_LAUNCH_FILE} has digest {digest}, the handover names {handover.launch}")


__all__ = [
    "BASE_LAUNCH_FILE",
    "FILES_ROOT",
    "HANDOVER_FILE",
    "HANDOVER_PARTS",
    "HANDOVER_SCHEMA",
    "SETUP_SCRIPT_FILE",
    "FileRef",
    "Handover",
    "HandoverComponent",
    "HandoverEnvironment",
    "HandoverError",
    "HandoverIdentity",
    "InstalledFile",
    "Inventory",
    "ORIGINS",
    "ORIGIN_NONE",
    "Rebuild",
    "SetupScript",
    "Verdict",
    "file_sha256",
    "read_base_launch",
    "read_handover",
    "write_handover",
]

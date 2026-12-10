# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What an autonomous branch runs its third-party agent by: the manifest its onboarding writes.

Onboarding reads the agent's repository once and answers with one JSON object, which :meth:`AgentManifest.read`
validates before anything runs: every command is a non-empty string, every path is relative and stays inside the
agent's checkout, and a key the schema does not have is refused, so a misspelt field fails the attempt instead of
silently meaning nothing. The manifest says how to install and launch the agent, the config it is launched with, how
a kept change shows (:class:`KeepSignal`), where the agent keeps the server arguments and environment it runs with
(:class:`ConfigSource`) and what it found (:class:`LedgerSource`); an agent with no keep signal is read once, from its
workspace. An agent run as a component of its host writes each keep whole, its launch included, as a snapshot
(:class:`SnapshotSource`), which is then its keep signal and its config source both.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from hyperloom_multibranch.contracts.blackboard.vocab import LearningKind

#: The field that names a file in the agent's checkout, in every part of the manifest that reads one.
_PATH_FIELD = "path"
#: The manifest fields that say how a keep shows and where its launch is read, both null with snapshots.
_KEEP_FIELD, _CONFIG_SOURCE_FIELD = "keep", "config_source"


class ManifestError(ValueError):
    """An onboarding answer that is not a valid manifest; the message names the field."""


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _optional(value: object, name: str) -> str:
    """An optional text field: absent and ``null`` are both empty."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ManifestError(f"{name} must be a string or null, got {value!r}")
    return value


def _relative(value: object, name: str) -> str:
    path = PurePosixPath(_text(value, name))
    if path.is_absolute() or ".." in path.parts:
        raise ManifestError(f"{name} must be a path inside the agent's checkout, got {str(path)!r}")
    return str(path)


def _fields(document: object, name: str, allowed: set[str]) -> Mapping[str, Any]:
    if not isinstance(document, Mapping):
        raise ManifestError(f"{name} must be an object, got {document!r}")
    unknown = sorted(set(document) - allowed)
    if unknown:
        raise ManifestError(f"{name} has fields the manifest does not define: {', '.join(unknown)}")
    return document


def _commands(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise ManifestError(f"{name} must be a list of shell commands, got {value!r}")
    return tuple(_text(item, f"{name}[{index}]") for index, item in enumerate(value))


def read_field(state: object, dotted: str) -> object:
    """The value at the ``.``-separated path ``dotted`` of the parsed JSON ``state``, a step that is an integer
    indexing a list; raise ``KeyError``, ``IndexError`` or ``ValueError`` when it is not there."""

    for step in dotted.split("."):
        if isinstance(state, Mapping):
            state = state[step]
        elif isinstance(state, Sequence) and not isinstance(state, str):
            state = state[int(step)]
        else:
            raise KeyError(dotted)
    return state


@dataclass(frozen=True)
class KeepSignal:
    """How a kept change shows: the JSON file at ``path`` whose ``counter`` field counts the keeps, as a number or as
    the list items matching every pair of ``where``, or, an object, by its every change; with no ``counter``, every
    change of the file is a keep."""

    path: str
    counter: str = ""
    where: Mapping[str, object] = field(default_factory=dict)

    @classmethod
    def read(cls, document: object) -> KeepSignal:
        fields = _fields(document, _KEEP_FIELD, {_PATH_FIELD, "field", "where"})
        where = fields.get("where", {})
        if not isinstance(where, Mapping):
            raise ManifestError(f"keep.where must be an object, got {where!r}")
        counter = _optional(fields.get("field"), "keep.field")
        if where and not counter:
            raise ManifestError("keep.where filters the items of keep.field, which is not set")
        return cls(_relative(fields.get("path"), "keep.path"), counter, dict(where))

    def mark(self, raw: bytes) -> int | str:
        """What the keep file's bytes ``raw`` say of the keeps: the count of :meth:`count`, or the digest of the file
        with no ``counter``, of the object at ``counter`` when it is one, whose every change is one keep; raise
        ``ValueError``, ``KeyError`` or ``IndexError`` when it cannot be read, as a file the agent is writing cannot."""

        if not self.counter:
            return hashlib.sha256(raw).hexdigest()
        state = json.loads(raw)
        found = read_field(state, self.counter)
        if isinstance(found, Mapping) and not self.where:
            return hashlib.sha256(json.dumps(found, sort_keys=True).encode()).hexdigest()
        return self.count(state)

    def count(self, state: object) -> int:
        """The keeps the parsed keep file ``state`` records."""

        found = read_field(state, self.counter)
        if isinstance(found, Sequence) and not isinstance(found, str):
            return sum(
                1
                for item in found
                if isinstance(item, Mapping) and all(item.get(key) == value for key, value in self.where.items())
            )
        if isinstance(found, int) and not isinstance(found, bool):
            if self.where:
                raise ValueError(f"keep.where filters list items, but keep.field {self.counter} is a count: {found!r}")
            return found
        raise ValueError(f"keep.field {self.counter} is neither a list nor a count: {found!r}")

    def to_document(self) -> dict[str, object]:
        return {"path": self.path, "field": self.counter, "where": dict(self.where)}


#: Where a config source's file is: the framework checkout the agent edits, or the agent's own checkout.
WORKSPACE, CHECKOUT = "workspace", "checkout"


@dataclass(frozen=True)
class ConfigSource:
    """Where the agent keeps what it launches the server with: the JSON file ``path`` in its workspace (``root``
    :data:`WORKSPACE`) or in its own checkout (:data:`CHECKOUT`), with the server arguments as one string under
    ``server_args`` and the environment under ``envs``, as an object or as one string of ``NAME=VALUE`` words. With
    ``adds`` the two hold only what the agent accepted on top of the arguments and environment it was started with.
    The file holds them only while its top-level fields match every pair of ``where``; otherwise only its variables
    that load a kernel table are read, as additions. A variable named by the ``NAME=VALUE`` words listed under
    ``unparsed``, which the agent could not split, runs as it was served."""

    path: str
    server_args: str
    envs: str
    root: str = WORKSPACE
    adds: bool = False
    where: Mapping[str, object] = field(default_factory=dict)
    unparsed: str = ""

    @classmethod
    def read(cls, document: object) -> ConfigSource:
        names = {_PATH_FIELD, "server_args", "envs", "root", "adds", "where", "unparsed"}
        fields = _fields(document, _CONFIG_SOURCE_FIELD, names)
        root = fields.get("root", WORKSPACE)
        if root not in (WORKSPACE, CHECKOUT):
            raise ManifestError(f"config_source.root must be {WORKSPACE!r} or {CHECKOUT!r}, got {root!r}")
        adds = fields.get("adds", False)
        if not isinstance(adds, bool):
            raise ManifestError(f"config_source.adds must be true or false, got {adds!r}")
        where = fields.get("where", {})
        if not isinstance(where, Mapping):
            raise ManifestError(f"config_source.where must be an object, got {where!r}")
        return cls(
            _relative(fields.get("path"), "config_source.path"),
            _text(fields.get("server_args"), "config_source.server_args"),
            _text(fields.get("envs"), "config_source.envs"),
            root,
            adds,
            dict(where),
            _optional(fields.get("unparsed"), "config_source.unparsed"),
        )

    def to_document(self) -> dict[str, object]:
        return {
            "path": self.path,
            "server_args": self.server_args,
            "envs": self.envs,
            "root": self.root,
            "adds": self.adds,
            "where": dict(self.where),
            "unparsed": self.unparsed,
        }


@dataclass(frozen=True)
class LedgerSource:
    """Where the agent writes down what it found: the JSON-lines file ``path`` in its checkout, whose entries hold an
    id under ``id``, a kind under ``kind`` and the finding under ``text``; ``kinds`` maps each of the agent's kinds
    worth a learning to the learning it is, and an entry whose id comes again revises the earlier one."""

    path: str
    id: str
    kind: str
    text: str
    kinds: Mapping[str, LearningKind]

    @classmethod
    def read(cls, document: object) -> LedgerSource:
        fields = _fields(document, "ledger", {_PATH_FIELD, "id", "kind", "text", "kinds"})
        kinds = fields.get("kinds")
        if not isinstance(kinds, Mapping) or not kinds:
            raise ManifestError(f"ledger.kinds must be a non-empty object, got {kinds!r}")
        try:
            learning_kinds = {str(kind): LearningKind(learning) for kind, learning in kinds.items()}
        except ValueError as error:
            names = ", ".join(kind.value for kind in LearningKind)
            raise ManifestError(f"ledger.kinds maps to {names} only: {error}") from error
        return cls(
            _relative(fields.get("path"), "ledger.path"),
            _text(fields.get("id"), "ledger.id"),
            _text(fields.get("kind"), "ledger.kind"),
            _text(fields.get("text"), "ledger.text"),
            learning_kinds,
        )

    def to_document(self) -> dict[str, object]:
        kinds = {kind: learning.value for kind, learning in self.kinds.items()}
        return {"path": self.path, "id": self.id, "kind": self.kind, "text": self.text, "kinds": kinds}


#: Where component mode writes an agent's snapshots in its session, unless its config's ``component.outbox`` renames
#: it, the file it writes why it ended to, before an exit 0 only, and the one it writes why it refused its config to,
#: before an exit 2.
DEFAULT_OUTBOX = "keeps"
EXIT_FILE = "component_exit.json"
REFUSED_FILE = "component_refused.json"


@dataclass(frozen=True)
class SnapshotSource:
    """Where an agent run as a component keeps its session: the directory ``session`` of its
    checkout, holding its snapshot outbox (one directory per keep and ``LATEST``, which names the newest) and its exit
    file."""

    session: str

    @classmethod
    def read(cls, document: object) -> SnapshotSource:
        fields = _fields(document, "snapshots", {"session"})
        return cls(_relative(fields.get("session"), "snapshots.session"))

    def to_document(self) -> dict[str, object]:
        return {"session": self.session}


def _outbox_name(config: Mapping[str, Any]) -> str:
    component = config.get("component")
    if not isinstance(component, Mapping) or "outbox" not in component:
        return DEFAULT_OUTBOX
    outbox = _relative(component["outbox"], "config.component.outbox")
    if outbox == ".":
        raise ManifestError("config.component.outbox must name a directory below the session, got '.'")
    return outbox


_MANIFEST_FIELDS = {
    "source",
    "commit",
    "install",
    "config_file",
    "config",
    "launch",
    "resume",
    _KEEP_FIELD,
    _CONFIG_SOURCE_FIELD,
    "summary_field",
    "needs",
    "ledger",
    "snapshots",
}


@dataclass(frozen=True)
class AgentManifest:
    """How to run one agent: ``install`` once, write ``config`` to ``config_file``, run ``launch`` (``resume`` after a
    crash, ``launch`` again when empty); ``keep`` is ``None`` for an agent collected once, from its workspace;
    ``summary_field`` is where the keep file holds the agent's words for its latest keep; ``needs`` is what
    the agent requires of its sandbox; ``ledger`` is ``None`` for an agent that writes down no findings;
    ``snapshots`` is ``None`` for an agent that writes no snapshot of its keeps, and replaces ``keep`` and
    ``config_source`` for one that does."""

    source: str
    commit: str
    install: tuple[str, ...]
    config_file: str
    config: Mapping[str, Any]
    launch: str
    resume: str = ""
    keep: KeepSignal | None = None
    config_source: ConfigSource | None = None
    summary_field: str = ""
    needs: tuple[str, ...] = ()
    ledger: LedgerSource | None = None
    snapshots: SnapshotSource | None = None

    @property
    def signals_keeps(self) -> bool:
        """Whether the agent says when it keeps a change, rather than having its workspace collected."""
        return self.keep is not None or self.snapshots is not None

    @property
    def snapshots_outbox(self) -> str:
        """The snapshot outbox of an agent run as a component, relative to its checkout, as its config names it."""
        return str(PurePosixPath(self._session()) / _outbox_name(self.config))

    @property
    def snapshots_exit(self) -> str:
        """The exit file of an agent run as a component, relative to its checkout."""
        return str(PurePosixPath(self._session()) / EXIT_FILE)

    @property
    def snapshots_refused(self) -> str:
        """The refusal file of an agent run as a component, relative to its checkout."""
        return str(PurePosixPath(self._session()) / REFUSED_FILE)

    def _session(self) -> str:
        if self.snapshots is None:
            raise ManifestError("the agent writes no snapshots")
        return self.snapshots.session

    @classmethod
    def read(cls, document: object) -> AgentManifest:
        """The manifest ``document`` holds; raise :class:`ManifestError` naming the first field it gets wrong."""

        fields = _fields(document, "the manifest", _MANIFEST_FIELDS)
        config = fields.get("config")
        if not isinstance(config, Mapping):
            raise ManifestError(f"config must be an object, got {config!r}")
        keep, source, ledger = fields.get(_KEEP_FIELD), fields.get(_CONFIG_SOURCE_FIELD), fields.get("ledger")
        snapshots = fields.get("snapshots")
        if snapshots is not None:
            given = [name for name, value in ((_KEEP_FIELD, keep), (_CONFIG_SOURCE_FIELD, source)) if value is not None]
            if given:
                raise ManifestError(f"{' and '.join(given)} must be null when snapshots carries every keep whole")
        manifest = cls(
            source=_text(fields.get("source"), "source"),
            commit=_text(fields.get("commit"), "commit"),
            install=_commands(fields.get("install", []), "install"),
            config_file=_relative(fields.get("config_file"), "config_file"),
            config=dict(config),
            launch=_text(fields.get("launch"), "launch"),
            resume=_optional(fields.get("resume"), "resume"),
            keep=None if keep is None else KeepSignal.read(keep),
            config_source=None if source is None else ConfigSource.read(source),
            summary_field=_optional(fields.get("summary_field"), "summary_field"),
            needs=_commands(fields.get("needs", []), "needs"),
            ledger=None if ledger is None else LedgerSource.read(ledger),
            snapshots=None if snapshots is None else SnapshotSource.read(snapshots),
        )
        if manifest.snapshots is not None:
            _outbox_name(manifest.config)
        return manifest

    def to_document(self) -> dict[str, object]:
        return {
            "source": self.source,
            "commit": self.commit,
            "install": list(self.install),
            "config_file": self.config_file,
            "config": dict(self.config),
            "launch": self.launch,
            "resume": self.resume,
            "keep": None if self.keep is None else self.keep.to_document(),
            "config_source": None if self.config_source is None else self.config_source.to_document(),
            "summary_field": self.summary_field,
            "needs": list(self.needs),
            "ledger": None if self.ledger is None else self.ledger.to_document(),
            "snapshots": None if self.snapshots is None else self.snapshots.to_document(),
        }


__all__ = [
    "CHECKOUT",
    "WORKSPACE",
    "AgentManifest",
    "ConfigSource",
    "KeepSignal",
    "LedgerSource",
    "ManifestError",
    "SnapshotSource",
    "DEFAULT_OUTBOX",
    "EXIT_FILE",
    "REFUSED_FILE",
    "read_field",
]

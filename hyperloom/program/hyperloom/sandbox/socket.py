# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The sandbox socket: the protocol every sandbox implementation must satisfy.

The socket is implementation-neutral. The local implementation
(:mod:`hyperloom.sandbox.local`) and a hosted one both speak these types, and
callers classify failures by the five exception classes below without knowing
which implementation is underneath.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

__all__ = [
    "ASYNC_KEY",
    "NODE_NAME_ENV",
    "SANDBOX_ROOT_ENV",
    "SANDBOX_TAG_ENV",
    "SIGNING_KEY_FILE_ENV",
    "AVOID_NODES_KEY",
    "IDEMPOTENCY_KEY",
    "NODE_NAME_KEY",
    "PENDING_TIMEOUT_KEY",
    "PLATFORM_METADATA_KEYS",
    "PRIORITY_KEY",
    "RESERVED_METADATA_KEYS",
    "RESERVED_METADATA_PREFIX",
    "SAME_NODE_KEY",
    "SIGNING_PUBLIC_KEY",
    "CommandResult",
    "DirEntry",
    "EntryKind",
    "Role",
    "Sandbox",
    "SandboxCreateFailed",
    "SandboxDenied",
    "SandboxError",
    "SandboxGone",
    "SandboxInfo",
    "SandboxProvider",
    "SandboxQuotaExceeded",
    "SandboxUnavailable",
    "checked_extra_metadata",
    "parse_extra_metadata",
]

#: The variables the platform sets in every sandbox: the node it runs on, a tag every process of it carries whatever it
#: did to its parentage since, the root a local sandbox's processes find ``in/``, ``out/`` and ``work/`` under, and the
#: signing key of a signing template.
NODE_NAME_ENV = "NODE_NAME"
SANDBOX_TAG_ENV = "E2B_SANDBOX_ID"
SANDBOX_ROOT_ENV = "HYPERLOOM_SANDBOX_ROOT"
SIGNING_KEY_FILE_ENV = "HYPERLOOM_SIGNING_KEY_FILE"

#: Which key a caller uses: a measurement runner or a dev sandbox.
Role = Literal["measurement", "dev"]

#: Metadata the caller writes.
IDEMPOTENCY_KEY = "agent-sandbox.io/idempotency-key"
AVOID_NODES_KEY = "agent-sandbox.io/avoid-nodes"  # comma-separated node names
PRIORITY_KEY = "agent-sandbox.io/priority"
#: How long, in whole seconds (1 to 86400), the service may keep the sandbox queued before it runs; a sandbox still not
#: running then is deleted and its create answered ``pending_timeout``. Unset, the template's own limit applies.
PENDING_TIMEOUT_KEY = "agent-sandbox.io/pending-timeout"

#: Metadata only the platform writes; a caller that passes one is refused.
NODE_NAME_KEY = "agent-sandbox.io/node-name"
SIGNING_PUBLIC_KEY = "agent-sandbox.io/signing-public-key"
SAME_NODE_KEY = "agent-sandbox.io/same-node"
PLATFORM_METADATA_KEYS = frozenset({NODE_NAME_KEY, SIGNING_PUBLIC_KEY, SAME_NODE_KEY})

#: ``"true"`` makes the service answer a create before its sandbox runs; a provider's create returns when it runs.
ASYNC_KEY = "agent-sandbox.io/async"
#: Written by the platform alone; the service drops them from a caller's metadata without a word.
_PLATFORM_DROPPED_KEYS = frozenset(
    "agent-sandbox.io/" + name
    for name in ("preferred-node", "nodes", "owner-user-id", "cluster-kind", "ssh-key-sealed")
)
#: Metadata keys Hyperloom writes, or that change what a create does: a host may not add one to every create.
RESERVED_METADATA_KEYS = frozenset(
    {IDEMPOTENCY_KEY, PENDING_TIMEOUT_KEY, PRIORITY_KEY, AVOID_NODES_KEY, ASYNC_KEY}
    | PLATFORM_METADATA_KEYS
    | _PLATFORM_DROPPED_KEYS
)
#: Hyperloom's own run-scoping keys (``hyperloom.run-id`` and the like) start with it; a host may not add one either.
RESERVED_METADATA_PREFIX = "hyperloom."

# Hyperloom's own limits on the metadata a host adds to every create (the service sets none).
_MAX_EXTRA_ENTRIES = 16
_MAX_EXTRA_KEY_CHARS = 256
_MAX_EXTRA_VALUE_CHARS = 1024
_MAX_EXTRA_TEXT_BYTES = 4096
_KEY_FORBIDDEN_RE = re.compile(r"[\s\x00-\x1f\x7f]")
_VALUE_FORBIDDEN_RE = re.compile(r"[\x00-\x1f\x7f]")


def _checked_key(key: object) -> str:
    if not isinstance(key, str) or not key:
        raise ValueError("every key must be a non-empty string")
    if len(key) > _MAX_EXTRA_KEY_CHARS:
        raise ValueError(f"a key is longer than {_MAX_EXTRA_KEY_CHARS} characters")
    if _KEY_FORBIDDEN_RE.search(key):
        raise ValueError("a key contains whitespace or a control character")
    if key in RESERVED_METADATA_KEYS:
        raise ValueError(f"key {key!r} is reserved by Hyperloom and cannot be supplied")
    if key.startswith(RESERVED_METADATA_PREFIX):
        raise ValueError(f"keys starting with {RESERVED_METADATA_PREFIX!r} are set by Hyperloom: {key!r}")
    return key


def _checked_value(key: str, value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"the value of key {key!r} must be a string")
    if not value or len(value) > _MAX_EXTRA_VALUE_CHARS:
        raise ValueError(f"the value of key {key!r} must be 1 to {_MAX_EXTRA_VALUE_CHARS} characters")
    if _VALUE_FORBIDDEN_RE.search(value):
        raise ValueError(f"the value of key {key!r} contains a control character")
    return value


def checked_extra_metadata(raw: Mapping[object, object]) -> dict[str, str]:
    """The metadata a host adds to every sandbox create, as a new dict, or ``ValueError`` naming the rule and the key
    that breaks it (never a value).

    At most 16 entries; a key of 1 to 256 characters without whitespace or control characters, and neither one of
    :data:`RESERVED_METADATA_KEYS` nor starting with :data:`RESERVED_METADATA_PREFIX`; a string value of 1 to 1024
    characters without control characters. Everything else is the service's to judge.
    """
    if len(raw) > _MAX_EXTRA_ENTRIES:
        raise ValueError(f"must have at most {_MAX_EXTRA_ENTRIES} entries")
    checked: dict[str, str] = {}
    for key, value in raw.items():
        name = _checked_key(key)
        checked[name] = _checked_value(name, value)
    return checked


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    parsed: dict[str, object] = {}
    for key, value in pairs:
        if key in parsed:
            raise ValueError(f"key {key!r} appears more than once")
        parsed[key] = value
    return parsed


def parse_extra_metadata(text: str) -> dict[str, str]:
    """:func:`checked_extra_metadata` of ``text``, a JSON object of at most 4096 bytes of UTF-8 with no repeated key."""
    if len(text.encode("utf-8", "surrogatepass")) > _MAX_EXTRA_TEXT_BYTES:
        raise ValueError(f"is longer than {_MAX_EXTRA_TEXT_BYTES} bytes")
    try:
        parsed = json.loads(text, object_pairs_hook=_unique_pairs)
    except json.JSONDecodeError as exc:
        raise ValueError(f"is not valid JSON ({exc.msg} at line {exc.lineno} column {exc.colno})") from None
    if not isinstance(parsed, dict):
        raise ValueError("must be a JSON object")
    return checked_extra_metadata(parsed)


class SandboxError(Exception):
    """Base of the five sandbox failure classes."""


class SandboxUnavailable(SandboxError):
    """Creation timed out, capacity is short, or a command timed out."""


class SandboxQuotaExceeded(SandboxUnavailable):
    """A create is over the session's quota (the grant's concurrent sandboxes or GPUs).

    This is back-pressure, not a failure of any node: it clears when a running sandbox ends, so a caller waits for that
    and creates again, and neither counts it against a node nor spends a retry on it.
    """


class SandboxGone(SandboxError):
    """The sandbox does not exist, is not visible to this role, or has ended.

    A create that carries an idempotency key whose sandbox has ended raises it too: the key is spent, and a new key
    makes a new sandbox.
    """


class SandboxCreateFailed(SandboxError):
    """The platform made the sandbox a create asked for, and the sandbox failed before it ran (its workload reached the
    terminal ``Failed`` phase: its container exited while starting, say).

    The create is over: its idempotency key now names a failed sandbox, so repeating it with the same key only makes the
    platform report the key spent or make another sandbox that fails the same way. It says nothing about a node either
    (the sandbox had none that could be blamed); a caller treats it as an infrastructure failure of this one attempt.
    """


class SandboxDenied(SandboxError):
    """Authentication failed, the template is not allowed, or sealed policy refused the call."""


@dataclass(frozen=True)
class SandboxInfo:
    """What a caller may learn about a sandbox.

    Attributes:
        sandbox_id: The sandbox's identifier.
        template: The template it was created from.
        metadata: Keys the caller wrote plus the platform's ``agent-sandbox.io/`` keys.
    """

    sandbox_id: str
    template: str
    metadata: Mapping[str, str]


@dataclass(frozen=True)
class CommandResult:
    """The outcome of one command."""

    exit_code: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class RunSettings:
    """Where and how a command runs: extra environment, working directory and a time limit."""

    envs: Mapping[str, str] | None = None
    cwd: str | None = None
    timeout_sec: float | None = None


@dataclass(frozen=True)
class CreateOptions:
    """What a ``create`` may add: extra environment (refused for a sealed template) and the wait for capacity."""

    envs: Mapping[str, str] | None = None
    wait_sec: float = 60


#: What a directory entry is, read without following it: a link is a link, whatever it points at.
EntryKind = Literal["file", "dir", "link", "other"]


@dataclass(frozen=True)
class DirEntry:
    """One entry of a directory as :meth:`Sandbox.list_entries` reads it: never through a link.

    Attributes:
        name: The entry's name in its directory.
        kind: ``file`` (a regular file), ``dir``, ``link`` (a symbolic link, never followed) or ``other``.
        size: The size in bytes the listing reports; 0 where it reports none.
    """

    name: str
    kind: EntryKind
    size: int = 0


class Sandbox(Protocol):
    """One isolated execution environment, bound to the role that created it."""

    sandbox_id: str

    def info(self) -> SandboxInfo:
        """Return the sandbox's id, template and metadata."""

    def write_file(self, path: str, data: bytes) -> None:
        """Write ``data`` to ``path``, creating its parent directories."""

    def read_file(self, path: str) -> bytes:
        """Return the contents of the file at ``path``."""

    def copy_out(self, path: str, dest: Path) -> int:
        """Stream a (possibly large) file to ``dest``; return the byte count."""

    def list_entries(self, path: str) -> list[DirEntry]:
        """The entries of the directory ``path``, sorted by name, each read without following a link."""

    def run(
        self,
        cmd: str,
        *,
        background: bool = False,
        settings: RunSettings = RunSettings(),
    ) -> CommandResult:
        """Run a shell command; a background one returns at once with exit code 0 and keeps running."""

    def set_timeout(self, timeout_sec: int) -> None:
        """Restart the lifetime clock: the sandbox ends ``timeout_sec`` from now."""

    def kill(self) -> None:
        """End the sandbox and everything running in it; safe to call again."""


class SandboxProvider(Protocol):
    """Creates, reconnects to and finds sandboxes."""

    name: str

    def create(
        self,
        template: str,
        *,
        role: Role,
        timeout_sec: int,
        metadata: Mapping[str, str],
        options: CreateOptions = CreateOptions(),
    ) -> Sandbox:
        """Create a sandbox from ``template`` for ``role``, tagged with ``metadata``, and wait until it runs."""

    def connect(self, sandbox_id: str, *, role: Role) -> Sandbox:
        """Return a handle on the live sandbox ``sandbox_id`` that ``role`` created."""

    def find(self, metadata: Mapping[str, str], *, role: Role) -> list[SandboxInfo]:
        """List the running sandboxes of ``role`` whose metadata contains every given pair."""

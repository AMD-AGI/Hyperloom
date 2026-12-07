# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Operator-declared write boundary for an optimization session.

Declared at launch, carried in the environment the way ``FRAMEWORK_REPO_PATH`` is:
``apply_kernel_patch`` runs without a session object, so a boundary readable only
from ``SharedState`` would not reach the path that writes whole files.

A session with nothing declared is unconstrained, so existing campaigns are
unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path

from .framework_paths import resolved_within


WRITABLE_ENV = "HYPERLOOM_ALLOWED_WRITE_PATHS"
READABLE_ENV = "HYPERLOOM_EXTRA_READ_PATHS"


@dataclass(frozen=True)
class WriteScope:
    """Paths a session may modify, and extra paths its specialists may read.

    ``malformed`` marks a declaration that was set but could not be parsed. It refuses every
    write rather than decoding to no paths, which ``write_scope`` reads as "no boundary": a
    corrupted declaration has to narrow, never widen. It is a separate field rather than an
    unmatchable placeholder path so that nothing downstream -- agent prompts, the session
    archive, the resume banner -- ever shows an operator a directory that does not exist.
    """

    writable: tuple[str, ...]
    readable: tuple[str, ...]
    malformed: bool = False


def encode_paths(paths) -> str:
    """Render declared paths for the environment.

    JSON-encoded, not ``os.pathsep``-joined: a real path may itself contain ``:`` (POSIX
    pathsep), which an unescaped join/split would silently read back as two entries.

    A directory is written with a trailing separator, which fixes its containment semantics
    at declaration time. Deciding by a live ``Path.is_dir()`` at each check instead would let
    a declared file that is later replaced by a directory of the same name widen from one
    permitted path to a whole permitted tree.
    """
    return json.dumps([_encode_one(path) for path in paths])


def _encode_one(path) -> str:
    raw = str(path)
    if raw.endswith(os.sep):
        return raw  # already carries the directory mark, so do not re-stat it
    normalized = Path(raw)
    return f"{normalized}{os.sep}" if normalized.is_dir() else str(normalized)


def decode_paths(value: str | None) -> tuple[str, ...] | None:
    """Parse one of the environment lists, dropping empty entries.

    Entries are returned as written, directory mark included, so that re-encoding a decoded
    list is lossless. ``None`` means the value was set but is not a JSON array of strings;
    an empty tuple means nothing was declared.
    """
    if value is None or not value.strip():
        return ()
    try:
        entries = json.loads(value)
    except ValueError:
        return None
    if not isinstance(entries, list) or not all(isinstance(entry, str) for entry in entries):
        return None
    return tuple(entry for entry in entries if entry.strip())


def malformed_declaration() -> str | None:
    """The name of an environment list that is set but unparseable, for a launch-time refusal."""
    for env_name in (WRITABLE_ENV, READABLE_ENV):
        if decode_paths(os.environ.get(env_name)) is None:
            return env_name
    return None


def write_scope() -> WriteScope | None:
    """The declared boundary, or ``None`` when the session declared none."""
    writable = decode_paths(os.environ.get(WRITABLE_ENV))
    if writable is None:
        return WriteScope(writable=(), readable=(), malformed=True)
    if not writable:
        return None
    return WriteScope(writable=writable, readable=decode_paths(os.environ.get(READABLE_ENV)) or ())


def writes_are_bounded() -> bool:
    """Whether a boundary is in force at all."""
    return write_scope() is not None


def _permits(path: str | Path, allowed: str) -> bool:
    """Whether declared entry ``allowed`` permits writing ``path``.

    An entry carrying the directory mark keeps containment semantics: anything under it is
    permitted. Any other entry permits only that exact path; treating a file as a containment
    prefix would let ``/ws/mod.py/evil.py`` sneak past a declared file ``/ws/mod.py``.
    """
    if allowed.endswith(os.sep):
        return resolved_within(str(path), allowed.rstrip(os.sep) or os.sep)
    try:
        return Path(str(path)).resolve() == Path(allowed).resolve()
    except (OSError, RuntimeError):
        return False


def path_is_writable(path: str | Path) -> bool:
    """Whether a declared boundary permits writing ``path``.

    True when nothing is declared, false for every path when the declaration is malformed.
    """
    scope = write_scope()
    if scope is None:
        return True
    return any(_permits(path, allowed) for allowed in scope.writable)


def display_paths(entries) -> list[str]:
    """Declared entries without their directory mark, for anything a person reads."""
    return [entry.rstrip(os.sep) or os.sep for entry in entries]


_MALFORMED_REFUSAL = f"{WRITABLE_ENV} is set to a value that is not a JSON array of paths, so every write is refused"


def refuse_write(path: str | Path) -> str | None:
    """A refusal naming the boundary, or ``None`` when the write is permitted."""
    if path_is_writable(path):
        return None
    scope = write_scope()
    if scope is not None and scope.malformed:
        return _MALFORMED_REFUSAL
    allowed = ", ".join(display_paths(scope.writable)) if scope else ""
    return f"{path} is outside the declared write boundary; this session may modify only {allowed}"


def scope_instructions(writable=None) -> str:
    """Describe the boundary to optimization agents, or nothing when unbounded.

    ``writable`` lets a caller that already holds the boundary render it without
    reaching for the environment, which is how the session state renders its own.
    """
    if writable is None:
        scope = write_scope()
        if scope is not None and scope.malformed:
            return _MALFORMED_REFUSAL
        writable = scope.writable if scope is not None else ()
    if not writable:
        return ""
    allowed = "\n".join(f"  {entry}" for entry in display_paths(writable))
    return (
        "Declared write boundary. You may modify only these paths:\n"
        f"{allowed}\n"
        "Every change you keep must live there. Do not edit the benchmark directory, "
        "the inputs and references it holds, the user script, or installed packages."
    )

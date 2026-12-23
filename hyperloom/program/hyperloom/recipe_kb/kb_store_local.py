# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A directory that answers the KB Store calls a Recipe KB client makes, for a session with no KB Store service.

:class:`LocalKBStore` serves the recipe identities it holds the way the service serves them, so the client over it
keeps every rule of its own: the checks of a View, the comparison with a scope's champion, the verified download. It
answers the calls a multi-branch session makes and no others. The directory holds::

    <root>/<scheme>/<slug>/.../<slug>/          one directory per part of the canonical id
        .lock                                   held by every write to the identity
        champions/<key>=<value>,....json        the champion of one scope: metric, session_id, value, scope
        sessions/<session id>/knowledge.json    the session's knowledge as written, its scope and its revision
        sessions/<session id>/files.json        the path, size and sha256 of each of its files
        sessions/<session id>/files/<path>      its files

A write holds the identity's lock and replaces each file by rename, through the shared-storage helpers, so the other
accounts of a group can write after it. The client names a champion only after the session's files and knowledge are
written, so a read takes no lock. The rollup of a scope lists its champion alone. Every failure is a
:class:`~hyperloom_common.kb_store.KBStoreError` without a cause: a file this machine cannot read is no dropped
connection, which a reader asks again after a wait. Nothing expires: removing an identity's directory removes its
records.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from hyperloom_common.kb_store import (
    FILES_MEMBER_ROOT,
    IDENTITY_LABELS,
    KBStoreError,
    _download_listed,
    _sha256_of,
    labels_of,
)
from hyperloom_common.shared_storage import copy_shared_file, make_shared_dirs, open_shared, write_shared_bytes

#: The View envelope version the client reads.
VIEW_SCHEMA_VERSION = 2
#: What the KB Store answers a promotion that does not beat the scope's champion with; the client reads it again.
CONFLICT = "HTTP 409"
_LOCK = ".lock"
_CHAMPIONS = "champions"
_SESSIONS = "sessions"
_KNOWLEDGE = "knowledge.json"
_MANIFEST = "files.json"


@contextmanager
def _answering(call: str) -> Iterator[None]:
    """Raise what fails in ``call``, a file that cannot be read or written or one that holds no record, as a
    :class:`KBStoreError` without its cause."""
    try:
        yield
    except (KBStoreError, OSError, ValueError, LookupError, TypeError) as exc:
        raise KBStoreError(f"local Recipe KB {call}: {exc}") from None


def _part(value: str) -> str:
    """``value`` as one directory name; raises ``ValueError`` when it cannot be one."""
    if not value or value in (".", "..") or "/" in value or "\0" in value:
        raise ValueError(f"{value!r} cannot name a directory")
    return value


def _scope_file(scope: Mapping[str, Any] | None) -> str:
    if not scope:
        raise ValueError("a champion is kept per scope, and none was given")
    return _part(",".join(f"{key}={scope[key]}" for key in sorted(scope))) + ".json"


def _read(path: Path) -> dict[str, Any] | None:
    """The JSON object at ``path``; ``None`` when there is no file."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        document = json.loads(text)
    except ValueError:
        document = None
    if not isinstance(document, dict):
        raise ValueError(f"{path} holds no JSON object")
    return document


def _write(path: Path, document: Mapping[str, Any]) -> None:
    make_shared_dirs(path.parent)
    write_shared_bytes(path, json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8"))


def _listed(session: Path) -> list[dict[str, Any]]:
    """The path, size and sha256 of each file of ``session``."""
    manifest = _read(session / _MANIFEST)
    return list(manifest["files"]) if manifest is not None else []


def _stored(source: Path, path: str, files: Path) -> dict[str, Any]:
    """Copy ``source`` to ``path`` under ``files``; its manifest entry, measured on the copy."""
    target = files / path
    make_shared_dirs(target.parent)
    copy_shared_file(source, target)
    sha256, size = _sha256_of(target)
    return {"path": path, "size": size, "sha256": sha256}


class LocalKBStore:
    """The KB Store calls of a Recipe KB client, answered from the directory ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).absolute()

    def _identity(self, canonical_id: str) -> Path:
        return self.root.joinpath(*map(_part, canonical_id.split(":")))

    def _session(self, canonical_id: str, session_id: str) -> Path:
        return self._identity(canonical_id) / _SESSIONS / _part(session_id)

    @contextmanager
    def _writing(self, canonical_id: str) -> Iterator[Path]:
        """The identity's directory, made when missing, under its exclusive lock."""
        identity = self._identity(canonical_id)
        make_shared_dirs(identity)
        descriptor = open_shared(identity / _LOCK, os.O_RDWR)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield identity
        finally:
            os.close(descriptor)

    def search_identities(
        self, *, scheme: str, match: Mapping[str, str] | None = None, offset: int = 0, limit: int = 50
    ) -> dict[str, Any]:
        """The identities of ``scheme`` whose labels equal those of ``match``, ``limit`` of them from ``offset``."""
        with _answering("search"):
            depth = "/".join(["*"] * len(IDENTITY_LABELS))
            ids = sorted(
                ":".join((scheme, *path.relative_to(self.root / scheme).parts))
                for path in (self.root / _part(scheme)).glob(depth)
                if path.is_dir()
            )
        wanted = dict(match or {}).items()
        items = [
            {"canonical_id": canonical_id, "dimensions": labels}
            for canonical_id in ids
            if wanted <= (labels := labels_of(canonical_id)).items()
        ]
        end = offset + limit
        return {"items": items[offset:end], "next_offset": end if end < len(items) else None}

    def get_rollup(self, canonical_id: str, *, scope: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        """The champion of ``scope``; ``None`` when it has none."""
        with _answering(f"rollup of {canonical_id}"):
            champion = _read(self._identity(canonical_id) / _CHAMPIONS / _scope_file(scope))
        if champion is None:
            return None
        return {"champion": champion, "sessions": [{"session_id": champion.get("session_id")}]}

    def get_hyperloom_recipe_view(
        self, canonical_id: str, *, scope: Mapping[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """The champion of ``scope`` as the KB Store's View of it; ``None`` when it has none."""
        with _answering(f"view of {canonical_id}"):
            champion = _read(self._identity(canonical_id) / _CHAMPIONS / _scope_file(scope))
            if champion is None:
                return None
            session_id = str(champion.get("session_id") or "")
            session = self._session(canonical_id, session_id)
            record = _read(session / _KNOWLEDGE)
            if record is None:
                raise ValueError(f"the champion {session_id} has no knowledge")
            files = _listed(session)
        return {
            "schema_version": VIEW_SCHEMA_VERSION,
            "canonical_id": canonical_id,
            "session_id": session_id,
            "record_id": f"{session_id}/{record.get('revision')}",
            "revision": record.get("revision"),
            "knowledge": record.get("knowledge"),
            "scope": record.get("scope"),
            "view": {"source": "current", "replayable": True},
            "artifacts": {"files": files, "file_count": len(files)},
        }

    def list_session_files(self, canonical_id: str, session_id: str) -> dict[str, Any]:
        """The session's file manifest, a ``file:`` URL for each file."""
        with _answering(f"files of {canonical_id} session {session_id}"):
            session = self._session(canonical_id, session_id)
            return {
                "files": [
                    {**entry, "download_url": (session / FILES_MEMBER_ROOT / entry["path"]).as_uri()}
                    for entry in _listed(session)
                ]
            }

    def download_session(
        self,
        canonical_id: str,
        session_id: str,
        dest_dir: str | Path,
        *,
        listing: Mapping[str, Any] | None = None,
    ) -> list[Path]:
        """Copy the files ``listing`` names (the session's manifest when ``None``) into ``dest_dir/files/``, each
        verified against its sha256 and size."""
        with _answering(f"download of {canonical_id} session {session_id}"):
            listed = listing if listing is not None else self.list_session_files(canonical_id, session_id)
            return _download_listed(listed, Path(dest_dir))

    def put_dir(self, canonical_id: str, session_id: str, local_dir: str | Path) -> dict[str, str]:
        """Store every file under ``local_dir`` as the session's files, at its path relative to it; its ``file:``
        URL by that path."""
        source = Path(local_dir)
        with _answering(f"write of {canonical_id} session {session_id}"), self._writing(canonical_id):
            files = self._session(canonical_id, session_id) / FILES_MEMBER_ROOT
            listed = [
                _stored(path, path.relative_to(source).as_posix(), files)
                for path in sorted(source.rglob("*"))
                if path.is_file()
            ]
            _write(files.parent / _MANIFEST, {"files": listed})
        return {entry["path"]: (files / entry["path"]).as_uri() for entry in listed}

    def replace_knowledge(
        self,
        canonical_id: str,
        session_id: str,
        knowledge: Mapping[str, Any],
        *,
        scope: Mapping[str, Any] | None = None,
        objective_schema: str = "",
    ) -> dict[str, Any]:
        """Write the session's knowledge and scope as its next revision."""
        with _answering(f"write of {canonical_id} session {session_id}"), self._writing(canonical_id):
            path = self._session(canonical_id, session_id) / _KNOWLEDGE
            revision = int((_read(path) or {}).get("revision") or 0) + 1
            record = {
                "knowledge": dict(knowledge),
                "scope": dict(scope or {}),
                "objective_schema": objective_schema,
                "revision": revision,
            }
            _write(path, record)
        return {"canonical_id": canonical_id, "session_id": session_id, "revision": revision}

    def set_champion(
        self,
        canonical_id: str,
        session_id: str,
        *,
        metric: str,
        value: float,
        scope: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Name the session the champion of ``scope``; raises :class:`KBStoreError` with :data:`CONFLICT` when the
        champion there is measured on another metric or is not below ``value``."""
        with _answering(f"promotion in {canonical_id}"), self._writing(canonical_id) as identity:
            path = identity / _CHAMPIONS / _scope_file(scope)
            current = _read(path)
            if current is not None and (current.get("metric") != metric or not value > float(current["value"])):
                raise KBStoreError(f"{CONFLICT}: the champion is {current.get('session_id')} at {current['value']}")
            champion = {"metric": metric, "session_id": session_id, "value": value, "scope": dict(scope or {})}
            _write(path, champion)
        return {"champion": champion}


__all__ = ["CONFLICT", "VIEW_SCHEMA_VERSION", "LocalKBStore"]

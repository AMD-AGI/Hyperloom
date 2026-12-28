# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checkpoints: the objects, a checkpoint read and verified.

A part of ``arbor.checkpoints``, which gives every name here back; import from there.
"""

from __future__ import annotations

import hashlib
import json
import os
import zlib
from pathlib import Path

from arbor.checkpoints.layout import DIR, LATEST, NAMES, OBJECTS, _LATEST, _REPLACE, _SHA256_PREFIX, _UTF8
from arbor.checkpoints.redaction import secrets_in


# ── the store ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def _put(objects: Path, data: bytes) -> str:
    """Store ``data`` once, zlib-compressed, named by the sha256 of its bytes; the digest."""
    sha = hashlib.sha256(data).hexdigest()
    path = objects / sha
    if not path.exists():
        objects.mkdir(parents=True, exist_ok=True)
        tmp = objects / f".{sha}.{os.getpid()}.tmp"
        tmp.write_bytes(zlib.compress(data, 6))
        os.replace(tmp, path)
    return sha


def _get(objects: Path, sha: str | None, check: bool = False) -> bytes | None:
    """An object's bytes, or None when it is not stored; with ``check``, None too when its bytes are not its name."""
    if not sha:
        return None
    path = objects / sha
    if not path.is_file():
        return None
    try:
        data = zlib.decompress(path.read_bytes())
    except zlib.error:
        return None
    if check and hashlib.sha256(data).hexdigest() != sha:
        return None
    return data


def _write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding=_UTF8)
    os.replace(tmp, path)


def digest_of(doc: dict) -> str:
    """A manifest's id: the sha256 of its canonical JSON without the ``id`` itself."""
    body = {k: v for k, v in doc.items() if k != "id"}
    return _SHA256_PREFIX + hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _objects_of(doc: dict) -> dict[str, str]:
    """Every object a manifest names: ``{where: sha}``."""
    out = {}
    for part in ("state", "packages", "dossier_files"):
        for name, sha in (doc.get(part) or {}).items():
            out[f"{part}/{name}"] = sha
    for name, sha in ((doc.get("tree") or {}).get("files") or {}).items():
        out[f"tree/{name}"] = sha
    for name, sha in ((doc.get("history") or {}).get("files") or {}).items():
        out[f"history/{name}"] = sha
    for name, sha in ((doc.get("prompts") or {}).get("files") or {}).items():
        out[f"prompts/{name}"] = sha
    return out


# ── reading ───────────────────────────────────────────────────────────────────────────────────────────────────────────


def numbers(session_dir) -> list[int]:
    """The session's checkpoints, oldest first."""
    return sorted(int(p.stem) for p in (Path(session_dir) / DIR).glob("[0-9]*.json") if p.stem.isdigit())


def names(session_dir) -> dict[str, dict]:
    """The session's named checkpoints: ``{name: record}``."""
    out = {}
    for p in sorted((Path(session_dir) / DIR / NAMES).glob("*.json")):
        try:
            out[p.stem] = json.loads(p.read_text(encoding=_UTF8))
        except (OSError, ValueError):
            continue
    return out


def load(session_dir, ref=None) -> tuple[int, dict] | None:
    """A checkpoint, ``(iteration, manifest)``: ``ref`` an iteration, a name, or None/``latest`` for the newest; None
    when there is none."""
    base = Path(session_dir) / DIR
    if isinstance(ref, str) and not ref.isdigit() and ref != _LATEST:
        try:
            rec = json.loads((base / NAMES / f"{ref}.json").read_text(encoding=_UTF8))
        except (OSError, ValueError):
            return None
        return int(rec.get("checkpoint", 0)), rec.get("manifest") or {}
    number = int(ref) if ref not in (None, _LATEST) else None
    if number is None:
        try:
            number = int((base / LATEST).read_text().strip())
        except (OSError, ValueError):
            found = numbers(session_dir)
            if not found:
                return None
            number = found[-1]
    try:
        return number, json.loads((base / f"{number:04d}.json").read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None


def label(ref) -> str:
    return "the latest" if ref in (None, _LATEST) else (f"{int(ref):04d}" if str(ref).isdigit() else str(ref))


# ── compatibility ─────────────────────────────────────────────────────────────────────────────────────────────────────


def session_format(session_dir) -> int:
    """The session's format: its latest checkpoint's ``session_format``, or 0 when it has none."""
    found = load(session_dir) if session_dir else None
    return int(found[1].get("session_format", 1)) if found else 0


def refusals(session_dir) -> list[str]:
    """Why this Arbor must not continue the session: [] when its format is in ``version.CONTINUES``."""
    from arbor import version

    low, high = version.CONTINUES["session"]
    fmt = session_format(session_dir)
    if low <= fmt <= high:
        return []
    return [
        f"the session {session_dir} is in session format {fmt}; this Arbor ({version.VERSION}) continues formats "
        f"{low} to {high}. Continue it with an Arbor whose `python3 -m arbor version --json` lists {fmt} in "
        f"continues.session"
    ]


def verify(session_dir, ref=None) -> tuple[int | None, dict, list[str]]:
    """Check a checkpoint: ``(iteration, manifest, problems)``; no problems means it is whole, unaltered, in this
    Arbor's range and holds no credential."""
    from arbor import version

    found = load(session_dir, ref)
    if not found:
        return None, {}, [f"no checkpoint {label(ref)} in {Path(session_dir) / DIR}"]
    number, doc = found
    problems = []
    fmt = int(doc.get("session_format", 1))
    low, high = version.CONTINUES["session"]
    if not (max(low, 1) <= fmt <= high):
        problems.append(
            f"checkpoint {number:04d} is in session format {fmt}; this Arbor ({version.VERSION}) reads "
            f"formats {max(low, 1)} to {high}"
        )
    if "id" in doc and doc["id"] != digest_of(doc):
        problems.append(f"checkpoint {number:04d}'s manifest does not match its id: altered or partial")
    objects = Path(session_dir) / DIR / OBJECTS
    for where, sha in _objects_of(doc).items():
        data = _get(objects, sha, check=True)
        if data is None:
            problems.append(f"{where}: object {str(sha)[:12]} is missing or does not match its digest")
            continue
        if where.startswith(("prompts/", "state/", "tree/config.json", "tree/tree.patch", "tree/scratch.patch")):
            hits = secrets_in(data.decode(_UTF8, errors=_REPLACE))
            if hits:
                problems.append(f"{where}: holds credential-shaped values ({', '.join(sorted(set(hits)))})")
    return number, doc, problems

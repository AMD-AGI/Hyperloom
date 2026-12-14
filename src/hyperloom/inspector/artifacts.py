# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unified artifact index and typed viewers for every file in a session directory."""

from __future__ import annotations

import difflib
import json
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, BinaryIO

from hyperloom_multibranch.inspector.redact import redact, redact_lines, redact_text

_KIB = 1024
_MIB = _KIB * _KIB
MAX_FILES = 20000
MAX_JSON_BYTES = 16 * _MIB
MAX_TEXT_BYTES = 256 * _KIB
MAX_DIFF_BYTES = 2 * _MIB
# Bounds the diff's matcher together with difflib's autojunk, which leaves a line that makes up more than 1% of the
# second file (of 200 lines or more) out of the matcher's index; without it, repeated lines make the match cubic.
MAX_DIFF_LINES = 3000
BULK_MIN_FILES = 200
_UNPARSED_ROW_CHARS = 2000
_SKIP_DIRS = {"__pycache__", "aiter_jit_backup", "node_modules"}
_GIT_DIR = ".git"
_ENV_FILE_PREFIX = ".env"
# What makes a directory a git directory, as git itself tells one (``is_git_directory``): a bare repository is one.
_GIT_DIR_FILES, _GIT_DIR_DIRS = {"HEAD"}, {"objects", "refs"}


class Kind(str, Enum):
    """An artifact's ``type`` in the index and in a view payload."""

    TRACE = "trace"
    REPOSITORY = "repository"
    BINARY = "binary"
    JSONL = "jsonl"
    JSON = "json"
    LOG = "log"
    TEXT = "text"
    CONFIG = "config"
    OTHER = "other"


class Mode(str, Enum):
    """How :func:`view` renders an artifact: its payload's ``mode``."""

    JSON = "json"
    JSONL = "jsonl"
    TEXT = "text"
    META = "meta"


_OPAQUE_KINDS = (Kind.TRACE, Kind.BINARY)
# Masked by key as well as by pattern, so a client's ``mode`` must never route them to the pattern-only text path.
_STRUCTURED_KINDS = (Kind.JSON, Kind.JSONL)
_DEFAULT_MODE = {
    Kind.JSON: Mode.JSON,
    Kind.JSONL: Mode.JSONL,
    Kind.LOG: Mode.TEXT,
    Kind.TEXT: Mode.TEXT,
    Kind.CONFIG: Mode.TEXT,
    Kind.OTHER: Mode.TEXT,
}


def classify(name: str) -> Kind:
    lower = name.lower()
    if ".trace.json" in lower or lower.endswith(
        (".pt", ".gz", ".tgz", ".tar", ".zip", ".npz", ".bin", ".safetensors", ".db", ".db-wal", ".db-shm", ".sqlite")
    ):
        return Kind.TRACE if ".trace.json" in lower else Kind.BINARY
    if lower.endswith(".jsonl"):
        return Kind.JSONL
    if lower.endswith(".json"):
        return Kind.JSON
    if lower.endswith((".log", ".out", ".err")):
        return Kind.LOG
    if lower.endswith((".md", ".txt", ".rst")):
        return Kind.TEXT
    if lower.endswith((".yaml", ".yml", ".sh", ".toml", ".ini", ".cfg", ".patch", ".diff", ".py")):
        return Kind.CONFIG
    return Kind.OTHER


def resolve_inside(session_dir: Path, rel: str) -> Path | None:
    """Resolve *rel* against the session dir; ``None`` if it escapes it or names a ``.env`` file. Links are followed
    first, so none leads out of it."""
    root = session_dir.resolve()
    try:
        target = (root / rel).resolve()
    except (OSError, RuntimeError):
        return None
    if root != target and root not in target.parents:
        return None
    if target.name.startswith(_ENV_FILE_PREFIX):
        return None
    return target


class ArtifactIndex(list):
    """The index's entries; ``truncated`` says the walk stopped at ``MAX_FILES`` with more files left to list."""

    truncated = False


def _is_repository(dirs: list[str], files: list[str]) -> bool:
    """Whether a directory holding *dirs* and *files* is a git checkout (it holds ``.git``) or a bare repository."""
    return _GIT_DIR in dirs or _GIT_DIR in files or (_GIT_DIR_FILES <= set(files) and _GIT_DIR_DIRS <= set(dirs))


def _repository_entry(path: Path, rel: str) -> dict:
    """A repository as one entry: its files are git's, and a checkout's can outnumber the rest of the session."""
    return {"path": rel, "size": None, "mtime": path.stat().st_mtime, "type": Kind.REPOSITORY, "bulk": rel}


def index(session_dir: Path) -> ArtifactIndex:
    """Every file below the session dir, up to ``MAX_FILES``, with its type; a repository is one entry and is not walked
    (:func:`_is_repository`); ``.env*`` and links that lead out of the session never listed."""
    out = ArtifactIndex()
    for dirpath, dirs, files in os.walk(session_dir):
        here = Path(dirpath)
        if here != session_dir and _is_repository(dirs, files):
            dirs[:] = []
            out.append(_repository_entry(here, here.relative_to(session_dir).as_posix()))
            continue
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith(_ENV_FILE_PREFIX))
        for name in sorted(files):
            if name.startswith(_ENV_FILE_PREFIX):
                continue
            path = Path(dirpath) / name
            rel = path.relative_to(session_dir).as_posix()
            if path.is_symlink() and resolve_inside(session_dir, rel) is None:
                continue
            try:
                st = path.stat()
            except (FileNotFoundError, PermissionError):
                continue
            if len(out) >= MAX_FILES:
                out.truncated = True
                return _mark_bulk(out)
            out.append({"path": rel, "size": st.st_size, "mtime": st.st_mtime, "type": classify(name)})
    return _mark_bulk(out)


def _mark_bulk(files: ArtifactIndex) -> ArtifactIndex:
    """Tag files below a large subtree with ``bulk``: that subtree's root.

    The root is the outermost directory below the first path segment that holds more than ``BULK_MIN_FILES`` files, so
    a client can show it as one collapsed entry.
    """
    counts: dict[str, int] = {}
    for a in files:
        parts = a["path"].split("/")[:-1]
        for i in range(1, len(parts) + 1):
            key = "/".join(parts[:i])
            counts[key] = counts.get(key, 0) + 1
    for a in files:
        parts = a["path"].split("/")[:-1]
        for i in range(2, len(parts) + 1):
            key = "/".join(parts[:i])
            if counts[key] > BULK_MIN_FILES:
                a["bulk"] = key
                break
    return files


def _meta(path: Path, kind: Kind, rel: str) -> dict:
    st = path.stat()
    return {"path": rel, "type": kind, "size": st.st_size, "mtime": st.st_mtime}


@dataclass(frozen=True)
class _TextWindow:
    """Whole lines of a file: ``text`` is bytes ``start`` to ``end``, ``note`` says why it is not what was asked."""

    text: str
    start: int
    end: int
    note: str | None = None


def _line_start(fh: BinaryIO, pos: int, max_bytes: int) -> int | None:
    """Offset of the beginning of the line that holds byte *pos*; None when that is more than *max_bytes* back."""
    lo = max(0, pos - max_bytes)
    fh.seek(lo)
    newline = fh.read(pos - lo).rfind(b"\n")
    if newline >= 0:
        return lo + newline + 1
    return 0 if lo == 0 else None


def _read_text(path: Path, offset: int | None, max_bytes: int) -> _TextWindow:
    """The whole lines around *offset* (around the last *max_bytes* when None): at least those bytes, at most
    *max_bytes* more on each side.

    The caller masks the window, and a secret cut by the window's edge no longer matches a pattern, so an edge never
    falls inside a line. A line that does not fit in *max_bytes* is refused, not cut.
    """
    size = path.stat().st_size
    want = max(0, size - max_bytes) if offset is None else min(max(0, offset), size)
    if want == size:
        return _TextWindow("", size, size)
    refused = _TextWindow(
        "",
        want,
        want,
        f"the line holding byte {want} is longer than {max_bytes} bytes and is not shown: "
        "a secret cut by the window could not be masked",
    )
    with path.open("rb") as fh:
        start = _line_start(fh, want, max_bytes)
        if start is None:
            return refused
        fh.seek(start)
        data = fh.read(want - start + max_bytes)
    if start + len(data) < size:
        data = data[: data.rfind(b"\n") + 1]
        if not data:
            return refused
    note = None
    if offset is not None and start < want:
        note = f"starts at byte {start}, the beginning of the line holding byte {want}"
    return _TextWindow(_decode(data), start, start + len(data), note)


def _decode(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _mode_for(kind: Kind, requested: str | None) -> Mode:
    """The mode to render in: the client's *requested* one, except that JSON and JSONL are always parsed."""
    if requested is None:
        return _DEFAULT_MODE.get(kind, Mode.META)
    try:
        asked = Mode(requested)
    except ValueError:
        raise ValueError(f"unknown mode {requested!r}; expected one of {[m.value for m in Mode]}") from None
    if kind in _STRUCTURED_KINDS and asked is not Mode.META:
        return _DEFAULT_MODE[kind]
    return asked


def view(session_dir: Path, rel: str, mode: str | None = None, offset: int | None = None, limit: int = 500) -> dict:
    """Typed payload for one artifact. Raises ``PermissionError`` / ``FileNotFoundError``."""
    path = resolve_inside(session_dir, rel)
    if path is None:
        raise PermissionError(rel)
    if not path.is_file():
        raise FileNotFoundError(rel)
    kind = classify(path.name)
    mode = _mode_for(kind, mode)
    out = _meta(path, kind, rel)
    out["mode"] = mode
    if mode == Mode.META or kind in _OPAQUE_KINDS:
        out["mode"] = Mode.META
        return out
    if mode == Mode.JSON:
        if out["size"] > MAX_JSON_BYTES:
            out["mode"], out["note"] = Mode.TEXT, "too large to parse; showing the tail"
        else:
            try:
                out["data"] = redact(json.loads(_decode(path.read_bytes())))
                return out
            except json.JSONDecodeError as exc:
                out["mode"], out["note"] = Mode.TEXT, f"invalid JSON ({exc.msg}); showing text"
    if mode == Mode.JSONL:
        return {**out, **_jsonl_page(path, offset or 0, limit)}
    window = _read_text(path, offset, MAX_TEXT_BYTES)
    out.update(
        {
            "mode": Mode.TEXT,
            "text": redact_lines(window.text),
            "start": window.start,
            "end": window.end,
            "truncated": window.start > 0 and offset is None,
        }
    )
    if window.note:
        out["note"] = "; ".join(filter(None, (out.get("note"), window.note)))
    return out


def _jsonl_row(line: bytes) -> Any:
    """One JSONL line as it is served: parsed and masked by key, or, when it does not parse, its text masked and then
    cut, since a secret cut short no longer matches a pattern."""
    try:
        return redact(json.loads(line))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {"_unparsed": redact_text(_decode(line))[:_UNPARSED_ROW_CHARS]}


def _jsonl_page(path: Path, offset: int, limit: int) -> dict:
    rows, total = [], 0
    with path.open("rb") as fh:
        for line in fh:
            if not line.strip():
                continue
            if offset <= total < offset + limit:
                rows.append(_jsonl_row(line))
            total += 1
    return {"rows": rows, "offset": offset, "total": total}


def _masked_json_lines(text: str) -> list[str]:
    """A JSON document's lines, masked by key, in the file's key order. Text that does not parse is masked as
    :func:`view` shows it (:func:`redact_lines`)."""
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return redact_lines(text).splitlines()
    return json.dumps(redact(doc), indent=1, ensure_ascii=False).splitlines()


def _masked_lines(data: bytes, kind: Kind) -> list[str]:
    """The lines of a file as a diff shows them, masked as :func:`view` masks the same file: a JSON document and each
    JSONL row by key, other text by :func:`redact_lines`."""
    if kind is Kind.JSONL:
        return [json.dumps(_jsonl_row(line), ensure_ascii=False) if line.strip() else "" for line in data.splitlines()]
    if kind is Kind.JSON:
        return _masked_json_lines(_decode(data))
    return redact_lines(_decode(data)).splitlines()


def _diffable_lines(session_dir: Path, rel: str) -> list[str]:
    """The masked lines of one side of a diff (:func:`_masked_lines`). Raises ``PermissionError`` /
    ``FileNotFoundError``, and ``ValueError`` for a file that is opaque, over :data:`MAX_DIFF_BYTES` or over
    :data:`MAX_DIFF_LINES`."""
    path = resolve_inside(session_dir, rel)
    if path is None:
        raise PermissionError(rel)
    if not path.is_file():
        raise FileNotFoundError(rel)
    kind = classify(path.name)
    if kind in _OPAQUE_KINDS or path.stat().st_size > MAX_DIFF_BYTES:
        raise ValueError(f"{rel}: not a diffable text file")
    lines = _masked_lines(path.read_bytes(), kind)
    if len(lines) > MAX_DIFF_LINES:
        raise ValueError(f"{rel}: {len(lines)} lines; a diff is limited to {MAX_DIFF_LINES} lines per file")
    return lines


def diff(session_dir: Path, rel_a: str, rel_b: str, context: int = 3) -> dict:
    """Side-by-side diff rows ``[tag, a_line_no, a_text, b_line_no, b_text]`` of two text artifacts."""
    a, b = _diffable_lines(session_dir, rel_a), _diffable_lines(session_dir, rel_b)
    rows = []
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=True)
    for group in matcher.get_grouped_opcodes(context):
        rows.append(["hunk", None, "", None, ""])
        for tag, i1, i2, j1, j2 in group:
            for k in range(max(i2 - i1, j2 - j1)):
                ai, bj = i1 + k, j1 + k
                rows.append(
                    [
                        tag,
                        ai + 1 if ai < i2 else None,
                        a[ai] if ai < i2 else "",
                        bj + 1 if bj < j2 else None,
                        b[bj] if bj < j2 else "",
                    ]
                )
    return {"a": rel_a, "b": rel_b, "rows": rows, "identical": not rows}

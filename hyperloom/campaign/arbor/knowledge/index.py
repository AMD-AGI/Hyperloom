# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The indexes: SQLite FTS5 over chunks, ranked by BM25.

- **One per source and pin** (``build``), built by ``sync``: ``chunks`` holds each chunk's source, pin, page, title,
  heading path, line span, tags, weight and any correction; ``fts`` indexes its title, heading, tags and text (Porter
  stemming over unicode61).
- **One per campaign's set of pins** (``combine``), built from those on the first search: BM25's word statistics are
  then the campaign's, so scores from a source of nine chunks and one of five thousand are on one scale.
- **A query:** its words OR'd, each quoted, with the adapters' aliases beside them. BM25 weighs the heading over the
  title over the tags over the text, and each chunk's score is multiplied by its page's weight.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

FILE = "index.sqlite"
VERSION = 3
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*")
_STOP = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
}
_SCHEMA = (
    "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);"
    "CREATE TABLE chunks(id INTEGER PRIMARY KEY, source TEXT, pin TEXT, path TEXT, title TEXT, heading TEXT,"
    " start INT, end INT, text TEXT, tags TEXT, weight REAL, caveat TEXT);"
    "CREATE VIRTUAL TABLE fts USING fts5(title, heading, tags, text, content='chunks', content_rowid='id',"
    " tokenize='porter unicode61');"
)
_COLUMNS = "source, pin, path, title, heading, start, end, text, tags, weight, caveat"


@dataclass
class Hit:
    chunk: int
    source: str
    pin: str
    path: str
    title: str
    heading: str
    start: int
    end: int
    score: float  # BM25 times the page's weight: lower is better (SQLite's convention)
    snippet: str
    caveat: str = ""


def _write(path: Path, fill) -> int:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript(_SCHEMA)
    fill(db)
    db.execute("INSERT INTO fts(fts) VALUES ('rebuild')")
    db.execute("INSERT INTO meta VALUES ('version', ?)", (str(VERSION),))
    n = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    db.commit()
    db.close()
    tmp.replace(path)
    return n


def build(path: Path, chunks, source: str = "", pin: str = "") -> int:
    """Write one source's index at ``path`` from ``chunks`` (``adapters.markdown.Chunk``); the number indexed."""

    def fill(db):
        db.executemany(
            f"INSERT INTO chunks({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                (source, pin, c.path, c.title, c.heading, c.start, c.end, c.text, c.tags, c.weight, c.caveat)
                for c in chunks
            ),
        )

    return _write(path, fill)


def combine(path: Path, parts: list[Path]) -> int:
    """Write one index at ``path`` holding every chunk of the source indexes ``parts``; the number indexed."""

    def fill(db):
        for k, part in enumerate(parts):
            # A plain path: a "file:" URI in ATTACH needs SQLite built with URIs on, which some clusters' Python is not.
            db.execute(f"ATTACH DATABASE ? AS p{k}", (str(Path(part)),))
            db.execute(f"INSERT INTO chunks({_COLUMNS}) SELECT {_COLUMNS} FROM p{k}.chunks")
            db.commit()
            db.execute(f"DETACH DATABASE p{k}")

    return _write(path, fill)


def terms(query: str) -> list[str]:
    """The query's words, lower-cased, without stop words, in order, once each."""
    out = []
    for w in _WORD.findall(query or ""):
        w = w.lower().strip(".-+")
        if w and w not in _STOP and w not in out:
            out.append(w)
    return out


def match(query: str, aliases=()) -> str:
    """The FTS5 expression for a query: each word and alias, quoted, OR'd."""
    words = terms(query) + [a.lower() for a in aliases if a and a.lower() not in terms(query)]
    return " OR ".join('"' + w.replace('"', '""') + '"' for w in words)


#: How many tokens of a chunk a hit's snippet shows.
SNIPPET_TOKENS = 28


def search(path: Path, query: str, limit: int = 8, aliases=(), sources: list[str] | None = None) -> list[Hit]:
    """The index's best chunks for ``query``, from ``sources`` when given."""
    expr = match(query, aliases)
    if not expr:
        return []
    only = ""
    args: list = [SNIPPET_TOKENS, expr]
    if sources is not None:
        if not sources:
            return []
        only = f" AND chunks.source IN ({', '.join('?' * len(sources))})"
        args += list(sources)
    db = sqlite3.connect(f"file:{Path(path)}?mode=ro", uri=True)
    try:
        rows = db.execute(
            "SELECT chunks.id, chunks.source, chunks.pin, chunks.path, chunks.title, chunks.heading, chunks.start,"
            " chunks.end, bm25(fts, 2.0, 4.0, 1.5, 1.0) * coalesce(chunks.weight, 1.0) AS score,"
            " snippet(fts, 3, '[', ']', '…', ?), coalesce(chunks.caveat, '')"
            f" FROM fts JOIN chunks ON chunks.id = fts.rowid WHERE fts MATCH ?{only} ORDER BY score LIMIT ?",
            (*args, limit),
        ).fetchall()
    finally:
        db.close()
    return [Hit(*r) for r in rows]


def texts(path: Path, ids: list[int]) -> dict[int, str]:
    """The text of the chunks ``ids``."""
    if not ids:
        return {}
    db = sqlite3.connect(f"file:{Path(path)}?mode=ro", uri=True)
    try:
        rows = db.execute(f"SELECT id, text FROM chunks WHERE id IN ({', '.join('?' * len(ids))})", ids).fetchall()
    finally:
        db.close()
    return dict(rows)


def count(path: Path) -> int:
    db = sqlite3.connect(f"file:{Path(path)}?mode=ro", uri=True)
    try:
        return db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    finally:
        db.close()

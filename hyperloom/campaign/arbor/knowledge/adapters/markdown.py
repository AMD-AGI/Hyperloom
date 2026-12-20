# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The generic adapter: a tree of markdown pages.

- **A page:** a ``.md`` file under the source's ``paths`` (all of it when none are given), not under ``exclude``, under
  ``MAX_PAGE_BYTES``. Its title is its frontmatter's ``title``, else its first heading, else its file name.
- **Its metadata:** the YAML frontmatter, when the page starts with one (KernelForge's and KernelWiki's pages do). The
  values of ``TAG_KEYS`` become the page's tags, which the index searches beside its title and text.
- **Its weight** (``weight``), which multiplies its chunks' scores: 1, and ``INDEX_WEIGHT`` for a page that is a map of
  other pages (frontmatter ``kind: index``, or a file named ``INDEX.md``), mostly links.
- **A chunk:** one section, from a heading to the next, split at about ``CHUNK_CHARS`` on line boundaries. It keeps
  its heading path (``Part › Section``) and its line span in the file, which a citation names. Headings inside code
  fences are not headings. A section with under ``MIN_SECTION_CHARS`` of body joins the one before it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SUFFIXES = (".md", ".markdown")
MAX_PAGE_BYTES = 2_000_000
CHUNK_CHARS = 1500
MIN_SECTION_CHARS = 200
INDEX_WEIGHT = 0.8
TAG_KEYS = ("tags", "type", "kind", "scope", "kernel_types", "languages", "architectures", "repo", "keywords")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass
class Page:
    path: str                     # relative to the source's root, with forward slashes
    title: str
    text: str
    meta: dict = field(default_factory=dict)
    body_line: int = 1            # the first line after the frontmatter
    weight: float = 1.0


@dataclass
class Chunk:
    path: str
    title: str
    heading: str
    start: int                    # 1-based, inclusive
    end: int
    text: str
    tags: str = ""
    weight: float = 1.0
    caveat: str = ""              # a correction to a line in it (the source's ``stale`` file), set by the cache


def wanted(rel: str, source) -> bool:
    """Whether a path in the source is one of its pages: under its ``paths`` (all of it when none are given) and not
    under its ``exclude``. What ``pages`` indexes, and what ``get`` and a citation may name."""
    if source.paths and not any(rel == p.rstrip("/") or rel.startswith(p.rstrip("/") + "/") for p in source.paths):
        return False
    return not any(rel == p.rstrip("/") or rel.startswith(p.rstrip("/") + "/") for p in source.exclude)


def frontmatter(text: str) -> tuple[dict, int]:
    """A page's YAML frontmatter, and the line its body starts on; ({}, 1) when it has none or it does not parse."""
    if not text.startswith("---\n"):
        return {}, 1
    end = text.find("\n---", 4)
    if end < 0:
        return {}, 1
    import yaml
    try:
        meta = yaml.safe_load(text[4:end]) or {}
    except yaml.YAMLError:
        return {}, 1
    if not isinstance(meta, dict):
        return {}, 1
    return meta, text[:end + 4].count("\n") + 2


def tags(meta: dict) -> str:
    """The page's frontmatter values that name what it is about, as words for the index."""
    out = []
    for key in TAG_KEYS:
        v = meta.get(key)
        for x in v if isinstance(v, list) else [v]:
            if isinstance(x, (str, int, float)) and str(x).strip():
                out.append(str(x).strip())
    return " ".join(out)[:1000]


def weight(page: Page) -> float:
    """How much a page's chunks count: less for a map of other pages."""
    if str(page.meta.get("kind") or "").lower() == "index" or Path(page.path).name.upper() == "INDEX.MD":
        return INDEX_WEIGHT
    return 1.0


def pages(root: Path, source) -> list[Page]:
    """The source's pages, in path order."""
    out = []
    root = Path(root)
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in SUFFIXES or any(part.startswith(".") for part in
                                                                     f.relative_to(root).parts):
            continue
        rel = f.relative_to(root).as_posix()
        if not wanted(rel, source) or f.stat().st_size > MAX_PAGE_BYTES:
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        meta, body = frontmatter(text)
        title = str(meta.get("title") or "").strip()
        if not title:
            first = next((m.group(2) for line in text.splitlines()[body - 1:] if (m := _HEADING.match(line))), "")
            title = first or f.stem
        page = Page(path=rel, title=title[:200], text=text, meta=meta, body_line=body)
        page.weight = weight(page)
        out.append(page)
    return out


def _sections(page: Page) -> list[tuple[str, int, list[str]]]:
    """The page's body by heading, as (heading path, first line, lines); a heading inside a code fence is none, and
    a section with no text is left out."""
    lines = page.text.splitlines()
    sections: list[tuple[str, int, list[str]]] = []          # (heading path, first line, lines)
    stack: list[tuple[int, str]] = []
    current: tuple[str, int, list[str]] = ("", page.body_line, [])
    fenced = False
    for n, line in enumerate(lines[page.body_line - 1:], page.body_line):
        if _FENCE.match(line):
            fenced = not fenced
        m = None if fenced else _HEADING.match(line)
        if m:
            if current[2] and any(x.strip() for x in current[2]):
                sections.append(current)
            level = len(m.group(1))
            stack = [(lv, h) for lv, h in stack if lv < level] + [(level, m.group(2))]
            current = (" › ".join(h for _, h in stack), n, [line])
        else:
            current[2].append(line)
    if current[2] and any(x.strip() for x in current[2]):
        sections.append(current)
    return sections


def _merged(sections: list[tuple[str, int, list[str]]]) -> list[tuple[str, int, list[str]]]:
    """The sections with the small ones joined to a neighbour."""
    # A section with little body (a file list, a one-line note) joins the one before it, or the first the one after:
    # BM25 favours short text, and a list of file names outranked the pages that answer (KernelWiki's PR pages).
    merged: list[tuple[str, int, list[str]]] = []
    for heading, first, body in sections:
        small = sum(len(x) for x in body[1:] if x.strip()) < MIN_SECTION_CHARS
        next_to = bool(merged) and merged[-1][1] + len(merged[-1][2]) == first
        if next_to and len(merged) == 1 and _small(merged[0]):
            merged[-1] = (heading, merged[-1][1], merged[-1][2] + body)     # a bare title: its section's heading
        elif next_to and small:
            merged[-1] = (merged[-1][0], merged[-1][1], merged[-1][2] + body)
        else:
            merged.append((heading, first, body))
    return merged


def chunks(page: Page) -> list[Chunk]:
    """The page's sections, each split at about ``CHUNK_CHARS``."""
    merged = _merged(_sections(page))
    words = tags(page.meta)
    out = []

    def chunk(heading, start, buf) -> Chunk:
        return Chunk(page.path, page.title, heading, start, start + len(buf) - 1, "\n".join(buf), words, page.weight)

    for heading, first, body in merged:
        start, buf, size = first, [], 0
        for k, line in enumerate(body):
            buf.append(line)
            size += len(line) + 1
            if size >= CHUNK_CHARS and k < len(body) - 1:
                out.append(chunk(heading, start, buf))
                start, buf, size = start + len(buf), [], 0
        if buf and any(x.strip() for x in buf):
            out.append(chunk(heading, start, buf))
    return out


def _small(section: tuple[str, int, list[str]]) -> bool:
    return sum(len(x) for x in section[2][1:] if x.strip()) < MIN_SECTION_CHARS


def expand(query: str, root: Path | None = None) -> list[str]:
    """Other spellings of the query's terms; the generic adapter has none."""
    return []

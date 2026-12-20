# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""KernelWiki (mit-han-lab/KernelWiki): markdown pages with frontmatter, read as ``markdown`` reads them, with two things
of its own.

- **Weights by kind of page** (``PATH_WEIGHTS``): its synthesized pages (``wiki/``) count fully, its sources (blogs,
  docs, contests) a little less, and an upstream PR's page least, since most of one is the PR's own description.
- **Its aliases** (``data/aliases.yaml``: ``canonical: [alias, ...]``): a query that names a term in one spelling also
  searches its others (``TMA``, "tensor memory accelerator"). The registry's ``paths`` must fetch ``data/``.

Its own ``scripts/query.py`` ranks pages by its tags; the combined index does that work here, with the frontmatter's
tags indexed beside each page's text, so every source is ranked on one scale.
"""

from __future__ import annotations

import re
from pathlib import Path

from arbor.knowledge.adapters import markdown
from arbor.knowledge.adapters.markdown import chunks  # noqa: F401 - the adapter interface

PATH_WEIGHTS = (("wiki/", 1.0), ("sources/prs/", 0.75), ("sources/", 0.9))
ALIASES = Path("data") / "aliases.yaml"
_LOADED: dict[str, list[set[str]]] = {}


def pages(root: Path, source) -> list[markdown.Page]:
    out = markdown.pages(root, source)
    for page in out:
        page.weight *= next((w for prefix, w in PATH_WEIGHTS if page.path.startswith(prefix)), 1.0)
    return out


def aliases(root: Path) -> list[set[str]]:
    """Each canonical term with its aliases, lower-cased; [] when the file is not there."""
    key = str(root)
    if key not in _LOADED:
        groups = []
        try:
            import yaml
            doc = yaml.safe_load((Path(root) / ALIASES).read_text(encoding="utf-8")) or {}
        except (OSError, ValueError, ImportError):
            doc = {}
        for canonical, others in (doc.items() if isinstance(doc, dict) else []):
            names = {str(canonical).lower()} | {str(x).lower() for x in others or [] if str(x).strip()}
            groups.append(names)
        _LOADED[key] = groups
    return _LOADED[key]


def _names(text: str, term: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", text) is not None


def expand(query: str, root: Path | None = None, skip: frozenset[str] = frozenset()) -> list[str]:
    """The other spellings of every aliased term the query names; a group that holds a name in ``skip`` is left as it
    is (an adapter that reads a wiki's aliases but not all of them)."""
    if root is None:
        return []
    q = (query or "").lower()
    out: list[str] = []
    for group in aliases(root):
        if group & skip:
            continue
        if any(_names(q, name) for name in group):
            out += sorted(name for name in group if not _names(q, name) and name not in out)
    return out

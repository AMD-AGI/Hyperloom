# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Knowledge search: one ``knowledge:search`` skill in front of pinned knowledge
packages, so an agent gets small, cited answers and never reads the pages themselves.

- **The registry** (``sources.json`` here and the files it reads with it, ``registry.py``): one entry per package, a repository, a folder or a file at
  a pin, with its licence, where it applies and how far it is trusted.
- **The cache** (``cache.py``): ``python3 -m arbor.knowledge sync`` fetches each package at its pin and builds its
  index, one folder per ``<id>@<pin>``, outside the checkout and the session.
- **The index** (``index.py``): SQLite FTS5 over each page's sections.
- **The verbs** (``search.py``), each with a payload cap and a budget per iteration: ``find`` (cited snippets), ``get``
  (one section by its citation), and ``ask`` (a reader sub-agent's cited answer, its quotes checked).

The two pages beside this file (``mi355x-optimization.md``, ``tracelens-usage.md``) are rendered into every agent's
program (``arbor/pack/render.py`` reads ``*.md`` here). This package adds no markdown at this level: anything added
would reach every prompt.
"""

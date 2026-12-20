# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How a source's pages are read: an adapter turns a source's files into pages (``pages``, each with its weight) and
pages into chunks (``chunks``), and may expand a query with the source's own aliases (``expand``).

- ``markdown``: any tree of markdown pages, with YAML frontmatter when a page has it. KernelForge's knowledge base is
  such a tree: its ``kb_store``, ``pr_knowledge`` and ``experience`` folders hold code that fills stores at run time,
  no pages.
- ``kernelwiki``: KernelWiki's pages, weighted by kind, with its aliases.

A source of a new shape gets an adapter here, and a registry entry names it. A private source's adapter stays with its
entry, on the internal tree (``registry.PRIVATE``): ``private/adapters.py`` maps its name, added here when that
folder is there."""

from __future__ import annotations

import importlib

from arbor.knowledge.adapters import kernelwiki, markdown

ADAPTERS = {"markdown": markdown, "kernelwiki": kernelwiki}
try:
    from arbor.knowledge.private.adapters import NAMES as _PRIVATE
except ModuleNotFoundError as exc:      # the public tree has no private folder; any other error is raised
    if exc.name not in ("arbor.knowledge.private", "arbor.knowledge.private.adapters"):
        raise
    _PRIVATE = ()
for _name in _PRIVATE:
    ADAPTERS[_name] = importlib.import_module(f"arbor.knowledge.private.{_name}")


def get(name: str):
    return ADAPTERS[name]

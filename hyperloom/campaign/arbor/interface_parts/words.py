# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host contract: the names a text defines, for the contract's vocabulary.

A part of ``arbor.interface`` (``arbor/interface.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import re


# ── the names it defines ──────────────────────────────────────────────────────

#: In prose: a path (a slash in it) or a file of a kind Arbor writes; a name in capitals (STOP, SIGTERM); a name quoted
#: in backticks.
_PATH_WORD = re.compile(r"(?:~|[\w.<>*-]*[\w<>*])(?:/[\w.<>*-]*)+"
                        r"|[\w<>*-]+\.(?:json|jsonl|md|patch|seq|yaml|env|txt|log)\b")
_CAPS_WORD = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
_TICKED = re.compile(r"`([^`]+)`")
#: A value that is a name, not prose: no space in it.
_NAME = re.compile(r"^[\w.:/*<>@+-]+$")


def _prose_names(text: str, found: set[str]) -> None:
    """Add to ``found`` the names a piece of prose cites: what it quotes in backticks, whole and word by word; the
    paths and the files it names; the names in capitals."""
    for quoted in _TICKED.findall(text):
        found.add(quoted.strip())
        found.update(quoted.split())
    found.update(_PATH_WORD.findall(text))
    found.update(_CAPS_WORD.findall(text))


def _doc_names(node, found: set[str]) -> None:
    """Add to ``found`` the contract's own names below ``node``: its keys at every depth, its values that are names,
    and what its prose cites."""
    if isinstance(node, dict):
        for key, value in node.items():
            found.add(str(key))
            _doc_names(value, found)
    elif isinstance(node, list):
        for value in node:
            _doc_names(value, found)
    elif isinstance(node, str):
        if _NAME.match(node):
            found.add(node)
        else:
            _prose_names(node, found)


def _schema_names(node, found: set[str]) -> None:
    """Add to ``found`` a record schema's names below ``node``: what its titles and descriptions cite, its id and
    its values that are names, and its properties at every depth."""
    if not isinstance(node, dict):
        return
    for key in ("title", "description"):
        if isinstance(node.get(key), str):
            _prose_names(node[key], found)
    for value in [node.get("$id"), node.get("const"), *(node.get("enum") or [])]:
        if isinstance(value, str) and _NAME.match(value):
            found.add(value)
    for name, sub in (node.get("properties") or {}).items():
        found.add(name)
        _schema_names(sub, found)
    for key in ("items", "additionalProperties"):
        _schema_names(node.get(key), found)

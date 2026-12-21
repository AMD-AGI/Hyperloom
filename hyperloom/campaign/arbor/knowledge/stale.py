# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Corrections to a source: a registry entry's ``stale`` file, applied as caveats to the chunks they correct.

The file is markdown whose tables list a line of the source and what is right, as the kernels skill's
``reference/STALE.md`` does:

    | File:line | The claim | The right value |
    | `cdna4/memory.md:12` | "LDS per CU: 999 KiB ..." | 160 KiB on gfx950 ... |
    | same file, `:20` | "one L2 for the whole GPU" | 4 MB of L2 per XCD ... |

- **A row** whose first cell holds a backticked ``path:line``, or ``:line`` for the path of the cell or row before it,
  corrects those lines. Its second cell is the claim and its third what is right.
- **The paths** are relative to the source's root, as its pages' paths are.
- **Other rows,** a table's header, and lists (the file's "correct, no action" hits) are not corrections.
"""

from __future__ import annotations

import re
from pathlib import Path

_ROW = re.compile(r"^\|(.+)\|$")
_TICK = re.compile(r"`([^`]+)`")
CAVEAT_CHARS = 400


def parse(path: Path) -> dict[str, list[tuple[int, str, str]]]:
    """The corrections in ``path``, by page: ``{page: [(line, claim, right), ...]}``; {} when it cannot be read."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return {}
    out: dict[str, list[tuple[int, str, str]]] = {}
    last = ""
    for line in text.splitlines():
        m = _ROW.match(line.strip())
        if not m:
            continue
        cells = [c.strip() for c in m.group(1).split("|")]
        if len(cells) < 3 or set(cells[0]) <= set("-: "):
            continue
        for ref in _TICK.findall(cells[0]):
            page, _, n = ref.rpartition(":")
            if not n.isdigit():
                continue
            last = page or last
            if last:
                out.setdefault(last, []).append((int(n), cells[1], cells[2]))
    return out


def apply(chunks, corrections: dict) -> int:
    """Set each chunk's caveat from the corrections to its lines; the number of chunks that got one."""
    n = 0
    for c in chunks:
        found = [
            f"line {line}: {claim} -> {right}"
            for line, claim, right in corrections.get(c.path, [])
            if c.start <= line <= c.end
        ]
        if found:
            c.caveat = "; ".join(found)[:CAVEAT_CHARS]
            n += 1
    return n

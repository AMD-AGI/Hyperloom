# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Where the versions' paragraphs of the host contract's description are, and how one more is written.

The contract's description begins in ``arbor/interface.py``'s docstring and tells its first versions there. From
2.13 on, what each version added is a paragraph "2.N: ..." in a module of this folder, ``history_<major>_<N>.py``:
the module's docstring is the paragraphs of a range of versions, and the module is named for the range's first.
Nothing reads the paragraphs but a person. One thing writes them: the numbering, at a release
(``python3 -m arbor.contract number``, arbor/contract.py), through ``write``.

- **Which module a version's paragraph goes into** (``file_of``): a new module begins at every multiple of ``SPAN``
  versions; of the modules that are there for the version's span, the one with the latest first version not after
  it. So a person splits a range by beginning a module in between, and the numbering follows.
- **No module is longer than a host's gate allows a module** (``MAX_LINES``): ``over`` says, before anything is
  written, which module a list of paragraphs would take past it, and the numbering stops there.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

_UTF8 = "utf-8"
_NEWLINE = "\n"

#: The folder of the history's modules, relative to the tree.
DIR = "arbor/interface_parts"
FILE = re.compile(r"^history_(\d+)_(\d+)\.py$")
#: A new module begins at every multiple of this many versions; a person may begin one in between.
SPAN = 25
#: The longest a history module may be, in lines: what a host's gate allows a module.
MAX_LINES = 1200
#: The width a paragraph is wrapped to, the description's own.
WIDTH = 116
#: How a history module ends: its docstring's closing line.
CLOSE = '"""\n'
NOTICE = "# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.\n# SPDX-License-Identifier: MIT\n"


def file_of(root: Path, version: str) -> str:
    """The module that holds ``version``'s paragraph, relative to the tree: of the modules that are there for the
    version's span, the one with the latest first version not after it; else the span's own, which is not there
    yet."""
    major, minor = (int(n) for n in version.split("."))
    span = minor // SPAN * SPAN
    there = [(FILE.match(path.name), path.name) for path in sorted((Path(root) / DIR).glob("history_*.py"))]
    # The module by the name it has: one a person began may write its first version another way (a zero before it).
    firsts = [
        (int(m.group(2)), name)
        for m, name in there
        if m and int(m.group(1)) == major and span <= int(m.group(2)) <= minor
    ]
    return f"{DIR}/{max(firsts)[1]}" if firsts else f"{DIR}/history_{major}_{span}.py"


def new(rel: str) -> str:
    """A history module with no paragraph yet: the notice, and its docstring's first lines."""
    major, first = FILE.match(Path(rel).name).groups()
    return (
        f'{NOTICE}"""The host contract\'s own words for its versions, from {major}.{first} on (``arbor.host``).\n\n'
        "What each version added, as its change said it: a part of the contract's description, which begins in\n"
        "``arbor/interface.py`` and goes on from module to module, each named for the first version of its range.\n"
        "``python3 -m arbor.contract number`` writes a version's paragraph here at a release, into the module of\n"
        f"the version's range; nothing else writes this file, and nothing reads it but a person.\n{CLOSE}"
    )


def paragraph(version: str, words: str) -> str:
    """A version's paragraph as the history holds it."""
    return textwrap.fill(f"{version}: {words}", WIDTH, break_long_words=False, break_on_hyphens=False)


def with_paragraph(text: str, one: str, rel: str) -> str:
    """A history module's text with one more paragraph at its end."""
    if not text.endswith(CLOSE):
        raise ValueError(f"{rel}: the module does not end with its docstring's closing line")
    return f"{text[: -len(CLOSE)]}\n{one}\n{CLOSE}"


def _text(root: Path, rel: str) -> str:
    path = Path(root) / rel
    return path.read_text(encoding=_UTF8) if path.is_file() else new(rel)


def over(root: Path, todo: list[tuple[str, str]]) -> str | None:
    """Why the paragraphs of ``todo`` ((version, its words) each, in order) cannot be written: the first module
    that would be longer than ``MAX_LINES`` with them; None when every module stays within it. Nothing is
    written."""
    texts: dict[str, str] = {}
    for version, words in todo:
        rel = file_of(root, version)
        texts[rel] = with_paragraph(texts.get(rel) or _text(root, rel), paragraph(version, words), rel)
        lines = texts[rel].count(_NEWLINE)
        if lines > MAX_LINES:
            major = version.split(".")[0]
            return (
                f"{rel} would be {lines} lines with {version}'s paragraph, and a module may have {MAX_LINES}: "
                f"split the range first. Begin a module {DIR}/history_{major}_<N>.py for a version N of that range "
                f"(its paragraph and the later ones move into it, as they are); `number` then writes {version}'s "
                "into the module that holds its range"
            )
    return None


def write(root: Path, version: str, words: str) -> str:
    """``version``'s paragraph into the module of its range, after the paragraphs that are there; a range with no
    module yet gets one. The module, relative to the tree."""
    rel = file_of(root, version)
    path = Path(root) / rel
    text = with_paragraph(_text(root, rel), paragraph(version, words), rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding=_UTF8, newline="\n")
    return rel

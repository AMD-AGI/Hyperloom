# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Python 3.10 is the lowest the package supports, and nothing of this tree may need a newer one.

Most machines that run these tests have a newer Python, where a module of the standard library that 3.10 lacks
imports without a word. This reads the tree's own sources instead of running them: each must parse as Python 3.10,
and none may take from the standard library what came after it, unless it says what it does on 3.10 (an import in
a ``try`` that catches the import's failure).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FLOOR = (3, 10)
#: What the standard library got after 3.10 and this tree has been seen to reach for: a module, or names of one.
NEWER: dict[str, frozenset[str] | None] = {
    "tomllib": None,  # the whole module, 3.11: `tomli` is the same parser under its earlier name
    "typing": frozenset(
        {"Self", "LiteralString", "Never", "Required", "NotRequired", "Unpack", "assert_never", "override"}
    ),
    "enum": frozenset({"StrEnum", "ReprEnum", "verify"}),
    "datetime": frozenset({"UTC"}),
    "itertools": frozenset({"batched"}),
    "asyncio": frozenset({"TaskGroup", "timeout", "Runner"}),
    "contextlib": frozenset({"chdir"}),
}
_IMPORT_FAILS = {"ImportError", "ModuleNotFoundError", "Exception"}


def _sources() -> list[Path]:
    """The tree's own code: the packages carried from Hyperloom 1.x are held to 3.10 by 1.x."""
    return [ROOT / "setup.py", *sorted((ROOT / "hyperloom").rglob("*.py")), *sorted((ROOT / "tests").rglob("*.py"))]


def _guarded(tree: ast.AST) -> set[int]:
    """The statements inside a ``try`` that catches an import's failure: what stands there says what 3.10 does."""
    inside: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        caught = {
            name.id
            for handler in node.handlers
            for name in ast.walk(handler.type or ast.Name(id="Exception"))
            if isinstance(name, ast.Name)
        }
        if caught & _IMPORT_FAILS:
            inside |= {id(inner) for statement in node.body for inner in ast.walk(statement)}
    return inside


def newer_than_the_floor(source: str, name: str = "<source>") -> list[str]:
    """What ``source`` takes that Python 3.10 does not have, one line a finding."""
    try:
        tree = ast.parse(source, filename=name, feature_version=FLOOR)
    except SyntaxError as error:
        return [f"{name}:{error.lineno}: no Python {FLOOR[0]}.{FLOOR[1]} syntax: {error.msg}"]
    guarded = _guarded(tree)
    found = []
    for node in ast.walk(tree):
        if id(node) in guarded:
            continue
        if isinstance(node, ast.Import):
            taken = [
                alias.name
                for alias in node.names
                if alias.name.split(".")[0] in NEWER and NEWER[alias.name.split(".")[0]] is None
            ]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] in NEWER:
            names = NEWER[(node.module or "").split(".")[0]]
            taken = [f"{node.module}.{alias.name}" for alias in node.names if names is None or alias.name in names]
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.attr in (NEWER.get(node.value.id) or ())
        ):
            taken = [f"{node.value.id}.{node.attr}"]
        else:
            continue
        found += [f"{name}:{node.lineno}: {what} came after Python {FLOOR[0]}.{FLOOR[1]}" for what in taken]
    return found


def test_the_tree_s_own_code_needs_no_python_above_the_floor():
    found = [
        line
        for path in _sources()
        for line in newer_than_the_floor(path.read_text(encoding="utf-8"), path.relative_to(ROOT).as_posix())
    ]
    assert found == [], "\n".join(found)


@pytest.mark.parametrize(
    ("source", "said"),
    [
        ("import tomllib\n", "x.py:1: tomllib came after Python 3.10"),
        ("import os\nfrom tomllib import loads\n", "x.py:2: tomllib.loads came after Python 3.10"),
        ("from typing import Any, Self\n", "x.py:1: typing.Self came after Python 3.10"),
        ("import datetime\nNOW = datetime.datetime.now(datetime.UTC)\n", "x.py:2: datetime.UTC came after Python 3.10"),
        ("from enum import StrEnum\n", "x.py:1: enum.StrEnum came after Python 3.10"),
        # Where a parser puts a syntax error differs from one Python to the next: the line is not held.
        ("try:\n    pass\nexcept* ValueError:\n    pass\n", ": no Python 3.10 syntax"),
        ("def first[T](items: list[T]) -> T:\n    return items[0]\n", ": no Python 3.10 syntax"),
    ],
)
def test_what_came_after_the_floor_is_named(source, said):
    (found,) = newer_than_the_floor(source, "x.py")
    assert found.startswith("x.py:") and said in found


@pytest.mark.parametrize(
    "source",
    [
        "try:\n    import tomllib\nexcept ModuleNotFoundError:\n    import tomli as tomllib\n",
        "try:\n    from typing import Self\nexcept ImportError:\n    Self = object\n",
        "from typing import Any\nimport enum\n\n\nclass Kind(enum.Enum):\n    A = 1\n",
        "match command:\n    case 'x':\n        pass\n",  # 3.10 has it
    ],
)
def test_what_says_what_it_does_on_the_floor_and_what_the_floor_has_pass(source):
    assert newer_than_the_floor(source, "x.py") == []

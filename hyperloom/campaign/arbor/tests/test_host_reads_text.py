# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a host reads from this tree as text, without importing Arbor.

A host that runs Arbor as a component decides, before it starts a run and before anything of Arbor's is installed,
whether a checkout is Arbor's and what it takes. It cannot import Arbor then, so it reads files. Hyperloom's adapter
does it this way (its ``is_arbor``, ``declared_keys``, ``_objective_forms`` and its check of the Python version; the
adapter in ``integrations/hyperloom`` is the same reader):

- **the files it knows a checkout by:** ``arbor/component.py``, ``arbor/__main__.py`` and ``docs/hosts.md``;
- **the component block's keys:** the tuple ``arbor/component.py`` assigns to ``BLOCK_KEYS`` at its top level, of
  which it takes the string literals alone. A key it does not read there is a key it holds this Arbor not to have,
  and it refuses to start a run whose block has one;
- **the keys of ``component.bench_read``:** a set written out in ``bench_read_errors``, a function at the top level
  of the same file;
- **the forms of an objective:** the tuple ``arbor/objective.py`` assigns to ``FORMS`` at its top level, read the
  same way;
- **the oldest Python:** ``PYTHON_MIN`` in ``arbor/version.py``, by a pattern over the file's text;
- **whether a credential can be lent by its digest:** ``arbor/secret_env.py`` is a file;
- **the map's tool:** it runs ``python3 -m arbor.directions`` in the checkout.

So a change that leaves every value as it was can still take a key away from such a host: a name in place of a
string in one of those tuples, the set moved out of its function, a file that becomes a package. Each test below
reads the file as that host does and holds the reading to the value Arbor itself has.

**When a test here fails, keep the text; do not loosen the test.** The reader is not in this tree's power to
change: hosts at every pin that exists read these files this way. Where each reading is made, in Hyperloom's tree
(``hyperloom/program/hyperloom/specialist/arbor_adapter.py``; the same functions are in this tree's
``integrations/hyperloom/arbor_hyperloom/adapter.py``):

| What | The host's reader | What it does when the reading is short |
| --- | --- | --- |
| the three files | ``is_arbor`` (``MARKERS``) | the checkout is not taken for Arbor's |
| ``BLOCK_KEYS`` | ``declared_keys`` | ``_pin_refusals`` refuses the start, for each key it writes and did not read |
| the set in ``bench_read_errors`` | ``declared_keys`` | the same, for a key of ``component.bench_read`` |
| ``FORMS`` | ``_objective_forms`` | ``_objective_refusals`` refuses a structured objective |
| ``PYTHON_MIN`` | the program ``_PYTHON_MIN`` | it takes 3.11, and refuses an older Python that Arbor runs on |
| ``arbor/secret_env.py`` | ``_lent_refusals`` | a launch that lends a credential is refused |
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from arbor import component, objective, version

ROOT = Path(__file__).resolve().parents[2]
COMPONENT, OBJECTIVE, VERSION = "arbor/component.py", "arbor/objective.py", "arbor/version.py"
#: The files a host knows an Arbor checkout by: every one is a file, not a folder.
MARKERS = (COMPONENT, "arbor/__main__.py", "docs/hosts.md")
#: The host's pattern for the oldest Python the checkout runs on.
PYTHON_MIN = re.compile(r"PYTHON_MIN[^=]*=\s*\((\d+),\s*(\d+)\)")


def _tree(path: str) -> ast.Module:
    return ast.parse((ROOT / path).read_text(encoding="utf-8"))


def _literal_strings(tree: ast.Module, name: str) -> list[str] | None:
    """The string literals of the tuple or list ``tree`` assigns to ``name`` at its top level, in order; ``None``
    when it assigns none that way. An element that is not a string literal is not read, as the host does not."""
    for node in tree.body:
        named = isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
        if named and isinstance(node.value, (ast.Tuple, ast.List)):
            return [e.value for e in node.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return None


def _spoiled(source: str, name: str) -> list[str] | None:
    return _literal_strings(ast.parse(source), name)


def test_the_files_a_host_knows_a_checkout_by_are_files():
    assert [marker for marker in MARKERS if not (ROOT / marker).is_file()] == []


def test_every_key_of_the_component_block_is_read_from_the_text():
    assert _literal_strings(_tree(COMPONENT), "BLOCK_KEYS") == list(component.BLOCK_KEYS)


def test_every_form_of_an_objective_is_read_from_the_text():
    assert _literal_strings(_tree(OBJECTIVE), "FORMS") == list(objective.FORMS)


def _strings(node: ast.Set) -> set[str]:
    return {e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}


def _bench_read_check() -> ast.FunctionDef:
    checks = [n for n in _tree(COMPONENT).body if isinstance(n, ast.FunctionDef) and n.name == "bench_read_errors"]
    assert len(checks) == 1, "bench_read_errors is one function at the top level of arbor/component.py"
    return checks[0]


def _bench_read_set(check: ast.FunctionDef) -> ast.Set:
    """The set of ``bench_read_errors`` that a host reads the keys of ``component.bench_read`` from: the one set in
    the function that holds ``file`` and ``keys``."""
    holding = [n for n in ast.walk(check) if isinstance(n, ast.Set) and {"file", "keys"} <= _strings(n)]
    assert len(holding) == 1, "one set in the function holds the keys, 'file' and 'keys' among them"
    return holding[0]


def test_the_keys_of_bench_read_are_a_set_written_out_in_their_check():
    check = _bench_read_check()
    held = _bench_read_set(check)
    # The host takes that set's string literals alone: a key written as a name is a key it does not read.
    assert len(_strings(held)) == len(held.elts)
    # And the set is what the function goes by, itself: the right side of ``set(raw) - {...}``, not a part of an
    # expression that adds keys to it.
    minus = [n for n in ast.walk(check) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub)]
    assert any(n.right is held for n in minus)


def test_the_set_a_host_reads_is_the_set_bench_read_goes_by():
    """By what the function does: the set is every key Arbor gives the block back with, a key outside it is named
    as unknown, and no key in it is."""
    read = _strings(_bench_read_set(_bench_read_check()))
    block, command = {"file": "report.json", "keys": {"metric": "a.b"}}, "run --out {out}"
    config = {"mode": "component", "component": {"host": "a-host", "bench_command": command, "bench_read": block}}
    assert read == set(component.bench_read(config))

    def unknown(extra: dict) -> list[str]:
        return [error for error in component.bench_read_errors({**block, **extra}, command) if "unknown key" in error]

    assert component.bench_read_errors(block, command) == []
    assert len(unknown({"not_a_key": 1})) == 1
    assert [key for key in sorted(read) if unknown({key: {}})] == []


def test_the_oldest_python_is_read_from_the_text():
    found = PYTHON_MIN.search((ROOT / VERSION).read_text(encoding="utf-8"))
    assert found is not None and tuple(int(group) for group in found.groups()) == tuple(version.PYTHON_MIN)


def test_the_other_files_a_host_asks_for_are_there():
    assert (ROOT / "arbor/secret_env.py").is_file()
    # ``python3 -m arbor.directions``: the module as a file, or a package that can be run.
    assert (ROOT / "arbor/directions.py").is_file() or (ROOT / "arbor/directions/__main__.py").is_file()


def test_the_reading_tells_a_name_from_a_string():
    """The reader of these tests is the host's: a name in the tuple, or a tuple that is not at the top level, is a
    key it does not read. Without this the tests above could pass on a reader that follows names."""
    assert _spoiled('HOST = "host"\nBLOCK_KEYS = (HOST, "deadline")\n', "BLOCK_KEYS") == ["deadline"]
    assert _spoiled('def keys():\n    BLOCK_KEYS = ("host",)\n    return BLOCK_KEYS\n', "BLOCK_KEYS") is None
    assert _spoiled('BLOCK_KEYS = tuple(["host"])\n', "BLOCK_KEYS") is None
    assert _spoiled('BLOCK_KEYS = ("host", "deadline")\n', "BLOCK_KEYS") == ["host", "deadline"]

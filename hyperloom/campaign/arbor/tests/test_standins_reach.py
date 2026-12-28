# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A test's stand-in can reach a reader. A test that replaces a name on a module changes that module's binding,
and only code that looks the name up in that module, at the call, sees the replacement. When a module is split, a
function moves to a part and reads its names in the part's own globals: a stand-in still set on the old module then
replaces nothing, and the test goes on passing while the real thing runs.

This reads the tree's text (``ast``; nothing of the tree is imported for it) and fails when a test replaces a name
on a module of ``arbor`` and nothing looks the name up there at a call:

- no function of the module's own file loads the name as a global (a nested scope that binds the same word does
  not hide the function's own load);
- no function of any file reads it through that module (``module.name``, ``getattr(module, "name")``, an import
  of the name from the module inside the function). A copy made at the import (``COPY = module.name`` at a file's
  top, a parameter's default) is not a reader: the stand-in comes after the import;
- and no function reads the name through a module the text does not name (``sys.modules[...]``, what
  ``importlib.import_module`` gives, a function of the file that returns it, a name assigned from one).

It also fails on a part of a package that declares ``global N`` for a name the package's entry binds too: the
entry's name does not follow the part's.

A stand-in's name is its text, or each word a ``for`` around it writes out (``for name in ("a", "b"):
monkeypatch.setattr(module, name, ...)``, and each place of a loop over pairs).

What it cannot see: a stand-in whose name is neither (those are counted, a file at a time, so they cannot grow
unseen), one set on a module held in a variable or made by a helper that is given the module, a name read
through ``globals()``, a module replaced as a whole, a module first imported after the stand-in is set, a part's
global that the entry takes with a star, and a stand-in that reaches one reader where the test means another. A
run that counts the real function's calls still finds those; this test does not replace it.
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import textwrap
from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "arbor"
OF_PACKAGE = PACKAGE + "."
TOPS = (PACKAGE, "evals", "integrations", "scripts")
SEP = "/"
ENTRY = SEP + "__init__.py"
REBIND = ("setattr", "delattr")
IMPORTERS = ("import_module", "__import__")
UNNAMED = "?"
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
FUNCTION, COMPREHENSION, CLASS, MODULE = "function", "comprehension", "class", "module"

#: The stand-ins of the suite whose name is neither a text nor a word a ``for`` around it writes out, by test
#: file: the reading cannot judge them. A new one fails the suite: name the stand-in by a text, loop over the
#: names written out, or count it here.
UNJUDGED = {
    "arbor/tests/test_iteration_exits.py": 1,
}


def _is_test(rel: str) -> bool:
    parts = rel.split(SEP)
    return "tests" in parts or parts[-1].startswith("test_") or parts[-1] == "conftest.py"


def _folder(rel: str) -> str:
    return rel.rsplit(SEP, 1)[0]


def _text(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _called_name(node: ast.Call) -> str:
    """The last name of what a call calls: ``setattr`` of ``monkeypatch.setattr(...)`` and of ``setattr(...)``."""
    return node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")


def _from(node: ast.ImportFrom, rel: str) -> str:
    """The module a ``from ... import`` names, a relative one resolved against the file it stands in."""
    base = node.module or ""
    if not node.level:
        return base
    parts = _folder(rel).split(SEP)
    parts = parts[: len(parts) - (node.level - 1)]
    return ".".join(parts + ([base] if base else []))


# ---- the scopes of a file: what runs at a call, and what a function looks up outside itself --------------------


@dataclasses.dataclass
class Scope:
    """One scope of a file: the names it loads and binds itself, those it declares global or nonlocal, every node
    evaluated in it, and the scopes nested in it."""

    kind: str
    bound: set[str] = dataclasses.field(default_factory=set)
    loaded: set[str] = dataclasses.field(default_factory=set)
    declared: set[str] = dataclasses.field(default_factory=set)
    nodes: list[ast.AST] = dataclasses.field(default_factory=list)
    inner: list[Scope] = dataclasses.field(default_factory=list)


def _open(kind: str, bound: Iterable[str], nodes: Iterable[ast.AST]) -> Scope:
    scope = Scope(kind, set(bound))
    stack = list(nodes)
    while stack:
        node = stack.pop()
        scope.nodes.append(node)
        stack.extend(_enter(scope, node))
    return scope


def _enter_function(scope: Scope, node: ast.AST) -> list[ast.AST]:
    """A function or a lambda: its parameters and body are its own scope; its decorators and defaults are
    evaluated where it is defined."""
    args = node.args
    names = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if a]
    scope.inner.append(_open(FUNCTION, names, node.body if isinstance(node.body, list) else [node.body]))
    if not isinstance(node, ast.Lambda):
        scope.bound.add(node.name)
    return [*getattr(node, "decorator_list", ()), *args.defaults, *(d for d in args.kw_defaults if d)]


def _enter_comprehension(scope: Scope, node: ast.AST) -> list[ast.AST]:
    """A comprehension: a scope of its own but for its first iterable, which is evaluated where it stands."""
    first, *rest = node.generators
    parts = [first.target, *first.ifs]
    for gen in rest:
        parts += [gen.target, gen.iter, *gen.ifs]
    parts += [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
    scope.inner.append(_open(COMPREHENSION, (), parts))
    return [first.iter]


def _enter(scope: Scope, node: ast.AST) -> list[ast.AST]:
    """Read one node into its scope; what comes back is still to be read in the same scope."""
    if isinstance(node, ast.Name):
        (scope.loaded if isinstance(node.ctx, ast.Load) else scope.bound).add(node.id)
        return []
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        scope.declared.update(node.names)
        return []
    if isinstance(node, (*FUNCTIONS, ast.Lambda)):
        return _enter_function(scope, node)
    if isinstance(node, COMPREHENSIONS):
        return _enter_comprehension(scope, node)
    if isinstance(node, ast.ClassDef):
        scope.bound.add(node.name)
        scope.inner.append(_open(CLASS, (), node.body))
        return [*node.decorator_list, *node.bases, *(k.value for k in node.keywords)]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        scope.bound.update((a.asname or a.name).split(".")[0] for a in node.names)
        return []
    if isinstance(node, ast.ExceptHandler) and node.name:
        scope.bound.add(node.name)
    return list(ast.iter_child_nodes(node))


def _free(scope: Scope) -> set[str]:
    """The names a scope looks up outside itself: its own, and those the scopes nested in it pass up."""
    passed = set().union(*(_free(inner) for inner in scope.inner))
    if scope.kind == CLASS:  # a class's own names are not seen from the functions inside it
        return (scope.loaded - scope.bound) | passed
    return ((scope.loaded | passed) - (scope.bound - scope.declared)) | scope.declared


def _called(scope: Scope) -> list[Scope]:
    """The outermost scopes below a file's top that run at a call and not at the import: its functions and
    lambdas, those of its classes among them."""
    out: list[Scope] = []
    for inner in scope.inner:
        if inner.kind == FUNCTION:
            out.append(inner)
        elif inner.kind == CLASS:
            out += _called(inner)
    return out


def _nodes(scope: Scope) -> Iterator[ast.AST]:
    yield from scope.nodes
    for inner in scope.inner:
        yield from _nodes(inner)


# ---- one tree's text -------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Reading:
    """One tree's text: the package's modules (dotted name to file), every file parsed, the names each file binds
    to modules of the package, and each file's scopes once asked for."""

    modules: dict[str, str]
    trees: dict[str, ast.AST]
    bound: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)
    scopes: dict[str, Scope] = dataclasses.field(default_factory=dict)

    def scope(self, rel: str) -> Scope:
        if rel not in self.scopes:
            self.scopes[rel] = _open(MODULE, (), self.trees[rel].body)
        return self.scopes[rel]

    def module_of(self, node: ast.AST, rel: str) -> str | None:
        """The module of the package an expression of ``rel`` names, or None."""
        if isinstance(node, ast.Name):
            return self.bound[rel].get(node.id)
        if isinstance(node, ast.Attribute):
            base = self.module_of(node.value, rel)
            if base and f"{base}.{node.attr}" in self.modules:
                return f"{base}.{node.attr}"
        return None

    def target(self, dotted: str) -> tuple[str, str] | None:
        """(module, name) of a dotted text such as ``arbor.x.name``; None for one that goes through an attribute."""
        parts = dotted.split(".")
        for n in range(len(parts) - 1, 0, -1):
            if ".".join(parts[:n]) in self.modules:
                return (".".join(parts[:n]), parts[n]) if len(parts) == n + 1 else None
        return None


def _bound(tree: ast.AST, rel: str, modules: dict[str, str]) -> dict[str, str]:
    """The names a file binds to modules of the package, wherever the import stands."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname and a.name in modules:
                    out[a.asname] = a.name
                elif not a.asname and (a.name == PACKAGE or a.name.startswith(OF_PACKAGE)):
                    out[PACKAGE] = PACKAGE
        elif isinstance(node, ast.ImportFrom):
            base = _from(node, rel)
            out.update({a.asname or a.name: f"{base}.{a.name}" for a in node.names if f"{base}.{a.name}" in modules})
    return out


def read(root: Path) -> Reading:
    files = sorted(
        p.relative_to(root).as_posix() for top in TOPS if (root / top).is_dir() for p in (root / top).rglob("*.py")
    )
    modules = {}
    for rel in files:
        if rel.startswith(PACKAGE + SEP) and not _is_test(rel):
            modules[(_folder(rel) if rel.endswith(ENTRY) else rel[:-3]).replace(SEP, ".")] = rel
    trees = {}
    for rel in files:
        try:
            trees[rel] = ast.parse((root / rel).read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue  # a fixture that is not Python on purpose: nothing to read
    reading = Reading(modules, trees)
    reading.bound = {rel: _bound(tree, rel, modules) for rel, tree in trees.items()}
    return reading


# ---- what the tests replace ------------------------------------------------------------------------------------


def _loop_names(loop: ast.AST) -> dict[str, list[str]]:
    """The names a ``for`` binds to texts it writes out: ``for name in ("a", "b")``, and each place of
    ``for name, value in (("a", 1), ("b", 2))``."""
    items = loop.iter.elts if isinstance(loop.iter, (ast.Tuple, ast.List)) else []
    if isinstance(loop.target, ast.Tuple):
        targets = loop.target.elts
        rows = [item.elts if isinstance(item, (ast.Tuple, ast.List)) else [] for item in items]
    else:
        targets, rows = [loop.target], [[item] for item in items]
    out = {}
    for place, target in enumerate(targets):
        texts = [_text(row[place]) if len(row) > place else None for row in rows]
        if isinstance(target, ast.Name) and texts and all(texts):
            out[target.id] = texts
    return out


def _with_loops(node: ast.AST, names: dict[str, list[str]]) -> Iterator[tuple[ast.AST, dict[str, list[str]]]]:
    """Every node from ``node`` down, each with the names the ``for`` loops around it write out."""
    yield node, names
    if isinstance(node, (ast.For, ast.AsyncFor)):
        names = {**names, **_loop_names(node)}
    for child in ast.iter_child_nodes(node):
        yield from _with_loops(child, names)


@dataclasses.dataclass
class _Place:
    """Where a node of a test file stands: its file, the tree's reading, and the names the loops around it write
    out. What it replaces comes back as (module, name) pairs; a name is None where nothing here can read it."""

    rel: str
    reading: Reading
    names: dict[str, list[str]]

    def by_text(self, arg: ast.AST) -> list[tuple[str, str | None]]:
        dotted = _text(arg) or ""
        found = self.reading.target(dotted) if dotted.startswith(OF_PACKAGE) else None
        return [found] if found else []

    def by_object(self, args: list[ast.expr]) -> list[tuple[str, str | None]]:
        """``(module, name, ...)``: the name's own text, or each text a loop around it writes out for it."""
        module = self.reading.module_of(args[0], self.rel)
        if not module or len(args) < 2:
            return []
        names = [_text(args[1])] if _text(args[1]) else self.names.get(getattr(args[1], "id", ""), [None])
        return [(module, name) for name in names]

    def by_call(self, node: ast.Call) -> list[tuple[str, str | None]]:
        """What a call rebinds: ``setattr`` and ``delattr`` (pytest's or the builtin), ``patch``, ``patch.object``."""
        how = _called_name(node)
        if not node.args:
            return []
        if how in REBIND:
            return self.by_text(node.args[0]) or self.by_object(node.args)
        if how == "patch":
            return self.by_text(node.args[0])
        if how == "object":
            return self.by_object(node.args)
        return []

    def replaced(self, node: ast.AST) -> list[tuple[str, str | None]]:
        if isinstance(node, ast.Call):
            return self.by_call(node)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        made = [(self.reading.module_of(t.value, self.rel), t.attr) for t in targets if isinstance(t, ast.Attribute)]
        return [(module, name) for module, name in made if module]


def _replacements(reading: Reading) -> Iterator[tuple[str, str, str | None]]:
    """(test file, module, name) for every place a test rebinds something on a module of the package."""
    for rel, tree in reading.trees.items():
        if not _is_test(rel):
            continue
        for node, names in _with_loops(tree, {}):
            if isinstance(node, (ast.Call, ast.Assign, ast.AugAssign)):
                for module, name in _Place(rel, reading, names).replaced(node):
                    yield rel, module, name


def standins(reading: Reading) -> dict[tuple[str, str], list[str]]:
    """Every (module, name) a test rebinds on a module of the package, with the test files that do. A name that is
    itself a module of the package is a module replaced as a whole, which is not judged here."""
    found: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for rel, module, name in _replacements(reading):
        if name and module in reading.modules and f"{module}.{name}" not in reading.modules:
            found[(module, name)].append(rel)
    return found


def unjudged(reading: Reading) -> dict[str, int]:
    """The stand-ins whose name is not a text, counted by test file: nothing here can say what they replace."""
    return dict(collections.Counter(rel for rel, _module, name in _replacements(reading) if name is None))


# ---- who reads a name, at a call -------------------------------------------------------------------------------


def own_loads(reading: Reading, rel: str) -> set[str]:
    """Every name some function of a file looks up in the file's globals."""
    return set().union(*(_free(fn) for fn in _called(reading.scope(rel))))


def _is_modules_table(node: ast.AST) -> bool:
    return getattr(node, "attr", getattr(node, "id", "")) == "modules"


def _gives_module(node: ast.AST, givers: set[str]) -> bool:
    """An expression that is a module the text does not name: what an importer gives, ``sys.modules[...]``, or a
    name assigned from either."""
    if isinstance(node, ast.Call):
        return _called_name(node) in givers
    if isinstance(node, ast.Subscript):
        return _is_modules_table(node.value)
    return isinstance(node, ast.Name) and node.id in givers


def _givers(tree: ast.AST) -> set[str]:
    """The names of a file that give such a module: the importers, the functions that return what one gives, and
    the names assigned from one. Two rounds, so a function that returns a name assigned from an importer counts."""
    givers = set(IMPORTERS)
    for _round in range(2):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and _gives_module(node.value, givers):
                givers.update(t.id for t in node.targets if isinstance(t, ast.Name))
            elif isinstance(node, FUNCTIONS):
                returns = [sub.value for sub in ast.walk(node) if isinstance(sub, ast.Return) and sub.value]
                if any(_gives_module(value, givers) for value in returns):
                    givers.add(node.name)
    return givers


@dataclasses.dataclass
class _File:
    """One file being read for its readers: its path, the tree's reading, and its givers of unnamed modules."""

    rel: str
    reading: Reading
    givers: set[str]

    def module(self, node: ast.AST) -> str:
        """The module an expression is: its dotted name, ``UNNAMED`` for one the text does not name, or nothing."""
        named = self.reading.module_of(node, self.rel)
        return named or (UNNAMED if _gives_module(node, self.givers) else "")

    def read_at(self, node: ast.AST) -> list[tuple[str, str]]:
        """What one node reads through a module: an attribute of it, ``getattr`` on it, or an import of names
        from it (the node is one that runs at a call)."""
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            return [(self.module(node.value), node.attr)]
        if isinstance(node, ast.Call) and _called_name(node) == "getattr" and len(node.args) > 1:
            return [(self.module(node.args[0]), _text(node.args[1]) or "")]
        if isinstance(node, ast.ImportFrom):
            return [(_from(node, self.rel), a.name) for a in node.names]
        return []


def reads_through(reading: Reading) -> set[tuple[str, str]]:
    """Every (module, name) some function of a file that is not a test reads through the module; the module is
    ``UNNAMED`` where the text does not name it."""
    out: set[tuple[str, str]] = set()
    for rel, tree in reading.trees.items():
        if _is_test(rel):
            continue
        file = _File(rel, reading, _givers(tree))
        for fn in _called(reading.scope(rel)):
            for node in _nodes(fn):
                out.update(file.read_at(node))
    return out


def unreached(reading: Reading) -> list[str]:
    """The stand-ins that can reach no reader, a line each."""
    through = reads_through(reading)
    loads: dict[str, set[str]] = {}
    out = []
    for (module, name), tests in sorted(standins(reading).items()):
        own = reading.modules[module]
        if own not in loads:
            loads[own] = own_loads(reading, own)
        if name not in loads[own] and not {(module, name), (UNNAMED, name)} & through:
            out.append(
                f"{module}.{name}: replaced in {sorted(set(tests))}; no function of {own} loads it and no "
                f"function reads it through the module"
            )
    return out


# ---- a part's global the entry binds too -----------------------------------------------------------------------


def _held_by(entry: ast.Module) -> set[str]:
    """The names a package's entry binds at its top level."""
    held: set[str] = set()
    for node in entry.body:
        if isinstance(node, (*FUNCTIONS, ast.ClassDef)):
            held.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            held.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            held.update(n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name))
    return held


def parts_globals(reading: Reading) -> list[str]:
    """A part of a package that declares ``global N`` for a name the package's entry binds at its top level."""
    out = []
    for rel in sorted(reading.modules.values()):
        if not rel.endswith(ENTRY) or rel not in reading.trees:
            continue
        held = _held_by(reading.trees[rel])
        for part, tree in reading.trees.items():
            if part == rel or _is_test(part) or _folder(part) != _folder(rel):
                continue
            declared = {name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names}
            out += [f"{part}: `global {name}`, and {rel} binds {name} too" for name in sorted(declared & held)]
    return out


# ---- the tree as it stands -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tree() -> Reading:
    return read(ROOT)


def test_the_reading_finds_the_suite_s_stand_ins(tree):
    assert standins(tree), "the reading found no stand-in in the suite at all: it reads nothing, so it holds nothing"


def test_every_stand_in_of_the_suite_can_reach_a_reader(tree):
    lost = unreached(tree)
    assert not lost, (
        "a test replaces a name where nothing looks it up, so the real thing runs. Set the stand-in "
        "on the module whose function reads the name:\n  " + "\n  ".join(lost)
    )


def test_the_stand_ins_nothing_here_can_judge_do_not_grow(tree):
    more = {rel: n for rel, n in unjudged(tree).items() if n > UNJUDGED.get(rel, 0)}
    assert not more, (
        "a test replaces a name on a module by something that is not a text, so nothing here can say "
        f"whether it reaches a reader. Name it by a text, or count it in UNJUDGED: {more}"
    )


def test_no_part_declares_a_global_its_entry_binds_too(tree):
    apart = parts_globals(tree)
    assert not apart, (
        "a part rebinds its own global, and the entry's name of the same spelling does not follow "
        "it. Read the name through the part, or keep it in one module:\n  " + "\n  ".join(apart)
    )


# ---- the reading itself, on made trees -------------------------------------------------------------------------

PART = """
    def helper():
        return 1

    def run():
        return helper()
"""
GIVES_BACK = "from .part import helper, run\n"
A_TEST = """
    from arbor import x

    def test_it(monkeypatch):
        {line}
        assert x.run() == 2
"""
SETATTR = "monkeypatch.setattr(x, 'helper', lambda: 2)"
X_ENTRY = "arbor/x/__init__.py"
X_PART = "arbor/x/part.py"
X_TEST = "arbor/tests/test_x.py"
ELSEWHERE = "arbor/z.py"


def _made(root: Path, files: dict[str, str]) -> Reading:
    for rel, text in {"arbor/__init__.py": "", **files}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
    return read(root)


def _split(root: Path, line: str = SETATTR, more: dict[str, str] | None = None) -> Reading:
    """A package ``arbor.x`` whose entry gives back two names of its part, and a test that replaces one of them on
    the entry; ``more`` adds or replaces files, by path."""
    return _made(root, {X_ENTRY: GIVES_BACK, X_PART: PART, X_TEST: A_TEST.format(line=line), **(more or {})})


def _told(reading: Reading) -> list[str]:
    return [line.split(":")[0] for line in unreached(reading)]


def test_a_name_the_entry_only_gives_back_is_told(tmp_path):
    lost = unreached(_split(tmp_path))
    assert len(lost) == 1 and lost[0].startswith("arbor.x.helper: replaced in ['arbor/tests/test_x.py']")


@pytest.mark.parametrize(
    "line",
    [
        SETATTR,
        "monkeypatch.setattr('arbor.x.helper', lambda: 2)",
        "monkeypatch.delattr(x, 'helper')",
        "setattr(x, 'helper', lambda: 2)",
        "mock.patch('arbor.x.helper', lambda: 2).start()",
        "mock.patch.object(x, 'helper', lambda: 2).start()",
        "x.helper = lambda: 2",
        "for name in ('helper',): monkeypatch.setattr(x, name, lambda: 2)",
        "for name, value in (('helper', 2),): monkeypatch.setattr(x, name, lambda: value)",
    ],
)
def test_each_way_a_test_replaces_a_name_is_read(tmp_path, line):
    assert list(standins(_split(tmp_path, line))) == [("arbor.x", "helper")]


def test_an_imported_name_whose_readers_all_moved_is_told(tmp_path):
    reading = _split(
        tmp_path,
        "monkeypatch.setattr(x, 'now', lambda: 0)",
        {
            "arbor/clock.py": "def now():\n    return 1\n",
            X_ENTRY: "from arbor.clock import now\nfrom .part import run\n",
            X_PART: "from arbor.clock import now\n\ndef run():\n    return now()\n",
        },
    )
    assert _told(reading) == ["arbor.x.now"]


@pytest.mark.parametrize(
    "more",
    [
        {X_ENTRY: GIVES_BACK + "\nCOPY = helper\n"},
        {ELSEWHERE: "from arbor import x\n\nCOPY = x.helper\n\ndef go():\n    return COPY()\n"},
        {ELSEWHERE: "from arbor import x\n\ndef go(call=x.helper):\n    return call()\n"},
        {ELSEWHERE: "from arbor import x\n\nclass Lane:\n    call = staticmethod(x.helper)\n"},
        {X_ENTRY: GIVES_BACK + "\ndef both(helper):\n    return helper()\n"},
    ],
    ids=[
        "the entry's own copy at its import",
        "another file's copy at its import",
        "a parameter's default",
        "a class's own line",
        "a function whose parameter has the word",
    ],
)
def test_a_copy_made_at_the_import_is_no_reader(tmp_path, more):
    assert _told(_split(tmp_path, more=more)) == ["arbor.x.helper"]


IN_THE_ENTRY = GIVES_BACK + "\ndef both():\n    return {body}\n"


@pytest.mark.parametrize(
    "more",
    [
        {X_ENTRY: IN_THE_ENTRY.format(body="helper()")},
        {X_ENTRY: IN_THE_ENTRY.format(body="[helper for helper in (1, 2)], helper()")},
        {X_ENTRY: IN_THE_ENTRY.format(body="(lambda helper: helper), helper()")},
        {X_ENTRY: GIVES_BACK + "\nclass Lane:\n    def go(self):\n        return helper()\n"},
        {ELSEWHERE: "from arbor import x\n\ndef go():\n    return x.helper()\n"},
        {ELSEWHERE: "import arbor.x\n\ndef go():\n    return arbor.x.helper()\n"},
        {ELSEWHERE: "from arbor import x\n\ndef go():\n    return getattr(x, 'helper')()\n"},
        {ELSEWHERE: "def go():\n    from arbor.x import helper\n    return helper()\n"},
        {X_PART: "def helper():\n    return 1\n\ndef run():\n    from . import helper as h\n    return h()\n"},
        {"scripts/tool.py": "from arbor import x as lane\n\ndef go():\n    return lane.helper()\n"},
        {ELSEWHERE: "import sys\n\ndef go():\n    return sys.modules['arbor.x'].helper()\n"},
        {ELSEWHERE: "import importlib\n\ndef go():\n    return importlib.import_module('arbor.x').helper()\n"},
        {
            ELSEWHERE: "import importlib\n\ndef _lane():\n    return importlib.import_module('arbor.x')\n\n"
            "def go():\n    return _lane().helper()\n"
        },
        {
            ELSEWHERE: "import importlib\n\ndef go():\n    lane = importlib.import_module('arbor.x')\n"
            "    return lane.helper()\n"
        },
    ],
    ids=[
        "the entry's own function",
        "beside a comprehension's word",
        "beside a lambda's parameter",
        "a method of the entry's class",
        "through the module",
        "through the dotted module",
        "getattr on the module",
        "an import inside a function",
        "a relative import inside the part's function",
        "a script outside arbor",
        "through sys.modules",
        "through what the importer gives",
        "through a function that returns the module",
        "through a name assigned from the importer",
    ],
)
def test_a_stand_in_with_a_reader_is_not_told(tmp_path, more):
    assert unreached(_split(tmp_path, more=more)) == []


def test_a_name_replaced_on_a_test_s_own_helper_is_not_judged(tmp_path):
    knobs = "import arbor.tests.knobs as knobs\n\ndef test_it(monkeypatch):\n"
    reading = _split(
        tmp_path,
        more={
            "arbor/tests/knobs.py": "FLAG = False\n",
            X_TEST: knobs + "    monkeypatch.setattr(knobs, 'FLAG', True)\n",
        },
    )
    assert standins(reading) == {} and unreached(reading) == [] and unjudged(reading) == {}


def test_a_module_replaced_as_a_whole_is_not_judged(tmp_path):
    whole = "import arbor\n\ndef test_it(monkeypatch):\n    monkeypatch.setattr(arbor, 'x', object())\n"
    assert standins(_split(tmp_path, more={X_TEST: whole})) == {}


@pytest.mark.parametrize(
    "line",
    [
        "monkeypatch.setattr(x, 'hel' + 'per', lambda: 2)",
        "for name in sorted(vars(x)): monkeypatch.setattr(x, name, lambda: 2)",
        "for name in ('helper', 2): monkeypatch.setattr(x, name, lambda: 2)",
    ],
    ids=["a built text", "a loop over what is not written out", "a loop over more than texts"],
)
def test_a_stand_in_whose_name_cannot_be_read_is_counted(tmp_path, line):
    reading = _split(tmp_path, line)
    assert standins(reading) == {} and unjudged(reading) == {X_TEST: 1}


def test_each_word_of_a_loop_is_a_stand_in_of_its_own(tmp_path):
    reading = _split(tmp_path, "for name in ('helper', 'run'): monkeypatch.setattr(x, name, lambda: 2)")
    assert sorted(standins(reading)) == [("arbor.x", "helper"), ("arbor.x", "run")] and unjudged(reading) == {}
    assert _told(reading) == ["arbor.x.helper", "arbor.x.run"]


STATE_PART = """
    STATE = None

    def set_state(value):
        global STATE
        STATE = value
"""


def test_a_part_s_global_the_entry_binds_too_is_told(tmp_path):
    reading = _made(tmp_path, {X_ENTRY: "from .part import STATE, set_state\n", X_PART: STATE_PART})
    assert parts_globals(reading) == [f"{X_PART}: `global STATE`, and {X_ENTRY} binds STATE too"]


def test_a_part_s_global_of_its_own_is_not_told(tmp_path):
    reading = _made(tmp_path, {X_ENTRY: "from .part import set_state\n", X_PART: STATE_PART})
    assert parts_globals(reading) == []

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whole-tree guard that every LLM call reaches the gateway attributed."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

from hyperloom_common.checkout import import_roots

#: The components a call may name, so a typo'd ``component=`` is caught instead of fragmenting the per-component
#: rollup of the gateway's spend.
_COMPONENTS = frozenset(
    {
        "specialist",
        "forge",
        "breakdown",
        # Framework-side reasoning (agent ranker, audit refinement, KB synthesis) and the quantization agent.
        "framework",
        "quantization",
    }
)

#: Entry points that only tag a call when the caller names a component, so an
#: untagged call site is spend the gateway cannot attribute to anything.
#: ``inject_env`` tags a child process rather than one call, but it names a
#: component the same way and a mislabelled one costs more: it stands for every
#: call the child goes on to make.
_TAGGED_ENTRY_POINTS = frozenset(
    {
        "achat_completion",
        "aanthropic_completion",
        "aanthropic_messages",
        "anthropic_completion",
        "anthropic_messages",
        "chat_completion",
        "claude_sdk_env_options",
        "inject_env",
    }
)

#: Every first-party package, not just ``hyperloom``: the forge loop spends from
#: ``kernelforge``, so scoping the scan to one package would exempt the tree
#: where a rewrite campaign's whole bill is produced. A checkout may keep the packages in more than one folder, so
#: the scan reads every folder they are imported from.
_SRC_ROOTS = import_roots(Path(__file__).resolve().parents[2])
#: The packages the scan must reach, named here and not taken from the code that finds their folders.
_PACKAGES = ("hyperloom", "hyperloom_common", "hyperloom_kb", "inference_suite", "kernelforge")


def _iter_production_trees() -> Iterator[tuple[Path, ast.AST]]:
    """Yield the parsed tree of every production file under the source roots."""
    for root in _SRC_ROOTS:
        for path in sorted(root.rglob("*.py")):
            relative = path.relative_to(root)
            if any(part in {"tests", "test"} for part in relative.parts):
                continue
            try:
                yield relative, ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):  # pragma: no cover - not our files to fix
                continue


def test_the_scan_reaches_every_first_party_package() -> None:
    """A scan that reads only some of the folders the packages are in passes on the packages it still sees."""
    missing = [name for name in _PACKAGES if not any((root / name / "__init__.py").is_file() for root in _SRC_ROOTS)]
    assert missing == [], f"the scan of {[str(root) for root in _SRC_ROOTS]} does not reach {missing}"


def _imported_under(tree: ast.AST) -> dict[str, str]:
    """Map each aliased import back to the name it was imported under."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for entry in node.names:
                if entry.asname:
                    aliases[entry.asname] = entry.name.rsplit(".", 1)[-1]
    return aliases


def _iter_tagged_calls() -> Iterator[tuple[Path, ast.Call, str]]:
    """Yield every production call to a tagged entry point."""
    for relative, tree in _iter_production_trees():
        aliases = _imported_under(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            canonical = aliases.get(name, name)
            if canonical in _TAGGED_ENTRY_POINTS:
                yield relative, node, canonical


def _scan_call_sites(field: str) -> tuple[int, list[str]]:
    """Find production calls to a tagged entry point that omit ``field``."""
    seen = 0
    offenders: list[str] = []
    for relative, node, name in _iter_tagged_calls():
        seen += 1
        if not any(keyword.arg == field for keyword in node.keywords):
            offenders.append(f"{relative}:{node.lineno}: {name}(...) has no {field}=")
    return seen, offenders


@pytest.mark.parametrize("field", ["component", "operation"])
def test_every_llm_entry_point_call_names_its_attribution(field: str) -> None:
    """Every production LLM call must say who is spending, and on what."""
    seen, offenders = _scan_call_sites(field)
    assert not offenders, f"LLM call sites with no {field}:\n" + "\n".join(offenders)
    # Guard the guard: a rename that emptied _TAGGED_ENTRY_POINTS would otherwise turn this into a test that always
    # passes.
    assert seen >= 9, f"only {seen} LLM call sites found; the scan is no longer finding them"


def test_component_labels_come_from_the_closed_vocabulary() -> None:
    """A misspelled component is worse than a missing one."""
    offenders: list[str] = []
    for relative, node, name in _iter_tagged_calls():
        for keyword in node.keywords:
            if keyword.arg != "component" or not isinstance(keyword.value, ast.Constant):
                continue
            if keyword.value.value not in _COMPONENTS:
                offenders.append(f"{relative}:{node.lineno}: {name}(component={keyword.value.value!r})")
    # The call-site floor of the test above guards that the scan still finds the calls.
    assert not offenders, "LLM call sites naming an unknown component:\n" + "\n".join(offenders)

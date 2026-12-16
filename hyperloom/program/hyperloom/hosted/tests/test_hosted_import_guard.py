# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Who may import hosted code: nothing on main reaches a hosted implementation or e2b except their own owners."""

from __future__ import annotations

import ast
from pathlib import Path

from hyperloom_common.checkout import import_roots

#: The folders the packages are imported from: one, or several where a checkout keeps the packages apart.
_ROOTS = import_roots(Path(__file__).resolve().parents[2])
#: The packages the scan must reach, named here and not taken from the code that finds their folders.
_PACKAGES = ("hyperloom", "hyperloom_common", "hyperloom_kb", "inference_suite", "kernelforge")

# Hosted implementations, and the session packages that own their use: nothing else may reach them.
_HOSTED = (
    "hyperloom.hosted",
    "hyperloom.sandbox",
    "hyperloom.measure.hosted",
    "hyperloom.measure.hosted_copy",
    "hyperloom.measure.hosted_log",
    "hyperloom.measure.hosted_logs",
    "hyperloom.measure.jit.publish",
    "hyperloom.measure.jit.serve",
    "hyperloom.measure.sandboxes",
    "hyperloom.measure.local",
    "hyperloom.measure.local_outcome",
    "hyperloom.measure.local_templates",
    "hyperloom.measure.runner",
    "hyperloom.cli.operator_options",
    "hyperloom.cli.options",
    "hyperloom.cli.pin_options",
    "hyperloom.cli.power_options",
    "hyperloom.cli.run_defaults",
    "hyperloom.cli.session",
    "hyperloom.enablement",
    "hyperloom.inspector",
    "hyperloom.repo",
    "hyperloom.scheduling",
    "hyperloom.session",
    "hyperloom.specialist",
    "hyperloom.toolbox",
)
_E2B_OWNER = "hyperloom/sandbox/e2b.py"


def _imports(tree: ast.AST) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module))
            found += [(node.lineno, f"{node.module}.{alias.name}") for alias in node.names]
    return found


def _under(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == p or module.startswith(p + ".") for p in prefixes)


def _hosted_import_violations(rel: str, source: str) -> list[str]:
    bad = []
    for line, module in _imports(ast.parse(source)):
        if _under(module, _HOSTED) and not _under(rel.removesuffix(".py").replace("/", "."), _HOSTED):
            bad.append(f"{rel}:{line}: imports hosted implementation {module}")
        if module.split(".")[0] == "e2b" and rel != _E2B_OWNER:
            bad.append(f"{rel}:{line}: imports e2b outside {_E2B_OWNER}")
    return bad


def _main_modules() -> list[tuple[Path, Path]]:
    """Each module of the packages: its path below the folder it is imported from, and its file."""
    found = ((p.relative_to(root), p) for root in _ROOTS for p in root.rglob("*.py"))
    return [(rel, p) for rel, p in found if "tests" not in rel.parts and ".venv" not in p.parts]


def test_the_scan_reaches_every_first_party_package() -> None:
    """A scan that reads only some of the folders the packages are in passes on the packages it still sees."""
    missing = [name for name in _PACKAGES if not any((root / name / "__init__.py").is_file() for root in _ROOTS)]
    assert missing == [], f"the scan of {[str(root) for root in _ROOTS]} does not reach {missing}"


def test_no_module_imports_a_hosted_implementation_outside_its_owners() -> None:
    problems = [m for rel, p in _main_modules() for m in _hosted_import_violations(str(rel), p.read_text())]
    assert problems == []


def test_the_guard_names_the_hosted_module_imported_even_inside_a_function() -> None:
    bad = _hosted_import_violations("hyperloom/rounds/x.py", "def f():\n    import hyperloom.measure.hosted\n")
    assert bad == ["hyperloom/rounds/x.py:2: imports hosted implementation hyperloom.measure.hosted"]


def test_the_guard_lets_the_owners_import_hosted_code() -> None:
    assert _hosted_import_violations("hyperloom/hosted/entry.py", "import hyperloom.sandbox.e2b") == []
    assert (
        _hosted_import_violations(
            "hyperloom/measure/runner/native/session_builds.py", "import hyperloom.measure.runner"
        )
        == []
    )


def test_only_the_e2b_module_may_import_e2b() -> None:
    assert _hosted_import_violations("hyperloom/sandbox/e2b.py", "import e2b") == []
    assert _hosted_import_violations("hyperloom/sandbox/local.py", "import e2b") == [
        "hyperloom/sandbox/local.py:1: imports e2b outside hyperloom/sandbox/e2b.py"
    ]

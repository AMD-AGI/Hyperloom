# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Packaging-lint guard for ``pyproject.toml``."""

from __future__ import annotations

import ast
import importlib.util
import shutil
import subprocess
from collections.abc import Callable
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from hyperloom_common.checkout import checkout_root, package_dir, package_roots

# Directory names whose contents never ship.
_TEST_DIR_NAMES = frozenset({"tests", "test", "testing"})

# Files in a folder of ``_asset_roots`` that intentionally stay out of the wheel, each by its path below that folder.
_UNPACKAGED_ASSETS = (
    # Developer-only tooling, meaningless in an installed package.
    "**/.gitignore",
    # The gemm-tune subpackage's own docs describe the source tree (how to run the tuner from a checkout), not the
    # installed package.
    "kernelforge/workflows/gemm_tune/*.md",
    # The page of such a folder itself (hyperloom/libs/README.md): it says what the folder holds and is in
    # no package. The pattern matches a path of one part only, so no file inside a package is exempt by it.
    "README.md",
)

# package-data globs over a gitignored build output, which match nothing in a checkout until the build runs.
_BUILD_OUTPUT_GLOBS = frozenset(
    {
        # The Inspector UI (build_backend/hyperloom_build.py); scripts/check_wheel_contents.py checks the wheel has it.
        ("hyperloom.inspector", "static/modern/**/*"),
        # ruppell, copied by the same backend.
        ("hyperloom.measure", "_ruppell/**/*"),
    }
)

try:  # tomllib is stdlib from 3.11; the ``ci`` extra pins tomli for 3.10.
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised only on py3.10
    import tomli as tomllib  # type: ignore[no-redef]


#: The checkout the packages are imported from; ``None`` when they are installed from a wheel.
_REPO_ROOT = checkout_root()

pytestmark = pytest.mark.skipif(
    _REPO_ROOT is None,
    reason="packaging lint needs the source checkout (pyproject.toml and the packages it builds)",
)


def _pyproject() -> dict:
    assert _REPO_ROOT is not None
    return tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _roots() -> tuple[Path, ...]:
    """The folders this checkout holds its packages in, each relative to the checkout's root."""
    assert _REPO_ROOT is not None
    return tuple(root.relative_to(_REPO_ROOT) for root in package_roots(_REPO_ROOT))


def _asset_roots() -> tuple[Path, ...]:
    """The folders whose files a declaration must ship: :func:`_roots`, and the packaged skills' folder, which is in no
    package."""
    return (*_roots(), Path("hyperloom/skills"))


def _in_packages(dotted: str) -> Path | None:
    """Where this checkout has the dotted name ``dotted``: a package's folder, or a module's file less its suffix.
    ``None`` when the checkout holds no package of the name's first part."""
    assert _REPO_ROOT is not None
    top, *rest = dotted.split(".")
    package = package_dir(_REPO_ROOT, top)
    return None if package is None else package.joinpath(*rest)


def test_package_data_globs_all_match_at_least_one_file():
    cfg = _pyproject()["tool"]["setuptools"]["package-data"]
    dead: list[str] = []
    for package, patterns in cfg.items():
        folder = _in_packages(package)
        if folder is None or not folder.is_dir():
            dead.append(f"{package}: this checkout has no package directory for it ({folder})")
            continue
        for pattern in patterns:
            if (package, pattern) not in _BUILD_OUTPUT_GLOBS and not list(folder.glob(pattern)):
                dead.append(f"{package}: '{pattern}' matches no file")
    assert not dead, "dead package-data declarations (setuptools ignores these silently): " + "; ".join(dead)


def test_data_files_sources_exist():
    assert _REPO_ROOT is not None
    cfg = _pyproject()["tool"]["setuptools"]["data-files"]
    missing = [
        f"{dest} <- {source}"
        for dest, sources in cfg.items()
        for source in sources
        if not (_REPO_ROOT / source).exists()
    ]
    assert not missing, f"data-files entries point at missing sources: {missing}"


def test_no_requirement_names_the_package_hyperloom_kb() -> None:
    """The tree holds no ``hyperloom_kb``: a requirement of ``pyproject.toml`` left behind for it is told here."""
    project = _pyproject()["project"]
    assert not any(requirement.startswith("hyperloom-kb") for requirement in project["dependencies"])
    for name, requirements in project["optional-dependencies"].items():
        assert not any(requirement.startswith("hyperloom-kb") for requirement in requirements), name


def _module_path(dotted: str) -> Path | None:
    base = _in_packages(dotted)
    if base is None:
        return None
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _defines_top_level(path: Path, name: str) -> bool:
    """True when ``name`` is defined or re-exported at module top level."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return True
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return True
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
            (alias.asname or alias.name.split(".")[0]) == name for alias in node.names
        ):
            return True
    return False


def test_console_script_targets_resolve():
    broken: list[str] = []
    for script, target in _pyproject()["project"]["scripts"].items():
        module, _, attribute = target.partition(":")
        path = _module_path(module)
        if path is None:
            broken.append(f"{script}: module '{module}' not found in this checkout's packages")
        elif not _defines_top_level(path, attribute):
            broken.append(f"{script}: '{module}' does not define '{attribute}'")
    assert not broken, f"[project.scripts] entry points do not resolve: {broken}"


def _discovered_packages() -> list[str]:
    """Dotted names setuptools would discover (packages.find defaults to namespaces=true)."""
    assert _REPO_ROOT is not None
    names: list[str] = []
    for root in _roots():
        for path in sorted((_REPO_ROOT / root).rglob("*")):
            if not path.is_dir() or "__pycache__" in path.parts:
                continue
            if any(child.suffix == ".py" for child in path.iterdir() if child.is_file()):
                names.append(str(path.relative_to(_REPO_ROOT / root)).replace("/", "."))
    return names


def test_test_packages_are_excluded_from_distribution():
    find = _pyproject()["tool"]["setuptools"]["packages"]["find"]
    excludes = find.get("exclude", [])
    leaked = [
        name
        for name in _discovered_packages()
        if _TEST_DIR_NAMES.intersection(name.split(".")) and not any(fnmatchcase(name, pattern) for pattern in excludes)
    ]
    assert not leaked, (
        "test packages would ship in the wheel (their fixture data is not package-data, "
        f"so a shipped copy cannot run): {leaked}"
    )


def _shipped_by_glob() -> Callable[[Path, str], bool]:
    """``scripts/check_wheel_contents.py``'s rule for what a package-data glob ships (setuptools skips a hidden name
    the pattern does not name), loaded from that script so the two checks cannot drift apart."""
    assert _REPO_ROOT is not None
    path = _REPO_ROOT / "scripts" / "check_wheel_contents.py"
    spec = importlib.util.spec_from_file_location("check_wheel_contents", path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.shipped_by_glob


def _declared_asset_paths() -> set[str]:
    """Every non-Python file some declaration ships, by its path below the folder of :func:`_asset_roots` it is in."""
    assert _REPO_ROOT is not None
    cfg = _pyproject()["tool"]["setuptools"]
    ships = _shipped_by_glob()
    declared: set[str] = set()
    for package, patterns in cfg["package-data"].items():
        folder = _in_packages(package)
        if folder is None:  # reported by the test of the package-data globs
            continue
        below = Path(*package.split("."))
        for pattern in patterns:
            declared.update(
                str(below / match.relative_to(folder))
                for match in folder.glob(pattern)
                if ships(match.relative_to(folder), pattern)
            )
    # data-files sources are repo-relative; only the ones in a folder of _asset_roots matter here.
    for sources in cfg["data-files"].values():
        for source in sources:
            declared.update(
                str(Path(source).relative_to(root)) for root in _asset_roots() if Path(source).is_relative_to(root)
            )
    return declared


def _tracked_package_assets() -> list[str]:
    """Git-tracked non-Python files in the folders of :func:`_asset_roots`, excluding test trees: each by its path
    below its folder."""
    assert _REPO_ROOT is not None
    roots = _asset_roots()
    if shutil.which("git") is None:
        pytest.skip("git is not installed: the tracked assets cannot be listed")
    if not (_REPO_ROOT / ".git").exists():
        pytest.skip(f"{_REPO_ROOT} is not a git repository: the tracked assets cannot be listed")
    # In a repository, with git, the listing is owed: a failure of it is one, and no reason to skip.
    result = subprocess.run(
        ["git", "ls-files", *(root.as_posix() for root in roots)], cwd=_REPO_ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, f"git could not list the tracked files: {result.stderr.strip()}"
    listing = result.stdout.split()
    assets = []
    for entry in listing:
        relative = next(Path(entry).relative_to(root) for root in roots if Path(entry).is_relative_to(root))
        if relative.suffix == ".py" or _TEST_DIR_NAMES.intersection(relative.parts):
            continue
        assets.append(str(relative))
    return assets


def test_no_undeclared_assets_under_src():
    """A new asset must be declared or justified, never silently unshipped."""
    declared = _declared_asset_paths()
    orphans = [
        asset
        for asset in _tracked_package_assets()
        if asset not in declared and not any(fnmatchcase(asset, pattern) for pattern in _UNPACKAGED_ASSETS)
    ]
    assert not orphans, (
        "assets in the folders of packages or of the skills that no package-data or data-files entry ships; declare them "
        f"or add a justified entry to _UNPACKAGED_ASSETS: {orphans}"
    )


def test_ruff_per_file_ignores_paths_exist():
    assert _REPO_ROOT is not None
    cfg = _pyproject()["tool"]["ruff"]["lint"]["per-file-ignores"]
    dead = [pattern for pattern in cfg if not list(_REPO_ROOT.glob(pattern))]
    assert not dead, f"ruff per-file-ignores patterns match nothing: {dead}"


def test_license_uses_pep639_expression():
    project = _pyproject()["project"]
    assert isinstance(project.get("license"), str), (
        "project.license must be a PEP 639 SPDX string; the TOML-table form is "
        "deprecated by setuptools and becomes a hard error on 2027-Feb-18"
    )
    assert project.get("license-files"), "project.license-files must list the license file(s)"

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Assert a built wheel's contents against ``pyproject.toml``.

Complements ``test_packaging_lint.py``: that module lints the declarations
against the source tree, this one opens the real artifact. Checks are derived
from ``pyproject.toml`` rather than hardcoded, so the list cannot rot. One is
of what no declaration names: the copied folders, which are held to the files
the checkout tracks.

Usage: python scripts/check_wheel_contents.py dist/*.whl
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import zipfile
from fnmatch import fnmatchcase
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - py3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ENCODING = "utf-8"


def _excluded_package_patterns(cfg: dict) -> list[str]:
    """The packages.find exclude patterns that keep a tree out of the wheel.

    Patterns naming a shipped package-data *subtree* are dropped. KernelForge's
    example and local-wiki trees contain .py reference files that must not
    become importable modules, but those files still ship as package data.

    The skip is keyed on the subtree the globs actually name (for example,
    ``kernelforge`` + ``examples/**/*`` -> ``kernelforge.examples``), not on
    the package-data key alone.
    A bare ``startswith("kernelforge.")`` would also swallow a future
    ``kernelforge.tests`` exclusion, narrowing this check while the exclude
    list widened.
    """
    patterns = cfg["tool"]["setuptools"]["packages"]["find"].get("exclude", [])
    shipped = tuple(
        f"{key}.{glob.split('/', 1)[0]}"
        for key, globs in cfg["tool"]["setuptools"].get("package-data", {}).items()
        for glob in globs
        if "/" in glob and "*" not in glob.split("/", 1)[0]
    )
    return [
        pattern for pattern in patterns if not any(pattern == key or pattern.startswith(f"{key}.") for key in shipped)
    ]


def _check_no_excluded_packages(cfg: dict, names: list[str]) -> list[str]:
    """No wheel entry may sit in a package packages.find was told to exclude.

    Entries are matched as the dotted package name of their directory, against
    the exclude patterns verbatim -- the same comparison ``test_packaging_lint``
    makes against the source tree, so the two cannot disagree about what a
    pattern covers. Reading literal directory *segments* out of the patterns
    instead would put "hyperloom" and "rounds" in the leak vocabulary the
    moment a single subpackage was excluded, and condemn the whole wheel.
    """
    patterns = _excluded_package_patterns(cfg)
    if not patterns:
        return ["packages.find declares no exclude, so nothing keeps test trees out of the wheel"]
    leaked = sorted(name for name in names if _in_excluded_package(name, patterns))
    if not leaked:
        return []
    return [f"{len(leaked)} entries from excluded packages shipped in the wheel, e.g. {leaked[:5]}"]


def _in_excluded_package(name: str, patterns: list[str]) -> bool:
    """Whether the directory of ``name`` (a wheel entry, or a file by its path from the checkout's root), as a
    dotted package name, matches one of the exclude ``patterns``."""
    package = ".".join(Path(name).parent.parts)
    return any(fnmatchcase(package, pattern) for pattern in patterns)


def shipped_by_glob(relative: Path, pattern: str) -> bool:
    """Whether setuptools ships ``relative`` (a path under the package directory) for a package-data ``pattern``
    that matches it. Its glob skips a hidden name (one starting with ".") unless the pattern names it literally, so
    ``data/**/*`` never ships ``data/site/.gitattributes`` while ``.config/**/*`` ships what is under
    ``.config``. ``pathlib``'s glob matches both, so a match it finds is a shipped file only if this holds;
    ``test_packaging_lint.py`` applies the same rule, so the two checks agree."""
    literal = {part for part in Path(pattern).parts if not any(char in part for char in "*?[")}
    return all(not name.startswith(".") or name in literal for name in relative.parts)


def package_places(cfg: dict) -> list[Path]:
    """The folders the build looks for packages in: ``[tool.setuptools.packages.find] where``."""
    return [_REPO_ROOT / where for where in cfg["tool"]["setuptools"]["packages"]["find"]["where"]]


def package_place(cfg: dict, package: str) -> Path | None:
    """The place that holds ``package`` (a dotted name), or None when no place does."""
    for place in package_places(cfg):
        if (place / package.replace(".", "/")).is_dir():
            return place
    return None


def _check_declared_package_data_is_present(cfg: dict, names: list[str]) -> list[str]:
    """Every file a package-data glob matches on disk, and setuptools ships, must exist in the wheel."""
    present = set(names)
    errors: list[str] = []
    for package, patterns in cfg["tool"]["setuptools"]["package-data"].items():
        place = package_place(cfg, package)
        if place is None:
            errors.append(f"{package}: its folder is in none of the places packages are found in (packages.find where)")
            continue
        package_dir = place / package.replace(".", "/")
        for pattern in patterns:
            # ``data/**/*`` matches directories too; only files are wheel entries.
            matches = sorted(
                match
                for match in package_dir.glob(pattern)
                if match.is_file() and shipped_by_glob(match.relative_to(package_dir), pattern)
            )
            if not matches:
                errors.append(f"{package}: '{pattern}' matches no file on disk (dead declaration)")
                continue
            for match in matches:
                arcname = str(match.relative_to(place))
                if arcname not in present:
                    errors.append(f"{package}: declared '{arcname}' is missing from the wheel")
    return errors


def _check_data_files_are_present(cfg: dict, names: list[str]) -> list[str]:
    """Skill assets install via the wheel's ``.data/data/`` tree."""
    data_entries = {n.split(".data/data/", 1)[1] for n in names if ".data/data/" in n}
    errors: list[str] = []
    for dest, sources in cfg["tool"]["setuptools"]["data-files"].items():
        for source in sources:
            expected = f"{dest}/{Path(source).name}"
            if expected not in data_entries:
                errors.append(f"data-files: '{expected}' is missing from the wheel .data/data/ tree")
    return errors


#: Resource trees that must never ship empty. A ``package-data`` glob that
#: silently matches nothing is caught above as a dead declaration, but a tree
#: that lost all but one file would still pass -- and forge-loop running against
#: an empty knowledge base produces no error, just worse kernels. Absorbed from
#: KernelForge's deleted ``test_wheel_content.py``, which built its own wheel.
_NON_EMPTY_TREES = {
    "kernelforge/examples/": 40,
    "kernelforge/knowledge/local_wiki/resources/": 120,
    "kernelforge/roofline_ceiling/resources/": 1,
}

_INSPECTOR_DIR = "hyperloom/inspector/static/modern/"
_INSPECTOR_PAGE = _INSPECTOR_DIR + "index.html"

#: Individual resources whose absence is a packaging bug rather than a smaller
#: tree. A count floor cannot express "this specific file".
_REQUIRED_FILES = (
    # The Inspector UI, built by the in-tree backend; its package-data glob is checked only against what the
    # checkout happens to hold, so this names the page the wheel must carry either way.
    _INSPECTOR_PAGE,
)
_EXTERNAL_REF = re.compile(r"""(?<![\w-])(?:src|href)\s*=\s*["']?(?:[a-z][a-z0-9+.-]*:)?//""", re.IGNORECASE)
_INLINE_SCRIPT = re.compile(r"<script\b(?![^>]*(?<![\w-])src\s*=)[^>]*>", re.IGNORECASE)


def _check_resource_trees_are_populated(names: list[str]) -> list[str]:
    errors = []
    for prefix, floor in sorted(_NON_EMPTY_TREES.items()):
        count = sum(1 for n in names if n.startswith(prefix) and not n.endswith("/"))
        if count < floor:
            errors.append(f"{prefix} ships {count} files, below the floor of {floor}")
    if not any(n.startswith(_INSPECTOR_DIR + "assets/") and n.endswith(".js") for n in names):
        errors.append(f"{_INSPECTOR_DIR}assets/ ships no script: the Inspector UI build is incomplete")
    present = set(names)
    errors.extend(
        f"{required} is declared but missing from the wheel" for required in _REQUIRED_FILES if required not in present
    )
    return errors


def _check_inspector_page_is_self_contained(zf: zipfile.ZipFile, names: list[str]) -> list[str]:
    """The Inspector page must load in an air-gapped pod behind a port-forward, under a CSP without inline scripts."""
    if _INSPECTOR_PAGE not in names:
        return []  # reported as a missing required file
    page = zf.read(_INSPECTOR_PAGE).decode(_ENCODING)
    errors = []
    if _EXTERNAL_REF.search(page):
        errors.append(f"{_INSPECTOR_PAGE} loads a resource from another host; the page must be self-contained")
    if _INLINE_SCRIPT.search(page):
        errors.append(f"{_INSPECTOR_PAGE} has an inline <script>, which the Inspector's CSP (script-src 'self') blocks")
    return errors


#: The engine: the folder a session's engine branch is started from. It is no package, so no declaration above
#: names it; the build copies it into the wheel at the path it has in the checkout (build_backend/engine_in_wheel.py).
_ENGINE_DIR = "hyperloom/campaign/"
#: ruppell in the checkout and where the build copies it to, and every folder the build copies.
_RUPPELL_DIR, _PLACED = "hyperloom/tools/ruppell/", "hyperloom/measure/_ruppell/"
_COPIED = (_ENGINE_DIR, _RUPPELL_DIR + "python/", _RUPPELL_DIR + "runtime/")
_BYTECODE = (".pyc", ".pyo")


def _copied_files() -> list[str]:
    """The files of the folders the build copies, each by its path from the checkout's root.

    Where the checkout is a git repository (a clone, or a worktree of one, whose ``.git`` is a file) they are the
    files git tracks below the engine's folder: the build copies whatever lies in that folder, so a file somebody
    left there untracked (a settings file, a dossier the engine wrote when it was run from the clone) is in the
    wheel, and only git's list tells it from the engine's own. Raises ``OSError`` or ``CalledProcessError`` when
    git cannot say. Where the checkout is no repository (a tree unpacked from an sdist or an archive) there is no
    such list, and they are the files the folder holds."""
    if (_REPO_ROOT / ".git").exists():
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--", *_COPIED],
            cwd=_REPO_ROOT,
            capture_output=True,
            encoding=_ENCODING,
            errors="surrogateescape",
            check=True,
        )
        return [name for name in listed.stdout.split("\0") if name]
    held = (path for folder in _COPIED for path in (_REPO_ROOT / folder).rglob("*") if path.is_file())
    return [path.relative_to(_REPO_ROOT).as_posix() for path in held]


def _check_copied_folders_are_whole(cfg: dict, names: list[str]) -> list[str]:
    """The wheel carries each copied folder as the checkout has it tracked: every file git tracks below it (in a
    tree that is no repository: every file of that folder) that is neither in a package packages.find excludes
    (its tests) nor Python's bytecode, and no other entry below that folder. An engine with a file missing fails
    in a session, long after the build; one with a file too many ships what a stale build tree held, or what was
    left untracked in the clone's folder."""
    patterns = _excluded_package_patterns(cfg)
    try:
        found = _copied_files()
    except (OSError, subprocess.CalledProcessError) as exc:
        why = (getattr(exc, "stderr", None) or str(exc)).strip()
        return [f"git could not list the tracked files of the folders the build copies, so they are not checked: {why}"]
    expected = {name for name in found if not name.endswith(_BYTECODE) and not _in_excluded_package(name, patterns)}
    shipped = {n.replace(_PLACED, _RUPPELL_DIR) for n in names if n.startswith((_ENGINE_DIR, _PLACED)) and n[-1] != "/"}
    errors = []
    if missing := sorted(expected - shipped):
        errors.append(f"the wheel lacks {len(missing)} of the copied folders' files, e.g. {missing[:5]}")
    if extra := sorted(shipped - expected):
        errors.append(
            f"the wheel has {len(extra)} entries in the copied folders that the checkout has not, e.g. {extra[:5]}"
        )
    return errors


def _check_license_metadata(zf: zipfile.ZipFile, names: list[str]) -> list[str]:
    metadata_name = next((n for n in names if n.endswith(".dist-info/METADATA")), None)
    if metadata_name is None:
        return ["wheel has no dist-info/METADATA"]
    metadata = zf.read(metadata_name).decode(_ENCODING)
    if "License-Expression:" not in metadata:
        return ["METADATA lacks License-Expression (PEP 639 license form regressed)"]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, help="path to the built .whl")
    args = parser.parse_args()

    cfg = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding=_ENCODING))
    with zipfile.ZipFile(args.wheel) as zf:
        names = zf.namelist()
        errors = [
            *_check_no_excluded_packages(cfg, names),
            *_check_declared_package_data_is_present(cfg, names),
            *_check_data_files_are_present(cfg, names),
            *_check_resource_trees_are_populated(names),
            *_check_inspector_page_is_self_contained(zf, names),
            *_check_copied_folders_are_whole(cfg, names),
            *_check_license_metadata(zf, names),
        ]

    if errors:
        print(f"FAIL {args.wheel.name}: {len(errors)} problem(s)", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print(f"OK {args.wheel.name}: {len(names)} entries, no excluded packages, declared assets and the engine present")
    return 0


if __name__ == "__main__":
    sys.exit(main())

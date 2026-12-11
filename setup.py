# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The one step of the build that ``pyproject.toml`` cannot say: carrying the engine in the wheel.

The engine is a repository of its own, a submodule of this tree at ``arbor/``. ``hyperloom optimize`` runs it as a
child process from a directory, so a wheel carries it as that directory, under the package: ``hyperloom/_engine/``.

A build carries it only when asked: ``HYPERLOOM_WHEEL_ENGINE=1``. Without that the wheel has no engine, and a run
names one with ``HYPERLOOM_ENGINE_ROOT``. ``HYPERLOOM_WHEEL_ENGINE_ROOT`` names the engine's tree when it is not at
``arbor/``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_CARRY = "HYPERLOOM_WHEEL_ENGINE"
ENV_ENGINE_ROOT = "HYPERLOOM_WHEEL_ENGINE_ROOT"
DEST = ("hyperloom", "_engine")
_SKIPPED = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
#: Written into the carried copy: the commit of the engine it was built from (hyperloom.frontdoor.engine reads it).
COMMIT_FILE = ".carried-commit"


def carried() -> bool:
    return os.environ.get(ENV_CARRY, "").strip().lower() in ("1", "true", "yes")


def engine_root() -> Path:
    named = os.environ.get(ENV_ENGINE_ROOT, "").strip()
    return Path(named).expanduser().resolve() if named else ROOT / "arbor"


def engine_files(root: Path) -> list[str]:
    """The engine's files, relative to ``root``: what its repository tracks when ``root`` is a checkout, else every
    file under it but caches."""
    try:
        top = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-prefix"], capture_output=True, text=True, check=False
        )
        if top.returncode == 0 and top.stdout.strip() == "":
            listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=False)
            if listed.returncode == 0 and listed.stdout:
                return sorted(name for name in listed.stdout.decode("utf-8").split("\0") if name)
    except OSError:
        pass
    found = []
    for folder, folders, names in os.walk(root):
        # A link to a directory is listed as itself, as a repository lists it, and not walked.
        names += [name for name in folders if (Path(folder) / name).is_symlink()]
        folders[:] = [name for name in folders if name not in _SKIPPED and not (Path(folder) / name).is_symlink()]
        found += [(Path(folder) / name).relative_to(root).as_posix() for name in names if not name.endswith(".pyc")]
    return sorted(found)


def engine_commit(root: Path) -> str:
    """The commit of the engine at ``root``, when it is a checkout; "" for a tree that is none."""
    try:
        done = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-prefix", "HEAD"], capture_output=True, text=True, check=False
        )
    except OSError:
        return ""
    lines = done.stdout.split("\n")
    return lines[1].strip() if done.returncode == 0 and len(lines) > 1 and lines[0] == "" else ""


def carry(root: Path, dest: Path) -> int:
    """Copy the engine's files into ``dest``; a link is copied as what it points at. Returns how many files."""
    if not (root / "arbor" / "__main__.py").is_file():
        raise SystemExit(
            f"{ENV_CARRY} is set and {root} is not the engine's tree: run `git submodule update --init arbor`, "
            f"or name the tree with {ENV_ENGINE_ROOT}"
        )
    if dest.exists():
        shutil.rmtree(dest)
    commit = engine_commit(root)
    count = 0
    for name in engine_files(root):
        source, target = root / name, dest / name
        if source.is_dir():  # a tracked link to a directory
            shutil.copytree(source, target, ignore=shutil.ignore_patterns(*_SKIPPED), dirs_exist_ok=True)
            count += sum(1 for path in target.rglob("*") if path.is_file())
        elif source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            count += 1
    if commit:  # a carried copy has no repository to ask: it says itself which engine it is
        (dest / COMMIT_FILE).write_text(commit + "\n", encoding="utf-8")
    return count


def place(build_lib: Path) -> int | None:
    """Settle the engine's place in a build: carry it there when the build is asked to, and when it is not, take out
    what a build before left. A build directory is reused, and a wheel takes everything in it: without this an
    engine carried once would be in every wheel built after. Returns how many files were carried, or ``None``."""
    dest = build_lib.joinpath(*DEST)
    if carried():
        return carry(engine_root(), dest)
    if dest.exists():
        shutil.rmtree(dest)
    return None


def main() -> None:
    # setuptools is the build's, and is imported here so that the functions above can be used without it.
    from setuptools import setup
    from setuptools.command.build_py import build_py

    class BuildPy(build_py):
        def run(self) -> None:
            super().run()
            count = place(Path(self.build_lib))
            if count is not None:
                self.announce(f"carried the engine: {count} files under {'/'.join(DEST)}", level=2)

    setup(cmdclass={"build_py": BuildPy})


if __name__ == "__main__":
    main()

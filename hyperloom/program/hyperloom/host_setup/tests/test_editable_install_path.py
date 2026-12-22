# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An editable install of a checkout gives the real package to a process started at the checkout's root.

The checkout has a folder named ``hyperloom`` that is no package. While every package is in one folder the build
installs a path entry, and the package on the path wins over that folder. With the packages in more than one folder
the build installs a finder instead, which Python asks after its path: the folder then answers first wherever the
checkout's root is on the path. ``install.sh`` puts the packages' folders on the path after the install, and asks the
package for its file.

The stand-in below is the build's finder with the two properties that matter: a path file installs it at start-up,
and it answers for a mapped package and everything inside it. A real environment runs it, so the path a process gets
is Python's own.
"""

from __future__ import annotations

import os
import re
import subprocess
import textwrap
import venv
from pathlib import Path

import pytest

INSTALL_SH = Path(__file__).resolve().parents[1] / "assets" / "install.sh"
#: The path file the build gives the install; pip records it, so pip replaces it and removes it.
PATH_FILE = "__editable__.hyperloom_inference_optimizer-0.0.pth"

_FINDER_MODULE = "__editable___hyperloom_inference_optimizer_0_0_finder"
_FINDER = """\
import sys
from importlib.util import spec_from_file_location
from pathlib import Path

MAPPING = {mapping!r}


class _Finder:
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        for name, place in MAPPING.items():
            if fullname == name or fullname.startswith(name + "."):
                package = Path(place, *fullname.split(".")[1:])
                if (package / "__init__.py").is_file():
                    return spec_from_file_location(
                        fullname, package / "__init__.py", submodule_search_locations=[str(package)]
                    )
        return None


def install():
    sys.meta_path.append(_Finder)
"""
# The installer's Python, but for pip and the import of one third-party package, which this environment has not.
_PYTHON = """\
#!/usr/bin/env bash
case "$1 ${2:-}" in
  "-m pip") printf '%s\\n' "$*" >> "$PIP_LOG"; exit 0 ;;
  "-c import claude_agent_sdk") exit 0 ;;
esac
exec "$ENVIRONMENT_PYTHON" "$@"
"""


def _function(name: str) -> str:
    found = re.search(rf"^{re.escape(name)}\(\) \{{.*?^\}}", INSTALL_SH.read_text(encoding="utf-8"), re.S | re.M)
    assert found, f"install.sh has no {name}()"
    return found.group(0)


class Install:
    """A made checkout, an environment of its own, and the installer's step for the package run in it."""

    def __init__(self, tmp_path: Path, *, packages: dict[str, str]) -> None:
        """``packages``: each package's name, and the folder of the checkout that holds it."""
        self.root = tmp_path / "a clone"
        (self.root / "hyperloom").mkdir(parents=True)
        (self.root / "pyproject.toml").write_text("[build-system]\n", encoding="utf-8")
        (self.root / "hyperloom" / "README.md").write_text("A folder of the checkout, and no package.\n")
        self.places = {name: self.root / folder / name for name, folder in packages.items()}
        for place in (*self.places.values(), self.places["hyperloom"] / "host_setup"):
            place.mkdir(parents=True)
            (place / "__init__.py").write_text("", encoding="utf-8")

        environment = tmp_path / "environment"
        venv.create(environment, with_pip=False, symlinks=True)
        self.python = environment / "bin" / "python"
        self.site = Path(self._python("-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])").stdout.strip())
        self.pip_log = tmp_path / "pip.log"
        self._wrapper = tmp_path / "python"
        self._wrapper.write_text(_PYTHON, encoding="utf-8")
        self._wrapper.chmod(0o755)
        self._tmp = tmp_path

    def installed_as_the_build_installs_it(self) -> None:
        """What the editable install leaves in the environment: a path entry for one folder, a finder for more."""
        folders = {place.parent for place in self.places.values()}
        if len(folders) == 1:
            entry = f"{folders.pop()}\n"
        else:
            mapping = {name: str(place) for name, place in self.places.items()}
            (self.site / f"{_FINDER_MODULE}.py").write_text(_FINDER.format(mapping=mapping), encoding="utf-8")
            entry = f"import {_FINDER_MODULE}; {_FINDER_MODULE}.install()"  # The build ends the line with nothing.
        (self.site / PATH_FILE).write_text(entry, encoding="utf-8")

    def path_lines(self) -> list[str]:
        """The lines of the install's path file."""
        return (self.site / PATH_FILE).read_text(encoding="utf-8").splitlines()

    def _python(self, *args: str, cwd: Path | None = None, **extra: str) -> subprocess.CompletedProcess[str]:
        env = {"PATH": os.environ.get("PATH", ""), **extra}
        return subprocess.run([str(self.python), *args], text=True, capture_output=True, cwd=cwd, env=env, check=False)

    def package_file(self, name: str = "hyperloom", *, cwd: Path, **extra: str) -> str:
        """What the package's ``__file__`` is for a process started in ``cwd``."""
        asked = self._python("-c", f"import {name}; print({name}.__file__)", cwd=cwd, **extra)
        assert asked.returncode == 0, asked.stderr
        return asked.stdout.strip()

    def step(self, *, check_only: int = 0) -> subprocess.CompletedProcess[str]:
        """``ensure_inference_optimizer`` for a checkout, as install.sh has it."""
        script = self._tmp / "step.sh"
        script.write_text(
            textwrap.dedent(
                f"""\
                set -euo pipefail
                log() {{ :; }}
                warn() {{ printf 'warn: %s\\n' "$*" >&2; }}
                die() {{ printf 'die: %s\\n' "$*" >&2; exit 1; }}
                _check_kernelforge_ready() {{ :; }}
                HYPERLOOM_PACKAGED_INSTALL=0 DRY_RUN=0 CHECK_ONLY={check_only} PIP_EXTRA=()
                REPO_ROOT={str(self.root)!r} PYTHON={str(self._wrapper)!r}
                """
            )
            + _function("extend_editable_path_file")
            + "\n"
            + _function("ensure_inference_optimizer")
            + "\nensure_inference_optimizer\n",
            encoding="utf-8",
        )
        env = {"PATH": os.environ.get("PATH", ""), "PIP_LOG": str(self.pip_log), "ENVIRONMENT_PYTHON": str(self.python)}
        return subprocess.run(
            ["bash", str(script)], text=True, capture_output=True, cwd=self._tmp, env=env, check=False
        )


#: A checkout part of the way through a move: one package still in src/, one a folder below the checkout's folder
#: hyperloom/, one two folders below it.
SEVERAL_FOLDERS = {
    "hyperloom": "src",
    "hyperloom_common": "hyperloom/libs",
    "inference_suite": "hyperloom/workload/agentx",
}


@pytest.fixture
def several_folders(tmp_path: Path) -> Install:
    install = Install(tmp_path, packages=SEVERAL_FOLDERS)
    install.installed_as_the_build_installs_it()
    return install


def test_the_install_alone_gives_a_process_at_the_root_the_folder_for_the_package(several_folders: Install) -> None:
    # The state the installer's step mends. If the stand-in did not reproduce it, the tests below would hold nothing.
    assert several_folders.package_file(cwd=several_folders.root) == "None"
    elsewhere = several_folders.root.parent
    assert several_folders.package_file(cwd=elsewhere) == str(several_folders.places["hyperloom"] / "__init__.py")
    assert several_folders.package_file(cwd=elsewhere, PYTHONPATH=str(several_folders.root)) == "None"


def test_the_step_puts_the_package_folders_on_the_path_and_the_root_then_gives_the_package(
    several_folders: Install,
) -> None:
    done = several_folders.step()

    assert done.returncode == 0, done.stderr
    assert "-e" in several_folders.pip_log.read_text(encoding="utf-8")
    # Every folder the install maps a package in, however deep below the root, and in a file pip knows of.
    finder_line, *folders = several_folders.path_lines()
    assert finder_line == f"import {_FINDER_MODULE}; {_FINDER_MODULE}.install()"
    assert folders == [str(several_folders.root / folder) for folder in SEVERAL_FOLDERS.values()]
    assert [path.name for path in several_folders.site.glob("*.pth")] == [PATH_FILE]
    root = several_folders.root
    for name, place in several_folders.places.items():
        assert several_folders.package_file(name, cwd=root) == str(place / "__init__.py")
        assert several_folders.package_file(name, cwd=root.parent, PYTHONPATH=str(root)) == str(place / "__init__.py")


def test_a_step_after_an_install_that_changed_nothing_adds_no_folder_twice(several_folders: Install) -> None:
    several_folders.step()
    once = several_folders.path_lines()

    assert several_folders.step().returncode == 0
    assert several_folders.path_lines() == once


def test_a_check_only_run_writes_nothing_and_says_what_the_editable_install_lacks_and_what_to_run(
    several_folders: Install,
) -> None:
    done = several_folders.step(check_only=1)

    assert done.returncode == 1
    assert f"gives the folder {several_folders.root / 'hyperloom'}, which is no package" in done.stderr
    assert "`pip install -e` alone does not put them there" in done.stderr
    assert (
        "die: the hyperloom package is not importable at the root of this checkout. Rerun install.sh without"
        in done.stderr
    )
    assert len(several_folders.path_lines()) == 1
    assert not several_folders.pip_log.exists()


def test_with_every_package_in_one_folder_the_step_adds_nothing(tmp_path: Path) -> None:
    install = Install(tmp_path, packages={"hyperloom": "src"})
    install.installed_as_the_build_installs_it()

    done = install.step()

    assert done.returncode == 0, done.stderr
    assert install.path_lines() == [str(install.root / "src")]
    assert install.package_file(cwd=install.root) == str(install.places["hyperloom"] / "__init__.py")


def test_every_editable_install_of_the_checkout_is_followed_by_the_step() -> None:
    lines = INSTALL_SH.read_text(encoding="utf-8").splitlines()
    installs = [
        number
        for number, line in enumerate(lines)
        if "pip install" in line and '-e "${REPO_ROOT}[' in line and not line.lstrip().startswith("#")
    ]
    assert len(installs) == 2, [lines[number] for number in installs]
    for number in installs:
        following = [line for line in lines[number + 1 : number + 5] if not line.lstrip().startswith("#")]
        assert any(line.lstrip().startswith("extend_editable_path_file") for line in following), lines[number]

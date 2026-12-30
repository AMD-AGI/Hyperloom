# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for scripts/check_wheel_install.py: what it makes of the answers of a copy a wheel installed."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

import check_wheel_install as check

#: A lookup that finds the engine where a wheel puts it, and refuses to be asked with the variable set.
_FINDS = """
import os
from pathlib import Path


def engine_root():
    if "HYPERLOOM_ENGINE_ROOT" in os.environ:
        raise LookupError("asked with the variable set")
    return Path(__file__).resolve().parents[2] / "hyperloom" / "campaign"
"""
_FINDS_NONE = "def engine_root():\n    raise LookupError('the engine is not found: nowhere')\n"
_STARTS = 'print(\'{"version": "1.0"}\')\n'
#: A requirement that no folder of wheels of these tests holds.
_NOBODY_HAS = "no-such-distribution-of-anyone>=1"


def _copy(lookup: str, engine: str | None = _STARTS) -> dict[str, str]:
    """The files of a copy with ``lookup`` for its engine_location, and an engine whose entry point is ``engine``."""
    files = {
        "hyperloom/__init__.py": "",
        "hyperloom/common/__init__.py": "",
        "hyperloom/common/engine_location.py": lookup,
    }
    if engine is not None:
        files |= {"hyperloom/campaign/arbor/__init__.py": "", "hyperloom/campaign/arbor/__main__.py": engine}
    return files


def _installed(site: Path, lookup: str, engine: str | None = _STARTS) -> Path:
    """Such a copy, laid in ``site`` as an install leaves it."""
    for name, text in _copy(lookup, engine).items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text(text, encoding="utf-8")
    return site


def _wheel(folder: Path, name: str, files: dict[str, str], *requirements: str) -> Path:
    """A wheel in ``folder`` of the distribution ``name``, version 1.0, that holds ``files`` and declares
    ``requirements``."""
    info = f"{name}-1.0.dist-info"
    declared = [
        "Metadata-Version: 2.1",
        f"Name: {name}",
        "Version: 1.0",
        *(f"Requires-Dist: {r}" for r in requirements),
    ]
    archived = files | {
        f"{info}/METADATA": "".join(f"{line}\n" for line in declared),
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: made\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/RECORD": "",
    }
    folder.mkdir(parents=True, exist_ok=True)
    wheel = folder / f"{name}-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for path, text in sorted(archived.items()):
            archive.writestr(path, text)
    return wheel


@pytest.fixture
def elsewhere(tmp_path: Path) -> Path:
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    return folder


def test_a_copy_that_finds_its_own_engine_and_starts_it_passes(
    tmp_path: Path, elsewhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The copy is asked as an operator with nothing set would ask it: the variable of the one who runs the check
    names no engine for it."""
    monkeypatch.setenv("HYPERLOOM_ENGINE_ROOT", str(tmp_path / "another-engine"))
    assert check.engine_errors(_installed(tmp_path / "site", _FINDS), elsewhere) == []


def test_the_engine_imports_what_the_caller_s_path_names_behind_the_installed_copy(
    tmp_path: Path, elsewhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interpreter may get its packages through ``PYTHONPATH``: what that path names stays importable behind
    the installed copy, and a ``hyperloom`` that path names too is not the copy that is asked."""
    packages = _installed(tmp_path / "packages", _FINDS_NONE, None)
    (packages / "from_the_path.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(packages))
    site = _installed(tmp_path / "site", _FINDS, "import from_the_path\n" + _STARTS)
    assert check.engine_errors(site, elsewhere) == []


def test_a_copy_that_finds_no_engine_fails_with_the_lookup_s_own_words(tmp_path: Path, elsewhere: Path) -> None:
    [error] = check.engine_errors(_installed(tmp_path / "site", _FINDS_NONE), elsewhere)
    assert error == "the installed copy finds no engine: LookupError: the engine is not found: nowhere"


def test_an_engine_from_outside_the_install_is_not_the_wheel_s(tmp_path: Path, elsewhere: Path) -> None:
    """A lookup that answered with some engine of the machine would pass a wheel that carries none."""
    outside = _installed(tmp_path / "other", _FINDS) / "hyperloom" / "campaign"
    lookup = f"from pathlib import Path\n\n\ndef engine_root():\n    return Path({str(outside)!r})\n"
    [error] = check.engine_errors(_installed(tmp_path / "site", lookup), elsewhere)
    assert error == f"the installed copy takes its engine from {outside}, which is not what the wheel installed"


@pytest.mark.parametrize(
    ("engine", "said"),
    [
        ("raise SystemExit('no such command')\n", "does not start (exit code 1): no such command"),
        ("print('arbor 1.0')\n", "gave no JSON for its version: arbor 1.0"),
        (None, "does not start (exit code 1)"),
    ],
    ids=["it exits with an error", "it prints no JSON", "its entry point is not there"],
)
def test_an_engine_that_does_not_answer_for_itself_fails(
    tmp_path: Path, elsewhere: Path, engine: str | None, said: str
) -> None:
    site = _installed(tmp_path / "site", _FINDS, engine)
    (site / "hyperloom" / "campaign").mkdir(parents=True, exist_ok=True)
    [error] = check.engine_errors(site, elsewhere)
    assert said in error


_OK = "OK made-1.0-py3-none-any.whl: installed, the copy finds the engine it carries, and that engine starts\n"
_FAIL = "FAIL made-1.0-py3-none-any.whl: 1 problem(s)\n  - "
_NOT_INSTALLED = _FAIL + "pip could not install the wheel, with what it requires, into an empty folder\n"


@pytest.mark.parametrize(
    ("lookup", "engine", "requirements", "ends"),
    [
        (_FINDS, _STARTS, (), (0, _OK)),
        (_FINDS, "import made_requirement\n" + _STARTS, ("made-requirement>=1",), (0, _OK)),
        (_FINDS, _STARTS, (_NOBODY_HAS,), (1, _NOT_INSTALLED)),
        (_FINDS_NONE, _STARTS, (), (1, _FAIL + "the installed copy finds no engine: ")),
    ],
    ids=[
        "the copy finds its engine and starts it",
        "what the wheel requires is installed with it, and the engine imports it",
        "pip cannot get what the wheel requires",
        "the copy finds no engine",
    ],
)
def test_the_check_ends_with_0_for_a_right_wheel_and_with_1_for_any_other(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    lookup: str,
    engine: str,
    requirements: tuple[str, ...],
    ends: tuple[int, str],
) -> None:
    """The whole check on wheels pip installs, with no index asked: pip is pointed at a folder of wheels, as a
    build host without the network points it, and that folder holds the one made distribution a made wheel here
    requires. The engine of the second case imports it, so it starts only where pip installed it with the wheel.
    pip reads the variable as a list parted by white space, so the folder is given as a URL; its name holds a
    space here, as the path of a temporary folder may."""
    pytest.importorskip("pip")
    wheels = tmp_path / "a folder of wheels"
    _wheel(wheels, "made_requirement", {"made_requirement.py": ""})
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setenv("PIP_FIND_LINKS", wheels.as_uri())
    wheel = _wheel(tmp_path, "made", _copy(lookup, engine), *requirements)
    monkeypatch.setattr(sys, "argv", ["check_wheel_install.py", str(wheel)])
    code, said = ends
    assert check.main() == code
    out = capsys.readouterr()
    assert said in out.out + out.err


def test_a_file_pip_cannot_install_is_wrong_in_the_check_s_own_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whatever pip says of a file it cannot install, the check's line for it is its own. The file has a wheel's
    name and is no archive; pip is told to ask no index, as in the cases above."""
    pytest.importorskip("pip")
    no_wheel = tmp_path / "made-1.0-py3-none-any.whl"
    no_wheel.write_text("no archive", encoding="utf-8")
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setattr(sys, "argv", ["check_wheel_install.py", str(no_wheel)])

    assert check.main() == 1
    assert _NOT_INSTALLED in capsys.readouterr().err

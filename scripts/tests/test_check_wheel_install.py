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
#: A requirement no interpreter has a distribution for.
_NOBODY_HAS = "no-such-distribution-of-anyone>=1"


def _metadata(*requirements: str) -> dict[str, str]:
    """What a wheel named ``made`` installs beside its packages, declaring ``requirements``."""
    declared = ["Metadata-Version: 2.1", "Name: made", "Version: 1.0", *(f"Requires-Dist: {r}" for r in requirements)]
    return {
        "made-1.0.dist-info/METADATA": "".join(f"{line}\n" for line in declared),
        "made-1.0.dist-info/WHEEL": "Wheel-Version: 1.0\nGenerator: made\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        "made-1.0.dist-info/RECORD": "",
    }


def _installed(site: Path, lookup: str, engine: str | None = _STARTS, *requirements: str) -> Path:
    """A copy in ``site`` with ``lookup`` for its engine_location, and an engine whose entry point is ``engine``.

    With ``requirements`` the copy has a wheel's metadata, which declares them.
    """
    files = {
        "hyperloom/__init__.py": "",
        "hyperloom/common/__init__.py": "",
        "hyperloom/common/engine_location.py": lookup,
    }
    if engine is not None:
        files |= {"hyperloom/campaign/arbor/__init__.py": "", "hyperloom/campaign/arbor/__main__.py": engine}
    if requirements:
        files |= _metadata(*requirements)
    for name, text in files.items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text(text, encoding="utf-8")
    return site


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
    """An interpreter may get its packages through ``PYTHONPATH``. The check asks its own process for the wheel's
    requirements, so the engine it starts finds them where that process does; a ``hyperloom`` that path names too
    is not the copy that is asked."""
    packages = _installed(tmp_path / "packages", _FINDS_NONE, None)
    (packages / "a_requirement.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(packages))
    site = _installed(tmp_path / "site", _FINDS, "import a_requirement\n" + _STARTS)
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


def test_a_requirement_this_interpreter_lacks_is_said_apart_and_the_engine_is_not_started(
    tmp_path: Path, elsewhere: Path
) -> None:
    """Only what every install requires is asked, by the distribution's name however it is written: a requirement
    with a marker is for an extra or for another interpreter."""
    declared = ["pytest>=1", "PyTest", f'{_NOBODY_HAS}; extra == "llm"', f'{_NOBODY_HAS}; python_version < "3"']
    started = "raise SystemExit('the engine was started')\n"
    site = _installed(tmp_path / "site", _FINDS, started, *declared, _NOBODY_HAS)
    with pytest.raises(check.Lacking) as lacking:
        check.engine_errors(site, elsewhere)
    assert str(lacking.value) == _NOBODY_HAS


def test_a_copy_that_finds_no_engine_is_wrong_whatever_this_interpreter_lacks(tmp_path: Path, elsewhere: Path) -> None:
    site = _installed(tmp_path / "site", _FINDS_NONE, _STARTS, _NOBODY_HAS)
    [error] = check.engine_errors(site, elsewhere)
    assert error.startswith("the installed copy finds no engine")


@pytest.mark.parametrize(
    ("lookup", "requirement", "ends"),
    [
        (_FINDS, "pytest", (0, "OK made-1.0-py3-none-any.whl")),
        (
            _FINDS,
            _NOBODY_HAS,
            (
                3,
                "NOT STARTED made-1.0-py3-none-any.whl: the copy finds the engine it carries. This interpreter "
                f"lacks what the wheel requires ({_NOBODY_HAS})",
            ),
        ),
        (_FINDS_NONE, _NOBODY_HAS, (1, "FAIL made-1.0-py3-none-any.whl: 1 problem(s)")),
    ],
    ids=[
        "the interpreter has what the wheel requires",
        "it lacks a requirement",
        "the copy finds no engine, whatever the interpreter lacks",
    ],
)
def test_the_check_ends_with_a_code_of_its_own_for_each_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    lookup: str,
    requirement: str,
    ends: tuple[int, str],
) -> None:
    """The whole check on a wheel pip installs. Its code decides what a build does next: it goes on after 3, where
    the interpreter lacks a requirement, and stops after 1, where the wheel is wrong."""
    pytest.importorskip("pip")
    wheel = tmp_path / "made-1.0-py3-none-any.whl"
    content = _installed(tmp_path / "content", lookup, _STARTS, requirement)
    with zipfile.ZipFile(wheel, "w") as archive:
        for path in sorted(path for path in content.rglob("*") if path.is_file()):
            archive.write(path, path.relative_to(content).as_posix())
    monkeypatch.setattr(sys, "argv", ["check_wheel_install.py", str(wheel)])
    code, said = ends
    assert check.main() == code
    out = capsys.readouterr()
    assert said in out.out + out.err

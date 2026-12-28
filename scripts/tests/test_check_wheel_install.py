# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for scripts/check_wheel_install.py: what it makes of the answers of a copy a wheel installed."""

from __future__ import annotations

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


def _installed(site: Path, lookup: str, engine: str | None = _STARTS) -> Path:
    """A copy in ``site`` with ``lookup`` for its engine_location, and an engine whose entry point is ``engine``."""
    files = {
        "hyperloom/__init__.py": "",
        "hyperloom/common/__init__.py": "",
        "hyperloom/common/engine_location.py": lookup,
    }
    if engine is not None:
        files |= {"hyperloom/campaign/arbor/__init__.py": "", "hyperloom/campaign/arbor/__main__.py": engine}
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

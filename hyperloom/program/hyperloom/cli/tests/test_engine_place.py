# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a session looks for the engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.common import engine_location


@pytest.fixture(autouse=True)
def _the_module_is_called_under_its_own_name() -> None:
    """Coverage decides once in a process whether it records a file, at the first call into it, and names the file
    by the module's ``__file__`` at that moment. Tests here replace that name with a file of a made tree: were one
    of them the first to call into the module in its process, no line of the module would be recorded there."""
    engine_location.is_engine(Path(engine_location.__file__))


def _a_clone(clone: Path, package_in: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A clone at ``clone`` that keeps the package in the folder ``package_in``, with this module in it."""
    module = clone / package_in / "hyperloom" / "common" / "engine_location.py"
    module.parent.mkdir(parents=True)
    module.write_text("", encoding="utf-8")
    (clone / package_in / "hyperloom" / "__init__.py").write_text("", encoding="utf-8")
    (clone / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(engine_location, "__file__", str(module))


@pytest.mark.parametrize("package_in", ["hyperloom/program", "hyperloom/tools/program"])
def test_without_the_variable_the_engine_is_the_clone_s_own_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, package_in: str
) -> None:
    """The engine is looked for in ``hyperloom/campaign`` of a clone, wherever the clone keeps the package. A
    checkout in a folder ``arbor`` at the clone's root, where one was put while the tree held no engine, is not
    asked."""
    monkeypatch.delenv(engine_location.ENV_ENGINE_ROOT, raising=False)
    clone = tmp_path / "clone"
    _a_clone(clone, package_in, monkeypatch)
    (clone / "arbor" / "arbor").mkdir(parents=True)
    (clone / "arbor" / "arbor" / "__main__.py").write_text("", encoding="utf-8")

    with pytest.raises(engine_location.EngineNotFound, match="looked for in the folder hyperloom/campaign/ of a clone"):
        engine_location.engine_root()

    held = clone / "hyperloom" / "campaign"
    (held / "arbor").mkdir(parents=True)
    (held / "arbor" / "__main__.py").write_text("", encoding="utf-8")
    assert engine_location.engine_root() == held


def test_an_installed_package_looks_for_no_engine_beside_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Where the package is installed there is no clone: an engine in a folder ``hyperloom/campaign`` near it is not
    taken, and the variable is the one way."""
    monkeypatch.delenv(engine_location.ENV_ENGINE_ROOT, raising=False)
    site = tmp_path / "lib" / "site-packages"
    module = site / "hyperloom" / "common" / "engine_location.py"
    module.parent.mkdir(parents=True)
    module.write_text("", encoding="utf-8")
    (site / "hyperloom" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(engine_location, "__file__", str(module))
    # Three folders above the module, where a count of folders would take a clone's root to be.
    near = site.parent / "hyperloom" / "campaign"
    (near / "arbor").mkdir(parents=True)
    (near / "arbor" / "__main__.py").write_text("", encoding="utf-8")

    with pytest.raises(engine_location.EngineNotFound, match=engine_location.ENV_ENGINE_ROOT):
        engine_location.engine_root()

# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a session looks for the engine, and the page that says which engine it works with."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.common import engine_location
from hyperloom.specialist.arbor_adapter import CONTRACT_KEYS
from hyperloom.tests.agent_rig import _write
from hyperloom.tests.arbor_rig import CHECKOUT_FILES
from hyperloom_common.checkout import checkout_of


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
    _write(clone / "arbor", CHECKOUT_FILES)

    with pytest.raises(engine_location.EngineNotFound, match="looked for in the folder hyperloom/campaign/ of a clone"):
        engine_location.engine_root()

    held = _write(clone / "hyperloom" / "campaign", CHECKOUT_FILES)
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
    _write(site.parent / "hyperloom" / "campaign", CHECKOUT_FILES)

    with pytest.raises(engine_location.EngineNotFound, match=engine_location.ENV_ENGINE_ROOT):
        engine_location.engine_root()


@pytest.mark.parametrize("missing", ["arbor/__main__.py", "arbor/component.py", "docs/hosts.md"])
def test_a_directory_the_adapter_would_not_recognise_is_not_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    """An engine from before its component mode, or a copy without its docs, would be onboarded by a model."""
    engine = _write(tmp_path / "engine", CHECKOUT_FILES)
    monkeypatch.setenv(engine_location.ENV_ENGINE_ROOT, str(engine))
    assert engine_location.engine_root() == engine

    (engine / missing).unlink()

    with pytest.raises(engine_location.EngineNotFound, match=f"is not the engine's checkout, which has .*{missing}"):
        engine_location.engine_root()


def test_the_engine_s_page_names_the_contract_the_adapter_speaks_and_the_files_an_engine_has() -> None:
    """The adapter works with any engine that serves its host contract, so the page says which by that contract, and
    what is taken for an engine by its files: the page and the code must name the same."""
    page = checkout_of(Path(__file__).resolve().parents[2]) / "docs" / "how-to" / "engine-branch.md"
    text = page.read_text(encoding="utf-8")

    assert f"host contract {CONTRACT_KEYS['interface']} or later" in text
    assert all(f"`{marker}`" in text for marker in engine_location.ENGINE_MARKERS)

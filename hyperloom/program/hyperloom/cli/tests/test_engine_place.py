# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a session looks for the engine, and the page that says which engine it works with."""

from __future__ import annotations

import re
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


def _an_install(site: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The package installed in the folder ``site``, with this module in it."""
    module = site / "hyperloom" / "common" / "engine_location.py"
    module.parent.mkdir(parents=True)
    module.write_text("", encoding="utf-8")
    (site / "hyperloom" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(engine_location, "__file__", str(module))


def test_an_installed_package_takes_the_engine_its_wheel_put_beside_the_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where the package is installed there is no clone. A wheel puts the engine in ``hyperloom/campaign`` of the
    folder its packages are in, and that folder alone is asked: an engine of that path near it is not taken."""
    monkeypatch.delenv(engine_location.ENV_ENGINE_ROOT, raising=False)
    site = tmp_path / "lib" / "site-packages"
    _an_install(site, monkeypatch)
    # Three folders above the module, where a count of folders would take a clone's root to be.
    _write(site.parent / "hyperloom" / "campaign", CHECKOUT_FILES)

    with pytest.raises(engine_location.EngineNotFound, match=engine_location.ENV_ENGINE_ROOT) as refused:
        engine_location.engine_root()
    assert f"{site / 'hyperloom' / 'campaign'} holds none" in str(refused.value)

    held = _write(site / "hyperloom" / "campaign", CHECKOUT_FILES)
    assert engine_location.engine_root() == held


def test_the_variable_is_asked_before_the_engine_a_wheel_carries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkout the variable names is the engine also where the install has one of its own, and a path that
    is no checkout of the engine is refused there too: the install's engine does not stand in for it."""
    site = tmp_path / "site-packages"
    _an_install(site, monkeypatch)
    _write(site / "hyperloom" / "campaign", CHECKOUT_FILES)
    named = _write(tmp_path / "engine", CHECKOUT_FILES)
    monkeypatch.setenv(engine_location.ENV_ENGINE_ROOT, str(named))

    assert engine_location.engine_root() == named

    monkeypatch.setenv(engine_location.ENV_ENGINE_ROOT, str(tmp_path / "nothing-here"))
    with pytest.raises(engine_location.EngineNotFound, match="is not the engine's checkout"):
        engine_location.engine_root()


@pytest.mark.parametrize("where", ["a clone", "an install"])
@pytest.mark.parametrize("missing", engine_location.ENGINE_MARKERS)
def test_a_folder_at_the_engine_s_path_that_lacks_one_of_its_files_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str, missing: str
) -> None:
    """A wheel cut short, or a clone whose folder was emptied, holds no engine: the refusal names the folder, and
    the session is not started from a folder a model would have to onboard."""
    monkeypatch.delenv(engine_location.ENV_ENGINE_ROOT, raising=False)
    top = tmp_path / "top"
    if where == "a clone":
        _a_clone(top, "hyperloom/program", monkeypatch)
    else:
        _an_install(top, monkeypatch)
    held = _write(top / "hyperloom" / "campaign", CHECKOUT_FILES)
    assert engine_location.engine_root() == held

    (held / missing).unlink()

    with pytest.raises(engine_location.EngineNotFound, match=re.escape(f"{held} holds none")):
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

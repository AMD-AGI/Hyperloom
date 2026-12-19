# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a session looks for the engine, and the page that says which engine it works with."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.common import engine_location
from hyperloom.specialist.arbor_adapter import CONTRACT_KEYS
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


@pytest.mark.parametrize("package_in", ["src", "hyperloom/program"])
def test_without_the_variable_the_engine_is_a_checkout_at_the_clone_s_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, package_in: str
) -> None:
    """A checkout of the engine is looked for in ``arbor`` at a clone's root, wherever the clone keeps the package;
    a clone carries none of its own."""
    monkeypatch.delenv(engine_location.ENV_ENGINE_ROOT, raising=False)
    clone = tmp_path / "clone"
    _a_clone(clone, package_in, monkeypatch)

    with pytest.raises(engine_location.EngineNotFound, match="put a checkout in the folder arbor/"):
        engine_location.engine_root()

    (clone / "arbor" / "arbor").mkdir(parents=True)
    (clone / "arbor" / "arbor" / "__main__.py").write_text("", encoding="utf-8")
    assert engine_location.engine_root() == clone / "arbor"


def test_an_installed_package_looks_for_no_engine_beside_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Where the package is installed there is no clone: an engine in a folder ``arbor`` near it is not taken, and
    the variable is the one way."""
    monkeypatch.delenv(engine_location.ENV_ENGINE_ROOT, raising=False)
    site = tmp_path / "lib" / "site-packages"
    module = site / "hyperloom" / "common" / "engine_location.py"
    module.parent.mkdir(parents=True)
    module.write_text("", encoding="utf-8")
    (site / "hyperloom" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(engine_location, "__file__", str(module))
    near = site.parent / "arbor"  # three folders above the module, where a count of folders would look
    (near / "arbor").mkdir(parents=True)
    (near / "arbor" / "__main__.py").write_text("", encoding="utf-8")

    with pytest.raises(engine_location.EngineNotFound, match=engine_location.ENV_ENGINE_ROOT):
        engine_location.engine_root()


def test_the_engine_s_page_names_the_contract_the_adapter_speaks() -> None:
    """The tree carries no engine and pins none, so the page says which engine it works with by the host contract
    the adapter speaks: the page and the adapter must name the same one."""
    page = checkout_of(Path(__file__).resolve().parents[2]) / "docs" / "how-to" / "engine-branch.md"
    assert f"host contract {CONTRACT_KEYS['interface']} or later" in page.read_text(encoding="utf-8")

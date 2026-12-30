# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a wheel carries of the engine (build_backend/engine_in_wheel.py), and that an install finds it there."""

from __future__ import annotations

import importlib.util
import stat
import sys
import types
from pathlib import Path

import pytest

from hyperloom.common import engine_location
from hyperloom.tests.agent_rig import _write
from hyperloom.tests.arbor_rig import CHECKOUT_FILES
from hyperloom_common.checkout import checkout_of

_MODULE = checkout_of(Path(__file__).resolve().parents[2]) / "build_backend" / "engine_in_wheel.py"


class _BuildPy:
    """What the module takes from setuptools' ``build_py``: where a build puts its files, and a run of its own."""

    editable_mode = False

    def __init__(self, build_lib: Path) -> None:
        self.build_lib = str(build_lib)
        self.packages_built = False

    def run(self) -> None:
        self.packages_built = True


@pytest.fixture
def build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """The module, over a tree at ``tmp_path / "tree"`` that holds an engine where the lookup has one in a clone."""
    if not _MODULE.is_file():
        pytest.skip("needs a source checkout (build_backend/ is not installed)")
    # As for the backend beside it: on Python 3.10 the real setuptools cannot be imported into a worker where another
    # test loaded the standard library's distutils. The packaging workflow builds a wheel through the real command.
    command = types.ModuleType("setuptools.command.build_py")
    command.build_py = _BuildPy
    monkeypatch.setitem(sys.modules, "setuptools.command.build_py", command)
    spec = importlib.util.spec_from_file_location("engine_in_wheel_under_test", _MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_ROOT", tmp_path / "tree")
    _write(tmp_path / "tree" / engine_location.ENGINE_DIR, CHECKOUT_FILES)
    return mod


def _files(folder: Path) -> set[str]:
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}


def test_a_wheel_carries_the_engine_whole_but_its_tests_and_bytecode(build: types.ModuleType, tmp_path: Path) -> None:
    """Every file of the engine goes into the build, a hidden folder's too; a folder of tests, at any depth, and
    what Python compiled do not."""
    engine = tmp_path / "tree" / engine_location.ENGINE_DIR
    kept = {".claude/skills/dossier/SKILL.md": "# a skill\n", "packs/serving/data/table.csv": "a,b\n"}
    left_out = {
        "arbor/tests/test_loop.py": "",
        "arbor/tests/data/session.json": "{}",
        "packs/serving/tests/test_pack.py": "",
        "arbor/__pycache__/component.cpython-311.pyc": "",
        "arbor/component.pyo": "",
    }
    _write(engine, {**kept, **left_out})
    command = build.BuildPy(tmp_path / "lib")

    command.run()

    assert command.packages_built
    assert _files(tmp_path / "lib") == {f"{engine_location.ENGINE_DIR}/{name}" for name in {**CHECKOUT_FILES, **kept}}
    placed = tmp_path / "lib" / engine_location.ENGINE_DIR / "arbor" / "__main__.py"
    assert placed.read_text(encoding="utf-8") == CHECKOUT_FILES["arbor/__main__.py"]


def test_the_build_puts_the_engine_where_an_installed_package_looks_for_it(
    build: types.ModuleType, tmp_path: Path
) -> None:
    """A wheel's root is the folder its packages are installed in, and an installed package asks that folder for
    the engine (test_engine_place.py). The build knows the engine's folder and the files that make a folder the
    engine's by constants of its own, since it cannot import the lookup: they must be the lookup's."""
    site = tmp_path / "site-packages"

    build.BuildPy(site).run()

    assert engine_location.is_engine(site / engine_location.ENGINE_DIR)
    assert build._ENGINE_MARKERS == engine_location.ENGINE_MARKERS


@pytest.mark.parametrize("missing", engine_location.ENGINE_MARKERS)
def test_a_tree_whose_folder_is_no_engine_fails_the_build(
    build: types.ModuleType, tmp_path: Path, missing: str
) -> None:
    """A wheel without an engine, or with one a session would refuse, is a packaging bug and no fallback."""
    (tmp_path / "tree" / engine_location.ENGINE_DIR / missing).unlink()

    with pytest.raises(RuntimeError, match=f"{engine_location.ENGINE_DIR} lacks {missing}"):
        build.BuildPy(tmp_path / "lib").run()

    assert not (tmp_path / "lib").exists()


def test_an_editable_install_copies_no_engine(build: types.ModuleType, tmp_path: Path) -> None:
    """An editable install runs from its clone, whose own folder is the engine."""
    command = build.BuildPy(tmp_path / "lib")
    command.editable_mode = True

    command.run()

    assert command.packages_built
    assert not (tmp_path / "lib").exists()


def test_a_copy_keeps_its_file_s_mode_and_its_owner_can_write_it(build: types.ModuleType, tmp_path: Path) -> None:
    """A script of the engine stays one a session can run, and a checkout held read-only leaves no build tree that
    its owner cannot remove."""
    script = Path(engine_location.ENGINE_DIR, "packs", "serving", "validator", "bench.sh")
    (tmp_path / "tree" / script).chmod(0o555)

    build.BuildPy(tmp_path / "lib").run()

    assert stat.S_IMODE((tmp_path / "lib" / script).stat().st_mode) == 0o755

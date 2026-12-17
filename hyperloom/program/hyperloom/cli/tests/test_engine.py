# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom engine``: the engine's own command line through Hyperloom's one entry point."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from hyperloom.cli import engine
from hyperloom.cli import main as cli
from hyperloom.common import engine_location
from hyperloom.specialist.arbor_adapter import CONTRACT_KEYS
from hyperloom_common.checkout import checkout_of

ECHO = """
import json, os, sys
print(json.dumps({"argv": sys.argv[1:], "ARBOR_ROOT": os.environ.get("ARBOR_ROOT"),
                  "path_first": os.environ.get("PATH", "").split(os.pathsep)[0],
                  "module_path": os.environ.get("PYTHONPATH", "").split(os.pathsep)}))
sys.exit(int(os.environ.get("ECHO_CODE", "0")))
"""


def _an_engine(tmp_path: Path) -> Path:
    """A stand-in for the engine whose every command prints what it was given and exits as the test asks."""
    root = tmp_path / "engine"
    (root / "arbor").mkdir(parents=True)
    (root / "arbor" / "__init__.py").write_text("", encoding="utf-8")
    (root / "arbor" / "__main__.py").write_text(ECHO, encoding="utf-8")
    return root


def test_the_arguments_go_to_the_engine_as_they_are_and_its_exit_code_comes_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    root = _an_engine(tmp_path)
    monkeypatch.setenv(engine_location.ENV_ENGINE_ROOT, str(root))
    monkeypatch.setenv("PYTHONPATH", "/the/caller's/own")
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    monkeypatch.setenv("ECHO_CODE", "75")
    given = ["status", "--session", "/a session/engine", "--json", "--", "-x"]

    assert cli.main(["engine", *given]) == 75

    seen = json.loads(capfd.readouterr().out)
    assert seen["argv"] == given
    # The engine is run from its checkout with this interpreter: its root first on the module path, the caller's
    # own kept behind it, and this Python's commands first on the command path.
    assert seen["ARBOR_ROOT"] == str(root)
    assert seen["module_path"] == [str(root), "/the/caller's/own"]
    assert seen["path_first"] == str(Path(sys.executable).parent)


def test_with_no_arguments_the_engine_answers_for_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(engine_location.ENV_ENGINE_ROOT, str(_an_engine(tmp_path)))
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))

    assert engine.main([]) == 0

    assert json.loads(capfd.readouterr().out)["argv"] == []


def test_help_says_what_the_command_is_and_then_the_engine_s_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(engine_location.ENV_ENGINE_ROOT, str(_an_engine(tmp_path)))
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))

    assert cli.main(["engine", "--help"]) == 0

    out = capfd.readouterr().out
    assert out.startswith("usage: hyperloom engine")
    assert json.loads(out.strip().splitlines()[-1])["argv"] == ["--help"]


def test_with_no_engine_help_still_exits_0_and_a_command_is_refused_with_where_one_is_looked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(engine_location.ENV_ENGINE_ROOT, str(tmp_path / "nothing"))

    assert cli.main(["engine", "--help"]) == 0
    out = capfd.readouterr()
    assert "usage: hyperloom engine" in out.out and "is not the engine's checkout" in out.out and out.err == ""

    assert cli.main(["engine", "status", "--session", "x"]) == 2
    out = capfd.readouterr()
    assert out.out == "" and out.err.startswith("hyperloom engine: ") and "is not the engine's checkout" in out.err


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


@pytest.mark.parametrize("package_in", ["src", "hyperloom/program", "examples/multi-run"])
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

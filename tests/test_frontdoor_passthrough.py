# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom engine``: the engine's own command line through Hyperloom's one entry point."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from hyperloom import cli
from hyperloom.frontdoor import engine, passthrough

ECHO = """
import json, os, sys
print(json.dumps({"argv": sys.argv[1:], "ARBOR_ROOT": os.environ.get("ARBOR_ROOT"),
                  "path_first": os.environ.get("PATH", "").split(os.pathsep)[0],
                  "module_path_first": os.environ.get("PYTHONPATH", "").split(os.pathsep)[0]}))
sys.exit(int(os.environ.get("ECHO_CODE", "0")))
"""


def _an_engine(tmp_path: Path) -> Path:
    """A stand-in for the engine whose every command prints what it was given and exits as the test asks."""
    root = tmp_path / "engine"
    (root / "arbor").mkdir(parents=True)
    (root / "arbor" / "__init__.py").write_text("")
    (root / "arbor" / "__main__.py").write_text(ECHO)
    return root


def test_the_arguments_go_to_the_engine_as_they_are_and_its_exit_code_comes_back(tmp_path, monkeypatch, capfd):
    root = _an_engine(tmp_path)
    monkeypatch.setenv(engine.ENV_ROOT, str(root))
    monkeypatch.setenv("ECHO_CODE", "7")
    given = ["status", "--session", "/a session/engine", "--json", "--", "-x"]
    assert cli.main(["engine", *given]) == 7
    seen = json.loads(capfd.readouterr().out)
    assert seen["argv"] == given
    # The engine is found and set up as a campaign's is: its root on the module path, this Python's commands first.
    assert seen["ARBOR_ROOT"] == str(root) and seen["module_path_first"] == str(root)
    assert seen["path_first"] == str(Path(sys.executable).parent)


def test_with_no_arguments_the_engine_answers_for_itself(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv(engine.ENV_ROOT, str(_an_engine(tmp_path)))
    assert passthrough.main([]) == 0
    assert json.loads(capfd.readouterr().out)["argv"] == []


def test_help_says_what_the_command_is_and_then_the_engine_s_own(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv(engine.ENV_ROOT, str(_an_engine(tmp_path)))
    assert cli.main(["engine", "--help"]) == 0
    out = capfd.readouterr().out
    assert out.startswith("usage: hyperloom engine") and "<session>/engine_config.json" in out
    assert json.loads(out.strip().splitlines()[-1])["argv"] == ["--help"]  # the engine's help is the help


def test_with_no_engine_help_still_exits_0_and_a_command_is_refused_with_where_one_is_looked_for(
    tmp_path, monkeypatch, capfd
):
    monkeypatch.setenv(engine.ENV_ROOT, str(tmp_path / "nothing"))
    assert cli.main(["engine", "--help"]) == 0
    out = capfd.readouterr()
    assert "usage: hyperloom engine" in out.out and "is not the engine's checkout" in out.out and out.err == ""
    assert cli.main(["engine", "status", "--session", "x"]) == 2
    out = capfd.readouterr()
    assert out.out == "" and out.err.startswith("hyperloom engine: ") and "is not the engine's checkout" in out.err


def test_the_command_is_in_hyperloom_s_table_and_its_usage():
    assert cli._COMMANDS["engine"][0] == "hyperloom.frontdoor.passthrough"
    assert "  engine" in cli._usage().split("Commands of Hyperloom 1.x")[0]
    assert os.pathsep  # the path separator the stand-in splits on is this platform's

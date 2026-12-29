# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The flow files of ``examples/workflow-defs``, held to what reads them.

Nothing checks a flow file whole before its first step runs: the loader looks at the shape of its steps, and a
step's kind and config are refused only when that step starts. So each file of the folder is held here to the
loader of ``hyperloom workflow``, to the four kinds of step, to what each kind refuses, to the command lines the
commands' own parsers take, and to the pages that print the first of them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from hyperloom.agents.quantization import cli as quantization_cli
from hyperloom.cli.options import RUN_REQUIRED, build_parser
from hyperloom.cli.workflow import NEEDS, RESULT, command, fixed, kinds
from hyperloom.enablement.bringup.launch import HANDOVER_DIR
from hyperloom.launch.frozen_base import BASE_LAUNCH_FILE
from hyperloom.workflow import steps
from hyperloom_common.checkout import checkout_of

_TREE = checkout_of(Path(__file__).resolve().parents[2])
#: The repository's flow files, and the page that lists them.
FOLDER = _TREE / "examples" / "workflow-defs"
PAGE = FOLDER / "README.md"
FILES = sorted(path.name for path in FOLDER.glob("*.json"))
#: The page that describes a flow file, and the file that is its example.
HOW_TO = _TREE / "docs" / "how-to" / "run-a-flow-of-commands.md"
FIRST = "enablement-session-sweep.json"
#: The command each kind of step runs, as its command line names it.
_COMMAND = {"enablement": "enablement", "session": "run", "sweep": "conc-sweep"}
_UTF8 = "utf-8"


def _document(name: str) -> dict:
    return json.loads((FOLDER / name).read_text(encoding=_UTF8))


class _Noted:
    """Stands in for a Hyperloom command: it notes its command line, leaves nothing and ends with 0."""

    def __init__(self) -> None:
        self.argv: list[str] = []

    def __call__(self, argv, *, stdout=None) -> int:
        self.argv = list(argv)
        return 0


def _parsed(kind: str, argv: list[str]):
    """The command line a kind built, read by the command's own parser."""
    if kind == "quantize":
        return quantization_cli._parse_args(argv[argv.index("quantize") + 1 :])
    return build_parser().parse_args(argv[argv.index(_COMMAND[kind]) :])


def _given(step: dict, option: str) -> str:
    """What a step's ``argv`` gives ``option``."""
    argv = step["config"]["argv"]
    return argv[argv.index(option) + 1]


def test_the_folder_holds_its_page_and_the_files_the_page_names_and_no_other():
    """A flow run in place leaves its record here, the folder its ``workdir`` names beside the flow file: that, and
    any file the page does not name, fails on the machine that made it. Hidden names aside."""
    named = re.findall(r"^\| `([^`]+\.json)` \|", PAGE.read_text(encoding=_UTF8), re.MULTILINE)
    assert FILES and sorted(named) == FILES
    held = sorted(path.name for path in FOLDER.iterdir() if not path.name.startswith("."))
    assert held == sorted([PAGE.name, *named])


@pytest.mark.parametrize("name", FILES)
def test_a_file_is_a_flow_of_hyperloom_commands_that_the_command_loads(name):
    document, held = _document(name), sorted(path.name for path in FOLDER.iterdir())
    flow = steps.load(FOLDER / name, fixed.MODULE)
    # A load leaves nothing: the record of a run is made when a step is noted, beside a copy of the file.
    assert sorted(path.name for path in FOLDER.iterdir()) == held
    assert flow.planner is fixed and "job" not in document and flow.spec["job"] == kinds.__name__
    assert all(step["kind"] in kinds.KINDS for step in document["steps"])
    # The load refused a file whose nodes are no list of names: here each node's launch line holds a step's command.
    assert all("the step" in steps.launch_line(flow.spec, node, "the step") for node in document["nodes"])
    # Every key a file uses is one the how-to describes.
    how_to = HOW_TO.read_text(encoding=_UTF8)
    assert [key for key in document if not re.search(rf"`{re.escape(key)}[`.]", how_to)] == []


@pytest.mark.parametrize("name", FILES)
def test_each_step_s_config_is_one_its_kind_takes_and_its_line_one_the_command_parses(name, tmp_path, monkeypatch):
    """A kind refuses a config when its step runs, hours into a flow. Here each step is handed to its kind, with a
    stand-in for the command, and the line the kind built to the command's own parser."""
    session_dir = tmp_path / "MB-session"
    for number, step in enumerate(_document(name)["steps"]):
        ran, config = _Noted(), dict(step["config"])
        monkeypatch.setattr(kinds, "run_command", ran)
        if "needs" in step:  # as the planner hands it: the folder of the step it needs, with what that one left
            needed = tmp_path / f"needed-{number}"
            needed.mkdir()
            (needed / RESULT).write_text(json.dumps({kinds.SESSION_DIR: str(session_dir)}), encoding=_UTF8)
            config[NEEDS] = str(needed)
        try:
            kinds.KINDS[step["kind"]](config, tmp_path / f"s{number}")
            args = _parsed(step["kind"], ran.argv)
        except SystemExit as refused:  # the kind's own words, or the parser's exit on a line it does not take
            pytest.fail(f"{name}, step {step['id']}: refused ({refused.code})")
        if step["kind"] == "session":
            assert [word for word in RUN_REQUIRED if getattr(args, word) is None] == []


@pytest.mark.parametrize("name", FILES)
def test_a_step_is_handed_what_the_step_it_needs_leaves(name):
    """The how-to's "What a step hands the next": a path the step before does not write is found only when the
    step that reads it starts."""
    listed = _document(name)["steps"]
    by_id = {step["id"]: step for step in listed}
    for step in listed:
        if "needs" not in step:
            continue
        before = by_id[step["needs"]]
        handed = (before["kind"], step["kind"])
        if handed == ("enablement", "session"):
            left = "/".join([before["config"]["enablement_out"], HANDOVER_DIR, BASE_LAUNCH_FILE])
            assert _given(step, "--reference-script") == left
        elif handed == ("quantize", "session"):
            assert _given(step, "--model") == before["config"]["model_link"]
        elif handed == ("session", "sweep"):
            assert kinds.SESSION_DIR not in step["config"]
        else:
            pytest.fail(f"{name}: the how-to describes no hand-over from a {handed[0]} step to a {handed[1]} step")


def test_the_pages_print_the_first_file_and_the_how_to_names_the_folder():
    first = _document(FIRST)
    how_to = HOW_TO.read_text(encoding=_UTF8)
    printed = re.search(r"```json\n(.*?)```", how_to, re.DOTALL)
    assert printed is not None and json.loads(printed.group(1)) == first
    page = command.__doc__
    assert json.JSONDecoder().raw_decode(page, page.index("{"))[0] == first
    assert f"`examples/{FOLDER.name}/`" in how_to

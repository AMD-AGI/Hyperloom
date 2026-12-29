# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The example launch file in ``examples/agentx/launch`` is one an operator can pass as ``--reference-script``.

It is held three ways, so that the example cannot rot: the bench's own reader parses it, every flag it names is
one the recorded ``--help`` of the server lists, and the how-to page shows the same launch line.
"""

from __future__ import annotations

from inference_suite.argv import is_flag
from inference_suite.parser_check import help_options
from inference_suite.recipe.shell_launch import ShellLaunch
from inference_suite.recipe.user_file import parse_user_file
from inference_suite.tests.recorded import RECORDED

#: ``examples/agentx`` of the checkout, where the recorded answers and the example launch file are.
_AGENTX = RECORDED.parent
_SCRIPT = _AGENTX / "launch" / "llama-server.sh"
_HELP = RECORDED / "llamacpp" / "llama-server-help.txt"
_HOW_TO = _AGENTX.parents[1] / "docs" / "how-to" / "framework-from-checkout.md"
_SERVER = "llama-server"


def _launch() -> ShellLaunch:
    parsed = parse_user_file(_SCRIPT.name, _SCRIPT.read_bytes(), framework="llamacpp")
    assert isinstance(parsed.launch, ShellLaunch)
    return parsed.launch


def test_the_bench_reads_the_example_as_a_reference_script():
    launch = _launch()

    assert launch.has_entrypoint
    assert launch.args == ("-ngl", "99", "-fa", "on", "-np", "1", "-c", "32768", "--jinja")
    # Every flag is fixed in the text, and what the runner sets every round is left out.
    assert (launch.unresolved_flags, launch.stripped, launch.model) == ((), (), None)
    assert (launch.env, launch.unresolved_env) == ({}, ())


def test_every_flag_of_the_example_is_one_the_recorded_help_lists():
    listed = {spelling for option in help_options(_HELP.read_text(encoding="utf-8")) for spelling in option.spellings}
    named = [arg for arg in _launch().args if is_flag(arg)]

    assert named == ["-ngl", "-fa", "-np", "-c", "--jinja"]
    assert set(named) <= listed


def test_the_how_to_page_shows_the_examples_launch_line():
    lines = [line for line in _SCRIPT.read_text(encoding="utf-8").splitlines() if line.startswith(_SERVER)]

    assert len(lines) == 1
    assert lines[0] in _HOW_TO.read_text(encoding="utf-8").splitlines()

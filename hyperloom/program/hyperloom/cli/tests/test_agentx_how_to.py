# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The AgentX how-to names only options ``hyperloom run`` parses, so a renamed or removed one fails here."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from hyperloom.cli.options import build_parser
from hyperloom_common.checkout import checkout_of

_HOW_TO = checkout_of(Path(__file__).resolve().parents[2]) / "docs" / "how-to" / "run-multibranch.md"
_FLAG = re.compile(r"(--[a-z][a-z0-9-]*)")


def _run_options() -> set[str]:
    commands = next(action for action in build_parser()._actions if isinstance(action, argparse._SubParsersAction))
    return {flag for action in commands.choices["run"]._actions for flag in action.option_strings}


def test_every_flag_the_agentx_section_names_is_an_option_of_run() -> None:
    section = _HOW_TO.read_text(encoding="utf-8").split("\n## An AgentX session\n")[1].split("\n## ")[0]
    named = set(_FLAG.findall(section))
    assert "--workload" in named
    assert named <= _run_options()

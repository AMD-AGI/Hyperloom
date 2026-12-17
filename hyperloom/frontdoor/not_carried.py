# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The answer of a command Hyperloom 2.0 does not have: one line that names where the command is, and exit code 2.

Two cases share the answer. A command 2.0 leaves out for good says so; a command 2.0 will carry and has not built
says "yet". Either way a script that calls it stops at once, with the way to get the command it wants. Where
Hyperloom 1.x has the command under another name, the line gives that name, so that the user finds the command in
the install the line points to.
"""

from __future__ import annotations

import sys

#: How to install the Hyperloom that has every 1.x command.
ONE_X = 'pip install "hyperloom-inference-optimizer<2"'
EXIT = 2
#: A command asked of ``hyperloom`` that Hyperloom 1.x has under another name: what was typed -> 1.x's command.
#: In 1.x a session of several branches, its last step and its review are ``hyperloom-multibranch``'s.
IN_ONE_X: dict[str, str] = {
    "hyperloom run": "hyperloom-multibranch run",
    "hyperloom final-only": "hyperloom-multibranch final-only",
    "hyperloom review": "hyperloom-multibranch review",
}


def line(command: str, *, yet: bool = False) -> str:
    """The one line for ``command``; ``yet`` when 2.0 will carry it and has not built it."""
    have = "does not have `%s` yet" if yet else "does not have `%s`"
    one_x = f"Hyperloom 1.x has it as `{IN_ONE_X[command]}`" if command in IN_ONE_X else "Hyperloom 1.x does"
    return f"Hyperloom 2.0 {have % command}; {one_x}: {ONE_X}"


def answer(command: str, *, yet: bool = False) -> int:
    """Print the line for ``command`` on stderr and return the exit code."""
    print(line(command, yet=yet), file=sys.stderr)
    return EXIT


# The console script of 1.x that has no code in the 2.0 tree. It takes the argv a console script is given and
# ignores it: there is nothing to forward it to.


def multibranch(argv: list[str] | None = None) -> int:
    return answer("hyperloom-multibranch")


__all__ = ["EXIT", "IN_ONE_X", "ONE_X", "answer", "line", "multibranch"]

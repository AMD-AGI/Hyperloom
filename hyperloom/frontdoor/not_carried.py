# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The answer of a command Hyperloom 2.0 does not have: one line that names where the command is, and exit code 2.

Two cases share the answer. A command 2.0 leaves out for good says so; a command 2.0 will carry and has not built
says "yet". Either way a script that calls it stops at once, with the way to get the command it wants.
"""

from __future__ import annotations

import sys

#: How to install the Hyperloom that has every 1.x command.
ONE_X = 'pip install "hyperloom-inference-optimizer<2"'
EXIT = 2


def line(command: str, *, yet: bool = False) -> str:
    """The one line for ``command``; ``yet`` when 2.0 will carry it and has not built it."""
    have = "does not have `%s` yet" if yet else "does not have `%s`"
    return f"Hyperloom 2.0 {have % command}; Hyperloom 1.x does: {ONE_X}"


def answer(command: str, *, yet: bool = False) -> int:
    """Print the line for ``command`` on stderr and return the exit code."""
    print(line(command, yet=yet), file=sys.stderr)
    return EXIT


# The console scripts of 1.x that have no code in the 2.0 tree. Each takes the argv a console script is given and
# ignores it: there is nothing to forward it to.


def multibranch(argv: list[str] | None = None) -> int:
    return answer("hyperloom-multibranch")


def kernelforge(argv: list[str] | None = None) -> int:
    return answer("kernelforge", yet=True)


def kb(argv: list[str] | None = None) -> int:
    return answer("hyperloom-kb", yet=True)


def kb_serve(argv: list[str] | None = None) -> int:
    return answer("hyperloom-kb-serve", yet=True)


def kb_collect(argv: list[str] | None = None) -> int:
    return answer("hyperloom-kb-collect", yet=True)


__all__ = ["EXIT", "ONE_X", "answer", "kb", "kb_collect", "kb_serve", "kernelforge", "line", "multibranch"]

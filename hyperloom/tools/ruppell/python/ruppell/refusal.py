# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a command raises when it cannot do what was asked, and knows why.

A refusal is not a crash: the input is wrong, missing or of another kind, and the message says which and what
to do. The command line prints it as one line, ``ruppell <command>: <message>``, and exits 2; a traceback is
kept for errors nobody foresaw (``RUPPELL_TRACEBACK=1`` shows one for a refusal too). docs/refusals.md lists
the messages.
"""

from __future__ import annotations


class Refusal(ValueError):
    """The command cannot do what was asked: the message says why, and what to do. A ValueError, so code that
    caught one before this class existed still does."""


class NoWork(Refusal):
    """A run's records hold no GPU kernel: there is nothing to build a database of. `ruppell check` still has
    something to say of such a run (an adapter that did not attach leaves one), so it tells this refusal apart."""


class MissingDependency(RuntimeError):
    """An optional dependency the command needs is not installed: the message names the install command."""

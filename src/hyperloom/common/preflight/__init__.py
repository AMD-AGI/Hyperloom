# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a run checks of its operator environment before it starts: the checkout's ``.env`` and the kernel-agent env
file loaded under the shell's own variables, the LLM credentials and endpoints, and the gateway's model catalog.

``hyperloom optimize`` and ``hyperloom-multibranch`` both run these, so they live below either entry point.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator


class PreflightRefused(Exception):
    """The operator environment cannot run a session; the message, worded for the operator, says why."""


@contextlib.contextmanager
def exit_on_refusal() -> Iterator[None]:
    """Turn a :class:`PreflightRefused` raised in the block into its message on stderr and exit code 2, which is how
    ``hyperloom optimize``'s preflight stops a launch."""
    try:
        yield
    except PreflightRefused as exc:
        print(exc, file=sys.stderr)
        sys.exit(2)

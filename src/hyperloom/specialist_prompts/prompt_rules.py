# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Rules the prompt of every agent with a shell states, whoever launches it."""

from __future__ import annotations

__all__ = ["BASH_KILL_SAFETY_PREAMBLE"]

# Forbids global process cleanup that could kill the optimizer's serving /
# benchmark process. Shared by bash-enabled specialist and leaf prompts.
BASH_KILL_SAFETY_PREAMBLE = (
    "Do NOT run global process cleanup. Never run `ps aux | grep ... | xargs "
    "kill`, `pgrep -f ... | xargs kill`, or `killall` — these can kill the "
    "optimizer's serving / benchmark process. Only manage processes you "
    "started yourself, by their own PID."
)

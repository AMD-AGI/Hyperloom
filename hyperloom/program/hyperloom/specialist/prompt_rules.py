# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shell and GPU lease rules for agent prompts."""

from __future__ import annotations

__all__ = ["BASH_KILL_SAFETY_PREAMBLE", "LONG_LEASE", "SHARED_LEASE"]

LONG_LEASE = ("up to 6 h, kept while its process runs", "go on with other work")
SHARED_LEASE = (
    "interruptible: the only GPU is borrowed between tests. While Forge runs, short slices renew up to "
    "max_lifetime_s only if no test waits. For forge-loop specifically, prepare its worktree first, then use "
    "dev_sandbox_start with forge_loop_args instead of a shell command: an array of fresh CLI options including "
    "--workspace and its absolute path below the lease root. Run it alone. When it yields, keep reading the same "
    "process number: the runtime resumes a verified checkpoint automatically within the original deadline. "
    "Releasing cancels it. Other commands do not resume; save progress and release promptly on a yield notice",
    "avoid submitting tests: any queued test, even your own, interrupts Forge",
)

# Forbids global process cleanup that could kill the session's serving /
# benchmark process. Shared by bash-enabled specialist and leaf prompts.
BASH_KILL_SAFETY_PREAMBLE = (
    "Do NOT run global process cleanup. Never run `ps aux | grep ... | xargs "
    "kill`, `pgrep -f ... | xargs kill`, or `killall` — these can kill the "
    "session's serving / benchmark process. Only manage processes you "
    "started yourself, by their own PID."
)

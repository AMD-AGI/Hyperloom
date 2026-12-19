# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of `ruppell run`'s choice of RCCL's channel events (cli._rccl_channel_events),
no GPU.

    PYTHONPATH=python python3 tests/test_rccl_channel_events_offline.py

Checks that on ROCm the events are off unless RUPPELL_NCCL_KERNEL_CH asks for them, with a note when
off by default and a warning naming the RCCL fix when asked for; and that an explicit 0 is quiet.
"""

import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from ruppell.cli import _rccl_channel_events

PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def main():
    env = {}
    line = _rccl_channel_events(env, "rocm")
    check(env.get("RUPPELL_NCCL_KERNEL_CH") == "0", "ROCm, not asked: the events are off")
    check(
        bool(line) and "off" in line and "RUPPELL_NCCL_KERNEL_CH=1" in line and "warning" not in line,
        f"ROCm, not asked: a note that says how to turn them on ({line!r})",
    )

    env = {"RUPPELL_NCCL_KERNEL_CH": "1"}
    line = _rccl_channel_events(env, "rocm")
    check(env["RUPPELL_NCCL_KERNEL_CH"] == "1", "ROCm, asked for: left on")
    check(
        bool(line) and line.startswith("ruppell run: warning:") and "ROCm/rccl#2194" in line,
        f"ROCm, asked for: a warning naming the fix ({line!r})",
    )

    env = {"RUPPELL_NCCL_KERNEL_CH": "0"}
    line = _rccl_channel_events(env, "rocm")
    check(env["RUPPELL_NCCL_KERNEL_CH"] == "0" and line is None, "ROCm, explicitly off: quiet")

    print(f"\nrccl channel events offline: {len(PASSED)} checks passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()

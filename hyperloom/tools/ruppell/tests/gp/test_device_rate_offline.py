# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the device service's rate for several ranks (the rate a multi-rank run defaults to), no GPU.

    PYTHONPATH=python python3 tests/gp/test_device_rate_offline.py

- `ruppell run` (gray_parrot.run_env) marks RUPPELL_DEVICE_COUNTERS's rate as defaulted when it fills it in, and not
  when the user gave one;
- api.lower_device_rate_for_ranks lowers the rate to DEVICE_RANKS_RATE_HZ only with more than one rank, the rate
  defaulted and the device service on; it asks the runtime once, and reports what the runtime answers;
- the vLLM adapter's _device_rate_for_ranks says so in one line, and nothing for one rank.
"""

import io
import os
import sys
from contextlib import redirect_stderr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

from ruppell import api
from ruppell.gray_parrot import run_env

PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def main():
    out = run_env({"RUPPELL_DEVICE_COUNTERS": "activity"}, "rocm")
    check(
        out.get("RUPPELL_DEVICE_COUNTERS") == "activity@1kHz" and out.get(api.DEVICE_RATE_DEFAULTED) == "1",
        "run_env: activity gets 1kHz and the defaulted mark",
    )
    out = run_env({"RUPPELL_DEVICE_COUNTERS": "activity@1kHz"}, "rocm")
    check(api.DEVICE_RATE_DEFAULTED not in out, "run_env: a rate the user gave is not marked")

    calls = []
    real = api.device_rate
    api.device_rate = lambda hz: calls.append(hz) or 1
    try:
        on = {"RUPPELL_DEVICE_COUNTERS": "activity@1kHz", api.DEVICE_RATE_DEFAULTED: "1"}
        check(
            api.lower_device_rate_for_ranks(2, on) == api.DEVICE_RANKS_RATE_HZ and calls == [100.0],
            "two ranks, rate defaulted: lowered to 100 Hz",
        )
        calls.clear()
        check(
            api.lower_device_rate_for_ranks(1, on) is None and calls == [], "one rank: unchanged, the runtime not asked"
        )
        given = {"RUPPELL_DEVICE_COUNTERS": "activity@1kHz"}
        check(api.lower_device_rate_for_ranks(4, given) is None and calls == [], "a rate given: unchanged")
        check(
            api.lower_device_rate_for_ranks(2, {api.DEVICE_RATE_DEFAULTED: "1"}) is None and calls == [],
            "no device service: unchanged",
        )
        api.device_rate = lambda hz: -1  # a runtime with no such call
        check(api.lower_device_rate_for_ranks(2, on) is None, "a runtime without the call: None")

        from ruppell.adapters.vllm import _device_rate_for_ranks

        api.device_rate = lambda hz: 1
        os.environ.update(on)
        err = io.StringIO()
        with redirect_stderr(err):
            _device_rate_for_ranks(2)
            _device_rate_for_ranks(1)
        lines = [x for x in err.getvalue().splitlines() if "device service" in x]
        check(len(lines) == 1 and "2 ranks, reading at 100 Hz" in lines[0], f"the adapter's line, once ({lines})")
    finally:
        api.device_rate = real
        for k in ("RUPPELL_DEVICE_COUNTERS", api.DEVICE_RATE_DEFAULTED):
            os.environ.pop(k, None)
    check(api.device_rate(100.0) == -1, "device_rate without an active runtime: -1")
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())

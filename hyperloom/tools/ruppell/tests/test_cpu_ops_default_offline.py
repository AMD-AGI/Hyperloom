# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the CPU op tree's default (on), no GPU, no torch.

    PYTHONPATH=python python3 tests/test_cpu_ops_default_offline.py

Checks, in a fresh interpreter per case, that:
- RUPPELL_CPU_OPS unset or 1 means ops with their inputs, `names` names only, and `0` or `off` off;
- on by default, a process that cannot record the tree (here: no tool loaded) runs without it, with one
  line on stderr that says why and how to turn it off;
- asked for (RUPPELL_CPU_OPS=1), the same process is refused;
- turned off, nothing is tried and nothing is said.
The tool's own switch (runtime/src/cpu_tree.h, env_on) reads the variable the same way.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(HERE, "..", "python"))

PASSED, FAILED = [], []
CASE = (
    "import sys; from ruppell import cpu_ops; print(cpu_ops.mode())\n"
    "try:\n    print(cpu_ops.start())\nexcept RuntimeError as e:\n    print('refused:', e)\n"
)


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def run(value):
    env = {k: v for k, v in os.environ.items() if k not in ("RUPPELL_CPU_OPS", "RUPPELL_TOOL_LIB")}
    env["PYTHONPATH"] = PYTHON_DIR
    if value is not None:
        env["RUPPELL_CPU_OPS"] = value
    r = subprocess.run([sys.executable, "-c", CASE], env=env, capture_output=True, text=True, timeout=60)
    return r.stdout.split("\n"), r.stderr


def main():
    for value, want in (
        (None, "inputs"),
        ("", "inputs"),
        ("1", "inputs"),
        ("names", "names"),
        ("0", "None"),
        ("off", "None"),
    ):
        out, _ = run(value)
        check(out[0] == want, f"RUPPELL_CPU_OPS={value!r}: mode {out[0]} (want {want})")
    out, err = run(None)
    check(out[1] == "False", f"on by default, no tool: runs without the tree ({out[1]})")
    check(
        "no CPU op tree" in err and "RUPPELL_CPU_OPS=0" in err and err.count("\n") == 1,
        f"on by default, no tool: one line on stderr ({err.strip()!r})",
    )
    out, err = run("1")
    check(out[1].startswith("refused:"), f"RUPPELL_CPU_OPS=1, no tool: refused ({out[1]})")
    out, err = run("0")
    check(out[1] == "False" and err == "", f"RUPPELL_CPU_OPS=0: off, silent ({out[1]}, {err!r})")
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()

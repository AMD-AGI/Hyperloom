# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the start-up hook's chain (python/ruppell/_rocm_early/sitecustomize.py), no GPU.

    PYTHONPATH=python python3 tests/test_rocm_early_offline.py

The hook shadows any other sitecustomize on the path and runs it afterwards. A host may put a hook of
its own on PYTHONPATH that chains the same way, the next one after its own directory, before or after
ours. Checks that, in both orders, each hook runs exactly once, and that the hook alone still runs once.

The host's hook writes a line to a log file. Ours, given a tool library that is not there, prints its
"early SDK initialization failed" line once per run, which counts its runs without a GPU.
"""

import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
EARLY = os.path.abspath(os.path.join(HERE, "..", "python", "ruppell", "_rocm_early"))
OURS = "early SDK initialization failed"

#: A host's hook, chaining the same way: the first sitecustomize after its own directory on sys.path.
HOST_HOOK = """
import importlib.util, os, sys
with open(os.environ["HOST_HOOK_LOG"], "a") as f:
    f.write("host\\n")
here = os.path.dirname(os.path.abspath(__file__))
paths = [os.path.abspath(p) if p else "" for p in sys.path]
for p in sys.path[paths.index(here) + 1:]:
    f = os.path.join(p, "sitecustomize.py") if p else ""
    if f and os.path.isfile(f) and os.path.abspath(p) != here:
        spec = importlib.util.spec_from_file_location("_host_shadowed_sitecustomize", f)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
        break
"""

PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def runs(pythonpath, log):
    """The (host, ours) run counts of a Python start with ``pythonpath``."""
    open(log, "w").close()
    env = {k: v for k, v in os.environ.items() if k not in ("ROCPROFILER_LIBRARY_CTOR", "RUPPELL_ROCM_EARLY_INIT")}
    env.update(
        PYTHONPATH=os.pathsep.join(pythonpath),
        HOST_HOOK_LOG=log,
        RUPPELL_TOOL_LIB=os.path.join(os.path.dirname(log), "no-such-tool.so"),
    )
    p = subprocess.run([sys.executable, "-c", "pass"], env=env, capture_output=True, text=True, timeout=60)
    with open(log) as f:
        return f.read().count("host"), p.stderr.count(OURS)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        host = os.path.join(tmp, "host")
        os.makedirs(host)
        with open(os.path.join(host, "sitecustomize.py"), "w") as f:
            f.write(HOST_HOOK)
        log = os.path.join(tmp, "log")
        check(runs([EARLY, host], log) == (1, 1), "ours first, then the host's: each runs once")
        check(runs([host, EARLY], log) == (1, 1), "the host's first, then ours: each runs once")
        check(runs([EARLY], log) == (0, 1), "ours alone runs once")
        check(runs([host], log) == (1, 0), "the host's alone runs once, and ours not at all")
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())

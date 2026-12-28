#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Every offline test, in one command. No GPU.

    python3 tests/run_offline.py                      every tests/test_*.py and tests/gp/test_*.py
    python3 tests/run_offline.py tests/test_db_offline.py tests/gp/test_gp_offline.py
    python3 tests/run_offline.py --jobs 4 --logs /tmp/ruppell-tests

Each test is a script that exits non-zero on a failure. This runs each in its own process, from the
repository's root, with the tree's `python` directory on PYTHONPATH and nothing of ruppell's in the
environment. It prints one line a file, and for a failed one the end of its output; the whole output of
each is kept in --logs. It exits 0 only when every file passed.

What the tests need is in tests/README.md: numpy, duckdb, pyarrow, yaml and a CPU torch.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def tests() -> list:
    """Every offline test file, relative to the repository's root."""
    found = sorted(glob.glob(os.path.join(HERE, "test_*.py"))) + sorted(
        glob.glob(os.path.join(HERE, "gp", "test_*.py"))
    )
    return [os.path.relpath(p, REPO).replace(os.sep, "/") for p in found]


def run(test: str, logs: str, timeout: float, under: tuple = (), cwd: str = REPO) -> tuple:
    """(test, exit status, seconds, the end of its output).

    `under` is put between the interpreter and the test, and `cwd` is where the process starts: a session
    that measures coverage runs a test under tests/under_coverage.py, from the directory it counts paths from."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUPPELL_") and k != "PYTHONPATH"}
    env["PYTHONPATH"] = os.path.join(REPO, "python")
    log = os.path.join(logs, test.replace("/", "_") + ".log")
    start = time.time()
    with open(log, "w") as f:
        try:
            rc = subprocess.run(
                [sys.executable, *under, test],
                cwd=cwd,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                timeout=timeout,
            ).returncode
        except subprocess.TimeoutExpired:
            rc = -1
            f.write(f"\n[run_offline] no result after {timeout:.0f} s: stopped\n")
    with open(log, errors="replace") as f:
        tail = [ln.rstrip() for ln in f.read().splitlines() if ln.strip()][-12:]
    return test, rc, time.time() - start, tail


def main() -> int:
    ap = argparse.ArgumentParser(description="ruppell's offline tests, in one command")
    ap.add_argument("tests", nargs="*", help="test files (default: every tests/test_*.py and tests/gp/test_*.py)")
    ap.add_argument("--jobs", type=int, default=1, help="tests at once (default 1)")
    ap.add_argument("--logs", help="where each test's whole output goes (default: a new temporary directory)")
    ap.add_argument("--timeout", type=float, default=1500.0, help="seconds a test may take (default 1500)")
    ap.add_argument("--list", action="store_true", help="print the test files and run nothing")
    a = ap.parse_args()
    chosen = [t.replace(os.sep, "/") for t in a.tests] or tests()
    if a.list:
        print("\n".join(chosen))
        return 0
    missing = [t for t in chosen if not os.path.isfile(os.path.join(REPO, t))]
    if missing:
        print(
            f"run_offline: no such test: {', '.join(missing)} (paths are from the repository's root)", file=sys.stderr
        )
        return 2
    logs = a.logs or tempfile.mkdtemp(prefix="ruppell-tests-")
    os.makedirs(logs, exist_ok=True)
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        for test, rc, took, tail in pool.map(lambda t: run(t, logs, a.timeout), chosen):
            if rc == 0:
                print(f"ok   {took:4.0f}s {test}", flush=True)
            else:
                failed.append(test)
                print(f"FAIL {took:4.0f}s {test} (exit status {rc})", flush=True)
                for ln in tail:
                    print(f"       {ln[:300]}", flush=True)
    if failed:
        print(f"\n{len(failed)} of {len(chosen)} failed: {' '.join(failed)}\nlogs: {logs}")
        return 1
    print(f"\n{len(chosen)} passed\nlogs: {logs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

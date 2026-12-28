# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the SGLang adapter's SIGTERM flush, no GPU.

    PYTHONPATH=python python3 tests/test_sglang_sigterm_offline.py

A host that stops an SGLang server with a SIGTERM to its whole process group signals each scheduler
directly; SGLang's scheduler sets no handler, so it died before its graceful exit and its records read
incomplete. Each traced scheduler now handles SIGTERM itself. In a process standing in
for one (the adapter in active mode, the flush recorded instead of written), checks that:
- a SIGTERM flushes once, marked complete, and the process still dies of SIGTERM;
- a Python handler set before ours still runs after the flush, and decides how the process ends;
- RUPPELL_SGLANG_SIGTERM_FLUSH=0 leaves SIGTERM alone: no flush;
- after the graceful exit's flush, a SIGTERM does not flush again;
- a handler reset after install (SIG_DFL, as some code run after load_model left it on MI350X) is
  taken back by the scheduler's loop, once, and a SIGTERM then flushes; the install and the flush are logged.
"""

import os
import signal
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(HERE, "..", "python"))

SCHEDULER = r"""
import os, signal, sys, time
log, case = sys.argv[1], sys.argv[2]
def say(what):
    with open(log, "a") as f:
        f.write(what + "\n")
import ruppell
from ruppell.adapters import sglang as adapter
from ruppell.adapters.vllm import collectives
ruppell.flush = lambda complete=False: say(f"flush complete={complete}")
collectives.flush_timing = lambda: None
adapter._close_open = lambda: None
adapter._state["mode"] = "active"
if case == "prior":
    signal.signal(signal.SIGTERM, lambda s, f: (say("prior"), sys.exit(3)))
adapter._handle_sigterm()
if case == "graceful":
    adapter._final_flush()  # release_host_resources' flush
if case == "replaced":  # code run after load_model resets SIGTERM; the scheduler's loop takes it back
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    adapter._keep_sigterm()
    adapter._keep_sigterm()  # once taken back, a lookup and nothing more
os.kill(os.getpid(), signal.SIGTERM)
time.sleep(5)
say("survived")
"""

PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def run(case, tmp, **env):
    log = os.path.join(tmp, f"{case}.log")
    open(log, "w").close()
    p = subprocess.run(
        [sys.executable, "-c", SCHEDULER, log, case],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": PYTHON_DIR, **env},
    )
    with open(log) as f:
        return p.returncode, f.read().split("\n")[:-1], p.stderr


def main():
    with tempfile.TemporaryDirectory() as tmp:
        rc, said, err = run("default", tmp)
        check(
            rc == -signal.SIGTERM and said == ["flush complete=True"],
            f"a SIGTERM flushes once, marked complete, and the process dies of it (rc {rc}, {said}, {err[-200:]})",
        )
        rc, said, _ = run("prior", tmp)
        check(
            rc == 3 and said == ["flush complete=True", "prior"],
            f"a handler set before runs after the flush ({rc}, {said})",
        )
        rc, said, _ = run("off", tmp, RUPPELL_SGLANG_SIGTERM_FLUSH="0")
        check(
            rc == -signal.SIGTERM and said == [], f"RUPPELL_SGLANG_SIGTERM_FLUSH=0: SIGTERM left alone ({rc}, {said})"
        )
        rc, said, _ = run("graceful", tmp)
        check(
            rc == -signal.SIGTERM and said == ["flush complete=True"],
            f"after the graceful flush, no second one ({said})",
        )
        rc, said, err = run("replaced", tmp)
        check(
            rc == -signal.SIGTERM and said == ["flush complete=True"] and err.count("taken back") == 1,
            f"a handler reset after install is taken back by the scheduler's loop, and flushes ({rc}, {said})",
        )
        check(
            "SIGTERM handled" in err and "SIGTERM: flushed, records complete" in err,
            "the install and the flush are logged",
        )
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())

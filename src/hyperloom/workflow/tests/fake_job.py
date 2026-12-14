# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A job on a fake node, for the runner's tests: a local process that the spec's launch line starts.

It records every launch, says when a node got two jobs at once, sleeps, and leaves ``result.json`` in its folder:
a value for a ``work`` or a ``close`` job, a tree for a ``prepare``. ``--fail`` names the points whose job fails,
``--no-tree`` makes a prepare leave no tree, and ``--hand-over N`` makes a job end with 75 its first N runs, as
one that hands itself over at its hand-off time.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=("work", "close", "prepare"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--point", default="")
    ap.add_argument("--shared", required=True, help="where the launches and the busy nodes are recorded")
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--value", type=float, default=1.0)
    ap.add_argument("--fail", nargs="*", default=[])
    ap.add_argument("--no-tree", action="store_true")
    ap.add_argument("--ignore-term", action="store_true", help="a job that does not end on SIGTERM")
    ap.add_argument("--hand-over", type=int, default=0, help="how many runs of this job end with 75 first")
    a = ap.parse_args()
    out, node, shared = Path(a.out), os.environ.get("FAKE_NODE", "?"), Path(a.shared)
    shared.mkdir(parents=True, exist_ok=True)
    with open(shared / "launches.log", "a") as f:
        f.write(f"{out.name} {node} {time.time():.3f}\n")
    if a.ignore_term:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a stopped job still frees its fake node
    # A stop that came between taking the node and the `try` below would leave the node taken for good: the signal
    # is held back for those few lines, and is delivered inside the `try`, whose `finally` frees the node.
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    busy = shared / f"{node}.busy"
    try:
        fd = os.open(busy, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, out.name.encode())
        os.close(fd)
    except FileExistsError:
        with open(shared / "violations.log", "a") as f:
            f.write(f"{out.name} started on {node} while {busy.read_text()} ran there\n")
        busy = None
    try:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        time.sleep(a.sleep)
        runs = shared / f"{out.name}.runs"
        ran = int(runs.read_text()) if runs.is_file() else 0
        runs.write_text(str(ran + 1))
        if ran < a.hand_over:  # its part of the work is done, and the job is not: its next run carries it on
            return 75
        if a.kind != "prepare" and a.point in a.fail:
            return 1
        if a.kind == "prepare":
            result = {} if a.no_tree else {"tree": "merged"}
        else:
            result = {"value": a.value, "kind": a.kind, "saw_note": (out / "note.json").is_file()}
        (out / "result.json.tmp").write_text(json.dumps(result))
        os.replace(out / "result.json.tmp", out / "result.json")
    finally:
        if busy is not None:
            busy.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

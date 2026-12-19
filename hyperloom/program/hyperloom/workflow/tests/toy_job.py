# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A job for the tests of the planner of fixed steps: a module whose ``main(argv)`` takes ``<kind> --config FILE
--out DIR``, as that planner calls the job a spec names.

Each run adds a line to the file its config names (``log``): the step's folder, and the process that ran it. Its
kinds:

- ``say`` leaves the config's ``say`` as its ``status``, the config's ``more`` as further keys and the folder of
  the step it needs, and ends with the config's ``code`` (0 without one). With the config's ``raw`` it leaves that
  text as its result file instead, as it stands;
- ``hand`` ends with 75 its first runs (the config's ``times``), as a job that hands itself over at its hand-off
  time, and with 0 after them;
- ``wait`` leaves ``ready`` in its folder and waits for the file the config names (``until``). A SIGTERM ends it
  in its own way: a moment later, with 7. With no file after the config's ``most`` seconds (120 without one) it
  gives up, with 9.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path


def _leave(out: Path, result: dict) -> None:
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")


def _hand(config: dict, out: Path) -> int:
    runs = out / "runs"
    ran = int(runs.read_text()) if runs.is_file() else 0
    runs.write_text(str(ran + 1))
    print(f"run {ran + 1} of the job", flush=True)
    if ran < int(config.get("times", 1)):  # its part of the work is done, and the job is not
        return 75
    _leave(out, {"status": f"ended in run {ran + 1}"})
    return 0


def _wait(config: dict, out: Path) -> int:
    stopped: list[int] = []
    signal.signal(signal.SIGTERM, lambda number, _frame: stopped.append(number))
    (out / "ready").write_text("")
    until, turns = Path(config["until"]), int(config.get("most", 120) / 0.01)
    while not until.exists() and not stopped and turns:
        time.sleep(0.01)
        turns -= 1
    if not turns:  # nobody wrote the file: a test that failed leaves no job behind
        _leave(out, {"status": "gave up"})
        return 9
    if not stopped:
        _leave(out, {"status": "waited"})
        return 0
    time.sleep(0.2)  # what it was in is brought to an end first: the shell that runs it must still be there after
    _leave(out, {"status": "stopped"})
    return 7


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("say", "hand", "wait"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    config, out = json.loads(Path(a.config).read_text(encoding="utf-8")), Path(a.out)
    with open(config["log"], "a", encoding="utf-8") as log:
        log.write(f"{out.name} {os.getpid()}\n")
    if a.kind == "hand":
        return _hand(config, out)
    if a.kind == "wait":
        return _wait(config, out)
    if "raw" in config:  # the result's text as it stands: JSON that is no object, or no JSON at all
        (out / "result.json").write_text(str(config["raw"]), encoding="utf-8")
    else:
        _leave(out, {"status": config.get("say", ""), **config.get("more", {}), "needed": config.get("_needs")})
    return int(config.get("code", 0))


if __name__ == "__main__":
    sys.exit(main())

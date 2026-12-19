# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Run one test script with its lines counted, for a pytest session that measures coverage (tests/conftest.py).

    python under_coverage.py DATA_FILE CONFIG_FILE SOURCES TEST

It is started in the directory the session counts paths from. DATA_FILE is the session's data file, beside
which this run writes one of its own for the session to take in at its end; CONFIG_FILE is the session's
settings file, or an empty word; SOURCES is what the session measures, as one word with the path separator
between the entries, or an empty word; TEST is the script, by its path from this tree's root.

The script then runs as `tests/run_offline.py` runs it: from this tree's root, as the main program.
"""

from __future__ import annotations

import os
import runpy
import sys

import coverage

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def main(argv: list) -> int:
    data_file, config_file, sources, test = argv
    counted = coverage.Coverage(
        data_file=data_file,
        data_suffix=True,
        config_file=config_file or False,
        source=sources.split(os.pathsep) if sources else None,
    )
    counted.start()
    status = 0
    try:
        os.chdir(REPO)
        script = os.path.join(REPO, test)
        sys.argv = [test]
        sys.path.insert(0, os.path.dirname(script))
        runpy.run_path(script, run_name="__main__")
    except SystemExit as stop:
        status = stop.code if isinstance(stop.code, int) else int(bool(stop.code))
    finally:
        counted.stop()
        counted.save()
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

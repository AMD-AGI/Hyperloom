# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Write the stacks of a test run's process once a test has kept it for five minutes, its teardown included.

pytest's own ``faulthandler_timeout`` stops its timer once the test has failed, and a teardown that never ends comes
after that, so this starts the timer again. Each process writes to a file of its own, ``pytest-stacks.<worker>.txt``,
under the name of the test: several that are stuck would write into each other's lines in the log.
"""

from __future__ import annotations

import faulthandler
import os

import pytest

#: Longer than any test of the suite takes (the longest under three minutes).
SECONDS = 300.0


class _Stacks:
    def __init__(self, process: str) -> None:
        self._process = process
        self._file = open(f"pytest-stacks.{process}.txt", "w", encoding="utf-8")
        self._kept = self._named = 0

    def pytest_runtest_logstart(self, nodeid: str) -> None:
        size = os.fstat(self._file.fileno()).st_size
        if size > self._named:
            self._kept = size  # the test before this one left its stacks
        self._file.seek(self._kept)
        self._file.truncate()
        self._file.write(f"== {self._process}: {nodeid}\n")
        self._file.flush()
        self._named = self._file.tell()
        self._start()

    def pytest_exception_interact(self) -> None:
        self._start()

    def pytest_unconfigure(self) -> None:
        faulthandler.cancel_dump_traceback_later()
        self._file.close()

    def _start(self) -> None:
        faulthandler.dump_traceback_later(SECONDS, file=self._file)


def pytest_configure(config: pytest.Config) -> None:
    worker = getattr(config, "workerinput", {"workerid": "controller"})["workerid"]
    config.pluginmanager.register(_Stacks(worker))

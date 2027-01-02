# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A test that keeps a run for too long leaves its name and its stacks, wherever in the test it is."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TESTS = """
import time

import pytest


@pytest.fixture
def slow_to_leave():
    yield
    time.sleep(1.5)


def test_quick():
    pass


def test_slow_itself():
    time.sleep(1.5)


def test_failed_and_slow_to_leave(slow_to_leave):
    assert False


def test_quick_again():
    pass
"""


@pytest.mark.parametrize(("workers", "process"), [((), "controller"), (("-n", "1"), "gw0")])
def test_a_slow_test_and_a_slow_teardown_of_a_failed_one_leave_their_stacks(tmp_path, workers, process):
    (tmp_path / "test_slow.py").write_text(TESTS, encoding="utf-8")
    (tmp_path / "conftest.py").write_text(
        "from scripts import ci_stacks\n\nci_stacks.SECONDS = 0.5\n", encoding="utf-8"
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith(("COVERAGE", "COV_CORE", "PYTEST_"))}
    env.update(PYTHONPATH=str(ROOT), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    command = [sys.executable, "-m", "pytest", "-p", "scripts.ci_stacks", "-p", "xdist.plugin", *workers]
    run = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert "1 failed, 3 passed" in run.stdout, run.stdout + run.stderr

    left = (tmp_path / f"pytest-stacks.{process}.txt").read_text(encoding="utf-8").split("== ")[1:]

    assert [part.split("\n", 1)[0] for part in left] == [
        f"{process}: test_slow.py::test_slow_itself",
        f"{process}: test_slow.py::test_failed_and_slow_to_leave",
        f"{process}: test_slow.py::test_quick_again",
    ]
    assert "in test_slow_itself" in left[0] and "in slow_to_leave" in left[1]
    assert "most recent call first" not in left[2]

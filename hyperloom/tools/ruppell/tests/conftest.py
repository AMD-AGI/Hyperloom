# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How pytest takes the tests of this folder.

Each `test_*.py` here is a script. Run, it makes its checks, prints a line for each, and exits non-zero when one
failed. `tests/run_offline.py` runs each in a process of its own, with this tree's `python` directory on the path
and nothing of ruppell's in the environment: the scripts put stand-in modules in place and set the package's
state, so two of them do not share a process.

pytest finds the same files by their names. Left to itself it would import each as a module: three run their
checks when they are imported, most define no test function, and every one imports the package. So this file
says what a script is to pytest: one test, the script run as `run_offline.py` runs it, passed when it exits 0.
pytest imports none of them.

A script whose needs are not installed is skipped with its reason, and is not run.

When the session measures coverage, a script's process is measured with it: the script runs under
`under_coverage.py`, which writes its data beside the session's, with paths counted from where the session
counts them. The session takes that data in at its end, so the package's lines that the scripts run are counted
as the lines a test function runs are.
"""

from __future__ import annotations

import importlib.util
import os
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TIMEOUT_S = 1500.0
LAUNCHER = os.path.join(HERE, "under_coverage.py")

DATABASE = ("duckdb", "pyarrow")
#: What a script needs beyond numpy, by its path from this folder. tests/README.md says the same in words.
NEEDS = {
    "gp/test_gp_activity_offline.py": DATABASE,
    "gp/test_gp_derived_offline.py": DATABASE,
    "gp/test_gp_offline.py": DATABASE,
    "test_birdeye_offline.py": DATABASE,
    "test_check_first_offline.py": DATABASE,
    "test_check_offline.py": DATABASE,
    "test_collectives_offline.py": DATABASE,
    "test_copies_offline.py": DATABASE,
    "test_db_offline.py": DATABASE,
    "test_export_window_offline.py": DATABASE,
    "test_hosts_contract_offline.py": DATABASE,
    "test_installed_offline.py": DATABASE,
    "test_offline.py": DATABASE,
    "test_phases_offline.py": DATABASE,
    "test_profile_offline.py": DATABASE,
    "test_ranges_offline.py": DATABASE,
    "test_refusals_offline.py": DATABASE,
    "test_sglang_adapter_offline.py": ("torch",),
    "test_sliced_part_offline.py": ("pyarrow",),
    "test_torch_profiler_offline.py": ("torch",),
    "test_view.py": DATABASE,
    "test_view_agent_offline.py": DATABASE,
    "test_view_db_offline.py": DATABASE,
}
ALWAYS = ("numpy",)


def _runner():
    """`run_offline.py`, loaded by its path: its `run` is the one definition of how a script is run."""
    spec = importlib.util.spec_from_file_location("ruppell_run_offline", os.path.join(HERE, "run_offline.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _measured(config) -> dict:
    """How a script's process is started when this session measures coverage: what goes before the script on
    the command line, and the directory to start in. Empty when the session does not measure."""
    try:
        import coverage
    except ImportError:
        return {}
    session = coverage.Coverage.current()
    if session is None:
        return {}
    settings = session.config
    sources = os.pathsep.join(settings.source or ())
    under = (LAUNCHER, settings.data_file, str(settings.config_file or ""), sources)
    return {"under": under, "cwd": str(config.invocation_params.dir)}


class ScriptFailed(Exception):
    """A script exited non-zero. The text is its exit status and the end of its output."""


class Script(pytest.File):
    """A test script, as pytest's collector: it holds one test and is never imported."""

    def collect(self):
        yield ScriptRun.from_parent(self, name="script")


class ScriptRun(pytest.Item):
    """One run of a script in a process of its own."""

    def runtest(self):
        here = os.path.relpath(str(self.path), HERE).replace(os.sep, "/")
        missing = [name for name in (*ALWAYS, *NEEDS.get(here, ())) if importlib.util.find_spec(name) is None]
        if missing:
            pytest.skip(f"needs {', '.join(missing)}")
        test = os.path.relpath(str(self.path), REPO).replace(os.sep, "/")
        with tempfile.TemporaryDirectory(prefix="ruppell-tests-") as logs:
            _test, status, _seconds, tail = _runner().run(test, logs, TIMEOUT_S, **_measured(self.config))
        if status:
            raise ScriptFailed("\n".join([f"{test} exited {status}", *tail]))

    def repr_failure(self, excinfo, style=None):
        if isinstance(excinfo.value, ScriptFailed):
            return str(excinfo.value)
        return super().repr_failure(excinfo, style)

    def reportinfo(self):
        return self.path, None, self.path.name


def pytest_pycollect_makemodule(module_path, parent):
    """Every `test_*.py` below this folder is a script, not a module of test functions."""
    if module_path.name.startswith("test_"):
        return Script.from_parent(parent, path=module_path)
    return None

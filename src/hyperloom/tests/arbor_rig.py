# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fakes for the tests of Arbor's adapter (:mod:`hyperloom.specialist.arbor_adapter`): a fake Arbor checkout, run by
the fakes of the agent rig (:mod:`agent_rig`), the adapter as the one this install has, and the real engine a test
that runs one finds, or is skipped without."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import pytest

import hyperloom
from hyperloom.specialist import component_agent
from hyperloom.specialist.arbor_adapter import ADAPTER, ARBOR_PYTHON, COMPONENT_MODULE, SETTINGS_ENV
from hyperloom.tests.agent_rig import (
    COMPONENT_AGENT,
    CONFIG_FILE,
    FAKE_DIRECTIONS,
    FAKE_MAIN,
    Component,
    _committed,
    _write,
)

#: What an Arbor checkout needs for the adapter: its markers and the serving pack's validator.
CHECKOUT_FILES = {
    "arbor/__init__.py": "",
    "arbor/__main__.py": FAKE_MAIN,
    "arbor/component.py": "# component mode\n",
    "arbor/directions.py": FAKE_DIRECTIONS,
    "docs/hosts.md": "# Running Arbor inside a host (component mode)\n",
    "packs/serving/pack.yaml": "name: serving\n",
    "packs/serving/validator/bench.sh": "#!/usr/bin/env bash\n",
    "packs/serving/validator/correctness.sh": "#!/usr/bin/env bash\n",
}


#: Arbor main 1fa2069's arbor/component.py, as far as the adapter reads it: its component keys, "review" among them.
GATED_COMPONENT = (
    'BLOCK_KEYS = ("host", "deadline", "seconds", "notes", "bench_command", "outbox", "phase_minutes",\n'
    '              "root", "plan", "stop_at", "profile", "review")\n'
    'REVIEW_BY = ("host",)\n'
)


LAUNCH = f"{ARBOR_PYTHON} -m arbor run --config {CONFIG_FILE}"
REASONS = ["component.plan[0]: m-attn: no title", "component mode needs a deadline"]

#: The variable that names a checkout of the real engine, for the tests that run one.
ENGINE_ROOT_ENV = "HYPERLOOM_TEST_ENGINE_ROOT"
#: Set for an interpreter a test runs in the real engine's checkout, which is not the test's to write: it leaves no
#: bytecode there.
NO_BYTECODE_ENV = "PYTHONDONTWRITEBYTECODE"


def _arbor_repo(tmp_path: Path, agent: Component = Component(), refuse: tuple[str, ...] = ()) -> Path:
    """A fake Arbor's repository, run as :data:`FAKE_MAIN` says."""

    plan = json.dumps({**asdict(agent), "refuse": list(refuse)})
    files = {**CHECKOUT_FILES, "component.py": COMPONENT_AGENT, "fake-plan.json": plan}
    return _committed(_write(tmp_path / "arbor-repo", files))


def install_arbor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make Arbor's adapter the one this install has, for one test, whatever entry points the environment the test
    runs in was installed with."""

    monkeypatch.setattr(component_agent, "installed", lambda: (ADAPTER,))


def engine_root() -> Path | None:
    """The checkout of the real engine: the one :data:`ENGINE_ROOT_ENV` names, then the repository's own ``arbor``
    directory, the first of them that holds the engine's component module; ``None`` when neither does."""

    named = os.environ.get(ENGINE_ROOT_ENV, "").strip()
    places = [*([Path(named)] if named else []), Path(hyperloom.__file__).resolve().parents[2] / "arbor"]
    return next((place for place in places if (place / COMPONENT_MODULE).is_file()), None)


def real_engine() -> Path:
    """:func:`engine_root`, the test that asks skipped where there is none. A test asks where its checks against the
    engine begin, so what it holds of the adapter alone has run by then."""

    root = engine_root()
    if root is None:
        pytest.skip(f"no checkout of the engine: {ENGINE_ROOT_ENV} names none and the repository holds none")
    return root


def engine_python(script: str, *argv: str, given: object = None) -> str:
    """What ``script`` prints, run by this interpreter in the real engine's checkout (:func:`real_engine`), whose
    package it imports, with ``argv``, ``given`` as JSON on its input, and no settings file of the user running it;
    it writes no bytecode into that checkout."""

    run = subprocess.run(
        [sys.executable, "-c", script, *argv],
        input=json.dumps(given),
        cwd=real_engine(),
        env={**os.environ, SETTINGS_ENV: os.devnull, NO_BYTECODE_ENV: "1"},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    return run.stdout


def engine_config_errors(config: Mapping[str, object]) -> list[str]:
    """What the real engine's own config check (arbor/component.py's ``config_errors``) refuses ``config`` for."""

    script = (
        "import json, sys; from arbor import component;"
        " print(json.dumps(component.config_errors(json.load(sys.stdin))))"
    )
    return json.loads(engine_python(script, given=config))

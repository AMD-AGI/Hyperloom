# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The sessions the Inspector's tests read, written by the modules that write real ones.

``ran_session`` is one ``hyperloom run`` session run to its end on the skeleton's stage
(:mod:`hyperloom.tests.test_skeleton`): ``b01`` commits and asks for forks, ``b02`` commits and then holds a
claim and a process. It is run once and shared, so a test that changes it works on :func:`copy_of` it. The blackboard
alone comes from :func:`~hyperloom.blackboard.tests.sessions.scripted_session`.

A live watcher samples the host through ``amd-smi``; every test here reads a machine with no GPU tool that answers
(:mod:`hyperloom.measure.tests.gpu_free_host`), and one about the samples fakes them.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

from hyperloom.measure.tests.gpu_free_host import (  # noqa: F401  (autouse fixture)
    TEST_SCRATCH_ENV,
    machine_without_readable_gpus,
)
from hyperloom.tests.test_skeleton import _script, _stage

FAKE_KEY = "sk-ant-api03-" + "x" * 40
# Split so the secret scanner (gitleaks' generic-api-key rule) does not take the fixtures that use it for real keys.
FAKE_SECRET = "abcd1234" + "efgh5678"


@pytest.fixture(scope="session")
def ran_session(tmp_path_factory: pytest.TempPathFactory) -> Path:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(TEST_SCRATCH_ENV, str(tmp_path_factory.mktemp("scratch")))
        stage = _stage(tmp_path_factory.mktemp("run"))
        _script(stage)
        asyncio.run(stage.run())
    return stage.layout.root


def copy_of(session: Path, into: Path) -> Path:
    """A copy of *session* below *into*, with its files' times."""
    return Path(shutil.copytree(session, into / session.name, symlinks=True))

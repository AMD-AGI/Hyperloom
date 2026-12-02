# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Both toolbox builders over plain values, for the tests of what a builder's options and host environment wire up."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hyperloom.measure.tests.hosted_fixtures import point_yaml, spec_context
from hyperloom.measure.tests.test_hosted_real_runner import _point
from hyperloom_multibranch.contracts.toolbox import WorkloadKind
from hyperloom_multibranch.toolbox import local_hosted
from hyperloom_multibranch.toolbox.hosted_toolbox import HostedOptions, HostedToolbox, build_hosted_toolbox
from hyperloom_multibranch.toolbox.local_hosted import (
    LocalHostedToolbox,
    LocalOptions,
    LocalSession,
    build_local_toolbox,
)
from hyperloom_multibranch.toolbox.queue import QueuePolicy
from hyperloom_multibranch.toolbox.tests.helpers import IMAGE, FakeRepo, lineage_blackboard
from hyperloom_multibranch.toolbox.tests.test_hosted_executor import PointPlanner
from hyperloom_multibranch.toolbox.tests.test_hosted_toolbox import _inputs
from hyperloom_multibranch.toolbox.toolbox import AcceptanceSetup

_RUNNER = "runner-1"


@pytest.fixture
def nothing_may_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """A build that makes the sandbox provider or starts the backend before it has refused fails the test it is in."""

    def started(*args: object, **kwargs: object) -> None:
        raise AssertionError("the provider or the backend was made before the prompt set was checked")

    monkeypatch.setattr(local_hosted, "LocalSandboxProvider", started)
    monkeypatch.setattr(local_hosted, "started_backend", started)


def _acceptance(tmp_path: Path, **fields: Any) -> AcceptanceSetup:
    return AcceptanceSetup(FakeRepo(), PointPlanner(_point(tmp_path)), IMAGE, WorkloadKind.AGENTX, **fields)


def _local(tmp_path: Path, acceptance: AcceptanceSetup | None = None, **options: Any) -> LocalHostedToolbox:
    session = tmp_path / "session"
    spec = spec_context(tmp_path, blob_root=str(session / "hosted" / "blobs"))
    return build_local_toolbox(
        LocalSession(session, "run-1", range(8)),
        lineage_blackboard(tmp_path / "blackboard"),
        acceptance or _acceptance(tmp_path),
        spec,
        options=LocalOptions(
            policy=QueuePolicy(per_branch_k=2, global_concurrency=64), poll_interval_sec=0.1, **options
        ),
    )


async def _built(
    tmp_path: Path, acceptance: AcceptanceSetup | None = None, **options: Any
) -> tuple[LocalHostedToolbox, dict[str, str]]:
    """A toolbox built with ``options``, its facts read and closed: ``(toolbox, what a branch sandbox gets)``."""
    toolbox = _local(tmp_path, acceptance, **options)
    try:
        branch_env = dict((await toolbox.lease_branch_sandbox("branch-1", 1)).env)
    finally:
        await toolbox.close()
    return toolbox, branch_env


def _runner_env(toolbox: LocalHostedToolbox) -> dict[str, str]:
    return dict(toolbox.provider._templates[_RUNNER].envs)


def _hosted(
    tmp_path: Path, acceptance: AcceptanceSetup | None = None, options: HostedOptions | None = None
) -> HostedToolbox:
    """The hosted toolbox over plain values; no service is reached until it starts."""
    point = point_yaml(tmp_path, "planned.yaml")
    return build_hosted_toolbox(
        _inputs(None, tmp_path),
        lineage_blackboard(tmp_path / "blackboard"),
        acceptance or AcceptanceSetup(FakeRepo(), PointPlanner(point), IMAGE, WorkloadKind.AGENTX),
        spec_context(tmp_path),
        options=options or HostedOptions(policy=QueuePolicy(per_branch_k=2, global_concurrency=64)),
    )

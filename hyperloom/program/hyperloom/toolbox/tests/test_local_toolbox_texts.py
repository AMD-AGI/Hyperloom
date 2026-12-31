# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the local toolbox leaves and says, word for word: where its files are below the session directory, which
variable wins where two sources name it, what it logs of the cards it takes back, and how a node's request reads."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom.blackboard import LocalBlackboard
from hyperloom.measure import local_templates
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.measure.runner.cache_layout import CACHE_ENV
from hyperloom.measure.runner.jit import JIT_CACHE_ENV
from hyperloom.measure.tests.hosted_fixtures import spec_context
from hyperloom.measure.user_tree import USER_TREE_ENV
from hyperloom.rounds.suite.rounds import SERVER_CPUS_ENV
from hyperloom.sandbox.card_occupancy import CARD_GUARD_ENV
from hyperloom.sandbox.gpu_pool import GpuPool
from hyperloom.sandbox.local import CARD_RELEASE_WAIT_SEC
from hyperloom.toolbox import local_hosted
from hyperloom.toolbox.local_hosted import LocalHostedToolbox, aiter_builds_missing, max_parallel_tests
from hyperloom.toolbox.node_check import NodeRequest
from hyperloom.toolbox.tests import option_builders, test_branch_leases, test_measurement_capacity
from hyperloom.toolbox.tests.helpers import req
from hyperloom.toolbox.tests.test_branch_leases import FAST, Make
from hyperloom.toolbox.tests.test_measurement_capacity import _frees_once
from hyperloom.toolbox.tools.trace import TraceTool

#: The real local toolboxes of ``test_branch_leases`` and ``test_measurement_capacity``, taken as fixtures.
local = test_branch_leases.local
toolbox = test_measurement_capacity.toolbox
blackboard = test_measurement_capacity.blackboard
_LOGGER = "hyperloom.toolbox.local_hosted"


async def test_the_toolbox_keeps_its_files_at_these_places_below_the_session_directory(
    local: Make, tmp_path: Path
) -> None:
    box = await local(a=FAST)
    session = tmp_path / "session-0"

    request_id = await box.submit_test(req("a"))
    result = await box.outcome(request_id)
    lease = await box.lease_branch_sandbox("agent", 1)

    assert box.sandboxes == session / "sandboxes" and box.trace_root == session
    assert (session / "toolbox" / "submissions.jsonl").is_file()
    assert (session / "hosted" / "measurements.jsonl").is_file()
    assert (session / "sandboxes").is_dir() and (session / "archive").is_dir()
    assert result.output_dir == f"tests/{request_id}/attempt-1" and (session / result.output_dir).is_dir()
    assert lease.root.parent == session / "branch-sandboxes" / "agent"


async def test_the_base_builds_the_sweeps_builds_and_the_tool_results_are_laid_below_the_session_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, laid = tmp_path / "session", {}
    native = SimpleNamespace(reads=(), runner_envs={}, driver=None, session="the native session")
    monkeypatch.setattr(local_hosted, "native_builds", lambda *args: native)
    monkeypatch.setattr(local_hosted, "base_bins_env", lambda native, farms: laid.update(base=farms) or {})
    monkeypatch.setattr(
        local_hosted, "knob_tune_tool", lambda leases, session, root: laid.update(sweep=(session, root)) and None
    )
    jobs = local_hosted.session_tools

    def served(tools: Any, blackboard: Any, directory: Path) -> Any:
        laid.update(tools=[type(tool) for tool in tools], results_below=directory)
        return jobs(tools, blackboard, directory)

    monkeypatch.setattr(local_hosted, "session_tools", served)

    box = option_builders._local(tmp_path)
    await box.close()

    assert laid == {
        "base": session / "base-builds",
        "sweep": ("the native session", session / "knob-tune"),
        "tools": [TraceTool],
        "results_below": session,
    }


async def test_where_two_sources_name_a_runner_variable_this_one_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The launch environment, then the image the session pinned, the host's Hugging Face settings and the caller's
    ``runner_envs``, each over the ones before it; a measured runner is then told the shared stores and the card guard
    whatever those name, and a branch's own sandbox is told neither."""
    launched = tmp_path / "launched-environ"
    launched.write_bytes(b"HF_HOME=/launched-hf\0ROCM_PATH=/opt/rocm\0HYPERLOOM_ACTIVE_IMAGE_DIGEST=sha256:launched\0")
    monkeypatch.setattr(local_templates, "_LAUNCH_ENVIRON", launched)
    monkeypatch.setenv("HF_HOME", "/host-hf")
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.invalid")
    monkeypatch.setenv(CACHE_ENV, str(tmp_path / "host-runner-cache"))
    monkeypatch.delenv(SERVER_CPUS_ENV, raising=False)
    monkeypatch.delenv(CARD_GUARD_ENV, raising=False)
    named = {
        "HF_ENDPOINT": "https://own.invalid",
        JIT_CACHE_ENV: "/elsewhere-jit",
        CACHE_ENV: "/elsewhere-cache",
        CARD_GUARD_ENV: "observe",
        SERVER_CPUS_ENV: "0-3",
        USER_TREE_ENV: "/elsewhere-tree",
    }

    box, lease_env = await option_builders._built(tmp_path, runner_envs=named, framework_configs="")
    runner = option_builders._runner_env(box)

    image = spec_context(tmp_path, blob_root=str(tmp_path / "session" / "hosted" / "blobs")).image_digest
    shared = {"HF_HOME": "/host-hf", "ROCM_PATH": "/opt/rocm", "HYPERLOOM_ACTIVE_IMAGE_DIGEST": image}
    shared |= {"HF_ENDPOINT": "https://own.invalid", SERVER_CPUS_ENV: "0-3", USER_TREE_ENV: "/elsewhere-tree"}
    assert {name: runner[name] for name in shared} == shared
    assert {name: lease_env[name] for name in shared} == shared
    assert (runner[JIT_CACHE_ENV], runner[CACHE_ENV], runner[CARD_GUARD_ENV]) == (
        str(tmp_path / "jit-store"),
        str(tmp_path / "host-runner-cache"),
        "enforce",
    )
    assert (lease_env[JIT_CACHE_ENV], lease_env[CACHE_ENV], lease_env[CARD_GUARD_ENV]) == (
        "/elsewhere-jit",
        "/elsewhere-cache",
        "observe",
    ), "a branch's own sandbox starts from what the caller named, not from what a measured runner is told"
    assert set(runner) - set(lease_env) == set()
    assert set(lease_env) - set(runner) == {"HIP_VISIBLE_DEVICES"}


def test_the_tests_a_pool_runs_at_once_and_the_reason_no_aiter_module_builds_are_said_in_these_words() -> None:
    with pytest.raises(ValueError, match=r"^tp must be at least 1$"):
        max_parallel_tests(8, 0)
    with pytest.raises(ValueError, match=r"^2 cards cannot run a test of TP=4$"):
        max_parallel_tests(2, 4)
    missing = (
        "no JIT store (HYPERLOOM_JIT_STORE) gives its tests an aiter JIT directory to build the touched modules in"
    )
    assert aiter_builds_missing({}) == aiter_builds_missing({JIT_CACHE_ENV: "  "}) == missing
    assert aiter_builds_missing({JIT_CACHE_ENV: "/store"}) is None


async def test_cards_taken_back_and_writes_the_blackboard_refused_are_logged_in_these_words(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    blackboard: LocalBlackboard,
    toolbox: LocalHostedToolbox,
) -> None:
    provider = toolbox.provider
    provider.quarantined.update(GpuPool.acquire(provider.pool, 2, 0.0))

    async def refuse(*args: Any, **kwargs: Any) -> None:
        raise OSError("blackboard down")

    record, lift = toolbox._quarantine.add_cards, toolbox._quarantine.return_cards
    caplog.set_level(logging.INFO, logger=_LOGGER)
    monkeypatch.setattr(toolbox._quarantine, "add_cards", refuse)
    await toolbox.tick()
    monkeypatch.setattr(toolbox._quarantine, "add_cards", record)
    await toolbox.tick()
    monkeypatch.setattr(toolbox._quarantine, "return_cards", refuse)
    monkeypatch.setattr(provider, "release_freed_cards", _frees_once(provider, 1))
    await toolbox.tick()
    monkeypatch.setattr(toolbox._quarantine, "return_cards", lift)

    said = [(record.levelname, record.getMessage()) for record in caplog.records if record.name == _LOGGER]
    assert said == [
        ("WARNING", "could not record leaked cards in the blackboard"),
        (
            "INFO",
            f"cards [1] are released and go back to the pool once the kernel lists them free (up to "
            f"{CARD_RELEASE_WAIT_SEC:g} s): nothing of the sandbox that held them runs any more",
        ),
        ("WARNING", "could not record in the blackboard that cards [1] are back"),
    ]
    events = [event for event in await blackboard.quarantined() if event.gpu_ids]
    assert [(event.gpu_ids, event.reason) for event in events] == [
        ((0, 1), "sandbox processes not provably gone"),
    ]


def test_a_request_crosses_to_a_node_as_this_json(tmp_path: Path) -> None:
    request = NodeRequest(
        "node-b",
        (2, 3),
        "vllm",
        "/session",
        "/session/node-b.probe",
        reads=(("the model", "/models/m"),),
        credentials=("HF_TOKEN",),
        runs=(("the session's python3", "/venv/bin/python3"),),
    )
    document = {
        "cards": [2, 3],
        "credentials": ["HF_TOKEN"],
        "declared": asdict(DeclaredHardware()),
        "directory": "/session",
        "framework": "vllm",
        "kind": None,
        "node": "node-b",
        "probe": "/session/node-b.probe",
        "reads": [["the model", "/models/m"]],
        "runs": [["the session's python3", "/venv/bin/python3"]],
    }

    assert request.to_json() == json.dumps(document, sort_keys=True)
    assert list(json.loads(request.to_json())) == sorted(document)

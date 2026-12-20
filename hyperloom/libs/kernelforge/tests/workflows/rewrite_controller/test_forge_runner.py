# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import pytest

from kernelforge.workflows.rewrite_controller import forge_runner, parse_task_payload
from kernelforge.workflows.rewrite_controller.forge_runner import (
    ForgeLoopInvocation,
    _read_result,
    build_forge_loop_invocation,
    run_forge_loop,
)
from kernelforge.workflows.rewrite_controller.paths import operator_directory_name
from kernelforge.workflows.forge_loop.api import RESULT_SENTINEL
from kernelforge.workflows.rewrite_controller.worktree import (
    DRIVER_STAGE_PREFIX,
    OperatorWorktree,
    stage_operator_driver,
)
from kernelforge.knowledge.kb_store.identity.kernel_recipe import (
    KernelRecipeIdentity,
    kernel_recipe_canonical_id,
)
from kernelforge.tests.conftest import PACKAGE_ROOT


def _task_and_worktree(tmp_path: Path):
    identity_mapping = {
        "producer": "forge-loop",
        "kernel_name": "fused_moe",
        "framework": "sglang",
        "framework_version": "0.5.0",
        "backend": "triton",
        "gpu": "mi355x",
    }
    operator_id = kernel_recipe_canonical_id(KernelRecipeIdentity.from_mapping(identity_mapping))
    task_dir = tmp_path / "tasks" / operator_directory_name(operator_id)
    task_dir.mkdir(parents=True)
    driver = task_dir / "driver.py"
    driver.write_text("print('SNR: 100 dB')\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    workspace = tmp_path / "workspace"
    kernel = workspace / "sglang" / "kernels" / "fused_moe.py"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("VALUE = 1\n", encoding="utf-8")
    task = parse_task_payload(
        {
            "identity": identity_mapping,
            "base_commit": "a" * 40,
            "repo_root": str(repo),
            "kernel_path": "sglang/kernels/fused_moe.py",
            "operator_name": "fused_moe",
            "driver_path": "driver.py",
            "source_files": ["sglang/kernels/fused_moe.py"],
            "target_functions": ["fused_moe"],
            "shape_cases": [],
            "priority": 0,
            "reason": "",
            "evidence": [],
        },
        task_dir=task_dir,
    )
    worktree = OperatorWorktree(
        repo_root=repo,
        workspace=workspace,
        branch="forge/controller/test",
        base_commit="a" * 40,
        kernel_path=kernel,
        source_files=(kernel,),
    )
    return task, task_dir, driver, worktree


def test_invocation_maps_task_to_named_kernel_forge_loop(tmp_path: Path) -> None:
    task, task_dir, driver, worktree = _task_and_worktree(tmp_path)
    deadline = time.time() + 3600

    invocation = build_forge_loop_invocation(
        task,
        task_dir=task_dir,
        worktree=worktree,
        deadline_unix=deadline,
        driver=stage_operator_driver(task, task_dir, worktree),
    )

    command = list(invocation.command)
    assert command[:4] == [sys.executable, "-m", "kernelforge.cli", "forge-loop"]
    assert command[command.index("--kernel") + 1] == str(worktree.kernel_path)
    # The workspace copy, not the published task file: forge-loop hands the
    # driver's directory to the preparation agent, whose guard requires a repo.
    dispatched_driver = Path(command[command.index("--driver") + 1])
    assert dispatched_driver.parent.parent == worktree.workspace
    assert dispatched_driver.parent.name.startswith(DRIVER_STAGE_PREFIX)
    assert dispatched_driver.read_text(encoding="utf-8") == driver.read_text(encoding="utf-8")
    assert command[command.index("--workspace") + 1] == str(worktree.workspace)
    assert command[command.index("--operator-name") + 1] == task.operator_name
    assert command[command.index("--framework") + 1] == task.identity.framework
    assert command[command.index("--gpu-type") + 1] == task.identity.gpu
    assert command[command.index("--gpu-target") + 1] == "gfx950"
    assert command[command.index("--kernel-backend") + 1] == task.identity.backend
    assert "--auto" not in command
    assert "--nomination-input" not in command


def test_invocation_forwards_world_size_as_nproc_per_node(tmp_path: Path) -> None:
    task, task_dir, driver, worktree = _task_and_worktree(tmp_path)
    task = parse_task_payload(
        {
            "schema_version": 1,
            "identity": {
                "producer": "forge-loop",
                "kernel_name": "custom_all_reduce_tp8",
                "framework": "sglang",
                "framework_version": "0.5.0",
                "backend": "aiter",
                "gpu": "mi355x",
            },
            "base_commit": "a" * 40,
            "repo_root": str(tmp_path / "repo"),
            "kernel_path": "sglang/kernels/fused_moe.py",
            "operator_name": "custom_all_reduce_tp8",
            "driver_path": "driver.py",
            "source_files": ["sglang/kernels/fused_moe.py"],
            "target_functions": ["fused_moe"],
            "shape_cases": [],
            "priority": 0,
            "reason": "",
            "evidence": [],
            "world_size": 8,
        },
        task_dir=task_dir,
        enforce_directory_identity=False,
    )
    invocation = build_forge_loop_invocation(
        task,
        task_dir=task_dir,
        worktree=worktree,
        deadline_unix=time.time() + 3600,
        driver=stage_operator_driver(task, task_dir, worktree),
    )
    command = list(invocation.command)
    assert command[command.index("--nproc-per-node") + 1] == "8"


def test_runner_prefers_the_result_json_written_by_the_child(tmp_path: Path) -> None:
    result_json = tmp_path / "result.json"
    payload = {"improved": True, "best_commit": "b" * 40}
    script = "import json, pathlib, sys; pathlib.Path(sys.argv[1]).write_text(json.dumps(" + repr(payload) + "))"
    invocation = ForgeLoopInvocation(
        command=(sys.executable, "-c", script, str(result_json)),
        workspace=tmp_path,
        result_json=result_json,
        deadline_unix=time.time() + 10,
    )

    outcome = run_forge_loop(invocation)

    assert outcome.returncode == 0
    assert outcome.timed_out is False
    assert outcome.result == payload
    assert outcome.improved is True


def test_runner_imports_kernelforge_from_this_repository_src(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("PYTHONPATH", raising=False)
    invocation = ForgeLoopInvocation(
        command=(
            sys.executable,
            "-c",
            "import pathlib, kernelforge; print(pathlib.Path(kernelforge.__file__).resolve())",
        ),
        workspace=tmp_path,
        result_json=tmp_path / "missing.json",
        deadline_unix=time.time() + 10,
    )

    outcome = run_forge_loop(invocation)

    expected = PACKAGE_ROOT / "__init__.py"
    assert outcome.returncode == 0
    assert Path(outcome.stdout.strip()) == expected


def test_the_forge_loop_imports_from_every_directory_the_app_s_packages_are_in(monkeypatch) -> None:
    # This package's directory is the first, and where the app's packages are side by side it is the only one.
    assert forge_runner._local_src_roots()[0] == str(PACKAGE_ROOT.parent)
    monkeypatch.setattr(forge_runner, "_local_src_roots", lambda: ("/app/engine", "/app/libs"))
    monkeypatch.setenv("PYTHONPATH", "/opt/other:/app/libs")

    path = forge_runner._child_environment()["PYTHONPATH"]

    # Both first, in their order, and the caller's other entries after them, none twice.
    assert path.split(":") == ["/app/engine", "/app/libs", "/opt/other"]


def test_runner_recovers_a_sentinel_result_when_no_result_file_exists(tmp_path: Path) -> None:
    payload = {"improved": False, "best_commit": ""}
    script = f"import json; print('__FORGE_RESULT__' + json.dumps({payload!r}) + '__FORGE_RESULT__')"
    invocation = ForgeLoopInvocation(
        command=(sys.executable, "-c", script),
        workspace=tmp_path,
        result_json=tmp_path / "missing.json",
        deadline_unix=time.time() + 10,
    )

    outcome = run_forge_loop(invocation)

    assert outcome.returncode == 0
    assert outcome.result == json.loads(json.dumps(payload))
    assert outcome.improved is False


def test_runner_terminates_the_child_process_group_at_deadline(tmp_path: Path) -> None:
    invocation = ForgeLoopInvocation(
        command=(sys.executable, "-c", "import time; time.sleep(60)"),
        workspace=tmp_path,
        result_json=tmp_path / "missing.json",
        deadline_unix=time.time() + 0.1,
    )

    started = time.monotonic()
    outcome = run_forge_loop(invocation)

    assert outcome.timed_out is True
    assert time.monotonic() - started < 10


def test_runner_polls_for_durable_checkpoints_while_child_is_running(tmp_path: Path) -> None:
    result_json = tmp_path / "result.json"
    payload = {"improved": True, "best_commit": "b" * 40}
    script = (
        "import json, pathlib, sys, time; "
        f"pathlib.Path(sys.argv[1]).write_text(json.dumps({payload!r})); "
        "time.sleep(60)"
    )
    callbacks: list[float] = []
    invocation = ForgeLoopInvocation(
        command=(sys.executable, "-c", script, str(result_json)),
        workspace=tmp_path,
        result_json=result_json,
        deadline_unix=time.time() + 1.5,
    )

    outcome = run_forge_loop(
        invocation,
        on_checkpoint=lambda: callbacks.append(time.monotonic()),
    )

    assert outcome.timed_out is True
    assert outcome.result == payload
    assert callbacks


def test_a_checkpoint_probe_that_always_raises_is_reported_once(
    tmp_path: Path,
    caplog,
) -> None:
    # The probe fires about once a second for up to ninety minutes.
    invocation = ForgeLoopInvocation(
        command=(sys.executable, "-c", "import time; time.sleep(60)"),
        workspace=tmp_path,
        result_json=tmp_path / "missing.json",
        deadline_unix=time.time() + 1.5,
    )

    def _always_raises() -> None:
        raise OSError("recovery is broken")

    with caplog.at_level(logging.WARNING, logger="kernelforge.workflows.rewrite_controller.forge_runner"):
        outcome = run_forge_loop(invocation, on_checkpoint=_always_raises)

    assert outcome.timed_out is True
    probe_warnings = [record for record in caplog.records if "checkpoint recovery probe failed" in record.message]
    assert len(probe_warnings) == 1
    assert probe_warnings[0].args[0] >= 2
    assert repr(probe_warnings[0].exc_info[1]) == "OSError('recovery is broken')"


@pytest.mark.parametrize(
    "result_text",
    ['{"improved": tr', "[1, 2, 3]"],
    ids=["truncated-json", "not-an-object"],
)
def test_a_corrupt_result_file_falls_back_to_the_sentinel_in_stdout(tmp_path: Path, result_text: str) -> None:
    """A result file that is not a JSON object must not hide a result forge-loop already announced."""
    result_path = tmp_path / "result.json"
    result_path.write_text(result_text, encoding="utf-8")
    stdout = f"log line\n{RESULT_SENTINEL}\n{json.dumps({'improved': True})}\n{RESULT_SENTINEL}\n"

    assert _read_result(result_path, stdout) == {"improved": True}


@pytest.mark.parametrize(
    "stdout",
    [f"{RESULT_SENTINEL}not json{RESULT_SENTINEL}", f"{RESULT_SENTINEL}42{RESULT_SENTINEL}", "forge-loop crashed\n"],
    ids=["block-not-json", "block-not-an-object", "crashed-before-announcing"],
)
def test_stdout_without_a_result_object_yields_no_result(tmp_path: Path, stdout: str) -> None:
    """Whatever stdout holds instead of a result object is reported as absent, not guessed at."""
    assert _read_result(tmp_path / "absent.json", stdout) is None

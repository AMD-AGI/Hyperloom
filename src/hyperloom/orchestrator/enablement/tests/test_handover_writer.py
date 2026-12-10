# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What an enabled combo hands over: a base launch record ``--reference-script`` takes, and its patches by component."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import pytest

from hyperloom.bringup.launch import BASE_LAUNCH_FILE, PATCHES_DIR
from hyperloom.contracts.recipe import Recipe
from hyperloom.inference_optimizer.cli.base_launch import SessionLaunch, resolve_server_base
from hyperloom.inference_optimizer.runtime_environment import apply_runtime_override
from hyperloom.orchestrator.enablement.artifacts import archived_patch
from hyperloom.orchestrator.enablement.handover.writer import handover_dir, write_handover
from hyperloom.orchestrator.state.base_launch import server_base, server_base_at
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.state.tests._session_base import freeze_base, session_base
from inference_suite.contracts import BaseLaunch, LaunchPoint, Redacted, SourcePointLaunch, Workload
from inference_suite.contracts.launch import LaunchArg, LaunchEnv, LayerSource

from ._handover_session import baseline_run_dir

SGLANG_PATCH = "diff --git a/srt/a.py b/srt/a.py\n--- a/srt/a.py\n+++ b/srt/a.py\n@@ -1 +1 @@\n-a\n+b\n"
#: A repair that set one base flag again, added a flag and a variable, and removed ``--enable-metrics``.
REPAIRED_ARGS = [
    LaunchArg("--attention-backend", ("fa3",), LayerSource.USER, (LayerSource.BASE,)),
    LaunchArg("--disable-cuda-graph", (), LayerSource.USER),
]
REPAIRED_ENV = [LaunchEnv("BASE_ENV", "1", LayerSource.BASE), LaunchEnv("SGLANG_USE_AITER", "0", LayerSource.USER)]


def _session(tmp_path: Path, base: BaseLaunch | None = None) -> tuple[SharedState, BaseLaunch]:
    base = base or session_base(args=("--attention-backend", "triton", "--enable-metrics"), env={"BASE_ENV": "1"})
    freeze_base(tmp_path, base)
    return SharedState.load_or_init(tmp_path), base


def _keep(session: Path, state: SharedState, task_id: str, patches: dict[str, str]) -> None:
    """Record a kept round and archive the patches it applied."""
    for name, text in patches.items():
        copy = archived_patch(session, task_id, name)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(text, encoding="utf-8")
    state.enablement.push_kept_round(
        task_id=task_id,
        patches=[f"/session/runs/specialist/{task_id}/patches/{name}" for name in patches],
        artifacts=[],
    )


def _handed_launch(session: Path) -> BaseLaunch:
    """The base a session given the written record as ``--reference-script`` resolves."""
    return resolve_server_base(
        SessionLaunch(
            model="/models/model",
            framework="sglang",
            board="mi355x",
            workload=Workload.FIXED,
            concurrencies=(4,),
            gpus=8,
            isl=1024,
            osl=1024,
            model_display_name="org/model",
            reference=str(handover_dir(session) / BASE_LAUNCH_FILE),
        )
    )


def _user_env(env: dict[str, str]) -> list[LaunchEnv]:
    """``env`` as a single-branch round composes its ``benchmark.envs``: whole, on the user layer."""
    return [LaunchEnv(name, value, LayerSource.USER) for name, value in env.items()]


def _runtime_env() -> dict[str, str]:
    """The env a round on a runtime the enablement provisioned is given."""
    env: dict[str, str] = {"SGLANG_USE_AITER": "0"}
    apply_runtime_override(env, {"path_prefix": "/session/attempt/venv/bin", "pythonpath_prefix": "/session/attempt"})
    return env


def test_a_repair_with_a_removed_flag_is_a_record_reference_script_takes(tmp_path: Path) -> None:
    state, base = _session(tmp_path)
    run_dir = baseline_run_dir(tmp_path, base, REPAIRED_ARGS, REPAIRED_ENV)

    write_handover(tmp_path, state, run_dir)

    directory = handover_dir(tmp_path)
    assert directory == tmp_path / "reports" / "enablement" / "handover"
    launch = _handed_launch(tmp_path)
    assert launch.args == ("--attention-backend", "fa3", "--disable-cuda-graph")
    assert launch.env == {"BASE_ENV": "1", "SGLANG_USE_AITER": "0"}
    assert launch.unexpressed == () and not (directory / PATCHES_DIR).exists()


def test_a_point_at_another_concurrency_is_seeded_with_the_repair(tmp_path: Path) -> None:
    own = ("--attention-backend", "triton", "--enable-metrics")
    point = LaunchPoint(
        conc=4,
        exact=True,
        source_concs=(4, 32),
        source_launches=(
            SourcePointLaunch(4, own, {"BASE_ENV": "1"}),
            SourcePointLaunch(32, (*own, "--max-running-requests", "64"), {"BASE_ENV": "1", "AT_32": "1"}),
        ),
    )
    state, base = _session(tmp_path, dataclasses.replace(session_base(args=own, env={"BASE_ENV": "1"}), point=point))
    run_dir = baseline_run_dir(tmp_path, base, REPAIRED_ARGS, [LaunchEnv("SGLANG_USE_AITER", "0", LayerSource.USER)])

    write_handover(tmp_path, state, run_dir)

    handed = _handed_launch(tmp_path)
    at_32 = server_base_at(handed, 32)
    assert at_32.args == "--attention-backend fa3 --max-running-requests 64 --disable-cuda-graph"
    assert at_32.env == {"AT_32": "1", "SGLANG_USE_AITER": "0"}
    assert server_base_at(handed, 4) == server_base(handed)


def test_kept_patches_are_exported_by_component_and_named_on_the_record(tmp_path: Path) -> None:
    state, base = _session(tmp_path)
    package = tmp_path / "site" / "python" / "sglang"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    state.enablement.framework_root = str(package)
    _keep(tmp_path, state, "round-1", {"0001-a.patch": SGLANG_PATCH})
    _keep(tmp_path, state, "round-2", {"0002-unread.patch": "not a patch\n"})
    _keep(tmp_path, state, "round-3", {"0003-b.patch": SGLANG_PATCH.replace("a.py", "b.py")})
    state.enablement.setup_commands = ["pip install demo==1.0"]

    write_handover(tmp_path, state, baseline_run_dir(tmp_path, base, REPAIRED_ARGS, REPAIRED_ENV))

    directory = handover_dir(tmp_path)
    exported = sorted(path.relative_to(directory).as_posix() for path in (directory / PATCHES_DIR).rglob("*.patch"))
    assert exported == ["patches/sglang/0001-0001-a.patch", "patches/sglang/0002-0003-b.patch"]
    first = (directory / exported[0]).read_text()
    assert first.startswith("diff --git a/python/sglang/srt/a.py b/python/sglang/srt/a.py\n")
    unexpressed = _handed_launch(tmp_path).unexpressed
    assert unexpressed == ("patch", "setup_commands")
    assert not Recipe(base_image_digest="sha256:" + "e" * 64, unexpressed=unexpressed).complete


def test_a_lane_that_ends_again_leaves_only_what_it_hands_over_now(tmp_path: Path) -> None:
    state, base = _session(tmp_path)
    run_dir = baseline_run_dir(tmp_path, base, REPAIRED_ARGS, REPAIRED_ENV)
    _keep(tmp_path, state, "round-1", {"0001-a.patch": SGLANG_PATCH.replace("srt/a.py", "python/sglang/srt/a.py")})
    write_handover(tmp_path, state, run_dir)
    directory = handover_dir(tmp_path)
    assert (directory / PATCHES_DIR / "sglang").is_dir()

    state.enablement.kept_rounds, state.enablement.kept_patches = [], []
    write_handover(tmp_path, state, run_dir)

    assert [path.name for path in directory.iterdir()] == [BASE_LAUNCH_FILE]


@pytest.mark.parametrize(
    ("env", "named"),
    [
        pytest.param(_runtime_env(), "env PATH, env PYTHONPATH", id="provisioned-runtime"),
        pytest.param({"PYTHONPATH": "/session/overlay"}, "env PYTHONPATH", id="overlay"),
    ],
)
def test_a_repair_that_runs_through_a_path_env_writes_its_patches_and_no_record(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, env: dict[str, str], named: str
) -> None:
    state, base = _session(tmp_path)
    _keep(tmp_path, state, "round-1", {"0001-a.patch": SGLANG_PATCH.replace("srt/a.py", "python/sglang/srt/a.py")})
    write_handover(tmp_path, state, baseline_run_dir(tmp_path, base, REPAIRED_ARGS, REPAIRED_ENV))
    directory = handover_dir(tmp_path)
    assert (directory / BASE_LAUNCH_FILE).is_file()

    with caplog.at_level(logging.WARNING):
        write_handover(tmp_path, state, baseline_run_dir(tmp_path / "second", base, REPAIRED_ARGS, _user_env(env)))

    assert [path.name for path in directory.iterdir()] == [PATCHES_DIR]
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert f"the measured launch sets {named}," in caplog.text


def test_a_credential_is_frozen_in_the_env_and_not_written_in_the_args(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    state, base = _session(tmp_path)
    secret_env = [LaunchEnv("HF_TOKEN", "hf_secretsecretsecret", LayerSource.USER)]
    write_handover(tmp_path, state, baseline_run_dir(tmp_path, base, [], secret_env))

    assert isinstance(_handed_launch(tmp_path).env["HF_TOKEN"], Redacted)
    assert "hf_secretsecretsecret" not in (handover_dir(tmp_path) / BASE_LAUNCH_FILE).read_text()

    secret_arg = [LaunchArg("--api-key", ("sk-secretsecretsecretsecret",), LayerSource.USER)]
    with caplog.at_level(logging.WARNING):
        write_handover(tmp_path, state, baseline_run_dir(tmp_path / "second", base, secret_arg, []))

    assert not (handover_dir(tmp_path) / BASE_LAUNCH_FILE).exists()
    assert "the measured launch holds a credential in arg" in caplog.text

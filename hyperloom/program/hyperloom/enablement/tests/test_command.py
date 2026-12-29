# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The command surface of ``enablement``: its options, its settings and its four exit codes."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.enablement.bringup.trees import trees_path
from hyperloom.common.gpu_power_settings import DeclaredPowerSettings
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.common.image_names import IMAGE_DIGEST_VAR, IMAGE_REF_VAR
from hyperloom.measure.pins import ActiveImage, PinnedImage
from hyperloom.measure.stack_identity import StackIdentity
from hyperloom.cli import session as cli, options as cli_options
from hyperloom.enablement import bench as bench_module
from hyperloom.enablement import command
from hyperloom.enablement.driver import STALLED_ROUNDS
from hyperloom.enablement.handover import VERDICT_FILE, handover_dir
from hyperloom.enablement.settings import EnablementSettings
from hyperloom.enablement.tests.rig import FakeBench, dies, rig, serves, workload
from hyperloom.enablement.verdict import StopReason
from hyperloom.scheduling.budget import DEFAULT_MAX_HOURS
from hyperloom.session.peers import PeersUnavailable
from hyperloom.session.settings import InferenceXShape, Workload

WORKLOAD_ARGS = [
    "--model", "/models/Llama-3-8B", "--framework", "vllm", "--tp", "2", "--isl", "1024", "--osl", "512",
    "--conc", "16", "--precision", "fp8", "--workload", "inferencex", "--gpu-type", "mi300x",
]  # fmt: skip
SCRIPTABLE_ARGS = [
    "--model", "/models/FLUX.2-dev", "--framework", "xdit", "--tp", "2", "--conc", "1", "--precision", "bf16",
    "--workload", "scriptable", "--gpu-type", "mi300x", "--xdit-model-name", "black-forest-labs/FLUX.2-dev",
]  # fmt: skip


@pytest.fixture(autouse=True)
def eight_cards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    monkeypatch.delenv("DATASET_PATH", raising=False)
    monkeypatch.delenv("HYPERLOOM_CLIENT_COMMAND", raising=False)
    monkeypatch.setattr(cli, "load_operator_env", lambda: None)


def _settings(*extra: str, workload: list[str] = WORKLOAD_ARGS) -> EnablementSettings:
    return cli_options.enablement_settings(cli_options.build_parser().parse_args(["enablement", *workload, *extra]))


def test_the_settings_are_the_workload_of_run_two_hours_and_a_new_directory_by_default() -> None:
    shape = InferenceXShape(1024, 512, max_model_len=1024 + 512 + 4096)
    workload = Workload("/models/Llama-3-8B", "vllm", 2, 16, "fp8", "mi300x", shape)

    assert _settings() == EnablementSettings(workload, DEFAULT_MAX_HOURS, None)
    assert _settings("--max-hours", "0.5", "--out", "/runs/e1") == EnablementSettings(workload, 0.5, Path("/runs/e1"))


def test_enablement_refuses_a_client_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYPERLOOM_CLIENT_COMMAND", "/opt/bench/client --suite smoke")

    with pytest.raises(
        ValueError, match="enablement measures with InferenceX's client; unset HYPERLOOM_CLIENT_COMMAND"
    ):
        _settings()


def test_the_settings_carry_the_gpu_settings_the_cards_are_declared_to_run_at() -> None:
    power = ["--gpu-power-cap-w", "600", "--gpu-perf-level", "manual", "--gpu-sclk-max-mhz", "1500"]
    node = ["--node-power-management", "enabled", "--node-power-limit-w", "6000", "--allow-shared-npm-node"]
    declared = _settings(*power, "--compute-partition-mode", "cpx", *node).workload.declared

    assert declared == DeclaredHardware(DeclaredPowerSettings(600.0, "manual", 1500, "enabled", 6000.0), "CPX", True)
    assert _settings().workload.declared == DeclaredHardware()


def test_help_names_the_options_and_the_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as shown:
        cli.main(["enablement", "--help"])
    with pytest.raises(SystemExit):
        cli.main(["--help"])

    words = " ".join(capsys.readouterr().out.split())
    assert shown.value.code == 0
    assert all(
        option in words for option in ("--model", "--reference-script", "--max-hours", "--out", "--launch-info-file")
    )
    assert (
        "Exits 0 when the combo is enabled, 1 when it is not, 2 for a usage error and 3 when another run holds DIR"
        in words
    )


@pytest.mark.parametrize(
    "option",
    [
        ["--max-branches", "1"],
        ["--degraded-kb"],
        ["--resume", "s"],
        ["--dev-leases", "1"],
        ["--enablement", "launch"],
    ],
)
def test_an_option_of_a_session_is_a_usage_error(option: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as refused:
        cli.main(["enablement", *WORKLOAD_ARGS, *option])

    assert refused.value.code == cli.EXIT_USAGE and option[0] in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "named"),
    [
        (["enablement", "--framework", "vllm"], "--model"),
        (["enablement", *SCRIPTABLE_ARGS], "a scriptable workload launches no server"),
        (["enablement", *WORKLOAD_ARGS, "--max-hours", "-1"], "--max-hours must be"),
        (["enablement", *WORKLOAD_ARGS, "--tp", "16"], "--tp does not fit"),
        (["enablement", *WORKLOAD_ARGS, "--gpu-power-cap-w", "0"], "--gpu-power-cap-w must be"),
    ],
)
def test_settings_no_run_can_have_exit_two_naming_the_option(
    argv: list[str], named: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        cli.main(argv)

    assert refused.value.code == cli.EXIT_USAGE and named in capsys.readouterr().err


def _prepared(out: Path) -> command.Prepared:
    return command.Prepared(_settings(), out, host=None, pinned=None, command=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("code", [0, 1])
def test_the_exit_code_is_the_verdicts_and_the_run_holds_its_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    held: list[bool] = []

    def run(ready: command.Prepared, launch_info_file: Path | None) -> int:
        held.append((ready.out / command.LOCK_FILE).is_file())
        return code

    monkeypatch.setattr(command, "prepared", lambda settings: _prepared(tmp_path / "out"))
    monkeypatch.setattr(command, "run", run)

    assert cli.main(["enablement", *WORKLOAD_ARGS]) == code
    assert held == [True] and not (tmp_path / "out" / command.LOCK_FILE).exists()


def test_a_directory_another_run_holds_exits_three(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / command.LOCK_FILE).write_text("1\n", encoding="utf-8")
    monkeypatch.setattr(command, "prepared", lambda settings: _prepared(tmp_path))
    monkeypatch.setattr(command, "run", lambda ready, launch_info_file: pytest.fail("a held directory is not run in"))

    assert cli.main(["enablement", *WORKLOAD_ARGS]) == cli.EXIT_BUSY


def test_a_machine_that_cannot_run_it_exits_one_saying_why(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unavailable(settings: EnablementSettings) -> command.Prepared:
        raise PeersUnavailable("the claude CLI the specialists run is not on PATH")

    monkeypatch.setattr(command, "prepared", unavailable)

    assert cli.main(["enablement", *WORKLOAD_ARGS]) == cli.EXIT_FAILED
    assert "cannot run an enablement, the claude CLI" in capsys.readouterr().err


def test_an_environment_that_names_another_workload_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HYPERLOOM_AGENTX", "1")

    with pytest.raises(SystemExit) as refused:
        cli.main(["enablement", *WORKLOAD_ARGS])

    assert refused.value.code == cli.EXIT_USAGE and "HYPERLOOM_AGENTX" in capsys.readouterr().err


async def test_a_repair_that_outlasts_its_hours_ends_not_enabled_as_time_exhausted(tmp_path: Path) -> None:
    made = rig(tmp_path, [dies()] * (STALLED_ROUNDS + 1))

    async def never(round_number: int, task: str) -> None:
        await asyncio.Event().wait()

    made.bench.author = never  # type: ignore[method-assign]

    ending = await command._until_stopped(made.driver, max_hours=1e-5)

    assert (ending.verdict.stop_reason, ending.verdict.exit_code) == (StopReason.TIME_EXHAUSTED, 1)


async def test_a_stop_signal_ends_the_repair_not_enabled(tmp_path: Path) -> None:
    made = rig(tmp_path, [dies()] * (STALLED_ROUNDS + 1))

    async def interrupted(round_number: int, task: str) -> None:
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.Event().wait()

    made.bench.author = interrupted  # type: ignore[method-assign]

    ending = await command._until_stopped(made.driver, max_hours=0)

    assert ending.verdict.stop_reason is StopReason.SIGNAL and "signal 15" in ending.verdict.detail


async def test_a_repair_that_ends_in_time_keeps_its_own_ending(tmp_path: Path) -> None:
    ending = await command._until_stopped(rig(tmp_path, [serves()]).driver, max_hours=1.0)

    assert ending.verdict.enabled and ending.base is not None


async def test_after_an_install_the_image_is_pinned_again_as_the_stack_and_measured_in_a_new_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    declared = PinnedImage(ActiveImage("registry.test/vllm:rocm7.2", "sha256:" + "a" * 64), None)
    monkeypatch.setenv(IMAGE_REF_VAR, declared.image.ref)
    monkeypatch.setenv(IMAGE_DIGEST_VAR, declared.image.digest)
    stack = StackIdentity("vllm", "0.11.0", {"vllm.version": "0.11.0"})
    named: list[str | None] = []
    staged: list[tuple[object, object]] = []

    def pin(framework: str, session: object) -> PinnedImage:
        named.extend(os.environ.get(name) for name in (IMAGE_REF_VAR, IMAGE_DIGEST_VAR))
        return PinnedImage(ActiveImage(stack.ref, stack.digest), stack)

    def stage_on(host: object, setup: bench_module.BenchSetup, base: object = None) -> SimpleNamespace:
        staged.append((host, base))
        return SimpleNamespace(measured=SimpleNamespace(frozen=SimpleNamespace(launch="the base")), setup=setup)

    monkeypatch.setattr(command, "pin_local_image", pin)
    monkeypatch.setattr(command, "measurement_host", lambda env, backend: "the host after the install")
    monkeypatch.setattr(command, "machine_cards", lambda: (0, 1))
    monkeypatch.setattr(command, "require_specialist_reach", lambda branches: None)
    monkeypatch.setattr(command, "stack_identity", lambda framework: stack)
    monkeypatch.setattr(bench_module, "stage_on", stage_on)
    ready = command.Prepared(_settings(), tmp_path, host="the first host", pinned=declared, command=None)  # type: ignore[arg-type]
    stages = command._Stages(ready, declared)

    first = stages.first()
    assert stages.stack_changed() == "" and stages.facts() == {}, "a launcher's image is its statement"
    second = await stages.again()

    assert named == [None, None], "the stack is identified, whatever the launcher named"
    assert staged == [("the first host", None), ("the host after the install", "the base")]
    assert first.setup.layout.root != second.setup.layout.root and first.setup.blobs is second.setup.blobs
    assert stages.pinned.stack is stack and stages.facts() == stack.facts
    monkeypatch.setattr(
        command, "stack_identity", lambda framework: StackIdentity("vllm", "0.11.1", {"vllm.version": "0.11.1"})
    )
    assert stages.stack_changed() == "vllm.version"


async def test_a_run_leaves_its_verdict_its_log_and_one_working_directory_holding_its_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    made = rig(tmp_path / "bench", [serves()])
    closed: list[bool] = []

    async def on(stage: object, agent: object, restage: object) -> FakeBench:
        return made.bench

    async def close() -> None:
        closed.append(True)

    made.bench.close = close  # type: ignore[attr-defined]
    monkeypatch.setattr(bench_module.LocalBench, "on", on)
    monkeypatch.setattr(bench_module, "stage_on", lambda host, setup, base=None: SimpleNamespace(setup=setup))
    monkeypatch.setattr(command, "require_specialist_reach", lambda branches: None)
    monkeypatch.setattr(command, "resolve_trees", lambda: ())
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    image = PinnedImage(ActiveImage("registry.test/vllm:rocm7.2", "sha256:" + "a" * 64), None)
    settings = dataclasses.replace(_settings(), workload=workload())
    ready = command.Prepared(settings, out, host=None, pinned=image, command=None)  # type: ignore[arg-type]

    code = await command._run(ready, None)

    verdict = json.loads((handover_dir(out) / VERDICT_FILE).read_text(encoding="utf-8"))
    assert (code, verdict["enabled"], closed) == (0, True, [True])
    assert sorted(path.name for path in out.iterdir()) == sorted([command.LOG_FILE, "handover", "work"])
    assert [path.relative_to(out).parts[0] for path in out.rglob(trees_path(Path()).name)] == ["work"]

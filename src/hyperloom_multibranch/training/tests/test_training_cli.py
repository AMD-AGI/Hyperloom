# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import subprocess
from pathlib import Path

import pytest

from hyperloom_multibranch import cli, cli_options
from hyperloom_multibranch.contracts.toolbox import WorkloadKind
from hyperloom_multibranch.scheduling.local_peers import load_peers
from hyperloom_multibranch.scheduling.peers import PeersUnavailable
from hyperloom_multibranch.scheduling.settings import InferenceXShape, KernelOptimizer, TrainingShape, Workload
from hyperloom_multibranch.scheduling.training_peers import load_training_peers, require_training_checkout

IMAGE_ENV = {
    "HYPERLOOM_ACTIVE_IMAGE_REF": "docker.io/rocm/primus:v26.10",
    "HYPERLOOM_ACTIVE_IMAGE_DIGEST": "sha256:" + "3" * 64,
}


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True
    )


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    root = tmp_path / "Primus"
    for path in (
        "primus/core.py",
        "runner/run.sh",
        "third_party/Megatron-LM/megatron/core.py",
        "third_party/Primus-Turbo/primus_turbo/core.py",
        "third_party/Primus-Turbo/tests/test_core.py",
        "third_party/Primus-Turbo/csrc/kernels.cu",
        "third_party/aiter/aiter/ops.py",
        "third_party/aiter/aiter_meta/csrc/mha.cu",
        "third_party/aiter/aiter_meta/3rdparty/composable_kernel/include/ck_tile/fmha.hpp",
        "third_party/aiter/aiter_meta/3rdparty/composable_kernel/example/ck_tile/01_fmha/generate.py",
        "bench.sh",
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("x\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "primus")
    return root


def _args(checkout: Path, *extra: str) -> list[str]:
    return [
        "run", "--model", "gpt_oss_20B", "--framework", "primus", "--tp", "8", "--conc", "1", "--precision", "bf16",
        "--workload", "training", "--gpu-type", "mi325x", "--training-checkout", str(checkout),
        "--training-bench-script", "bench.sh", *extra,
    ]  # fmt: skip


def _settings(argv: list[str]):
    def no_cards(tp: int) -> int:
        raise ValueError("this machine has no cards")

    return cli_options.settings_from(cli_options.build_parser().parse_args(argv), no_cards)


def test_a_training_run_names_its_checkout_bench_script_and_cluster_and_runs_one_test_at_a_time(checkout):
    settings = _settings(_args(checkout, "--rgpu-cluster", "cluster-b"))
    workload = settings.workload
    assert workload.kind is WorkloadKind.TRAINING
    assert workload.training == TrainingShape(str(checkout.resolve()), "bench.sh", "cluster-b", 12.0)
    charged = _settings(_args(checkout, "--rgpu-cluster", "cluster-c", "--rgpu-account", "team-account"))
    assert charged.workload.training.rgpu_account == "team-account"
    assert workload.inferencex is None
    assert settings.caps.max_parallel_tests == 1
    assert not settings.conc_sweep


@pytest.mark.parametrize(
    ("extra", "drop", "why"),
    [
        ((), "--training-checkout", "--training-checkout is required for a training workload"),
        (("--isl", "1024"), None, "--isl is not taken by a training workload"),
        (("--agentx-objective", "p50_interactivity"), None, "--agentx-objective is not taken by an training workload"),
        (("--dev-leases", "1"), None, "--dev-leases is not taken by a training workload"),
        (("--rgpu-account", "team-account"), None, "--rgpu-account names an account and comes with --rgpu-cluster"),
    ],
    ids=["no-checkout", "isl", "agentx-option", "dev-leases", "account-without-cluster"],
)
def test_a_training_run_refuses_what_it_cannot_take(checkout, extra, drop, why):
    argv = _args(checkout, *extra)
    if drop is not None:
        at = argv.index(drop)
        del argv[at : at + 2]
    with pytest.raises(ValueError, match=why):
        _settings(argv)


def test_another_workload_refuses_the_training_options(checkout):
    argv = [
        "run", "--model", "/m", "--framework", "vllm", "--tp", "2", "--conc", "16", "--precision", "fp8",
        "--workload", "inferencex", "--isl", "1024", "--osl", "512", "--gpu-type", "mi300x",
        "--rgpu-cluster", "cluster-b",
    ]  # fmt: skip
    with pytest.raises(ValueError, match="--rgpu-cluster is taken only by a training workload"):
        _settings(argv)


def test_the_cli_loads_a_training_sessions_peers_with_the_training_loader(checkout):
    training = _settings(_args(checkout)).workload
    inference = Workload("/m", "vllm", 2, 16, "fp8", "mi300x", KernelOptimizer.FORGE, InferenceXShape(1024, 512))
    assert cli.peer_loader(training) is load_training_peers
    assert cli.peer_loader(inference) is load_peers


def test_the_training_loader_checks_the_checkout_the_image_and_rgpu(checkout, monkeypatch):
    workload = _settings(_args(checkout)).workload
    for name in IMAGE_ENV:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(PeersUnavailable, match="image cannot be pinned"):
        load_training_peers(workload)
    for name, value in IMAGE_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("shutil.which", lambda name, path=None: None)
    remote = _settings(_args(checkout, "--rgpu-cluster", "cluster-b")).workload
    with pytest.raises(PeersUnavailable, match="rgpu, which is not on PATH"):
        load_training_peers(remote)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ("bench", "bench script bench.sh is not in"),
        ("section", "has no \\['runner'\\]"),
        ("git", "not a git checkout"),
    ],
)
def test_a_checkout_without_its_bench_script_a_section_or_a_commit_is_refused(checkout, change, why, tmp_path):
    workload = _settings(_args(checkout)).workload
    if change == "bench":
        (checkout / "bench.sh").unlink()
    elif change == "section":
        subprocess.run(["rm", "-rf", str(checkout / "runner")], check=True)
    else:
        subprocess.run(["rm", "-rf", str(checkout / ".git")], check=True)
    with pytest.raises(PeersUnavailable, match=why):
        require_training_checkout(workload)


def test_a_maxtext_checkout_is_a_primus_maxtext_session_and_a_framework_no_backend_runs_is_refused(tmp_path):
    root = tmp_path / "Primus-maxtext"
    for path in (
        "primus/core.py",
        "runner/run.sh",
        "third_party/maxtext/src/maxtext/layers/moe.py",
        "third_party/Primus-Turbo/primus_turbo/jax/core.py",
        "third_party/Primus-Turbo/tests/jax/test_core.py",
        "third_party/Primus-Turbo/csrc/jax/ffi.cpp",
        "bench.sh",
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("x\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "primus")
    argv = _args(root)
    maxtext = _settings([*argv[:4], "primus_maxtext", *argv[5:]]).workload
    require_training_checkout(maxtext)
    with pytest.raises(PeersUnavailable, match="has no \\['third_party/Megatron-LM'"):
        require_training_checkout(_settings(argv).workload)
    with pytest.raises(PeersUnavailable, match="no training backend runs the framework 'vllm'"):
        require_training_checkout(_settings([*argv[:4], "vllm", *argv[5:]]).workload)

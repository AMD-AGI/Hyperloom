# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The runner a harness outside the scheduler calls: what a candidate tree's ``perf`` and ``check`` summaries say, and
whose a failure is, through its command line on this machine with the fake bench script."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import LossCurve
from hyperloom_multibranch.rulegate.training import TrainingBaseline
from hyperloom_multibranch.training.runner import LAUNCH_FILE, REFERENCE_FILE, RunnerConfig, main

FAKE_BENCH = Path(__file__).with_name("fake_bench.sh")
LOSS = (12.28918, 12.29056, 11.44917, 10.7746, 10.36795, 10.12875, 9.72034, 9.287173, 8.844587, 8.487016)
GRADS = (
    ("L1/mlp.experts.linear_fc1.weights", 0.03963),
    ("embedding.word_embeddings.weight", 2.18028),
    ("output_layer.weight", 2.22523),
)


def _git(tree: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(tree), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def campaign(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    for key, value in (("GIT_AUTHOR_NAME", "t"), ("GIT_AUTHOR_EMAIL", "t@t"), ("GIT_COMMITTER_NAME", "t")):
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "t@t")
    tree = tmp_path / "tree"
    (tree / "primus").mkdir(parents=True)
    (tree / "primus" / "step.py").write_text("x = 1\n")
    (tree / "examples").mkdir()
    (tree / "examples" / "recipe.yaml").write_text("global_batch_size: 128\n")
    _git(tree, "init", "-q")
    _git(tree, "add", "-A")
    _git(tree, "commit", "-q", "-m", "root")
    bench = tmp_path / "bench"
    bench.mkdir()
    shutil.copy(FAKE_BENCH, bench / "bench.sh")
    home = tmp_path / "home"
    home.mkdir()
    RunnerConfig("primus", "", "", "s1", str(bench), _git(tree, "rev-parse", "HEAD")).dump(home / "runner.json")
    curve = LossCurve(tuple(range(1, 11)), LOSS, (3.0,) * 10, gradients=GRADS)
    reference = TrainingBaseline.of_runs([curve, curve], None)
    (home / REFERENCE_FILE).write_text(json.dumps(reference.to_document()))
    return tree, home


def _summary(capsys: pytest.CaptureFixture[str], command: str, tree: Path, home: Path, out: Path) -> dict:
    assert main([command, "--config", str(home / "runner.json"), "--tree", str(tree), "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert json.loads((out / "summary.json").read_text()) == printed
    return printed


def _commit(tree: Path, path: str, text: str) -> None:
    target = tree / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    _git(tree, "add", "-A")
    _git(tree, "commit", "-q", "-m", "candidate")


def test_a_candidate_s_throughput_runs_with_its_launch(campaign, capsys, tmp_path):
    tree, home = campaign
    _commit(tree, LAUNCH_FILE, json.dumps({"overrides": "--micro_batch_size 2", "envs": {"KNOB": "on"}}))
    summary = _summary(capsys, "perf", tree, home, tmp_path / "o1")
    assert summary["status"] == "ok" and summary["tokens_per_sec_per_gpu"] == 17584.0
    result = json.loads((tmp_path / "o1" / "perf" / "result.json").read_text())
    assert (result["args"], result["knob"]) == ("--micro_batch_size 2", "on")


@pytest.mark.parametrize(
    "path,text,says",
    [
        (
            LAUNCH_FILE,
            json.dumps({"overrides": "--global_batch_size 64"}),
            "refused: the session pins global_batch_size",
        ),
        (LAUNCH_FILE, json.dumps({"envs": {"HL_MODE": "loss"}}), "refused: the training script's environment cannot"),
        ("examples/recipe.yaml", "global_batch_size: 64\n", "refused: the change writes examples/recipe.yaml"),
        ("third_party/Primus-Turbo/csrc/gemm.cu", "// faster\n", "refused: kernel_test_required"),
    ],
)
def test_a_candidate_the_planner_refuses_is_the_change_s_failure(campaign, capsys, tmp_path, path, text, says):
    tree, home = campaign
    _commit(tree, path, text)
    summary = _summary(capsys, "perf", tree, home, tmp_path / "o")
    assert (summary["status"], summary["blame"]) == ("failed", "change") and summary["error"].startswith(says)
    assert _summary(capsys, "check", tree, home, tmp_path / "c") == {
        "status": "ok",
        "passed": False,
        "reason": summary["error"],
    }


def test_a_run_that_ran_out_of_memory_is_the_change_s_and_one_that_timed_out_is_the_run_s(
    campaign, capsys, tmp_path, monkeypatch
):
    tree, home = campaign
    monkeypatch.setenv("FAKE_FAIL", "oom")
    summary = _summary(capsys, "perf", tree, home, tmp_path / "oom")
    assert (summary["blame"], summary["error"]) == ("change", "training_failed: perf run: out of memory")
    config = json.loads((home / "runner.json").read_text())
    (home / "runner.json").write_text(json.dumps({**config, "timeouts": {"perf_sec": 1}}))
    monkeypatch.setenv("FAKE_FAIL", "hang")
    assert _summary(capsys, "perf", tree, home, tmp_path / "hang")["blame"] == "run"
    # A port an earlier run's process still holds is the node's failure, whatever the log says after it: the run is
    # run once more, and failing again, blamed on the run.
    monkeypatch.setattr("hyperloom_multibranch.training.runner.RETRY_PAUSE", 0)
    monkeypatch.setenv("FAKE_FAIL", "port")
    busy = _summary(capsys, "perf", tree, home, tmp_path / "port")
    assert busy["blame"] == "run" and busy["error"].startswith("node_busy: perf run:") and "EADDRINUSE" in busy["error"]
    assert (tmp_path / "port" / "again" / "perf" / "train.log").is_file()
    # A hardware fault in any line of the log is the node's too.
    monkeypatch.setenv("FAKE_FAIL", "gpu")
    fault = _summary(capsys, "perf", tree, home, tmp_path / "gpu")
    assert fault["blame"] == "run" and fault["error"].startswith("node_fault: perf run:")


def test_the_check_holds_the_loss_and_the_gradients_to_the_root_s(campaign, capsys, tmp_path, monkeypatch):
    tree, home = campaign
    assert _summary(capsys, "check", tree, home, tmp_path / "same") == {"status": "ok", "passed": True, "reason": ""}
    monkeypatch.setenv("FAKE_GRAD_SCALE", "2")
    summary = _summary(capsys, "check", tree, home, tmp_path / "grads")
    assert (summary["passed"], summary["reason"]) == (False, "gradients_diverged")


def test_a_turbo_kernel_change_runs_its_own_tests_before_the_loss(campaign, capsys, tmp_path, monkeypatch):
    tree, home = campaign
    (tree / "third_party" / "Primus-Turbo" / "tests").mkdir(parents=True)
    _commit(tree, "third_party/Primus-Turbo/primus_turbo/swiglu.py", "fast = True\n")
    _commit(tree, "third_party/Primus-Turbo/tests/test_swiglu.py", "def test_backward(): pass\n")
    assert _summary(capsys, "check", tree, home, tmp_path / "ok")["passed"] is True
    ran = json.loads((tmp_path / "ok" / "kernel_check" / "result.json").read_text())["ran"]
    assert ran == ["tests/test_swiglu.py"]
    monkeypatch.setenv("FAKE_KERNEL", "fail")
    summary = _summary(capsys, "check", tree, home, tmp_path / "bad")
    assert summary["passed"] is False and summary["reason"].startswith("kernel_check_failed: tests/test_swiglu.py")


def test_a_reference_round_trips_and_needs_two_runs():
    curve = LossCurve(tuple(range(1, 11)), LOSS, (3.0,) * 10, gradients=GRADS)
    reference = TrainingBaseline.of_runs([curve, curve], 128.0)
    assert TrainingBaseline.from_document(json.loads(json.dumps(reference.to_document()))) == reference
    with pytest.raises(ValueError, match="at least two loss runs"):
        TrainingBaseline.of_runs([curve], None)


def _gated(home: Path, root_target_gb: float | None) -> None:
    config = RunnerConfig.load(home / "runner.json")
    envs = {"HL_SCALE_ARGS": "--num_layers 12", "HL_TARGET_NODES": "8"}
    RunnerConfig(**{**config.__dict__, "envs": envs, "memory_gb": 256.0, "root_target_gb": root_target_gb}).dump(
        home / "runner.json"
    )


def test_a_proxy_s_throughput_carries_the_estimated_peak_at_its_target(campaign, capsys, tmp_path, monkeypatch):
    tree, home = campaign
    _gated(home, None)
    monkeypatch.setenv("FAKE_PEAK", "112")
    summary = _summary(capsys, "perf", tree, home, tmp_path / "o1")
    # The target's simulated 240 GB plus what the proxy's measured 112 GB exceeds its simulated 80 GB by.
    assert summary["status"] == "ok" and summary["target_peak_gb"] == 272.0


def test_a_candidate_may_not_raise_a_target_s_peak_past_its_memory_and_the_root_s(
    campaign, capsys, tmp_path, monkeypatch
):
    tree, home = campaign
    # The root's estimate is kept rounded: the root itself, measured again, passes.
    _gated(home, 272.0)
    monkeypatch.setenv("FAKE_PEAK", "112.04")
    assert _summary(capsys, "perf", tree, home, tmp_path / "o1")["status"] == "ok"
    _commit(tree, LAUNCH_FILE, json.dumps({"overrides": "--micro_batch_size 2", "envs": {}}))
    monkeypatch.setenv("FAKE_MEM_TARGET", "250")
    summary = _summary(capsys, "perf", tree, home, tmp_path / "o2")
    assert summary["status"] == "failed" and summary["blame"] == "change"
    assert summary["error"].startswith("out_of_memory_at_target: an estimated 282.0 GB per GPU")
    # The projection is kept by the candidate's overrides: a second run of them projects no more.
    monkeypatch.setenv("FAKE_MEM_TARGET", "200")
    assert _summary(capsys, "perf", tree, home, tmp_path / "o3")["target_peak_gb"] == 282.0
    assert not (tmp_path / "o3" / "memory").exists()


def test_a_proxy_s_memory_projection_is_given_its_scale_and_the_candidate_s_overrides(campaign, capsys, tmp_path):
    tree, home = campaign
    _gated(home, None)
    _commit(tree, LAUNCH_FILE, json.dumps({"overrides": "--recompute_granularity full", "envs": {}}))
    _summary(capsys, "perf", tree, home, tmp_path / "o1")
    assert (tmp_path / "o1" / "memory" / "memory-args.txt").read_text().strip() == "--recompute_granularity full"


def test_a_failed_run_s_reason_is_the_first_exception_raised_not_the_wrappers_that_re_raise_it(tmp_path):
    from hyperloom_multibranch.training.executor import classify

    (tmp_path / "train.log").write_text(
        "Traceback (most recent call last):\n"
        '  File "optimizer_param_scheduler.py", line 160, in __init__\n'
        "    assert self.lr_warmup_steps < self.lr_decay_steps\n"
        "           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n"
        "AssertionError\n"
        "Traceback (most recent call last):\n"
        "RuntimeError: Training execution failed: \n"
        "torch.distributed.elastic.multiprocessing.errors.ChildFailedError: \n"
    )
    assert classify([tmp_path]) == (None, "AssertionError: assert self.lr_warmup_steps < self.lr_decay_steps")
    (tmp_path / "train.log").write_text("Traceback (most recent call last):\nValueError: bad layout\n")
    assert classify([tmp_path]) == (None, "ValueError: bad layout")


def test_a_multi_node_run_s_peak_is_its_fullest_stage_s_from_every_node_s_log(tmp_path):
    from hyperloom_multibranch.training.executor import stage_reserved_gb

    line = "[Rank {rank}] (after {it} iterations) memory (MB) | allocated: 1.0 | max allocated: 2.0 | reserved: 3.0 | max reserved: {mb}"
    for node, rank, peaks in ((0, 0, (100000, 141196)), (14, 112, (225998, 249386))):
        (tmp_path / str(node)).mkdir()
        (tmp_path / str(node) / "train.log").write_text(
            "\n".join(line.format(rank=rank, it=it, mb=mb) for it, mb in enumerate(peaks, 1)) + "\n"
        )
    assert stage_reserved_gb([tmp_path / "14", tmp_path / "0"]) == {"0": 137.89, "112": 243.54}


def test_a_loss_run_s_curve_names_the_single_element_groups_its_probe_found():
    from hyperloom_multibranch.training.executor import loss_curve

    result = {
        "per_iter": {"iteration": [1, 2], "loss": [12.2, 12.1], "grad_norm": [0.05, 0.05]},
        "grad_norms": {"L1/mlp.global_scale": 1.5e-4, "L1/mlp.linear_fc1.weight": 0.025},
        "grad_scalars": ["L1/mlp.global_scale"],
    }
    assert loss_curve(result).scalar_groups == ("L1/mlp.global_scale",)
    assert loss_curve({**result, "grad_scalars": None}).scalar_groups == ()

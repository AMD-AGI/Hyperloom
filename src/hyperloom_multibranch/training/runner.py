# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One training run of a candidate tree on the node a session holds, judged as the training rule judges a test, for a
harness that keeps its candidates itself: Arbor, whose training pack's validators call
``python -m hyperloom_multibranch.training.runner`` (:mod:`.arbor` launches the campaign).

A candidate is the tree itself, a git repository whose root commit is the session's root, and its launch file,
:data:`LAUNCH_FILE` (``{"overrides": "--micro_batch_size 2", "envs": {"NAME": "value"}}``): the framework overrides
and environment the bench script runs with, as a specialist's recipe gives them. The runner refuses what the session's
planner refuses (:func:`~.planner.launch_job`, :func:`~.planner.checked_patches`), so a candidate here obeys the same
rules a multibranch test does.

Two commands, each printing one JSON summary and writing it to ``<out>/summary.json``:

- ``perf``: the throughput run; ``{"status": "ok", "tokens_per_sec_per_gpu": ..., ...}``.
- ``check``: the candidate's kernel check, when it changes Turbo tests, then its loss-parity run against the reference
  (:data:`REFERENCE_FILE`, written by the launcher); ``{"status": "ok", "passed": ..., "reason": ...}``.

A run that failed says whose failure it was: ``"blame": "change"`` (a refused launch, an out-of-memory, a crash, a
patch that breaks the import) or ``"blame": "run"`` (the node, rgpu, a timeout).

A campaign that measures a proxy of a larger target (:mod:`.proxy`) gives every run the proxy's scale and layout in the
bench script's ``HL_SCALE_ARGS``, which a candidate may not override, and names the target's GPU memory in :attr:`RunnerConfig.memory_gb`. Its ``perf`` then also
estimates the candidate's peak at the target (:func:`~.projection.target_peak_gb`, from the bench script's ``memory``
mode, cached by the candidate's overrides) and refuses a candidate whose estimate exceeds the target's memory and the
root's estimate: a change may use memory the target has, and may not make a target that is short of it shorter.
"""

from __future__ import annotations

import argparse
import logging
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.contracts.measurement import FailureClass
from hyperloom.measure.failures import TEST_TIMEOUT_REASON
from hyperloom.contracts.recipe import RecipeError
from hyperloom_multibranch.rulegate.training import GLOBAL_BATCH, TrainingBaseline
from hyperloom_multibranch.training.backends import training_backend
from hyperloom_multibranch.training.executor import (
    KERNEL_CHECK,
    LOSS,
    MEMORY,
    PERF,
    RunFailed,
    TrainingTimeouts,
    kernel_check,
    loss_curve,
    measure_round,
    result_of,
)
from hyperloom_multibranch.training.planner import TrainingJob, checked_patches, launch_job
from hyperloom_multibranch.training.projection import read_memory, target_peak_gb
from hyperloom_multibranch.training.transport import (
    LocalTransport,
    RgpuSessionPlan,
    RgpuTransport,
    ScriptRun,
    Transport,
)

logger = logging.getLogger(__name__)

#: The candidate's launch, in the tree: its framework overrides and environment.
LAUNCH_FILE = "hyperloom/launch.json"
#: Where each run's copy of the bench script directory is laid in the tree; never part of a candidate.
BENCH_DIR = ".hyperloom"
#: The root's loss runs, written by the launcher beside the runner's config.
REFERENCE_FILE = "reference.json"
#: The remote copy of the tree rgpu keeps for these runs, apart from a multibranch session's.
RGPU_TREE = "arbor"
#: How far a measured peak moves between runs of the same tree (the allocator's caching): within it, a candidate needs
#: no more memory than the root.
MEMORY_NOISE_GB = 0.5
#: The seconds before a run the nodes failed is run again.
RETRY_PAUSE = 30
#: Where the memory projections of a campaign's candidates are kept, by their overrides, beside the runner's config.
MEMORY_CACHE = "memory"
#: Paths of the tree a candidate's patch leaves out: the harness's own files.
_NOT_THE_CANDIDATE = ("arbor", BENCH_DIR, ".hyperloom-launch")

CHANGE, RUN = "change", "run"


@dataclass(frozen=True)
class RunnerConfig:
    """What every run of a campaign shares: the framework, the rgpu session (its cluster, the file its id is kept in,
    the owner its runs go by, the account, the hours an allocation asks for), the bench script directory, the
    environment every run is given (the recipe, the loss mode's data, a proxy's scale), the run timeouts, the tree's
    root commit, the nodes every run spans, for a proxy of a larger target the target's GPU memory and the root's
    estimated peak there (0 and None: no memory gate), and the hosts an allocation must leave out."""

    framework: str
    cluster: str
    record: str
    owner: str
    bench: str
    root: str
    account: str = ""
    hours: float | None = None
    envs: Mapping[str, str] = field(default_factory=dict)
    timeouts: TrainingTimeouts = field(default_factory=TrainingTimeouts)
    nodes: int = 1
    memory_gb: float = 0.0
    root_target_gb: float | None = None
    exclude: tuple[str, ...] = ()

    @classmethod
    def load(cls, path: Path) -> RunnerConfig:
        document = json.loads(path.read_text())
        timeouts = TrainingTimeouts(**document.get("timeouts", {}))
        return cls(**{**document, "timeouts": timeouts, "exclude": tuple(document.get("exclude", ()))})

    def dump(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")


class Runner:
    """Runs a campaign's candidates on ``transport``: the launcher's rgpu session, which a runner adopts and never
    gives back (:func:`transport_of`); ``home`` is the directory of the campaign's runner config."""

    def __init__(self, config: RunnerConfig, transport: Transport, home: Path) -> None:
        self.config = config
        self.home = home
        self._transport = transport

    def job(self, tree: Path) -> tuple[TrainingJob, tuple[str, ...]]:
        """The candidate's launch and the Turbo tests its changes write. Raises :class:`RecipeError` as the planner
        does."""

        backend = training_backend(self.config.framework)
        launch_path = tree / LAUNCH_FILE
        launch = json.loads(launch_path.read_text()) if launch_path.is_file() else {}
        job = launch_job(str(launch.get("overrides", "")), dict(launch.get("envs", {})), backend)
        scaled = _flags(shlex.split(self.config.envs.get("HL_SCALE_ARGS", "")))
        overridden = sorted(scaled & _flags(job.args))
        if overridden:
            raise RecipeError(f"the host's scale sets {', '.join(overridden)}: a candidate may not override it")
        excluded = [f":(exclude){path}" for path in _NOT_THE_CANDIDATE]
        diff = subprocess.run(
            ["git", "-C", str(tree), "diff", self.config.root, "HEAD", "--", ".", *excluded],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return job, checked_patches([diff] if diff else [], backend)

    def run(self, tree: Path, mode: str, job: TrainingJob, out: Path, args: Sequence[str] = ()) -> Mapping[str, Any]:
        """One run of the bench script in ``mode`` on ``tree``, its outputs copied to ``out``; returns its result.
        A run the nodes failed (a node fault, a port left held, collectives that broke between ranks; not a run that
        ran out its time) is run once more after :data:`RETRY_PAUSE`: the change is not judged on a node's fault.
        Raises :class:`RunFailed` as the executor reads a run."""

        try:
            return self._run_once(tree, mode, job, out, args)
        except RunFailed as failed:
            if failed.failure is FailureClass.CANDIDATE or failed.reason.startswith(TEST_TIMEOUT_REASON):
                raise
            logger.warning("the %s run failed on the nodes (%s): once more", mode, failed.reason)
            time.sleep(RETRY_PAUSE)
            return self._run_once(tree, mode, job, out / "again", args)

    def _run_once(self, tree: Path, mode: str, job: TrainingJob, out: Path, args: Sequence[str]) -> Mapping[str, Any]:
        shutil.copytree(self.config.bench, tree / BENCH_DIR, dirs_exist_ok=True)
        self._transport.start()
        envs = {**self.config.envs, **job.envs}
        run = ScriptRun(
            mode,
            tuple(args) or job.args,
            envs,
            self.config.timeouts.of(mode),
            f"arbor-{mode}-{time.strftime('%H%M%S')}",
            tree=RGPU_TREE,
            nodes=self.config.nodes,
        )
        outcome = self._transport.run(tree, f"{BENCH_DIR}/bench.sh", run)
        skip = shutil.ignore_patterns("primus")
        if outcome.out_dir is not None and outcome.out_dir.is_dir():
            shutil.copytree(outcome.out_dir, out / mode, dirs_exist_ok=True, ignore=skip)
        for k, node_dir in enumerate(outcome.node_dirs):
            shutil.copytree(node_dir, out / mode / "nodes" / str(k), dirs_exist_ok=True, ignore=skip)
        return result_of(outcome, mode)

    def target_peak(self, tree: Path, job: TrainingJob, out: Path, measured_gb: float) -> float:
        """The candidate's estimated peak per GPU at the target: its memory projection (run once per set of
        overrides) with the gap its measured peak shows. Raises :class:`RunFailed` as :meth:`run` does."""

        key = hashlib.sha256(json.dumps(job.args).encode()).hexdigest()[:16]
        cached = self.home / MEMORY_CACHE / key
        if not (cached / "memory-target.log").is_file():
            self.run(tree, MEMORY, job, out)
            shutil.copytree(out / MEMORY, cached, dirs_exist_ok=True)
        proxy = read_memory((cached / "memory-run.log").read_text(errors="replace"))
        target = read_memory((cached / "memory-target.log").read_text(errors="replace"))
        return target_peak_gb(measured_gb, proxy, target)


def _flags(args: Sequence[str]) -> set[str]:
    return {arg.split("=", 1)[0] for arg in args if arg.startswith("--")}


def transport_of(config: RunnerConfig, home: Path) -> Transport:
    """The rgpu session the config names, adopted; with no cluster, this machine (``home/local-runs``)."""

    if not config.cluster:
        return LocalTransport(home / "local-runs")
    plan = RgpuSessionPlan(
        config.cluster, config.hours, "90m", Path(config.record), config.account, config.nodes, config.exclude
    )
    return RgpuTransport(plan, owner=config.owner)


def _failed(blame: str, error: str) -> dict[str, Any]:
    return {"status": "failed", "blame": blame, "error": error}


def _blame(failed: RunFailed) -> str:
    return CHANGE if failed.failure is FailureClass.CANDIDATE else RUN


def perf(runner: Runner, tree: Path, out: Path, reference: TrainingBaseline | None) -> dict[str, Any]:
    """The candidate's throughput: its tokens/s/GPU and the metrics beside it, or why it has none."""

    try:
        job, _ = runner.job(tree)
        metrics = dict(measure_round(runner.run(tree, PERF, job, out)).metrics)
    except RecipeError as refused:
        return _failed(CHANGE, f"refused: {refused}")
    except RunFailed as failed:
        return _failed(_blame(failed), failed.reason)
    batch = metrics.get(GLOBAL_BATCH)
    if reference is not None and reference.global_batch is not None and batch != reference.global_batch:
        return _failed(CHANGE, f"global_batch_changed: the run trained {batch}, the root {reference.global_batch}")
    config = runner.config
    if config.memory_gb and "peak_mem_gb" in metrics:
        try:
            peak = runner.target_peak(tree, job, out, metrics["peak_mem_gb"])
        except (RunFailed, ValueError) as failed:
            return _failed(RUN, f"memory projection: {failed}")
        metrics["target_peak_gb"] = round(peak, 1)
        allowed = max(config.memory_gb, config.root_target_gb or 0.0) + MEMORY_NOISE_GB
        if config.root_target_gb is not None and metrics["target_peak_gb"] > allowed:
            refused = _failed(
                CHANGE,
                f"out_of_memory_at_target: an estimated {peak:.1f} GB per GPU at the target, which has "
                f"{config.memory_gb:g} GB (the root needs {config.root_target_gb:.1f} GB)",
            )
            return {**refused, "target_peak_gb": metrics["target_peak_gb"]}
    return {"status": "ok", "tokens_per_sec_per_gpu": metrics.pop(GRADED_OUTPUT), **metrics}


def check(runner: Runner, tree: Path, out: Path, reference: TrainingBaseline) -> dict[str, Any]:
    """The candidate's correctness: the kernel check of the Turbo tests it writes, then its loss curve and gradient
    fingerprint against the root's."""

    try:
        job, tests = runner.job(tree)
    except RecipeError as refused:
        return {"status": "ok", "passed": False, "reason": f"refused: {refused}"}
    try:
        if tests:
            checked = kernel_check(runner.run(tree, KERNEL_CHECK, job, out, tests))
            if not checked.ok:
                failures = "; ".join(checked.failures) or f"{checked.passed} of {checked.tests} tests passed"
                return {"status": "ok", "passed": False, "reason": f"kernel_check_failed: {failures}"}
        diverged = reference.diverged(loss_curve(runner.run(tree, LOSS, job, out)))
    except RunFailed as failed:
        if _blame(failed) == CHANGE:
            return {"status": "ok", "passed": False, "reason": failed.reason}
        return _failed(RUN, failed.reason)
    return {"status": "ok", "passed": not diverged, "reason": ", ".join(diverged)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hyperloom_multibranch.training.runner", description=__doc__)
    parser.add_argument("command", choices=("perf", "check"))
    parser.add_argument("--config", type=Path, required=True, help="the campaign's runner config (runner.json)")
    parser.add_argument("--tree", type=Path, required=True, help="the candidate tree")
    parser.add_argument("--out", type=Path, required=True, help="where the run's outputs and summary go")
    options = parser.parse_args(argv)
    config = RunnerConfig.load(options.config)
    reference_path = options.config.with_name(REFERENCE_FILE)
    reference = (
        TrainingBaseline.from_document(json.loads(reference_path.read_text())) if reference_path.is_file() else None
    )
    options.out.mkdir(parents=True, exist_ok=True)
    runner = Runner(config, transport_of(config, options.config.parent), options.config.parent)
    if options.command == "perf":
        summary = perf(runner, options.tree, options.out, reference)
    elif reference is None:
        summary = _failed(RUN, f"no reference: {reference_path} is missing")
    else:
        summary = check(runner, options.tree, options.out, reference)
    (options.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
